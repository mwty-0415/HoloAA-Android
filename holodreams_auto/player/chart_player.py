"""看谱打歌演奏器（ChartPlayer）：公开谱面编译 + 视觉自动对拍（VisualSync）+ 高精度 6 键执行。

设计原则：
1. 与纯视觉主链路 :class:`VisionPlayer` 完全解耦，独立模块共存；
2. 仅复用 :class:`VisionPlayer` 的只读视觉感知（``_analyze_crop_detailed``）与现有 ``FrameSource`` / ``TouchBackend``；
3. 严禁读内存、严禁注入/Hook，只做外部视觉对拍 + 正常按键/触控调度；
4. 所有按键按下均受 ``try...finally`` 兜底释放，绝不卡键。
"""

from __future__ import annotations

from collections import deque
import contextlib
import gc
import heapq
import json
import logging
import math
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import TouchParams, VisionPlayParams
from ..device.base import FrameSource, TouchBackend
from ..geometry import Geometry, Span
from .chart import (
    Chart,
    ChartPlan,
    KeyAction,
    NUM_PC_KEYS,
    TouchChartPlan,
    TouchEvent,
    apply_humanize_to_plan,
    compile_6key_plan,
    compile_chart_to_touch,
)
from .chart_sync import VisualSync
from .clock import high_resolution_timer, now, raised_thread_priority, sleep_until
from .guard import (
    LIFE_EMPTY,
    LIFE_LOW,
    LIT_LEVEL,
    MATCH_THRESHOLD,
    life_bar_roi_rect,
    life_fill,
    pause_match,
    pause_match_roi,
    pause_roi_rect,
    pause_visible,
)
from .vision import VisionPlayer

logger = logging.getLogger(__name__)


@dataclass
class ChartPlayStats:
    frames: int = 0
    fps: float = 0.0
    actions_sent: int = 0
    actions_total: int = 0
    actions_skipped_late: int = 0
    max_late_ms: float = 0.0
    mean_late_ms: float = 0.0
    first_action_late_ms: float = 0.0
    exit_reason: str = ""
    sync_summary: dict[str, Any] = field(default_factory=dict)
    plan_stats: dict[str, int] = field(default_factory=dict)


class _ChartDispatchWorker:
    """高优先级独立按键调度线程：实时跟踪 VisualSync 的最新 t0，按亚毫秒精度触发每条 KeyAction。"""

    def __init__(
        self,
        plan: ChartPlan,
        backend: TouchBackend,
        lane_touch_x: list[int],
        touch_y: int,
        *,
        offset_s: float = 0.0,
        touch_params: TouchParams | None = None,
        frame_height: int = 720,
        record_only: bool = False,
    ) -> None:
        self.plan = plan
        self.backend = backend
        self.lane_touch_x = lane_touch_x
        self.touch_y = int(touch_y)
        self.offset_s = float(offset_s)
        self.tp = touch_params or TouchParams()
        self.frame_height = max(1, int(frame_height))
        self.record_only = bool(record_only)
        self._kb_mode = bool(getattr(backend, "is_keyboard_lanes", False))

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._locked = False
        self._t0 = 0.0
        self._stop = False
        self._pressed_keys: set[int] = set()
        self._next_idx = 0
        self._late_samples_ms: list[float] = []
        self.actions_sent = 0
        self.actions_skipped_late = 0
        self.finished = False

        self._thread = threading.Thread(target=self._loop, name="ChartDispatchWorker", daemon=True)
        self._thread.start()

    def update_clock(self, *, locked: bool, t0: float) -> None:
        locked_b = bool(locked)
        t0_f = float(t0)
        if locked_b == self._locked and abs(t0_f - self._t0) < 1e-4:
            return
        with self._cv:
            prev_locked = self._locked
            prev_t0 = self._t0
            if locked_b == prev_locked and abs(t0_f - prev_t0) < 1e-4:
                return
            self._locked = locked_b
            self._t0 = t0_f
            preempt_jump = prev_locked and self._locked and abs(self._t0 - prev_t0) >= 0.045
            if preempt_jump:
                # 误预锁抢占纠偏或 Lost-Sync Recovery 大跳变：释放残留按键并基于新 t0 精确重定位执行指针
                self._release_pressed_safe()
                self._next_idx = 0
                self.finished = False
            if (not prev_locked and self._locked) or preempt_jump:
                # 首次锁定或跳变重定位时，基于 cur = now() + new_t0 精确跳过已过期 >35ms 的历史事件并保持 down/up 配对平衡
                cur = now()
                skipped_down_keys: dict[int, int] = {}
                while self._next_idx < len(self.plan.actions):
                    a = self.plan.actions[self._next_idx]
                    target = self._t0 + a.time_s + self.offset_s
                    if target < cur - 0.035:
                        if a.op == "down":
                            skipped_down_keys[a.key] = skipped_down_keys.get(a.key, 0) + 1
                            self._next_idx += 1
                            self.actions_skipped_late += 1
                        elif a.key not in self._pressed_keys:
                            if skipped_down_keys.get(a.key, 0) > 0:
                                skipped_down_keys[a.key] -= 1
                            self._next_idx += 1
                            self.actions_skipped_late += 1
                        else:
                            break
                    elif a.op == "up" and a.key not in self._pressed_keys and skipped_down_keys.get(a.key, 0) > 0:
                        # 仅跳过紧跟在当前指针处的孤立 up（其对应的 down 已被跳过），保持 down/up 平衡
                        skipped_down_keys[a.key] -= 1
                        self._next_idx += 1
                    else:
                        break
            elif prev_locked and not self._locked:
                # 预锁误触发回退：立即释放全部按键并重置执行指针
                self._release_pressed_safe()
                self._next_idx = 0
                self.finished = False
            self._cv.notify()

    def stop_and_join(self, timeout_s: float = 1.5) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout_s)

    def _release_pressed_safe(self) -> None:
        if self.record_only:
            self._pressed_keys.clear()
            return
        for k in list(self._pressed_keys):
            try:
                self.backend.up(k)
            except Exception:
                pass
        self._pressed_keys.clear()
        try:
            self.backend.release_all()
        except Exception:
            pass

    def _execute_action(self, action: KeyAction) -> None:
        if self.record_only:
            if action.op == "down":
                self._pressed_keys.add(action.key)
            else:
                self._pressed_keys.discard(action.key)
            self.actions_sent += 1
            return

        tx = self.lane_touch_x[action.key]
        ty = self.touch_y
        if action.op == "down":
            if action.key in self._pressed_keys:
                # 防御性双按保护：先补一次 up 再 down
                self.backend.up(action.key)
                self._pressed_keys.discard(action.key)
            self.backend.down(action.key, tx, ty)
            self._pressed_keys.add(action.key)
            self.actions_sent += 1
        else:
            if action.key in self._pressed_keys:
                if not self._kb_mode and (action.is_flick_end or action.reason == "flick_up"):
                    # 触屏后端上划尾滑：按 TouchParams.flick_distance 与画面高度计算上划像素位移
                    dy = max(40, int(round(float(self.tp.flick_distance) * self.frame_height)))
                    for i in (1, 2, 3):
                        self.backend.move(action.key, tx, max(0, ty - (dy * i) // 3))
                self.backend.up(action.key)
                self._pressed_keys.discard(action.key)
                self.actions_sent += 1

    def _loop(self) -> None:
        actions = self.plan.actions
        with high_resolution_timer(1), raised_thread_priority():
            try:
                while True:
                    with self._cv:
                        if self._stop:
                            return
                        if not self._locked or self._next_idx >= len(actions):
                            if self._locked and self._next_idx >= len(actions):
                                self.finished = True
                            self._cv.wait(timeout=0.02)
                            continue
                        action = actions[self._next_idx]
                        target_t = self._t0 + action.time_s + self.offset_s

                    # 若距离目标时刻仍 > 8ms，先短睡以便随时响应新的 PLL t0 更新或 stop 信号
                    rem = target_t - now()
                    if rem > 0.008:
                        with self._cv:
                            if self._stop:
                                return
                            self._cv.wait(timeout=min(0.015, rem - 0.005))
                        continue

                    # 进入最后 8ms 精确自旋前再读一次最新 t0
                    with self._cv:
                        if self._stop or not self._locked:
                            continue
                        action = actions[self._next_idx]
                        target_t = self._t0 + action.time_s + self.offset_s

                    actual_t = sleep_until(target_t, spin_s=0.0015)
                    with self._cv:
                        if self._stop or not self._locked:
                            continue
                        self._next_idx += 1
                    late_ms = (actual_t - target_t) * 1000.0
                    self._late_samples_ms.append(max(0.0, late_ms))
                    self._execute_action(action)
                    if not self.record_only:
                        flush_fn = getattr(self.backend, "flush", None)
                        if callable(flush_fn):
                            flush_fn()
            finally:
                self._release_pressed_safe()

    def late_stats(self) -> tuple[float, float]:
        if not self._late_samples_ms:
            return 0.0, 0.0
        arr = np.asarray(self._late_samples_ms, dtype=np.float64)
        return float(np.max(arr)), float(np.mean(arr))


class _TouchDispatchWorker:
    """高优先级异步 10 指触屏调度线程：按批发射同时刻 TouchEvent，零阻塞，每批结束后严格调用 ``backend.flush()``。"""

    BATCH_WINDOW_S = 0.0005

    def __init__(
        self,
        plan: TouchChartPlan,
        backend: TouchBackend,
        geometry: Geometry,
        *,
        offset_s: float = 0.0,
        record_only: bool = False,
    ) -> None:
        self.plan = plan
        self.backend = backend
        self.geo = geometry
        self.offset_s = float(offset_s)
        self.record_only = bool(record_only)

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._locked = False
        self._t0 = 0.0
        self._stop = False
        self._pressed_fingers: set[int] = set()
        self._pending_slide_takeover: set[int] = set()
        self._slide_up_time_by_note_id: dict[int, float] = {}
        slide_start_ids = {ev.note_id for ev in plan.events if ev.op == "down" and ev.reason == "slide_start" and ev.note_id >= 0}
        for ev in plan.events:
            if ev.op == "up" and ev.note_id in slide_start_ids:
                self._slide_up_time_by_note_id[ev.note_id] = ev.time_s
        self._next_idx = 0
        self._epoch = 0
        self._late_samples_ms: list[float] = []
        self._finger_last_sent: dict[int, tuple[float, str, str]] = {}
        self._finger_deferred: dict[int, deque[TouchEvent]] = {}
        self._deferred_heap: list[tuple[float, int, int]] = []  # (eff_target_t, seq_id, finger)
        self._finger_in_heap: set[int] = set()
        self._deferred_seq = 0
        self.first_action_late_ms: float = 0.0
        self._first_action_recorded = False
        self.actions_sent = 0
        self.actions_skipped_late = 0
        self.slides_taken_over = 0
        self.batches_flushed = 0
        self.finished = False

        self._thread = threading.Thread(target=self._loop, name="TouchDispatchWorker", daemon=True)
        self._thread.start()

    @staticmethod
    def _min_finger_gap_s(prev_op: str, prev_reason: str, cur_op: str, cur_reason: str) -> float:
        """返回同一手指连续两次触控事件间必须满足的最小真实时间间隔（秒），防止调度抖动导致 0ms 塌陷被吞键。"""
        if prev_op == "down" and cur_op == "up" and cur_reason == "tap_up":
            return 0.026
        if cur_reason in ("flick_move", "slide_flick_move"):
            return 0.006
        if cur_reason in ("flick_up", "slide_flick_up"):
            return 0.002
        if prev_op == "up" and cur_op == "down":
            return 0.012
        if cur_reason == "slide_move" and (prev_op == "down" or prev_reason == "slide_move"):
            return 0.0025
        if prev_op == "down" and cur_op == "up":
            return 0.012
        return 0.004

    def _clear_deferred_locked(self) -> None:
        self._deferred_heap.clear()
        self._finger_deferred.clear()
        self._finger_in_heap.clear()
        self._finger_last_sent.clear()

    def _earliest_legal_time_locked(self, ev: TouchEvent, cur_t0: float) -> float:
        base_t = cur_t0 + ev.time_s + self.offset_s
        last = self._finger_last_sent.get(ev.finger)
        if last is None:
            return base_t
        last_t, last_op, last_reason = last
        min_dt = self._min_finger_gap_s(last_op, last_reason, ev.op, ev.reason)
        return max(base_t, last_t + min_dt)

    def _push_finger_head_locked(self, finger: int, cur_t0: float) -> None:
        dq = self._finger_deferred.get(finger)
        if not dq:
            self._finger_deferred.pop(finger, None)
            return
        if finger in self._finger_in_heap:
            return
        eff_t = self._earliest_legal_time_locked(dq[0], cur_t0)
        self._deferred_seq += 1
        heapq.heappush(self._deferred_heap, (eff_t, self._deferred_seq, finger))
        self._finger_in_heap.add(finger)

    def _defer_finger_event_locked(self, ev: TouchEvent, cur_t0: float, *, schedule_head: bool = True) -> None:
        dq = self._finger_deferred.get(ev.finger)
        if dq is None:
            dq = deque()
            self._finger_deferred[ev.finger] = dq
        dq.append(ev)
        if schedule_head and len(dq) == 1:
            self._push_finger_head_locked(ev.finger, cur_t0)

    def _peek_next_target_locked(self) -> float | None:
        events = self.plan.events
        cur_t0 = self._t0
        while self._next_idx < len(events):
            ev = events[self._next_idx]
            base_t = cur_t0 + ev.time_s + self.offset_s
            heap_t = self._deferred_heap[0][0] if self._deferred_heap else float("inf")
            if base_t > heap_t:
                return heap_t
            if ev.finger in self._finger_deferred:
                self._defer_finger_event_locked(ev, cur_t0, schedule_head=True)
                self._next_idx += 1
                continue
            eff_t = self._earliest_legal_time_locked(ev, cur_t0)
            if eff_t > base_t + 1e-6:
                self._defer_finger_event_locked(ev, cur_t0, schedule_head=True)
                self._next_idx += 1
                continue
            return base_t
        if self._deferred_heap:
            return self._deferred_heap[0][0]
        return None

    def update_clock(self, *, locked: bool, t0: float) -> None:
        locked_b = bool(locked)
        t0_f = float(t0)
        if locked_b == self._locked and abs(t0_f - self._t0) < 1e-4:
            return
        with self._cv:
            prev_locked = self._locked
            prev_t0 = self._t0
            if locked_b == prev_locked and abs(t0_f - prev_t0) < 1e-4:
                return
            self._locked = locked_b
            self._t0 = t0_f
            preempt_jump = prev_locked and self._locked and abs(self._t0 - prev_t0) >= 0.045
            if preempt_jump:
                self._epoch += 1
                self._release_pressed_safe()
                self._pending_slide_takeover.clear()
                self._clear_deferred_locked()
                self._next_idx = 0
                self.finished = False
            if (not prev_locked and self._locked) or preempt_jump:
                cur = now()
                skipped_fingers: set[int] = set()
                events = self.plan.events
                while self._next_idx < len(events):
                    ev = events[self._next_idx]
                    target = self._t0 + ev.time_s + self.offset_s
                    if target < cur - 0.035:
                        if ev.op == "down":
                            up_s = self._slide_up_time_by_note_id.get(ev.note_id) if ev.reason == "slide_start" else None
                            if up_s is not None and cur < (self._t0 + up_s + self.offset_s - 0.025):
                                # 开局长条轻微迟到但长条仍在未来：保留该 note_id，在首个未过期 slide_move 处补发 down 接管
                                self._pending_slide_takeover.add(ev.note_id)
                                skipped_fingers.discard(ev.finger)
                            else:
                                skipped_fingers.add(ev.finger)
                            self._next_idx += 1
                            self.actions_skipped_late += 1
                        elif ev.finger not in self._pressed_fingers:
                            if ev.op == "up":
                                skipped_fingers.discard(ev.finger)
                                self._pending_slide_takeover.discard(ev.note_id)
                            self._next_idx += 1
                            self.actions_skipped_late += 1
                        else:
                            break
                    elif ev.op != "down" and ev.finger not in self._pressed_fingers and ev.finger in skipped_fingers:
                        if ev.op == "up":
                            skipped_fingers.discard(ev.finger)
                        self._next_idx += 1
                    else:
                        break
            elif prev_locked and not self._locked:
                self._epoch += 1
                self._release_pressed_safe()
                self._pending_slide_takeover.clear()
                self._clear_deferred_locked()
                self._next_idx = 0
                self.finished = False
            self._cv.notify()

    def stop_and_join(self, timeout_s: float = 1.5) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout_s)

    def _release_pressed_safe(self) -> None:
        if self.record_only:
            self._pressed_fingers.clear()
            return
        had = bool(self._pressed_fingers)
        for f in sorted(self._pressed_fingers):
            try:
                self.backend.up(f)
            except Exception:
                pass
        self._pressed_fingers.clear()
        if had:
            try:
                self.backend.flush()
            except Exception:
                pass
        try:
            self.backend.release_all()
        except Exception:
            pass

    def _to_screen_xy(self, ev: TouchEvent) -> tuple[int, int]:
        tx = int(round(self.geo.x_at_sublane(ev.sublane)))
        ty = int(round(self.geo.touch_y + ev.y_offset * self.geo.height))
        tx = max(0, min(self.geo.width - 1, tx))
        ty = max(0, min(self.geo.height - 1, ty))
        return tx, ty

    def _execute_event(self, ev: TouchEvent) -> bool:
        if self.record_only:
            if ev.op == "down":
                self._pressed_fingers.add(ev.finger)
                self.actions_sent += 1
                return True
            if ev.op == "move":
                if ev.finger in self._pressed_fingers:
                    self.actions_sent += 1
                    return True
                if ev.note_id in self._pending_slide_takeover and ev.reason in ("slide_move", "slide_flick_move"):
                    self._pending_slide_takeover.discard(ev.note_id)
                    self._pressed_fingers.add(ev.finger)
                    self.actions_sent += 1
                    self.slides_taken_over += 1
                    return True
                return False
            self._pending_slide_takeover.discard(ev.note_id)
            if ev.finger in self._pressed_fingers:
                self._pressed_fingers.discard(ev.finger)
                self.actions_sent += 1
                return True
            return False

        if ev.op == "down":
            tx, ty = self._to_screen_xy(ev)
            if ev.finger in self._pressed_fingers:
                self.backend.up(ev.finger)
                self._pressed_fingers.discard(ev.finger)
            self.backend.down(ev.finger, tx, ty)
            self._pressed_fingers.add(ev.finger)
            self.actions_sent += 1
            return True
        if ev.op == "move":
            if ev.finger not in self._pressed_fingers:
                if ev.note_id in self._pending_slide_takeover and ev.reason in ("slide_move", "slide_flick_move"):
                    self._pending_slide_takeover.discard(ev.note_id)
                    tx, ty = self._to_screen_xy(ev)
                    self.backend.down(ev.finger, tx, ty)
                    self._pressed_fingers.add(ev.finger)
                    self.actions_sent += 1
                    self.slides_taken_over += 1
                    return True
                return False
            tx, ty = self._to_screen_xy(ev)
            self.backend.move(ev.finger, tx, ty)
            self.actions_sent += 1
            return True
        self._pending_slide_takeover.discard(ev.note_id)
        if ev.finger in self._pressed_fingers:
            self.backend.up(ev.finger)
            self._pressed_fingers.discard(ev.finger)
            self.actions_sent += 1
            return True
        return False

    def _loop(self) -> None:
        events = self.plan.events
        with high_resolution_timer(1), raised_thread_priority():
            try:
                while True:
                    with self._cv:
                        if self._stop:
                            return
                        if not self._locked:
                            self._cv.wait(timeout=0.02)
                            continue
                        target_t = self._peek_next_target_locked()
                        if target_t is None:
                            self.finished = True
                            self._cv.wait(timeout=0.02)
                            continue

                    rem = target_t - now()
                    if rem > 0.008:
                        with self._cv:
                            if self._stop:
                                return
                            self._cv.wait(timeout=min(0.015, rem - 0.005))
                        continue

                    with self._cv:
                        if self._stop or not self._locked:
                            continue
                        target_t = self._peek_next_target_locked()
                        if target_t is None:
                            self.finished = True
                            continue

                    actual_t = sleep_until(target_t, spin_s=0.0015)

                    # 收集同时刻批次内的并发事件：严格保证同批次同指互斥 + 同指最小真实时间间隔，
                    # 需顺延的事件转入每指 FIFO + 最小堆，绝不阻塞其它手指按时发射
                    batch: list[tuple[TouchEvent, float]] = []
                    batch_fingers: set[int] = set()
                    with self._cv:
                        if self._stop or not self._locked:
                            continue
                        cur_t0 = self._t0
                        batch_epoch = self._epoch

                        # 1) 先收集 deferred_heap 中所有已到期且手指不冲突的事件
                        repush: list[tuple[float, int, int]] = []
                        while self._deferred_heap and self._deferred_heap[0][0] <= actual_t + self.BATCH_WINDOW_S:
                            d_target, d_seq, f = heapq.heappop(self._deferred_heap)
                            self._finger_in_heap.discard(f)
                            dq = self._finger_deferred.get(f)
                            if not dq:
                                self._finger_deferred.pop(f, None)
                                continue
                            if f in batch_fingers:
                                repush.append((d_target, d_seq, f))
                                continue
                            head_ev = dq[0]
                            legal_t = self._earliest_legal_time_locked(head_ev, cur_t0)
                            if legal_t > actual_t + self.BATCH_WINDOW_S:
                                repush.append((legal_t, d_seq, f))
                                continue
                            dq.popleft()
                            if not dq:
                                self._finger_deferred.pop(f, None)
                            batch.append((head_ev, legal_t))
                            batch_fingers.add(f)
                        for item in repush:
                            heapq.heappush(self._deferred_heap, item)
                            self._finger_in_heap.add(item[2])

                        # 2) 再收集主事件流中已到期事件（同指重复或未满最小间隔者顺延入每指延后队列）
                        batch_base_s: float | None = None
                        while self._next_idx < len(events):
                            cand = events[self._next_idx]
                            cand_base_t = cur_t0 + cand.time_s + self.offset_s
                            if batch_base_s is None:
                                batch_base_s = cand.time_s
                            in_window = (
                                cand_base_t <= actual_t + self.BATCH_WINDOW_S
                                or (not batch and cand.time_s <= batch_base_s + self.BATCH_WINDOW_S)
                            )
                            if not in_window:
                                break
                            self._next_idx += 1
                            if cand.finger in batch_fingers:
                                self._defer_finger_event_locked(cand, cur_t0, schedule_head=False)
                                continue
                            if cand.finger in self._finger_deferred:
                                self._defer_finger_event_locked(cand, cur_t0, schedule_head=True)
                                continue
                            legal_t = self._earliest_legal_time_locked(cand, cur_t0)
                            if legal_t > actual_t + self.BATCH_WINDOW_S:
                                self._defer_finger_event_locked(cand, cur_t0, schedule_head=True)
                                continue
                            batch.append((cand, legal_t))
                            batch_fingers.add(cand.finger)

                        if self._next_idx >= len(events) and not self._deferred_heap and not self._finger_deferred:
                            self.finished = True

                    if not batch:
                        continue

                    executed_evs: list[TouchEvent] = []
                    sent_any = False
                    for ev, _ev_t in batch:
                        if self._execute_event(ev):
                            sent_any = True
                            executed_evs.append(ev)
                    if sent_any and not self.record_only:
                        self.backend.flush()
                        self.batches_flushed += 1

                    sent_t = now()
                    if sent_any:
                        earliest_target = min(ev_t for _ev, ev_t in batch)
                        late_ms = max(0.0, (actual_t - earliest_target) * 1000.0)
                        self._late_samples_ms.append(late_ms)
                        if not self._first_action_recorded:
                            self.first_action_late_ms = late_ms
                            self._first_action_recorded = True

                    with self._cv:
                        if self._stop or not self._locked or self._epoch != batch_epoch:
                            continue
                        cur_t0 = self._t0
                        for ev in executed_evs:
                            self._finger_last_sent[ev.finger] = (sent_t, ev.op, ev.reason)
                        for f in batch_fingers:
                            if f in self._finger_deferred:
                                self._push_finger_head_locked(f, cur_t0)
                        if self._next_idx >= len(events) and not self._deferred_heap and not self._finger_deferred:
                            self.finished = True
            finally:
                self._release_pressed_safe()

    def late_stats(self) -> tuple[float, float]:
        if not self._late_samples_ms:
            return 0.0, 0.0
        arr = np.asarray(self._late_samples_ms, dtype=np.float64)
        return float(np.max(arr)), float(np.mean(arr))


class _KeyboardSensorStub:
    """只读视觉感知占位后端：确保 VisionPlayer 使用 PC 完整前瞻带（trig_idx = mid_idx）而非触屏下移裁切。"""

    is_keyboard_lanes: bool = True


EARLY_PRELOCK_OFFSET_THRESHOLD_MS = -15.0


def compute_early_prelock_spec(
    geometry: Geometry,
    sensor: VisionPlayer,
    vision_params: VisionPlayParams,
    offset_ms: float,
) -> dict[str, Any] | None:
    """负偏移（``offset_ms < -15ms``）自适应高位前瞻与 3D 透视哨兵线参数。

    - ``offset_ms >= -15.0`` 时返回 ``None``，确保 PC 0ms 与常规场景 100% 保持原行为不变；
    - 负偏移场景下结合 ``geometry.motion_horizon_y`` 与主传感器标定速度 ``init_v_px_ms`` 按指数透视定律
      （与 ``Geometry.note_y`` 互逆）计算高位哨兵线 ``y_early`` 与精确飞行时间 ``dt_early_s``，
      确保首拍高位预锁提前量稳定满足 ``>= |offset_ms| + 45ms``，且主参考线 ``y_ref`` 丝毫不被改动。
    """
    if float(offset_ms) >= EARLY_PRELOCK_OFFSET_THRESHOLD_MS:
        return None
    jy = float(geometry.judge_y)
    hy = float(geometry.motion_horizon_y)
    y_scale = max(0.25, float(geometry.height) / 720.0)
    y_mid_main = float(sensor.y_mid)
    y_bot_main = float(sensor.y_bot)
    init_v = max(0.2, float(sensor._init_v_px_ms))
    y_ref_main = y_mid_main + 0.55 * (y_bot_main - y_mid_main)
    bar_half_px = 11.5 * y_scale
    y_ref_center = y_ref_main - bar_half_px
    dt_ref_s = max(0.005, ((jy - y_ref_center) / init_v) / 1000.0)

    d_ref = max(10.0 * y_scale, y_ref_center - hy)
    tau_s = max(0.05, d_ref / (init_v * 1000.0))
    bar_ratio = 1.0 + bar_half_px / d_ref

    # 目标过线飞行时间 = |offset_ms| + 82ms（扣去 60 FPS 单帧采样滞后 ~16.7ms 及冷通道首包抖动后仍留足安全余量）
    target_dt_early_s = (-float(offset_ms)) / 1000.0 + 0.082
    dt_early_to_ref = max(0.025, target_dt_early_s - dt_ref_s)
    y_c_raw = hy + d_ref * math.exp(-dt_early_to_ref / tau_s)
    min_y_c = max(hy + 0.28 * max(1.0, jy - hy), 0.22 * jy)
    y_c_early = max(min_y_c, min(y_mid_main - 20.0 * y_scale, y_c_raw))
    y_early = hy + (y_c_early - hy) * bar_ratio

    dt_early_s = dt_ref_s + tau_s * math.log(d_ref / max(1.0, y_c_early - hy))
    v_early_px_ms = init_v * max(0.25, (y_c_early - hy) / d_ref)

    head_h_early = 68.0 * y_scale
    y_mid_target = y_early - 0.45 * head_h_early
    y_bot_target = min(y_bot_main, y_mid_target + head_h_early)
    y_top_target = max(0.12 * jy, 2.0 * y_mid_target - y_bot_target)

    la_top = max(float(vision_params.lookahead_top), min(0.85, 1.0 - y_top_target / max(1.0, jy)))
    la_bot = max(float(vision_params.lookahead_bottom), min(la_top - 0.12, 1.0 - y_bot_target / max(1.0, jy)))
    return {
        "lookahead_top": la_top,
        "lookahead_bottom": la_bot,
        "y_early": y_early,
        "dt_early_s": dt_early_s,
        "v_early_px_ms": v_early_px_ms,
        "tau_s": tau_s,
    }


class ChartPlayer:
    """看谱打歌主控制器：高速抓帧 -> 视觉对拍/PLL -> 高精度 6 键调度。"""

    def __init__(
        self,
        chart: Chart,
        geometry: Geometry,
        vision_params: VisionPlayParams,
        touch_params: TouchParams,
        backend: TouchBackend,
        *,
        offset_ms: float = 0.0,
        note_speed: float = 10.0,
        record_only: bool = False,
        plan: ChartPlan | TouchChartPlan | None = None,
        humanize_enabled: bool = False,
        humanize_count: int = 8,
        humanize_min_ms: float = 28.0,
        humanize_max_ms: float = 42.0,
    ) -> None:
        self.chart = chart
        self.geo = geometry
        self.vp = vision_params
        self.tp = touch_params
        self.backend = backend
        self.offset_ms = float(offset_ms)
        self.note_speed = max(1.0, float(note_speed))
        self.record_only = bool(record_only)
        self.humanize_enabled = bool(humanize_enabled)
        self.humanize_count = max(0, min(500, int(humanize_count or 0)))
        h_min = max(0.0, min(120.0, float(humanize_min_ms)))
        h_max = max(0.0, min(120.0, float(humanize_max_ms)))
        if h_min > h_max:
            h_min, h_max = h_max, h_min
        self.humanize_min_ms = h_min
        self.humanize_max_ms = h_max

        self._kb_mode = bool(getattr(backend, "is_keyboard_lanes", False))
        if plan is not None:
            self.plan: ChartPlan | TouchChartPlan = plan
            self._use_touch_plan = isinstance(plan, TouchChartPlan)
        elif self._kb_mode:
            self._use_touch_plan = False
            self.plan = compile_6key_plan(
                chart,
                tap_hold_s=max(0.016, float(touch_params.tap_hold_ms) / 1000.0),
            )
        else:
            self._use_touch_plan = True
            self.plan = compile_chart_to_touch(
                chart,
                max_fingers=int(getattr(touch_params, "max_fingers", 10) or 10),
                tap_hold_s=float(getattr(touch_params, "chart_tap_hold_ms", 35.0)) / 1000.0,
                flick_duration_s=float(getattr(touch_params, "chart_flick_duration_ms", 42.0)) / 1000.0,
                flick_steps=int(getattr(touch_params, "flick_steps", 4) or 4),
                flick_distance=float(getattr(touch_params, "chart_flick_distance", 0.18)),
                tap_flick_lead_ms=float(getattr(touch_params, "tap_flick_lead_ms", 14.0)),
                end_flick_lead_ms=float(getattr(touch_params, "end_flick_lead_ms", 12.0)),
                slide_sample_s=float(getattr(touch_params, "chart_slide_sample_ms", 12.0)) / 1000.0,
                normal_slide_release_s=float(getattr(touch_params, "chart_slide_release_ms", 15.0)) / 1000.0,
                prefer_cooldown_s=max(0.015, float(getattr(touch_params, "claim_guard_ms", 25.0)) / 1000.0),
            )
        # 复用 VisionPlayer 的纯只读检测几何与像素提取器（绝不走其按键逻辑；主高精度下段窗口保持不变）
        self.sensor = VisionPlayer(
            geometry,
            vision_params,
            touch_params,
            backend=_KeyboardSensorStub(),  # type: ignore[arg-type]
            record_only=True,
            offset_ms=0.0,
            note_speed=self.note_speed,
        )
        self.early_sensor: VisionPlayer | None = None
        self._early_spec = compute_early_prelock_spec(geometry, self.sensor, vision_params, self.offset_ms)
        sync_early_kwargs: dict[str, Any] = {}
        if self._early_spec is not None:
            early_vp = replace(
                vision_params,
                lookahead_top=float(self._early_spec["lookahead_top"]),
                lookahead_bottom=float(self._early_spec["lookahead_bottom"]),
            )
            self.early_sensor = VisionPlayer(
                geometry,
                early_vp,
                touch_params,
                backend=_KeyboardSensorStub(),  # type: ignore[arg-type]
                record_only=True,
                offset_ms=0.0,
                note_speed=self.note_speed,
            )
            sync_early_kwargs = {
                "y_early": float(self._early_spec["y_early"]),
                "y_early_mid": float(self.early_sensor.y_mid),
                "y_early_bot": float(self.early_sensor.y_bot),
                "dt_early_s": float(self._early_spec["dt_early_s"]),
                "v_early_px_ms": float(self._early_spec["v_early_px_ms"]),
            }
            logger.debug(
                "ChartPlayer 负偏移自适应前瞻已启用 (offset=%.1fms): lookahead_top=%.3f, y_early=%.1f, dt_early=%.1fms",
                self.offset_ms,
                early_vp.lookahead_top,
                sync_early_kwargs["y_early"],
                sync_early_kwargs["dt_early_s"] * 1000.0,
            )
        self.sync = VisualSync(
            chart,
            judge_y=geometry.judge_y,
            y_mid=float(self.sensor.y_mid),
            y_bot=float(self.sensor.y_bot),
            init_v_px_ms=self.sensor._init_v_px_ms,
            height_px=geometry.height,
            **sync_early_kwargs,
        )
        lane_spans = [Span.from_lane(i, 1) for i in range(NUM_PC_KEYS)]
        self.lane_touch_x = [int(round(geometry.x_at(sp.center))) for sp in lane_spans]
        self.touch_y = int(round(geometry.touch_y))

    def run(
        self,
        source: FrameSource,
        *,
        stop: threading.Event | None = None,
        max_duration_s: float = 240.0,
        idle_timeout_s: float = 25.0,
        pause_template: np.ndarray | None = None,
        guard_lost_s: float = 2.0,
        check_life_zero: bool = True,
        raise_visual_priority: bool = True,
        post_lock_yield_s: float = 0.0,
        disable_gc: bool = False,
    ) -> ChartPlayStats:
        """实机运行看谱打歌，直到歌曲结束、暂停守卫触发或收到停止事件。"""
        self.sensor.reset()
        if self.early_sensor is not None:
            self.early_sensor.reset()
        self.sync.reset()
        run_plan = self.plan
        if self.humanize_enabled and self.humanize_count > 0 and self.humanize_max_ms > 0.0:
            run_plan, h_info = apply_humanize_to_plan(
                self.plan,
                count=self.humanize_count,
                min_ms=self.humanize_min_ms,
                max_ms=self.humanize_max_ms,
            )
            if h_info.get("applied", 0) > 0:
                logger.info(
                    "🎭 [看谱拟人化] 本局已随机微调 %d 颗安全单键（幅度 ±%g~%gms，FAST %d / SLOW %d，候选池 %d）",
                    h_info["applied"],
                    h_info["min_ms"],
                    h_info["max_ms"],
                    h_info["fast"],
                    h_info["slow"],
                    h_info["candidates"],
                )
        total_actions = len(run_plan.events) if isinstance(run_plan, TouchChartPlan) else len(run_plan.actions)
        stats = ChartPlayStats(actions_total=total_actions, plan_stats=dict(run_plan.stats))

        worker: _ChartDispatchWorker | _TouchDispatchWorker
        if isinstance(run_plan, TouchChartPlan):
            worker = _TouchDispatchWorker(
                run_plan,
                self.backend,
                self.geo,
                offset_s=self.offset_ms / 1000.0,
                record_only=self.record_only,
            )
        else:
            worker = _ChartDispatchWorker(
                run_plan,
                self.backend,
                self.lane_touch_x,
                self.touch_y,
                offset_s=self.offset_ms / 1000.0,
                touch_params=self.tp,
                frame_height=self.geo.height,
                record_only=self.record_only,
            )

        has_region = callable(getattr(source, "grab_region", None))
        grab_fg_fn = getattr(source, "grab_foreground", None)
        has_fg_grab = callable(grab_fg_fn)
        grab_rect_fn = getattr(source, "grab_rect", None)
        has_rect_grab = callable(grab_rect_fn)
        p_roi = pause_roi_rect(self.geo.width, self.geo.height, pause_template) if pause_template is not None else None
        life_roi = life_bar_roi_rect(self.geo.width, self.geo.height)

        use_async_guard = bool(has_region and has_rect_grab and p_roi is not None and pause_template is not None)
        guard_stop = threading.Event()
        guard_state: dict[str, Any] = {"lost_since": None, "ended": False}
        guard_thread: threading.Thread | None = None
        armed = pause_template is None

        def _unpack_frame(res: Any) -> tuple[np.ndarray | None, float]:
            if isinstance(res, tuple) and len(res) >= 2:
                return res[0], float(res[1])
            return res, now()

        def _guard_poller() -> None:
            assert p_roi is not None and pause_template is not None and callable(grab_rect_fn)
            step = 0.85 if guard_lost_s >= 1.8 else 0.45
            life_zero_since: float | None = None
            life_seen_alive = False
            last_lit = 1.0
            while not guard_stop.is_set():
                if stop is not None and stop.is_set():
                    return
                if not armed:
                    guard_stop.wait(0.08)
                    continue
                try:
                    roi_img, t_g = _unpack_frame(grab_rect_fn(*p_roi))
                    score, shift_d = (
                        pause_match_roi(roi_img, pause_template)
                        if roi_img is not None and roi_img.size > 0
                        else (0.0, 0.0)
                    )
                    if score >= MATCH_THRESHOLD:
                        guard_state["lost_since"] = None
                        if check_life_zero:
                            # 单人模式用独立局部 grab_rect 检查血条（宽屏自动右锚点 + 反横屏挖孔偏移对齐）
                            cur_life_roi = (
                                life_bar_roi_rect(self.geo.width, self.geo.height, x_shift_design=shift_d)
                                if shift_d > 0.0
                                else life_roi
                            )
                            life_img, _ = _unpack_frame(grab_rect_fn(*cur_life_roi))
                            if life_img is not None and life_img.size > 0:
                                lf = float((life_img.mean(axis=0).max(axis=1) > LIT_LEVEL).mean())
                                if lf > LIFE_EMPTY:
                                    life_seen_alive = True
                                    last_lit = lf
                                    life_zero_since = None
                                elif life_seen_alive and lf <= LIFE_EMPTY and last_lit < LIFE_LOW:
                                    life_zero_since = life_zero_since or t_g
                                    if t_g - life_zero_since >= 1.5:
                                        guard_state["life_zero"] = True
                                        guard_state["ended"] = True
                                        return
                                else:
                                    # 满血/高血（last_lit >= LIFE_LOW）突变归零视为暗场/特效遮挡，绝不误杀
                                    life_zero_since = None
                    else:
                        ls = guard_state["lost_since"] or t_g
                        guard_state["lost_since"] = ls
                        if t_g - ls >= guard_lost_s:
                            guard_state["ended"] = True
                            return
                except Exception:
                    logger.debug("ChartPlayer 异步暂停护栏检查异常", exc_info=True)
                guard_stop.wait(step if guard_state["lost_since"] is None else 0.25)

        if use_async_guard:
            guard_thread = threading.Thread(target=_guard_poller, name="ChartPauseGuard", daemon=True)
            guard_thread.start()

        t_start = now()
        last_activity = t_start
        ever_saw_obs = False
        pause_seen_at: float | None = None
        last_guard_check = t_start
        idle_still_since: float | None = None
        idle_prev_sub: np.ndarray | None = None
        idle_prev_sub_t: float = t_start
        last_reseed_t: float = t_start

        gc_was_enabled = False
        gc_disabled_by_run = False

        try:
            # Phase 1: 若提供暂停按钮模板，先等待演奏 HUD 出现再启动高速对拍（防止选曲页/黑屏误触发）
            if not armed:
                logger.info("ChartPlayer 等待演奏 HUD 出现...")
                pause_streak = 0
                while True:
                    if stop is not None and stop.is_set():
                        stats.exit_reason = "hud_wait_stop"
                        logger.info("ChartPlayer 等待 HUD 期间收到停止信号")
                        return stats
                    t_cur = now()
                    if t_cur - t_start >= max_duration_s:
                        stats.exit_reason = "hud_wait_timeout"
                        return stats
                    full, t_f = _unpack_frame(grab_fg_fn() if has_fg_grab else source.grab())
                    score, shift_d = (
                        pause_match(full, pause_template)
                        if full is not None and full.size > 0
                        else (0.0, 0.0)
                    )
                    if score >= MATCH_THRESHOLD:
                        pause_streak += 1
                        hud_ready = (life_fill(full, x_shift_design=shift_d) > 0.15) or (
                            (not check_life_zero) and pause_streak >= 5
                        )
                        if hud_ready:
                            armed = True
                            pause_seen_at = t_f
                            last_guard_check = t_f
                            last_activity = t_f
                            ever_saw_obs = False
                            t_start = t_f
                            idle_still_since = None
                            idle_prev_sub = None
                            idle_prev_sub_t = t_f
                            last_reseed_t = t_f
                            self.sensor.reset()
                            if self.early_sensor is not None:
                                self.early_sensor.reset()
                            self.sync.reset()
                            self.sync.mark_armed(t_f)
                            logger.info("ChartPlayer 检测到演奏 HUD，进入高速视觉对拍与看谱演奏！")
                            break
                    else:
                        pause_streak = 0
                    time.sleep(0.04)

            # Phase 2: 高速抓帧 -> VisualSync 自动首拍锁定与 PLL -> ChartDispatchWorker 精确按键
            if disable_gc:
                gc_was_enabled = gc.isenabled()
                gc.collect()
                gc.disable()
                gc_disabled_by_run = True
            priority_ctx = raised_thread_priority() if raise_visual_priority else contextlib.nullcontext()
            last_t_frame: float | None = None
            with high_resolution_timer(1), priority_ctx:
                while True:
                    if stop is not None and stop.is_set():
                        stats.exit_reason = "stop_signal"
                        logger.info("ChartPlayer 收到停止信号，退出演奏")
                        break
                    t_cur = now()
                    if t_cur - t_start >= max_duration_s:
                        stats.exit_reason = "max_duration"
                        logger.info("ChartPlayer 达到最大演奏时长 %.1fs，退出", max_duration_s)
                        break

                    need_early = self.early_sensor is not None and not self.sync.state.locked
                    grab_y0 = (
                        min(self.early_sensor.y_top, self.sensor.y_top)
                        if need_early and self.early_sensor is not None
                        else self.sensor.y_top
                    )
                    if use_async_guard:
                        if guard_state["ended"]:
                            if guard_state.get("life_zero"):
                                stats.exit_reason = "life_zero"
                                logger.warning("ChartPlayer 检测到生命值归零（No Life），安全停止演奏")
                            else:
                                stats.exit_reason = "pause_lost"
                                logger.info("ChartPlayer 检测到演奏画面已结束/切出，结束演奏")
                            break
                        if guard_state["lost_since"] is not None:
                            # 暂停或即将切出时停止继续调度按键
                            if worker.finished:
                                stats.exit_reason = "completed"
                                logger.info("ChartPlayer 谱面已执行完毕且暂停键消失，正常退出")
                                break
                            time.sleep(0.015)
                            continue
                        frame, t_frame = _unpack_frame(source.grab_region(grab_y0, self.sensor.y_bot))  # type: ignore[attr-defined]
                    else:
                        if pause_template is not None and (t_cur - last_guard_check) >= 0.85:
                            last_guard_check = t_cur
                            full, t_g = _unpack_frame(grab_fg_fn() if has_fg_grab else source.grab())
                            if full is not None and full.size > 0:
                                if pause_visible(full, pause_template):
                                    pause_seen_at = t_g
                                elif pause_seen_at is not None and (t_g - pause_seen_at) >= guard_lost_s:
                                    stats.exit_reason = "pause_lost"
                                    logger.info("ChartPlayer 检测到演奏画面已结束/切出 (%.1fs)，结束演奏", t_g - pause_seen_at)
                                    break
                        if has_region:
                            frame, t_frame = _unpack_frame(source.grab_region(grab_y0, self.sensor.y_bot))  # type: ignore[attr-defined]
                        else:
                            frame, t_frame = _unpack_frame(source.grab())

                    if frame is None or frame.size == 0:
                        time.sleep(0.002)
                        continue
                    if last_t_frame is not None and abs(t_frame - last_t_frame) <= 1e-7:
                        time.sleep(0.002)
                        continue
                    last_t_frame = t_frame

                    stats.frames += 1
                    early_metrics = None
                    if need_early and self.early_sensor is not None:
                        if frame.shape[0] >= self.sensor.y_bot:
                            main_crop = frame
                            early_crop = frame
                        else:
                            m0 = max(0, self.sensor.y_top - grab_y0)
                            m1 = m0 + self.sensor._roi_h
                            main_crop = frame[m0:m1] if m1 <= frame.shape[0] else frame
                            e0 = max(0, self.early_sensor.y_top - grab_y0)
                            e1 = e0 + self.early_sensor._roi_h
                            early_crop = frame[e0:e1] if e1 <= frame.shape[0] else frame
                        metrics = self.sensor._analyze_crop_detailed(main_crop)
                        early_metrics = self.early_sensor._analyze_crop_detailed(early_crop)
                        obs = self.sync.feed_frame(t_frame, metrics, early_metrics=early_metrics)
                    else:
                        metrics = self.sensor._analyze_crop_detailed(frame)
                        obs = self.sync.feed_frame(t_frame, metrics)
                    if obs:
                        ever_saw_obs = True
                        last_activity = t_frame
                    if self.sync.state.locked:
                        worker.update_clock(locked=True, t0=self.sync.state.t0)
                        if worker.finished and t_frame >= self.sync.state.t0 + self.chart.duration_s + 1.5:
                            stats.exit_reason = "completed"
                            logger.info("ChartPlayer 谱面全部执行完成，正常退出")
                            break
                        if post_lock_yield_s > 0.0 and self.sync.state.confirmed:
                            time.sleep(post_lock_yield_s)
                    else:
                        worker.update_clock(locked=False, t0=0.0)
                        # 空等期基线防污染：尚未出现任何有效观测且无下落轨迹时，若开场暗场/淡入遮罩导致基线偏离稳定空轨，显式重采样基线
                        if not ever_saw_obs:
                            cur_sub = getattr(self.sensor, "_last_sub", None)
                            cur_base = getattr(self.sensor, "_baseline", None)
                            has_falling = (
                                self.sync.has_active_track()
                                or any(m.head_ok and not m.static_head and not m.is_beam for m in metrics)
                                or (
                                    early_metrics is not None
                                    and any(m.head_ok and not m.static_head and not m.is_beam for m in early_metrics)
                                )
                            )
                            if has_falling or cur_sub is None or cur_base is None:
                                idle_still_since = None
                                idle_prev_sub = None if cur_sub is None else cur_sub.copy()
                                idle_prev_sub_t = t_frame
                            elif idle_prev_sub is None or idle_prev_sub.shape != cur_sub.shape:
                                idle_prev_sub = cur_sub.copy()
                                idle_prev_sub_t = t_frame
                            elif (t_frame - idle_prev_sub_t) >= 0.08:
                                motion = float(
                                    np.mean(np.abs(cur_sub.astype(np.int16) - idle_prev_sub.astype(np.int16)))
                                )
                                idle_prev_sub = cur_sub.copy()
                                idle_prev_sub_t = t_frame
                                if motion <= 3.5:
                                    if idle_still_since is None:
                                        idle_still_since = t_frame
                                    still_dur = t_frame - idle_still_since
                                    if (t_frame - last_reseed_t) >= 0.35:
                                        diff_base = np.abs(cur_sub.astype(np.float32) - cur_base)
                                        mean_diff = float(diff_base.mean())
                                        med_diff = float(np.median(diff_base))
                                        static_or_beam = sum(
                                            1 for m in metrics if (m.head_ok and m.static_head) or m.is_beam
                                        )
                                        need_shift_reseed = still_dur >= 0.25 and (
                                            med_diff >= 12.0
                                            or (mean_diff >= 12.0 and med_diff >= 6.0)
                                            or (static_or_beam >= 3 and mean_diff >= 6.0)
                                        )
                                        need_drift_reseed = (
                                            still_dur >= 0.50
                                            and (t_frame - last_reseed_t) >= 0.50
                                            and mean_diff >= 4.0
                                            and med_diff >= 3.0
                                            and not any(m.head_ok or m.hold_rib_ok for m in metrics)
                                        )
                                        if (need_shift_reseed or need_drift_reseed) and self.sensor.reseed_idle_baseline():
                                            if self.early_sensor is not None:
                                                self.early_sensor.reseed_idle_baseline()
                                            last_reseed_t = t_frame
                                            idle_still_since = t_frame
                                            logger.debug(
                                                "ChartPlayer 空等期刷新基线 (still=%.2fs, mean=%.1f, med=%.1f, static=%d)",
                                                still_dur,
                                                mean_diff,
                                                med_diff,
                                                static_or_beam,
                                            )
                                else:
                                    idle_still_since = None
                        if ever_saw_obs and (t_frame - last_activity >= idle_timeout_s):
                            stats.exit_reason = "idle_timeout"
                            logger.info("ChartPlayer 超过 %.1fs 未检测到音符，结束等待", idle_timeout_s)
                            break
        finally:
            guard_stop.set()
            if guard_thread is not None and guard_thread.is_alive():
                guard_thread.join(timeout=1.0)
            worker.stop_and_join()
            if gc_disabled_by_run and gc_was_enabled:
                gc.enable()

        elapsed = max(1e-6, now() - t_start)
        stats.fps = stats.frames / elapsed
        stats.actions_sent = worker.actions_sent
        stats.actions_skipped_late = worker.actions_skipped_late
        stats.max_late_ms, stats.mean_late_ms = worker.late_stats()
        stats.first_action_late_ms = float(
            getattr(worker, "first_action_late_ms", worker._late_samples_ms[0] if worker._late_samples_ms else 0.0)
        )
        stats.sync_summary = self.sync.summary()
        wait_s = float(stats.sync_summary.get("armed_to_first_obs_s", -1.0))
        first_lead_ms = float(stats.sync_summary.get("first_lock_lead_ms", 0.0))
        false_resets = int(stats.sync_summary.get("false_locks_reset", 0))
        mean_sgn_ms = float(stats.sync_summary.get("signed_mean_ms", 0.0))
        med_sgn_ms = float(stats.sync_summary.get("signed_median_ms", 0.0))
        wait_part = f" | 等首拍 {wait_s:.2f}s" if wait_s >= 0.0 else ""
        late_part = (
            f" | 最大调度延迟 {stats.max_late_ms:.1f}ms（首键 {stats.first_action_late_ms:.1f}ms）"
            if stats.actions_sent > 0
            else ""
        )
        logger.info(
            "看谱演奏完成：%.1f FPS | 发键 %d（迟到跳过 %d）%s%s | 首拍预锁 %.1fms | "
            "对拍误差 p50=%.2fms p95=%.2fms | 均值偏置 %+.2fms / 中位 %+.2fms | 漂移 %+.1fms（误锁 %d / 恢复 %d）",
            stats.fps,
            stats.actions_sent,
            stats.actions_skipped_late,
            wait_part,
            late_part,
            first_lead_ms,
            float(stats.sync_summary.get("abs_err_p50_ms", 0.0)),
            float(stats.sync_summary.get("abs_err_p95_ms", 0.0)),
            mean_sgn_ms,
            med_sgn_ms,
            float(stats.sync_summary.get("t0_drift_ms", 0.0)),
            false_resets,
            int(stats.sync_summary.get("lost_sync_recoveries", 0)),
        )
        if false_resets > 0 or first_lead_ms < 0.0:
            logger.debug(
                "ChartPlayer 开局观测诊断 (wait_s=%.3f, first_lead_ms=%.1f, false_resets=%d)：%s",
                wait_s,
                first_lead_ms,
                false_resets,
                stats.sync_summary.get("opening_obs_diag", []),
            )
        logger.debug("ChartPlayer 同步明细：%s", stats.sync_summary)
        return stats


def verify_offline_recording(
    npz_path: str | Path,
    chart: Chart,
    *,
    avi_path: str | Path | None = None,
    vision_params: VisionPlayParams | None = None,
    touch_params: TouchParams | None = None,
) -> dict[str, Any]:
    """用现成的 125 FPS 条带录像（``.npz`` + ``.avi``）零成本离线验证 VisualSync 首拍锁定与全曲对拍精度。"""
    npz_p = Path(npz_path)
    data = np.load(str(npz_p), allow_pickle=True)
    timestamps = np.asarray(data["timestamps"], dtype=np.float64)
    meta = json.loads(str(data["meta_json"]))

    w = int(meta["width"])
    h = int(meta["height"])
    note_speed = float(meta.get("note_speed", 10.0))

    if avi_path is None:
        cand = npz_p.with_suffix(".avi")
        avi_p = cand if cand.exists() else Path(str(meta.get("video", "")))
    else:
        avi_p = Path(avi_path)
    if not avi_p.exists():
        raise FileNotFoundError(f"找不到配套录像文件：{avi_p}")

    geo = Geometry(w, h)
    vp = vision_params or VisionPlayParams()
    tp = touch_params or TouchParams()
    sensor = VisionPlayer(
        geo,
        vp,
        tp,
        backend=_KeyboardSensorStub(),  # type: ignore[arg-type]
        record_only=True,
        offset_ms=0.0,
        note_speed=note_speed,
    )
    sync = VisualSync(
        chart,
        judge_y=geo.judge_y,
        y_mid=float(sensor.y_mid),
        y_bot=float(sensor.y_bot),
        init_v_px_ms=sensor._init_v_px_ms,
        height_px=h,
    )

    cap = cv2.VideoCapture(str(avi_p))
    full_buf = np.zeros((sensor._roi_h, w, 3), dtype=np.uint8)
    frames_read = 0
    try:
        for idx in range(len(timestamps)):
            ok, sub = cap.read()
            if not ok:
                break
            frames_read += 1
            t_frame = float(timestamps[idx])
            up = cv2.resize(sub, (sensor._xw, sensor._roi_h), interpolation=cv2.INTER_NEAREST)
            full_buf[:, sensor._x0 : sensor._x1] = up
            metrics = sensor._analyze_crop_detailed(full_buf)
            sync.feed_frame(t_frame, metrics)
    finally:
        cap.release()

    # 计算全曲事后真值 t0_oracle 与开歌前 15s 局部真值 t0_oracle_early，区分首拍锁定误差与全曲时钟缓漂
    all_t0_samples = [m.t_obs - m.t_chart for m in sync.matches if abs(m.err_ms) <= 25.0]
    early_t0_samples = [m.t_obs - m.t_chart for m in sync.matches if abs(m.err_ms) <= 25.0 and m.t_chart <= 20.0]
    t0_oracle = float(np.median(all_t0_samples)) if all_t0_samples else 0.0
    t0_oracle_early = float(np.median(early_t0_samples)) if early_t0_samples else t0_oracle

    # 首拍预锁误差 & 确认锁定误差（分别对比开歌局部真值 t0_oracle_early）
    first_prov = next((m for m in sync.matches if m.phase == "provisional"), None)
    prov_lock_err_ms = (
        round((first_prov.t0_after - t0_oracle_early) * 1000.0, 2)
        if first_prov is not None and all_t0_samples
        else 0.0
    )
    confirm_lock_err_ms = (
        round((sync.state.lock_t0_initial - t0_oracle_early) * 1000.0, 2)
        if sync.state.locked and all_t0_samples
        else 0.0
    )

    # 分时段统计（前/中/后）误差，检验变速与漂移跟踪效果
    eval_matches = [m for m in sync.matches if m.phase in ("pll", "eval")]
    dur = max(1.0, chart.duration_s)
    early_e = [m.err_ms for m in eval_matches if m.t_chart < dur * 0.33]
    mid_e = [m.err_ms for m in eval_matches if dur * 0.33 <= m.t_chart < dur * 0.67]
    late_e = [m.err_ms for m in eval_matches if m.t_chart >= dur * 0.67]

    def _med(xs: list[float]) -> float:
        return round(float(np.median(xs)), 2) if xs else 0.0

    plan = compile_6key_plan(chart, tap_hold_s=max(0.016, float(tp.tap_hold_ms) / 1000.0))
    summary = sync.summary()
    return {
        "recording": str(npz_p),
        "frames": frames_read,
        "resolution": f"{w}x{h}",
        "note_speed": note_speed,
        "music_id": chart.music_id,
        "difficulty": chart.difficulty,
        "header_fc_note_count": chart.header_fc_count,
        "computed_note_count": chart.computed_note_count,
        "note_count_exact_match": chart.header_fc_count == chart.computed_note_count,
        "t0_oracle": round(t0_oracle, 5),
        "t0_oracle_early": round(t0_oracle_early, 5),
        "provisional_lock_err_ms": prov_lock_err_ms,
        "confirmed_lock_err_ms": confirm_lock_err_ms,
        "sync": summary,
        "segment_median_err_ms": {
            "early": _med(early_e),
            "mid": _med(mid_e),
            "late": _med(late_e),
        },
        "plan_stats": plan.stats,
    }
