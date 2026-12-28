"""实时视觉下落式音符检测与自动打歌器（VisionPlayer）。

根据游戏画面判定区下落音符实时检测并自动游玩任意难度的 hololive Dreams 歌曲。"""

from __future__ import annotations

import heapq
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ..config import TouchParams, VisionPlayParams
from ..device.base import FrameSource, TouchBackend
from ..geometry import Geometry, Span
from .clock import high_resolution_timer, now, raised_thread_priority
from .guard import pause_roi_rect, pause_visible, pause_visible_roi

logger = logging.getLogger(__name__)

NUM_LANES = 6


@dataclass
class VisionStats:
    frames: int = 0
    taps: int = 0
    flicks: int = 0
    holds: int = 0
    duration_s: float = 0.0

    @property
    def fps(self) -> float:
        return self.frames / self.duration_s if self.duration_s > 0 else 0.0

    @property
    def hold_ticks(self) -> int:
        return self.holds


@dataclass
class _LaneState:
    active: bool = False
    holding: bool = False
    is_flick: bool = False
    down_at: float = 0.0
    release_at: float = 0.0
    last_trigger_at: float = -10.0
    est_hit_at: float = -10.0
    last_was_flick: bool = False
    last_hold_rib: bool = False
    finger: int = -1
    cur_lane: int = 0
    note_latched: bool = False
    prev_bar_row: int = 10_000
    track_y: float | None = None
    track_t: float | None = None
    last_bot_y: float | None = None
    track_fresh: bool = False
    last_hold_end_at: float = -10.0
    last_nonhold_tap_at: float = -10.0
    last_solid_bridge_left: bool = False
    last_solid_bridge_right: bool = False
    hold_down_sched_at: float = 0.0
    hold_down_t: float = 0.0
    bridged_until: float = -10.0
    static_frames: int = 0
    static_since: float = 0.0
    hold_miss_frames: int = 0
    hold_miss_since: float = 0.0
    last_slide_from_lane: int = -1
    last_slide_at: float = -10.0
    pending_clipped: bool = False
    pending_was_bot_unclipped: bool = False
    pending_hold_s: float | None = None
    pending_down_t: float = 0.0
    pending_bot_y: float = 0.0
    pending_is_hold: bool = False


@dataclass
class _LaneAnalysis:
    head_score: float = 0.0
    rib_score: float = 0.0
    is_flick: bool = False
    is_accent: bool = False
    head_ok: bool = False
    hold_rib_ok: bool = False
    gold_sustain_ok: bool = False
    hold_tail_ok: bool = False
    hold_lower_ok: bool = False
    hold_bridge_ok: bool = False
    is_green_head: bool = False
    bar_row: int = 0
    bar_center_y: float = 0.0
    bar_bot_y: float = 0.0
    actual_bar_top_y: float = 0.0
    bar_gap: bool = False
    tail_flick: bool = False
    chevron_tail: bool = False
    is_beam: bool = False
    full_green_beam: bool = False
    unclipped: bool = False
    bot_unclipped: bool = False
    bridge_left: bool = False
    bridge_right: bool = False
    solid_bridge_left: bool = False
    solid_bridge_right: bool = False
    static_head: bool = False
    is_blue_tap: bool = False


class _TouchWorker:
    """高优先级异步触控调度线程：独立执行多步平滑 Flick、短按 Tap 与长条迁移，不阻塞抓帧循环。"""

    def __init__(self, backend: TouchBackend, touch_params: TouchParams) -> None:
        self.backend = backend
        self.tp = touch_params
        self._kb_mode = bool(getattr(backend, "is_keyboard_lanes", False))
        self.max_fingers = NUM_LANES if self._kb_mode else max(NUM_LANES, int(touch_params.max_fingers))
        self._cv = threading.Condition()
        self._heap: list[tuple[float, int, str, int, int, int, int]] = []
        self._seq = 0
        self._next_token = 1
        self._finger_token: dict[int, int] = {}
        self._finger_busy_until: dict[int, float] = {}
        self._held_fingers: set[int] = set()
        self._pending_tap_fingers: set[int] = set()
        self._finger_tap_at: dict[int, float] = {}
        self._superseded_tap_toks: set[int] = set()
        self._cancelled_toks: set[int] = set()
        self._kb_handover_prev: dict[int, tuple[int, int, float, float]] = {}
        self._pending_release_all = False
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="VisionTouchWorker", daemon=True)
        self._thread.start()

    def _alloc_finger_locked(self, preferred_lane: int, start_at: float) -> int:
        if self._kb_mode:
            # PC 6 键模式严格绑定物理轨道键位 0..5，绝不溢出到 >=6（会退化成鼠标点击）或借用邻轨键位
            return max(0, min(NUM_LANES - 1, int(preferred_lane)))
        if (
            preferred_lane not in self._held_fingers
            and self._finger_busy_until.get(preferred_lane, -1.0) <= start_at
        ):
            return preferred_lane
        for f in range(NUM_LANES, self.max_fingers):
            if f not in self._held_fingers and self._finger_busy_until.get(f, -1.0) <= start_at:
                return f
        for f in range(self.max_fingers):
            if f not in self._held_fingers and self._finger_busy_until.get(f, -1.0) <= start_at:
                return f
        candidates = [f for f in range(self.max_fingers) if f not in self._held_fingers]
        if candidates:
            return min(candidates, key=lambda f: self._finger_busy_until.get(f, -1.0))
        return preferred_lane

    def _prepare_kb_retrigger_locked(self, finger: int, start_at: float) -> float:
        """PC 键盘模式同轨连打保护：若上次按键仍在按下/待抬起，先在按下前 ≥8ms 强制抬起，防止 Unity 吞 KeyDown。"""
        busy_until = self._finger_busy_until.get(finger, -1.0)
        if busy_until <= start_at and finger not in self._held_fingers and finger not in self._pending_tap_fingers:
            return start_at
        old_tok = self._finger_token.get(finger, -1)
        if old_tok >= 0:
            self._superseded_tap_toks.add(old_tok)
        self._pending_tap_fingers.discard(finger)
        self._held_fingers.discard(finger)
        gap_s = 0.011  # 约 11ms 释放间隔（10~12ms），确保 Unity InputSystem 收到完整 Up -> Down 边沿且旧长条按到最后一刻
        cur_t = now()
        if start_at >= cur_t + gap_s:
            up_at = start_at - gap_s
            eff_start = start_at
        else:
            up_at = cur_t
            eff_start = cur_t + gap_s
        rel_tok = self._next_token
        self._next_token += 1
        self._push_locked(up_at, "up", finger, 0, 0, rel_tok)
        return eff_start

    def _push_locked(self, at: float, op: str, finger: int, x: int, y: int, tok: int) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (at, self._seq, op, finger, x, y, tok))

    def schedule_tap(self, lane: int, tx: int, ty: int, start_at: float, hold_s: float) -> int:
        with self._cv:
            finger = self._alloc_finger_locked(lane, start_at)
            if self._kb_mode:
                start_at = self._prepare_kb_retrigger_locked(finger, start_at)
            tok = self._next_token
            self._next_token += 1
            self._finger_token[finger] = tok
            self._pending_tap_fingers.add(finger)
            self._finger_tap_at[finger] = start_at
            self._finger_busy_until[finger] = max(self._finger_busy_until.get(finger, -1.0), start_at + hold_s + 0.002)
            self._push_locked(start_at, "down", finger, tx, ty, tok)
            self._push_locked(start_at + hold_s, "up", finger, 0, 0, tok)
            self._cv.notify()
            return finger

    def reschedule_pending_down(self, finger: int, new_start_at: float, hold_s: float | None = None) -> bool:
        """若指定手指的待发按下事件仍在调度堆中未执行，则用下一帧未截断坐标精确改期（已发键则安全无操作）。"""
        if finger < 0:
            return False
        with self._cv:
            old_tok = self._finger_token.get(finger, -1)
            if old_tok < 0 or old_tok in self._cancelled_toks:
                return False
            found_item: tuple[float, int, str, int, int, int, int] | None = None
            for item in self._heap:
                if item[2] == "down" and item[3] == finger and item[6] == old_tok:
                    found_item = item
                    break
            if found_item is None:
                return False
            old_at, _seq, _op, _f, tx, ty, _tok = found_item
            eff_start = max(now(), new_start_at)
            if self._kb_mode and eff_start < old_at:
                # 负向提前保护：若同物理键位堆中仍有前一颗音符尚未执行的有效 up，
                # 将提前下界钳位至 latest_prev_up + 8ms，防止新 down 插到旧 up 之前被提前抬键
                latest_prev_up = -1.0
                for item in self._heap:
                    it_at, _s, it_op, it_f, _x, _y, it_tok = item
                    if (
                        it_f == finger
                        and it_op == "up"
                        and it_tok != old_tok
                        and it_tok not in self._cancelled_toks
                        and it_tok not in self._superseded_tap_toks
                    ):
                        if it_at > latest_prev_up:
                            latest_prev_up = it_at
                if latest_prev_up >= 0.0:
                    eff_start = min(old_at, max(eff_start, latest_prev_up + 0.011))
            if abs(eff_start - old_at) < 0.0025:
                return False
            self._cancelled_toks.add(old_tok)
            new_tok = self._next_token
            self._next_token += 1
            self._finger_token[finger] = new_tok
            self._push_locked(eff_start, "down", finger, tx, ty, new_tok)
            if hold_s is not None:
                self._pending_tap_fingers.add(finger)
                self._finger_tap_at[finger] = eff_start
                self._finger_busy_until[finger] = eff_start + hold_s + 0.002
                self._push_locked(eff_start + hold_s, "up", finger, 0, 0, new_tok)
            else:
                self._held_fingers.add(finger)
                self._finger_busy_until[finger] = float("inf")
            self._cv.notify()
            return True

    def _push_flick_tail_locked(
        self,
        finger: int,
        tx: int,
        ty: int,
        start_at: float,
        dy: int,
        duration_s: float,
        steps: int,
        tok: int,
    ) -> None:
        steps = max(2, steps)
        dur = max(0.032, duration_s)
        settle_s = 0.004
        self._finger_busy_until[finger] = max(
            self._finger_busy_until.get(finger, -1.0), start_at + dur + settle_s + 0.002
        )
        move_span = dur - settle_s
        for i in range(1, steps + 1):
            cur_y = max(0, int(round(ty - dy * (i / steps))))
            t_step = start_at + move_span * (i / steps)
            self._push_locked(t_step, "move", finger, tx, cur_y, tok)
        self._push_locked(start_at + dur, "up", finger, 0, 0, tok)

    def schedule_flick(
        self,
        lane: int,
        tx: int,
        ty: int,
        start_at: float,
        dy: int,
        duration_s: float,
        steps: int,
    ) -> int:
        if self._kb_mode:
            # PC 端滑键直接判定为对应轨道点击：跳过 44ms 虚拟滑动，保持利落短按便于高密连打
            return self.schedule_tap(lane, tx, ty, start_at, max(0.016, self.tp.tap_hold_ms / 1000.0))
        with self._cv:
            finger = self._alloc_finger_locked(lane, start_at)
            tok = self._next_token
            self._next_token += 1
            self._finger_token[finger] = tok
            self._push_locked(start_at, "down", finger, tx, ty, tok)
            self._push_flick_tail_locked(finger, tx, ty, start_at, dy, duration_s, steps, tok)
            self._cv.notify()
            return finger

    def upgrade_flick(
        self,
        finger: int,
        lane: int,
        tx: int,
        ty: int,
        start_at: float,
        dy: int,
        duration_s: float,
        steps: int,
    ) -> int:
        """将刚触发的待执行 Tap 原地升级为 Flick（取消其普通 up 并接续平滑上划）。"""
        if self._kb_mode:
            # PC 端滑键即点击：若该轨点击已在队列/刚触发，直接复用，不额外延长按键占用时间
            with self._cv:
                if finger == lane and finger in self._pending_tap_fingers:
                    return finger
            return self.schedule_tap(lane, tx, ty, start_at, max(0.016, self.tp.tap_hold_ms / 1000.0))
        with self._cv:
            if finger >= 0 and finger in self._pending_tap_fingers:
                old_tok = self._finger_token.get(finger, -1)
                if old_tok >= 0:
                    self._superseded_tap_toks.add(old_tok)
                    self._pending_tap_fingers.discard(finger)
                    tap_at = max(now(), self._finger_tap_at.pop(finger, start_at))
                    new_tok = self._next_token
                    self._next_token += 1
                    self._finger_token[finger] = new_tok
                    self._push_flick_tail_locked(finger, tx, ty, tap_at, dy, duration_s, steps, new_tok)
                    self._cv.notify()
                    return finger
            f = self._alloc_finger_locked(lane, start_at)
            tok = self._next_token
            self._next_token += 1
            self._finger_token[f] = tok
            self._push_locked(start_at, "down", f, tx, ty, tok)
            self._push_flick_tail_locked(f, tx, ty, start_at, dy, duration_s, steps, tok)
            self._cv.notify()
            return f

    def start_hold(self, lane: int, tx: int, ty: int, start_at: float) -> int:
        with self._cv:
            finger = self._alloc_finger_locked(lane, start_at)
            if self._kb_mode:
                start_at = self._prepare_kb_retrigger_locked(finger, start_at)
            tok = self._next_token
            self._next_token += 1
            self._finger_token[finger] = tok
            self._held_fingers.add(finger)
            self._finger_busy_until[finger] = float("inf")
            self._push_locked(start_at, "down", finger, tx, ty, tok)
            self._cv.notify()
            return finger

    def _flush_kb_handover_before_locked(self, finger: int, before_at: float) -> float:
        """若新轨刚由斜滑换轨接棒且原轨 45ms 延迟松手尚未到期，提前在 before_at 之前抬起原轨，防止短尾滑倒序粘连。"""
        prev = self._kb_handover_prev.pop(finger, None)
        if not self._kb_mode or prev is None:
            return before_at
        old_f, old_tok, down_at, old_rel_at = prev
        if old_rel_at < before_at or self._finger_token.get(old_f) != old_tok:
            return before_at
        self._superseded_tap_toks.add(old_tok)
        early_up_at = min(before_at - 0.004, max(down_at + 0.004, (down_at + before_at) * 0.5))
        if early_up_at <= down_at:
            early_up_at = down_at + 0.002
        eff_before = max(before_at, early_up_at + 0.002)
        early_tok = self._next_token
        self._next_token += 1
        self._finger_token[old_f] = early_tok
        self._finger_busy_until[old_f] = early_up_at + 0.002
        self._push_locked(early_up_at, "up", old_f, 0, 0, early_tok)
        return eff_before

    def move_hold(self, finger: int, tx: int, ty: int, at: float, target_lane: int | None = None) -> int:
        if finger < 0:
            return finger
        with self._cv:
            tok = self._finger_token.get(finger, -1)
            if tok < 0 or finger not in self._held_fingers:
                return finger
            if self._kb_mode and target_lane is not None:
                new_f = max(0, min(NUM_LANES - 1, int(target_lane)))
                if new_f == finger:
                    return finger
                # PC 键盘斜滑换轨：先按下目标轨再延迟 45ms 抬起原轨，覆盖折点过判定线的完整窗口，防止过早松手出 BAD FAST
                down_at = self._prepare_kb_retrigger_locked(new_f, at)
                down_at = self._flush_kb_handover_before_locked(finger, down_at)
                new_tok = self._next_token
                self._next_token += 1
                self._finger_token[new_f] = new_tok
                self._held_fingers.add(new_f)
                self._finger_busy_until[new_f] = float("inf")
                self._push_locked(down_at, "down", new_f, tx, ty, new_tok)
                self._held_fingers.discard(finger)
                rel_at = down_at + 0.045
                self._finger_busy_until[finger] = rel_at + 0.002
                self._push_locked(rel_at, "up", finger, 0, 0, tok)
                self._kb_handover_prev[new_f] = (finger, tok, down_at, rel_at)
                self._cv.notify()
                return new_f
            self._push_locked(at, "move", finger, tx, ty, tok)
            self._cv.notify()
            return finger

    def upgrade_hold(self, finger: int, lane: int, tx: int, ty: int, at: float) -> int:
        """将刚按下的 Tap 触点原地升级为长按（保留尚未执行的 down，仅取消其对应 up）。"""
        with self._cv:
            if finger >= 0 and finger in self._pending_tap_fingers:
                tok = self._finger_token.get(finger, -1)
                if tok >= 0:
                    self._superseded_tap_toks.add(tok)
                    self._pending_tap_fingers.discard(finger)
                    self._held_fingers.add(finger)
                    self._finger_busy_until[finger] = float("inf")
                    self._cv.notify()
                    return finger
            f = self._alloc_finger_locked(lane, at)
            if self._kb_mode:
                at = self._prepare_kb_retrigger_locked(f, at)
            tok = self._next_token
            self._next_token += 1
            self._finger_token[f] = tok
            self._held_fingers.add(f)
            self._finger_busy_until[f] = float("inf")
            self._push_locked(at, "down", f, tx, ty, tok)
            self._cv.notify()
            return f

    def release_hold(self, finger: int, at: float) -> None:
        if finger < 0:
            return
        with self._cv:
            tok = self._finger_token.get(finger, -1)
            eff_at = self._flush_kb_handover_before_locked(finger, at)
            self._held_fingers.discard(finger)
            self._finger_busy_until[finger] = eff_at + 0.002
            if tok >= 0:
                self._push_locked(eff_at, "up", finger, 0, 0, tok)
            self._cv.notify()

    def flick_release_hold(
        self,
        finger: int,
        tx: int,
        ty: int,
        at: float,
        dy: int,
        duration_s: float,
        steps: int,
    ) -> None:
        if finger < 0:
            return
        if self._kb_mode:
            # PC 键盘长条尾滑：按时精准抬起即可，无需 44ms 虚拟上划拖慢抬手时机
            self.release_hold(finger, at)
            return
        steps = max(2, steps)
        dur = max(0.032, duration_s)
        settle_s = 0.004
        move_span = dur - settle_s
        with self._cv:
            tok = self._finger_token.get(finger, -1)
            if tok < 0:
                return
            self._held_fingers.discard(finger)
            # 必须覆盖 start_hold/upgrade_hold 写入的 inf 占用时间，否则释放后的手指将永久锁死并在后续复用碰撞
            self._finger_busy_until[finger] = at + dur + settle_s + 0.002
            for i in range(1, steps + 1):
                cur_y = max(0, int(round(ty - dy * (i / steps))))
                t_step = at + move_span * (i / steps)
                self._push_locked(t_step, "move", finger, tx, cur_y, tok)
            self._push_locked(at + dur, "up", finger, 0, 0, tok)
            self._cv.notify()

    def cancel_all(self) -> None:
        with self._cv:
            for item in self._heap:
                self._cancelled_toks.add(item[6])
            self._heap.clear()
            for f, tok in list(self._finger_token.items()):
                self._cancelled_toks.add(tok)
                self._finger_token[f] = self._next_token
                self._next_token += 1
            self._held_fingers.clear()
            self._pending_tap_fingers.clear()
            self._finger_tap_at.clear()
            self._superseded_tap_toks.clear()
            self._kb_handover_prev.clear()
            self._finger_busy_until.clear()
            self._pending_release_all = True
            self._cv.notify()

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._heap.clear()
            self._held_fingers.clear()
            self._pending_tap_fingers.clear()
            self._finger_tap_at.clear()
            self._superseded_tap_toks.clear()
            self._cancelled_toks.clear()
            self._kb_handover_prev.clear()
            self._cv.notify_all()
        self._thread.join(timeout=0.6)

    def _loop(self) -> None:
        with raised_thread_priority():
            while True:
                batch: list[tuple[str, int, int, int]] = []
                do_release_all = False
                with self._cv:
                    while not self._stop and not self._heap and not self._pending_release_all:
                        self._cv.wait(timeout=0.05)
                    if self._stop:
                        return
                    if self._pending_release_all:
                        self._pending_release_all = False
                        do_release_all = True
                    else:
                        cur_t = now()
                        head_t = self._heap[0][0]
                        if head_t > cur_t + 0.0005:
                            self._cv.wait(timeout=head_t - cur_t)
                            continue
                        cur_t = now()
                        while self._heap and self._heap[0][0] <= cur_t + 0.0008:
                            _at, _seq, op, finger, x, y, tok = heapq.heappop(self._heap)
                            if tok in self._cancelled_toks:
                                continue
                            if op == "up":
                                if tok in self._superseded_tap_toks:
                                    self._superseded_tap_toks.discard(tok)
                                    continue
                                self._pending_tap_fingers.discard(finger)
                            batch.append((op, finger, x, y))
                if do_release_all:
                    try:
                        self.backend.release_all()
                    except Exception:
                        logger.debug("视觉触控线程释放失败", exc_info=True)
                if batch:
                    try:
                        for op, finger, x, y in batch:
                            if op == "down":
                                self.backend.down(finger, x, y)
                            elif op == "move":
                                self.backend.move(finger, x, y)
                            elif op == "up":
                                self.backend.up(finger)
                        self.backend.flush()
                    except Exception:
                        logger.debug("视觉触控线程发送失败", exc_info=True)


class VisionPlayer:
    """基于实时视觉检测的 6 轨下落式音游自动演奏器。"""

    def __init__(
        self,
        geometry: Geometry,
        vision_params: VisionPlayParams,
        touch_params: TouchParams,
        backend: TouchBackend | None = None,
        record_only: bool = False,
        offset_ms: float = 0.0,
        note_speed: float = 5.0,
        trace_hook: Callable[[np.ndarray, float, list[_LaneAnalysis], list[dict[str, Any]]], None] | None = None,
    ) -> None:
        self.geo = geometry
        self.vp = vision_params
        self.tp = touch_params
        self.backend = backend
        self.record_only = record_only
        self.offset_ms = offset_ms
        self.note_speed = max(1.0, float(note_speed))
        self.trace_hook = trace_hook
        self._last_sub: np.ndarray | None = None
        self.last_stats = VisionStats()

        jy = geometry.judge_y
        self.y_top = max(0, int(round(jy * (1.0 - vision_params.lookahead_top))))
        max_safe_y_bot = int(round(jy - 0.035 * geometry.height))
        raw_y_bot = int(round(jy * (1.0 - vision_params.lookahead_bottom)))
        self.y_bot = max(self.y_top + 16, min(raw_y_bot, max_safe_y_bot))
        self.y_mid = (self.y_top + self.y_bot) // 2
        self._roi_h = self.y_bot - self.y_top
        self._mid_idx = max(1, self.y_mid - self.y_top)
        self._y_scale = max(0.25, geometry.height / 720.0)

        # 预计算每条轨道在检测窗口内的像素列范围与点击坐标
        self.lane_spans = [Span.from_lane(i, 1) for i in range(NUM_LANES)]
        self.lane_touch_x = [int(round(geometry.x_at(sp.center))) for sp in self.lane_spans]
        self.touch_y = int(round(geometry.touch_y))

        self.lane_cols_head: list[tuple[int, int]] = []
        self.lane_cols_Ribbon: list[tuple[int, int]] = []
        y_head_center = (self.y_mid + self.y_bot) / 2.0
        y_rib_center = (self.y_top + self.y_mid) / 2.0
        for sp in self.lane_spans:
            self.lane_cols_head.append(geometry.row_range(sp, y_head_center, shrink=0.18))
            self.lane_cols_Ribbon.append(geometry.row_range(sp, y_rib_center, shrink=0.22))

        x0 = min(min(hx0 for hx0, _ in self.lane_cols_head), min(rx0 for rx0, _ in self.lane_cols_Ribbon))
        x1 = max(max(hx1 for _, hx1 in self.lane_cols_head), max(rx1 for _, rx1 in self.lane_cols_Ribbon))
        self._x0 = max(0, x0)
        self._x1 = min(geometry.width, x1)
        self._xw = max(1, self._x1 - self._x0)

        self._head_bounds = [(hx0 - self._x0, hx1 - self._x0) for hx0, hx1 in self.lane_cols_head]
        self._rib_bounds = [(rx0 - self._x0, rx1 - self._x0) for rx0, rx1 in self.lane_cols_Ribbon]
        self._lane_upd_bounds = [
            (min(hx0, rx0) - self._x0, max(hx1, rx1) - self._x0)
            for (hx0, hx1), (rx0, rx1) in zip(self.lane_cols_head, self.lane_cols_Ribbon)
        ]

        # 任意 16:9 分辨率（720p/900p/1080p/1440p/4K）统一规约到等效 360p 工作网格：
        # - 720p(::2)、1080p(::3)、1440p(::4)、4K(::6) 走零拷贝整数步进切片；
        # - 其它非整倍数 16:9 窗口（如 1600x900/1366x768）走 INTER_AREA 缩放，保持所有像素阈值完全分辨率无关。
        if geometry.height >= 720 and geometry.height % 360 == 0 and geometry.width % 640 == 0:
            self._fast_stride = geometry.height // 360
            self._sub_h = (self._roi_h + self._fast_stride - 1) // self._fast_stride
            self._sub_w = (self._xw + self._fast_stride - 1) // self._fast_stride
        else:
            self._fast_stride = 0
            self._sub_h = max(16, int(round(self._roi_h / (2.0 * self._y_scale))))
            self._sub_w = max(32, int(round(self._xw / (2.0 * self._y_scale))))
        self._sx = self._sub_w / max(1, self._xw)
        self._sy = self._sub_h / max(1, self._roi_h)
        self._inv_sy = float(self._fast_stride) if self._fast_stride > 0 else (self._roi_h / max(1, self._sub_h))

        def _scale_span(a: int, b: int) -> tuple[int, int]:
            if self._fast_stride > 0:
                s0 = a // self._fast_stride
                s1 = max(s0 + 1, b // self._fast_stride)
            else:
                s0 = int(round(a * self._sx))
                s1 = max(s0 + 1, int(round(b * self._sx)))
            return max(0, min(self._sub_w - 1, s0)), max(1, min(self._sub_w, s1))

        self._head_bounds_sub = [_scale_span(a, b) for a, b in self._head_bounds]
        self._rib_bounds_sub = [_scale_span(a, b) for a, b in self._rib_bounds]
        self._lane_upd_bounds_sub = [_scale_span(a, b) for a, b in self._lane_upd_bounds]
        # 5 条跨轨中缝检测带（L0.5..L4.5），专门捕获骑在两轨分界线上的半轨偏移单键/滑键，消除分界盲区漏判
        self._seam_bounds_sub: list[tuple[int, int]] = []
        for seam in range(NUM_LANES - 1):
            seam_center = (seam + 1) * 4.0
            sx0_r, sx1_r = geometry.row_range(Span(seam_center - 1.0, seam_center + 1.0), y_head_center, shrink=0.0)
            self._seam_bounds_sub.append(_scale_span(sx0_r - self._x0, sx1_r - self._x0))

        # 依据游戏内「音符显示时间 = max(250, (12 - speed) * 500) ms」实测规律估算判定线附近下落速度（px/ms）：
        # speed=9.0(1500ms)->0.966 px/ms@720p, speed=10.0(1000ms)->1.47 px/ms@720p，严格反比于 (12 - speed)
        _disp_units = max(0.5, 12.0 - float(self.note_speed))
        self._init_v_px_ms = max(
            0.22 * self._y_scale,
            min(4.5 * self._y_scale, (2.92 / _disp_units) * self._y_scale),
        )
        self._est_v_px_ms = self._init_v_px_ms
        self._ema_dt_s = 0.0185
        self._ema_dt_init = False
        self._prev_frame_t: float | None = None
        self._baseline: np.ndarray | None = None
        self._prev_sub_i16: np.ndarray | None = None
        self._lanes = [_LaneState(cur_lane=i) for i in range(NUM_LANES)]

    def reset(self) -> None:
        self._baseline = None
        self._last_sub = None
        self._prev_sub_i16 = None
        self._lanes = [_LaneState(cur_lane=i) for i in range(NUM_LANES)]
        self._est_v_px_ms = self._init_v_px_ms
        self._ema_dt_s = 0.0185
        self._ema_dt_init = False
        self._prev_frame_t = None

    def reseed_idle_baseline(self) -> bool:
        """显式将最近一帧空轨工作网格刷新为背景基线（仅供 ChartPlayer 开局空等期防暗场/遮罩污染调用）。"""
        if self._last_sub is None:
            return False
        self._baseline = self._last_sub.astype(np.float32)
        self._prev_sub_i16 = self._last_sub.astype(np.int16)
        return True

    def _timing_shift_ms(self) -> float:
        return (28.0 - float(self.vp.lead_ms)) + float(self.offset_ms)

    def _trig_idx(self) -> int:
        if bool(getattr(self.backend, "is_keyboard_lanes", False)):
            # PC 异步键盘模式由 _TouchWorker 按精确 arrive_s + shift_s 调度按下时刻，
            # 检测带固定从 mid_idx 开始以保留完整前瞻高度，避免调小 lead_ms / 调大 offset_ms 时压缩触发窗
            return self._mid_idx
        head_h = self._roi_h - self._mid_idx
        shift_ms = self._timing_shift_ms()
        base_off = int(round(head_h * 0.42))
        margin = max(4, int(round(8 * self._y_scale)))
        if shift_ms >= 0.0:
            offset_px = min(max(0, head_h - margin * 2), base_off)
        else:
            advance_px = int(round((-shift_ms) * 0.65 * self._y_scale))
            offset_px = max(0, min(max(0, head_h - margin * 2), base_off - advance_px))
        return max(self._mid_idx, min(self._roi_h - margin, self._mid_idx + offset_px))

    def _analyze_crop_detailed(self, crop_roi: np.ndarray) -> list[_LaneAnalysis]:
        if crop_roi.shape[0] >= self.y_bot:
            raw_sub = crop_roi[self.y_top : self.y_bot, self._x0 : self._x1]
        else:
            raw_sub = crop_roi[:, self._x0 : self._x1]

        # 规约至等效 360p 工作网格，任意 16:9 分辨率下均保持 < 1ms CPU 开销且像素阈值严格一致
        if self._fast_stride > 0:
            sub = raw_sub[:: self._fast_stride, :: self._fast_stride]
        else:
            sub = cv2.resize(raw_sub, (self._sub_w, self._sub_h), interpolation=cv2.INTER_AREA)
        self._last_sub = sub
        sub_i16 = sub.astype(np.int16)
        if self._baseline is None or self._baseline.shape != sub.shape:
            self._baseline = sub.astype(np.float32)
            self._prev_sub_i16 = sub_i16
            return [_LaneAnalysis() for _ in range(NUM_LANES)]

        frame_diff = (
            np.abs(sub_i16 - self._prev_sub_i16)
            if (self._prev_sub_i16 is not None and self._prev_sub_i16.shape == sub_i16.shape)
            else None
        )

        b_u = sub[:, :, 0]
        g_u = sub[:, :, 1]
        r_u = sub[:, :, 2]
        bright = np.maximum(b_u, np.maximum(g_u, r_u))

        b_ch = b_u.astype(np.int16)
        g_ch = g_u.astype(np.int16)
        r_ch = r_u.astype(np.int16)
        base_i16 = self._baseline.astype(np.int16)
        db = b_ch - base_i16[:, :, 0]
        dg = g_ch - base_i16[:, :, 1]
        dr = r_ch - base_i16[:, :, 2]
        pos_diff = np.maximum(0, np.maximum(db, np.maximum(dg, dr)))

        roi_s = sub.shape[0]
        mid_s = (
            max(1, self._mid_idx // self._fast_stride)
            if self._fast_stride > 0
            else max(1, int(round(self._mid_idx * self._sy)))
        )
        trig_raw = self._trig_idx()
        trig_s_raw = trig_raw // self._fast_stride if self._fast_stride > 0 else int(round(trig_raw * self._sy))
        trig_s = max(mid_s, min(roi_s - 4, trig_s_raw))
        inv_sy = self._inv_sy
        th_diff = int(self.vp.diff_threshold)
        th_hold = int(self.vp.hold_sustain_threshold)
        min_b = int(self.vp.min_brightness)

        fg_all = (pos_diff >= th_diff) & (bright >= min_b)
        hold_cand = (pos_diff >= th_hold) & (bright >= 115)
        if hold_cand.any():
            # 长条延展同时支持翠绿普通长条（含蓝光柱叠加混色）与金色 FEVER/Special 长条
            # 排除高饱和青白击打爆闪（B>232 且 G-B<22）与高红白字泛光（R>178）误判为绿条
            green_hold_px = (
                hold_cand
                & (g_ch - r_ch >= 28)
                & (r_ch <= 178)
                & (
                    (g_ch - b_ch >= 22)
                    | ((g_ch >= 188) & (g_ch - r_ch >= 58) & (g_ch - b_ch >= -4) & (b_ch <= 232))
                )
            )
            gold_hold_px = (
                hold_cand
                & (r_ch - b_ch >= 38)
                & (g_ch - b_ch >= 32)
                & (r_ch - g_ch <= 42)
                & (g_ch - r_ch <= 24)
            )
            # 仅用于已持按金色长条（st.holding==True）续按的温和金带像素掩码：
            # 兼容半透明金条叠高光泛白（r-b / g-b 略降），绝不影响起手阶段 gold_rib_ok 的防误触阈值
            gold_sustain_px = gold_hold_px | (
                hold_cand
                & (r_ch >= 145)
                & (g_ch >= 135)
                & (r_ch - b_ch >= 22)
                & (g_ch - b_ch >= 18)
                & (r_ch - g_ch <= 42)
                & (g_ch - r_ch <= 24)
            )
            hold_px_all = green_hold_px | gold_hold_px
            has_any_hold_px = bool(hold_px_all.any())
            has_gold_hold_px = bool(gold_hold_px.any())
            has_gold_sustain_px = bool(gold_sustain_px.any())
        else:
            green_hold_px = hold_cand
            gold_hold_px = hold_cand
            gold_sustain_px = hold_cand
            hold_px_all = hold_cand
            has_any_hold_px = False
            has_gold_hold_px = False
            has_gold_sustain_px = False

        tail_y0 = trig_s
        lower_y0 = max(0, mid_s - 4)
        top_check_end = max(2, mid_s // 3)
        out: list[_LaneAnalysis] = []
        base_f = self._baseline

        for lane in range(NUM_LANES):
            hx0, hx1 = self._head_bounds_sub[lane]
            rx0, rx1 = self._rib_bounds_sub[lane]
            ux0, ux1 = self._lane_upd_bounds_sub[lane]
            lane_w = hx1 - hx0
            iq1 = hx0 + lane_w // 4
            iq3 = max(iq1 + 1, hx1 - lane_w // 4)

            if has_any_hold_px:
                hold_rib_patch = hold_px_all[:mid_s, rx0:rx1]
                green_rib_patch = green_hold_px[:mid_s, rx0:rx1]
                green_frac = float(green_rib_patch.mean()) if green_rib_patch.size else 0.0
                green_top = float(green_rib_patch[:top_check_end].mean()) if green_rib_patch.size else 0.0
                green_rows = float((green_rib_patch.mean(axis=1) >= 0.30).mean()) if green_frac >= 0.15 else 0.0
                green_rib_ok = green_frac >= 0.30 and green_rows >= 0.55 and green_top >= 0.25

                green_head_patch = green_hold_px[trig_s:roi_s, hx0:hx1]
                is_green_head = bool(green_head_patch.size and float(green_head_patch.mean()) >= 0.30)
                # 中央两轨（L2/L3）顶部 rows 0..13 常被「PERFECT/GREAT」判定字遮挡，导致 green_top 偏低；
                # 若判定字下方半段仍为高覆盖翠绿丝带且已有绿头或高行覆盖，直接认定为绿条延续
                if not green_rib_ok and lane in (2, 3) and green_rib_patch.size:
                    txt_end = min(mid_s - 2, max(top_check_end, mid_s // 2))
                    green_below_txt = float(green_rib_patch[txt_end:].mean())
                    if (is_green_head and green_below_txt >= 0.35) or (green_below_txt >= 0.50 and green_rows >= 0.42):
                        green_rib_ok = True
                if not green_rib_ok and is_green_head:
                    wx0 = max(0, hx0 - 16)
                    wx1 = min(sub.shape[1], hx1 + 16)
                    wide_green = green_hold_px[:mid_s, wx0:wx1]
                    if wide_green.size:
                        gf_w = float(wide_green.mean())
                        gt_w = float(wide_green[:top_check_end].mean())
                        if gf_w >= 0.22 and gt_w >= 0.10:
                            green_rib_ok = True

                gold_rib_ok = False
                if not green_rib_ok and has_gold_hold_px:
                    gold_rib_patch = gold_hold_px[:mid_s, rx0:rx1]
                    gold_frac = float(gold_rib_patch.mean()) if gold_rib_patch.size else 0.0
                    gold_top = float(gold_rib_patch[:top_check_end].mean()) if gold_rib_patch.size else 0.0
                    gold_rows = float((gold_rib_patch.mean(axis=1) >= 0.30).mean()) if gold_frac >= 0.15 else 0.0
                    gold_rib_ok = gold_frac >= 0.45 and gold_rows >= 0.70 and gold_top >= 0.35
                    if not gold_rib_ok:
                        gold_head_patch = gold_hold_px[trig_s:roi_s, hx0:hx1]
                        is_gold_head = bool(gold_head_patch.size and float(gold_head_patch.mean()) >= 0.25)
                        # 斜向金色曲线长条在触发带上方可横向偏移半轨~1轨，按 ±lane_w 宽窗识别（黄滑键无顶区金带）
                        pad_w = lane_w if is_gold_head else 16
                        wx0 = max(0, hx0 - pad_w)
                        wx1 = min(sub.shape[1], hx1 + pad_w)
                        gp_w = gold_hold_px[:mid_s, wx0:wx1]
                        if gp_w.size:
                            gf_w = float(gp_w.mean())
                            gt_w = float(gp_w[:top_check_end].mean())
                            gr_w = float((gp_w.mean(axis=1) >= 0.16).mean()) if gf_w >= 0.15 else 0.0
                            if is_gold_head:
                                gold_rib_ok = gf_w >= 0.22 and gr_w >= 0.75 and gt_w >= 0.16
                            else:
                                gold_rib_ok = gf_w >= 0.24 and gr_w >= 0.75 and gt_w >= 0.35

                hold_rib_ok = green_rib_ok or gold_rib_ok

                # 已持按金色长条的温和续按信号（仅用于 st.holding==True 维持，不参与 hold_start 起手判别）：
                # 对齐绿条 0.30/0.55/0.22 阈值，并补齐 L2/L3 顶部被 PERFECT/GREAT 判定字遮挡与斜滑变细/泛白兜底
                gold_sustain_ok = gold_rib_ok
                if (not gold_sustain_ok) and (not green_rib_ok) and has_gold_sustain_px:
                    gs_patch = gold_sustain_px[:mid_s, rx0:rx1]
                    gs_frac = float(gs_patch.mean()) if gs_patch.size else 0.0
                    gs_top = float(gs_patch[:top_check_end].mean()) if gs_patch.size else 0.0
                    gs_rows = float((gs_patch.mean(axis=1) >= 0.25).mean()) if gs_frac >= 0.14 else 0.0
                    gold_sustain_ok = gs_frac >= 0.30 and gs_rows >= 0.55 and gs_top >= 0.22
                    if not gold_sustain_ok and lane in (2, 3) and gs_patch.size:
                        txt_end = min(mid_s - 2, max(top_check_end, mid_s // 2))
                        gold_below_txt = float(gs_patch[txt_end:].mean())
                        if gold_below_txt >= 0.42 and gs_rows >= 0.38:
                            gold_sustain_ok = True
                    if not gold_sustain_ok and gs_frac >= 0.14:
                        wx0 = max(0, hx0 - 16)
                        wx1 = min(sub.shape[1], hx1 + 16)
                        gs_w = gold_sustain_px[:mid_s, wx0:wx1]
                        if gs_w.size:
                            gf_w = float(gs_w.mean())
                            gt_w = float(gs_w[:top_check_end].mean())
                            gr_w = float((gs_w.mean(axis=1) >= 0.16).mean()) if gf_w >= 0.15 else 0.0
                            if gf_w >= 0.22 and gr_w >= 0.55 and gt_w >= 0.20:
                                gold_sustain_ok = True

                hold_tail_patch = hold_px_all[tail_y0:roi_s, rx0:rx1]
                hold_tail_ok = bool(hold_tail_patch.size and float(hold_tail_patch.mean()) >= 0.25)

                hold_lower_patch = hold_px_all[lower_y0:roi_s, rx0:rx1]
                hold_lower_ok = bool(hold_lower_patch.size and float(hold_lower_patch.mean()) >= 0.25)

                hold_bridge_ok = bool(
                    (not hold_tail_ok) and hold_rib_patch.size and float(hold_rib_patch.mean()) >= 0.40
                )
            else:
                hold_rib_patch = None
                hold_rib_ok = False
                gold_sustain_ok = False
                if has_gold_sustain_px:
                    gs_patch = gold_sustain_px[:mid_s, rx0:rx1]
                    gs_frac = float(gs_patch.mean()) if gs_patch.size else 0.0
                    gs_top = float(gs_patch[:top_check_end].mean()) if gs_patch.size else 0.0
                    gs_rows = float((gs_patch.mean(axis=1) >= 0.25).mean()) if gs_frac >= 0.14 else 0.0
                    gold_sustain_ok = gs_frac >= 0.30 and gs_rows >= 0.55 and gs_top >= 0.22
                    if not gold_sustain_ok and lane in (2, 3) and gs_patch.size:
                        txt_end = min(mid_s - 2, max(top_check_end, mid_s // 2))
                        gold_below_txt = float(gs_patch[txt_end:].mean())
                        if gold_below_txt >= 0.42 and gs_rows >= 0.38:
                            gold_sustain_ok = True
                hold_tail_ok = False
                hold_lower_ok = False
                hold_bridge_ok = False
                is_green_head = False

            fg_head_full = fg_all[trig_s:roi_s, hx0:hx1]
            fg_inner = fg_all[trig_s:roi_s, iq1:iq3]
            fg_any_inner = bool(fg_inner.any())
            if fg_any_inner:
                head_score = float(pos_diff[mid_s:roi_s, iq1:iq3].max())
            else:
                head_score = 0.0

            if hold_rib_ok and hold_rib_patch is not None and bool(hold_rib_patch.any()):
                rib_score = float(pos_diff[:mid_s, rx0:rx1][hold_rib_patch].mean())
            else:
                rib_score = 0.0

            head_h = fg_inner.shape[0]
            min_bar_rows = 5
            is_candidate = False
            is_beam = False
            is_full_green_beam = False
            solid_rows = np.empty(0, dtype=np.intp)
            row_cov = np.zeros(0)
            if fg_any_inner:
                row_cov = fg_inner.mean(axis=1)
                solid_rows = np.flatnonzero(row_cov >= 0.72)
                if solid_rows.size >= min_bar_rows:
                    # 核心校验：所有真实音符（青/白/黄/粉）水平中心都有亮色高红核心行，或孤立高饱和纯青音符
                    r_inner = r_ch[trig_s:roi_s, iq1:iq3]
                    max_med_r = max(float(np.median(r_inner[rr])) for rr in solid_rows)
                    top_fg_cov = float(fg_all[:mid_s, iq1:iq3].mean()) if mid_s > 0 else 0.0
                    b_inner = b_ch[trig_s:roi_s, iq1:iq3]
                    g_inner = g_ch[trig_s:roi_s, iq1:iq3]
                    max_med_b = max(float(np.median(b_inner[rr])) for rr in solid_rows)
                    max_med_g = max(float(np.median(g_inner[rr])) for rr in solid_rows)
                    vivid_isolated_cyan = (top_fg_cov < 0.45) and (max_med_b >= 220.0) and (max_med_g >= 185.0)
                    vivid_green_head = hold_rib_ok and (max_med_g >= 155.0) and (max_med_g >= max_med_b + 12.0)
                    violet_beam = (max_med_b > max_med_r + 10.0) and (max_med_g < 165.0)
                    top_g_r = (
                        float(np.median(g_ch[:mid_s, iq1:iq3]) - np.median(r_ch[:mid_s, iq1:iq3]))
                        if mid_s > 0
                        else 0.0
                    )
                    top_g_b = (
                        float(np.median(g_ch[:mid_s, iq1:iq3]) - np.median(b_ch[:mid_s, iq1:iq3]))
                        if mid_s > 0
                        else 0.0
                    )
                    trig_g_b = float(np.median(g_inner) - np.median(b_inner))
                    vivid_emerald = (
                        hold_rib_ok
                        and (top_g_r >= 55.0)
                        and (top_g_b >= 10.0)
                        and (trig_g_b >= 48.0)
                        and (float(np.median(r_inner)) <= 125.0)
                    )
                    med_r_rows = np.median(r_ch[:, iq1:iq3], axis=1)
                    med_g_rows = np.median(g_ch[:, iq1:iq3], axis=1)
                    med_b_rows = np.median(b_ch[:, iq1:iq3], axis=1)
                    dr2 = float(np.max(np.abs(med_r_rows[2:] - med_r_rows[:-2])))
                    # 仅在下半区 [mid_s-2:roi_s] 内计算纵向硬边梯度，既捕获 y_mid 入窗音符顶边，又避开顶部 PERFECT/GREAT 字样伪造高梯度
                    edge_y0 = max(0, mid_s - 2)
                    trig_r_rows = med_r_rows[edge_y0:roi_s]
                    trig_g_rows = med_g_rows[edge_y0:roi_s]
                    trig_b_rows = med_b_rows[edge_y0:roi_s]
                    trig_dr = float(np.max(np.abs(trig_r_rows[2:] - trig_r_rows[:-2]))) if trig_r_rows.size >= 3 else dr2
                    trig_edge = (
                        max(
                            trig_dr,
                            float(np.max(np.abs(trig_g_rows[2:] - trig_g_rows[:-2]))),
                            float(np.max(np.abs(trig_b_rows[2:] - trig_b_rows[:-2]))),
                        )
                        if trig_r_rows.size >= 3
                        else max(
                            dr2,
                            float(np.max(np.abs(med_g_rows[2:] - med_g_rows[:-2]))),
                            float(np.max(np.abs(med_b_rows[2:] - med_b_rows[:-2]))),
                        )
                    )
                    # 抑制黄/紫/青白击打光柱与爆闪；无白核全高平滑绿柱标记为 full_green_beam，
                    # 在长条刚结束 0.18s 内禁止误启新 hold_start（保留带亮白核 max_med_r>=145 的连续新长条头）
                    sr0_pre = int(solid_rows[0])
                    sr1_pre = int(solid_rows[-1]) + 1
                    is_full_green_beam = (
                        hold_rib_ok
                        and head_h >= 12
                        and sr0_pre == 0
                        and sr1_pre >= head_h
                        and trig_edge < 110.0
                        and max_med_r < 145.0
                    )
                    if (not vivid_emerald) and (trig_edge < 72.0 or (violet_beam and trig_edge < 90.0)):
                        is_beam = True
                    elif max_med_r >= 152.0 or vivid_green_head or vivid_isolated_cyan:
                        is_candidate = True
                        # 抑制竖直/斜向光柱、舞台聚光灯、技能横幅与贴底消退残影：
                        # 真实下落音符自上而下入窗，首次进入触发带时高度紧凑且底边未触底；
                        # 而击打爆闪/技能横幅会自顶到底填满触发带，消退光柱则贴底悬浮于 roi_s
                        if not hold_rib_ok and trig_s >= 6:
                            row_cov_above = fg_all[:trig_s, iq1:iq3].mean(axis=1)
                            above_cov = float(row_cov_above.mean())
                            min_above_cov = float(row_cov_above.min())
                            sr0 = int(solid_rows[0])
                            sr1 = int(solid_rows[-1]) + 1
                            full_trig_col = solid_rows.size >= max(8, int(round(0.82 * head_h)))
                            body_y0 = max(0, trig_s - 6)
                            body_rows_on_beam = int(
                                (
                                    (med_r_rows[body_y0:roi_s] >= 135.0)
                                    | ((med_b_rows[body_y0:roi_s] >= 215.0) & (med_g_rows[body_y0:roi_s] >= 165.0))
                                ).sum()
                            )
                            above_body_any = bool(
                                (
                                    (med_r_rows[body_y0:trig_s] >= 115.0)
                                    | ((med_b_rows[body_y0:trig_s] >= 215.0) & (med_g_rows[body_y0:trig_s] >= 165.0))
                                ).any()
                            )
                            if head_h >= 12 and sr0 == 0 and sr1 >= head_h and top_fg_cov >= 0.25:
                                # 允许落于半透明蓝/青击打光柱之上的高对比白核真实音符（低 min-R 且高 min-B）穿透，
                                # 与黄色全高击打爆闪（min-B=4..6, min-R>=86）完全互斥
                                note_on_blue_beam = (
                                    trig_dr >= 125.0
                                    and max_med_r >= 180.0
                                    and float(med_r_rows[trig_s:].min()) <= 60.0
                                    and float(med_b_rows[trig_s:].min()) >= 120.0
                                    and body_rows_on_beam >= 6
                                )
                                # 全高蓝光柱上仅 <=4 行且上方无主体的纯白细条（含滑入底边 3 行）必为横向双押白连线，非真实音符
                                thin_connector_on_beam = (
                                    body_rows_on_beam <= 4
                                    and (not above_body_any)
                                    and float(med_r_rows[trig_s:roi_s].min()) <= 75.0
                                    and float(med_b_rows[trig_s:roi_s].max()) >= 200.0
                                )
                                # 同时允许真实音符（trig_dr>=88 且 trig_edge>=98）穿透常规光柱，屏蔽弱边爆闪与全高技能横幅
                                if thin_connector_on_beam or (
                                    (not note_on_blue_beam)
                                    and (
                                        (not (trig_dr >= 88.0 and trig_edge >= 98.0))
                                        or (full_trig_col and top_fg_cov >= 0.70 and trig_edge < 155.0)
                                    )
                                ):
                                    is_candidate = False
                                    is_beam = True
                            elif (
                                head_h >= 12
                                and sr0 >= 2
                                and sr1 >= head_h
                                and (sr0 >= 6 or solid_rows.size >= int(round(0.65 * head_h)) or above_cov >= 0.15)
                                and not (
                                    above_cov < 0.05
                                    and top_fg_cov < 0.05
                                    and trig_dr >= 105.0
                                    and max_med_r >= 185.0
                                )
                                and not (
                                    min_above_cov < 0.10
                                    and trig_edge >= 120.0
                                    and max_med_b >= 240.0
                                    and max_med_g >= 220.0
                                    and max_med_r >= 115.0
                                )
                            ):
                                is_candidate = False
                                is_beam = True
                            elif full_trig_col and above_cov >= 0.65 and (trig_edge < 105.0 or trig_dr < 85.0):
                                is_candidate = False
                                is_beam = True
                            elif above_cov >= 0.88 and min_above_cov >= 0.35:
                                br_above = float(
                                    (med_b_rows[:trig_s] - med_r_rows[:trig_s]).mean()
                                )
                                if trig_dr < 75.0 or (
                                    br_above >= 140.0 and max_med_r < 145.0 and max_med_g < 190.0
                                ):
                                    is_candidate = False
                                    is_beam = True

            is_flick = False
            is_accent = False
            tail_flick = False
            chevron_tail = False
            unclipped = False
            bot_unclipped = False
            bridge_left = False
            bridge_right = False
            solid_bridge_left = False
            solid_bridge_right = False
            is_blue_tap = False
            bar_gap = False
            bar_row = 0
            bar_center_y = float(self.y_top + (trig_s + 0.5 * head_h) * inv_sy)
            bar_bot_y = bar_center_y
            actual_bar_top_y = float(self.y_top)

            if is_candidate:
                bar_r0 = int(solid_rows[0])
                bar_r1 = int(solid_rows[-1]) + 1
                first_true_gap: int | None = None
                if solid_rows.size > 1:
                    diffs = np.diff(solid_rows)
                    gaps = np.flatnonzero(diffs >= 3)
                    for gp in gaps:
                        gap_slice = row_cov[solid_rows[gp] + 1 : solid_rows[gp + 1]]
                        if gap_slice.size and float(gap_slice.min()) < 0.45:
                            bar_gap = True
                            if first_true_gap is None:
                                first_true_gap = int(gp)
                            break
                # 若非长按音符下方经真实暗谷连着一段低红暗光晕簇（如外侧轨底部残晕 rows 44..50），
                # 剔除暗光晕下簇以防 bar_center_y 被拖低 ~20px 提前发键且绕过 bot_unclipped 改期
                if (not hold_rib_ok) and first_true_gap is not None:
                    top_cluster = solid_rows[: first_true_gap + 1]
                    bot_cluster = solid_rows[first_true_gap + 1 :]
                    top_r = med_r_rows[trig_s + top_cluster]
                    top_g = med_g_rows[trig_s + top_cluster]
                    top_b = med_b_rows[trig_s + top_cluster]
                    bot_r = med_r_rows[trig_s + bot_cluster]
                    bot_g = med_g_rows[trig_s + bot_cluster]
                    bot_b = med_b_rows[trig_s + bot_cluster]
                    top_has_core = bool(((top_r >= 135.0) | ((top_b >= 215.0) & (top_g >= 165.0))).any())
                    bot_is_dim = bool(
                        (bot_r < 115.0).all() and not ((bot_b >= 215.0) & (bot_g >= 165.0)).any()
                    )
                    if top_has_core and bot_is_dim:
                        bar_r0 = int(top_cluster[0])
                        bar_r1 = int(top_cluster[-1]) + 1
                # 当带白核/高亮绿核音符（含非长按音符与落在残余青/蓝光柱上的长条头）被底部低红光柱拖到底边 roi_s 时，
                # 按真实高亮音符主体行反推精确底边，恢复零偏差坐标（长条头仅在底部非鲜绿丝带 G-B<35 时裁剪）
                if (
                    head_h >= 12
                    and (trig_s + bar_r1) >= roi_s - 2
                    and (max_med_r >= 152.0 or (hold_rib_ok and max_med_g >= 200.0))
                ):
                    bot3_max_r = float(med_r_rows[roi_s - 3 : roi_s].max())
                    bot3_max_g = float(med_g_rows[roi_s - 3 : roi_s].max())
                    bot3_max_gb = float((med_g_rows[roi_s - 3 : roi_s] - med_b_rows[roi_s - 3 : roi_s]).max())
                    if (not hold_rib_ok and bot3_max_r < 115.0) or (
                        hold_rib_ok
                        and bot3_max_gb < 35.0
                        and (
                            bot3_max_r < 95.0
                            or (max_med_r >= 200.0 and bot3_max_r < 135.0 and (max_med_r - bot3_max_r) >= 95.0)
                        )
                    ):
                        r_core_th = max(135.0, bot3_max_r + 50.0)
                        note_mask = (med_r_rows[trig_s:roi_s] >= r_core_th) | (
                            (med_b_rows[trig_s:roi_s] >= 215.0) & (med_g_rows[trig_s:roi_s] >= 165.0)
                        )
                        if hold_rib_ok:
                            g_core_th = max(200.0, bot3_max_g + 45.0)
                            note_mask = note_mask | (med_g_rows[trig_s:roi_s] >= g_core_th)
                        note_rows_trig = np.flatnonzero(note_mask)
                        if note_rows_trig.size >= 1 and (trig_s + int(note_rows_trig[-1]) + 1) < roi_s - 2:
                            bar_r0 = int(note_rows_trig[0])
                            bar_r1 = int(note_rows_trig[-1]) + 1
                bar_row = bar_r0 * 2
                # 仅以 [trig_s+bar_r0 : trig_s+bar_r1] 计算真实重心，避免向上回溯 ^ 箭头拖偏触发时刻
                bar_center_y = self.y_top + (trig_s + 0.5 * (bar_r0 + bar_r1)) * inv_sy
                bar_bot_y = float(self.y_top + (trig_s + bar_r1) * inv_sy)
                actual_bar_top_s = trig_s + bar_r0
                while actual_bar_top_s > 0 and float(fg_all[actual_bar_top_s - 1, iq1:iq3].mean()) >= 0.50:
                    actual_bar_top_s -= 1
                actual_bar_top_y = float(self.y_top + actual_bar_top_s * inv_sy)
                unclipped = (
                    (not hold_rib_ok)
                    and (actual_bar_top_s > mid_s + 2)
                    and (bar_r0 > 0)
                    and ((trig_s + bar_r1) < roi_s - 2)
                )
                bot_unclipped = (
                    (not hold_rib_ok)
                    and (bar_r0 == 0 or actual_bar_top_s <= mid_s + 2)
                    and ((trig_s + bar_r1) < roi_s - 2)
                )
                if lane > 0:
                    prev_hx1 = self._head_bounds_sub[lane - 1][1]
                    bx0, bx1 = min(prev_hx1, hx0), max(prev_hx1, hx0)
                    if bx1 <= bx0:
                        bx0, bx1 = max(0, hx0 - 2), min(fg_all.shape[1], hx0 + 2)
                    gap_fg_l = fg_all[trig_s + bar_r0 : trig_s + bar_r1, bx0:bx1]
                    bridge_left = bool(gap_fg_l.size and float(gap_fg_l.mean()) >= 0.70)
                    if bridge_left:
                        r1c = min(bar_r1, bar_r0 + 10)
                        c_fg = fg_all[trig_s + bar_r0 : trig_s + r1c, bx0:bx1]
                        c_br = bright[trig_s + bar_r0 : trig_s + r1c, bx0:bx1]
                        if c_fg.size:
                            col_cov_min = float(c_fg.mean(axis=0).min())
                            col_br = c_br.mean(axis=0)
                            # 仅检测相对两端向下凹陷的“暗谷”（相邻双押端帽竖缝 ~58），不误杀宽音符正中的白色菱形亮标（亮峰）
                            edge_br = min(float(col_br[0]), float(col_br[-1]))
                            dark_valley = max(0.0, edge_br - float(col_br.min()))
                            solid_bridge_left = (col_cov_min >= 0.78) and (dark_valley <= 28.0)
                if lane + 1 < NUM_LANES:
                    next_hx0 = self._head_bounds_sub[lane + 1][0]
                    bx0, bx1 = min(hx1, next_hx0), max(hx1, next_hx0)
                    if bx1 <= bx0:
                        bx0, bx1 = max(0, hx1 - 2), min(fg_all.shape[1], hx1 + 2)
                    gap_fg_r = fg_all[trig_s + bar_r0 : trig_s + bar_r1, bx0:bx1]
                    bridge_right = bool(gap_fg_r.size and float(gap_fg_r.mean()) >= 0.70)
                    if bridge_right:
                        r1c = min(bar_r1, bar_r0 + 10)
                        c_fg = fg_all[trig_s + bar_r0 : trig_s + r1c, bx0:bx1]
                        c_br = bright[trig_s + bar_r0 : trig_s + r1c, bx0:bx1]
                        if c_fg.size:
                            col_cov_min = float(c_fg.mean(axis=0).min())
                            col_br = c_br.mean(axis=0)
                            edge_br = min(float(col_br[0]), float(col_br[-1]))
                            dark_valley = max(0.0, edge_br - float(col_br.min()))
                            solid_bridge_right = (col_cov_min >= 0.78) and (dark_valley <= 28.0)

                bar_mask = fg_head_full[bar_r0:bar_r1]
                r_bar = r_ch[trig_s + bar_r0 : trig_s + bar_r1, hx0:hx1][bar_mask]
                g_bar = g_ch[trig_s + bar_r0 : trig_s + bar_r1, hx0:hx1][bar_mask]
                b_bar = b_ch[trig_s + bar_r0 : trig_s + bar_r1, hx0:hx1][bar_mask]

                if r_bar.size >= 2:
                    r_mean_f = float(r_bar.mean())
                    g_mean_f = float(g_bar.mean())
                    b_mean_f = float(b_bar.mean())
                    chevron_tail = (g_mean_f > r_mean_f + 4.0) and (g_mean_f - b_mean_f >= 16.0)

                    pink_rg = max(int(self.vp.flick_red_dominance), 48)
                    pink_px = (
                        (r_bar - g_bar >= pink_rg)
                        & (r_bar - b_bar >= -24)
                        & (r_bar >= 145)
                        & ((r_bar - g_bar) >= ((g_bar - b_bar) * 0.35))
                    )
                    pink_frac = float(pink_px.mean())
                    rg_mean = r_mean_f - g_mean_f
                    rb_mean = r_mean_f - b_mean_f
                    gb_mean = g_mean_f - b_mean_f
                    p_slice_r = r_ch[trig_s + bar_r0 : trig_s + bar_r1, iq1:iq3]
                    p_slice_g = g_ch[trig_s + bar_r0 : trig_s + bar_r1, iq1:iq3]
                    p_slice_b = b_ch[trig_s + bar_r0 : trig_s + bar_r1, iq1:iq3]
                    p_strong = (
                        (p_slice_r - p_slice_g >= pink_rg)
                        & (p_slice_r - p_slice_b >= -24)
                        & (p_slice_r - p_slice_b <= 65)
                        & (p_slice_r >= 165)
                        & fg_inner[bar_r0:bar_r1]
                    ).mean(axis=1)
                    pink_rows_hit = int((p_strong >= 0.40).sum())
                    is_pink = (
                        pink_frac >= 0.30
                        or pink_rows_hit >= 3
                        or (
                            rg_mean >= max(float(self.vp.flick_red_dominance), 40.0)
                            and rb_mean >= -24.0
                            and r_mean_f >= 145.0
                            and rg_mean >= max(0.0, gb_mean) * 0.35
                        )
                    )
                    if is_pink:
                        # Hold 尾滑（绿条在粉条下方）时单独追踪粉色滑键条底边，包含较亮淡粉渐变行且严格停在绿条上方
                        p_cov = (
                            (p_slice_r - p_slice_g >= 24)
                            & (p_slice_r - p_slice_b >= -24)
                            & (p_slice_r >= 155)
                            & fg_inner[bar_r0:bar_r1]
                        ).mean(axis=1)
                        p_idx = np.flatnonzero(p_cov >= 0.30)
                        if p_idx.size:
                            pr0 = bar_r0 + int(p_idx[0])
                            pr1 = bar_r0 + int(p_idx[-1]) + 1
                            bar_center_y = self.y_top + (trig_s + 0.5 * (pr0 + pr1)) * inv_sy
                            bar_bot_y = float(self.y_top + (trig_s + pr1) * inv_sy)

                    yellow_px = (
                        (g_bar - b_bar >= 45)
                        & (r_bar - b_bar >= 45)
                        & (r_bar >= 145)
                        & (g_bar >= 135)
                        & (r_bar - g_bar <= (g_bar - b_bar) * 0.45 + 18)
                        & (g_bar - r_bar <= (g_bar - b_bar) * 0.45 + 18)
                    )
                    yellow_frac = float(yellow_px.mean())
                    is_yellow = (not is_pink) and (
                        yellow_frac >= 0.30
                        or (min(r_mean_f, g_mean_f) - b_mean_f >= 45.0)
                    )
                    is_accent = is_yellow

                    has_chevron = False
                    if is_yellow and not hold_rib_ok:
                        cy1 = max(2, actual_bar_top_s - 1)
                        cy0 = max(0, cy1 - 24)
                        if cy1 - cy0 >= 5 and lane_w >= 4:
                            chev_fg = (pos_diff[cy0:cy1, hx0:hx1] >= 24) & (bright[cy0:cy1, hx0:hx1] >= 135)
                            ch_h = cy1 - cy0
                            q1 = max(1, lane_w // 4)
                            q3 = min(lane_w - 1, (3 * lane_w) // 4)
                            center_all = float(chev_fg[:, q1:q3].mean())
                            apex_h = max(1, ch_h // 2)
                            apex_center = float(chev_fg[:apex_h, q1:q3].mean())
                            apex_outer = float(
                                (chev_fg[:apex_h, :q1].sum() + chev_fg[:apex_h, q3:].sum())
                                / max(1, apex_h * (q1 + (lane_w - q3)))
                            )
                            cg = g_ch[cy0:cy1, hx0:hx1]
                            cr = r_ch[cy0:cy1, hx0:hx1]
                            cb = b_ch[cy0:cy1, hx0:hx1]
                            lime_px = (
                                chev_fg
                                & (cg >= 135)
                                & (cg > cr + 10)
                                & (cr - cb <= 26)
                            )
                            lime_frac = float(lime_px.mean())
                            if actual_bar_top_s > top_check_end + 1:
                                wx0_c = max(0, hx0 - max(8, lane_w // 2))
                                wx1_c = min(sub.shape[1], hx1 + max(8, lane_w // 2))
                                top_gold_cov = float(gold_hold_px[:top_check_end, wx0_c:wx1_c].mean())
                                chev_hold_cov = float(hold_px_all[cy0:cy1, wx0_c:wx1_c].mean())
                            else:
                                top_gold_cov = 0.0
                                chev_hold_cov = 0.0
                            if top_gold_cov < 0.40 and chev_hold_cov < 0.22 and (
                                lime_frac >= 0.10
                                or (
                                    lime_frac >= 0.04
                                    and center_all >= 0.14
                                    and apex_center >= apex_outer + 0.05
                                )
                            ):
                                has_chevron = True

                    # 连续金/绿长条丝带无断缝紧贴在黄条上方时，必为金色长条起手头而非独立黄滑键（粉滑键不受影响）
                    if hold_rib_ok and (not bar_gap) and is_yellow and (not is_pink):
                        has_chevron = False
                    is_flick = is_pink or (is_yellow and has_chevron)
                    tail_flick = is_flick
                    if (not is_flick) and (not is_accent) and (not is_green_head) and max_med_r >= 175.0:
                        cyan_tap_rows = int(
                            (
                                (med_b_rows[trig_s:roi_s] >= 225.0)
                                & (med_g_rows[trig_s:roi_s] >= 180.0)
                                & (med_b_rows[trig_s:roi_s] >= med_r_rows[trig_s:roi_s] + 40.0)
                            ).sum()
                        )
                        is_blue_tap = cyan_tap_rows >= 4
            else:
                head_score = min(head_score, float(self.vp.diff_threshold) * 0.5)

            # 自愈更新基线（按帧间隔时间归一化，确保 60/120/144 FPS 衰减速率一致）
            if not is_candidate and not hold_rib_ok and not hold_tail_ok and not gold_sustain_ok:
                dt_scale = min(1.5, max(0.35, self._ema_dt_s / 0.0167))
                b_lane = base_f[:, ux0:ux1]
                c_lane = sub[:, ux0:ux1]
                delta = c_lane - b_lane
                bright_up = delta.max(axis=2, keepdims=True) >= 24.0
                b_lane += delta * np.where(bright_up, 0.002 * dt_scale, 0.03 * dt_scale)
                down_m = delta < -8.0
                if down_m.any():
                    b_lane[down_m] += delta[down_m] * min(0.35, 0.21 * dt_scale)

            out.append(
                _LaneAnalysis(
                    head_score=head_score,
                    rib_score=rib_score,
                    is_flick=is_flick,
                    is_accent=is_accent,
                    head_ok=is_candidate,
                    hold_rib_ok=hold_rib_ok,
                    gold_sustain_ok=gold_sustain_ok,
                    hold_tail_ok=hold_tail_ok,
                    hold_lower_ok=hold_lower_ok,
                    hold_bridge_ok=hold_bridge_ok,
                    is_green_head=is_green_head,
                    bar_row=bar_row,
                    bar_center_y=bar_center_y,
                    bar_bot_y=bar_bot_y,
                    actual_bar_top_y=actual_bar_top_y,
                    bar_gap=bar_gap,
                    tail_flick=tail_flick,
                    chevron_tail=chevron_tail,
                    is_beam=is_beam,
                    full_green_beam=is_full_green_beam,
                    unclipped=unclipped,
                    bot_unclipped=bot_unclipped,
                    bridge_left=bridge_left,
                    bridge_right=bridge_right,
                    solid_bridge_left=solid_bridge_left,
                    solid_bridge_right=solid_bridge_right,
                    is_blue_tap=is_blue_tap,
                )
            )

        # 跨轨中缝扫描（L0.5..L4.5）：捕获骑在两轨分界线上的半轨偏移单键/滑键，消除分界盲区漏判
        for seam, (sx0, sx1) in enumerate(self._seam_bounds_sub):
            left_m = out[seam]
            right_m = out[seam + 1]
            if (
                left_m.head_ok
                or right_m.head_ok
                or left_m.is_beam
                or right_m.is_beam
                or left_m.hold_rib_ok
                or right_m.hold_rib_ok
            ):
                continue
            fg_seam = fg_all[trig_s:roi_s, sx0:sx1]
            if not bool(fg_seam.any()):
                continue
            s_rc = fg_seam.mean(axis=1)
            s_sr = np.flatnonzero(s_rc >= 0.72)
            if s_sr.size < 5:
                continue
            s_r0 = int(s_sr[0])
            s_r1 = int(s_sr[-1]) + 1
            # 拒绝仅贴顶 5~7 行的静态判定字残影（PERFECT/GREAT），真实下落音符下一帧即深入 s_r1>=8
            if s_r0 == 0 and s_r1 < 8:
                continue
            s_head_h = fg_seam.shape[0]
            if s_head_h >= 12 and (
                (s_r0 >= 2 and s_r1 >= s_head_h)
                or (s_r0 == 0 and s_r1 >= s_head_h)
            ):
                continue
            sr_in = r_ch[trig_s:roi_s, sx0:sx1]
            sg_in = g_ch[trig_s:roi_s, sx0:sx1]
            sb_in = b_ch[trig_s:roi_s, sx0:sx1]
            s_max_r = max(float(np.median(sr_in[rr])) for rr in s_sr)
            s_max_g = max(float(np.median(sg_in[rr])) for rr in s_sr)
            s_max_b = max(float(np.median(sb_in[rr])) for rr in s_sr)
            s_top_cov = float(fg_all[:mid_s, sx0:sx1].mean()) if mid_s > 0 else 0.0
            if not (s_max_r >= 152.0 or (s_top_cov < 0.45 and s_max_b >= 220.0 and s_max_g >= 185.0)):
                continue
            e0_s = max(0, mid_s - 2)
            smr = np.median(r_ch[e0_s:roi_s, sx0:sx1], axis=1)
            smg = np.median(g_ch[e0_s:roi_s, sx0:sx1], axis=1)
            smb = np.median(b_ch[e0_s:roi_s, sx0:sx1], axis=1)
            if smr.size >= 3:
                s_edge = max(
                    float(np.max(np.abs(smr[2:] - smr[:-2]))),
                    float(np.max(np.abs(smg[2:] - smg[:-2]))),
                    float(np.max(np.abs(smb[2:] - smb[:-2]))),
                )
                if s_edge < 72.0:
                    continue
            s_bar_cy = self.y_top + (trig_s + 0.5 * (s_r0 + s_r1)) * inv_sy
            s_bar_bot = float(self.y_top + (trig_s + s_r1) * inv_sy)
            s_mask = fg_seam[s_r0:s_r1]
            r_sb = sr_in[s_r0:s_r1][s_mask]
            g_sb = sg_in[s_r0:s_r1][s_mask]
            b_sb = sb_in[s_r0:s_r1][s_mask]
            s_pink = False
            s_yellow = False
            if r_sb.size >= 2:
                rm, gm, bm = float(r_sb.mean()), float(g_sb.mean()), float(b_sb.mean())
                s_pink = (rm - gm >= 40.0) and (rm - bm >= -24.0) and (rm >= 145.0)
                s_yellow = (not s_pink) and (min(rm, gm) - bm >= 45.0)
            # 仅当“非承接轨”刚锁存了同一跨轨音符（非长按）时跳过，防止左右两轨重复触发；
            # 承接轨本身锁存期间保留 head_ok=True，避免触发带误清空 note_latched 引起 50ms 周期自激连发
            target_l = seam + 1 if (self._lanes[seam].holding and not self._lanes[seam + 1].holding) else seam
            other_l = seam if target_l == seam + 1 else seam + 1
            if self._lanes[other_l].note_latched and not self._lanes[other_l].holding:
                continue
            out[target_l] = _LaneAnalysis(
                head_score=float(pos_diff[trig_s:roi_s, sx0:sx1].max()),
                rib_score=0.0,
                is_flick=s_pink,
                is_accent=s_yellow,
                head_ok=True,
                hold_rib_ok=False,
                hold_tail_ok=False,
                hold_lower_ok=False,
                hold_bridge_ok=False,
                is_green_head=False,
                bar_row=s_r0 * 2,
                bar_center_y=s_bar_cy,
                bar_bot_y=s_bar_bot,
                actual_bar_top_y=float(self.y_top + (trig_s + s_r0) * inv_sy),
                bar_gap=False,
                tail_flick=s_pink,
                chevron_tail=False,
                is_beam=False,
                unclipped=(s_r0 > 0 and (trig_s + s_r1) < roi_s - 2),
                bot_unclipped=(s_r0 == 0 and (trig_s + s_r1) < roi_s - 2),
                bridge_left=False,
                bridge_right=False,
            )
        if frame_diff is not None:
            for lane in range(NUM_LANES):
                hx0, hx1 = self._head_bounds_sub[lane]
                head_patch = frame_diff[trig_s:roi_s, hx0:hx1]
                if head_patch.size:
                    out[lane].static_head = float(head_patch.mean()) < 3.0
        self._prev_sub_i16 = sub_i16
        return out

    def analyze_lanes(self, frame: np.ndarray) -> list[tuple[float, float, bool, bool]]:
        """分析单帧图像，返回 6 条轨道的 ``(head_diff, ribbon_diff, is_flick, is_accent)``。"""
        items = self._analyze_crop_detailed(frame)
        return [(it.head_score, it.rib_score, it.is_flick, it.is_accent) for it in items]

    def step(self, frame: np.ndarray, t: float, stats: VisionStats, record_only: bool = False) -> None:
        """处理单帧并驱动触控（``record_only=True`` 时只录制谱面不发触控）。"""
        self._step_crop(frame, t, stats, record_only=record_only, worker=None)

    def _note_center_y(self, m: _LaneAnalysis) -> float:
        """修正触发带截断导致的纵坐标偏低（以真实音符半高反推中心，避免误读顶部光柱/箭头）。"""
        scale = self.geo.height / 720.0
        half_note_h = 22.0 * scale
        if m.bot_unclipped or (m.is_flick and m.bar_bot_y < self.y_bot - 4.0 * scale):
            return max(float(self.y_top), m.bar_bot_y - half_note_h)
        if m.hold_rib_ok and m.bar_row == 0 and m.bar_bot_y < self.y_bot - 4.0 * scale:
            # 刚入窗的绿条头部同样被 trig_s 截断上半部，按真实底边反推中心以对齐单点时机（消除 ~15ms 偏早）
            return max(float(self.y_top), m.bar_bot_y - 18.0 * scale)
        if (not m.hold_rib_ok) and m.bar_row == 0:
            return max(float(self.y_top), m.bar_center_y - 6.0 * scale)
        return m.bar_center_y

    def _step_crop(
        self,
        frame_or_crop: np.ndarray,
        t: float,
        stats: VisionStats,
        record_only: bool,
        worker: _TouchWorker | None,
    ) -> None:
        stats.frames += 1
        metrics = self._analyze_crop_detailed(frame_or_crop)
        cooldown_s = self.vp.cooldown_ms / 1000.0
        hold_s = max(0.016, self.tp.tap_hold_ms / 1000.0)
        max_hold_s = self.vp.max_hold_ms / 1000.0
        flick_dy = int(round(self.tp.flick_distance * self.geo.height))
        flick_dur_s = max(0.032, self.tp.flick_duration_ms / 1000.0)
        flick_steps = max(2, int(self.tp.flick_steps))
        if self._prev_frame_t is not None:
            frame_dt = t - self._prev_frame_t
            if 0.001 <= frame_dt <= 0.080:
                if not self._ema_dt_init:
                    self._ema_dt_s = frame_dt
                    self._ema_dt_init = True
                else:
                    self._ema_dt_s = 0.90 * self._ema_dt_s + 0.10 * frame_dt
        self._prev_frame_t = t
        scale = self._y_scale
        kb_mode = bool(getattr(self.backend, "is_keyboard_lanes", False))
        extra_lag_s = min(0.030, max(0.0, self._ema_dt_s - 0.019) * 2.0)
        shift_s = (self._timing_shift_ms() / 1000.0) - extra_lag_s
        v_px_s = self._est_v_px_ms * 1000.0
        base_bias_s = -0.006
        tail_delay_s = (
            max(0.0, min(0.25, (self.geo.judge_y - (self.y_bot - 12.0 * scale)) / v_px_s - 0.005 + shift_s))
            if worker is not None
            else 0.0
        )
        flick_tail_delay_s = tail_delay_s
        ty = self.touch_y
        touched = False
        mid_delay_s = (
            max(0.0, min(0.28, (self.geo.judge_y - float(self.y_mid)) / v_px_s + shift_s))
            if worker is not None
            else 0.0
        )
        # 游戏规则：普通绿/金长条「无尾判」，晚松手 30~80ms 零惩罚且绝不断尾；
        # 仅带尾滑箭头的长条（tail_flick）使用独立的 kb_flick_rel_delay_s 保持精准尾滑时机
        kb_flick_rel_delay_s = min(0.25, tail_delay_s + 0.026) if (kb_mode and worker is not None) else tail_delay_s
        kb_rel_delay_s = min(0.28, tail_delay_s + 0.060) if (kb_mode and worker is not None) else tail_delay_s
        min_kb_hold_s = 0.055
        trace_events: list[dict[str, Any]] | None = [] if self.trace_hook is not None else None

        # 记录当前被他人斜滑占据的目标轨，避免把邻轨滑条绿带误触为新 Tap
        claimed_lanes = {
            st.cur_lane: idx for idx, st in enumerate(self._lanes) if st.active and st.holding
        }
        # 记录本帧已触发非长按音符的轨道 -> 宽键组已合并计数（单颗宽键上限 3 轨，绝不吞并相邻双押）
        fired_nonhold_this_frame: dict[int, int] = {}
        transferred_this_frame: set[int] = set()
        preempted_this_frame: set[int] = set()

        # 在线自校准当前曲目真实音符下落速度（px/ms，仅追踪底边未触底的纯净入窗非滑键音符）
        # 125 FPS DXGI 抓取 60 FPS 游戏画面时存在重复帧：仅在 bar_bot_y 真实下移（新鲜渲染帧）时采样，
        # 且同帧多轨双押/三押合并取中位数仅更新一次 EMA，彻底杜绝重复帧与多押拖低流速
        frame_v_samples: list[float] = []
        v_lo = self._init_v_px_ms * 0.65
        v_hi = self._init_v_px_ms * 1.65
        for lane, m in enumerate(metrics):
            st = self._lanes[lane]
            if m.head_ok and (m.bot_unclipped or m.unclipped) and (not m.hold_rib_ok) and (not m.is_flick):
                if st.track_y is None or st.track_t is None:
                    st.track_y = m.bar_bot_y
                    st.track_t = t
                    st.last_bot_y = m.bar_bot_y
                    st.track_fresh = False
                else:
                    dt_s = t - st.track_t
                    dy_px = m.bar_bot_y - st.track_y
                    step_dy = 0.0 if st.last_bot_y is None else (m.bar_bot_y - st.last_bot_y)
                    if dy_px < -2.0 * scale or dt_s > 0.085:
                        st.track_y = m.bar_bot_y
                        st.track_t = t
                        st.last_bot_y = m.bar_bot_y
                        st.track_fresh = False
                    elif step_dy >= 0.5:
                        if (not st.track_fresh) and dt_s < 0.013:
                            st.track_y = m.bar_bot_y
                            st.track_t = t
                            st.track_fresh = True
                        elif dt_s >= 0.013:
                            if 4.0 * scale <= dy_px <= max(45.0 * scale, self._init_v_px_ms * 125.0):
                                inst_v = dy_px / (dt_s * 1000.0)
                                if v_lo <= inst_v <= v_hi:
                                    frame_v_samples.append(inst_v)
                            st.track_y = m.bar_bot_y
                            st.track_t = t
                            st.track_fresh = True
                        st.last_bot_y = m.bar_bot_y
            else:
                st.track_y = None
                st.track_t = None
                st.last_bot_y = None
                st.track_fresh = False
        if frame_v_samples:
            frame_v = float(np.median(frame_v_samples))
            self._est_v_px_ms = max(v_lo, min(v_hi, 0.85 * self._est_v_px_ms + 0.15 * frame_v))
            v_px_s = self._est_v_px_ms * 1000.0

        for lane, m in enumerate(metrics):
            st = self._lanes[lane]
            if m.head_ok and m.static_head and not m.hold_rib_ok:
                if st.static_frames == 0:
                    st.static_since = t
                st.static_frames += 1
            else:
                st.static_frames = 0
                st.static_since = 0.0
            static_short_ok = (st.static_frames < 2) or ((t - st.static_since) < 0.015)
            static_long_ok = (st.static_frames < 3) or ((t - st.static_since) < 0.030)

            if lane in transferred_this_frame:
                continue

            # 首帧截断（bar_row==0）待发事件的次帧精确改期：
            # 若待发按下尚未到期，且本帧获得同一音符的未截断/底边清晰坐标，原地修正发键时刻消除截断偏早
            if st.pending_clipped and worker is not None:
                if (
                    t >= st.pending_down_t - 0.003
                    or (not m.head_ok)
                    or m.bar_bot_y < st.pending_bot_y - 4.0 * scale
                ):
                    st.pending_clipped = False
                elif (not st.is_flick or kb_mode) and (
                    m.unclipped
                    or (m.bot_unclipped and not st.pending_was_bot_unclipped)
                    or (m.bar_row > 0 and m.bar_bot_y < self.y_bot - 4.0 * scale)
                ):
                    v_ref_px_s = self._est_v_px_ms * 1000.0
                    ref_cy = (
                        m.bar_center_y
                        if (m.unclipped and (not st.is_flick) and (not m.hold_rib_ok))
                        else self._note_center_y(m)
                    )
                    new_arrive_s = max(0.0, self.geo.judge_y - ref_cy) / v_ref_px_s
                    new_delay_s = max(0.0, min(0.25, new_arrive_s + base_bias_s + shift_s))
                    raw_delta_s = (t + new_delay_s) - st.pending_down_t
                    delta_s = max(-0.030, min(0.030, raw_delta_s))
                    if abs(delta_s) >= 0.003:
                        eff_new_delay = max(0.0, (st.pending_down_t + delta_s) - t)
                        resched_ok = True
                        if not record_only and self.backend is not None and hasattr(worker, "reschedule_pending_down"):
                            resched_ok = worker.reschedule_pending_down(
                                st.finger, now() + eff_new_delay, st.pending_hold_s
                            )
                        if resched_ok:
                            st.pending_down_t = t + eff_new_delay
                            st.est_hit_at = t + new_arrive_s
                            if st.pending_is_hold:
                                st.hold_down_t = st.pending_down_t
                                st.hold_down_sched_at = now() + eff_new_delay
                            if trace_events is not None:
                                trace_events.append(
                                    {
                                        "t": t,
                                        "lane": lane,
                                        "kind": "reschedule",
                                        "delta_ms": round(delta_s * 1000.0, 2),
                                        "delay_s": eff_new_delay,
                                        "cy": ref_cy,
                                    }
                                )
                    if m.unclipped or m.bar_row > 0:
                        st.pending_clipped = False
                    else:
                        st.pending_was_bot_unclipped = True
                        st.pending_bot_y = m.bar_bot_y

            if st.active:
                if st.holding:
                    cur_l = st.cur_lane
                    cur_m = metrics[cur_l]
                    # 见新音符即抢占释放（覆盖蓝/白/金单键、粉/黄滑键、与旧条断开的新长条头）；
                    # 严禁误抢占本长条刚按下的起手头（past_start_cap）、尾滑箭头（tail_flick）或金色尾帽（hold_tail_ok）
                    past_start_cap = (t >= st.down_at + 0.085) and (
                        st.hold_down_t <= 0.0 or t >= st.hold_down_t + 0.020
                    )
                    new_note_head = (
                        cur_m.head_ok
                        and (not cur_m.is_beam)
                        and (not cur_m.full_green_beam)
                        and (not cur_m.tail_flick)
                    )
                    force_preempt_release = kb_mode and (
                        (cur_m.is_blue_tap and (not cur_m.is_green_head))
                        or (
                            past_start_cap
                            and new_note_head
                            and (
                                cur_m.is_flick
                                or (
                                    (not cur_m.hold_rib_ok)
                                    and (not cur_m.is_green_head)
                                    and (
                                        (
                                            cur_m.bar_row <= 8
                                            and (cur_m.unclipped or cur_m.bot_unclipped)
                                            and (cur_m.is_accent or cur_m.head_score >= 175.0)
                                        )
                                        or (
                                            (not cur_m.hold_tail_ok)
                                            and (cur_m.is_accent or cur_m.head_score >= 175.0)
                                        )
                                    )
                                )
                                or (
                                    cur_m.hold_rib_ok
                                    and (not cur_m.hold_tail_ok)
                                    and cur_m.bar_row <= 4
                                    and (cur_m.bar_gap or st.hold_miss_frames >= 1)
                                    and cur_m.head_score >= 165.0
                                )
                            )
                        )
                    )
                    # 长条超时防卡死；若活跃长条所在轨落入全新音符头，立即静默结束逻辑态并将新音符无缝接棒
                    if (t - st.down_at) >= max_hold_s or force_preempt_release:
                        keep_holding = False
                    elif cur_m.hold_rib_ok or cur_m.hold_bridge_ok or (
                        cur_m.gold_sustain_ok and (not cur_m.tail_flick)
                    ):
                        keep_holding = True
                    else:
                        # 优先检测相邻轨道斜滑（Curved Slide），避免残余 hold_tail_ok 拖住不滑导致丢轨
                        keep_holding = False
                        cand_order: list[int] = [cur_l - 1, cur_l + 1]
                        if (not cur_m.hold_tail_ok) and (not cur_m.head_ok) and (not cur_m.tail_flick):
                            cand_order.extend([cur_l - 2, cur_l + 2])
                        for cand in cand_order:
                            if (
                                0 <= cand < NUM_LANES
                                and cand not in claimed_lanes
                                and (self._lanes[cand] is st or not self._lanes[cand].active)
                            ):
                                cm = metrics[cand]
                                is_far = abs(cand - cur_l) > 1
                                if kb_mode:
                                    # 禁止滑入刚松手的邻轨（防 _prepare_kb_retrigger 提前 15~43ms 强拉其待执行松手出 FAST）
                                    if (t - self._lanes[cand].last_hold_end_at) <= 0.085:
                                        continue
                                    # 禁止 130ms 内往返乒乓横跳（A->B->A 导致早抬原轨或误抢邻轨新键出 FAST）
                                    if cand == st.last_slide_from_lane and (t - st.last_slide_at) <= 0.130:
                                        continue
                                    # 禁止滑入长条刚结束（0.18s 内）后的残余全高绿光柱（保留真实曲线绿条正常滑轨）
                                    if cm.full_green_beam and (t - self._lanes[cand].last_hold_end_at) <= 0.18:
                                        continue
                                    # 禁止由光柱态滑入相邻无头击打光柱（防残余光柱链式横滑抢判下颗音符出 BAD FAST）
                                    if cm.is_beam and (not cm.head_ok) and (
                                        cur_m.is_beam or (t - self._lanes[cand].last_hold_end_at) <= 0.25
                                    ):
                                        continue
                                    # 跨 2 轨大跳严禁从光柱态起跳、越过已占用或无丝带连贯的中间轨、或落入新音符头/击打光柱
                                    if is_far:
                                        mid_l = (cur_l + cand) // 2
                                        mm = metrics[mid_l]
                                        if (
                                            mid_l in claimed_lanes
                                            or cm.is_beam
                                            or cur_m.is_beam
                                            or cm.head_ok
                                            or not (mm.hold_rib_ok or mm.hold_lower_ok or mm.hold_tail_ok)
                                        ):
                                            continue
                                slide_hit = cm.hold_rib_ok or (
                                    (not is_far)
                                    and (not cur_m.hold_tail_ok)
                                    and (not cur_m.head_ok)
                                    and (cm.hold_lower_ok or cm.hold_tail_ok)
                                )
                                if slide_hit:
                                    claimed_lanes.pop(cur_l, None)
                                    claimed_lanes[cand] = cand if cand != lane else lane
                                    st.cur_lane = cand
                                    cx = self.lane_touch_x[cand]
                                    slide_delay_s = (
                                        (min(mid_delay_s, tail_delay_s + 0.018) if cm.hold_tail_ok else mid_delay_s)
                                        if (kb_mode and worker is not None)
                                        else tail_delay_s
                                    )
                                    if not record_only and self.backend is not None:
                                        if worker is not None:
                                            st.finger = worker.move_hold(
                                                st.finger, cx, ty, now() + slide_delay_s, target_lane=cand
                                            )
                                        elif kb_mode:
                                            old_f = st.finger
                                            self.backend.down(cand, cx, ty)
                                            if old_f >= 0 and old_f != cand:
                                                self.backend.up(old_f)
                                            st.finger = cand
                                            touched = True
                                        else:
                                            self.backend.move(st.finger, cx, ty)
                                            touched = True
                                    if trace_events is not None:
                                        trace_events.append(
                                            {"t": t, "lane": cand, "from_lane": cur_l, "kind": "slide_move", "delay_s": slide_delay_s}
                                        )
                                    if cand != lane and not self._lanes[cand].active:
                                        dst = self._lanes[cand]
                                        dst.active = True
                                        dst.holding = True
                                        dst.is_flick = False
                                        dst.down_at = st.down_at
                                        dst.release_at = t + max(hold_s, 0.095)
                                        dst.last_trigger_at = t
                                        dst.est_hit_at = st.est_hit_at
                                        dst.last_was_flick = False
                                        dst.last_hold_rib = True
                                        dst.finger = st.finger
                                        dst.cur_lane = cand
                                        dst.note_latched = True
                                        dst.prev_bar_row = 0
                                        dst.hold_down_sched_at = st.hold_down_sched_at
                                        dst.hold_down_t = st.hold_down_t
                                        dst.bridged_until = -10.0
                                        dst.hold_miss_frames = 0
                                        dst.hold_miss_since = 0.0
                                        dst.last_slide_from_lane = cur_l
                                        dst.last_slide_at = t
                                        dst.pending_clipped = False
                                        transferred_this_frame.add(cand)
                                        # 立即释放迁出原轨所有权，避免后续滑轨持续占住原轨遮盲后续单键
                                        st.active = False
                                        st.holding = False
                                        st.is_flick = False
                                        st.finger = -1
                                        st.cur_lane = lane
                                        st.last_trigger_at = t
                                        st.last_hold_end_at = t
                                        st.note_latched = False
                                        st.prev_bar_row = 10_000
                                        st.hold_down_sched_at = 0.0
                                        st.hold_down_t = 0.0
                                        st.bridged_until = -10.0
                                        st.hold_miss_frames = 0
                                        st.hold_miss_since = 0.0
                                        st.last_slide_from_lane = -1
                                        st.pending_clipped = False
                                    else:
                                        st.last_slide_from_lane = cur_l
                                        st.last_slide_at = t
                                    keep_holding = True
                                    break
                        # 仅在非击打光柱（not is_beam）时由 hold_tail_ok 延续长按；
                        # 若上方丝带已消失且尾条离窗仅剩击打光柱或已落入全新非绿单键，及时释放以免吞掉后续单键
                        tail_sustain = cur_m.hold_tail_ok and (not cur_m.is_beam)
                        if st.holding and not keep_holding and not force_preempt_release and (
                            tail_sustain
                            or (
                                cur_m.head_ok
                                and (not cur_m.tail_flick)
                                and (not cur_m.is_flick)
                                and (not cur_m.is_blue_tap)
                                and (cur_m.is_green_head or cur_m.is_accent or cur_m.hold_tail_ok)
                            )
                        ):
                            keep_holding = True

                    if st.holding:
                        cur_l = st.cur_lane
                        cur_m = metrics[cur_l]
                        tail_sustain = cur_m.hold_tail_ok and (not cur_m.is_beam)
                        if cur_m.tail_flick and cur_m.head_ok and worker is not None:
                            hf_cy = self._note_center_y(cur_m)
                            hf_delay_s = max(
                                0.0,
                                min(
                                    0.25,
                                    max(0.0, self.geo.judge_y - hf_cy) / v_px_s
                                    + (0.008 if kb_mode else -0.026)
                                    + shift_s,
                                ),
                            )
                        else:
                            hf_delay_s = kb_flick_rel_delay_s
                        # 普通无尾滑长条「宁晚勿早」：保留充足尾端覆盖余量，由新音符抢占 + _prepare_kb_retrigger 兜底提前 11ms 抬键
                        eff_rel_delay_s = (
                            max(kb_rel_delay_s, mid_delay_s + 0.025)
                            if (kb_mode and worker is not None and cur_m.hold_tail_ok)
                            else kb_rel_delay_s
                        )
                        eff_hf_delay_s = hf_delay_s
                        if kb_mode and worker is not None and st.hold_down_t > 0.0:
                            min_rel_delay = (st.hold_down_t + min_kb_hold_s) - t
                            eff_rel_delay_s = min(0.32, max(eff_rel_delay_s, min_rel_delay))
                            eff_hf_delay_s = min(0.30, max(eff_hf_delay_s, min_rel_delay))
                        if keep_holding:
                            st.hold_miss_frames = 0
                            st.hold_miss_since = 0.0
                            # 检测 Hold 尾滑（绿条已离开上方，且滑键已接近判定窗口或到达尾端时转上划释放）
                            if (
                                cur_m.tail_flick
                                and not cur_m.hold_rib_ok
                                and ((not kb_mode) or (t >= st.down_at + 0.045))
                                and (
                                    (not cur_m.hold_tail_ok)
                                    or cur_m.bar_bot_y >= self.y_bot - 22.0 * scale
                                    or (cur_m.head_ok and worker is not None and hf_delay_s <= 0.045)
                                )
                            ):
                                if trace_events is not None:
                                    trace_events.append(
                                        {"t": t, "lane": cur_l, "kind": "hold_flick_end", "delay_s": eff_hf_delay_s}
                                    )
                                self._finish_hold_flick(
                                    st, stats, t, ty, flick_dy, flick_dur_s, flick_steps, record_only, worker, eff_hf_delay_s
                                )
                                touched = True
                                claimed_lanes.pop(cur_l, None)
                            else:
                                st.release_at = t + max(hold_s, 0.095)
                        else:
                            if st.hold_miss_frames == 0:
                                st.hold_miss_since = t
                            st.hold_miss_frames += 1
                            if force_preempt_release or cur_m.tail_flick or (not kb_mode):
                                beam_release_ok = (
                                    force_preempt_release
                                    or (not cur_m.is_beam)
                                    or (st.hold_miss_frames >= 2 and (t - st.hold_miss_since) >= 0.015)
                                )
                            elif cur_m.is_beam:
                                # 普通长条物理抬键已由 kb_rel_delay_s (~88ms) 充分兜底，逻辑态在纯击打光柱上 18ms 即可释放，
                                # 防止已结束长条以僵尸态滞留 45ms 并在光柱上向邻轨/远轨误发 slide_move 抢判后续新键
                                beam_release_ok = (
                                    st.hold_miss_frames >= 2 and (t - st.hold_miss_since) >= 0.018
                                )
                            else:
                                # 125 FPS 下非光柱普通松手也要求至少 2 帧 / 16ms 持续离窗，防止单帧抖动误断
                                beam_release_ok = (
                                    st.hold_miss_frames >= 2 and (t - st.hold_miss_since) >= 0.016
                                )
                            if beam_release_ok and (
                                force_preempt_release
                                or t >= st.release_at
                                or not (cur_m.hold_rib_ok or tail_sustain or cur_m.hold_bridge_ok)
                            ):
                                if cur_m.tail_flick and not force_preempt_release:
                                    if trace_events is not None:
                                        trace_events.append(
                                            {"t": t, "lane": cur_l, "kind": "hold_flick_end", "delay_s": eff_hf_delay_s}
                                        )
                                    self._finish_hold_flick(
                                        st, stats, t, ty, flick_dy, flick_dur_s, flick_steps, record_only, worker, eff_hf_delay_s
                                    )
                                else:
                                    # 抢占场景同样使用充裕的 eff_rel_delay_s 预约兜底抬键（绝不 delay=0 提前截断旧长条！）；
                                    # 同帧新音符调度时由 _prepare_kb_retrigger_locked 精准在新键前 11ms 覆盖抬起
                                    rel_dly = eff_rel_delay_s
                                    if trace_events is not None:
                                        trace_events.append(
                                            {"t": t, "lane": cur_l, "kind": "hold_release", "delay_s": rel_dly}
                                        )
                                    self._finish_hold_release(st, stats, t, record_only, worker, rel_dly)
                                    if force_preempt_release:
                                        tail_st = self._lanes[cur_l]
                                        tail_st.note_latched = False
                                        tail_st.last_trigger_at = t - cooldown_s - 0.001
                                        preempted_this_frame.add(cur_l)
                                touched = True
                                claimed_lanes.pop(cur_l, None)
                else:
                    # 同步模式回退：非 worker 模式下兼容渐进上划移动与松手
                    if worker is None and st.is_flick and t >= st.down_at + 0.012:
                        if not record_only and self.backend is not None:
                            tx = self.lane_touch_x[lane]
                            self.backend.move(st.finger, tx, max(0, ty - flick_dy))
                            touched = True

                    # 若上一拍作为普通点击（或 kb_mode 下首帧误判为黄滑键的金色长条头）触发但下一帧确认上方有连续长条丝带，立即原地升级为 Hold
                    if (kb_mode or not st.is_flick) and m.hold_rib_ok and (not m.tail_flick) and (not m.is_beam) and (not m.full_green_beam) and ((t - st.last_hold_end_at) > 0.18):
                        st.holding = True
                        st.is_flick = False
                        st.last_was_flick = False
                        st.last_hold_rib = True
                        st.pending_clipped = False
                        st.release_at = t + max(hold_s, 0.055)
                        if st.hold_down_t <= 0.0:
                            st.hold_down_t = t
                        if worker is not None and st.hold_down_sched_at <= 0.0:
                            st.hold_down_sched_at = now() + tail_delay_s
                        stats.holds += 1
                        if worker is not None and not record_only:
                            tx = self.lane_touch_x[st.cur_lane]
                            st.finger = worker.upgrade_hold(st.finger, lane, tx, ty, now() + tail_delay_s)
                        claimed_lanes[lane] = lane
                    elif not st.is_flick and m.is_flick:
                        st.is_flick = True
                        st.last_was_flick = True
                        st.pending_clipped = False
                        st.critical = True
                        stats.taps = max(0, stats.taps - 1)
                        stats.flicks += 1
                        st.release_at = max(st.release_at, t + flick_dur_s)
                        if not record_only and self.backend is not None:
                            tx = self.lane_touch_x[st.cur_lane]
                            if worker is not None:
                                st.finger = worker.upgrade_flick(
                                    st.finger, lane, tx, ty, now(), flick_dy, flick_dur_s, flick_steps
                                )
                            elif st.finger >= 0:
                                self.backend.move(st.finger, tx, max(0, ty - flick_dy))
                                touched = True
                    elif t >= st.release_at:
                        if worker is None and not record_only and self.backend is not None and st.finger >= 0:
                            self.backend.up(st.finger)
                            touched = True
                        st.active = False
                        st.holding = False
                        st.is_flick = False
                        st.finger = -1
                        st.cur_lane = lane
                        st.hold_down_sched_at = 0.0
                        st.hold_down_t = 0.0
                        st.bridged_until = -10.0

            # 处理同轨同音符锁存（防止低速谱面同个下落条重复触发，同时支持高密连打/Gap/超时立刻解锁）
            if not st.active or (not st.holding):
                sp_scale = min(1.0, 5.5 / max(5.0, self.note_speed))
                since_trig = t - st.last_trigger_at
                flick_holdoff = st.last_was_flick and (t < st.est_hit_at + 0.055)
                bridge_holdoff = t < st.bridged_until
                if not m.head_ok:
                    # 击打光柱、闪烁/粉键暗缝、或 kb_mode 下音符触发 36ms 内尚未到判定线前的瞬态闪烁严禁提前解锁防同颗双触
                    keep_s = (0.085 if st.last_was_flick else 0.042) * sp_scale
                    hit_guard = (not st.last_was_flick) and (
                        (m.is_beam and (t < st.est_hit_at - 0.010))
                        or (kb_mode and (since_trig < 0.036) and (t < st.est_hit_at - 0.015))
                    )
                    if since_trig >= keep_s and (not hit_guard) and (not flick_holdoff) and (not bridge_holdoff):
                        st.note_latched = False
                        st.prev_bar_row = 10_000
                        st.bridged_until = -10.0
                elif st.note_latched:
                    note_passed = (
                        not st.active
                        and static_short_ok
                        and (not flick_holdoff)
                        and (not bridge_holdoff)
                        and (
                            (
                                not m.hold_rib_ok
                                and m.bar_row <= 6
                                and since_trig >= 0.072
                                and not (m.bar_row == 0 and (not m.bot_unclipped) and since_trig < 0.085)
                                and t >= st.est_hit_at - 0.040
                                and m.bar_gap
                            )
                            or (
                                m.hold_rib_ok
                                and (not m.is_beam)
                                and (not st.last_hold_rib)
                                and since_trig >= 0.065 * sp_scale
                            )
                            or ((not st.last_was_flick) and m.is_flick and since_trig >= 0.075 * sp_scale)
                            or (not m.hold_rib_ok and m.bar_row <= 8 and t >= st.est_hit_at + 0.015)
                        )
                    )
                    if (
                        note_passed
                        or (
                            static_short_ok
                            and (not flick_holdoff)
                            and (not bridge_holdoff)
                            and (not m.hold_rib_ok)
                            and m.bar_row <= 8
                            and since_trig >= 0.055 * sp_scale
                            and (
                                m.bar_row <= st.prev_bar_row - 6
                                or (m.bar_row <= 2 and st.prev_bar_row >= 4)
                            )
                        )
                    ):
                        st.note_latched = False
                        st.prev_bar_row = m.bar_row
                        st.bridged_until = -10.0
                    else:
                        st.prev_bar_row = max(st.prev_bar_row, m.bar_row)

            # 兜底延迟升级：若该轨刚在 105ms 内作为普通 Tap 调度（按键尚未抬起），随后数帧上方确认出现实体长条丝带，
            # 立即将该待执行 Tap 升级为长按，防止中央轨判定字短暂遮挡导致 1 秒长条整段漏按；
            # 严禁在金色单键自身击打爆闪（is_beam=True）或 Tap 已抬键后误升级重按导致抢判下颗音符出 BAD FAST
            if (
                not st.active
                and not st.holding
                and (kb_mode or not st.last_was_flick)
                and m.hold_rib_ok
                and (not m.tail_flick)
                and (not m.is_beam)
                and (not m.full_green_beam)
                and (0.0 < (t - st.last_nonhold_tap_at) <= 0.105)
                and ((not kb_mode) or st.hold_down_t <= 0.0 or t <= st.hold_down_t + hold_s + 0.005)
                and ((t - st.last_hold_end_at) > 0.18)
                and lane not in claimed_lanes
            ):
                st.active = True
                st.holding = True
                st.is_flick = False
                st.last_was_flick = False
                st.last_hold_rib = True
                st.cur_lane = lane
                st.down_at = st.last_nonhold_tap_at
                st.release_at = t + max(hold_s, 0.075)
                st.hold_miss_frames = 0
                st.hold_miss_since = 0.0
                stats.holds += 1
                if worker is not None and not record_only:
                    tx = self.lane_touch_x[lane]
                    up_f = lane if (st.finger < 0 and kb_mode) else st.finger
                    st.finger = worker.upgrade_hold(up_f, lane, tx, ty, now() + tail_delay_s)
                claimed_lanes[lane] = lane

            # 尝试触发新音符（结合音符真实像素位置与下落速度补偿精确落点延迟；拒绝静止 UI 弹窗误触发）
            # 长条结束后若紧跟真实新音符（蓝/白/金单键、滑键、金长条），允许零冷却穿透 note_latched 无缝重触发
            fresh_post_hold_note = (
                (st.last_hold_end_at == st.last_trigger_at)
                and (t > st.last_hold_end_at)
                and (not m.is_beam)
                and (not m.full_green_beam)
                and (
                    (m.hold_rib_ok and m.is_accent)
                    or (
                        kb_mode
                        and (not m.is_green_head)
                        and (
                            m.is_blue_tap
                            or m.is_flick
                            or m.is_accent
                            or ((m.unclipped or m.bot_unclipped) and m.head_score >= 175.0)
                        )
                    )
                )
            )
            if (
                not st.active
                and (not st.note_latched or fresh_post_hold_note)
                and m.head_ok
                and (m.hold_rib_ok or static_long_ok)
                and ((t - st.last_trigger_at) >= cooldown_s or fresh_post_hold_note)
            ):
                v_cur_px_s = self._est_v_px_ms * 1000.0
                if m.full_green_beam and (t - st.last_hold_end_at) <= 0.18:
                    # 长条刚松手 0.18s 内的无白核全高绿色击打光柱，禁止误启新 hold_start 抢判下一颗音符为 BAD FAST
                    continue
                if (not m.is_flick) and (not m.hold_rib_ok) and (not m.is_accent) and m.is_green_head:
                    st.note_latched = True
                    st.prev_bar_row = m.bar_row
                    continue
                if (
                    kb_mode
                    and (lane not in preempted_this_frame)
                    and (not m.is_flick)
                    and (not m.hold_rib_ok)
                    and (not m.is_blue_tap)
                    and (not m.is_accent)
                    and (not m.unclipped)
                    and m.head_score < 195.0
                    and m.bar_row >= 6
                    and (not m.bot_unclipped)
                    and (
                        (t - st.last_hold_end_at) <= 0.14
                        or (lane > 0 and (t - self._lanes[lane - 1].last_hold_end_at) <= 0.14)
                        or (lane + 1 < NUM_LANES and (t - self._lanes[lane + 1].last_hold_end_at) <= 0.14)
                    )
                ):
                    st.note_latched = True
                    st.prev_bar_row = m.bar_row
                    continue
                if (
                    m.chevron_tail
                    and not m.hold_rib_ok
                    and st.last_was_flick
                    and (t - st.last_trigger_at) <= max(0.22, 95.0 / max(100.0, v_cur_px_s))
                ):
                    st.note_latched = True
                    st.prev_bar_row = m.bar_row
                    continue
                if not m.hold_rib_ok and not m.is_flick:
                    adj_left = lane > 0 and m.bridge_left and (
                        ((t - self._lanes[lane - 1].last_trigger_at) <= 0.14 and m.bar_row >= 6)
                        or ((lane - 1) in claimed_lanes and (m.is_green_head or m.hold_tail_ok))
                    )
                    adj_right = lane + 1 < NUM_LANES and m.bridge_right and (
                        ((t - self._lanes[lane + 1].last_trigger_at) <= 0.14 and m.bar_row >= 6)
                        or ((lane + 1) in claimed_lanes and (m.is_green_head or m.hold_tail_ok))
                    )
                    if adj_left or adj_right:
                        st.note_latched = True
                        st.prev_bar_row = m.bar_row
                        continue
                # PC 宽键（跨 2~3 轨单颗非长按音符）单键去重：
                # 严格要求 solid_bridge（无端帽竖缝暗谷 dark_valley<=28 且 col_cov_min>=0.78），
                # 单颗宽键上限 3 轨，确保相邻双押（如 L0..2 | L3..5）绝不被合并吞键，同时避免光柱污染 is_accent 时错开双击
                if kb_mode and (not m.hold_rib_ok):
                    # 若当前轨与相邻已检出长条头的轨道紧密相连（宽体斜滑长条头），让位给丝带所在轨起按长条；
                    # 仅在邻轨本帧确实检出长条头（head_ok=True）时让位，避免持续长条丝带吞掉旁轨独立蓝单键
                    if (
                        lane + 1 < NUM_LANES
                        and (m.solid_bridge_right or metrics[lane + 1].solid_bridge_left)
                        and metrics[lane + 1].hold_rib_ok
                        and metrics[lane + 1].head_ok
                    ) or (
                        lane > 0
                        and (m.solid_bridge_left or metrics[lane - 1].solid_bridge_right)
                        and metrics[lane - 1].hold_rib_ok
                        and metrics[lane - 1].head_ok
                    ):
                        st.note_latched = True
                        st.prev_bar_row = m.bar_row
                        continue
                    bridged_nb: int | None = None
                    if lane > 0 and (
                        m.solid_bridge_left
                        or metrics[lane - 1].solid_bridge_right
                        or (
                            m.bridge_left
                            and self._lanes[lane - 1].last_solid_bridge_right
                            and (t - self._lanes[lane - 1].last_nonhold_tap_at) <= 0.045
                        )
                    ):
                        l_st = self._lanes[lane - 1]
                        if (lane - 1) in fired_nonhold_this_frame and fired_nonhold_this_frame[lane - 1] < 3:
                            bridged_nb = lane - 1
                        elif (lane - 1) not in fired_nonhold_this_frame and (
                            (not l_st.holding) and (t - l_st.last_nonhold_tap_at) <= 0.085
                        ):
                            bridged_nb = lane - 1
                    elif lane > 0 and m.bridge_left and m.is_accent:
                        l_st = self._lanes[lane - 1]
                        if l_st.holding and (t - l_st.down_at) <= 0.085:
                            bridged_nb = lane - 1
                    if bridged_nb is None and lane + 1 < NUM_LANES and (
                        m.solid_bridge_right
                        or metrics[lane + 1].solid_bridge_left
                        or (
                            m.bridge_right
                            and self._lanes[lane + 1].last_solid_bridge_left
                            and (t - self._lanes[lane + 1].last_nonhold_tap_at) <= 0.045
                        )
                    ):
                        r_st = self._lanes[lane + 1]
                        if (lane + 1) in fired_nonhold_this_frame and fired_nonhold_this_frame[lane + 1] < 3:
                            bridged_nb = lane + 1
                        elif (lane + 1) not in fired_nonhold_this_frame and (
                            (not r_st.holding) and (t - r_st.last_nonhold_tap_at) <= 0.085
                        ):
                            bridged_nb = lane + 1
                    elif bridged_nb is None and lane + 1 < NUM_LANES and m.bridge_right and m.is_accent:
                        r_st = self._lanes[lane + 1]
                        if r_st.holding and (t - r_st.down_at) <= 0.085:
                            bridged_nb = lane + 1
                    if bridged_nb is not None:
                        nb_st = self._lanes[bridged_nb]
                        st.note_latched = True
                        st.last_trigger_at = nb_st.last_nonhold_tap_at
                        st.last_nonhold_tap_at = nb_st.last_nonhold_tap_at
                        st.est_hit_at = nb_st.est_hit_at
                        st.bridged_until = nb_st.est_hit_at
                        st.last_was_flick = nb_st.last_was_flick
                        st.prev_bar_row = m.bar_row
                        grp_sz = fired_nonhold_this_frame.get(bridged_nb, 1) + 1
                        fired_nonhold_this_frame[lane] = grp_sz
                        continue
                if (
                    kb_mode
                    and m.hold_rib_ok
                    and m.is_accent
                    and (not m.unclipped)
                    and m.bar_row == 0
                    and (
                        (
                            lane > 0
                            and m.bridge_left
                            and self._lanes[lane - 1].holding
                            and (t - self._lanes[lane - 1].down_at) <= 0.10
                        )
                        or (
                            lane + 1 < NUM_LANES
                            and m.bridge_right
                            and self._lanes[lane + 1].holding
                            and (t - self._lanes[lane + 1].down_at) <= 0.10
                        )
                    )
                ):
                    st.note_latched = True
                    st.prev_bar_row = m.bar_row
                    continue
                if lane in claimed_lanes and not m.is_flick:
                    if (m.hold_rib_ok or m.is_green_head) and m.hold_tail_ok and not m.is_accent:
                        continue
                tx = self.lane_touch_x[lane]
                is_hold_start = (not m.is_flick) and m.hold_rib_ok and (not m.is_blue_tap)
                true_cy = self._note_center_y(m)
                dist_px = max(0.0, self.geo.judge_y - true_cy)
                arrive_s = dist_px / v_cur_px_s
                delay_s = (
                    max(0.0, min(0.25, arrive_s + base_bias_s + shift_s))
                    if worker is not None
                    else 0.0
                )
                flick_delay_s = delay_s
                st.active = True
                st.holding = is_hold_start
                st.is_flick = m.is_flick
                st.down_at = t
                st.last_trigger_at = t
                min_clip_stay = (
                    max(0.055, min(0.125, (50.0 * self.geo.height / 720.0) / max(0.2, self._est_v_px_ms) / 1000.0))
                    if (m.bar_row == 0 and not m.bot_unclipped)
                    else arrive_s
                )
                st.est_hit_at = t + max(arrive_s, min_clip_stay)
                st.last_was_flick = m.is_flick
                st.last_hold_rib = is_hold_start
                st.cur_lane = lane
                st.note_latched = True
                st.prev_bar_row = m.bar_row
                st.last_solid_bridge_left = m.solid_bridge_left
                st.last_solid_bridge_right = m.solid_bridge_right
                st.hold_miss_frames = 0
                st.hold_miss_since = 0.0
                st.last_slide_from_lane = -1
                st.pending_clipped = (
                    worker is not None
                    and (not m.unclipped)
                    and (m.bar_row == 0 or m.bot_unclipped)
                    and (not m.is_flick or kb_mode)
                )
                st.pending_was_bot_unclipped = m.bot_unclipped
                st.pending_bot_y = m.bar_bot_y
                st.pending_down_t = t + delay_s
                st.pending_is_hold = is_hold_start
                st.pending_hold_s = None if is_hold_start else hold_s

                if m.is_flick:
                    st.last_nonhold_tap_at = t
                    fired_nonhold_this_frame[lane] = 1
                    stats.flicks += 1
                    st.release_at = t + (hold_s if kb_mode else flick_dur_s)
                    if kb_mode:
                        st.hold_down_t = t + flick_delay_s
                        st.hold_down_sched_at = (now() + flick_delay_s) if worker is not None else 0.0
                    if trace_events is not None:
                        trace_events.append(
                            {
                                "t": t,
                                "lane": lane,
                                "kind": "flick",
                                "delay_s": flick_delay_s,
                                "cy": true_cy,
                                "v_px_ms": self._est_v_px_ms,
                                "score": m.head_score,
                            }
                        )
                    if not record_only and self.backend is not None:
                        if worker is not None:
                            st.finger = worker.schedule_flick(
                                lane, tx, ty, now() + flick_delay_s, flick_dy, flick_dur_s, flick_steps
                            )
                        else:
                            st.finger = lane
                            self.backend.down(lane, tx, ty)
                            touched = True
                elif is_hold_start:
                    stats.taps += 1
                    stats.holds += 1
                    st.release_at = t + max(hold_s, 0.065)
                    st.hold_down_t = t + delay_s
                    down_at_w = (now() + delay_s) if worker is not None else 0.0
                    st.hold_down_sched_at = down_at_w
                    claimed_lanes[lane] = lane
                    if trace_events is not None:
                        trace_events.append(
                            {
                                "t": t,
                                "lane": lane,
                                "kind": "hold_start",
                                "delay_s": delay_s,
                                "cy": true_cy,
                                "v_px_ms": self._est_v_px_ms,
                                "score": m.head_score,
                            }
                        )
                    if not record_only and self.backend is not None:
                        if worker is not None:
                            st.finger = worker.start_hold(lane, tx, ty, down_at_w)
                        else:
                            st.finger = lane
                            self.backend.down(lane, tx, ty)
                            touched = True
                else:
                    st.last_nonhold_tap_at = t
                    fired_nonhold_this_frame[lane] = 1
                    stats.taps += 1
                    st.release_at = t + hold_s
                    st.hold_down_t = t + delay_s
                    down_at_w = (now() + delay_s) if worker is not None else 0.0
                    st.hold_down_sched_at = down_at_w
                    if trace_events is not None:
                        trace_events.append(
                            {
                                "t": t,
                                "lane": lane,
                                "kind": "tap",
                                "delay_s": delay_s,
                                "cy": true_cy,
                                "v_px_ms": self._est_v_px_ms,
                                "score": m.head_score,
                            }
                        )
                    if not record_only and self.backend is not None:
                        if worker is not None:
                            st.finger = worker.schedule_tap(lane, tx, ty, down_at_w, hold_s)
                        else:
                            st.finger = lane
                            self.backend.down(lane, tx, ty)
                            touched = True

        if touched and worker is None and self.backend is not None:
            self.backend.flush()
        if self.trace_hook is not None and self._last_sub is not None and trace_events is not None:
            try:
                self.trace_hook(self._last_sub, t, metrics, trace_events)
            except Exception:
                logger.debug("视觉打歌 trace_hook 异常", exc_info=True)

    def _finish_hold_release(
        self,
        st: _LaneState,
        stats: VisionStats,
        t: float,
        record_only: bool,
        worker: _TouchWorker | None,
        delay_s: float = 0.0,
    ) -> None:
        if not record_only and self.backend is not None and st.finger >= 0:
            if worker is not None:
                rel_at = now() + delay_s
                if getattr(self.backend, "is_keyboard_lanes", False) and st.hold_down_sched_at > 0.0:
                    rel_at = max(rel_at, st.hold_down_sched_at + 0.055)
                worker.release_hold(st.finger, rel_at)
            else:
                self.backend.up(st.finger)
        tail_st = self._lanes[st.cur_lane]
        tail_st.last_trigger_at = t
        tail_st.last_hold_end_at = t
        tail_st.last_hold_rib = False
        tail_st.note_latched = True
        tail_st.prev_bar_row = 0
        tail_st.hold_miss_frames = 0
        tail_st.hold_miss_since = 0.0
        st.active = False
        st.holding = False
        st.hold_miss_frames = 0
        st.hold_miss_since = 0.0
        st.is_flick = False
        st.finger = -1
        st.last_trigger_at = t
        st.last_hold_end_at = t
        st.hold_down_sched_at = 0.0
        st.hold_down_t = 0.0
        st.bridged_until = -10.0
        st.last_slide_from_lane = -1
        st.pending_clipped = False

    def _finish_hold_flick(
        self,
        st: _LaneState,
        stats: VisionStats,
        t: float,
        ty: int,
        flick_dy: int,
        flick_dur_s: float,
        flick_steps: int,
        record_only: bool,
        worker: _TouchWorker | None,
        delay_s: float = 0.0,
    ) -> None:
        stats.flicks += 1
        cx = self.lane_touch_x[st.cur_lane]
        if not record_only and self.backend is not None and st.finger >= 0:
            if worker is not None:
                rel_at = now() + delay_s
                if getattr(self.backend, "is_keyboard_lanes", False) and st.hold_down_sched_at > 0.0:
                    rel_at = max(rel_at, st.hold_down_sched_at + 0.055)
                worker.flick_release_hold(st.finger, cx, ty, rel_at, flick_dy, flick_dur_s, flick_steps)
            else:
                self.backend.move(st.finger, cx, max(0, ty - flick_dy))
                self.backend.up(st.finger)
        tail_st = self._lanes[st.cur_lane]
        tail_st.last_trigger_at = t
        tail_st.last_hold_end_at = t
        tail_st.last_hold_rib = False
        tail_st.note_latched = True
        tail_st.prev_bar_row = 0
        tail_st.hold_miss_frames = 0
        tail_st.hold_miss_since = 0.0
        st.active = False
        st.holding = False
        st.hold_miss_frames = 0
        st.hold_miss_since = 0.0
        st.is_flick = False
        st.finger = -1
        st.last_trigger_at = t
        st.last_hold_end_at = t
        st.hold_down_sched_at = 0.0
        st.hold_down_t = 0.0
        st.bridged_until = -10.0
        st.last_slide_from_lane = -1
        st.pending_clipped = False

    def run(
        self,
        source: FrameSource,
        stop: threading.Event | None = None,
        max_duration_s: float = 210.0,
        idle_timeout_s: float = 12.0,
        record_only: bool | None = None,
        pause_template: np.ndarray | None = None,
        guard_lost_s: float = 2.0,
    ) -> VisionStats:
        """循环读取画面并实时打歌，直到 ``stop`` 置位、暂停按钮消失、连续无音符或超时。"""
        rec = self.record_only if record_only is None else record_only
        self.reset()
        stats = VisionStats()
        self.last_stats = stats
        start_t = now()
        last_note_t = start_t
        started_notes = False
        armed = pause_template is None
        last_guard_t: float | None = None
        last_t: float | None = None
        lost_since: float | None = None
        has_region = callable(getattr(source, "grab_region", None))
        grab_fg_fn = getattr(source, "grab_foreground", None)
        has_fg_grab = callable(grab_fg_fn)
        grab_rect_fn = getattr(source, "grab_rect", None)
        has_rect_grab = callable(grab_rect_fn)
        p_roi = pause_roi_rect(self.geo.width, self.geo.height, pause_template) if pause_template is not None else None
        worker = _TouchWorker(self.backend, self.tp) if (not rec and self.backend is not None) else None

        # PC 异步暂停护栏线程：把每 0.85s 一次的右上角 BitBlt 移出主抓帧循环，彻底消除双 BitBlt 导致的 33ms 周期掉帧
        use_async_guard = bool(has_region and has_rect_grab and p_roi is not None and pause_template is not None)
        guard_stop = threading.Event()
        guard_state: dict[str, Any] = {"lost_since": None, "ended": False}
        guard_thread: threading.Thread | None = None

        def _guard_poller() -> None:
            assert p_roi is not None and pause_template is not None and callable(grab_rect_fn)
            step = 0.85 if guard_lost_s >= 1.8 else 0.45
            while not guard_stop.is_set():
                if stop is not None and stop.is_set():
                    return
                if not armed:
                    guard_stop.wait(0.08)
                    continue
                try:
                    roi_img, t_g = grab_rect_fn(*p_roi)
                    if pause_visible_roi(roi_img, pause_template):
                        guard_state["lost_since"] = None
                    else:
                        ls = guard_state["lost_since"] or t_g
                        guard_state["lost_since"] = ls
                        if t_g - ls >= guard_lost_s:
                            guard_state["ended"] = True
                            return
                except Exception:
                    logger.debug("异步暂停护栏检查异常", exc_info=True)
                guard_stop.wait(step if guard_state["lost_since"] is None else 0.25)

        if use_async_guard:
            guard_thread = threading.Thread(target=_guard_poller, name="VisionPauseGuard", daemon=True)
            guard_thread.start()

        with high_resolution_timer(), raised_thread_priority():
            try:
                while now() - start_t < max_duration_s:
                    if stop is not None and stop.is_set():
                        break

                    if not armed:
                        frame, t = grab_fg_fn() if has_fg_grab else source.grab()
                        if last_guard_t is None or t - last_guard_t >= 0.10:
                            last_guard_t = t
                            if pause_visible(frame, pause_template):
                                armed = True
                                self.reset()
                                last_note_t = t
                                last_t = t
                                last_guard_t = t
                                logger.debug("视觉打歌检测到演奏 HUD，开始检测音符")
                        continue

                    if use_async_guard:
                        if guard_state["ended"]:
                            ls = guard_state["lost_since"]
                            dur_lost = (now() - ls) if ls is not None else guard_lost_s
                            if worker is not None:
                                worker.cancel_all()
                            elif not rec and self.backend is not None:
                                self.backend.release_all()
                            logger.info("演奏画面已结束/切出（%.1fs），结束视觉打歌", dur_lost)
                            break
                        if guard_state["lost_since"] is not None:
                            if worker is not None:
                                worker.cancel_all()
                            elif not rec and self.backend is not None:
                                self.backend.release_all()
                            time.sleep(0.02)
                            continue
                        crop_or_frame, t = source.grab_region(self.y_top, self.y_bot)  # type: ignore[attr-defined]
                        last_t = t
                    else:
                        guard_step = 0.85 if guard_lost_s >= 1.8 else 0.45
                        need_guard = pause_template is not None and (
                            last_guard_t is None or last_t is None or (last_t - last_guard_t) >= guard_step - 0.02
                        )
                        if not has_region or need_guard:
                            frame, t = grab_fg_fn() if has_fg_grab else source.grab()
                            last_t = t
                            if pause_template is not None and (last_guard_t is None or t - last_guard_t >= guard_step):
                                last_guard_t = t
                                if pause_visible(frame, pause_template):
                                    lost_since = None
                                else:
                                    lost_since = lost_since or t
                                    if worker is not None:
                                        worker.cancel_all()
                                    elif not rec and self.backend is not None:
                                        self.backend.release_all()
                                    if t - lost_since >= guard_lost_s:
                                        logger.info("演奏画面已结束/切出（%.1fs），结束视觉打歌", t - lost_since)
                                        break
                                    continue
                            crop_or_frame = frame
                        else:
                            crop_or_frame, t = source.grab_region(self.y_top, self.y_bot)  # type: ignore[attr-defined]
                            last_t = t

                    prev_count = stats.taps + stats.flicks
                    self._step_crop(crop_or_frame, t, stats, record_only=rec, worker=worker)
                    if stats.taps + stats.flicks > prev_count:
                        started_notes = True
                        last_note_t = t
                    elif started_notes and (t - last_note_t) >= idle_timeout_s and not any(l.active for l in self._lanes):
                        logger.info("连续 %.1fs 未检测到新音符，视觉打歌结束", idle_timeout_s)
                        break
            finally:
                guard_stop.set()
                if guard_thread is not None:
                    guard_thread.join(timeout=0.5)
                if worker is not None:
                    worker.close()
                if not rec and self.backend is not None:
                    try:
                        self.backend.release_all()
                    except Exception:
                        logger.exception("释放视觉打歌触点失败")
        stats.duration_s = now() - start_t
        logger.info(
            "视觉打歌完成：共 %d 帧 (%.1ffps)，点击 %d，上划 %d，长条 %d",
            stats.frames,
            stats.fps,
            stats.taps,
            stats.flicks,
            stats.holds,
        )
        return stats
