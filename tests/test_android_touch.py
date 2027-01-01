"""Phase 1 单元测试：全面屏 12 小格几何、宽屏右锚点守卫、10 指触屏看谱编译器、异步调度与 scrcpy 真机后端。"""

from __future__ import annotations

import ast
import io
import random
import socket
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from holodreams_auto.commands import overlay_geometry
from holodreams_auto.config import Config, DeviceConfig, TouchParams, VisionPlayParams, sync_config_aliases
from holodreams_auto.device import adb
from holodreams_auto.device.android_scrcpy import (
    ACTION_DOWN,
    ACTION_MOVE,
    ACTION_UP,
    CODEC_ID_H264,
    CONTROL_MSG_INJECT_TOUCH_EVENT,
    PACKET_FLAG_CONFIG,
    PACKET_FLAG_KEY_FRAME,
    PACKET_FLAG_SESSION,
    PRESSURE_DOWN,
    PRESSURE_UP,
    REMOTE_SERVER_PATH,
    SCRCPY_SERVER_SHA256,
    AndroidScrcpyFrameSource,
    AndroidScrcpySession,
    AndroidScrcpyTouch,
    build_server_launch_cmd,
    decode_inject_touch_event,
    default_scrcpy_server_path,
    encode_inject_touch_event,
    open_android_device,
    parse_device_meta,
    parse_packet_header,
    parse_video_header,
    verify_server_binary,
)
from holodreams_auto.geometry import Geometry, GeometryParams, Span, is_wide_aspect
from holodreams_auto.player.chart import (
    BpmPoint,
    Chart,
    ChartPlan,
    SlideNote,
    SlidePoint,
    SpeedPoint,
    TapNote,
    TouchChartPlan,
    TouchEvent,
    apply_humanize_to_plan,
    apply_humanize_to_touch_plan,
    compile_chart_to_touch,
    load_chart,
)
from holodreams_auto.player.chart_player import (
    ChartPlayer,
    _TouchDispatchWorker,
    compute_early_prelock_spec,
)
from holodreams_auto.player.vision import _LaneAnalysis
from holodreams_auto.player.guard import (
    DESIGN_H,
    DESIGN_W,
    LIFE_BAR,
    MATCH_THRESHOLD,
    PAUSE_POS,
    life_bar_roi_rect,
    life_fill,
    load_template,
    pause_match,
    pause_roi_rect,
    pause_score,
    pause_visible,
)
from tools.chart_play_lab import audit_touch_invariants


def _make_chart(taps: list[TapNote], slides: list[SlideNote], bpm: float = 120.0) -> Chart:
    return Chart(
        music_id="test_touch",
        difficulty="expert",
        score_level=28,
        measure_count=32,
        wave_offset_s=0.0,
        base_bpm=bpm,
        bpms=[BpmPoint(beat=0.0, bpm=bpm, time_s=0.0)],
        speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
        taps=taps,
        slides=slides,
    )


class _RecordingTouchBackend:
    """记录全部 down/move/up/flush/release_all 事件序列的 Mock 触屏后端。"""

    is_keyboard_lanes: bool = False

    def __init__(self) -> None:
        self.ops: list[tuple] = []
        self.flush_count: int = 0
        self.batches: list[list[tuple]] = []
        self._cur_batch: list[tuple] = []
        self._lock = threading.Lock()

    def down(self, finger: int, x: int, y: int) -> None:
        with self._lock:
            item = ("down", finger, x, y)
            self.ops.append(item)
            self._cur_batch.append(item)

    def move(self, finger: int, x: int, y: int) -> None:
        with self._lock:
            item = ("move", finger, x, y)
            self.ops.append(item)
            self._cur_batch.append(item)

    def up(self, finger: int) -> None:
        with self._lock:
            item = ("up", finger)
            self.ops.append(item)
            self._cur_batch.append(item)

    def flush(self) -> None:
        with self._lock:
            self.flush_count += 1
            if self._cur_batch:
                self.batches.append(list(self._cur_batch))
                self._cur_batch.clear()

    def release_all(self) -> None:
        with self._lock:
            self.ops.append(("release_all",))

    def tap(self, x: int, y: int, hold_s: float = 0.06) -> None:
        self.down(9, x, y)
        self.flush()
        self.up(9)
        self.flush()

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_s: float = 0.35, steps: int = 16) -> None:
        self.down(9, x1, y1)
        self.flush()
        self.move(9, x2, y2)
        self.flush()
        self.up(9)
        self.flush()


class _KeyboardBackendStub(_RecordingTouchBackend):
    is_keyboard_lanes: bool = True


class TestWideGeometryAndGuard(unittest.TestCase):
    def test_16_9_geometry_is_mathematically_identical(self) -> None:
        p = GeometryParams()
        for w, h in ((1280, 720), (1920, 1080), (2560, 1440)):
            geo = Geometry(w, h, p)
            self.assertFalse(is_wide_aspect(w, h))
            self.assertFalse(geo.is_wide)
            self.assertEqual(geo.pad_x, 0.0)
            self.assertEqual(geo.ref_width, float(w))
            self.assertAlmostEqual(geo.x_at(0.0), p.lane_left * w, places=9)
            self.assertAlmostEqual(geo.x_at(24.0), p.lane_right * w, places=9)
            self.assertAlmostEqual(geo.center_x, (p.lane_left + p.lane_right) * 0.5 * w, places=9)
            # 12 小格精确映射与 0..24 单位严格一致
            for sub in range(12):
                self.assertAlmostEqual(geo.sublane_x(sub), geo.lane_x(sub, lanes=12), places=9)
                self.assertAlmostEqual(geo.x_at_sublane(sub + 0.5), geo.x_at((sub + 0.5) * 2.0), places=9)
            self.assertAlmostEqual(geo.sublane_x(2, 3), geo.x_at_sublane(3.5), places=9)
            sp = Span.from_sublane(3, 2)
            self.assertEqual((sp.left, sp.right), (6.0, 10.0))

    def test_2000x900_and_20_9_21_9_wide_geometry_regression(self) -> None:
        p = GeometryParams()
        # 2000x900（20:9 全面屏实测回归）
        g2000 = Geometry(2000, 900, p)
        self.assertTrue(g2000.is_wide)
        self.assertAlmostEqual(g2000.ref_width, 1600.0, places=6)
        self.assertAlmostEqual(g2000.pad_x, 200.0, places=6)
        self.assertAlmostEqual(g2000.judge_y, 0.8056 * 900.0, places=6)
        self.assertAlmostEqual(g2000.x_at(0.0), 200.0 + p.lane_left * 1600.0, places=6)
        self.assertAlmostEqual(g2000.x_at(24.0), 200.0 + p.lane_right * 1600.0, places=6)
        self.assertAlmostEqual(g2000.center_x, 200.0 + (p.lane_left + p.lane_right) * 0.5 * 1600.0, places=6)
        # 12 小格等距严格递增，且中心落在画面水平中线附近（~999.36px）
        sub_xs = [g2000.sublane_x(i) for i in range(12)]
        step_px = (p.lane_right - p.lane_left) * 1600.0 / 12.0
        for i in range(11):
            self.assertAlmostEqual(sub_xs[i + 1] - sub_xs[i], step_px, places=6)
        self.assertAlmostEqual(0.5 * (sub_xs[0] + sub_xs[-1]), g2000.center_x, places=6)

        # 21:9 (2520x1080) 与 19.5:9 (2340x1080) 均按 W16=1920 居中
        g21 = Geometry(2520, 1080, p)
        g16_1080 = Geometry(1920, 1080, p)
        self.assertTrue(g21.is_wide)
        self.assertAlmostEqual(g21.pad_x, 300.0, places=6)
        self.assertAlmostEqual(g21.x_at_sublane(6.0) - 300.0, g16_1080.x_at_sublane(6.0), places=6)

        g195 = Geometry(2340, 1080, p)
        self.assertTrue(g195.is_wide)
        self.assertAlmostEqual(g195.pad_x, 210.0, places=6)
        self.assertAlmostEqual(g195.x_at(0.0) - 210.0, g16_1080.x_at(0.0), places=6)

        # overlay_geometry 在 2000x900 下绘制 12 小格线不报错且改动像素
        blank = np.zeros((900, 2000, 3), dtype=np.uint8)
        over = overlay_geometry(blank, g2000, Config())
        self.assertEqual(over.shape, blank.shape)
        self.assertGreater(int(over.sum()), 0)

    def test_wide_right_anchored_pause_and_life_bar_both_landscape_orientations(self) -> None:
        tpl = load_template()
        self.assertIsNotNone(tpl)
        assert tpl is not None
        th, tw = tpl.shape[:2]

        # 16:9 下保持原公式恒等
        rx, ry, rw, rh = life_bar_roi_rect(1280, 720)
        self.assertEqual((rx, ry, rw, rh), LIFE_BAR)

        # 宽屏 2000x900 正横屏（无右侧挖孔）与反横屏（右侧挖孔将 HUD 左推 72 设计像素）
        for w, h, cutout_shift_d in ((2000, 900, 0.0), (2000, 900, 72.0), (2520, 1080, 60.0)):
            scale = h / float(DESIGN_H)
            frame = np.full((h, w, 3), 20, dtype=np.uint8)

            # 右锚点贴入缩放后的真实暂停键模板
            pw_s = max(1, round(tw * scale))
            ph_s = max(1, round(th * scale))
            tpl_s = cv2.resize(tpl, (pw_s, ph_s), interpolation=cv2.INTER_LINEAR)
            px = round(w - (DESIGN_W - PAUSE_POS[0] + cutout_shift_d) * scale)
            py = round(PAUSE_POS[1] * scale)
            frame[py : py + ph_s, px : px + pw_s] = tpl_s

            # 右锚点绘制满血亮血条
            lx, ly, lw, lh = life_bar_roi_rect(w, h, x_shift_design=cutout_shift_d)
            frame[ly : ly + lh, lx : lx + lw] = (230, 230, 230)

            p_rect = pause_roi_rect(w, h, tpl)
            # 搜索框覆盖实际暂停键位置
            self.assertLessEqual(p_rect[0], px)
            self.assertGreaterEqual(p_rect[0] + p_rect[2], px + pw_s)

            score, est_shift = pause_match(frame, tpl)
            self.assertGreaterEqual(score, MATCH_THRESHOLD, f"({w}x{h}, shift={cutout_shift_d}) score={score}")
            self.assertTrue(pause_visible(frame, tpl))
            self.assertGreaterEqual(pause_score(frame, tpl), MATCH_THRESHOLD)
            if cutout_shift_d > 0:
                self.assertAlmostEqual(est_shift, cutout_shift_d, delta=4.0)
            else:
                self.assertLess(est_shift, 4.0)

            # 满血与空血检测
            self.assertGreaterEqual(life_fill(frame, x_shift_design=est_shift), 0.90)
            frame[ly : ly + lh, lx : lx + lw] = (30, 30, 30)
            self.assertLess(life_fill(frame, x_shift_design=est_shift), 0.05)


class TestTouchCompilerAndScheduler(unittest.TestCase):
    def test_tap_double_flick_and_lead_ms(self) -> None:
        taps = [
            TapNote(beat=2.0, time_s=1.000, lane=3, width=3, is_flick=False),  # center = 4.5
            TapNote(beat=4.0, time_s=2.000, lane=0, width=2, is_flick=True),   # center = 1.0
            TapNote(beat=4.0, time_s=2.000, lane=10, width=2, is_flick=True),  # center = 11.0
        ]
        ch = _make_chart(taps, [])
        plan = compile_chart_to_touch(
            ch,
            tap_hold_s=0.035,
            flick_duration_s=0.030,
            flick_steps=4,
            flick_distance=0.12,
            tap_flick_lead_ms=8.0,
        )
        inv = audit_touch_invariants(ch, plan)
        self.assertEqual(inv["same_finger_overlaps"], 0)
        self.assertEqual(inv["missed_taps"], 0)
        self.assertEqual(inv["missed_flicks"], 0)
        self.assertEqual(inv["invalid_flick_seqs"], 0)

        # 单键精确落在 4.5，按住 35ms
        tap_nid = plan.note_assignments[0]["note_id"]
        tap_evs = [e for e in plan.events if e.note_id == tap_nid]
        self.assertEqual([e.op for e in tap_evs], ["down", "up"])
        self.assertAlmostEqual(tap_evs[0].sublane, 4.5, places=6)
        self.assertAlmostEqual(tap_evs[1].time_s - tap_evs[0].time_s, 0.035, places=6)

        # 同拍双划：互异手指、提前 8ms 起划、4 步平滑上划到 -0.12、总耗时 30ms
        f_assigns = [a for a in plan.note_assignments if a["kind"] == "flick"]
        self.assertEqual(len(f_assigns), 2)
        self.assertNotEqual(f_assigns[0]["finger"], f_assigns[1]["finger"])
        for fa in f_assigns:
            fevs = [e for e in plan.events if e.note_id == fa["note_id"]]
            self.assertEqual([e.op for e in fevs], ["down", "move", "move", "move", "move", "up"])
            self.assertAlmostEqual(fevs[0].time_s, 1.992, places=6)
            self.assertAlmostEqual(fevs[-1].time_s - fevs[0].time_s, 0.030, places=6)
            self.assertAlmostEqual(fevs[-1].time_s - fevs[-2].time_s, 0.002, places=6)
            self.assertAlmostEqual(fevs[-1].y_offset, -0.12, places=6)
            ys = [e.y_offset for e in fevs[1:-1]]
            self.assertTrue(all(ys[i] > ys[i + 1] for i in range(len(ys) - 1)))

    def test_touch_flick_new_defaults_and_2ms_tail_step(self) -> None:
        """校验触屏划键新默认参数（0.18 / 42ms / 14ms / 12ms）与末步 move 后 2ms 紧接 up 序列。"""
        tp = TouchParams()
        self.assertAlmostEqual(tp.chart_flick_distance, 0.18, places=6)
        self.assertAlmostEqual(tp.chart_flick_duration_ms, 42.0, places=6)
        self.assertAlmostEqual(tp.tap_flick_lead_ms, 14.0, places=6)
        self.assertAlmostEqual(tp.end_flick_lead_ms, 12.0, places=6)

        tap_flk = TapNote(beat=2.0, time_s=1.000, lane=2, width=2, is_flick=True)
        sld_flk = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=4.0, time_s=2.000, lane=8, width=2, kind="start"),
                SlidePoint(beat=5.0, time_s=2.500, lane=8, width=2, kind="flick_end"),
            ],
        )
        ch = _make_chart([tap_flk], [sld_flk])
        plan = compile_chart_to_touch(ch)
        inv = audit_touch_invariants(ch, plan)
        self.assertEqual(inv["missed_flicks"], 0)
        self.assertEqual(inv["missed_slide_flicks"], 0)
        self.assertEqual(inv["invalid_flick_seqs"], 0)

        # 单滑键：提前 14ms 起划，4 步均匀推进至 t_up - 2ms，上划距离 -0.18，总时长 42ms
        tf_a = next(a for a in plan.note_assignments if a["kind"] == "flick")
        tf_evs = [e for e in plan.events if e.note_id == tf_a["note_id"]]
        self.assertEqual([e.op for e in tf_evs], ["down", "move", "move", "move", "move", "up"])
        self.assertAlmostEqual(tf_evs[0].time_s, 1.000 - 0.014, places=6)
        self.assertAlmostEqual(tf_evs[-1].time_s - tf_evs[0].time_s, 0.042, places=6)
        self.assertAlmostEqual(tf_evs[-1].time_s - tf_evs[-2].time_s, 0.002, places=6)
        self.assertAlmostEqual(tf_evs[-2].y_offset, -0.18, places=6)
        self.assertAlmostEqual(tf_evs[-1].y_offset, -0.18, places=6)
        # 4 步 move 步长均匀（每步 10ms）
        mv_dts = [tf_evs[i + 1].time_s - tf_evs[i].time_s for i in range(0, 4)]
        for dt_step in mv_dts:
            self.assertAlmostEqual(dt_step, 0.010, places=6)

        # 长条尾滑：提前 12ms 起划，4 步推进至 t_up - 2ms，上划距离 -0.18，总时长 42ms
        sf_a = next(a for a in plan.note_assignments if a.get("slide_index") == 0)
        sf_evs = [e for e in plan.events if e.note_id == sf_a["note_id"]]
        sf_mvs = [e for e in sf_evs if e.reason == "slide_flick_move"]
        sf_up = next(e for e in sf_evs if e.reason == "slide_flick_up")
        self.assertEqual(len(sf_mvs), 4)
        self.assertAlmostEqual(sf_up.time_s, (2.500 - 0.012) + 0.042, places=6)
        self.assertAlmostEqual(sf_up.time_s - sf_mvs[-1].time_s, 0.002, places=6)
        self.assertAlmostEqual(sf_mvs[-1].y_offset, -0.18, places=6)
        self.assertAlmostEqual(sf_up.y_offset, -0.18, places=6)

    def test_curved_bezier_slide_end_flick_and_stacked_slides(self) -> None:
        # 贝塞尔弯条（普通尾）+ 斜滑尾滑 + 12 条堆叠装饰长条（类似 m0184_expert）
        bezier_slide = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=2.0, time_s=1.0, lane=0, width=2, kind="start"),
                SlidePoint(beat=3.0, time_s=1.5, lane=10, width=2, kind="bezier"),
                SlidePoint(beat=4.0, time_s=2.0, lane=2, width=2, kind="end"),
            ],
        )
        flick_slide = SlideNote(
            channel=1,
            is_critical=True,
            points=[
                SlidePoint(beat=2.0, time_s=1.0, lane=8, width=2, kind="start"),
                SlidePoint(beat=3.5, time_s=1.75, lane=6, width=2, kind="flick_end"),
            ],
        )
        stacked = []
        for idx in range(6):
            stacked.append(
                SlideNote(
                    channel=2 + idx,
                    is_critical=False,
                    points=[
                        SlidePoint(beat=6.0, time_s=3.0, lane=0, width=4, kind="start"),
                        SlidePoint(beat=7.0 + idx * 0.1, time_s=3.5 + idx * 0.05, lane=0, width=max(2, 7 - idx), kind="end"),
                    ],
                )
            )
            stacked.append(
                SlideNote(
                    channel=10 + idx,
                    is_critical=False,
                    points=[
                        SlidePoint(beat=6.0, time_s=3.0, lane=8, width=4, kind="start"),
                        SlidePoint(beat=7.0 + idx * 0.1, time_s=3.5 + idx * 0.05, lane=min(10, 5 + idx), width=max(2, 7 - idx), kind="end"),
                    ],
                )
            )

        ch = _make_chart([], [bezier_slide, flick_slide, *stacked])
        plan = compile_chart_to_touch(ch, end_flick_lead_ms=10.0)
        inv = audit_touch_invariants(ch, plan)
        for k in (
            "same_finger_overlaps",
            "over_max_fingers",
            "short_cooldowns",
            "unbalanced_events",
            "missed_slides",
            "missed_slide_flicks",
            "invalid_flick_seqs",
            "slide_sample_gap_gt16ms",
            "slide_track_out_of_span",
        ):
            self.assertEqual(inv[k], 0, f"{k}={inv[k]}")
        self.assertLessEqual(plan.stats["peak_fingers"], 10)
        self.assertEqual(plan.stats["coalesced_slides"], 10)  # 12 条堆叠长条无损合并为 2 指

        # 验证普通弯条尾延 ~15ms 抬起，尾滑无缝上划且提前 10ms 起划
        bez_a = next(a for a in plan.note_assignments if a.get("slide_index") == 0)
        bez_evs = [e for e in plan.events if e.note_id == bez_a["note_id"]]
        self.assertAlmostEqual(bez_evs[-1].time_s, 2.015, places=4)
        # 贝塞尔中点 t=1.5 应大幅向右弯折（> 5.0 小格）
        mid_ev = min(bez_evs, key=lambda e: abs(e.time_s - 1.5))
        self.assertGreater(mid_ev.sublane, 5.0)

        flk_a = next(a for a in plan.note_assignments if a.get("slide_index") == 1)
        flk_evs = [e for e in plan.events if e.note_id == flk_a["note_id"]]
        sf_mvs = [e for e in flk_evs if e.reason == "slide_flick_move"]
        self.assertEqual(len(sf_mvs), 4)
        self.assertAlmostEqual(flk_evs[-1].time_s, 1.740 + 0.042, places=4)
        self.assertAlmostEqual(flk_evs[-1].time_s - sf_mvs[-1].time_s, 0.002, places=6)
        self.assertAlmostEqual(sf_mvs[-1].y_offset, -0.18, places=6)

    def test_straight_slide_thinning_inserts_pre_bend_anchor_for_normal_and_flick_slides(self) -> None:
        """直行 0.5s 后突然折线/阶梯跳轨长条（普通尾 & 尾滑）：直行段瘦身生效且拐点前补锚 0 断档。"""
        # 1) 普通尾：0.5s 直行 (t=1.0..1.5, lane=2, width=2) 后立即阶梯跳轨至 lane=8 并继续 0.2s
        normal_step_slide = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=2.0, time_s=1.0, lane=2, width=2, kind="start"),
                SlidePoint(beat=3.0, time_s=1.5, lane=2, width=2, kind="relay_active"),
                SlidePoint(beat=3.001, time_s=1.5005, lane=8, width=2, kind="relay_active"),
                SlidePoint(beat=3.4, time_s=1.7, lane=8, width=2, kind="end"),
            ],
        )
        # 2) 尾滑：0.5s 直行 (t=2.0..2.5, lane=6, width=2) 后突然折线斜滑至 lane=1 再尾滑
        flick_bend_slide = SlideNote(
            channel=1,
            is_critical=True,
            points=[
                SlidePoint(beat=4.0, time_s=2.0, lane=6, width=2, kind="start"),
                SlidePoint(beat=5.0, time_s=2.5, lane=6, width=2, kind="relay_active"),
                SlidePoint(beat=5.2, time_s=2.6, lane=1, width=2, kind="flick_end"),
            ],
        )
        ch = _make_chart([], [normal_step_slide, flick_bend_slide])
        plan = compile_chart_to_touch(ch)
        inv = audit_touch_invariants(ch, plan)
        for k in (
            "same_finger_overlaps",
            "over_max_fingers",
            "short_cooldowns",
            "unbalanced_events",
            "missed_slides",
            "missed_slide_flicks",
            "invalid_flick_seqs",
            "slide_sample_gap_gt16ms",
            "slide_track_out_of_span",
        ):
            self.assertEqual(inv[k], 0, f"{k}={inv[k]}")

        # 校验两条长条的直行段均有效瘦身（0.5s / 12ms ≈ 42 次全量采样，瘦身后仅保活 + 拐前锚点，应远少于 15 次）
        for s_idx, bend_t in ((0, 1.5), (1, 2.5)):
            assign = next(a for a in plan.note_assignments if a.get("slide_index") == s_idx)
            evs = [e for e in plan.events if e.note_id == assign["note_id"]]
            straight_moves = [e for e in evs if e.reason == "slide_move" and e.time_s <= bend_t + 1e-4]
            self.assertLess(len(straight_moves), 15, f"slide {s_idx}: 直行段未有效瘦身 ({len(straight_moves)})")
            # 拐点前必须存在紧邻锚点，不存在跨拐点 >16ms 跳变
            track_evs = [e for e in evs if e.reason in ("slide_start", "slide_move")]
            for a_ev, b_ev in zip(track_evs, track_evs[1:]):
                if abs(b_ev.sublane - a_ev.sublane) >= 0.02:
                    self.assertLessEqual(
                        b_ev.time_s - a_ev.time_s,
                        0.016 + 1e-4,
                        f"slide {s_idx}: 跨拐点存在 >16ms 跳变 ({a_ev.time_s:.4f}->{b_ev.time_s:.4f}, sub {a_ev.sublane}->{b_ev.sublane})",
                    )

    def test_10_finger_pool_reuse_and_slide_non_stealing_and_humanize(self) -> None:
        # 2 条持续 2 秒的长条 + 期间高速 20 连发单键（每 30ms 一颗）
        slides = [
            SlideNote(
                channel=0,
                is_critical=False,
                points=[
                    SlidePoint(beat=1.0, time_s=0.5, lane=0, width=2, kind="start"),
                    SlidePoint(beat=5.0, time_s=2.5, lane=0, width=2, kind="end"),
                ],
            ),
            SlideNote(
                channel=1,
                is_critical=False,
                points=[
                    SlidePoint(beat=1.0, time_s=0.5, lane=10, width=2, kind="start"),
                    SlidePoint(beat=5.0, time_s=2.5, lane=10, width=2, kind="end"),
                ],
            ),
        ]
        taps = [
            TapNote(beat=1.2 + i * 0.06, time_s=0.6 + i * 0.030, lane=2 + (i % 6), width=2)
            for i in range(20)
        ]
        # 开头 10s 保护窗内的孤立单键（5.0s, 9.5s <= first(0.5)+10.0）必须保持 0.0 偏移
        taps.extend(
            [
                TapNote(beat=10.0, time_s=5.0, lane=4, width=2, is_flick=False),
                TapNote(beat=19.0, time_s=9.5, lane=6, width=2, is_flick=False),
            ]
        )
        # 跳过开头 10s 保护窗后追加若干远离长条的孤立单键与上滑键（flick 必须保持 0.0 偏移）用于拟人化测试
        taps.extend(
            TapNote(beat=23.0 + i * 1.0, time_s=11.5 + i * 0.5, lane=4 + (i % 3), width=2, is_flick=(i >= 6))
            for i in range(9)
        )
        ch = _make_chart(taps, slides)
        plan = compile_chart_to_touch(ch)
        inv = audit_touch_invariants(ch, plan)
        self.assertEqual(inv["same_finger_overlaps"], 0)
        self.assertEqual(inv["short_cooldowns"], 0)
        self.assertLessEqual(inv["peak_fingers"], 10)

        slide_fingers = {a["finger"] for a in plan.note_assignments if a["kind"].startswith("slide")}
        self.assertEqual(len(slide_fingers), 2)
        for a in plan.note_assignments:
            if a["kind"] == "tap" and 0.5 <= a["time_s"] <= 2.5:
                self.assertNotIn(a["finger"], slide_fingers, "长条手指绝不能被单键抢占")

        # 拟人化纯函数：不改原 plan、仅偏移孤立单键、绝不碰长条
        orig_times = [e.time_s for e in plan.events]
        h_plan, h_info = apply_humanize_to_plan(plan, count=4, min_ms=25.0, max_ms=35.0, rng=random.Random(42))
        self.assertIsInstance(h_plan, TouchChartPlan)
        self.assertEqual([e.time_s for e in plan.events], orig_times)
        self.assertEqual(h_info["applied"], 4)
        # 所有长条事件与 flick 上滑事件时刻保持严格 0.0 变化
        orig_slide_ts = [e.time_s for e in plan.events if e.reason.startswith("slide_")]
        new_slide_ts = [e.time_s for e in h_plan.events if e.reason.startswith("slide_")]
        self.assertEqual(orig_slide_ts, new_slide_ts)
        orig_flick_ts = [e.time_s for e in plan.events if "flick" in e.reason]
        new_flick_ts = [e.time_s for e in h_plan.events if "flick" in e.reason]
        self.assertGreater(len(orig_flick_ts), 0)
        self.assertEqual(orig_flick_ts, new_flick_ts)
        # 开头 10s 保护窗内（note_time_s <= 0.5 + 10.0）所有音符均严格 0.0 偏移
        orig_early_ts = [e.time_s for e in plan.events if e.note_time_s <= 10.5]
        new_early_ts = [e.time_s for e in h_plan.events if e.note_time_s <= 10.5]
        self.assertEqual(orig_early_ts, new_early_ts)
        # 拟人化后依然保持同指 0 重叠与冷却 >= 15ms
        h_inv = audit_touch_invariants(ch, h_plan)
        self.assertEqual(h_inv["same_finger_overlaps"], 0)
        self.assertEqual(h_inv["short_cooldowns"], 0)
        # 直接调用 apply_humanize_to_touch_plan 返回一致
        h2, info2 = apply_humanize_to_touch_plan(plan, count=2, min_ms=20.0, max_ms=30.0, rng=random.Random(7))
        self.assertEqual(info2["applied"], 2)
        self.assertEqual(len(h2.events), len(plan.events))

    def test_chart_player_routing_and_async_touch_worker_flush(self) -> None:
        taps = [
            TapNote(beat=0.04, time_s=0.02, lane=0, width=2, is_flick=False),
            TapNote(beat=0.04, time_s=0.02, lane=10, width=2, is_flick=True),
        ]
        ch = _make_chart(taps, [])
        geo = Geometry(2000, 900)

        kb_player = ChartPlayer(ch, geo, VisionPlayParams(), TouchParams(), _KeyboardBackendStub())
        self.assertIsInstance(kb_player.plan, ChartPlan)

        touch_backend = _RecordingTouchBackend()
        touch_player = ChartPlayer(ch, geo, VisionPlayParams(), TouchParams(tap_flick_lead_ms=0.0), touch_backend)
        self.assertIsInstance(touch_player.plan, TouchChartPlan)

        # 实跑 _TouchDispatchWorker：验证同时刻双指批次发送 + 每批严格 flush() + 2000x900 坐标映射
        worker = _TouchDispatchWorker(touch_player.plan, touch_backend, geo, offset_s=0.0)
        try:
            t0 = time.perf_counter() + 0.02
            worker.update_clock(locked=True, t0=t0)
            deadline = time.perf_counter() + 1.5
            while not worker.finished and time.perf_counter() < deadline:
                time.sleep(0.01)
            self.assertTrue(worker.finished)
        finally:
            worker.stop_and_join()

        self.assertGreater(touch_backend.flush_count, 0)
        self.assertGreaterEqual(worker.batches_flushed, 5)
        # 第一批同时刻包含 2 根手指的 down，落在 2000x900 居中轨道的 sublane 1.0 与 11.0
        first_batch = touch_backend.batches[0]
        downs_first = [op for op in first_batch if op[0] == "down"]
        self.assertEqual(len(downs_first), 2)
        xs_sent = sorted(op[2] for op in downs_first)
        self.assertAlmostEqual(xs_sent[0], round(geo.x_at_sublane(1.0)), delta=1)
        self.assertAlmostEqual(xs_sent[1], round(geo.x_at_sublane(11.0)), delta=1)
        # Flick 产生了多步 y 严格上移的 move 事件
        moves = [op for op in touch_backend.ops if op[0] == "move"]
        self.assertEqual(len(moves), 4)
        move_ys = [op[3] for op in moves]
        self.assertTrue(all(move_ys[i] > move_ys[i + 1] for i in range(len(move_ys) - 1)))

    def test_negative_offset_early_prelock_bibbidiba_opening_and_smooth_handover(self) -> None:
        """负偏移 (-50ms / -70ms) 开局高位预锁仿真：覆盖 BIBBIDIBA EX 开局 t=6.0s 长条、零漏键与无 preempt_jump 平滑交接。"""
        # 构造类 BIBBIDIBA EX 开局：t=6.000s 长条（轨 2）+ 后续单键（轨 0 / 4 / 1 / 5）
        opening_slide = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=12.0, time_s=6.000, lane=4, width=2, kind="start"),
                SlidePoint(beat=13.2, time_s=6.600, lane=4, width=2, kind="end"),
            ],
        )
        taps = [
            TapNote(beat=12.8, time_s=6.400, lane=0, width=2),
            TapNote(beat=13.6, time_s=6.800, lane=8, width=2),
            TapNote(beat=14.4, time_s=7.200, lane=2, width=2),
            TapNote(beat=15.2, time_s=7.600, lane=10, width=2),
        ]
        ch = _make_chart(taps, [opening_slide])
        vp = VisionPlayParams()
        tp = TouchParams()

        # 0.0ms 与 -15.0ms 严格保持 PC 原逻辑（不启用高位前瞻）
        geo_std = Geometry(1600, 720)
        p_zero = ChartPlayer(ch, geo_std, vp, tp, _RecordingTouchBackend(), offset_ms=0.0, note_speed=10.0)
        p_edge = ChartPlayer(ch, geo_std, vp, tp, _RecordingTouchBackend(), offset_ms=-15.0, note_speed=10.0)
        self.assertIsNone(p_zero.early_sensor)
        self.assertIsNone(p_zero.sync.y_early)
        self.assertIsNone(p_edge.early_sensor)
        self.assertIsNone(p_edge.sync.y_early)

        for offset_ms, (w, h) in ((-50.0, (1600, 720)), (-70.0, (2000, 900))):
            geo = Geometry(w, h)
            backend = _RecordingTouchBackend()
            player = ChartPlayer(ch, geo, vp, tp, backend, offset_ms=offset_ms, note_speed=10.0)
            self.assertIsNotNone(player.early_sensor)
            self.assertIsNotNone(player._early_spec)
            self.assertIsNotNone(player.sync.y_early)
            self.assertIsNotNone(player.sync.dt_early_s)
            assert player.early_sensor is not None and player._early_spec is not None
            assert player.sync.y_early is not None and player.sync.dt_early_s is not None

            # 主传感器与主参考线 y_ref 必须与 offset=0 时 100% 一致
            ref_player = ChartPlayer(ch, geo, vp, tp, _RecordingTouchBackend(), offset_ms=0.0, note_speed=10.0)
            self.assertEqual((player.sensor.y_top, player.sensor.y_mid, player.sensor.y_bot), (ref_player.sensor.y_top, ref_player.sensor.y_mid, ref_player.sensor.y_bot))
            self.assertAlmostEqual(player.sync.y_ref, ref_player.sync.y_ref, places=9)
            self.assertAlmostEqual(player.sync.dt_ref_s, ref_player.sync.dt_ref_s, places=9)
            if offset_ms == -50.0:
                self.assertGreaterEqual(player._early_spec["lookahead_top"], 0.40)
                self.assertLessEqual(player._early_spec["lookahead_top"], 0.48)

            # 仿真 60 FPS 下落轨迹，在 y_early 处故意引入 +10ms 上段透视偏差，在 y_ref 处归零真值
            true_t0 = 10.0
            sync = player.sync
            sync.reset()
            sync.mark_armed(true_t0 + 4.0)

            y_early = player.sync.y_early
            dt_early = player.sync.dt_early_s
            v_early = player._early_spec["v_early_px_ms"]
            y_ref = player.sync.y_ref
            dt_ref = player.sync.dt_ref_s
            v_main = player.sensor._init_v_px_ms

            notes_vis = [
                (6.000, 2, True),
                (6.400, 0, False),
                (6.800, 4, False),
                (7.200, 1, False),
                (7.600, 5, False),
            ]
            t_sim = true_t0 + 5.75
            step = 1.0 / 60.0
            locked_early_t0: float | None = None
            max_t0_jump_after_lock = 0.0
            prev_t0: float | None = None

            while t_sim <= true_t0 + 7.70:
                m_early = [_LaneAnalysis() for _ in range(6)]
                m_main = [_LaneAnalysis() for _ in range(6)]
                for ct, lane, is_hold in notes_vis:
                    # 上段 y_early 轨道（引入 +10ms 偏差模拟高位模型近似误差）
                    t_cross_e = true_t0 + ct - dt_early + 0.010
                    ye = y_early + (t_sim - t_cross_e) * v_early * 1000.0
                    if player.early_sensor.y_mid + 3.0 < ye < player.early_sensor.y_bot - 4.0:
                        m_early[lane] = _LaneAnalysis(
                            head_ok=True,
                            head_score=220.0,
                            bar_bot_y=ye,
                            bar_center_y=ye - 8.0,
                            hold_rib_ok=is_hold,
                            is_green_head=is_hold,
                        )
                    # 主参考线 y_ref 精确轨道
                    t_cross_m = true_t0 + ct - dt_ref
                    ym = y_ref + (t_sim - t_cross_m) * v_main * 1000.0
                    if player.sensor.y_mid + 3.0 < ym < player.sensor.y_bot - 4.0:
                        m_main[lane] = _LaneAnalysis(
                            head_ok=True,
                            head_score=240.0,
                            bar_bot_y=ym,
                            bar_center_y=ym - 10.0,
                            hold_rib_ok=is_hold,
                            is_green_head=is_hold,
                        )
                sync.feed_frame(t_sim, m_main, early_metrics=m_early)
                if sync.state.locked:
                    if locked_early_t0 is None:
                        locked_early_t0 = sync.state.t0
                    elif prev_t0 is not None:
                        max_t0_jump_after_lock = max(max_t0_jump_after_lock, abs(sync.state.t0 - prev_t0))
                    prev_t0 = sync.state.t0
                t_sim += step

            summ = sync.summary()
            self.assertTrue(summ["locked"])
            self.assertTrue(summ["confirmed"])
            self.assertTrue(summ["early_prelock"])
            self.assertGreaterEqual(summ["first_lock_lead_ms"], abs(offset_ms) + 25.0)
            self.assertLess(abs(sync.state.t0 - true_t0) * 1000.0, 3.0)
            self.assertLess(max_t0_jump_after_lock, 0.045, "主参考线交接不应触发 >=45ms preempt_jump")

            # 验证 _TouchDispatchWorker 在高位预锁后不跳过开局长条，且平滑交接 t0 不松手
            assert isinstance(player.plan, TouchChartPlan)
            # 将仿真相对时间映射到真实 perf_counter 执行开局前 0.25s 验证零迟到跳过与单次 down/up
            now_t = time.perf_counter()
            t0_live = now_t - (6.000 - summ["first_lock_lead_ms"] / 1000.0)
            worker = _TouchDispatchWorker(player.plan, backend, geo, offset_s=offset_ms / 1000.0)
            try:
                worker.update_clock(locked=True, t0=t0_live + 0.010)
                time.sleep(max(0.08, (abs(offset_ms) + 35.0) / 1000.0))
                # 模拟第 1 颗音符穿过 y_ref 后平滑更新 t0（-10ms < 45ms），绝不释放已按住的开局长条
                worker.update_clock(locked=True, t0=t0_live)
                time.sleep(0.04)
                self.assertEqual(worker.actions_skipped_late, 0)
                downs_so_far = [op for op in backend.ops if op[0] == "down"]
                ups_so_far = [op for op in backend.ops if op[0] == "up"]
                self.assertEqual(len(downs_so_far), 1, "开局长条应正常按住且不被重置重按")
                self.assertEqual(len(ups_so_far), 0, "平滑纠偏期间绝不能提前释放开局长条手指")
            finally:
                worker.stop_and_join()

    def test_early_prelock_100pct_trigger_with_past_sentinel_and_dup_frames(self) -> None:
        """验证 -76ms 实机场景下：首帧已越过 y_early（多帧下落保底反推）与夹杂重复帧（dt=55ms）均 100% 触发 early_prelock 且平滑收敛。"""
        opening_slide = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=12.0, time_s=6.000, lane=4, width=2, kind="start"),
                SlidePoint(beat=13.2, time_s=6.600, lane=4, width=2, kind="end"),
            ],
        )
        taps = [
            TapNote(beat=12.8, time_s=6.400, lane=0, width=2),
            TapNote(beat=13.6, time_s=6.800, lane=8, width=2),
            TapNote(beat=14.4, time_s=7.200, lane=2, width=2),
        ]
        ch = _make_chart(taps, [opening_slide])
        geo = Geometry(1600, 720)
        vp = VisionPlayParams()
        tp = TouchParams()
        offset_ms = -76.0
        true_t0 = 10.0

        # 场景 A：第 1 颗音符首帧已落在 y_early 下方（y_early + 6px 起检，未触发 prev_y < y_early <= y_val 跨线插值）
        player_a = ChartPlayer(ch, geo, vp, tp, _RecordingTouchBackend(), offset_ms=offset_ms, note_speed=10.0)
        assert player_a.early_sensor is not None and player_a._early_spec is not None
        assert player_a.sync.y_early is not None and player_a.sync.dt_early_s is not None
        sync_a = player_a.sync
        sync_a.reset()
        sync_a.mark_armed(true_t0 + 4.0)

        y_early = sync_a.y_early
        dt_early = sync_a.dt_early_s
        v_early = player_a._early_spec["v_early_px_ms"]
        y_ref = sync_a.y_ref
        dt_ref = sync_a.dt_ref_s
        v_main = player_a.sensor._init_v_px_ms

        notes_vis = [(6.000, 2, True), (6.400, 0, False), (6.800, 4, False), (7.200, 1, False)]
        t_sim = true_t0 + 5.75
        step = 1.0 / 110.0  # 110 FPS 真机实测帧率
        max_jump_a = 0.0
        prev_t0_a: float | None = None
        while t_sim <= true_t0 + 7.40:
            m_early = [_LaneAnalysis() for _ in range(6)]
            m_main = [_LaneAnalysis() for _ in range(6)]
            for ct, lane, is_hold in notes_vis:
                t_cross_e = true_t0 + ct - dt_early
                ye = y_early + (t_sim - t_cross_e) * v_early * 1000.0
                # 故意隐藏 y_early 上方帧，首帧从 y_early + 6px 开始才被检出（检验保底反推分支）
                if y_early + 6.0 <= ye < player_a.early_sensor.y_bot - 4.0:
                    m_early[lane] = _LaneAnalysis(
                        head_ok=True,
                        head_score=195.0,
                        bar_bot_y=ye,
                        bar_center_y=ye - 8.0,
                        hold_rib_ok=is_hold,
                        is_green_head=is_hold,
                    )
                t_cross_m = true_t0 + ct - dt_ref
                ym = y_ref + (t_sim - t_cross_m) * v_main * 1000.0
                if player_a.sensor.y_mid + 3.0 < ym < player_a.sensor.y_bot - 4.0:
                    m_main[lane] = _LaneAnalysis(
                        head_ok=True,
                        head_score=240.0,
                        bar_bot_y=ym,
                        bar_center_y=ym - 10.0,
                        hold_rib_ok=is_hold,
                        is_green_head=is_hold,
                    )
            sync_a.feed_frame(t_sim, m_main, early_metrics=m_early)
            if sync_a.state.locked:
                if prev_t0_a is not None:
                    max_jump_a = max(max_jump_a, abs(sync_a.state.t0 - prev_t0_a))
                prev_t0_a = sync_a.state.t0
            t_sim += step

        summ_a = sync_a.summary()
        self.assertTrue(summ_a["locked"])
        self.assertTrue(summ_a["confirmed"])
        self.assertTrue(summ_a["early_prelock"], "首帧略过 y_early 时保底多帧轨迹反推应 100% 触发 early_prelock")
        self.assertGreaterEqual(summ_a["first_lock_lead_ms"], abs(offset_ms) + 25.0)
        self.assertLess(abs(sync_a.state.t0 - true_t0) * 1000.0, 3.0)
        self.assertLess(max_jump_a, 0.045)

        # 场景 B：scrcpy 偶发重复帧造成跨越 y_early 时真实帧间隔 dt=55ms（> 原 45ms 上限，<= 新 65ms 上限）
        player_b = ChartPlayer(ch, geo, vp, tp, _RecordingTouchBackend(), offset_ms=offset_ms, note_speed=10.0)
        assert player_b.early_sensor is not None and player_b._early_spec is not None
        sync_b = player_b.sync
        sync_b.reset()
        sync_b.mark_armed(true_t0 + 4.0)

        t_cross_first = true_t0 + 6.000 - dt_early
        t_pre = t_cross_first - 0.024
        y_pre = y_early - 0.024 * v_early * 1000.0
        t_post = t_pre + 0.052  # 52ms 间隔跨越 y_early（> 原 45ms 上限，<= 新 65ms 上限）
        y_post = y_early + (t_post - t_cross_first) * v_early * 1000.0
        self.assertGreater(y_pre, player_b.early_sensor.y_mid + 2.5)
        self.assertLess(y_pre, y_early)
        self.assertGreater(y_post, y_early)
        self.assertLess(y_post, player_b.early_sensor.y_bot - 4.0)

        # 喂入首帧 + 2 帧重复帧（static_head=True）+ 55ms 后真跨线帧
        def _mk_e(y_v: float, *, static: bool = False) -> list[_LaneAnalysis]:
            arr = [_LaneAnalysis() for _ in range(6)]
            arr[2] = _LaneAnalysis(
                head_ok=True,
                head_score=210.0,
                bar_bot_y=y_v,
                bar_center_y=y_v - 8.0,
                hold_rib_ok=True,
                is_green_head=True,
                static_head=static,
            )
            return arr

        empty_m = [_LaneAnalysis() for _ in range(6)]
        sync_b.feed_frame(t_pre, empty_m, early_metrics=_mk_e(y_pre, static=False))
        sync_b.feed_frame(t_pre + 0.018, empty_m, early_metrics=_mk_e(y_pre, static=True))
        sync_b.feed_frame(t_pre + 0.036, empty_m, early_metrics=_mk_e(y_pre, static=True))
        self.assertFalse(sync_b.state.locked)
        sync_b.feed_frame(t_post, empty_m, early_metrics=_mk_e(y_post, static=False))
        self.assertTrue(sync_b.state.locked, "dt=55ms（含 scrcpy 重复帧）跨线仍应成功触发 early_prelock")
        self.assertTrue(sync_b.summary()["early_prelock"])
        self.assertGreaterEqual(sync_b.state.first_lock_lead_ms, abs(offset_ms) + 25.0)
        self.assertLess(abs(sync_b.state.t0 - true_t0) * 1000.0, 5.0)

        # 场景 C：低分噪点（score=130 < 145）或不足 2 帧下落（dy < 4px）在 y_early 下方绝不误触发保底预锁
        player_c = ChartPlayer(ch, geo, vp, tp, _RecordingTouchBackend(), offset_ms=offset_ms, note_speed=10.0)
        sync_c = player_c.sync
        sync_c.reset()
        sync_c.mark_armed(true_t0 + 4.0)
        m_low1 = [_LaneAnalysis() for _ in range(6)]
        m_low1[2] = _LaneAnalysis(head_ok=True, head_score=130.0, bar_bot_y=y_early + 5.0, bar_center_y=y_early - 3.0)
        m_low2 = [_LaneAnalysis() for _ in range(6)]
        m_low2[2] = _LaneAnalysis(head_ok=True, head_score=135.0, bar_bot_y=y_early + 14.0, bar_center_y=y_early + 6.0)
        sync_c.feed_frame(t_cross_first + 0.008, empty_m, early_metrics=m_low1)
        sync_c.feed_frame(t_cross_first + 0.020, empty_m, early_metrics=m_low2)
        self.assertFalse(sync_c.state.locked, "低分（<145）保底轨迹不应误触发 early_prelock")

    def test_touch_dispatch_worker_late_slide_takeover(self) -> None:
        """极晚锁定落入开局长条中段时，_TouchDispatchWorker 应在首个未过期 slide_move 补发 down 接管长条。"""
        expired_tap = TapNote(beat=0.10, time_s=0.050, lane=0, width=2)
        long_slide = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=0.20, time_s=0.100, lane=4, width=2, kind="start"),
                SlidePoint(beat=0.70, time_s=0.350, lane=8, width=2, kind="end"),
            ],
        )
        ch = _make_chart([expired_tap], [long_slide])
        plan = compile_chart_to_touch(ch)
        geo = Geometry(2000, 900)
        backend = _RecordingTouchBackend()

        worker = _TouchDispatchWorker(plan, backend, geo, offset_s=-0.050)
        try:
            # 模拟 cur 落到乐曲 t = 0.240s（此时 expired_tap 与 slide_start 均已过期 >35ms，但长条仍余 ~125ms）
            t0_late = time.perf_counter() - 0.240
            worker.update_clock(locked=True, t0=t0_late)
            deadline = time.perf_counter() + 1.2
            while not worker.finished and time.perf_counter() < deadline:
                time.sleep(0.01)
            self.assertTrue(worker.finished)
        finally:
            worker.stop_and_join()

        self.assertEqual(worker.slides_taken_over, 1)
        downs = [op for op in backend.ops if op[0] == "down"]
        moves = [op for op in backend.ops if op[0] == "move"]
        ups = [op for op in backend.ops if op[0] == "up"]
        self.assertEqual(len(downs), 1, "应补发 1 次 down 接管未结束的长条（且忽略已过期的旧 tap）")
        self.assertGreaterEqual(len(moves), 4, "接管后应继续平滑跟踪长条剩余段")
        self.assertEqual(len(ups), 1, "接管后的长条应正常抬起收尾")
        self.assertEqual(downs[0][1], ups[0][1])
        self.assertGreater(backend.flush_count, 0)

        # 若锁定晚到长条尾已不足 25ms，不应强行补按接管
        backend_done = _RecordingTouchBackend()
        worker_done = _TouchDispatchWorker(plan, backend_done, geo, offset_s=-0.050)
        try:
            worker_done.update_clock(locked=True, t0=time.perf_counter() - 0.500)
            time.sleep(0.05)
        finally:
            worker_done.stop_and_join()
        self.assertEqual(worker_done.slides_taken_over, 0)
        self.assertEqual([op for op in backend_done.ops if op[0] == "down"], [])

    def test_real_chart_m0184_expert_passes_touch_audit_if_cached(self) -> None:
        sus = Path("data/charts/m0184_expert.sus")
        if not sus.is_file():
            self.skipTest("本地未缓存 m0184_expert.sus")
        ch = load_chart("m0184", "expert", cache_dir="data/charts", auto_fetch=False)
        plan = compile_chart_to_touch(ch)
        inv = audit_touch_invariants(ch, plan)
        for k, v in inv.items():
            if k == "peak_fingers":
                self.assertLessEqual(v, 10)
            else:
                self.assertEqual(v, 0, f"m0184_expert 违例 {k}={v}")


class TestAndroidScrcpyProtocolAndLifecycle(unittest.TestCase):
    def test_bundled_server_sha256_and_tamper_rejection(self) -> None:
        srv_path = default_scrcpy_server_path()
        self.assertTrue(srv_path.is_file(), f"缺少固定版本 scrcpy-server：{srv_path}")
        actual = verify_server_binary(srv_path, expected_sha256=SCRCPY_SERVER_SHA256)
        self.assertEqual(actual, SCRCPY_SERVER_SHA256)

        with tempfile.TemporaryDirectory() as td:
            bad_file = Path(td) / "scrcpy-server-fake"
            bad_file.write_bytes(b"corrupted-binary")
            with self.assertRaises(RuntimeError):
                verify_server_binary(bad_file, expected_sha256=SCRCPY_SERVER_SHA256)

    def test_scrcpy_wire_protocol_encode_decode(self) -> None:
        pkt_down = encode_inject_touch_event(ACTION_DOWN, 7, 1500, 725, 2000, 900)
        self.assertEqual(len(pkt_down), 32)
        dec = decode_inject_touch_event(pkt_down)
        self.assertEqual(dec["type"], CONTROL_MSG_INJECT_TOUCH_EVENT)
        self.assertEqual(dec["action"], ACTION_DOWN)
        self.assertEqual(dec["pointer_id"], 7)
        self.assertEqual(dec["x"], 1500)
        self.assertEqual(dec["y"], 725)
        self.assertEqual(dec["screen_width"], 2000)
        self.assertEqual(dec["screen_height"], 900)
        self.assertEqual(dec["pressure"], PRESSURE_DOWN)
        self.assertEqual(dec["action_button"], 0)
        self.assertEqual(dec["buttons"], 0)

        # UP 自动 pressure=0，越界坐标自动钳制
        pkt_up = encode_inject_touch_event(ACTION_UP, 3, 9999, -50, 2000, 900)
        dec_up = decode_inject_touch_event(pkt_up)
        self.assertEqual(dec_up["action"], ACTION_UP)
        self.assertEqual(dec_up["x"], 1999)
        self.assertEqual(dec_up["y"], 0)
        self.assertEqual(dec_up["pressure"], PRESSURE_UP)

        # DeviceMeta / VideoHeader / PacketHeader（SessionMeta + FrameMeta）
        dev_raw = b"Pixel_9_Pro\x00" + b"\x00" * 52
        self.assertEqual(parse_device_meta(dev_raw), "Pixel_9_Pro")
        self.assertEqual(parse_video_header(struct.pack(">I", CODEC_ID_H264)), CODEC_ID_H264)

        sess_hdr = parse_packet_header(struct.pack(">III", int(PACKET_FLAG_SESSION >> 32) | 1, 2000, 900))
        self.assertTrue(sess_hdr.is_session)
        self.assertTrue(sess_hdr.is_client_resize)
        self.assertEqual((sess_hdr.width, sess_hdr.height), (2000, 900))

        cfg_hdr = parse_packet_header(struct.pack(">QI", PACKET_FLAG_CONFIG, 42))
        self.assertFalse(cfg_hdr.is_session)
        self.assertTrue(cfg_hdr.is_config)
        self.assertEqual(cfg_hdr.packet_size, 42)

        kf_hdr = parse_packet_header(struct.pack(">QI", PACKET_FLAG_KEY_FRAME | 123456, 8192))
        self.assertFalse(kf_hdr.is_session)
        self.assertTrue(kf_hdr.is_keyframe)
        self.assertEqual(kf_hdr.pts_us, 123456)
        self.assertEqual(kf_hdr.packet_size, 8192)

        cmd = build_server_launch_cmd("adb", "192.168.1.23:5555", 0x1234ABCD, max_size=1600, max_fps=120)
        self.assertIn("scid=1234abcd", cmd)
        self.assertIn("max_size=1600", cmd)
        self.assertIn("max_fps=120", cmd)
        self.assertIn("audio=false", cmd)
        self.assertIn("tunnel_forward=true", cmd)
        self.assertIn("clipboard_autosync=false", cmd)
        self.assertIn("power_off_on_close=false", cmd)

    def test_android_scrcpy_mock_session_multitouch_and_cleanup_on_error(self) -> None:
        """端到端 Mock scrcpy-server 双 TCP 通道：验证视频最新帧覆盖、10 指触控发包与异常退出全量资源清理。"""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(4)

        received_ctrl = bytearray()
        ctrl_done = threading.Event()
        srv_stop = threading.Event()

        def _fake_scrcpy_server() -> None:
            v_conn = None
            c_conn = None
            try:
                srv.settimeout(3.0)
                v_conn, _ = srv.accept()
                # 1. 发送 1 字节 dummy byte
                v_conn.sendall(b"\x00")
                c_conn, _ = srv.accept()
                c_conn.settimeout(0.2)

                # 2. 发送 64B device_meta + 4B H264 codec_id + SessionMeta(2000x900) + config + 2 帧
                v_conn.sendall(b"MockPhone\x00".ljust(64, b"\x00"))
                v_conn.sendall(struct.pack(">I", CODEC_ID_H264))
                v_conn.sendall(struct.pack(">III", int(PACKET_FLAG_SESSION >> 32), 2000, 900))
                v_conn.sendall(struct.pack(">QI", PACKET_FLAG_CONFIG, 4) + b"SPSP")
                v_conn.sendall(struct.pack(">QI", PACKET_FLAG_KEY_FRAME | 1000, 4) + b"FRM1")
                v_conn.sendall(struct.pack(">QI", 2000, 4) + b"FRM2")

                while not srv_stop.is_set():
                    try:
                        chunk = c_conn.recv(4096)
                        if not chunk:
                            break
                        received_ctrl.extend(chunk)
                    except socket.timeout:
                        continue
            finally:
                ctrl_done.set()
                for s in (v_conn, c_conn, srv):
                    if s is not None:
                        try:
                            s.close()
                        except OSError:
                            pass

        srv_thread = threading.Thread(target=_fake_scrcpy_server, daemon=True)
        srv_thread.start()

        class _FakeDecoder:
            def __init__(self) -> None:
                self.resets = 0
                self.configs: list[bytes] = []
                self.idx = 0

            def reset(self) -> None:
                self.resets += 1

            def decode(self, payload: bytes, *, is_config: bool = False) -> np.ndarray | None:
                if is_config:
                    self.configs.append(payload)
                    return None
                self.idx += 1
                return np.full((900, 2000, 3), self.idx * 40, dtype=np.uint8)

        adb_calls: list[list[str]] = []

        def _fake_run(cmd, *args, **kwargs):
            adb_calls.append(list(cmd))
            return mock.Mock(returncode=0, stdout=b"connected\n", stderr=b"")

        stdout_payload = (b"[server] WARN: scrcpy diagnostic line\n") * 200  # > 7KB，验证防 Windows 4KB 管道写满死锁

        class _CountingBytesIO(io.BytesIO):
            def __init__(self, data: bytes) -> None:
                super().__init__(data)
                self.bytes_read = 0
                self.drained = threading.Event()

            def readline(self, size: int = -1) -> bytes:
                out = super().readline(size)
                if out:
                    self.bytes_read += len(out)
                else:
                    self.drained.set()
                return out

        fake_stdout = _CountingBytesIO(stdout_payload)
        fake_proc = mock.Mock()
        fake_proc.poll.return_value = None
        fake_proc.stdout = fake_stdout
        fake_proc.stdin = None
        fake_proc.stderr = None

        cfg = DeviceConfig(backend="android", adb_path="adb", adb_serial="USB12345", scrcpy_max_size=1600)
        with (
            mock.patch("holodreams_auto.device.android_scrcpy._pick_free_local_port", return_value=port),
            mock.patch("holodreams_auto.device.android_scrcpy.subprocess.run", side_effect=_fake_run),
            mock.patch("holodreams_auto.device.android_scrcpy.subprocess.Popen", return_value=fake_proc),
            mock.patch("holodreams_auto.device.adb.resolve_package"),
        ):
            session = AndroidScrcpySession(cfg, decoder_factory=_FakeDecoder)
            session.start()
            source = AndroidScrcpyFrameSource(session)
            touch = AndroidScrcpyTouch(session)
            try:
                self.assertEqual(session.device_name, "MockPhone")
                self.assertEqual(source.size, (2000, 900))
                frame, _ = source.grab()
                self.assertEqual(frame.shape, (900, 2000, 3))
                # 局部区域与矩形抓取
                reg, _ = source.grab_region(100, 200)
                self.assertEqual(reg.shape, (100, 2000, 3))
                rect, _ = source.grab_rect(10, 20, 50, 30)
                self.assertEqual(rect.shape, (30, 50, 3))

                # 等待后台排空线程读完 >7KB stdout
                self.assertTrue(fake_stdout.drained.wait(timeout=2.0))
                # 并发按下 2 根手指并移动，再对同指 5 重按验证防御性先 UP 再 DOWN，随后模拟异常退出
                touch.down(0, 400, 725)
                touch.down(5, 1600, 725)
                touch.move(0, 420, 680)
                touch.down(5, 1650, 725)
                touch.flush()
                raise RuntimeError("模拟演奏中途异常")
            except RuntimeError:
                pass
            finally:
                session.close()

        srv_stop.set()
        ctrl_done.wait(timeout=2.0)
        srv_thread.join(timeout=2.0)

        # 验证 stdout 排空守护线程已真实消费全部 >7KB 输出
        self.assertEqual(fake_stdout.bytes_read, len(stdout_payload))

        # 验证收到了 5 条原始事件（含 finger 5 重按时自动前置补发的 ACTION_UP）+ close() 补发的 2 条 ACTION_UP（共 7 × 32 字节）
        self.assertEqual(len(received_ctrl), 7 * 32)
        pkts = [decode_inject_touch_event(bytes(received_ctrl[i : i + 32])) for i in range(0, len(received_ctrl), 32)]
        self.assertEqual(
            [(p["action"], p["pointer_id"]) for p in pkts[:5]],
            [(ACTION_DOWN, 0), (ACTION_DOWN, 5), (ACTION_MOVE, 0), (ACTION_UP, 5), (ACTION_DOWN, 5)],
        )
        self.assertEqual((pkts[3]["x"], pkts[3]["y"]), (1600, 725))
        self.assertEqual((pkts[4]["x"], pkts[4]["y"]), (1650, 725))
        self.assertEqual(sorted((p["action"], p["pointer_id"]) for p in pkts[5:]), [(ACTION_UP, 0), (ACTION_UP, 5)])
        self.assertEqual(pkts[5]["screen_width"], 2000)
        self.assertEqual(pkts[5]["screen_height"], 900)

        # 验证资源清理全覆盖：terminate 进程 + forward --remove + rm -f 远端 server
        fake_proc.terminate.assert_called_once()
        adb_flat = [" ".join(c) for c in adb_calls]
        self.assertTrue(any("push" in s and REMOTE_SERVER_PATH in s for s in adb_flat))
        self.assertTrue(any(f"forward tcp:{port}" in s for s in adb_flat))
        self.assertTrue(any(f"forward --remove tcp:{port}" in s for s in adb_flat))
        self.assertTrue(any(f"shell rm -f {REMOTE_SERVER_PATH}" in s for s in adb_flat))

    def test_phase2_prep_lazy_imports_and_non_windows_adb_path(self) -> None:
        # 1. context.py 顶层 AST 不再直接 import pc_win32
        ctx_src = Path("holodreams_auto/context.py").read_text(encoding="utf-8")
        tree = ast.parse(ctx_src)
        top_imports = [
            node
            for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom))
        ]
        for node in top_imports:
            if isinstance(node, ast.ImportFrom) and node.module and "pc_win32" in node.module:
                self.fail("context.py 顶层不应导入 pc_win32，应在 backend == 'pc' 分支懒导入")

        # 2. 非 Windows 下 adb_path() 直接优先 shutil.which("adb")
        cfg = DeviceConfig(backend="android", adb_path="")
        with (
            mock.patch.object(adb.os, "name", "posix"),
            mock.patch("holodreams_auto.device.adb.shutil.which", return_value="/usr/bin/adb"),
        ):
            self.assertEqual(adb.adb_path(cfg), "/usr/bin/adb")

        # 3. config.py 支持 android 后端与 scrcpy 配置同步
        full_cfg = Config()
        full_cfg.device.backend = "android"
        full_cfg.device.scrcpy_max_size = 1600
        full_cfg.device.scrcpy_max_fps = 120
        sync_config_aliases(full_cfg)
        self.assertEqual(full_cfg.device.backend, "android")
        self.assertEqual(full_cfg.device.scrcpy_max_size, 1600)
        self.assertEqual(full_cfg.device.scrcpy_max_fps, 120)

        # 4. open_android_device 在异常时仍完整调用 session.close()
        mock_sess = mock.Mock()
        mock_sess.video_size = (2000, 900)
        with (
            mock.patch("holodreams_auto.device.android_scrcpy.AndroidScrcpySession", return_value=mock_sess),
            mock.patch("holodreams_auto.device.adb.resolve_package", side_effect=RuntimeError("boom")),
        ):
            with self.assertRaises(RuntimeError):
                with open_android_device(cfg):
                    pass
        mock_sess.close.assert_called_once()


        # 5. P0 回归：Windows 下拦截 0 字节 / 无 .exe 后缀 adb，必须回退 MuMu 真实非空 adb.exe
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dummy_no_ext = root / "adb"
            dummy_no_ext.write_bytes(b"")
            dummy_empty_exe = root / "empty_adb.exe"
            dummy_empty_exe.write_bytes(b"")
            valid_path_exe = root / "platform_adb.exe"
            valid_path_exe.write_bytes(b"MZ" + b"\x00" * 64)

            mumu_root = root / "MuMuPlayer"
            mumu_adb = mumu_root / "nx_main" / "adb.exe"
            mumu_adb.parent.mkdir(parents=True, exist_ok=True)
            mumu_adb.write_bytes(b"MZ" + b"\x00" * 128)

            # 情况 A：PATH 仅有无后缀 0 字节 adb，which("adb.exe") 返回 None -> 必须回退到 MuMu adb.exe
            def _which_only_no_ext(name: str) -> str | None:
                return str(dummy_no_ext) if name == "adb" else None

            cfg_win_a = DeviceConfig(backend="android", adb_path="", mumu_path=str(mumu_root))
            with (
                mock.patch.object(adb.os, "name", "nt"),
                mock.patch("holodreams_auto.device.adb.shutil.which", side_effect=_which_only_no_ext),
                mock.patch("holodreams_auto.device.mumu_ipc.resolve_mumu_dir", return_value=str(mumu_root)),
            ):
                self.assertEqual(adb.adb_path(cfg_win_a), str(mumu_adb))

            # 情况 B：which("adb.exe") 返回 0 字节文件 -> 拒绝并回退到 MuMu adb.exe
            cfg_win_b = DeviceConfig(backend="android", adb_path="", mumu_path=str(mumu_root))
            with (
                mock.patch.object(adb.os, "name", "nt"),
                mock.patch("holodreams_auto.device.adb.shutil.which", return_value=str(dummy_empty_exe)),
                mock.patch("holodreams_auto.device.mumu_ipc.resolve_mumu_dir", return_value=str(mumu_root)),
            ):
                self.assertEqual(adb.adb_path(cfg_win_b), str(mumu_adb))

            # 情况 C：which("adb.exe") 返回真实非空 .exe -> 优先使用 PATH 中的 adb.exe
            cfg_win_c = DeviceConfig(backend="android", adb_path="", mumu_path=str(mumu_root))
            with (
                mock.patch.object(adb.os, "name", "nt"),
                mock.patch("holodreams_auto.device.adb.shutil.which", return_value=str(valid_path_exe)),
            ):
                self.assertEqual(adb.adb_path(cfg_win_c), str(valid_path_exe))

        # 6. P2 回归：apply_humanize_to_plan docstring 位于函数体首行
        self.assertIsNotNone(apply_humanize_to_plan.__doc__)
        self.assertIn("纯函数", apply_humanize_to_plan.__doc__ or "")


class TestAndroidGuiIntegration(unittest.TestCase):
    def test_backend_labels_order_and_web_assets_wiring(self) -> None:
        from holodreams_auto.gui import BACKEND_LABELS, BACKEND_TO_LABEL
        from holodreams_auto.gui_web import UI_ASSETS_DIR

        keys = list(BACKEND_LABELS.keys())
        self.assertEqual(BACKEND_LABELS["Android 真机 (免 Root 高速)"], "android")
        self.assertEqual(BACKEND_TO_LABEL["android"], "Android 真机 (免 Root 高速)")
        self.assertLess(keys.index("Steam PC 桌面版"), keys.index("Android 真机 (免 Root 高速)"))
        self.assertLess(keys.index("Android 真机 (免 Root 高速)"), keys.index("通用 ADB 设备"))

        html = (UI_ASSETS_DIR / "index.html").read_text(encoding="utf-8")
        js = (UI_ASSETS_DIR / "app.js").read_text(encoding="utf-8")
        for dom_id in (
            "set-sec-android",
            "inpAdbSerial",
            "btnScanAndroid",
            "selScannedDevices",
            "inpScrcpyMaxSize",
            "selScrcpyMaxFps",
            "inpTapFlickLead",
            "inpEndFlickLead",
            "inpChartFlickDist",
            "inpChartFlickDur",
            "btnTestOverlay",
            "btnSaOverlay",
        ):
            self.assertIn(dom_id, html, f"index.html 缺少 {dom_id}")
            self.assertIn(dom_id, js, f"app.js 未绑定 {dom_id}")

    def test_web_bridge_android_overlay_scan_subprocess_and_profiles(self) -> None:
        import contextlib
        from holodreams_auto.config import load_config
        from holodreams_auto.gui_web import DesktopBridge

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_path = root / "config.yaml"
            state_path = root / "gui_state.json"

            with mock.patch("holodreams_auto.gui_web.GUI_STATE_FILE", state_path):
                bridge = DesktopBridge(cfg_path)
                try:
                    boot = bridge.get_bootstrap()
                    cfg = dict(boot["config"])
                    self.assertEqual(cfg["tap_flick_lead_ms"], "14")
                    self.assertEqual(cfg["end_flick_lead_ms"], "12")
                    self.assertEqual(cfg["chart_flick_distance"], "0.18")
                    self.assertEqual(cfg["chart_flick_duration_ms"], "42")
                    cfg.update(
                        {
                            "backend_label": "Android 真机 (免 Root 高速)",
                            "adb_serial": "192.168.1.50:5555",
                            "scrcpy_max_size": "1600",
                            "scrcpy_max_fps": "120",
                            "chart_offset_ms": "-3.5",
                            "tap_flick_lead_ms": "5.5",
                            "end_flick_lead_ms": "7.5",
                            "chart_flick_distance": "0.22",
                            "chart_flick_duration_ms": "48",
                        }
                    )
                    res = bridge.save_state({"config": cfg, "gui_state": boot["gui_state"]})
                    self.assertTrue(res["ok"])
                    loaded = load_config(cfg_path)
                    self.assertEqual(loaded.device.backend, "android")
                    self.assertEqual(loaded.device.adb_serial, "192.168.1.50:5555")
                    self.assertEqual(loaded.device.scrcpy_max_size, 1600)
                    self.assertEqual(loaded.device.scrcpy_max_fps, 120)
                    self.assertAlmostEqual(loaded.play.chart_offset_ms, -3.5, places=6)
                    self.assertAlmostEqual(loaded.play.touch.tap_flick_lead_ms, 5.5, places=6)
                    self.assertAlmostEqual(loaded.play.touch.end_flick_lead_ms, 7.5, places=6)
                    self.assertAlmostEqual(loaded.play.touch.chart_flick_distance, 0.22, places=6)
                    self.assertAlmostEqual(loaded.play.touch.chart_flick_duration_ms, 48.0, places=6)

                    # 验证合法范围钳制以及 0 值不被覆盖为默认
                    cfg_clamp = dict(cfg)
                    cfg_clamp.update(
                        {
                            "tap_flick_lead_ms": "0",
                            "end_flick_lead_ms": "0",
                            "chart_flick_distance": "0.99",
                            "chart_flick_duration_ms": "5",
                        }
                    )
                    self.assertTrue(bridge.save_state({"config": cfg_clamp, "gui_state": boot["gui_state"]})["ok"])
                    loaded_clamp = load_config(cfg_path)
                    self.assertAlmostEqual(loaded_clamp.play.touch.tap_flick_lead_ms, 0.0, places=6)
                    self.assertAlmostEqual(loaded_clamp.play.touch.end_flick_lead_ms, 0.0, places=6)
                    self.assertAlmostEqual(loaded_clamp.play.touch.chart_flick_distance, 0.35, places=6)
                    self.assertAlmostEqual(loaded_clamp.play.touch.chart_flick_duration_ms, 18.0, places=6)
                    self.assertEqual(bridge._config_to_dict()["tap_flick_lead_ms"], "0")
                    self.assertEqual(bridge._config_to_dict()["chart_flick_distance"], "0.35")
                    self.assertEqual(bridge._config_to_dict()["chart_flick_duration_ms"], "18")
                    # 恢复正常值供后续子进程/截图断言
                    self.assertTrue(bridge.save_state({"config": cfg, "gui_state": boot["gui_state"]})["ok"])

                    # 设备扫描：0 / 1 / 2 台
                    with (
                        mock.patch("holodreams_auto.gui_web.adb.adb_path", return_value="adb.exe"),
                        mock.patch("holodreams_auto.gui_web.adb.list_online_devices", side_effect=[[], ["USB_ONE"], ["USB_A", "192.168.1.2:5555"]]),
                    ):
                        s0 = bridge.scan_android_devices()
                        s1 = bridge.scan_android_devices()
                        s2 = bridge.scan_android_devices()
                    self.assertTrue(s0["ok"] and s0["devices"] == [] and s0["auto_selected"] == "")
                    self.assertTrue(s1["ok"] and s1["auto_selected"] == "USB_ONE")
                    self.assertTrue(s2["ok"] and len(s2["devices"]) == 2 and s2["auto_selected"] == "")

                    # 抓拍并叠加 12 小格判定线（2000x900 宽屏不检查 MuMu/PC 窗口）
                    class _FakeWideSource:
                        size = (2000, 900)

                        def grab(self):
                            return np.full((900, 2000, 3), 25, dtype=np.uint8), time.perf_counter()

                    @contextlib.contextmanager
                    def _fake_open_dev(c):
                        self.assertEqual(c.device.backend, "android")
                        self.assertEqual(c.device.adb_serial, "192.168.1.50:5555")
                        yield _FakeWideSource(), mock.Mock()

                    with (
                        mock.patch("holodreams_auto.gui_web.open_device", _fake_open_dev),
                        mock.patch("holodreams_auto.gui_web.ROOT", root),
                    ):
                        ov = bridge.capture_overlay_preview({"config": cfg, "gui_state": boot["gui_state"]})
                    self.assertTrue(ov["ok"])
                    self.assertEqual(ov["mode"], "overlay")
                    self.assertEqual((ov["width"], ov["height"]), (2000, 900))
                    self.assertEqual(ov["backend"], "android")
                    self.assertEqual(ov["saved_file"], "gui_preview_overlay.png")
                    self.assertTrue((root / "debug" / "gui_preview_overlay.png").is_file())
                    self.assertTrue(str(ov["image_data_url"]).startswith("data:image/jpeg;base64,"))

                    # 启动独立打歌与 ap-s 子进程：透传 -c <cfg_path> 且不依赖 MuMu/PC
                    launched_cmds: list[list[str]] = []

                    class _FakeProc:
                        def __init__(self) -> None:
                            self.stdout = io.StringIO('{"level":"INFO","msg":"ok"}\n')
                            self.stdin = io.StringIO()

                        def wait(self) -> int:
                            return 0

                    def _fake_popen(cmd, *args, **kwargs):
                        launched_cmds.append(list(cmd))
                        return _FakeProc()

                    with mock.patch("holodreams_auto.gui_web.subprocess.Popen", side_effect=_fake_popen):
                        r_play = bridge.run_single_task("standalone_play", {"config": cfg, "gui_state": boot["gui_state"]})
                        self.assertTrue(r_play["ok"])
                        if bridge._worker_thread is not None:
                            bridge._worker_thread.join(timeout=3.0)
                        r_aps = bridge.run_single_task("ap_s", {"config": cfg, "gui_state": boot["gui_state"]})
                        self.assertTrue(r_aps["ok"])
                        if bridge._worker_thread is not None:
                            bridge._worker_thread.join(timeout=3.0)

                    self.assertEqual(len(launched_cmds), 2)
                    self.assertIn(str(cfg_path), launched_cmds[0])
                    self.assertIn("play", launched_cmds[0])
                    self.assertIn("--auto-detect", launched_cmds[0])
                    self.assertIn(str(cfg_path), launched_cmds[1])
                    self.assertIn("ap-s", launched_cmds[1])
                finally:
                    bridge.shutdown()

    def test_tk_gui_android_config_persistence_profile_summary_and_scan(self) -> None:
        from types import SimpleNamespace
        from holodreams_auto.config import Config, load_config, save_config
        from holodreams_auto.gui import CLEAR_MODE_SPECS, HoloDreamsApp
        from holodreams_auto.profiles import ProfileEntry

        class _Var:
            def __init__(self, v):
                self._v = v

            def get(self):
                return self._v

            def set(self, v) -> None:
                self._v = v

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_a = root / "cfg_a.yaml"
            cfg_b = root / "cfg_b.yaml"

            # 准备双方案配置文件，验证 Tk _profile_summary_text 与配置加载/保存隔离
            c_a = Config()
            c_a.device.backend = "android"
            c_a.device.adb_serial = "USB_TK_A"
            c_a.device.scrcpy_max_size = 1600
            c_a.device.scrcpy_max_fps = 120
            c_a.play.chart_offset_ms = -2.0
            c_a.play.touch.tap_flick_lead_ms = 4.5
            c_a.play.touch.end_flick_lead_ms = 6.0
            c_a.play.touch.chart_flick_distance = 0.21
            c_a.play.touch.chart_flick_duration_ms = 46.0
            save_config(c_a, cfg_a)

            c_b = Config()
            c_b.device.backend = "android"
            c_b.device.adb_serial = "192.168.1.99:5555"
            c_b.device.scrcpy_max_size = 1280
            c_b.device.scrcpy_max_fps = 90
            c_b.play.chart_offset_ms = 5.0
            c_b.play.touch.tap_flick_lead_ms = -1.5
            c_b.play.touch.end_flick_lead_ms = 3.5
            c_b.play.touch.chart_flick_distance = 0.16
            c_b.play.touch.chart_flick_duration_ms = 38.0
            save_config(c_b, cfg_b)

            clear_vars = {}
            for pfx, spec in CLEAR_MODE_SPECS.items():
                clear_vars[pfx] = {
                    "play_method": _Var("看谱打歌 (优先AP/无谱回退)"),
                    "difficulty": _Var("expert"),
                    "song_mode": _Var("当前曲目 (current)"),
                    "song_list": _Var(""),
                    "multi_pickup": _Var(True),
                    "multi_reselect_leader": _Var(True),
                    "lb_cost": _Var(str(spec["default_lb_cost"])),
                    "max_plays": _Var("0"),
                    "target_event_pt": _Var("0"),
                    "target_event_badges": _Var("0"),
                    "lb_refill": _Var(False),
                    "refill_limit": _Var("0"),
                }

            logs: list[tuple[str, str]] = []
            toasts: list[str] = []
            app = SimpleNamespace(
                cfg=load_config(cfg_a),
                config_path=cfg_a,
                _selected_task="clear_solo",
                _clear_vars=clear_vars,
                _chart_sync_thread=None,
                var_backend_label=_Var("MuMu 模拟器 (12/15)"),
                var_mumu_path=_Var(r"D:\MuMuPlayer"),
                var_instance=_Var("0"),
                var_touch=_Var("MuMu IPC（推荐，最快）"),
                var_adb_serial=_Var(""),
                var_scrcpy_max_size=_Var("1600"),
                var_scrcpy_max_fps=_Var("60"),
                var_tap_flick_lead_ms=_Var("14"),
                var_end_flick_lead_ms=_Var("12"),
                var_chart_flick_distance=_Var("0.18"),
                var_chart_flick_duration_ms=_Var("42"),
                var_android_device_pick=_Var(""),
                var_package=_Var("自动检测区服 (auto)"),
                var_lang_model=_Var("自动识别（简/繁/日/英）"),
                var_win_title=_Var("hololive"),
                var_pc_input=_Var("前台键鼠模拟 (sendinput)"),
                var_pc_keys=_Var("S,D,F,J,K,L"),
                var_stop_hotkey=_Var("F9"),
                var_target_score=_Var("0"),
                var_note_speed=_Var("10"),
                var_chart_offset_ms=_Var("0"),
                var_chart_cache_status=_Var(""),
                var_offset_ms=_Var("0"),
                var_vision_lead=_Var("22"),
                var_autotune=_Var(True),
                var_notify_channel=_Var("关闭"),
                var_notify_target=_Var(""),
                var_q_clear_multi_grade=_Var(False),
                var_q_clear_multi_party=_Var(False),
                var_q_clear_solo=_Var(True),
                _set_stop_hotkey=lambda hk, persist=False, log=False: None,
                _format_chart_cache_status=lambda: "已缓存 0 份谱面",
                _sync_backend_settings_visibility=lambda: None,
                _save_gui_state=lambda: None,
                _refresh_daily_summary=lambda: None,
                _append_log=lambda lvl, msg: logs.append((lvl, msg)),
                _show_toast=lambda msg, kind="info": toasts.append(msg),
                _parse_lb_cost_label=HoloDreamsApp._parse_lb_cost_label,
                _active_clear_sync_prefix=lambda: "solo",
            )
            app.save_from_widgets = lambda notify_user=False: HoloDreamsApp.save_from_widgets(app, notify_user=notify_user)

            # 1. 加载方案 A 到 Tk 控件
            HoloDreamsApp._load_config_into_widgets(app)
            self.assertEqual(app.var_backend_label.get(), "Android 真机 (免 Root 高速)")
            self.assertEqual(app.var_adb_serial.get(), "USB_TK_A")
            self.assertEqual(app.var_scrcpy_max_fps.get(), "120")
            self.assertEqual(app.var_tap_flick_lead_ms.get(), "4.5")
            self.assertEqual(app.var_end_flick_lead_ms.get(), "6")
            self.assertEqual(app.var_chart_flick_distance.get(), "0.21")
            self.assertEqual(app.var_chart_flick_duration_ms.get(), "46")

            # 2. 在 Tk 修改字段（含范围钳制）并保存，再切到方案 B 验证独立隔离
            app.var_adb_serial.set("USB_TK_A_UPDATED")
            app.var_scrcpy_max_fps.set("90")
            app.var_tap_flick_lead_ms.set("9.5")
            app.var_chart_flick_distance.set("0.01")  # 钳制到 0.05
            app.var_chart_flick_duration_ms.set("250")  # 钳制到 100
            app.save_from_widgets(notify_user=True)
            re_a = load_config(cfg_a)
            self.assertEqual(re_a.device.adb_serial, "USB_TK_A_UPDATED")
            self.assertEqual(re_a.device.scrcpy_max_fps, 90)
            self.assertAlmostEqual(re_a.play.touch.tap_flick_lead_ms, 9.5, places=6)
            self.assertAlmostEqual(re_a.play.touch.chart_flick_distance, 0.05, places=6)
            self.assertAlmostEqual(re_a.play.touch.chart_flick_duration_ms, 100.0, places=6)

            app.cfg = load_config(cfg_b)
            app.config_path = cfg_b
            HoloDreamsApp._load_config_into_widgets(app)
            self.assertEqual(app.var_adb_serial.get(), "192.168.1.99:5555")
            self.assertEqual(app.var_scrcpy_max_size.get(), "1280")
            self.assertEqual(app.var_tap_flick_lead_ms.get(), "-1.5")
            self.assertEqual(app.var_chart_flick_distance.get(), "0.16")
            self.assertEqual(app.var_chart_flick_duration_ms.get(), "38")

            # 3. _profile_summary_text 展示 Android 真机
            entry_b = ProfileEntry(id="p_b", name="方案B", config_path=cfg_b, gui_state_path=root / "s_b.json")
            self.assertIn("Android (192.168.1.99:5555)", HoloDreamsApp._profile_summary_text(app, entry_b))

            # 4. _on_android_scan_done 自动填入唯一设备
            HoloDreamsApp._on_android_scan_done(app, ["PIXEL_SCAN_OK"], "")
            self.assertEqual(app.var_adb_serial.get(), "PIXEL_SCAN_OK")
            self.assertEqual(load_config(cfg_b).device.adb_serial, "PIXEL_SCAN_OK")


class TestWideNavigationTargetScore(unittest.TestCase):
    """20:9 (2000x900 / 1600x720) 与 21:9 (2520x1080) 目标刷分全链路宽屏导航适配与 16:9 恒等性测试。"""

    def test_wide_three_anchor_helpers_and_16_9_identity(self) -> None:
        from holodreams_auto.nav.screens import (
            RESULT_COMBO_ROI,
            RESULT_SCORE_ROI,
            SONG_DIFF_BAR_ROI,
            result_combo_roi,
            result_score_roi,
            song_diff_bar_roi,
            wide_dx,
            wide_point,
            wide_roi,
            wide_x,
        )

        # 16:9 (1280x720 / 1920x1080) 必须 100% 数学恒等
        for w16, h16 in ((1280, 720), (1920, 1080)):
            for anc in ("center", "right", "left"):
                self.assertEqual(wide_x(946.0, w16, h16, anchor=anc), 946.0)
                self.assertEqual(wide_point((925, 656), w16, h16, anchor=anc), (925, 656))
                self.assertEqual(wide_roi((835, 582, 165, 42), w16, h16, anchor=anc), (835, 582, 165, 42))
            self.assertEqual(wide_dx(48.0, w16, h16), 48.0)
            self.assertEqual(song_diff_bar_roi(w16, h16), SONG_DIFF_BAR_ROI)
            self.assertEqual(result_score_roi(w16, h16), RESULT_SCORE_ROI)
            self.assertEqual(result_combo_roi(w16, h16), RESULT_COMBO_ROI)

        # 20:9 (2000x900 与 1600x720 同比例，ref_w/w = 0.8) 精准对齐真机实测数据
        for w20, h20 in ((2000, 900), (1600, 720)):
            self.assertAlmostEqual(wide_x(640.0, w20, h20, anchor="center"), 640.0, places=6)
            self.assertEqual(wide_point((946, 653), w20, h20, anchor="center"), (885, 653))
            self.assertAlmostEqual(wide_x(941.0, w20, h20, anchor="right"), 1008.8, places=4)
            self.assertEqual(wide_point((1223, 55), w20, h20, anchor="right"), (1234, 55))
            self.assertAlmostEqual(wide_dx(48.0, w20, h20), 38.4, places=6)
            self.assertAlmostEqual(wide_dx(18.0, w20, h20), 14.4, places=6)

        # 21:9 (2520x1080, ref_w=1920, ref_w/w=16/21)
        self.assertAlmostEqual(wide_x(640.0, 2520, 1080, anchor="center"), 640.0, places=6)
        self.assertAlmostEqual(wide_x(1280.0, 2520, 1080, anchor="right"), 1280.0, places=6)
        self.assertAlmostEqual(wide_dx(48.0, 2520, 1080), 48.0 * (16.0 / 21.0), places=6)
        self.assertEqual(wide_point((946, 653), 2520, 1080, anchor="center"), (873, 653))

    def test_wide_song_select_difficulty_detection_and_selection(self) -> None:
        from holodreams_auto.config import Config
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import (
            Screen,
            song_diff_bar_roi,
            song_select_active_difficulty,
            wide_x,
        )
        from holodreams_auto.result_reader import OcrItem

        for fw, fh in ((2000, 900), (1600, 720), (2520, 1080)):
            roi = song_diff_bar_roi(fw, fh)
            self.assertGreaterEqual(roi[0] + roi[2], 1100.0)
            cx_exp = wide_x(941.0, fw, fh, anchor="right")
            self.assertTrue(roi[0] <= cx_exp <= roi[0] + roi[2])

            # 合成选中 EXPERT 的高亮白椭圆（圆心位于 cx_exp, y=616）
            frame = np.full((fh, fw, 3), 40, dtype=np.uint8)
            px_cx = round(cx_exp * fw / 1280.0)
            px_cy = round(616.0 * fh / 720.0)
            rx = round(28.0 * fh / 720.0)
            ry = round(18.0 * fh / 720.0)
            cv2.rectangle(frame, (px_cx - rx, px_cy - ry), (px_cx + rx, px_cy + ry), (255, 255, 255), -1)

            # 无 items 时按右锚映射难度圆心也能准确检出 "expert"（修复 20:9 返回 None）
            self.assertEqual(song_select_active_difficulty(frame), "expert")

            # 有 OCR 难度文字且因挖孔略向左偏 12px 时，优先基于 OCR 文字中心上方检测
            shifted_frame = np.full((fh, fw, 3), 40, dtype=np.uint8)
            shifted_cx = cx_exp - 12.0
            s_px_cx = round(shifted_cx * fw / 1280.0)
            cv2.rectangle(shifted_frame, (s_px_cx - rx, px_cy - ry), (s_px_cx + rx, px_cy + ry), (255, 255, 255), -1)
            ocr_items = [OcrItem(shifted_cx - 28.0, 646.0, 56.0, 22.0, "EXPERT")]
            self.assertEqual(song_select_active_difficulty(shifted_frame, ocr_items), "expert")

        # 20:9 实测 EXPERT 在 x=980..1037：select_song_difficulty 必须命中并优先点击 OCR 中心 (1008, 657)
        fw, fh = 2000, 900
        frame_hard = np.full((fh, fw, 3), 40, dtype=np.uint8)
        cx_hard = wide_x(852.0, fw, fh, anchor="right")
        hx = round(cx_hard * fw / 1280.0)
        hy = round(616.0 * fh / 720.0)
        cv2.rectangle(frame_hard, (hx - 35, hy - 22), (hx + 35, hy + 22), (255, 255, 255), -1)
        items_20 = [
            OcrItem(775, 646, 46, 22, "EASY"),
            OcrItem(838, 646, 60, 22, "NORMAL"),
            OcrItem(912, 646, 52, 22, "HARD"),
            OcrItem(980, 646, 57, 22, "EXPERT"),
        ]

        class _DiffNav(GameNavigator):
            def __init__(self) -> None:
                super().__init__(Config(), source=type("_S", (), {"size": (fw, fh)})(), touch=None, ocr=None)
                self._frame = frame_hard
                self._items = items_20
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, point, what: str = "") -> None:
                self.taps.append((tuple(point), what))

            def look(self, still_ok: bool = False, blocking_ok: bool = False):
                return Screen.SONG_SELECT, self._items

        nav = _DiffNav()
        nav.select_song_difficulty("expert")
        self.assertEqual(len(nav.taps), 1)
        self.assertEqual(nav.taps[0][1], "难度·EXPERT")
        self.assertEqual(nav.taps[0][0], (1008, 657))

    def test_wide_unit_confirm_lb_capsule_flame_and_auto_toggle(self) -> None:
        from holodreams_auto.config import Config
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen, wide_dx, wide_x
        from holodreams_auto.result_reader import OcrItem

        for fw, fh in ((2000, 900), (1600, 720), (2520, 1080)):
            # 1) 编队确认页充能胶囊：×0 居中显示直接跳过弹窗；×1 标红也能在居中锚红区检出；右侧 ×6 不误判
            frame = np.full((fh, fw, 3), 30, dtype=np.uint8)
            x_zero = wide_x(930.0, fw, fh, anchor="center")
            x_gift = wide_x(965.0, fw, fh, anchor="center")

            class _UnitNav(GameNavigator):
                def __init__(self, frm: np.ndarray, its: list[OcrItem]) -> None:
                    c = Config()
                    c.loop.clear_boost = False
                    super().__init__(c, source=type("_S", (), {"size": (fw, fh)})(), touch=None, ocr=None)
                    self.last_screen = Screen.UNIT_CONFIRM
                    self._frame = frm
                    self._items = its
                    self.taps: list[tuple[tuple[int, int], str]] = []

                def _sleep(self, _s: float) -> None:
                    pass

                def tap(self, point, what: str = "") -> None:
                    self.taps.append((tuple(point), what))

                def look(self, still_ok: bool = False, blocking_ok: bool = False):
                    return self.last_screen, self._items

            nav0 = _UnitNav(frame, [OcrItem(1030, 38, 120, 32, "10/10"), OcrItem(x_zero, 592, 30, 24, "×0")])
            val0, red0 = nav0._displayed_lb_cost()
            self.assertEqual((val0, red0), (0, False))
            self.assertEqual(nav0.set_boost_cost(0), 0)
            self.assertEqual(nav0.taps, [], "宽屏识别到 ×0 时应直接跳过打开充能弹窗")

            # 右侧 🎁×6 不能误读为能耗 6
            nav_gift_only = _UnitNav(frame, [OcrItem(x_gift, 592, 34, 24, "×6")])
            self.assertIsNone(nav_gift_only._displayed_lb_cost()[0])

            # 标红检测框居中锚映射：在居中 x16=865..895 涂红像素可检出 red_capped=True
            red_frame = np.full((fh, fw, 3), 30, dtype=np.uint8)
            rx_c = round(wide_x(875.0, fw, fh, anchor="center") * fw / 1280.0)
            ry_c = round(602.0 * fh / 720.0)
            cv2.rectangle(red_frame, (rx_c - 12, ry_c - 10), (rx_c + 12, ry_c + 10), (40, 40, 235), -1)
            x_one = wide_x(855.0, fw, fh, anchor="center")
            nav_red = _UnitNav(red_frame, [OcrItem(x_one, 592, 95, 24, "×1|🎁×6")])
            val_r, is_red = nav_red._displayed_lb_cost()
            self.assertEqual((val_r, is_red), (1, True))

            # 2) AUTO 开关水平偏移缩放：真实白球在 scaled dx=48+18 处，而旧未缩放 dx=66 处涂亮背景也不误判
            auto_x = wide_x(438.0, fw, fh, anchor="center")
            auto_w = wide_dx(62.0, fw, fh)
            auto_end = auto_x + auto_w
            expected_pt = (round(auto_end + wide_dx(48.0, fw, fh)), 655)
            expected_lit_x = round(expected_pt[0] + wide_dx(18.0, fw, fh))
            overshoot_x = round(auto_end + 66.0)
            self.assertGreater(overshoot_x - expected_lit_x, 8)

            # 情景 A：开关为 OFF（真白球位暗），但旧过冲位涂纯白 -> 不得误判为 ON，enabled=False 应 0 点击
            frm_off = np.full((fh, fw, 3), 40, dtype=np.uint8)
            ov_px = round(overshoot_x * fw / 1280.0)
            cy_px = round(655.0 * fh / 720.0)
            cv2.rectangle(frm_off, (ov_px - 8, cy_px - 10), (ov_px + 8, cy_px + 10), (255, 255, 255), -1)
            nav_off = _UnitNav(frm_off, [OcrItem(auto_x, 643.0, auto_w, 24.0, "AUTO")])
            self.assertFalse(nav_off.set_auto_live(False))
            self.assertEqual(nav_off.taps, [], "宽屏 AUTO 偏移缩放后不应被右侧亮区误判为 ON")

            # 情景 B：开关为 ON（真白球位纯白，过冲位暗）-> enabled=False 应准确点击缩放后的开关中心 expected_pt
            frm_on = np.full((fh, fw, 3), 40, dtype=np.uint8)
            lit_px = round(expected_lit_x * fw / 1280.0)
            cv2.rectangle(frm_on, (lit_px - 10, cy_px - 10), (lit_px + 10, cy_px + 10), (255, 255, 255), -1)
            nav_on = _UnitNav(frm_on, [OcrItem(auto_x, 643.0, auto_w, 24.0, "AUTO")])
            self.assertFalse(nav_on.set_auto_live(False))
            self.assertEqual(nav_on.taps, [(expected_pt, "AUTO(OFF)")])

    def test_wide_lb_setting_visual_4_cyan_buttons_and_right_anchor_fallback(self) -> None:
        from holodreams_auto.config import Config
        from holodreams_auto.nav.navigator import BTN_LB_COST, BTN_LB_MIN, BTN_LB_PLUS, GameNavigator
        from holodreams_auto.nav.screens import Screen, detect_lb_slider_buttons, wide_point
        from holodreams_auto.result_reader import OcrItem

        # 1) 20:9 (2000x900) 实测 4 个青色圆按钮视觉定位：(855, 431) 与 (1137, 431)，屏蔽滑条/恢复/决定/顶部钻石干扰
        fw, fh = 2000, 900
        drawer_frame = np.full((fh, fw, 3), 245, dtype=np.uint8)
        cyan = (230, 185, 30)  # B>190, G>140, R<100
        radius_px = round(21.0 * fh / 720.0)
        for cx_d in (855, 915, 1137, 1197):
            cx_p = round(cx_d * fw / 1280.0)
            cy_p = round(431.0 * fh / 720.0)
            cv2.circle(drawer_frame, (cx_p, cy_p), radius_px, cyan, -1)
            # 圆内白字符，验证真实带字按钮仍能保持连通域面积达标
            cv2.line(drawer_frame, (cx_p - 8, cy_p), (cx_p + 8, cy_p), (255, 255, 255), 3)
        # 干扰物：同排中间细长滑条、下方「恢复」/「决定」大青色按钮、顶部钻石图标
        cv2.rectangle(drawer_frame, (round(960 * fw / 1280), round(427 * fh / 720)), (round(1090 * fw / 1280), round(435 * fh / 720)), cyan, -1)
        cv2.rectangle(drawer_frame, (round(900 * fw / 1280), round(555 * fh / 720)), (round(1040 * fw / 1280), round(595 * fh / 720)), cyan, -1)
        cv2.rectangle(drawer_frame, (round(1020 * fw / 1280), round(635 * fh / 720)), (round(1180 * fw / 1280), round(685 * fh / 720)), cyan, -1)
        cv2.circle(drawer_frame, (round(1050 * fw / 1280), round(95 * fh / 720)), radius_px, cyan, -1)

        lb_items = [
            OcrItem(840, 90, 110, 30, "充能设定"),
            OcrItem(840, 320, 120, 28, "演出能量"),
            OcrItem(1070, 646, 70, 28, "决定"),
        ]
        detected = detect_lb_slider_buttons(drawer_frame, lb_items)
        self.assertIsNotNone(detected)
        assert detected is not None
        self.assertAlmostEqual(detected[0][0], 855, delta=1)
        self.assertAlmostEqual(detected[0][1], 431, delta=1)
        self.assertAlmostEqual(detected[1][0], 1137, delta=1)
        self.assertAlmostEqual(detected[1][1], 431, delta=1)

        class _LbWideNav(GameNavigator):
            def __init__(self, w: int, h: int, drawer_frm: np.ndarray) -> None:
                c = Config()
                c.loop.clear_boost = False
                super().__init__(c, source=type("_S", (), {"size": (w, h)})(), touch=None, ocr=None)
                self.last_screen = Screen.UNIT_CONFIRM
                self._frame = np.zeros((h, w, 3), dtype=np.uint8)
                self._items = [OcrItem(1030, 38, 120, 32, "10/10")]
                self._drawer_frm = drawer_frm
                self.taps: list[tuple[tuple[int, int], str]] = []
                self._step = 0

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, point, what: str = "") -> None:
                self.taps.append((tuple(point), what))

            def look(self, still_ok: bool = False, blocking_ok: bool = False):
                self._step += 1
                if self._step == 1:
                    return Screen.UNIT_CONFIRM, self._items
                self._frame = self._drawer_frm
                return Screen.LB_SETTING, lb_items

        # 视觉检出 4 青圆：火焰点 (885, 653) -> << (855, 431) -> + (1137, 431) x2 -> OCR 决定 (1105, 660)
        nav_vis = _LbWideNav(2000, 900, drawer_frame)
        self.assertEqual(nav_vis.set_boost_cost(2), 2)
        self.assertEqual(nav_vis.taps[0], ((885, 653), "充能设定"))
        self.assertAlmostEqual(nav_vis.taps[1][0][0], 855, delta=1)
        self.assertEqual(nav_vis.taps[1][1], "充能<<最小")
        plus_taps = [pt for pt, lbl in nav_vis.taps if lbl == "充能+1"]
        self.assertEqual(len(plus_taps), 2)
        self.assertAlmostEqual(plus_taps[0][0], 1137, delta=1)
        self.assertEqual(nav_vis.taps[-1], ((1105, 660), "决定（充能设定）"))

        # 纯黑帧视觉未检出 4 青圆 -> 回退右锚映射 BTN_LB_MIN / BTN_LB_PLUS（兼容 20:9 与 21:9）
        for w_fb, h_fb in ((2000, 900), (2520, 1080)):
            black_frm = np.zeros((h_fb, w_fb, 3), dtype=np.uint8)
            self.assertIsNone(detect_lb_slider_buttons(black_frm, lb_items))
            nav_fb = _LbWideNav(w_fb, h_fb, black_frm)
            self.assertEqual(nav_fb.set_boost_cost(1), 1)
            self.assertIn((wide_point(BTN_LB_MIN, w_fb, h_fb, anchor="right"), "充能<<最小"), nav_fb.taps)
            self.assertIn((wide_point(BTN_LB_PLUS, w_fb, h_fb, anchor="right"), "充能+1"), nav_fb.taps)

        # 16:9 恒等不变
        nav_16 = _LbWideNav(1280, 720, np.zeros((720, 1280, 3), dtype=np.uint8))
        self.assertEqual(nav_16.set_boost_cost(1), 1)
        self.assertEqual(nav_16.taps[0], (BTN_LB_COST, "充能设定"))
        self.assertIn((BTN_LB_MIN, "充能<<最小"), nav_16.taps)
        self.assertIn((BTN_LB_PLUS, "充能+1"), nav_16.taps)

    def test_wide_result_score_fallback_roi_and_retry_live_right_anchor_pause(self) -> None:
        from holodreams_auto.config import Config
        from holodreams_auto.nav.navigator import BTN_PLAY_PAUSE, GameNavigator
        from holodreams_auto.nav.screens import RESULT_COMBO_ROI, RESULT_SCORE_ROI, Screen, wide_point
        from holodreams_auto.player.guard import PAUSE_POS, load_template
        from holodreams_auto.result_reader import OcrItem

        # 1) 结算主成绩页兜底 SCORE / COMBO ROI：20:9 实测 '01586933' 位于 (895, 119, 240, 45)
        for fw, fh in ((2000, 900), (1600, 720), (2520, 1080), (1280, 720)):
            seen_rois: list[tuple[float, float, float, float]] = []

            class _FakeOcr:
                def read_text(self, _frm, roi):
                    seen_rois.append(roi)
                    # 首调为 SCORE，次调为 COMBO
                    if len(seen_rois) == 1:
                        return "01586933"
                    return "800"

            nav = GameNavigator(Config(), source=type("_S", (), {"size": (fw, fh)})(), touch=None, ocr=_FakeOcr())
            frm = np.zeros((fh, fw, 3), dtype=np.uint8)
            counts = nav._extract_result_counts(frm, [OcrItem(80, 30, 120, 30, "RESULT")])
            self.assertEqual(counts.score, 1586933)
            self.assertEqual(counts.combo, 800)
            self.assertEqual(len(seen_rois), 2)
            score_roi, combo_roi = seen_rois
            if (fw, fh) == (1280, 720):
                self.assertEqual(score_roi, RESULT_SCORE_ROI)
                self.assertEqual(combo_roi, RESULT_COMBO_ROI)
            else:
                # 必须完整包裹 20:9 实测 (895, 119, 240, 45) -> x ∈ [895, 1135]
                self.assertLessEqual(score_roi[0], 895.0)
                self.assertGreaterEqual(score_roi[0] + score_roi[2], 1135.0)
                self.assertLess(combo_roi[0], RESULT_COMBO_ROI[0])

        # 2) retry_live() 右锚暂停键点击（含 20:9 / 21:9 常规横屏、反横屏挖孔左移与 16:9 恒等）
        tpl = load_template()
        for fw, fh, expected_pt in (
            (1280, 720, BTN_PLAY_PAUSE),
            (2000, 900, wide_point(BTN_PLAY_PAUSE, 2000, 900, anchor="right")),
            (2520, 1080, wide_point(BTN_PLAY_PAUSE, 2520, 1080, anchor="right")),
        ):
            class _RetryNav(GameNavigator):
                def __init__(self, frm: np.ndarray | None = None) -> None:
                    super().__init__(Config(), source=type("_S", (), {"size": (fw, fh)})(), touch=None, ocr=None)
                    self._frame = frm
                    self.taps: list[tuple[tuple[int, int], str]] = []
                    self._step = 0

                def _sleep(self, _s: float) -> None:
                    pass

                def tap(self, point, what: str = "") -> None:
                    self.taps.append((tuple(point), what))

                def look(self, still_ok: bool = False, blocking_ok: bool = False):
                    self._step += 1
                    if self._step == 1:
                        return Screen.PAUSE, [OcrItem(600, 505, 80, 32, "重试")]
                    return Screen.RETRY_CONFIRM, [OcrItem(710, 530, 80, 32, "重试")]

            rnav = _RetryNav()
            rnav.retry_live(timeout_s=5.0)
            self.assertEqual(rnav.taps[0], (expected_pt, "暂停"))

        # 反横屏挖孔左移 48px（720p 设计像素）：retry_live 借助 pause_match 精确跟随左移后的暂停键
        if tpl is not None:
            fw, fh = 2000, 900
            scale = fh / 720.0
            shift_d = 48.0
            frm_rev = np.full((fh, fw, 3), 20, dtype=np.uint8)
            th, tw = tpl.shape[:2]
            scaled_tpl = cv2.resize(tpl, (round(tw * scale), round(th * scale)), interpolation=cv2.INTER_AREA)
            px_x = round(fw - (1280 - PAUSE_POS[0] + shift_d) * scale)
            px_y = round(PAUSE_POS[1] * scale)
            sh_t, sw_t = scaled_tpl.shape[:2]
            frm_rev[px_y : px_y + sh_t, px_x : px_x + sw_t] = scaled_tpl

            class _RevRetryNav(GameNavigator):
                def __init__(self) -> None:
                    super().__init__(Config(), source=type("_S", (), {"size": (fw, fh)})(), touch=None, ocr=None)
                    self._frame = frm_rev
                    self.taps: list[tuple[tuple[int, int], str]] = []
                    self._step = 0

                def _sleep(self, _s: float) -> None:
                    pass

                def tap(self, point, what: str = "") -> None:
                    self.taps.append((tuple(point), what))

                def look(self, still_ok: bool = False, blocking_ok: bool = False):
                    self._step += 1
                    if self._step == 1:
                        return Screen.PAUSE, [OcrItem(600, 505, 80, 32, "重试")]
                    return Screen.RETRY_CONFIRM, [OcrItem(710, 530, 80, 32, "重试")]

            rev_nav = _RevRetryNav()
            rev_nav.retry_live(timeout_s=5.0)
            expected_rev = wide_point((BTN_PLAY_PAUSE[0] - shift_d, BTN_PLAY_PAUSE[1]), fw, fh, anchor="right")
            self.assertAlmostEqual(rev_nav.taps[0][0][0], expected_rev[0], delta=2)
            self.assertEqual(rev_nav.taps[0][0][1], expected_rev[1])


class TestWideBoardOptimizer(unittest.TestCase):
    def test_multitouch_pinch_whitelist_includes_android_scrcpy_touch(self) -> None:
        from holodreams_auto.board_optimizer import BoardExecutor
        from holodreams_auto.device.adb import AdbTouch
        from holodreams_auto.device.pc_win32 import Win32Touch

        def _make_exec(touch_obj, backend: str = "android_scrcpy") -> BoardExecutor:
            cfg = Config()
            cfg.device.backend = backend
            nav = type(
                "_Nav",
                (),
                {
                    "cfg": cfg,
                    "touch": touch_obj,
                    "source": type("_Src", (), {"size": (2000, 900)})(),
                    "_frame": None,
                    "stop": threading.Event(),
                },
            )()
            return BoardExecutor(nav)  # type: ignore[arg-type]

        # 1) AndroidScrcpyTouch 命中真多指白名单
        scrcpy_touch = AndroidScrcpyTouch.__new__(AndroidScrcpyTouch)
        self.assertTrue(_make_exec(scrcpy_touch, backend="android_scrcpy")._supports_multitouch_pinch())
        # 2) PC 后端 / Win32Touch / AdbTouch 严格排除
        self.assertFalse(_make_exec(scrcpy_touch, backend="pc")._supports_multitouch_pinch())
        win_touch = Win32Touch.__new__(Win32Touch)
        self.assertFalse(_make_exec(win_touch, backend="pc")._supports_multitouch_pinch())
        adb_touch = AdbTouch.__new__(AdbTouch)
        self.assertFalse(_make_exec(adb_touch, backend="adb")._supports_multitouch_pinch())

    def test_board_canvas_frame_and_coord_transforms_16_9_and_wide(self) -> None:
        from holodreams_auto.board_optimizer import (
            BOARD_CARD_BTN_ROI,
            BOARD_HOLOMEM_TABS_ROI,
            BOARD_ORIGIN_DEFAULT,
            BOARD_PROFILE_NAME_ROI,
            BOARD_SAFE_TAP_X,
            _board_canvas_frame,
            _board_canvas_to_design,
            _board_canvas_to_px,
            _board_default_origin,
            _board_design_to_canvas,
            _board_px_to_canvas,
            _board_safe_tap_x,
            _board_ui_point,
            _board_ui_roi,
        )

        # 16:9 下画布尺寸、原点、安全区、坐标与 ROI 100% 数学恒等
        for w, h in ((1280, 720), (1920, 1080)):
            frm = np.zeros((h, w, 3), dtype=np.uint8)
            img, sc = _board_canvas_frame(frm)
            self.assertEqual(img.shape[:2], (720, 1280))
            self.assertAlmostEqual(sc, h / 720.0, places=9)
            self.assertEqual(_board_default_origin(w, h), BOARD_ORIGIN_DEFAULT)
            self.assertEqual(_board_safe_tap_x(w, h), BOARD_SAFE_TAP_X)
            self.assertEqual(_board_ui_roi(BOARD_CARD_BTN_ROI, w, h, anchor="right"), BOARD_CARD_BTN_ROI)
            self.assertEqual(_board_ui_roi(BOARD_HOLOMEM_TABS_ROI, w, h, anchor="center"), BOARD_HOLOMEM_TABS_ROI)
            self.assertEqual(_board_ui_roi(BOARD_PROFILE_NAME_ROI, w, h, anchor="left"), BOARD_PROFILE_NAME_ROI)
            self.assertEqual(_board_ui_point((1180, 620), w, h, anchor="right"), (1180, 620))
            self.assertEqual(_board_canvas_to_design(776.0, 360.0, w, h), (776.0, 360.0))

        # 20:9 (2000x900 / 1600x720) -> 1600x720; 21:9 (2520x1080) -> 1680x720; 19.5:9 (2340x1080) -> 1560x720
        for w, h, exp_w720 in (
            (2000, 900, 1600),
            (1600, 720, 1600),
            (2520, 1080, 1680),
            (2340, 1080, 1560),
        ):
            frm = np.zeros((h, w, 3), dtype=np.uint8)
            img, sc = _board_canvas_frame(frm)
            self.assertEqual(img.shape[:2], (720, exp_w720))
            self.assertAlmostEqual(sc, h / 720.0, places=9)
            self.assertEqual(_board_default_origin(w, h), (exp_w720 * 0.5, 360.0))
            self.assertEqual(_board_safe_tap_x(w, h), (BOARD_SAFE_TAP_X[0], BOARD_SAFE_TAP_X[1] + (exp_w720 - 1280)))

            # 双向换算精确互逆
            cx, cy = exp_w720 * 0.5 + 136.0, 224.0
            px, py = _board_canvas_to_px(cx, cy, w, h)
            self.assertEqual((px, py), (round(cx * h / 720.0), round(cy * h / 720.0)))
            rcx, rcy = _board_px_to_canvas(px, py, w, h)
            self.assertAlmostEqual(rcx, cx, delta=1.0)
            self.assertAlmostEqual(rcy, cy, delta=1.0)

            dx, dy = _board_canvas_to_design(cx, cy, w, h)
            bcx, bcy = _board_design_to_canvas(dx, dy, w, h)
            self.assertAlmostEqual(bcx, cx, places=6)
            self.assertAlmostEqual(bcy, cy, places=6)

    def test_wide_20_9_undistorted_cell_classify_shift_pinch_and_connect_card_match(self) -> None:
        from holodreams_auto.board_optimizer import (
            BOARD_CELL_PX,
            BOARD_CONNECT_GRID_ROI,
            BoardExecutor,
            _board_canvas_to_px,
            _measure_board_shift,
            classify_board_cell,
            match_connect_card_in_frame,
        )

        # 1) 在 2000x900 (20:9, scale=1.25) 物理画面绘制 1:1 真圆节点，验证无畸变分类与全盘扫描
        w, h = 2000, 900
        scale = h / 720.0  # 1.25
        frame = np.full((h, w, 3), (236, 232, 230), dtype=np.uint8)
        ox_c, oy_c = 800.0, 360.0

        def _draw_node(img_phy: np.ndarray, col: int, row: int, unlocked: bool, dx_c: float = 0.0, dy_c: float = 0.0) -> None:
            cx_p = round((ox_c + col * BOARD_CELL_PX + dx_c) * scale)
            cy_p = round((oy_c + row * BOARD_CELL_PX + dy_c) * scale)
            r_out = round(40 * scale)
            r_in = round(34 * scale)
            r_mid = round(14 * scale)
            if unlocked:
                cv2.circle(img_phy, (cx_p, cy_p), r_out, (45, 190, 255), -1)
                cv2.circle(img_phy, (cx_p, cy_p), r_mid, (255, 255, 255), -1)
                cv2.circle(img_phy, (cx_p, cy_p), r_out, (20, 120, 200), max(2, round(3 * scale)))
            else:
                cv2.circle(img_phy, (cx_p, cy_p), r_out, (60, 140, 235), -1)
                cv2.circle(img_phy, (cx_p, cy_p), r_in, (215, 215, 215), -1)
                cv2.circle(img_phy, (cx_p, cy_p), r_mid, (160, 160, 160), 2)

        _draw_node(frame, 1, 0, unlocked=True)
        _draw_node(frame, 3, 0, unlocked=True)
        _draw_node(frame, -1, 0, unlocked=False)
        _draw_node(frame, -3, 0, unlocked=False)
        _draw_node(frame, 0, -1, unlocked=True)

        self.assertEqual(classify_board_cell(frame, round(ox_c + BOARD_CELL_PX), 360), "unlocked")
        self.assertEqual(classify_board_cell(frame, round(ox_c + 3 * BOARD_CELL_PX), 360), "unlocked")
        self.assertEqual(classify_board_cell(frame, round(ox_c - BOARD_CELL_PX), 360), "locked")
        self.assertEqual(classify_board_cell(frame, round(ox_c + 2 * BOARD_CELL_PX), 224), "empty")

        # 2) _measure_board_shift 在 2000x900 上精确测得等高画布位移 (-136, +68)
        f_before = np.full((h, w, 3), (235, 235, 235), dtype=np.uint8)
        f_after = np.full((h, w, 3), (235, 235, 235), dtype=np.uint8)
        rng = np.random.default_rng(2026)
        # 在前后两帧铺设真实面板密度的非周期性节点纹理（确保帧差均值超过静止阈值 2.8）
        pts = [
            (260 + ix * 125 + (iy % 2) * 35, 130 + iy * 95 + (ix % 3) * 12)
            for iy in range(4)
            for ix in range(9)
        ]
        for idx_p, (px_c, py_c) in enumerate(pts):
            rr = round((26 + (idx_p % 4) * 5) * scale)
            col_bgr = (int(rng.integers(20, 170)), int(rng.integers(20, 170)), int(rng.integers(20, 170)))
            cv2.circle(f_before, (round(px_c * scale), round(py_c * scale)), rr, col_bgr, -1)
            cv2.rectangle(
                f_before,
                (round((px_c - 14) * scale), round((py_c - 8) * scale)),
                (round((px_c + 14) * scale), round((py_c + 8) * scale)),
                (250, 250, 250),
                -1,
            )
            cv2.circle(f_after, (round((px_c - 136.0) * scale), round((py_c + 68.0) * scale)), rr, col_bgr, -1)
            cv2.rectangle(
                f_after,
                (round((px_c - 136.0 - 14) * scale), round((py_c + 68.0 - 8) * scale)),
                (round((px_c - 136.0 + 14) * scale), round((py_c + 68.0 + 8) * scale)),
                (250, 250, 250),
                -1,
            )
        measured = _measure_board_shift(f_before, f_after, expected=(-136.0, 68.0), tol=60.0)
        self.assertIsNotNone(measured)
        assert measured is not None
        self.assertAlmostEqual(measured[0], -136.0, delta=2.0)
        self.assertAlmostEqual(measured[1], 68.0, delta=2.0)

        # 3) 20:9 双指捏合（AndroidScrcpyTouch 衍生真多指类）+ 缩放后中心匹配 + 物理坐标无偏移
        origin_art = np.zeros((88, 88, 3), dtype=np.uint8)
        cv2.circle(origin_art, (44, 44), 38, (40, 130, 240), -1)
        cv2.rectangle(origin_art, (20, 24), (66, 40), (245, 220, 60), -1)
        cv2.circle(origin_art, (34, 58), 10, (255, 60, 120), -1)
        cv2.circle(origin_art, (56, 56), 8, (60, 240, 110), -1)

        f_1x = np.full((h, w, 3), (228, 228, 228), dtype=np.uint8)
        art_1x = cv2.resize(origin_art, (round(88 * scale), round(88 * scale)), interpolation=cv2.INTER_LINEAR)
        ah1, aw1 = art_1x.shape[:2]
        cx_1x, cy_1x = round(800 * scale), round(360 * scale)
        f_1x[cy_1x - ah1 // 2 : cy_1x - ah1 // 2 + ah1, cx_1x - aw1 // 2 : cx_1x - aw1 // 2 + aw1] = art_1x

        sc_z = 0.50
        f_zoom = np.full((h, w, 3), (228, 228, 228), dtype=np.uint8)
        art_z = cv2.resize(origin_art, (round(88 * sc_z * scale), round(88 * sc_z * scale)), interpolation=cv2.INTER_AREA)
        ahz, awz = art_z.shape[:2]
        f_zoom[cy_1x - ahz // 2 : cy_1x - ahz // 2 + ahz, cx_1x - awz // 2 : cx_1x - awz // 2 + awz] = art_z

        class _ScrcpyPinchStub(AndroidScrcpyTouch):
            def __init__(self) -> None:
                self.ops: list[tuple] = []

            def down(self, finger: int, x: int, y: int) -> None:
                self.ops.append(("down", finger, x, y))

            def move(self, finger: int, x: int, y: int) -> None:
                self.ops.append(("move", finger, x, y))

            def up(self, finger: int) -> None:
                self.ops.append(("up", finger))

            def flush(self) -> None:
                pass

        pinch_touch = _ScrcpyPinchStub()
        grab_seq = [f_1x, f_zoom]
        grab_idx = [0]

        class _WideSrc:
            size = (w, h)

            def grab(self):
                i = min(grab_idx[0], len(grab_seq) - 1)
                grab_idx[0] += 1
                return grab_seq[i], 0.0

        cfg = Config()
        cfg.device.backend = "android_scrcpy"

        class _WideNav:
            def __init__(self) -> None:
                self.cfg = cfg
                self.source = _WideSrc()
                self.touch = pinch_touch
                self._frame = f_1x
                self.stop = threading.Event()
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _s: float) -> None:
                pass

            def look(self, still_ok: bool = False):
                return None, []

            def tap(self, pt, what: str = "") -> None:
                self.taps.append((tuple(pt), what))

        wnav = _WideNav()
        wex = BoardExecutor(wnav)  # type: ignore[arg-type]
        self.assertEqual((wex.origin_x, wex.origin_y), (800.0, 360.0))
        self.assertTrue(wex._supports_multitouch_pinch())
        wex._capture_origin_template()
        self.assertIsNotNone(wex._origin_template)
        self.assertEqual(wex._origin_template.shape[:2], (88, 88))

        zpt = wex._pinch_zoom_locate_cell(4, -2)
        self.assertIsNotNone(zpt)
        assert zpt is not None
        # 缩放 0.50x 下 (4, -2) 位于无畸变 1600x720 画布 (800 + 4*68, 360 - 2*68) = (1072, 224)
        self.assertAlmostEqual(zpt[0], 800 + 4 * 68, delta=6)
        self.assertAlmostEqual(zpt[1], 360 - 2 * 68, delta=6)
        # 验证双指第二指确实落在 2000px 宽屏右侧（按 scale=1.25 映射，x_px > 1600），且最终手指全部释放
        downs = [op for op in pinch_touch.ops if op[0] == "down"]
        self.assertGreaterEqual(len(downs), 2)
        self.assertEqual(downs[0][1], 0)
        self.assertEqual(downs[1][1], 1)
        self.assertGreater(downs[1][2], 1600)
        self.assertEqual(_board_canvas_to_px(zpt[0], zpt[1], w, h), (round(zpt[0] * scale), round(zpt[1] * scale)))

        # 4) 20:9 连结卡缩略图在无畸变 1600x720 画布右锚网格中 1:1 原比例高精度匹配
        card_art = np.zeros((128, 128, 3), dtype=np.uint8)
        for yy in range(128):
            card_art[yy, :, 0] = (yy * 2) % 256
        for xx in range(128):
            card_art[:, xx, 1] = (xx * 3) % 256
        cv2.circle(card_art, (56, 62), 26, (250, 90, 40), -1)
        cv2.rectangle(card_art, (30, 30), (95, 50), (40, 230, 250), -1)

        picker_2000 = np.full((h, w, 3), (242, 242, 242), dtype=np.uint8)
        # 在 1600x720 无畸变画布的右锚连结卡网格区（rx=710+320=1030..1535, ry=260..575）放置 84x84 1:1 卡面
        card_cx_c, card_cy_c = 1280, 410
        card_phy = cv2.resize(card_art, (round(84 * scale), round(84 * scale)), interpolation=cv2.INTER_AREA)
        ch_p, cw_p = card_phy.shape[:2]
        px0 = round(card_cx_c * scale) - cw_p // 2
        py0 = round(card_cy_c * scale) - ch_p // 2
        picker_2000[py0 : py0 + ch_p, px0 : px0 + cw_p] = card_phy

        hit_cc = match_connect_card_in_frame(picker_2000, card_art, BOARD_CONNECT_GRID_ROI)
        self.assertIsNotNone(hit_cc)
        assert hit_cc is not None
        self.assertGreaterEqual(hit_cc[0], 0.94)
        # 命中坐标为拉伸设计坐标，经 nav.tap 换算回物理像素应精确命中卡面中心 (1280*1.25=1600, 410*1.25=512.5)
        tap_px_x = round(hit_cc[1] * w / 1280.0)
        tap_px_y = round(hit_cc[2] * h / 720.0)
        self.assertAlmostEqual(tap_px_x, round(card_cx_c * scale), delta=4)
        self.assertAlmostEqual(tap_px_y, round(card_cy_c * scale), delta=4)

    def test_wide_three_anchor_ui_and_zero_diamond_guard(self) -> None:
        from holodreams_auto.board_optimizer import (
            BOARD_CARD_BTN_ROI,
            BOARD_HOLOMEM_GRID_ROI,
            BOARD_HOLOMEM_TABS_ROI,
            BOARD_MEMBER_NAME_ROI,
            BOARD_MODAL_TITLE_ROI,
            BOARD_POINTS_PILL_ROI,
            BOARD_PROFILE_NAME_ROI,
            BOARD_SWITCHER_FILTER_MENU_ROI,
            BOARD_SWITCHER_FILTER_PILL_ROI,
            BOARD_SWITCHER_GRID_ROI,
            BTN_BOARD_AVATAR_SWITCH,
            BTN_BOARD_CARD_ACTION,
            BTN_BOARD_CARD_CANCEL,
            BTN_BOARD_CONNECT_OK,
            BTN_BOARD_MODAL_CLOSE,
            BTN_BOARD_MODAL_RESET_OK,
            BTN_BOARD_MODAL_UNLOCK_OK,
            BTN_BOARD_PROFILE_ENTER_BOARD,
            BTN_BOARD_RESET_ALL,
            BTN_BOARD_SWITCHER_OK,
            BoardExecutor,
            _board_reset_all_point,
            _board_ui_point,
            _board_ui_roi,
            _card_quadrant_mismatch,
        )
        from holodreams_auto.nav.screens import wide_point, wide_roi
        from holodreams_auto.result_reader import OcrItem

        for w, h in ((2000, 900), (2520, 1080)):
            # 1) 右锚控件精确按 right 锚映射
            for pt16 in (BTN_BOARD_AVATAR_SWITCH, BTN_BOARD_CARD_CANCEL, BTN_BOARD_CARD_ACTION, BTN_BOARD_CONNECT_OK):
                self.assertEqual(_board_ui_point(pt16, w, h, anchor="right"), wide_point(pt16, w, h, anchor="right"))
            for roi16 in (BOARD_POINTS_PILL_ROI, BOARD_MEMBER_NAME_ROI, BOARD_CARD_BTN_ROI):
                self.assertEqual(_board_ui_roi(roi16, w, h, anchor="right"), wide_roi(roi16, w, h, anchor="right"))

            # 2) 居中锚控件（弹窗/切换器/holomem）带 ±45px 水平容差，兼容单侧挖孔 SafeArea 偏移
            for pt16 in (BTN_BOARD_MODAL_CLOSE, BTN_BOARD_MODAL_RESET_OK, BTN_BOARD_MODAL_UNLOCK_OK, BTN_BOARD_SWITCHER_OK):
                self.assertEqual(_board_ui_point(pt16, w, h, anchor="center"), wide_point(pt16, w, h, anchor="center"))
            for roi16 in (
                BOARD_MODAL_TITLE_ROI,
                BOARD_SWITCHER_GRID_ROI,
                BOARD_SWITCHER_FILTER_PILL_ROI,
                BOARD_SWITCHER_FILTER_MENU_ROI,
                BOARD_HOLOMEM_TABS_ROI,
                BOARD_HOLOMEM_GRID_ROI,
            ):
                base_r = wide_roi(roi16, w, h, anchor="center")
                tol_r = _board_ui_roi(roi16, w, h, anchor="center")
                self.assertLessEqual(tol_r[0], base_r[0] - 40.0)
                self.assertGreaterEqual(tol_r[0] + tol_r[2], base_r[0] + base_r[2] + 40.0)

            # 3) 左锚控件向右放宽覆盖左侧挖孔 +70px 缩进；「重置」优先 OCR 命中
            prof_roi = _board_ui_roi(BOARD_PROFILE_NAME_ROI, w, h, anchor="left")
            base_prof = wide_roi(BOARD_PROFILE_NAME_ROI, w, h, anchor="left")
            self.assertEqual(prof_roi[0], base_prof[0])
            self.assertGreater(prof_roi[2], base_prof[2] + 45.0)
            self.assertEqual(
                _board_ui_point(BTN_BOARD_PROFILE_ENTER_BOARD, w, h, anchor="left"),
                wide_point(BTN_BOARD_PROFILE_ENTER_BOARD, w, h, anchor="left"),
            )
            cutout_reset_it = OcrItem(round(wide_point((316 + 65, 635), w, h, anchor="left")[0]) - 20, 620, 40, 30, "重置")
            self.assertEqual(
                _board_reset_all_point([cutout_reset_it], w, h),
                (round(cutout_reset_it.x + cutout_reset_it.w / 2), round(cutout_reset_it.y + cutout_reset_it.h / 2)),
            )
            self.assertEqual(
                _board_reset_all_point([], w, h),
                wide_point(BTN_BOARD_RESET_ALL, w, h, anchor="left"),
            )

        # 4) 20:9 实机布局下 BoardExecutor 读取右锚余点/解锁数/成员名、左锚挖孔成员详情名、居中锚 holomem 5 分支标签与象限校验
        w, h = 2000, 900
        frm_2000 = np.zeros((h, w, 3), dtype=np.uint8)

        class _UiNav:
            def __init__(self, items_seq: list[list[OcrItem]]) -> None:
                self.cfg = Config()
                self.source = type("_S", (), {"size": (w, h)})()
                self.touch = None
                self._frame = frm_2000
                self.ocr = None
                self.stop = threading.Event()
                self.taps: list[tuple[tuple[int, int], str]] = []
                self._seq = list(items_seq)

            def _sleep(self, _s: float) -> None:
                pass

            def look(self, still_ok: bool = False):
                its = self._seq.pop(0) if len(self._seq) > 1 else self._seq[0]
                return None, its

            def tap(self, pt, what: str = "") -> None:
                self.taps.append((tuple(pt), what))

        # 右锚 HUD 坐标（2000x900 拉伸设计坐标）
        pts_pt = wide_point((890, 52), w, h, anchor="right")
        mem_pt = wide_point((900, 628), w, h, anchor="right")
        unl_lbl_pt = wide_point((950, 668), w, h, anchor="right")
        unl_num_pt = wide_point((1062, 668), w, h, anchor="right")
        btn_act_pt = wide_point((1093, 625), w, h, anchor="right")
        badge_pt = wide_point((860, 165), w, h, anchor="right")
        # 左锚挖孔缩进 +65px 后的成员详情名
        prof_pt = wide_point((180 + 65, 62), w, h, anchor="left")
        # 居中锚偏右 +30px（模拟左侧单侧挖孔 SafeArea 偏移）的 holomem 分支标签
        tab_all = (wide_point((262, 188), w, h, anchor="center")[0] + 30, 188)
        tab_en = (wide_point((261, 430), w, h, anchor="center")[0] + 30, 430)

        hud_items = [
            OcrItem(pts_pt[0] - 18, pts_pt[1] - 12, 36, 24, "42"),
            OcrItem(mem_pt[0] - 80, mem_pt[1] - 12, 160, 24, "Hoshimachi Suisei"),
            OcrItem(unl_lbl_pt[0] - 30, unl_lbl_pt[1] - 12, 60, 24, "解锁数"),
            OcrItem(unl_num_pt[0] - 18, unl_num_pt[1] - 12, 36, 24, "87"),
        ]
        node_card_items = [
            OcrItem(btn_act_pt[0] - 40, btn_act_pt[1] - 14, 80, 28, "前往重置"),
            OcrItem(badge_pt[0] - 40, badge_pt[1] - 14, 80, 28, "领队效果"),
        ]
        ex_ui = BoardExecutor(_UiNav([hud_items]))  # type: ignore[arg-type]
        self.assertEqual(ex_ui._current_remaining_points(hud_items), 42)
        self.assertEqual(ex_ui._current_board_member(hud_items), "Hoshimachi Suisei")
        self.assertEqual(ex_ui._current_unlocked_count(hud_items), 87)
        self.assertTrue(ex_ui._has_node_card(node_card_items))
        self.assertEqual(
            ex_ui._classify_card_button_state(node_card_items, card_btn_roi=ex_ui._ui_roi(BOARD_CARD_BTN_ROI, anchor="right")),
            "unlocked",
        )
        self.assertEqual(_card_quadrant_mismatch(0, -5, node_card_items, frame_size=(w, h)), "")
        self.assertNotEqual(_card_quadrant_mismatch(5, 0, node_card_items, frame_size=(w, h)), "")

        prof_items = [
            OcrItem(prof_pt[0] - 60, prof_pt[1] - 12, 120, 24, "Usada Pekora"),
            OcrItem(190, 355, 130, 30, "Holo成员面板"),
        ]
        self.assertTrue(ex_ui._is_on_member_profile(prof_items))
        self.assertEqual(ex_ui._current_profile_member(prof_items), "Usada Pekora")

        hm_items = [
            OcrItem(tab_all[0] - 25, tab_all[1] - 12, 50, 24, "全部"),
            OcrItem(tab_en[0] - 45, tab_en[1] - 12, 90, 24, "hololive ID"),
        ]
        self.assertTrue(ex_ui._is_on_holomem_list(hm_items))

        # 5) 0 钻石红线：宽屏 2000x900 任意位置出现红/蓝钻石关键词必须全屏拦截并点居中锚关闭按钮，绝不点确认！
        card_items = [
            OcrItem(btn_act_pt[0] - 40, btn_act_pt[1] - 14, 80, 28, "前往重置"),
            OcrItem(wide_point((850, 625), w, h, anchor="right")[0] - 25, 611, 50, 28, "算了"),
        ]
        danger_modal_items = [
            OcrItem(40, 660, 120, 28, "消耗红色钻石 50"),
            OcrItem(620, 575, 40, 28, "重置"),
        ]
        nav_danger = _UiNav([card_items, danger_modal_items, []])
        ex_danger = BoardExecutor(nav_danger, dry_run=False)  # type: ignore[arg-type]
        ex_danger._tap_cell_and_inspect = lambda _c, _r, _lbl, allow_zoom=False: card_items  # type: ignore[method-assign]
        self.assertFalse(ex_danger._execute_reset_node(1, 0))
        self.assertTrue(ex_danger._has_danger_diamond(danger_modal_items))
        # 必须点击居中锚的关闭弹窗按钮，绝不可点击「重置」确认
        expected_close = wide_point(BTN_BOARD_MODAL_CLOSE, w, h, anchor="center")
        self.assertIn((expected_close, "安全关闭重置弹窗"), nav_danger.taps)
        self.assertFalse(any("确认重置" in lbl for _, lbl in nav_danger.taps))

    def test_wide_20_9_ap_s_dots_rank_filter_category_lb_pill_and_result_fallback(self) -> None:
        """20:9 (1600x720) 补 AP/S 全面适配 + 分类切全部 + 礼物 ×6 防误读 + 结算遮挡防卡死回归测试。"""
        from holodreams_auto.config import Config
        from holodreams_auto.nav.navigator import BTN_SONG_FILTER, GameNavigator
        from holodreams_auto.nav.screens import (
            SONG_FILTER_CHIPS,
            SONG_RANK_ROI,
            Screen,
            classify,
            song_select_dot_statuses,
            song_select_filter_chip_on,
            song_select_filter_drawer_open,
            song_select_filter_vinyl_tab_active,
            song_select_high_score,
            song_select_rank,
            song_select_selected_title,
            song_select_white_card_x_span,
            wide_point,
            wide_roi,
            wide_x_scale,
        )
        from holodreams_auto.result_reader import OcrItem

        fw, fh = 1600, 720
        sx = wide_x_scale(fw, fh)  # 0.8

        # 1) 白卡左边缘锚定 + 4 个 AP/FC/空点精确标定（242.2, 263.5, 284.9, 306.2）
        frame = np.full((fh, fw, 3), 35, dtype=np.uint8)
        # 白色选中大卡片：设计 x0=218.4, x1=600.0 -> 像素 [273, 750)
        x0_px = round(218.4 * fw / 1280.0)
        x1_px = round(600.0 * fw / 1280.0)
        frame[315:448, x0_px:x1_px] = (250, 250, 250)

        span = song_select_white_card_x_span(frame)
        self.assertIsNotNone(span)
        assert span is not None
        self.assertAlmostEqual(span[0], 218.4, delta=0.5)
        self.assertAlmostEqual(span[1], 600.0, delta=0.5)

        def _paint_dot(idx: int, mode: str) -> None:
            cx_d = span[0] + (29.75 + idx * 26.67) * sx
            cy_d = 430.5
            cx_p = round(cx_d * fw / 1280.0)
            cy_p = round(cy_d)
            for dy in range(-6, 7):
                for dx in range(-6, 7):
                    if dx * dx + dy * dy <= 36:
                        if mode == "ap":
                            # 彩虹渐变（青蓝占 >=40% + 黄 + 粉紫多 hue 分布）
                            if dy <= 0:
                                bgr = (255, 220, 40)   # 青蓝 H~95
                            elif dy <= 2:
                                bgr = (40, 230, 250)   # 黄 H~27
                            else:
                                bgr = (220, 60, 240)   # 粉紫 H~152
                        elif mode == "fc":
                            bgr = (210, 60, 245)       # 粉紫 H~155
                        else:
                            bgr = (190, 190, 190)      # 低饱和灰
                        frame[cy_p + dy, cx_p + dx] = bgr

        _paint_dot(0, "ap")
        _paint_dot(1, "none")
        _paint_dot(2, "fc")
        _paint_dot(3, "ap")
        dots = song_select_dot_statuses(frame)
        self.assertEqual(dots, {"easy": "ap", "normal": "none", "hard": "fc", "expert": "ap"})

        # 2) 右侧右锚 Rank S 与最高得分（03189545 位于 x=827..959）及白卡左端误识 "F" 清理
        rk_x, rk_y, rk_w, rk_h = wide_roi(SONG_RANK_ROI, fw, fh, anchor="right")
        rx0 = round(rk_x * fw / 1280.0)
        rx1 = round((rk_x + rk_w) * fw / 1280.0)
        ry0 = round(rk_y)
        ry1 = round(rk_y + rk_h)
        rh = ry1 - ry0
        # 顶黄 + 中粉 + 底青 + 居中白色 S 字笔划
        frame[ry0 : ry0 + rh // 3, rx0:rx1] = (40, 230, 250)
        frame[ry0 + rh // 3 : ry0 + 2 * rh // 3, rx0:rx1] = (210, 60, 245)
        frame[ry0 + 2 * rh // 3 : ry1, rx0:rx1] = (250, 210, 40)
        frame[ry0 + 8 : ry1 - 8, rx0 + (rx1 - rx0) // 3 : rx0 + 2 * (rx1 - rx0) // 3] = (255, 255, 255)

        song_items = [
            OcrItem(224.0, 330.0, 18.0, 26.0, "F"),
            OcrItem(255.0, 330.0, 220.0, 28.0, "BIBBIDIBA"),
            OcrItem(827.0, 452.0, 132.0, 26.0, "03189545"),
        ]
        self.assertEqual(song_select_selected_title(song_items, frame=frame), "BIBBIDIBA")
        self.assertEqual(song_select_high_score(song_items, frame=frame), 3189545)
        self.assertEqual(song_select_high_score(song_items), 3189545)
        self.assertEqual(song_select_rank(frame, song_items), "S")

        # 3) 20:9 右锚筛选抽屉检测与芯片点击（精确命中漏斗 x=976，避开 MV 区第二个「全部」）
        drawer_frame = np.full((fh, fw, 3), 240, dtype=np.uint8)
        lb_roi = wide_roi((830, 618, 160, 6), fw, fh, anchor="right")
        drawer_frame[
            round(lb_roi[1]) : round(lb_roi[1] + lb_roi[3]),
            round(lb_roi[0] * fw / 1280.0) : round((lb_roi[0] + lb_roi[2]) * fw / 1280.0),
        ] = (230, 120, 30)  # 蓝条高亮
        all_cx, all_cy = SONG_FILTER_CHIPS["all"]
        all_chip_roi = wide_roi((all_cx - 62, all_cy - 8, 16, 17), fw, fh, anchor="right")
        drawer_frame[
            round(all_chip_roi[1]) : round(all_chip_roi[1] + all_chip_roi[3]),
            round(all_chip_roi[0] * fw / 1280.0) : round((all_chip_roi[0] + all_chip_roi[2]) * fw / 1280.0),
        ] = (230, 120, 30)  # 「全部」亮蓝

        self.assertTrue(song_select_filter_vinyl_tab_active(drawer_frame))
        self.assertTrue(song_select_filter_chip_on(drawer_frame, "all"))
        self.assertFalse(song_select_filter_chip_on(drawer_frame, "not_ap"))

        drawer_items = [
            OcrItem(920.0, 52.0, 60.0, 28.0, "筛选"),
            OcrItem(940.0, 248.0, 90.0, 26.0, "通关状态"),
            OcrItem(965.0, 295.0, 50.0, 24.0, "全部"),       # 通关状态区的「全部」
            OcrItem(965.0, 540.0, 50.0, 24.0, "全部"),       # 下方 MV 区的第二个「全部」（绝不可误点）
            OcrItem(965.0, 428.0, 90.0, 24.0, "未达成AP"),
            OcrItem(1120.0, 428.0, 100.0, 24.0, "未获得S评分"),
            OcrItem(1224.0, 42.0, 28.0, 28.0, "×"),
        ]
        self.assertTrue(song_select_filter_drawer_open(drawer_items))

        class _StubSrc:
            size = (fw, fh)

            def __init__(self, f: np.ndarray) -> None:
                self._f = f

            def grab(self):
                return self._f, 1.0

        class _StubTouch:
            def down(self, f, x, y):
                pass

            def move(self, f, x, y):
                pass

            def up(self, f):
                pass

            def flush(self):
                pass

            def release_all(self):
                pass

        nav_f = GameNavigator(Config(), _StubSrc(drawer_frame), _StubTouch(), ocr=None)  # type: ignore[arg-type]
        taps_f: list[tuple[tuple[int, int], str]] = []
        nav_f.tap = lambda pt, label="": taps_f.append((pt, label))  # type: ignore[method-assign]
        nav_f._sleep = lambda _s: None  # type: ignore[method-assign]
        look_seq = iter([(Screen.UNKNOWN, drawer_items), (Screen.SONG_SELECT, [])])
        nav_f.look = lambda: next(look_seq, (Screen.SONG_SELECT, []))  # type: ignore[method-assign]
        nav_f._frame = drawer_frame

        self.assertTrue(nav_f.apply_song_clear_filter(require_ap=True, require_s=True))
        self.assertEqual(taps_f[0][0], wide_point(BTN_SONG_FILTER, fw, fh, anchor="right"))
        self.assertEqual(taps_f[0][0], (976, 52))
        # 取消全选点的是通关状态区 y~307 的「全部」，而非 MV 区 y=552 的「全部」
        all_taps = [pt for pt, lbl in taps_f if "取消通关状态全选" in lbl]
        self.assertEqual(len(all_taps), 1)
        self.assertLess(all_taps[0][1], 480)

        # 4) ensure_song_category_all：宽屏左下角从「喜爱」->「课题曲」->「全部」自动切换
        nav_cat = GameNavigator(Config(), _StubSrc(frame), _StubTouch(), ocr=None)  # type: ignore[arg-type]
        cat_taps: list[tuple[tuple[int, int], str]] = []
        nav_cat.tap = lambda pt, label="": cat_taps.append((pt, label))  # type: ignore[method-assign]
        nav_cat._sleep = lambda _s: None  # type: ignore[method-assign]
        nav_cat._items = [OcrItem(110.0, 608.0, 52.0, 26.0, "喜爱"), OcrItem(115.0, 642.0, 40.0, 22.0, "12")]
        cat_looks = iter([
            (Screen.SONG_SELECT, [OcrItem(110.0, 608.0, 60.0, 26.0, "课题曲"), OcrItem(115.0, 642.0, 40.0, 22.0, "8")]),
            (Screen.SONG_SELECT, [OcrItem(110.0, 608.0, 52.0, 26.0, "全部"), OcrItem(115.0, 642.0, 48.0, 22.0, "237")]),
        ])
        nav_cat.look = lambda: next(cat_looks)  # type: ignore[method-assign]
        final_items = nav_cat.ensure_song_category_all()
        self.assertEqual(len(cat_taps), 2)
        self.assertTrue(any(it.text == "全部" for it in final_items))

        # 5) _parse_lb_pill_text 绝不把礼物倍率误读为体力消耗
        self.assertIsNone(GameNavigator._parse_lb_pill_text("品×6"))
        self.assertIsNone(GameNavigator._parse_lb_pill_text("|×17"))
        self.assertIsNone(GameNavigator._parse_lb_pill_text("/×5"))
        self.assertEqual(GameNavigator._parse_lb_pill_text("×3 | 🎁×17"), 3)
        self.assertEqual(GameNavigator._parse_lb_pill_text("×1/品×6"), 1)
        self.assertEqual(GameNavigator._parse_lb_pill_text("×0"), 0)

        # 6) 结算页左上角被遮挡时仍能识别并快速离开，不干等 90 秒
        occluded_exp = [
            OcrItem(420.0, 220.0, 120.0, 28.0, "获得EXP"),
            OcrItem(420.0, 260.0, 140.0, 28.0, "乐曲长度加成"),
            OcrItem(1080.0, 636.0, 120.0, 36.0, "下一步"),
        ]
        self.assertEqual(classify(occluded_exp), Screen.RESULT_EXP_NEXT)
        occluded_reward = [
            OcrItem(420.0, 220.0, 120.0, 28.0, "课程Pt"),
            OcrItem(1080.0, 636.0, 120.0, 36.0, "下一步"),
        ]
        self.assertEqual(classify(occluded_reward), Screen.RESULT_REWARD)

        nav_res = GameNavigator(Config(), _StubSrc(frame), _StubTouch(), ocr=None)  # type: ignore[arg-type]
        res_taps: list[tuple[tuple[int, int], str]] = []
        nav_res.tap = lambda pt, label="": res_taps.append((pt, label))  # type: ignore[method-assign]
        nav_res._sleep = lambda _s: None  # type: ignore[method-assign]
        res_seq = iter([
            (Screen.UNKNOWN, [OcrItem(1080.0, 636.0, 120.0, 36.0, "下一步")]),
            (Screen.SONG_SELECT, [OcrItem(100.0, 30.0, 120.0, 30.0, "乐曲选择")]),
        ])
        nav_res.look = lambda: next(res_seq)  # type: ignore[method-assign]
        nav_res._is_active_gameplay = lambda _its: False  # type: ignore[method-assign]
        self.assertEqual(nav_res.leave_result(timeout_s=5.0), Screen.SONG_SELECT)
        self.assertTrue(any("下一步（结算兜底）" in lbl for _, lbl in res_taps))

    def test_v71_bad_misread_guard_ap_s_chinese_alias_category_debounce_and_wide_title_trim(self) -> None:
        """v7.1 精修回归：COMBO==PERFECT 防 BAD=5 误读、补 AP/S 中文别名、分类首读未识别防抖与宽屏曲名去音浪尾噪。"""
        from holodreams_auto.config import Config, DIFFICULTIES, parse_ap_s_difficulties
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen, song_select_selected_title
        from holodreams_auto.result_reader import OcrItem, parse_totals

        # 1) parse_totals 物理防误读：PERFECT=330, COMBO=330, GREAT=0, GOOD=0, MISS=0, BAD=5 -> BAD 修正为 0 且判 AP
        ap_misread_items = [
            OcrItem(700.0, 210.0, 120.0, 26.0, "PERFECT"),
            OcrItem(880.0, 210.0, 60.0, 26.0, "330"),
            OcrItem(700.0, 245.0, 120.0, 26.0, "GREAT"),
            OcrItem(880.0, 245.0, 40.0, 26.0, "0"),
            OcrItem(700.0, 280.0, 120.0, 26.0, "GOOD"),
            OcrItem(880.0, 280.0, 40.0, 26.0, "0"),
            OcrItem(700.0, 315.0, 120.0, 26.0, "BAD"),
            OcrItem(880.0, 315.0, 40.0, 26.0, "5"),
            OcrItem(700.0, 350.0, 120.0, 26.0, "MISS"),
            OcrItem(880.0, 350.0, 40.0, 26.0, "0"),
            OcrItem(140.0, 460.0, 120.0, 26.0, "MAX COMBO"),
            OcrItem(320.0, 460.0, 60.0, 26.0, "330"),
        ]
        res_fixed = parse_totals(ap_misread_items)
        self.assertEqual(res_fixed.counts.get("bad"), 0)
        self.assertTrue(res_fixed.is_all_perfect)

        # 负向校验：真实断连（COMBO=200 != PERFECT=330）时保留 BAD=5
        broken_combo_items = [
            *ap_misread_items[:-1],
            OcrItem(320.0, 460.0, 60.0, 26.0, "200"),
        ]
        res_broken = parse_totals(broken_combo_items)
        self.assertEqual(res_broken.counts.get("bad"), 5)
        self.assertFalse(res_broken.is_all_perfect)

        # 2) parse_ap_s_difficulties 兼容中文别名 "全部" / "全难度"
        self.assertEqual(parse_ap_s_difficulties("全部"), DIFFICULTIES)
        self.assertEqual(parse_ap_s_difficulties("全难度"), DIFFICULTIES)
        self.assertEqual(parse_ap_s_difficulties("expert,全部"), DIFFICULTIES)
        self.assertEqual(parse_ap_s_difficulties("all"), DIFFICULTIES)

        # 3) ensure_song_category_all 首读未识别防抖：先等 0.55s 重 look() 见「全部」直接返回，0 点击不切偏
        fw, fh = 1600, 720
        frame = np.full((fh, fw, 3), 35, dtype=np.uint8)
        x0_px = round(218.4 * fw / 1280.0)
        x1_px = round(600.0 * fw / 1280.0)
        frame[315:448, x0_px:x1_px] = (250, 250, 250)

        class _StubSrc:
            size = (fw, fh)

            def grab(self):
                return frame, 1.0

        class _StubTouch:
            def down(self, f, x, y):
                pass

            def move(self, f, x, y):
                pass

            def up(self, f):
                pass

            def flush(self):
                pass

            def release_all(self):
                pass

        nav_db = GameNavigator(Config(), _StubSrc(), _StubTouch(), ocr=None)  # type: ignore[arg-type]
        db_taps: list[tuple[tuple[int, int], str]] = []
        db_sleeps: list[float] = []
        nav_db.tap = lambda pt, label="": db_taps.append((pt, label))  # type: ignore[method-assign]
        nav_db._sleep = lambda s: db_sleeps.append(float(s))  # type: ignore[method-assign]
        nav_db._items = []  # 结算回选曲页动画未稳，左下角尚未出字
        nav_db.look = lambda: (Screen.SONG_SELECT, [OcrItem(110.0, 608.0, 52.0, 26.0, "全部")])  # type: ignore[method-assign]
        out_items = nav_db.ensure_song_category_all()
        self.assertEqual(db_taps, [], "防抖重读已见「全部」时绝不可误点切换分类")
        self.assertEqual(db_sleeps, [0.55])
        self.assertTrue(any(it.text == "全部" for it in out_items))

        # 4) 宽屏白卡右缘收紧至 72*sx，过滤右侧音浪动画尾噪（11|01 / ||）且保留完整曲名
        noisy_title_items = [
            OcrItem(224.0, 330.0, 18.0, 26.0, "F"),
            OcrItem(255.0, 330.0, 230.0, 28.0, "Color Rise Harmony"),
            OcrItem(552.0, 330.0, 38.0, 26.0, "11|01"),
            OcrItem(582.0, 330.0, 14.0, 26.0, "||"),
        ]
        self.assertEqual(song_select_selected_title(noisy_title_items, frame=frame), "Color Rise Harmony")

    def test_v81_wide_20_9_multi_lb_recover_daily_and_minigames_with_16_9_identity(self) -> None:
        """v8.1 20:9 (1600x720) 全链路宽屏回归：共同演出火焰钮/胶囊、道具回体右锚抽屉、一键日常与电玩城地图（含 16:9 恒等）。"""
        from holodreams_auto.config import Config
        from holodreams_auto.minigames import (
            BTN_HOME_MAP,
            BTN_MAP_FLOOR_LOBBY,
            BTN_MAP_FLOOR_PLAY,
            BTN_MAP_PIN_ARCADE_LEVER,
            BTN_MAP_PIN_HIGH_LOW,
            BTN_MAP_ZOOM_MIN,
            _map_fixed_pin_candidates,
            _map_floor_btn,
            _map_home_btn,
            _map_zoom_min_btn,
        )
        from holodreams_auto.nav.daily import (
            BTN_EVENT_GO,
            BTN_EVENT_MISSION,
            BTN_HOME_MENU,
            BTN_PASS_MISSIONS,
            HOME_ENTRIES,
            PASS_MISSIONS_ROI,
            DailyMixin,
            free_buys,
            gem_balance,
            pass_banners,
        )
        from holodreams_auto.nav.navigator import BTN_LB_RECOVER_OK, GameNavigator
        from holodreams_auto.nav.screens import (
            Screen,
            detect_lb_slider_all_buttons,
            detect_multi_lb_flame_button,
            lb_bar_held,
            lb_item_owned,
            lb_preview,
            wide_point,
            wide_x,
        )
        from holodreams_auto.result_reader import OcrItem

        fw20, fh20 = 1600, 720
        fw16, fh16 = 1280, 720
        frame20 = np.full((fh20, fw20, 3), 25, dtype=np.uint8)
        frame16 = np.full((fh16, fw16, 3), 25, dtype=np.uint8)

        # 1) 共同演出橙红火焰钮视觉检测 + 上方充能胶囊读取
        multi_frm = frame20.copy()
        flame_cx_d, flame_cy_d = 576, 654  # 20:9 实测居中附近位置
        fx_px = round(flame_cx_d * fw20 / 1280.0)
        fy_px = round(flame_cy_d * fh20 / 720.0)
        cv2.circle(multi_frm, (fx_px, fy_px), 20, (40, 120, 235), -1)  # BGR: R=235, G=120, B=40
        det_flame = detect_multi_lb_flame_button(multi_frm)
        self.assertIsNotNone(det_flame)
        assert det_flame is not None
        self.assertLessEqual(abs(det_flame[0] - flame_cx_d), 3)
        self.assertLessEqual(abs(det_flame[1] - flame_cy_d), 3)
        self.assertIsNone(detect_multi_lb_flame_button(frame20))

        class _StubSrc:
            def __init__(self, f: np.ndarray) -> None:
                self._f = f
                self.size = (int(f.shape[1]), int(f.shape[0]))

            def grab(self):
                return self._f, 1.0

        class _StubTouch:
            def down(self, f, x, y):
                pass

            def move(self, f, x, y):
                pass

            def up(self, f):
                pass

            def flush(self):
                pass

            def release_all(self):
                pass

        nav_m = GameNavigator(Config(), _StubSrc(multi_frm), _StubTouch(), ocr=None)  # type: ignore[arg-type]
        nav_m.last_screen = Screen.MULTI_DIFFICULTY
        nav_m._frame = multi_frm
        nav_m._items = [OcrItem(flame_cx_d - 32.0, flame_cy_d - 60.0, 56.0, 22.0, "×3 | 🎁×17")]
        val_m, _ = nav_m._displayed_lb_cost()
        self.assertEqual(val_m, 3)

        # 2) 道具回体右锚抽屉：LB_BAR / LB_ITEM_COUNT / LB_PREVIEW 与 4 颗青色圆按钮视觉定位
        recover_frm = frame20.copy()
        for cx16 in (779, 847, 1127, 1195):
            cx_d = wide_x(cx16, fw20, fh20, anchor="right")
            cv2.circle(recover_frm, (round(cx_d * fw20 / 1280.0), 462), 16, (235, 195, 45), -1)
        all_btns = detect_lb_slider_all_buttons(recover_frm)
        self.assertIsNotNone(all_btns)
        assert all_btns is not None
        self.assertEqual(len(all_btns), 4)
        self.assertLess(all_btns[0][0], all_btns[1][0])
        self.assertLess(all_btns[1][0], all_btns[2][0])
        self.assertLess(all_btns[2][0], all_btns[3][0])

        recover_items_20 = [
            OcrItem(1080.0, 34.0, 68.0, 26.0, "5/10"),
            OcrItem(920.0, 326.0, 60.0, 24.0, "590/1"),
            OcrItem(900.0, 560.0, 96.0, 26.0, "5 > 10"),
        ]
        self.assertEqual(lb_bar_held(recover_items_20, frame=frame20), 5)
        self.assertEqual(lb_item_owned(recover_items_20, frame=frame20), 590)
        self.assertEqual(lb_preview(recover_items_20, frame=frame20), (5, 10))
        self.assertEqual(wide_point(BTN_LB_RECOVER_OK, fw16, fh16, anchor="right"), BTN_LB_RECOVER_OK)

        # 3) daily.py：主页顶栏右锚、商店 GEM_ROI 红钻 996/蓝钻 1155、任务通行证 x=308 TAB_ROI & x=481 任务页签、活动 GO/任务 + 16:9 恒等
        class _DummyDaily(DailyMixin):
            def __init__(self, f: np.ndarray) -> None:
                self._frame = f
                self.source = _StubSrc(f)

        d20 = _DummyDaily(frame20)
        d16 = _DummyDaily(frame16)
        self.assertAlmostEqual(d20._wp(HOME_ENTRIES["活动"], "right")[0], 854, delta=6)
        self.assertAlmostEqual(d20._wp(HOME_ENTRIES["任务"], "right")[0], 1039, delta=2)
        self.assertAlmostEqual(d20._wp(BTN_HOME_MENU, "right")[0], 1229, delta=2)
        self.assertAlmostEqual(d20._wp(BTN_EVENT_GO, "right")[0], 1148, delta=4)
        self.assertAlmostEqual(d20._wp(BTN_EVENT_MISSION, "right")[0], 1229, delta=2)
        self.assertEqual(d16._wp(HOME_ENTRIES["任务"], "right"), HOME_ENTRIES["任务"])

        gem_items_20 = [OcrItem(980.0, 22.0, 64.0, 24.0, "12,345"), OcrItem(1135.0, 22.0, 64.0, 24.0, "6,789")]
        self.assertEqual(gem_balance(gem_items_20, frame=frame20), 12345)
        free_items_20 = [OcrItem(420.0, 360.0, 60.0, 24.0, "免费"), OcrItem(420.0, 405.0, 60.0, 24.0, "购买")]
        self.assertEqual(free_buys(free_items_20, frame=frame20), [(450, 417)])

        pm_roi_20, pm_pt_20 = d20._pass_missions_roi_and_pt()
        self.assertTrue(pm_roi_20[0] <= 481.3 <= pm_roi_20[0] + pm_roi_20[2])
        self.assertEqual(pm_pt_20, (481, 160))
        self.assertEqual(d16._pass_missions_roi_and_pt(), (PASS_MISSIONS_ROI, BTN_PASS_MISSIONS))

        pass_items_20 = [OcrItem(290.0, 260.0, 80.0, 22.0, "2026/12/31")]
        self.assertEqual(len(pass_banners(pass_items_20, frame=frame20)), 1)

        # 4) minigames.py：20:9 地图缩放 1080、大厅/游玩区域与 +24px 挖孔点位映射 + 16:9 恒等
        self.assertEqual(_map_home_btn(fw20, fh20), (162, 118))
        self.assertEqual(_map_home_btn(fw16, fh16), BTN_HOME_MAP)
        self.assertEqual(_map_zoom_min_btn(fw20, fh20), (1080, 666))
        self.assertEqual(_map_zoom_min_btn(fw16, fh16), BTN_MAP_ZOOM_MIN)
        self.assertEqual(_map_floor_btn(True, fw20, fh20), (225, 662))
        self.assertEqual(_map_floor_btn(False, fw20, fh20), (319, 662))
        self.assertEqual(_map_floor_btn(True, fw16, fh16), BTN_MAP_FLOOR_LOBBY)
        self.assertEqual(_map_floor_btn(False, fw16, fh16), BTN_MAP_FLOOR_PLAY)

        lever_20 = _map_fixed_pin_candidates(BTN_MAP_PIN_ARCADE_LEVER, fw20, fh20)
        hl_20 = _map_fixed_pin_candidates(BTN_MAP_PIN_HIGH_LOW, fw20, fh20)
        self.assertEqual(lever_20, [(688, 204), (664, 204), (640, 204)])
        self.assertEqual(hl_20, [(851, 253), (827, 253), (803, 253)])
        self.assertEqual(_map_fixed_pin_candidates(BTN_MAP_PIN_ARCADE_LEVER, fw16, fh16), [BTN_MAP_PIN_ARCADE_LEVER])


if __name__ == "__main__":
    unittest.main()
