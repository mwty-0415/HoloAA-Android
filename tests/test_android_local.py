"""里程碑 M0 单元测试：独立 Android APK 本机桥接层、核心解耦、热更打包与移动端纯净依赖门禁。"""

from __future__ import annotations

import array
import hashlib
import json
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from holodreams_auto.board_optimizer import BOARD_POINTS_DIGIT_ROI, BoardExecutor
from holodreams_auto.config import Config, TouchParams, VisionPlayParams
from holodreams_auto.context import (
    SetupError,
    game_restarter,
    launch_game,
    make_navigator,
    open_device,
    open_ocr,
)
from holodreams_auto.device.android_local import (
    ANDROID_TOUCH_OP_DOWN,
    ANDROID_TOUCH_OP_MOVE,
    ANDROID_TOUCH_OP_UP,
    AndroidLocalOcr,
    AndroidLocalSource,
    AndroidLocalTouch,
    decode_touch_batch,
    encode_touch_batch,
    get_android_local_host,
    open_android_local_device,
    open_android_local_ocr,
    register_android_local_host,
    unregister_android_local_host,
)
from holodreams_auto.device.base import FrameSource, TouchBackend
from holodreams_auto.geometry import Geometry
from holodreams_auto.nav.ocr import OcrEngine
from holodreams_auto.player.chart import BpmPoint, Chart, SlideNote, SlidePoint, SpeedPoint, TapNote, TouchChartPlan
from holodreams_auto.player.chart_player import ChartPlayer
from holodreams_auto.player.vision import _LaneAnalysis
from tools.build_core_bundle import (
    BLOCKED_DESKTOP_MODULES,
    BUNDLE_NAME,
    EXCLUDED_FILENAMES,
    MAX_BUNDLE_BYTES,
    MOBILE_CORE_MODULES,
    build_core_bundle,
    verify_mobile_core_imports,
)


class _FakeKotlinHost:
    """模拟独立 Android APK（Kotlin / Chaquopy）宿主实现。"""

    def __init__(
        self,
        *,
        width: int = 1600,
        height: int = 720,
        use_batch: bool = True,
        with_ocr: bool = True,
        with_rec_only: bool = True,
    ) -> None:
        self.width = width
        self.height = height
        self.use_batch = use_batch
        self._frame_provider = None
        self.batches: list[bytes] = []
        self.raw_ops: list[tuple] = []
        self.ocr_calls: list[tuple[int, int, tuple[int, int, int, int] | None]] = []
        self.ocr_response: object = []
        self.rec_only_calls: int = 0
        self.rec_only_text: str = "7"
        self.lifecycle_calls: list[tuple[str, str]] = []
        self.running_state: bool = True
        self.front_state: bool = True
        self.start_return: bool = True

        if not use_batch:
            # 动态移除批发射方法，迫使 AndroidLocalTouch 走逐条回退通道
            self.touch_flush_batch = None  # type: ignore[assignment]
        if not with_ocr:
            self.ocr_read = None  # type: ignore[assignment]
        if not with_rec_only:
            self.ocr_rec_only = None  # type: ignore[assignment]

    def get_frame_size(self) -> tuple[int, int]:
        return (self.width, self.height)

    def grab_frame(self):
        if callable(self._frame_provider):
            return self._frame_provider()
        rgba = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        rgba[:, :, 0] = 10
        rgba[:, :, 1] = 20
        rgba[:, :, 2] = 30
        rgba[:, :, 3] = 255
        return (rgba.tobytes(), self.width, self.height, "RGBA", time.perf_counter())

    def touch_flush_batch(self, payload: bytes) -> None:
        self.batches.append(bytes(payload))

    def touch_down(self, finger: int, x: int, y: int) -> None:
        self.raw_ops.append(("down", finger, x, y))

    def touch_move(self, finger: int, x: int, y: int) -> None:
        self.raw_ops.append(("move", finger, x, y))

    def touch_up(self, finger: int) -> None:
        self.raw_ops.append(("up", finger))

    def touch_flush(self) -> None:
        self.raw_ops.append(("flush",))

    def ocr_read(self, bgr_bytes: bytes, w: int, h: int, roi_px):
        assert len(bgr_bytes) == w * h * 3
        self.ocr_calls.append((w, h, roi_px))
        return self.ocr_response

    def ocr_rec_only(self, bgr_bytes: bytes, w: int, h: int) -> str:
        assert len(bgr_bytes) == w * h * 3
        self.rec_only_calls += 1
        return self.rec_only_text

    def app_running(self, package: str) -> bool:
        self.lifecycle_calls.append(("app_running", package))
        return self.running_state

    def app_in_front(self, package: str) -> bool:
        self.lifecycle_calls.append(("app_in_front", package))
        return self.front_state

    def start_app(self, package: str) -> bool:
        self.lifecycle_calls.append(("start_app", package))
        return self.start_return

    def stop_app(self, package: str) -> bool:
        self.lifecycle_calls.append(("stop_app", package))
        return True


class TestAndroidLocalMilestoneM0(unittest.TestCase):
    def setUp(self) -> None:
        unregister_android_local_host()

    def tearDown(self) -> None:
        unregister_android_local_host()

    # 1. 移动端纯净依赖导入门禁
    def test_mobile_core_pure_imports_block_all_desktop_and_heavy_deps(self) -> None:
        imported = verify_mobile_core_imports()
        for mod in MOBILE_CORE_MODULES:
            self.assertIn(mod, imported)
        # 关键 PC/重型依赖均在屏蔽清单内
        for dep in (
            "maa",
            "rapidocr_onnxruntime",
            "av",
            "customtkinter",
            "pywebview",
            "PIL",
            "ddddocr",
            "numba",
            "mss",
            "pydirectinput",
            "pygetwindow",
            "win32api",
            "win32gui",
            "win32con",
            "winsound",
        ):
            self.assertIn(dep, BLOCKED_DESKTOP_MODULES)

    # 2. AndroidLocalSource：RGBA/RGB/BGR 解码、时间戳与非法帧拦截
    def test_android_local_source_formats_timestamps_and_validation(self) -> None:
        host = _FakeKotlinHost(width=4, height=3)
        src = AndroidLocalSource(host)
        self.assertIsInstance(src, FrameSource)
        self.assertEqual(src.size, (4, 3))

        # (a) RGBA bytes -> BGR (R=10, G=20, B=30 -> BGR=(30, 20, 10))
        rgba = np.zeros((3, 4, 4), dtype=np.uint8)
        rgba[:, :] = (10, 20, 30, 255)
        host._frame_provider = lambda: (rgba.tobytes(), 4, 3, "RGBA", 123.456)
        bgr, ts = src.grab()
        self.assertEqual(bgr.shape, (3, 4, 3))
        self.assertEqual(bgr.dtype, np.uint8)
        self.assertTrue(bgr.flags["C_CONTIGUOUS"])
        self.assertEqual(tuple(int(v) for v in bgr[0, 0]), (30, 20, 10))
        self.assertAlmostEqual(ts, 123.456, places=6)

        # (b) RGB memoryview + ts <= 0 自动取 perf_counter()
        rgb = np.zeros((3, 4, 3), dtype=np.uint8)
        rgb[:, :] = (111, 222, 55)
        t_before = time.perf_counter()
        host._frame_provider = lambda: (memoryview(bytearray(rgb.tobytes())), 4, 3, "RGB", 0.0)
        bgr_rgb, ts_auto = src.grab()
        t_after = time.perf_counter()
        self.assertEqual(tuple(int(v) for v in bgr_rgb[1, 2]), (55, 222, 111))
        self.assertGreaterEqual(ts_auto, t_before - 1e-3)
        self.assertLessEqual(ts_auto, t_after + 1e-3)

        # (c) BGR ndarray 5 元组与 2 元组
        bgr_in = np.full((3, 4, 3), (7, 8, 9), dtype=np.uint8)
        host._frame_provider = lambda: (bgr_in, 4, 3, "BGR", 9.5)
        bgr5, ts5 = src.grab()
        self.assertEqual(tuple(int(v) for v in bgr5[0, 0]), (7, 8, 9))
        self.assertEqual(ts5, 9.5)

        host._frame_provider = lambda: (bgr_in, -1.0)
        bgr2, ts2 = src.grab()
        self.assertEqual(bgr2.shape, (3, 4, 3))
        self.assertGreater(ts2, 0.0)

        # (d) 非法帧 / 非法尺寸必抛 RuntimeError
        host._frame_provider = lambda: (b"", 4, 3, "RGBA", 1.0)
        with self.assertRaises(RuntimeError):
            src.grab()

        host._frame_provider = lambda: (rgba.tobytes(), 4, 3, "YUV", 1.0)
        with self.assertRaises(RuntimeError):
            src.grab()

        host._frame_provider = lambda: (np.zeros((3, 4), dtype=np.uint8), 1.0)
        with self.assertRaises(RuntimeError):
            src.grab()

        host.width = 0
        with self.assertRaises(RuntimeError):
            _ = src.size

    # 3. AndroidLocalTouch：二进制 6 字节批协议、回退通道、重复 down 防御、钳制、finger=9、release_all 与白名单
    def test_android_local_touch_batch_fallback_guards_and_board_whitelist(self) -> None:
        # 编码/解码往返验证
        sample_events = [
            (ANDROID_TOUCH_OP_DOWN, 0, 100, 200),
            (ANDROID_TOUCH_OP_DOWN, 1, 1599, 719),
            (ANDROID_TOUCH_OP_MOVE, 0, 150, 180),
            (ANDROID_TOUCH_OP_UP, 1, 1599, 719),
        ]
        packed = encode_touch_batch(sample_events)
        self.assertEqual(len(packed), len(sample_events) * 6)
        self.assertEqual(decode_touch_batch(packed), sample_events)
        with self.assertRaises(ValueError):
            decode_touch_batch(b"\x00\x01\x02")

        # (a) 批发射模式：一次 flush() 仅触发 1 次 touch_flush_batch + 坐标钳制 + 同指重复 down 补 UP
        host_b = _FakeKotlinHost(width=1600, height=720, use_batch=True)
        touch_b = AndroidLocalTouch(host_b)
        self.assertIsInstance(touch_b, TouchBackend)
        self.assertFalse(touch_b.is_keyboard_lanes)

        touch_b.down(0, -50, 9999)  # 钳制到 (0, 719)
        touch_b.down(1, 2000, -10)  # 钳制到 (1599, 0)
        touch_b.down(0, 300, 400)   # 同指重复 down -> 先补发旧坐标 UP(0, 0, 719)，再 DOWN(0, 300, 400)
        touch_b.move(1, 800, 360)
        touch_b.flush()

        self.assertEqual(len(host_b.batches), 1)
        self.assertEqual(
            decode_touch_batch(host_b.batches[0]),
            [
                (ANDROID_TOUCH_OP_DOWN, 0, 0, 719),
                (ANDROID_TOUCH_OP_DOWN, 1, 1599, 0),
                (ANDROID_TOUCH_OP_UP, 0, 0, 719),
                (ANDROID_TOUCH_OP_DOWN, 0, 300, 400),
                (ANDROID_TOUCH_OP_MOVE, 1, 800, 360),
            ],
        )

        # 未 flush 的待发事件在 release_all() 时被丢弃，且所有活跃手指（0 和 1）必收到 UP
        touch_b.move(0, 320, 410)
        touch_b.release_all()
        self.assertEqual(len(host_b.batches), 2)
        self.assertEqual(
            decode_touch_batch(host_b.batches[1]),
            [
                (ANDROID_TOUCH_OP_UP, 0, 320, 410),
                (ANDROID_TOUCH_OP_UP, 1, 800, 360),
            ],
        )
        # 再次 release_all 无多余发送
        touch_b.release_all()
        self.assertEqual(len(host_b.batches), 2)

        # (b) tap / swipe 固定 finger=9，且中途异常时 finally 必补发 UP 释放
        host_b.batches.clear()
        touch_b.tap(500, 300, hold_s=0.0)
        flat_tap = [ev for b in host_b.batches for ev in decode_touch_batch(b)]
        self.assertEqual(
            flat_tap,
            [
                (ANDROID_TOUCH_OP_DOWN, 9, 500, 300),
                (ANDROID_TOUCH_OP_UP, 9, 500, 300),
            ],
        )

        host_b.batches.clear()
        with mock.patch("holodreams_auto.device.android_local.time.sleep", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                touch_b.swipe(100, 200, 400, 500, duration_s=0.1, steps=4)
        flat_sw = [ev for b in host_b.batches for ev in decode_touch_batch(b)]
        self.assertEqual(flat_sw[0], (ANDROID_TOUCH_OP_DOWN, 9, 100, 200))
        self.assertEqual(flat_sw[-1][0], ANDROID_TOUCH_OP_UP)
        self.assertEqual(flat_sw[-1][1], 9)
        self.assertEqual(touch_b._active, {})

        # (c) 无 touch_flush_batch 时自动回退逐条 touch_down/move/up + touch_flush
        host_fb = _FakeKotlinHost(width=1280, height=720, use_batch=False)
        touch_fb = AndroidLocalTouch(host_fb)
        touch_fb.down(2, 640, 360)
        touch_fb.move(2, 660, 350)
        touch_fb.up(2)
        touch_fb.flush()
        self.assertEqual(
            host_fb.raw_ops,
            [
                ("down", 2, 640, 360),
                ("move", 2, 660, 350),
                ("up", 2),
                ("flush",),
            ],
        )

        # (d) board_optimizer._supports_multitouch_pinch() 对 AndroidLocalTouch 返回 True
        cfg = Config()
        cfg.device.backend = "android_local"
        stub_nav = type(
            "_Nav",
            (),
            {
                "cfg": cfg,
                "touch": touch_b,
                "source": AndroidLocalSource(host_b),
                "_frame": None,
                "stop": threading.Event(),
            },
        )()
        self.assertTrue(BoardExecutor(stub_nav)._supports_multitouch_pinch())  # type: ignore[arg-type]

    # 4. AndroidLocalOcr：OcrEngine 协议、16:9 / 20:9 坐标换算、localize、read_text 与 rec-only 钩子
    def test_android_local_ocr_protocol_wide_coords_localize_and_rec_only_hook(self) -> None:
        host = _FakeKotlinHost(width=1600, height=720, with_ocr=True, with_rec_only=True)
        ocr = AndroidLocalOcr(host, design=(1280, 720), raw=False)
        self.assertIsInstance(ocr, OcrEngine)
        self.assertEqual(ocr.design, (1280, 720))

        # 16:9 (1920x1080, sx=1.5, sy=1.5)：返回 JSON 字符串，验证繁转简/日语归一化与排序拼接
        img_16 = np.zeros((1080, 1920, 3), dtype=np.uint8)
        host.ocr_response = json.dumps(
            [
                {"x": 900, "y": 150, "w": 150, "h": 45, "text": "確認"},
                {"x": 300, "y": 150, "w": 180, "h": 45, "text": "編成"},
            ]
        )
        items_16 = ocr.read(img_16, roi=(100, 50, 800, 200))
        self.assertEqual(host.ocr_calls[-1], (1920, 1080, (150, 75, 1200, 300)))
        self.assertEqual(len(items_16), 2)
        self.assertAlmostEqual(items_16[0].x, 600.0, places=5)
        self.assertAlmostEqual(items_16[0].y, 100.0, places=5)
        self.assertAlmostEqual(items_16[0].w, 100.0, places=5)
        self.assertAlmostEqual(items_16[0].h, 30.0, places=5)
        # read_text 按 x 排序拼接且经 localize() 归一化（編成/確認 -> 编队/确认 或 简体）
        txt_16 = ocr.read_text(img_16)
        self.assertEqual(txt_16, "".join(it.text for it in sorted(items_16, key=lambda i: i.x)))
        self.assertNotIn("確認", txt_16)

        # 20:9 (1600x720, sx=1.25, sy=1.0)：像素 x=1000 应精确换算回设计坐标 x=800
        img_20 = np.zeros((720, 1600, 3), dtype=np.uint8)
        host.ocr_response = [(1000, 360, 125, 40, "START")]
        items_20 = ocr.read(img_20)
        self.assertEqual(len(items_20), 1)
        self.assertAlmostEqual(items_20[0].x, 800.0, places=5)
        self.assertAlmostEqual(items_20[0].y, 360.0, places=5)
        self.assertAlmostEqual(items_20[0].w, 100.0, places=5)
        self.assertAlmostEqual(items_20[0].h, 40.0, places=5)

        # rec-only 钩子配合 BoardExecutor._read_digits_from_crop() 读取孤立个位数
        host.ocr_response = []  # 模拟 DBNet 检测器漏检单数字，迫使走 _rapid.text_recognizer
        host.rec_only_text = "7"
        frm = np.full((720, 1600, 3), 25, dtype=np.uint8)
        # 在右锚余点数字框内绘制高亮白字「7」像素，使前景掩码非空
        rx, ry, rw, rh = BOARD_POINTS_DIGIT_ROI
        pad_x = 1600 - 1280
        cv2.putText(
            frm,
            "7",
            (int(rx + pad_x + 25), int(ry + rh - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cfg = Config()
        cfg.device.backend = "android_local"
        nav_stub = type(
            "_NavOcr",
            (),
            {
                "cfg": cfg,
                "source": AndroidLocalSource(host),
                "touch": AndroidLocalTouch(host),
                "ocr": ocr,
                "_frame": frm,
                "stop": threading.Event(),
            },
        )()
        ex = BoardExecutor(nav_stub)  # type: ignore[arg-type]
        val = ex._read_digits_from_crop(BOARD_POINTS_DIGIT_ROI, max_digits=4, max_value=400, roi_anchor="right")
        self.assertEqual(val, 7)
        self.assertGreater(host.rec_only_calls, 0)

    # 5. context.py 端到端 backend="android_local" 路由（绝不调 adb，未注册抛 SetupError）
    def test_context_android_local_routing_no_adb_and_unregistered_raises(self) -> None:
        cfg = Config()
        cfg.device.backend = "android_local"
        cfg.device.package = "com.hololive.dreams"

        # 未注册宿主时均抛出 SetupError
        with self.assertRaises(SetupError):
            with open_device(cfg):
                pass
        with self.assertRaises(SetupError):
            open_ocr(cfg)
        with self.assertRaises(SetupError):
            launch_game(cfg)

        # 注册宿主后全链路走本机回调，严禁调用任何 adb 接口
        host = _FakeKotlinHost(width=1600, height=720)
        register_android_local_host(host)
        self.assertIs(get_android_local_host(), host)

        with (
            mock.patch("holodreams_auto.context.adb.resolve_package", side_effect=AssertionError("禁止调用 adb")),
            mock.patch("holodreams_auto.context.adb.start_app", side_effect=AssertionError("禁止调用 adb")),
            mock.patch("holodreams_auto.context.adb.stop_app", side_effect=AssertionError("禁止调用 adb")),
            mock.patch("holodreams_auto.context.adb.app_running", side_effect=AssertionError("禁止调用 adb")),
            mock.patch("holodreams_auto.context.adb.app_in_front", side_effect=AssertionError("禁止调用 adb")),
            mock.patch("holodreams_auto.context.time.sleep"),
        ):
            with open_device(cfg) as (src, touch):
                self.assertIsInstance(src, AndroidLocalSource)
                self.assertIsInstance(touch, AndroidLocalTouch)
                self.assertEqual(src.size, (1600, 720))

                ocr = open_ocr(cfg)
                self.assertIsInstance(ocr, AndroidLocalOcr)

                started = launch_game(cfg)
                self.assertTrue(started)
                self.assertIn(("start_app", "com.hololive.dreams"), host.lifecycle_calls)

                stop_ev = threading.Event()
                nav = make_navigator(cfg, src, touch, ocr=ocr, stop=stop_ev)
                self.assertIsNotNone(nav.app_running)
                self.assertIsNotNone(nav.app_in_front)
                self.assertTrue(nav.app_running())  # type: ignore[misc]
                self.assertTrue(nav.app_in_front())  # type: ignore[misc]
                self.assertIn(("app_running", "com.hololive.dreams"), host.lifecycle_calls)
                self.assertIn(("app_in_front", "com.hololive.dreams"), host.lifecycle_calls)

                # 触发重启回调（mock Event.wait 不阻塞）
                restart = game_restarter(cfg, src, stop=stop_ev)
                with mock.patch.object(stop_ev, "wait", return_value=False):
                    restart()
                self.assertIn(("stop_app", "com.hololive.dreams"), host.lifecycle_calls)
                self.assertGreaterEqual(
                    sum(1 for name, _ in host.lifecycle_calls if name == "start_app"),
                    2,
                )

                # 故意按下一指验证退出 open_device 上下文时 finally 强制 release_all()
                touch.down(3, 500, 400)
                touch.flush()
                self.assertIn(3, touch._active)

            # 退出 with 后活跃表清空且收到 UP(3)
            self.assertEqual(touch._active, {})
            last_batch = decode_touch_batch(host.batches[-1])
            self.assertIn((ANDROID_TOUCH_OP_UP, 3, 500, 400), last_batch)

    # 6. 端到端 ChartPlayer 运行在 AndroidLocalSource + AndroidLocalTouch 上完成完整打歌仿真
    def test_end_to_end_chart_player_on_android_local_zero_missed_and_clean_release(self) -> None:
        ch = Chart(
            music_id="m_local_e2e",
            difficulty="expert",
            score_level=24,
            measure_count=4,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=[
                TapNote(beat=0.40, time_s=0.200, lane=0, width=2, is_flick=False),
                TapNote(beat=0.64, time_s=0.320, lane=4, width=2, is_flick=False),
                TapNote(beat=0.88, time_s=0.440, lane=10, width=2, is_flick=True),
            ],
            slides=[
                SlideNote(
                    channel=0,
                    is_critical=False,
                    points=[
                        SlidePoint(beat=0.96, time_s=0.480, lane=2, width=2, kind="start"),
                        SlidePoint(beat=1.28, time_s=0.640, lane=6, width=2, kind="end"),
                    ],
                )
            ],
        )

        host = _FakeKotlinHost(width=1600, height=720, use_batch=True)
        register_android_local_host(host)
        cfg = Config()
        cfg.device.backend = "android_local"

        with open_android_local_device(cfg.device) as (src, touch):
            geo = Geometry(*src.size)
            player = ChartPlayer(
                ch,
                geo,
                VisionPlayParams(),
                TouchParams(tap_flick_lead_ms=14.0),
                touch,
                offset_ms=0.0,
                note_speed=10.0,
            )
            self.assertIsInstance(player.plan, TouchChartPlan)

            # 实时锚定 t0，在每次 AndroidLocalSource.grab() 返回标准 RGBA 帧并在 sensor 阶段注入精确下落观测
            true_t0 = time.perf_counter() + 0.08
            rgba_blank = np.zeros((720, 1600, 4), dtype=np.uint8)
            rgba_bytes = rgba_blank.tobytes()
            onsets = ch.onset_notes()
            v_px_s = player.sensor._init_v_px_ms * 1000.0
            dt_ref_s = player.sync.dt_ref_s
            y_ref = player.sync.y_ref
            y_mid = player.sensor.y_mid
            y_bot = player.sensor.y_bot
            last_t = [0.0]

            def _grab_rgba():
                time.sleep(0.008)
                t_now = time.perf_counter()
                last_t[0] = t_now
                return (rgba_bytes, 1600, 720, "RGBA", t_now)

            host._frame_provider = _grab_rgba

            def _sim_analyze(frame_bgr: np.ndarray) -> list[_LaneAnalysis]:
                self.assertEqual(frame_bgr.shape, (player.sensor.y_bot - player.sensor.y_top, 1600, 3))
                t_now = last_t[0]
                metrics = [_LaneAnalysis() for _ in range(6)]
                for t_note, l12, w12, _kind in onsets:
                    dt_cross = (true_t0 + t_note - dt_ref_s) - t_now
                    bot_y = y_ref - dt_cross * v_px_s
                    if y_mid + 4.0 <= bot_y <= y_bot - 1.0:
                        k_lane = min(5, max(0, int(l12 // 2)))
                        metrics[k_lane] = _LaneAnalysis(
                            head_score=220.0,
                            head_ok=True,
                            bar_center_y=bot_y - 10.0,
                            bar_bot_y=bot_y,
                            unclipped=True,
                        )
                return metrics

            player.sensor._analyze_crop_detailed = _sim_analyze  # type: ignore[method-assign]

            stop_ev = threading.Event()
            stats = player.run(src, stop=stop_ev, max_duration_s=4.0, idle_timeout_s=3.0)

            self.assertGreater(stats.frames, 5)
            self.assertEqual(stats.actions_skipped_late, 0)
            self.assertGreater(stats.actions_sent, 0)
            self.assertGreater(len(host.batches), 0)
            # 所有发送的事件均已成对释放，退出后零残留活跃手指
            self.assertEqual(touch._active, {})

            all_evs = [ev for raw_b in host.batches for ev in decode_touch_batch(raw_b)]
            downs = [ev for ev in all_evs if ev[0] == ANDROID_TOUCH_OP_DOWN]
            ups = [ev for ev in all_evs if ev[0] == ANDROID_TOUCH_OP_UP]
            moves = [ev for ev in all_evs if ev[0] == ANDROID_TOUCH_OP_MOVE]
            # 3 个 tap/flick + 1 条长条 = 4 次 down / 4 次 up，且有划键和长条 move
            self.assertEqual(len(downs), 4)
            self.assertEqual(len(ups), 4)
            self.assertGreaterEqual(len(moves), 4)

    # 6b. M1.5：AndroidLocalSource.grab_region / grab_rect 直裁与回退 + ChartPlayer 异步守卫 + 非 Windows 线程提优
    def test_android_local_grab_region_rect_async_guard_and_thread_priority(self) -> None:
        from holodreams_auto.player.clock import raised_thread_priority
        from holodreams_auto.player.guard import DESIGN_W, PAUSE_POS, life_bar_roi_rect, load_template

        # (a) 构造 20x10 渐变 RGBA 帧：像素 (x, y) 为 RGBA=(x*10, y*20, 50, 255) -> BGR=(50, y*20, x*10)
        w, h = 20, 10
        rgba_full = np.zeros((h, w, 4), dtype=np.uint8)
        for yy in range(h):
            for xx in range(w):
                rgba_full[yy, xx] = (xx * 10, yy * 20, 50, 255)
        rgba_full_bytes = rgba_full.tobytes()

        # 1) 回退路径：宿主仅提供 grab_frame
        fb_host = _FakeKotlinHost(width=w, height=h)
        fb_host._frame_provider = lambda: (rgba_full_bytes, w, h, "RGBA", 10.5)
        src_fb = AndroidLocalSource(fb_host)

        reg_fb, ts_reg_fb = src_fb.grab_region(2, 6)
        self.assertEqual(reg_fb.shape, (4, w, 3))
        self.assertAlmostEqual(ts_reg_fb, 10.5, places=6)
        self.assertEqual(tuple(int(v) for v in reg_fb[0, 3]), (50, 40, 30))   # y=2, x=3
        self.assertEqual(tuple(int(v) for v in reg_fb[3, 5]), (50, 100, 50))  # y=5, x=5

        # 越界钳制
        reg_clamp, _ = src_fb.grab_region(-10, 999)
        self.assertEqual(reg_clamp.shape, (h, w, 3))

        rect_fb, ts_rect_fb = src_fb.grab_rect(3, 2, 5, 4)
        self.assertEqual(rect_fb.shape, (4, 5, 3))
        self.assertAlmostEqual(ts_rect_fb, 10.5, places=6)
        self.assertEqual(tuple(int(v) for v in rect_fb[0, 0]), (50, 40, 30))   # y=2, x=3
        self.assertEqual(tuple(int(v) for v in rect_fb[3, 4]), (50, 100, 70))  # y=5, x=7

        # 2) 直裁路径：宿主提供 grab_region / grab_rect，不触碰 grab_frame
        direct_calls = {"region": 0, "rect": 0}

        class _DirectCropHost:
            def get_frame_size(self) -> tuple[int, int]:
                return (w, h)

            def grab_frame(self):
                raise AssertionError("宿主支持直裁时不应退回 grab_frame()")

            def grab_region(self, y0: int, y1: int):
                direct_calls["region"] += 1
                sub = np.ascontiguousarray(rgba_full[y0:y1, :])
                return (sub.tobytes(), w, y1 - y0, "RGBA", 22.25)

            def grab_rect(self, x: int, y: int, rw: int, rh: int):
                direct_calls["rect"] += 1
                sub = np.ascontiguousarray(rgba_full[y : y + rh, x : x + rw])
                return (sub.tobytes(), rw, rh, "RGBA", 23.75)

        src_dir = AndroidLocalSource(_DirectCropHost())
        reg_d, ts_d1 = src_dir.grab_region(3, 7)
        self.assertEqual(direct_calls["region"], 1)
        self.assertEqual(reg_d.shape, (4, w, 3))
        self.assertAlmostEqual(ts_d1, 22.25, places=6)
        self.assertEqual(tuple(int(v) for v in reg_d[0, 4]), (50, 60, 40))  # y=3, x=4

        rect_d, ts_d2 = src_dir.grab_rect(4, 1, 6, 3)
        self.assertEqual(direct_calls["rect"], 1)
        self.assertEqual(rect_d.shape, (3, 6, 3))
        self.assertAlmostEqual(ts_d2, 23.75, places=6)
        self.assertEqual(tuple(int(v) for v in rect_d[2, 5]), (50, 60, 90))  # y=3, x=9

        # (b) raised_thread_priority 在非 Windows 平台自动调用宿主 set_current_thread_high_priority() 且异常安全
        prio_calls = {"ok": 0, "err": 0}

        class _PrioHost:
            def set_current_thread_high_priority(self) -> bool:
                prio_calls["ok"] += 1
                return True

        class _BadPrioHost:
            def set_current_thread_high_priority(self) -> bool:
                prio_calls["err"] += 1
                raise RuntimeError("denied")

        with mock.patch("holodreams_auto.player.clock.sys.platform", "linux"):
            register_android_local_host(_PrioHost())
            with raised_thread_priority():
                pass
            register_android_local_host(_BadPrioHost())
            with raised_thread_priority():
                pass
        self.assertEqual(prio_calls["ok"], 1)
        self.assertEqual(prio_calls["err"], 1)

        # (c) ChartPlayer 在 AndroidLocalSource（含 grab_region + grab_rect + pause_template）上自动启用异步守卫
        tpl = load_template()
        self.assertIsNotNone(tpl, "仓库应存在 resource/image/play_pause.png 模板")
        assert tpl is not None

        fw, fh = 1600, 720
        hud_bgr = np.full((fh, fw, 3), 20, dtype=np.uint8)
        th, tw = tpl.shape[:2]
        px = round(fw - (DESIGN_W - PAUSE_POS[0]))
        py = PAUSE_POS[1]
        hud_bgr[py : py + th, px : px + tw] = tpl
        lx, ly, lw, lh = life_bar_roi_rect(fw, fh)
        hud_bgr[ly : ly + lh, lx : lx + lw] = (235, 235, 235)
        hud_rgba = cv2.cvtColor(hud_bgr, cv2.COLOR_BGR2RGBA)

        guard_counts = {"region": 0, "rect": 0, "prio": 0}

        class _AsyncGuardHost(_FakeKotlinHost):
            def grab_frame(self):
                return (hud_rgba.tobytes(), fw, fh, "RGBA", time.perf_counter())

            def grab_region(self, y0: int, y1: int):
                guard_counts["region"] += 1
                time.sleep(0.008)
                y0c = max(0, min(fh - 1, int(y0)))
                y1c = max(y0c + 1, min(fh, int(y1)))
                sub = np.ascontiguousarray(hud_rgba[y0c:y1c, :])
                t_now = time.perf_counter()
                last_t[0] = t_now
                return (sub.tobytes(), fw, y1c - y0c, "RGBA", t_now)

            def grab_rect(self, x: int, y: int, rw: int, rh: int):
                guard_counts["rect"] += 1
                x0 = max(0, min(fw - 1, int(x)))
                y0 = max(0, min(fh - 1, int(y)))
                x1 = max(x0 + 1, min(fw, x0 + max(1, int(rw))))
                y1 = max(y0 + 1, min(fh, y0 + max(1, int(rh))))
                sub = np.ascontiguousarray(hud_rgba[y0:y1, x0:x1])
                return (sub.tobytes(), x1 - x0, y1 - y0, "RGBA", time.perf_counter())

            def set_current_thread_high_priority(self) -> bool:
                guard_counts["prio"] += 1
                return True

        ch = Chart(
            music_id="m_local_async_guard",
            difficulty="expert",
            score_level=24,
            measure_count=4,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=[
                TapNote(beat=0.40, time_s=0.200, lane=0, width=2, is_flick=False),
                TapNote(beat=0.64, time_s=0.320, lane=4, width=2, is_flick=False),
            ],
            slides=[],
        )
        last_t = [0.0]
        ag_host = _AsyncGuardHost(width=fw, height=fh, use_batch=True)
        register_android_local_host(ag_host)
        cfg = Config()
        cfg.device.backend = "android_local"

        with open_android_local_device(cfg.device) as (src, touch):
            geo = Geometry(*src.size)
            player = ChartPlayer(
                ch,
                geo,
                VisionPlayParams(),
                TouchParams(tap_flick_lead_ms=14.0),
                touch,
                offset_ms=0.0,
                note_speed=10.0,
            )
            true_t0 = time.perf_counter() + 0.12
            onsets = ch.onset_notes()
            v_px_s = player.sensor._init_v_px_ms * 1000.0
            dt_ref_s = player.sync.dt_ref_s
            y_ref = player.sync.y_ref
            y_mid = player.sensor.y_mid
            y_bot = player.sensor.y_bot

            def _sim_analyze(frame_bgr: np.ndarray) -> list[_LaneAnalysis]:
                self.assertEqual(frame_bgr.shape, (player.sensor.y_bot - player.sensor.y_top, fw, 3))
                t_now = last_t[0]
                metrics = [_LaneAnalysis() for _ in range(6)]
                for t_note, l12, _w12, _kind in onsets:
                    dt_cross = (true_t0 + t_note - dt_ref_s) - t_now
                    bot_y = y_ref - dt_cross * v_px_s
                    if y_mid + 4.0 <= bot_y <= y_bot - 1.0:
                        k_lane = min(5, max(0, int(l12 // 2)))
                        metrics[k_lane] = _LaneAnalysis(
                            head_score=220.0,
                            head_ok=True,
                            bar_center_y=bot_y - 10.0,
                            bar_bot_y=bot_y,
                            unclipped=True,
                        )
                return metrics

            player.sensor._analyze_crop_detailed = _sim_analyze  # type: ignore[method-assign]
            stats = player.run(src, pause_template=tpl, max_duration_s=4.0, idle_timeout_s=3.0)
            self.assertGreater(stats.frames, 5)
            self.assertEqual(stats.actions_skipped_late, 0)
            self.assertGreater(guard_counts["region"], 0)
            self.assertGreater(guard_counts["rect"], 0, "ChartPlayer 应自动启用异步暂停/血条守卫并调用 grab_rect")
            self.assertEqual(touch._active, {})

    # 7. tools/build_core_bundle.py：<1MB 确定性热更包 + 有效 manifest.json + SHA-256
    def test_build_core_bundle_under_1mb_manifest_sha256_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            res1 = build_core_bundle(out_dir=tmp1)
            res2 = build_core_bundle(out_dir=tmp2)

            zip_path = Path(res1["zip_path"])
            sha_path = Path(res1["sha256_path"])
            self.assertTrue(zip_path.is_file())
            self.assertTrue(sha_path.is_file())
            self.assertEqual(BUNDLE_NAME, "holoaa-core-bundle.zip")
            self.assertEqual(zip_path.name, "holoaa-core-bundle.zip")
            self.assertLess(res1["size_bytes"], MAX_BUNDLE_BYTES)
            # 两次打包内容完全确定一致
            self.assertEqual(res1["sha256"], res2["sha256"])
            self.assertEqual(zip_path.read_bytes(), Path(res2["zip_path"]).read_bytes())

            # .sha256 文件与实际文件哈希严格一致
            actual_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
            self.assertEqual(actual_sha, res1["sha256"])
            self.assertEqual(sha_path.read_text(encoding="utf-8").strip(), f"{actual_sha}  {BUNDLE_NAME}")

            # 检查 zip 内容：含 manifest.json、android_local.py、ppocr_onnx.py、song_detect.py、ui_assets，且严格排除桌面纯 Windows 文件与 __pycache__
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("manifest.json", names)
                self.assertIn("holodreams_auto/device/android_local.py", names)
                self.assertIn("holodreams_auto/device/ppocr_onnx.py", names)
                self.assertIn("holodreams_auto/nav/song_detect.py", names)
                self.assertIn("holodreams_auto/ui_assets/index.html", names)
                self.assertIn("holodreams_auto/mobile_games/viewport.py", names)
                self.assertIn("holodreams_auto/mobile_games/high_low.py", names)
                self.assertIn("holodreams_auto/mobile_games/fishing.py", names)
                self.assertIn("holodreams_auto/mobile_games/puka_fight.py", names)
                self.assertIn("holodreams_auto/mobile_games/cooking_models.py", names)
                self.assertIn("holodreams_auto/mobile_games/cooking.py", names)
                self.assertIn("holodreams_auto/mobile_games/kitchen_bot/inference_backend.py", names)
                self.assertIn("holodreams_auto/mobile_games/kitchen_bot/perception.py", names)
                self.assertIn("holodreams_auto/mobile_games/kitchen_bot/ui-order-mask.png", names)
                self.assertIn("holodreams_auto/mobile_games/kitchen_bot/models-manifest.json", names)
                kb_masks = [n for n in names if n.startswith("holodreams_auto/mobile_games/kitchen_bot/ui-") and n.endswith(".png")]
                self.assertEqual(len(kb_masks), 8)
                self.assertIn("holodreams_auto/assets/fishing/tap_letters.png", names)
                self.assertIn("holodreams_auto/assets/high_low/joker_card.png", names)
                self.assertIn("holodreams_auto/assets/high_low/icons/tpl_replace.png", names)
                self.assertIn("holodreams_auto/assets/high_low/icons/zh/start_zh.png", names)
                self.assertIn("holodreams_auto/assets/high_low/icons/zh/success_zh.png", names)
                self.assertIn("holodreams_auto/assets/high_low/icons/zh/chance_zh.png", names)
                zh_pngs = [n for n in names if n.startswith("holodreams_auto/assets/high_low/icons/zh/") and n.endswith(".png")]
                self.assertEqual(len(zh_pngs), 8)
                hl_pngs = [n for n in names if n.startswith("holodreams_auto/assets/high_low/") and n.endswith(".png")]
                self.assertEqual(len(hl_pngs), 54)
                for bad in EXCLUDED_FILENAMES:
                    self.assertFalse(any(n.endswith("/" + bad) or n == bad for n in names), f"不应打包 {bad}")
                self.assertFalse(any("__pycache__" in n or n.endswith(".pyc") for n in names))

                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                self.assertEqual(manifest["min_apk_api_version"], 1)
                self.assertEqual(manifest["file_count"], len(manifest["files_sha256"]))
                self.assertEqual(manifest["file_count"], len(names) - 1)
                # 抽样校验文件 SHA-256
                sample_key = "holodreams_auto/device/android_local.py"
                self.assertEqual(
                    manifest["files_sha256"][sample_key],
                    hashlib.sha256(zf.read(sample_key)).hexdigest(),
                )

    # 8. M2-A1：PpOcrOnnxEngine + AndroidLocalOcr 端到端测试（有符号 int8、unclip、ROI 回加、CTC、空模型降级、rec_only 钩子）
    def test_ppocr_onnx_engine_and_android_local_ocr_integration(self) -> None:
        from holodreams_auto.device.ppocr_onnx import PpOcrOnnxEngine

        with tempfile.TemporaryDirectory() as tmp:
            keys_file = Path(tmp) / "keys.txt"
            # charset = [""] + ["H", "I", "7", "確", "認"] + [" "] -> 1:'H', 2:'I', 3:'7', 4:'確', 5:'認', 6:' '
            keys_file.write_text("H\nI\n7\n確\n認\n", encoding="utf-8")

            det_calls: list[tuple[int, int, int]] = []
            rec_calls: list[tuple[int, int, int]] = []

            class _FakeOrtHost:
                def __init__(self, *, ready: bool = True, rec_seq: list[int] | None = None, score: float = 0.92) -> None:
                    self._ready = ready
                    self._rec_seq = rec_seq or [0, 1, 1, 0, 2, 6, 4, 5, 0]  # -> "HI 確認"
                    self._score = score

                def get_frame_size(self) -> tuple[int, int]:
                    return (1600, 720)

                def ort_ocr_status(self) -> str:
                    if not self._ready:
                        return json.dumps({"ready": False, "keys_path": "", "error": "missing det.onnx"})
                    return json.dumps({"ready": True, "keys_path": str(keys_file), "error": ""})

                def ort_run_det(self, input_bytes: bytes, h: int, w: int):
                    det_calls.append((len(input_bytes), h, w))
                    self.assert_len = len(input_bytes)
                    # 验证输入张量字节长度正确：[1, 3, h, w] float32
                    assert len(input_bytes) == 3 * h * w * 4
                    prob = np.zeros((h, w), dtype="<f4")
                    # 在中心区域放置一个高置信度水平文本框（确保 minAreaRect + unclip 稳定检出）
                    y0, y1 = max(2, h // 4), min(h - 2, h // 4 + max(12, h // 6))
                    x0, x1 = max(2, w // 4), min(w - 2, w // 4 + max(40, w // 3))
                    prob[y0:y1, x0:x1] = 0.92
                    # 模拟 Chaquopy 有符号 jarray('b')（含负字节 -128..-1）
                    return array.array("b", prob.tobytes())

                def ort_run_rec_ctc(self, input_bytes: bytes, batch: int, h: int, w: int):
                    rec_calls.append((batch, h, w))
                    assert len(input_bytes) == batch * 3 * h * w * 4
                    assert h == 48
                    seq_len = len(self._rec_seq)
                    idx_arr = np.tile(np.array(self._rec_seq, dtype="<i4"), (batch, 1))
                    sc_arr = np.full((batch, seq_len), self._score, dtype="<f4")
                    return (
                        array.array("b", idx_arr.tobytes()),
                        array.array("b", sc_arr.tobytes()),
                        batch,
                        seq_len,
                    )

            # (a) 正常 20:9 (1600x720) 含 ROI 偏置回加 + localize() 归一化 + 有符号 int8 零报错
            host_ok = _FakeOrtHost(ready=True)
            register_android_local_host(host_ok)
            cfg = Config()
            cfg.device.backend = "android_local"
            ocr = open_android_local_ocr(cfg)
            self.assertIsInstance(ocr, AndroidLocalOcr)
            self.assertIsInstance(ocr, OcrEngine)
            self.assertIsNotNone(ocr._ppocr)
            self.assertIsNotNone(ocr._rapid)

            frame_20 = np.full((720, 1600, 3), 40, dtype=np.uint8)
            # 传设计坐标 ROI (200, 100, 800, 400) -> 像素 ROI (250, 100, 1000, 400)
            items = ocr.read(frame_20, roi=(200, 100, 800, 400))
            self.assertEqual(len(items), 1)
            self.assertEqual(len(det_calls), 1)
            self.assertEqual(len(rec_calls), 1)
            # 经 localize() 后繁體「確認」应被归一化，且设计坐标必落在 ROI 内
            self.assertIn("HI", items[0].text)
            self.assertNotIn("確認", items[0].text)
            self.assertGreaterEqual(items[0].x, 200.0)
            self.assertLessEqual(items[0].x, 1000.0)
            self.assertGreaterEqual(items[0].y, 100.0)
            self.assertLessEqual(items[0].y, 500.0)

            # (b) 低置信度 (<0.45) 结果应被 CTC 解码器过滤
            host_low = _FakeOrtHost(ready=True, score=0.30)
            ocr_low = AndroidLocalOcr(host_low)
            self.assertEqual(ocr_low.read(frame_20), [])
            self.assertEqual(ocr_low._ppocr.rec_only(frame_20[:48, :120]), "")

            # (c) 未就绪/空模型时优雅降级返回空列表与空串，绝不崩溃
            host_missing = _FakeOrtHost(ready=False)
            eng_missing = PpOcrOnnxEngine(host_missing)
            self.assertFalse(eng_missing.status()["ready"])
            self.assertEqual(eng_missing.read_boxes(frame_20), [])
            self.assertEqual(eng_missing.rec_only(frame_20[:48, :120]), "")

            # (d) _rapid.text_recognizer 转发至 PpOcrOnnxEngine.rec_only 配合 BoardExecutor._read_digits_from_crop()
            host_digit = _FakeOrtHost(ready=True, rec_seq=[0, 3, 3, 0], score=0.95)  # "7"
            ocr_digit = AndroidLocalOcr(host_digit)
            # 模拟 det 未检出孤立单数字，迫使走 _rapid.text_recognizer -> rec_only
            ocr_digit._ppocr.read_boxes = lambda *_a, **_kw: []  # type: ignore[method-assign]
            frm = np.full((720, 1600, 3), 25, dtype=np.uint8)
            rx, ry, rw, rh = BOARD_POINTS_DIGIT_ROI
            pad_x = 1600 - 1280
            cv2.putText(
                frm,
                "7",
                (int(rx + pad_x + 25), int(ry + rh - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            nav_stub = type(
                "_NavOrt",
                (),
                {
                    "cfg": cfg,
                    "source": AndroidLocalSource(_FakeKotlinHost(width=1600, height=720)),
                    "touch": AndroidLocalTouch(_FakeKotlinHost(width=1600, height=720)),
                    "ocr": ocr_digit,
                    "_frame": frm,
                    "stop": threading.Event(),
                },
            )()
            ex = BoardExecutor(nav_stub)  # type: ignore[arg-type]
            self.assertEqual(
                ex._read_digits_from_crop(BOARD_POINTS_DIGIT_ROI, max_digits=4, max_value=400, roi_anchor="right"),
                7,
            )

            # (e) 可选真实 ONNX 模型烟雾测试（仅当本机安装 onnxruntime 且存在缓存模型时运行）
            model_dir = Path("resource/model/ocr")
            if all((model_dir / f).is_file() for f in ("det.onnx", "rec.onnx", "keys.txt")):
                try:
                    import onnxruntime as ort  # type: ignore[import-not-found]
                except ImportError:
                    ort = None
                if ort is not None:
                    det_s = ort.InferenceSession(str(model_dir / "det.onnx"), providers=["CPUExecutionProvider"])
                    rec_s = ort.InferenceSession(str(model_dir / "rec.onnx"), providers=["CPUExecutionProvider"])
                    det_in = det_s.get_inputs()[0].name
                    rec_in = rec_s.get_inputs()[0].name

                    class _RealOrtHost:
                        def ort_ocr_status(self) -> str:
                            return json.dumps({"ready": True, "keys_path": str(model_dir / "keys.txt"), "error": ""})

                        def ort_run_det(self, inp: bytes, h: int, w: int) -> bytes:
                            arr = np.frombuffer(inp, dtype="<f4").reshape((1, 3, h, w))
                            out = det_s.run(None, {det_in: arr})[0]
                            return np.ascontiguousarray(out, dtype="<f4").tobytes()

                        def ort_run_rec_ctc(self, inp: bytes, b: int, h: int, w: int):
                            arr = np.frombuffer(inp, dtype="<f4").reshape((b, 3, h, w))
                            logits = rec_s.run(None, {rec_in: arr})[0]
                            idx = np.argmax(logits, axis=2).astype("<i4")
                            sc = np.max(logits, axis=2).astype("<f4")
                            return (idx.tobytes(), sc.tobytes(), int(logits.shape[0]), int(logits.shape[1]))

                    real_img = np.full((120, 320, 3), 255, dtype=np.uint8)
                    cv2.putText(real_img, "EXPERT", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3, cv2.LINE_AA)
                    real_boxes = PpOcrOnnxEngine(_RealOrtHost()).read_boxes(real_img)
                    self.assertTrue(any("EXPERT" in b["text"].upper() for b in real_boxes), f"真实模型未识出 EXPERT: {real_boxes}")

    def test_batch_a_wide_multi_song_select_and_pickup_16_9_identity(self) -> None:
        """批次 A：验证 20:9 宽屏下 MULTI_SONG_SELECT ROI 与 Pickup 变体识别，且 16:9 保持数学恒等。"""
        from holodreams_auto.nav.screens import (
            MULTI_PICKUP_BTN_ROI,
            MULTI_SONG_OK_ROI,
            MULTI_SYSTEM_GEN_ROI,
            Screen,
            classify,
            find_multi_pickup,
            multi_pickup_btn_roi,
            multi_song_ok_roi,
            multi_system_gen_roi,
        )
        from holodreams_auto.result_reader import OcrItem

        self.assertEqual(multi_pickup_btn_roi(1280, 720), MULTI_PICKUP_BTN_ROI)
        self.assertEqual(multi_system_gen_roi(1280, 720), MULTI_SYSTEM_GEN_ROI)
        self.assertEqual(multi_song_ok_roi(1280, 720), MULTI_SONG_OK_ROI)

        wide_frame = np.zeros((720, 1600, 3), dtype=np.uint8)
        wide_items = [
            OcrItem(985, 628, 90, 26, "p1ckup"),
            OcrItem(1155, 628, 56, 26, "确定"),
        ]
        self.assertIs(classify(wide_items, wide_frame), Screen.MULTI_SONG_SELECT)
        self.assertIsNotNone(find_multi_pickup(wide_items, multi_pickup_btn_roi(1600, 720)))

    def test_batch_c_wide_20_9_multi_lb_cost_anchor_buffer_retry_and_16_9_identity(self) -> None:
        """批次 C：20:9 共同演出难度页卡体力回归（首帧缓冲、EASY 锚点/兜底 705、胶囊读取、重试重算与 16:9 恒等）。"""
        from holodreams_auto.config import Config
        from holodreams_auto.nav.navigator import BTN_MULTI_LB_COST, GameNavigator
        from holodreams_auto.nav.screens import Screen
        from holodreams_auto.result_reader import OcrItem

        frame20 = np.full((900, 2000, 3), 25, dtype=np.uint8)
        frame16 = np.full((720, 1280, 3), 25, dtype=np.uint8)

        # 1) 16:9 数学恒等：无火焰钮时仍返回 BTN_MULTI_LB_COST
        nav16 = GameNavigator(Config(), source=None, touch=None, ocr=None)
        nav16._frame = frame16
        nav16.last_screen = Screen.MULTI_DIFFICULTY
        nav16._items = [OcrItem(725, 650, 48, 22, "EASY")]
        self.assertEqual(nav16._multi_lb_cost_point(), BTN_MULTI_LB_COST)

        # 2) 20:9 无火焰钮时：优先按 EASY 锚点 (x≈845 -> 705, 652)，无 EASY 时兜底 wide_x(722)≈706，绝不落到 576
        nav20 = GameNavigator(Config(), source=None, touch=None, ocr=None)
        nav20._frame = frame20
        nav20.last_screen = Screen.MULTI_DIFFICULTY
        nav20._items = [
            OcrItem(550, 640, 56, 24, "普通"),
            OcrItem(540, 588, 56, 22, "有MV"),
            OcrItem(670, 588, 92, 24, "×3 | 🎁×17"),
            OcrItem(820, 650, 50, 24, "EASY"),
        ]
        pt_easy = nav20._multi_lb_cost_point()
        self.assertLessEqual(abs(pt_easy[0] - 705), 4, f"EASY 锚点应落在 ~705 而非 {pt_easy}")
        self.assertEqual(pt_easy[1], 652)
        disp_val, red_flag = nav20._displayed_lb_cost()
        self.assertEqual(disp_val, 3)
        self.assertFalse(red_flag)

        nav20_no_easy = GameNavigator(Config(), source=None, touch=None, ocr=None)
        nav20_no_easy._frame = frame20
        nav20_no_easy.last_screen = Screen.MULTI_DIFFICULTY
        nav20_no_easy._items = [OcrItem(670, 588, 92, 24, "×3 | 🎁×17")]
        pt_fb = nav20_no_easy._multi_lb_cost_point()
        self.assertLessEqual(abs(pt_fb[0] - 706), 4, f"无 EASY 兜底应落在 ~706 而非 {pt_fb}")
        self.assertEqual(nav20_no_easy._displayed_lb_cost()[0], 3)

        # 3) 首帧无火焰钮过渡帧缓冲：缓冲 0.4s 重检后命中火焰钮与 ×3，直接跳过弹窗不误点
        flame_frm = frame20.copy()
        fx_px = round(705 * 2000 / 1280.0)
        fy_px = round(651 * 900 / 720.0)
        cv2.circle(flame_frm, (fx_px, fy_px), 24, (40, 120, 235), -1)

        class _BufferSkipNav(GameNavigator):
            def __init__(self) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self._frame = frame20.copy()
                self.last_screen = Screen.MULTI_DIFFICULTY
                self._items = [OcrItem(1080, 40, 68, 24, "10/10")]
                self.look_calls = 0
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, what: str = "") -> None:
                self.taps.append(((int(point[0]), int(point[1])), what))

            def look(self, still_ok: bool = False):
                self.look_calls += 1
                self._frame = flame_frm
                self.last_screen = Screen.MULTI_DIFFICULTY
                self._items = [
                    OcrItem(1080, 40, 68, 24, "10/10"),
                    OcrItem(670, 588, 92, 24, "×3 | 🎁×17"),
                ]
                return Screen.MULTI_DIFFICULTY, self._items

        bnav = _BufferSkipNav()
        eff = bnav.set_boost_cost(3)
        self.assertEqual(eff, 3)
        self.assertGreaterEqual(bnav.look_calls, 1)
        self.assertEqual(bnav.taps, [], "缓冲重检后已读出 ×3 应直接跳过弹窗")

        # 4) 重试分支（poll_i==2）：先复核最新帧，若已显示目标值则提前返回；否则重算火焰钮新坐标再点
        class _RetryRecomputeNav(GameNavigator):
            def __init__(self, resolve_on_retry: bool) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self.resolve_on_retry = resolve_on_retry
                self._frame = frame20.copy()
                self.last_screen = Screen.MULTI_DIFFICULTY
                self._items = [OcrItem(1080, 40, 68, 24, "10/10")]
                self.polls = 0
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, what: str = "") -> None:
                self.taps.append(((int(point[0]), int(point[1])), what))

            def look(self, still_ok: bool = False):
                self.polls += 1
                # 第 1 次为首帧缓冲重检（仍无火焰钮与胶囊），随后 poll 阶段出现真实火焰钮
                if self.polls >= 4:
                    self._frame = flame_frm
                    its = [OcrItem(1080, 40, 68, 24, "10/10")]
                    if self.resolve_on_retry:
                        its.append(OcrItem(670, 588, 92, 24, "×5 | 🎁×17"))
                    else:
                        its.append(OcrItem(670, 588, 92, 24, "×3 | 🎁×17"))
                    self.last_screen = Screen.MULTI_DIFFICULTY
                    self._items = its
                    return Screen.MULTI_DIFFICULTY, its
                if not self.resolve_on_retry and self.polls >= 6:
                    self.last_screen = Screen.LB_SETTING
                    self._items = [OcrItem(899, 115, 122, 27, "充能设定"), OcrItem(1061, 648, 47, 25, "决定")]
                    return Screen.LB_SETTING, self._items
                self.last_screen = Screen.MULTI_DIFFICULTY
                self._items = [OcrItem(1080, 40, 68, 24, "10/10")]
                return Screen.MULTI_DIFFICULTY, self._items

        r_skip = _RetryRecomputeNav(resolve_on_retry=True)
        r_skip.set_boost_cost(5)
        self.assertEqual([lbl for _, lbl in r_skip.taps], ["充能设定"], "poll_i==2 复检已达标应提前返回不再重试点击")

        r_recalc = _RetryRecomputeNav(resolve_on_retry=False)
        r_recalc.set_boost_cost(5)
        retry_pts = [pt for pt, lbl in r_recalc.taps if lbl == "充能设定(重试)"]
        self.assertTrue(len(retry_pts) >= 1)
        self.assertLessEqual(abs(retry_pts[0][0] - 705), 4, "重试分支必须用最新帧重算火焰钮坐标")

    def test_mobile_high_low_real_port_reconciliation_20_9_and_zero_diamond(self) -> None:
        """猜高低 1:1 真移植对账：poker_core 精确匹配、46 模板、20:9 合成 5 牌与白牌逆映射、7 状态机与 0 钻石拦截。"""
        import importlib.util
        import itertools
        import math
        import types

        from holodreams_auto.config import Config
        from holodreams_auto.mobile_games.high_low import (
            ASSET_DIR,
            JOKER_ID,
            CardRecognizer,
            HighLowCounter,
            PhasedStrategy,
            calculate_best_pure_python,
            card_id,
            decide_legacy_challenge,
            detect_high_low_state,
            evaluate_category5,
            find_all_card_rects,
            normalize_center_16_9_to_1080p,
            recognize_hand_wide,
            run_mobile_high_low,
        )
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen
        from holodreams_auto.result_reader import OcrItem

        # 1) 验证 46 张通用模板 + 8 张 zh 模板（共 54 张）全部存在且 CardRecognizer 正常加载
        all_tpl_pngs = list(ASSET_DIR.rglob("*.png"))
        self.assertEqual(len(all_tpl_pngs), 54)
        rec = CardRecognizer(ASSET_DIR)
        self.assertEqual(len(rec.icons), 5)
        self.assertEqual(len(rec.zh_icons), 8)
        self.assertEqual(len(rec.suit_templates), 4)

        # 2) 动态加载 third_party/high_low/poker_core.py（无 numba 时用空装饰器垫片）交叉对账 12 组典型手牌
        pc_path = Path(__file__).resolve().parent.parent / "third_party" / "high_low" / "poker_core.py"
        ref_eval5 = None
        if pc_path.is_file():
            had_numba = "numba" in sys.modules
            orig_numba = sys.modules.get("numba")
            if not had_numba:
                fake_numba = types.ModuleType("numba")
                fake_numba.njit = lambda *a, **kw: (lambda fn: fn)  # type: ignore[attr-defined]
                sys.modules["numba"] = fake_numba
            try:
                spec = importlib.util.spec_from_file_location("_ref_poker_core", pc_path)
                assert spec is not None and spec.loader is not None
                ref_mod = importlib.util.module_from_spec(spec)
                sys.modules["_ref_poker_core"] = ref_mod
                spec.loader.exec_module(ref_mod)
                ref_eval5 = ref_mod._evaluate_category5
            finally:
                sys.modules.pop("_ref_poker_core", None)
                if not had_numba:
                    sys.modules.pop("numba", None)
                elif orig_numba is not None:
                    sys.modules["numba"] = orig_numba

        golden_cases = [
            ([card_id("2", "S"), card_id("7", "S"), card_id("9", "D"), card_id("6", "D"), card_id("9", "S")], (2, 4), 84.78839037927844),
            ([card_id("10", "S"), card_id("5", "D"), card_id("2", "S"), card_id("Q", "C"), card_id("A", "C")], (3, 4), 29.914431082331173),
        ]
        for hand, exp_hold, exp_ev in golden_cases:
            t0 = time.perf_counter()
            best, all_res = calculate_best_pure_python(hand, "standard")
            self.assertLess(time.perf_counter() - t0, 0.10)
            self.assertEqual(best.held_indices, exp_hold)
            self.assertAlmostEqual(best.expected_payout, exp_ev, places=9)
            all_chg = next(r for r in all_res if r.mask == 0)
            self.assertEqual(all_chg.total_outcomes, 1_712_304)

        diverse_hands = [
            [JOKER_ID, card_id("A", "S"), card_id("K", "S"), card_id("Q", "S"), card_id("J", "S")],
            [JOKER_ID, card_id("5", "H"), card_id("5", "D"), card_id("9", "C"), card_id("2", "S")],
            [JOKER_ID, card_id("6", "H"), card_id("7", "D"), card_id("8", "C"), card_id("9", "S")],
            [JOKER_ID, card_id("2", "S"), card_id("4", "S"), card_id("6", "S"), card_id("8", "S")],
            [JOKER_ID, card_id("8", "S"), card_id("8", "H"), card_id("8", "D"), card_id("8", "C")],
            [card_id("7", "S"), card_id("7", "H"), card_id("9", "D"), card_id("9", "C"), card_id("2", "S")],
            [card_id("Q", "S"), card_id("Q", "H"), card_id("Q", "D"), card_id("4", "C"), card_id("9", "S")],
            [card_id("3", "S"), card_id("4", "H"), card_id("5", "D"), card_id("6", "C"), card_id("7", "S")],
            [card_id("2", "H"), card_id("5", "H"), card_id("7", "H"), card_id("J", "H"), card_id("A", "H")],
            [card_id("K", "S"), card_id("K", "H"), card_id("K", "D"), card_id("K", "C"), card_id("3", "S")],
            [card_id("2", "S"), card_id("5", "H"), card_id("8", "D"), card_id("J", "C"), card_id("A", "S")],
        ]
        for hand in diverse_hands:
            t0 = time.perf_counter()
            best, all_res = calculate_best_pure_python(hand, "standard")
            self.assertLess(time.perf_counter() - t0, 0.10)
            if ref_eval5 is not None:
                self.assertEqual(evaluate_category5(*hand), int(ref_eval5(*hand)))
            pool = [c for c in range(53) if c not in hand]
            for r in all_res:
                k = 5 - len(r.held_indices)
                self.assertEqual(r.total_outcomes, math.comb(len(pool), k))
                self.assertEqual(sum(r.category_counts), r.total_outcomes)
                if k <= 2:
                    bf = [0] * 10
                    held_cards = [hand[i] for i in r.held_indices]
                    eval_fn = ref_eval5 if ref_eval5 is not None else evaluate_category5
                    for draw in itertools.combinations(pool, k):
                        bf[int(eval_fn(*(held_cards + list(draw))))] += 1
                    self.assertEqual(r.category_counts, tuple(bf))

        # 3) 20:9 (2000×900) 合成 5 张真实模板正面牌 + 翻倍区白牌：验证 crop_center_16_9 识别与坐标逆映射
        table_1080 = np.full((1080, 1920, 3), (90, 30, 75), dtype=np.uint8)
        target_cards = [("A", "S"), ("K", "H"), ("7", "D"), ("3", "C"), ("10", "S")]
        rects_1080 = rec._fallback_rects(1920, 1080)
        for (rk, st), (rx, ry, rw, rh) in zip(target_cards, rects_1080):
            table_1080[ry : ry + rh, rx : rx + rw] = (248, 248, 248)
            color = (30, 30, 235) if st in ("H", "D") else (20, 20, 20)
            rk_tpl = rec.rank_templates[rk][0]
            st_tpl = rec.suit_templates[st][0]
            # 绘入 rank_crop 与 suit_crop
            ry0, ry1 = ry + int(0.02 * rh), ry + int(0.105 * rh)
            rx0, rx1 = rx + int(0.03 * rw), rx + int(0.20 * rw)
            rk_res = cv2.resize(rk_tpl, (rx1 - rx0, ry1 - ry0), interpolation=cv2.INTER_NEAREST)
            table_1080[ry0:ry1, rx0:rx1][rk_res > 127] = color
            sy0, sy1 = ry + int(0.11 * rh), ry + int(0.22 * rh)
            sx0, sx1 = rx + int(0.03 * rw), rx + int(0.18 * rw)
            st_res = cv2.resize(st_tpl, (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_NEAREST)
            table_1080[sy0:sy1, sx0:sx1][st_res > 127] = color

        wide_2000 = np.full((900, 2000, 3), (90, 30, 75), dtype=np.uint8)
        wide_2000[:, 200:1800] = cv2.resize(table_1080, (1600, 900), interpolation=cv2.INTER_AREA)
        rec_cards, click_pts = recognize_hand_wide(rec, wide_2000)
        self.assertEqual(len(rec_cards), 5)
        self.assertEqual([(c.rank, c.suit) for c in rec_cards], target_cards)
        # 首张牌中心在 1920 中约 x=281，映射至 2000 宽屏居中后应约 x_px=434 -> 设计坐标 x≈278
        exp_cx0 = round((200 + (rects_1080[0][0] + rects_1080[0][2] * 0.5) * 1600 / 1920) * 1280 / 2000)
        self.assertLessEqual(abs(click_pts[0][0] - exp_cx0), 4)

        img_1080_hl, _, _, _ = normalize_center_16_9_to_1080p(wide_2000)
        hl_rects = find_all_card_rects(img_1080_hl)
        self.assertGreaterEqual(len(hl_rects), 3)

        # 4) 风控策略 & 状态机流转 & 0 钻石红线拦截
        act_cushion, _ = decide_legacy_challenge(19200, 400, 800, 0.90)
        self.assertEqual(act_cushion, "cashout")
        act_sprint, _ = decide_legacy_challenge(19800, 6400, 12800, 0.40)
        self.assertEqual(act_sprint, "challenge")
        act_done, _ = decide_legacy_challenge(19800, 12800, 25600, 0.90)
        self.assertEqual(act_done, "cashout")

        ps = PhasedStrategy(1)
        ps.start_round(400, 10000)
        self.assertEqual(ps.decide(), "challenge")

        blank_2000 = np.zeros((900, 2000, 3), dtype=np.uint8)
        self.assertEqual(detect_high_low_state(blank_2000, [OcrItem(500, 500, 120, 30, "押注并开始")], rec), "START_BET")
        self.assertEqual(detect_high_low_state(blank_2000, [OcrItem(500, 500, 120, 30, "点击继续")], rec), "TAP_TO_PROCEED")
        self.assertEqual(detect_high_low_state(blank_2000, [OcrItem(500, 500, 120, 30, "是否继续加倍挑战")], rec), "ASK_CHALLENGE")
        self.assertEqual(detect_high_low_state(blank_2000, [OcrItem(400, 450, 80, 30, "HIGH"), OcrItem(400, 550, 80, 30, "LOW")], rec), "HIGH_LOW")
        self.assertEqual(detect_high_low_state(blank_2000, [OcrItem(500, 300, 120, 30, "获得代币")], rec), "RESULT")
        self.assertEqual(detect_high_low_state(blank_2000, [OcrItem(500, 300, 120, 30, "挑战失败")], rec), "FAIL")
        self.assertEqual(detect_high_low_state(blank_2000, [OcrItem(500, 300, 120, 30, "已达上限")], rec), "FULL")

        class _DummyTouch:
            def __init__(self) -> None:
                self.released = 0
                self.downs = 0
                self.ups = 0

            def down(self, f, x, y):
                self.downs += 1

            def up(self, f):
                self.ups += 1

            def flush(self):
                pass

            def release_all(self):
                self.released += 1

        class _HlFlowNav(GameNavigator):
            def __init__(self, seq) -> None:
                self._dt = _DummyTouch()
                super().__init__(Config(), source=None, touch=self._dt, ocr=None)  # type: ignore[arg-type]
                self._seq = list(seq)
                self._idx = 0
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, pt, what: str = "") -> None:
                self.taps.append(((int(pt[0]), int(pt[1])), what))

            def look(self, still_ok: bool = False):
                frm, its = self._seq[min(self._idx, len(self._seq) - 1)]
                self._idx += 1
                self._frame = frm
                self._items = its
                self.last_screen = Screen.UNKNOWN
                return Screen.UNKNOWN, its

        # 完整状态流转：START_BET -> HOLD_CARDS(真5牌) -> TAP_TO_PROCEED -> FAIL -> FULL 退出
        hl_nav = _HlFlowNav([
            (blank_2000, [OcrItem(600, 580, 120, 30, "押注并开始")]),
            (wide_2000, [OcrItem(600, 580, 100, 30, "换牌")]),
            (blank_2000, [OcrItem(600, 360, 100, 30, "点击继续")]),
            (blank_2000, [OcrItem(600, 360, 100, 30, "挑战失败")]),
            (blank_2000, [OcrItem(600, 360, 120, 30, "已达上限")]),
        ])
        # 让 HOLD_CARDS 的按钮检测生效：在 wide_2000 上叠加标准紫色白边按钮（ROI y=815..923, x=748..1171）
        table_with_btn = table_1080.copy()
        table_with_btn[822:912, 760:1160] = (245, 245, 245)
        table_with_btn[832:902, 772:1148] = (200, 40, 180)
        wide_hold = wide_2000.copy()
        wide_hold[:, 200:1800] = cv2.resize(table_with_btn, (1600, 900), interpolation=cv2.INTER_AREA)
        hl_nav._seq[1] = (wide_hold, [OcrItem(600, 580, 100, 30, "换牌")])
        with tempfile.TemporaryDirectory() as td_hl:
            hl_rec_path = Path(td_hl) / "hl_daily.json"
            hl_flow_res = run_mobile_high_low(
                hl_nav, strategy="legacy", auto_nav=False, recognizer_override=rec, record_path=hl_rec_path
            )
            self.assertEqual(hl_flow_res["fails"], 1)
            self.assertTrue(any("押注并开始" in lbl for _, lbl in hl_nav.taps))
            self.assertTrue(any("换牌" in lbl for _, lbl in hl_nav.taps))
            self.assertGreaterEqual(hl_nav._dt.released, 1)

            # 0 钻石拦截
            hl_danger = _HlFlowNav([
                (blank_2000, [OcrItem(520, 320, 240, 30, "消耗红色钻石继续"), OcrItem(440, 540, 90, 30, "取消")]),
            ])
            hl_dres = run_mobile_high_low(
                hl_danger, auto_nav=False, recognizer_override=rec, record_path=Path(td_hl) / "hl_danger.json"
            )
            self.assertTrue(hl_dres["danger_blocked"])
            self.assertTrue(any("安全取消付费提示" in lbl for _, lbl in hl_danger.taps))
            self.assertGreaterEqual(hl_danger._dt.released, 1)

    def test_mobile_fishing_real_port_16_9_and_20_9_vision_control_and_guard(self) -> None:
        """自动钓鱼 1:1 真移植对账：竖直金条/玩家条/青蓝鱼、粉红 TAP 咬钩、20:9 右锚按钮复检、控制与停机释放。"""
        from holodreams_auto.config import Config
        from holodreams_auto.mobile_games.fishing import (
            TAP_TEMPLATE_PATH,
            ReelControl,
            ReelTracker,
            analyze,
            analyze_wide,
            run_mobile_fishing,
            tap_templates,
        )
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen
        from holodreams_auto.result_reader import OcrItem

        self.assertTrue(TAP_TEMPLATE_PATH.is_file())
        self.assertIsInstance(tap_templates(), np.ndarray)

        def _hsv_to_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
            px = cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
            return int(px[0]), int(px[1]), int(px[2])

        # 1) 构造真实竖直金色轨道 + 左侧黄色玩家条 + 青蓝鱼（16:9 1280×720 与 20:9 2000×900）
        f16 = np.full((720, 1280, 3), (40, 30, 20), dtype=np.uint8)
        gold_bgr = _hsv_to_bgr(17, 220, 210)
        yellow_bgr = _hsv_to_bgr(28, 200, 240)
        fish_bgr = _hsv_to_bgr(94, 220, 230)
        tx, ty, tw, th = 840, 72, 96, 560  # x=0.656w, w=0.075w, h=0.778h
        # 金色外框
        cv2.rectangle(f16, (tx, ty), (tx + tw, ty + th), gold_bgr, 10)
        # 左侧轨道内黄色玩家竖条（在鱼下方：y=440..540，需要按住上升）
        f16[440:540, tx + 16 : tx + 52] = yellow_bgr
        # 青蓝色鱼（在上方：y=230..272）
        f16[230:272, tx + 14 : tx + 58] = fish_bgr

        d16_raw = analyze(f16)
        d16_wide = analyze_wide(f16)
        self.assertEqual(d16_raw, d16_wide)  # 16:9 数学恒等
        self.assertTrue(d16_wide.track_present)
        self.assertTrue(d16_wide.minigame)
        assert d16_wide.player_center is not None and d16_wide.fish_center is not None
        self.assertGreater(d16_wide.player_center[1], d16_wide.fish_center[1])

        f20_reel = np.full((900, 2000, 3), (40, 30, 20), dtype=np.uint8)
        f20_reel[:, 200:1800] = cv2.resize(f16, (1600, 900), interpolation=cv2.INTER_AREA)
        d20_reel = analyze_wide(f20_reel)
        self.assertTrue(d20_reel.track_present)
        self.assertTrue(d20_reel.minigame)
        assert d20_reel.player_center is not None
        # 20:9 下中心切片左偏 +200px 应正确回加到全图坐标
        self.assertGreater(d20_reel.player_center[0], 200 + 840 * 1600 / 1280)

        # 2) ReelTracker + ReelControl 控条验证（玩家在鱼下方 -> hold=True；在鱼上方 -> release=False）
        tracker = ReelTracker()
        ctrl = ReelControl(lead=0.20)
        t_st = tracker.update(d16_wide, 1.0, 720.0)
        self.assertIsNotNone(t_st)
        assert t_st is not None
        pressed_up, mode_up, _ = ctrl.decide(t_st, 720.0)
        self.assertTrue(pressed_up)
        self.assertEqual(mode_up, "hold")

        # 把玩家条移到鱼上方（y=120..220），应松开下降
        f16_hi = f16.copy()
        f16_hi[440:540, tx + 16 : tx + 52] = (40, 30, 20)
        f16_hi[120:210, tx + 16 : tx + 52] = yellow_bgr
        d16_hi = analyze_wide(f16_hi)
        tracker2 = ReelTracker()
        t_hi = tracker2.update(d16_hi, 1.0, 720.0)
        assert t_hi is not None
        pressed_dn, mode_dn, _ = ctrl.decide(t_hi, 720.0)
        self.assertFalse(pressed_dn)
        self.assertEqual(mode_dn, "release")

        # 3) 20:9 粉红圆章 + 白色 `!` + 蓝边黄字 TAP 咬钩帧
        f16_tap = np.full((720, 1280, 3), (35, 30, 25), dtype=np.uint8)
        pink_bgr = _hsv_to_bgr(155, 200, 235)
        blue_bgr = _hsv_to_bgr(118, 210, 230)
        yellow_tap = _hsv_to_bgr(30, 210, 245)
        # 粉红圆章中心 (640, 520)，半径 34 -> w=h=68 (~0.053w, 0.094h)
        cv2.circle(f16_tap, (640, 520), 34, pink_bgr, -1)
        # 白色感叹号竖干与点
        f16_tap[498:526, 635:645] = (255, 255, 255)
        f16_tap[533:543, 635:645] = (255, 255, 255)
        # 上方 3 个蓝边黄字字母块（T / A / P）形成水平居中行，总宽 ~160px (2.35 * bw)
        for lx in (560, 622, 684):
            cv2.rectangle(f16_tap, (lx - 4, 412), (lx + 38, 466), blue_bgr, -1)
            cv2.rectangle(f16_tap, (lx + 2, 418), (lx + 32, 460), yellow_tap, -1)
        f20_tap = np.full((900, 2000, 3), (35, 30, 25), dtype=np.uint8)
        f20_tap[:, 200:1800] = cv2.resize(f16_tap, (1600, 900), interpolation=cv2.INTER_AREA)
        d20_tap = analyze_wide(f20_tap)
        self.assertTrue(d20_tap.tap)
        self.assertEqual(d20_tap.scene, "tap")

        # 4) 20:9 右锚底部操作按钮（落在 x∈[1640..1940]，超出居中切片 200..1800，验证 crop_right_16_9 复检）
        f20_btn = np.full((900, 2000, 3), (30, 25, 20), dtype=np.uint8)
        cyan_btn = _hsv_to_bgr(100, 200, 220)
        bx0, by0, bx1, by1 = 1660, 775, 1940, 845  # w=280 (0.175*1600), h=70 (0.078*900), aspect=4.0
        cv2.rectangle(f20_btn, (bx0 - 6, by0 - 6), (bx1 + 6, by1 + 6), (255, 255, 255), -1)
        cv2.rectangle(f20_btn, (bx0, by0), (bx1, by1), cyan_btn, -1)
        for gx in (1735, 1785, 1835):
            cv2.rectangle(f20_btn, (gx, by0 + 18), (gx + 22, by1 - 18), (255, 255, 255), -1)
        d20_btn = analyze_wide(f20_btn)
        self.assertEqual(d20_btn.scene, "action")
        self.assertIsNotNone(d20_btn.action_button)
        assert d20_btn.action_button is not None
        self.assertGreater(d20_btn.action_button[0], 1750.0)

        # 5) 完整钓鱼循环停机与 0 钻石拦截释放触点
        class _FishTouch:
            def __init__(self) -> None:
                self.downs = 0
                self.ups = 0
                self.released = 0

            def down(self, f, x, y):
                self.downs += 1

            def up(self, f):
                self.ups += 1

            def flush(self):
                pass

            def release_all(self):
                self.released += 1

        class _FishOcr:
            def __init__(self, danger: bool) -> None:
                self.danger = danger

            def read(self, _frame):
                return [OcrItem(500, 320, 220, 30, "消耗蓝色钻石购买鱼饵"), OcrItem(440, 540, 90, 30, "取消")] if self.danger else []

        class _FishNav(GameNavigator):
            def __init__(self, frames, danger: bool = False) -> None:
                self._ft = _FishTouch()
                self._frames = list(frames)
                self._idx = 0
                self.size = (int(frames[0].shape[1]), int(frames[0].shape[0]))
                super().__init__(Config(), source=self, touch=self._ft, ocr=_FishOcr(danger))  # type: ignore[arg-type]
                self.taps: list[str] = []

            def grab(self):
                frm = self._frames[min(self._idx, len(self._frames) - 1)]
                self._idx += 1
                if self._idx > len(self._frames) + 2:
                    self.stop.set()
                return frm, time.perf_counter()

            def tap(self, pt, what: str = "") -> None:
                self.taps.append(what)

        fnav_reel = _FishNav([f20_reel, f20_reel, f20_reel], danger=False)
        run_mobile_fishing(fnav_reel, auto_nav=False, fps=60, max_seconds=0.35)
        self.assertGreaterEqual(fnav_reel._ft.downs, 1)
        self.assertGreaterEqual(fnav_reel._ft.released, 1)

        fnav_danger = _FishNav([np.zeros((900, 2000, 3), dtype=np.uint8)], danger=True)
        fd_res = run_mobile_fishing(fnav_danger, auto_nav=False, fps=60)
        self.assertTrue(fd_res["danger_blocked"])
        self.assertGreaterEqual(fnav_danger._ft.released, 1)

    def test_mobile_puka_fight_real_animal_shogi_solver_20_9_and_stamina_guard(self) -> None:
        """浮排大战 1:1 真动物将棋对账：10 棋子、升变/降级/打入、状态键一致、Alpha-Beta 杀招/防杀/防重复、20:9 坐标与体力<20 拦截。"""
        from holodreams_auto.config import Config
        from holodreams_auto.mobile_games.puka_fight import (
            EMPTY,
            P1_DOLPHIN,
            P1_GOLD,
            P1_LEADER,
            P1_TURTLE,
            P1_WHALE,
            P2_GOLD,
            P2_LEADER,
            P2_TURTLE,
            PukaAnimalShogiSolver,
            PukaCalibrationConfig,
            PukaMatchTracker,
            apply_move,
            cell_design_xy,
            infer_single_move,
            initial_board,
            initial_hands,
            make_state_key,
            run_mobile_puka_fight,
        )
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen
        from holodreams_auto.result_reader import OcrItem

        # 1) 初始盘面与状态键按位对照原版 portal_minigames/puka_engine.py（若存在）
        b3, h0 = initial_board(3), initial_hands()
        b4 = initial_board(4)
        self.assertEqual(len(b3), 12)
        self.assertEqual(len(b4), 16)
        self.assertEqual(b3[4], P1_LEADER)
        self.assertEqual(b3[7], P2_LEADER)

        ref_engine_path = Path(__file__).resolve().parent.parent / "holodreams_auto" / "portal_minigames" / "puka_engine.py"
        if ref_engine_path.is_file():
            import importlib.util

            spec = importlib.util.spec_from_file_location("_ref_puka_engine", ref_engine_path)
            assert spec is not None and spec.loader is not None
            ref_pe = importlib.util.module_from_spec(spec)
            sys.modules["_ref_puka_engine"] = ref_pe
            try:
                spec.loader.exec_module(ref_pe)
                self.assertEqual(make_state_key(b3, [1, 0, 2, 0, 1, 0], 1, rows=3), ref_pe.make_state_key(b3, [1, 0, 2, 0, 1, 0], 1, rows=3))
                self.assertEqual(make_state_key(b4, [0, 1, 1, 1, 0, 1], 2, rows=4), ref_pe.make_state_key(b4, [0, 1, 1, 1, 0, 1], 2, rows=4))
            finally:
                sys.modules.pop("_ref_puka_engine", None)

        # 2) 绿帽达底线升变金帽 + 吃敌金帽降级回我方绿帽手牌 + 从手牌打入空位
        b_promo = [EMPTY] * 12
        b_promo[4] = P1_LEADER
        b_promo[2] = P1_TURTLE  # (row=0, col=2) -> 前进一步到 (row=0, col=3) 升变
        b_promo[3] = P2_GOLD    # (row=0, col=3) 敌方金帽
        b_promo[11] = P2_LEADER
        nb, nh, cap, promo = apply_move(b_promo, h0, 1, 2, 3, P1_TURTLE, rows=3)
        self.assertEqual(cap, P2_GOLD)
        self.assertTrue(promo)
        self.assertEqual(nb[3], P1_GOLD)
        self.assertEqual(nh[2], 1)  # 敌金帽降级为我方绿帽入手牌

        nb2, nh2, cap2, promo2 = apply_move(nb, nh, 1, -1, 5, P1_TURTLE, rows=3)
        self.assertEqual(cap2, EMPTY)
        self.assertFalse(promo2)
        self.assertEqual(nb2[5], P1_TURTLE)
        self.assertEqual(nh2[2], 0)

        inferred = infer_single_move(b_promo, h0, nb, mover_turn=1, rows=3)
        self.assertIsNotNone(inferred)
        assert inferred is not None
        self.assertEqual((inferred.from_sq, inferred.to_sq, inferred.promoted), (2, 3, True))

        # 3) PukaAnimalShogiSolver：1 步吃敌王 / 1 步冲底 Try / 防对手 1 步杀 / 防三次重复 / 4×4 预算内求解
        solver = PukaAnimalShogiSolver()
        # 3a) 1 步吃敌王
        b_mate = [EMPTY] * 12
        b_mate[4] = P1_LEADER
        b_mate[6] = P1_DOLPHIN  # (1,2) 正 4 格可直吃 (1,3) 敌王
        b_mate[7] = P2_LEADER
        a_mate = solver.analyze(b_mate, h0, 1, rows=3)
        self.assertIsNotNone(a_mate.best_move)
        assert a_mate.best_move is not None
        self.assertEqual((a_mate.best_move.from_sq, a_mate.best_move.to_sq), (6, 7))
        self.assertEqual(a_mate.best_move.outcome, 1)

        # 3b) 1 步王冲底 Try（我王在 (0,2)，敌王在 (2,1) 未到达底线且无法吃我王）
        b_try = [EMPTY] * 12
        b_try[2] = P1_LEADER
        b_try[9] = P2_LEADER
        a_try = solver.analyze(b_try, h0, 1, rows=3)
        assert a_try.best_move is not None
        self.assertEqual((a_try.best_move.from_sq, a_try.best_move.to_sq), (2, 3))
        self.assertEqual(a_try.best_move.outcome, 1)

        # 3c) 对手 1 步吃我王威胁（敌蓝帽在 (0,1) 威胁我王 (1,0)，我方无 1 步杀，必避开或吃掉威胁子）
        b_def = [EMPTY] * 12
        b_def[4] = P1_LEADER  # (1,0)
        b_def[1] = P2_LEADER  # (0,1) 错，放到远离格 (2,3)=11
        b_def[1] = P1_DOLPHIN # 改为敌蓝帽在 (0,1)=1，敌王在 (2,3)=11
        b_def[1] = 7          # P2_WHALE (斜4) 威胁 (1,0)
        b_def[11] = P2_LEADER
        a_def = solver.analyze(b_def, h0, 1, rows=3)
        assert a_def.best_move is not None
        nb_d, _, _, _ = apply_move(b_def, h0, 1, a_def.best_move.from_sq, a_def.best_move.to_sq, a_def.best_move.piece, rows=3)
        from holodreams_auto.mobile_games.puka_fight import _can_capture_leader
        self.assertFalse(_can_capture_leader(nb_d, 2, 3), "防守走法后对手不应再能 1 步吃我王")

        # 3d) 4×4 求解预算 < 0.25s 且返回合法走法
        t0 = time.perf_counter()
        a4 = solver.analyze(b4, h0, 1, rows=4, time_budget_s=0.18)
        self.assertLess(time.perf_counter() - t0, 0.30)
        self.assertIsNotNone(a4.best_move)

        # 3e) 防三次重复：若某一步后的状态键已在 history 中出现 2 次，求解器应倾向避开
        b_rep = [EMPTY] * 12
        b_rep[4] = P1_LEADER
        b_rep[0] = P1_WHALE
        b_rep[11] = P2_LEADER
        a_first = solver.analyze(b_rep, h0, 1, rows=3, time_budget_s=0.08)
        assert a_first.best_move is not None
        nb_r, nh_r, _, _ = apply_move(b_rep, h0, 1, a_first.best_move.from_sq, a_first.best_move.to_sq, a_first.best_move.piece, rows=3)
        rep_key = make_state_key(nb_r, nh_r, 2, rows=3)
        a_avoid = solver.analyze(b_rep, h0, 1, rows=3, history=[rep_key, rep_key], time_budget_s=0.08)
        self.assertIsNotNone(a_avoid.best_move)

        # 4) 20:9 (2000×900) 居中视口格位坐标逆映射与 16:9 恒等
        cal = PukaCalibrationConfig()
        g3 = cal.grid_for_rows(3)
        self.assertEqual(cell_design_xy(g3, 0, 1280, 720, selected=False), g3.cell_center(0))
        self.assertEqual(cell_design_xy(g3, 5, 1280, 720, selected=True), g3.selected_cell_center(5))
        cx20, cy20 = cell_design_xy(g3, 0, 2000, 900, selected=False)
        exp_x20 = round((200 + g3.cell_center(0)[0] * 1600 / 1280) * 1280 / 2000)
        self.assertLessEqual(abs(cx20 - exp_x20), 2)
        self.assertLessEqual(abs(cy20 - g3.cell_center(0)[1]), 2)

        # 5) 大厅免费体力 < 20 时严守 0 钻石红线立即停机且不点「游玩」
        class _PukaTouch:
            def __init__(self) -> None:
                self.taps = 0
                self.released = 0

            def down(self, f, x, y):
                self.taps += 1

            def up(self, f):
                pass

            def flush(self):
                pass

            def release_all(self):
                self.released += 1

        class _PukaLobbyNav(GameNavigator):
            def __init__(self, items) -> None:
                self._pt = _PukaTouch()
                super().__init__(Config(), source=None, touch=self._pt, ocr=None)  # type: ignore[arg-type]
                self._frame = np.full((900, 2000, 3), 25, dtype=np.uint8)
                self._its = items

            def look(self, still_ok: bool = False):
                self._items = self._its
                self.last_screen = Screen.UNKNOWN
                return Screen.UNKNOWN, self._its

        # 20:9 右锚区域：STAMINA_ROI 右锚 x >= 1024，BOTTOM_RIGHT_BTN_ROI 右锚 x >= 1000
        low_stam_nav = _PukaLobbyNav([
            OcrItem(1080, 30, 120, 30, "15/200"),
            OcrItem(1120, 640, 100, 32, "游玩"),
            OcrItem(520, 40, 160, 32, "浮排大战"),
        ])
        pres = run_mobile_puka_fight(low_stam_nav, auto_nav=False)
        self.assertEqual(pres["games"], 0)
        self.assertEqual(low_stam_nav._pt.taps, 0, "免费体力 < 20 严禁点击游玩")
        self.assertGreaterEqual(low_stam_nav._pt.released, 1)

        # Tracker sync_from_observation 对手走一步反推校验
        tr = PukaMatchTracker(rows=3)
        tr.reset(rows=3, first_turn=2, board=b3, hands=h0)
        nb_opp, _, _, _ = apply_move(b3, h0, 2, 6, 5, P2_TURTLE, rows=3)
        kind, mv = tr.sync_from_observation(nb_opp, None, turn_hint=1, rows=3)
        self.assertEqual(kind, "opp_move")
        self.assertIsNotNone(mv)

    def test_daily_20_9_park_pill_center_and_event_badge_scale(self) -> None:
        """daily.py 20:9 修正回归：乐园通知点 center(pill) 不硬编码 1030，活动任务红点左偏 16:9 恒等 + 20:9 缩放。"""
        from holodreams_auto.config import Config
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen
        from holodreams_auto.result_reader import OcrItem

        # 1) _daily_park 交互气泡点击 center(pill)
        class _ParkNav(GameNavigator):
            def __init__(self) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self._frame = np.zeros((720, 1600, 3), dtype=np.uint8)
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, pt, what: str = "") -> None:
                self.taps.append(((int(pt[0]), int(pt[1])), what))

            def look(self, still_ok: bool = False):
                # 气泡中心在 (950, 410)，绝不是硬编码 1030
                its = [OcrItem(910, 396, 80, 28, "礼物")]
                self._items = its
                self.last_screen = Screen.HOME
                return Screen.HOME, its

            def _wait_park_load(self, want_holowork: bool = False) -> bool:
                return True

            def _settle_park_interact(self, timeout_s: float = 15.0) -> bool:
                return True

        pnav = _ParkNav()
        ok = pnav._claim_park_scene("gift")
        self.assertTrue(ok)
        self.assertEqual(pnav.taps[0][0], (950, 410))

        # 2) _daily_event 红点左偏：16:9 (1280×720) 偏移 -65/-55；20:9 (1600×720, sx=0.8) 偏移 -52/-44
        class _EventNav(GameNavigator):
            def __init__(self, fw: int, fh: int) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self._frame = np.zeros((fh, fw, 3), dtype=np.uint8)
                self.taps: list[tuple[tuple[int, int], str]] = []
                self._badge_calls = 0

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, pt, what: str = "") -> None:
                self.taps.append(((int(pt[0]), int(pt[1])), what))

            def look(self, still_ok: bool = False):
                its = [OcrItem(580, 185, 50, 24, "ALL")]
                self._items = its
                self.last_screen = Screen.UNKNOWN
                return Screen.UNKNOWN, its

            def _is_event_hub(self, items) -> bool:
                return False

            def _claim_event_current(self, label: str, *, quiet_log: bool = False, max_rounds: int = 4) -> bool:
                return False

            def _pink_badges(self, roi):
                self._badge_calls += 1
                # 第 1 次顶栏、第 3 次章节、第 5 次左侧各返回 1 个固定红点 (500, 120) / (700, 190) / (200, 220)
                if self._badge_calls == 1:
                    return [(500, 120)]
                if self._badge_calls == 3:
                    return [(700, 190)]
                if self._badge_calls == 5:
                    return [(200, 220)]
                return []

        enav16 = _EventNav(1280, 720)
        enav16._claim_event_missions(return_to_hub=False)
        pts16 = {lbl: pt for pt, lbl in enav16.taps}
        self.assertEqual(pts16["活动任务·红点分页"], (500 - 65, 138))
        self.assertEqual(pts16["活动任务·红点章节"], (700 - 55, 208))
        self.assertEqual(pts16["活动任务·左侧分页"], (200 - 55, 238))

        enav20 = _EventNav(1600, 720)
        enav20._claim_event_missions(return_to_hub=False)
        pts20 = {lbl: pt for pt, lbl in enav20.taps}
        self.assertEqual(pts20["活动任务·红点分页"], (500 - 52, 138))
        self.assertEqual(pts20["活动任务·红点章节"], (700 - 44, 208))
        self.assertEqual(pts20["活动任务·左侧分页"], (200 - 44, 238))

    def test_holowork_20_9_cyan_lit_right_roi_and_full_frame_confirm(self) -> None:
        """硬单测：Holowork 亮青 vs 实机禁用暗青(V=215)、20:9 右锚推荐设置(x=912)、全图无推荐设置确认与跨行通知。"""
        from holodreams_auto.config import Config
        from holodreams_auto.nav.daily import DailyMixin
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen
        from holodreams_auto.result_reader import OcrItem

        # 1) _cyan_btn_lit：20:9 宽屏下区分实机禁用暗青 BGR=[215,159,53] 与可点亮青 BGR=[255,203,68]
        def _btn_frame(bgr: tuple[int, int, int]) -> np.ndarray:
            f = np.zeros((720, 1600, 3), dtype=np.uint8)
            f[580:690, 1100:1550] = bgr
            return f

        probe_nav = GameNavigator(Config(), source=None, touch=None, ocr=None)
        btn = OcrItem(1085, 630, 90, 24, "统一设置")
        probe_nav._frame = _btn_frame((255, 203, 68))
        self.assertTrue(probe_nav._cyan_btn_lit(btn))
        probe_nav._frame = _btn_frame((215, 159, 53))
        self.assertFalse(probe_nav._cyan_btn_lit(btn), "实机禁用暗青 BGR=[215,159,53] 绝不能误判亮起")

        # 2) _next_park_notice 兼容跨行拆框「有Holowork」+「可以执行。」与字符轻度误识
        split_items = [
            OcrItem(70, 126, 140, 24, "有Hol0work"),
            OcrItem(70, 152, 120, 24, "可以执行。"),
        ]
        nxt = DailyMixin._next_park_notice(split_items, set())
        self.assertIsNotNone(nxt)
        assert nxt is not None
        self.assertEqual(nxt[0], "holowork")

        # 3) 20:9 实机推荐设置 x=912（右锚 ROI）+ 点击决定后全图仍残留「推荐设置」绝不假判成功
        lit_f = _btn_frame((255, 203, 68))
        dim_f = _btn_frame((215, 159, 53))
        hw_title = OcrItem(105, 50, 167, 32, "holowork")

        class _Hw20Nav(GameNavigator):
            def __init__(self, seq) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self._seq = list(seq)
                self._idx = 0
                self.taps: list[str] = []
                self._frame, self._items = self._seq[0]

            def _sleep(self, _s: float) -> None:
                pass

            def _dismiss(self, screen, items) -> bool:
                return False

            def look(self, still_ok: bool = False):
                self._frame, self._items = self._seq[min(self._idx, len(self._seq) - 1)]
                if self._idx + 1 < len(self._seq):
                    self._idx += 1
                return Screen.UNKNOWN, self._items

            def tap(self, pt, what: str = "") -> None:
                self.taps.append(what)

        # 场景 A：推荐设置在 20:9 右锚 x=912，点击决定后出现 WORKING START -> 成功
        ok_nav = _Hw20Nav([
            (lit_f, [hw_title, OcrItem(1085, 630, 90, 24, "统一设置")]),
            (dim_f, [hw_title, OcrItem(880, 630, 80, 24, "推荐设置"), OcrItem(1085, 630, 80, 24, "决定")]),
            (lit_f, [hw_title, OcrItem(880, 630, 80, 24, "推荐设置"), OcrItem(1085, 630, 80, 24, "决定")]),
            (dim_f, [OcrItem(500, 320, 280, 40, "WORKING START")]),
        ])
        self.assertTrue(ok_nav._dispatch_holowork())
        self.assertEqual(ok_nav.taps, ["Holowork·统一设置", "Holowork·推荐设置", "Holowork·决定"])

        # 场景 B：点决定后界面未跳转（全图仍存在推荐设置）-> 严禁假判成功，应返回 False
        stuck_nav = _Hw20Nav([
            (lit_f, [hw_title, OcrItem(1085, 630, 90, 24, "统一设置")]),
            (lit_f, [hw_title, OcrItem(880, 630, 80, 24, "推荐设置"), OcrItem(1085, 630, 80, 24, "决定")]),
            (lit_f, [hw_title, OcrItem(880, 630, 80, 24, "推荐设置"), OcrItem(1085, 630, 80, 24, "决定")]),
        ])
        self.assertFalse(stuck_nav._dispatch_holowork())

    def test_20_9_punchhole_minimap_gift_mask_and_daily_early_stop(self) -> None:
        """硬单测：20:9 挖孔屏小地图自定位与礼物屏蔽、finger=9 高度等比转向、日常动作后即检早停、20:9 活动页判断。"""
        from holodreams_auto.config import Config
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.park_mover import (
            BTN_PARK_JUMP,
            POINTER_FINGER,
            CapsuleNavController,
            _GIFT_MASK_BASE,
            angle_diff_deg,
            detect_gift_icon,
            detect_minimap_center_h720,
            estimate_minimap_camera_yaw,
            jump,
            turn_camera,
            turn_camera_to_yaw,
            walk_holo_home_to_gift,
        )
        from holodreams_auto.nav.screens import Screen, wide_point
        from holodreams_auto.result_reader import OcrItem

        # 1) 20:9 左挖孔屏 (1600×720) 小地图中心位于 (212, 129) 且保持正圆不畸变
        def _make_wide_minimap(yaw_deg: float, cx: int = 212, cy: int = 129, w: int = 1600, h: int = 720) -> np.ndarray:
            img = np.full((h, w, 3), (35, 35, 45), dtype=np.uint8)
            yy, xx = np.mgrid[0:h, 0:w]
            r = np.hypot(xx - cx, yy - cy)
            in_disk = r <= 62
            img[in_disk] = (180, 175, 165)  # 明亮地图圆盘（B-R≈15）
            ang = np.degrees(np.arctan2(xx - cx, -(yy - cy)))
            diff = np.abs(((ang - yaw_deg + 180.0) % 360.0) - 180.0)
            in_cone = (r >= 20) & (r <= 58) & (diff <= 42.0)
            img[in_cone] = (245, 200, 120)  # 蓝白视锥（B-R≈125）
            return img

        f_k60 = _make_wide_minimap(-95.0, cx=212, cy=129, w=1600, h=720)
        mm_c = detect_minimap_center_h720(f_k60)
        self.assertIsNotNone(mm_c)
        assert mm_c is not None
        self.assertLessEqual(abs(mm_c[0] - 212.0), 8.0)
        self.assertLessEqual(abs(mm_c[1] - 129.0), 8.0)
        got_yaw = estimate_minimap_camera_yaw(f_k60)
        self.assertIsNotNone(got_yaw)
        assert got_yaw is not None
        self.assertLessEqual(abs(angle_diff_deg(-95.0, got_yaw)), 8.0)

        # 2) detect_gift_icon：20:9 挖孔小地图内即使贴一个白色礼物状纹理也绝不误检为 🎁；屏幕中右真 🎁 正常检出
        f_k60_decoy = f_k60.copy()
        tpl34 = cv2.resize(_GIFT_MASK_BASE, (34, 35), interpolation=cv2.INTER_AREA) > 0.5
        # 在挖孔小地图中心右缘 (235, 130) 贴入高对比假 🎁（超出旧 16:9 屏蔽圆，但落在新 20:9 动态屏蔽圆内）
        f_k60_decoy[115:150, 225:259] = (30, 30, 30)
        f_k60_decoy[115:150, 225:259][tpl34] = (250, 250, 250)
        self.assertIsNone(detect_gift_icon(f_k60_decoy), "20:9 挖孔小地图内的白色图案绝不能误判为 🎁")

        # 3) turn_camera 使用 finger=9 + 高度等比缩放（20:9 1600×720 滑动位移不放大 1.25×）+ jump 右锚
        class _WideTouch:
            def __init__(self) -> None:
                self.fingers: set[int] = set()
                self.xs: list[int] = []

            def down(self, f, x, y):
                self.fingers.add(f)
                self.xs.append(x)

            def move(self, f, x, y):
                self.fingers.add(f)
                self.xs.append(x)

            def up(self, f):
                self.fingers.add(f)

            def flush(self):
                pass

        class _WideCamNav:
            def __init__(self) -> None:
                self.touch = _WideTouch()
                self.source = type("_S", (), {"size": (1600, 720)})()
                self._frame = np.zeros((720, 1600, 3), dtype=np.uint8)
                self.taps: list[tuple[int, int]] = []

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, pt, _what: str = "") -> None:
                self.taps.append((int(pt[0]), int(pt[1])))

        wnav = _WideCamNav()
        turn_camera(wnav, 30.0)
        self.assertEqual(wnav.touch.fingers, {POINTER_FINGER})
        dx_wide = abs(wnav.touch.xs[-1] - wnav.touch.xs[0])
        self.assertLessEqual(abs(dx_wide - round(30.0 * 2.2)), 4)
        jump(wnav)
        self.assertEqual(wnav.taps[0], wide_point(BTN_PARK_JUMP, 1600, 720, anchor="right"))

        # 4) 早停机制：turn_camera_to_yaw(stop_if) 首转命中即停；CapsuleNavController.step 绝不递归连步；_claim_park_scene 2 步出气泡即停
        class _StopTurnNav:
            def __init__(self) -> None:
                self.stop = threading.Event()
                self._frame = _make_wide_minimap(-75.0, cx=142, cy=129, w=1280, h=720)
                self.turn_cnt = 0

            def _turn_camera(self, _deg: float) -> None:
                self.turn_cnt += 1

            def look(self, still_ok: bool = False):
                return Screen.HOME, []

        st_nav = _StopTurnNav()
        ok_early = turn_camera_to_yaw(st_nav, -150.0, max_iters=5, stop_if=lambda: st_nav.turn_cnt >= 1)
        self.assertTrue(ok_early)
        self.assertEqual(st_nav.turn_cnt, 1, "stop_if 命中后应立刻停转不再继续迭代")

        # CapsuleNavController claw_back 达 2 步切换 claw_right 时绝不递归多走一步
        class _CapSim:
            def __init__(self) -> None:
                self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                self.walks: list[tuple[int, int]] = []

            def _walk_step(self, dx, dy, hs, settle_s=None):
                self.walks.append((dx, dy))

        csim = _CapSim()
        ctrl = CapsuleNavController()
        ctrl.reset_for_claw_backup(csim._frame)
        self.assertTrue(ctrl.step(csim))
        self.assertEqual(len(csim.walks), 1)
        self.assertTrue(ctrl.step(csim))
        self.assertEqual(len(csim.walks), 2)
        # 第 3 次 step 仅切换阶段 claw_back -> claw_right 并立即返回外层检气泡，不连走第 3 步
        self.assertTrue(ctrl.step(csim))
        self.assertEqual(ctrl.stage, "claw_right")
        self.assertEqual(len(csim.walks), 2)

        # _claim_park_scene 室外礼物第 2 短步出气泡即早停点击（绝不死板走完 4~5 步）
        class _EarlyGiftNav(GameNavigator):
            def __init__(self) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self._frame = np.zeros((720, 1600, 3), dtype=np.uint8)
                self.walks = 0
                self.taps: list[str] = []

            def _sleep(self, _s: float) -> None:
                pass

            def _wait_park_load(self, want_holowork: bool = False) -> bool:
                return True

            def _walk_step(self, dx, dy, hold_s=0.4, *, settle_s=0.45):
                self.walks += 1

            def look(self, still_ok: bool = False):
                its = [OcrItem(920, 410, 80, 28, "礼物")] if self.walks >= 2 else []
                self._items = its
                return Screen.HOME, its

            def tap(self, pt, what: str = "") -> None:
                self.taps.append(what)

            def _settle_park_interact(self, timeout_s: float = 15.0) -> bool:
                return True

        eg_nav = _EarlyGiftNav()
        self.assertTrue(eg_nav._claim_park_scene("gift"))
        self.assertEqual(eg_nav.walks, 2, "第 2 短步出现气泡应立刻停步点击")

        # 5) 20:9 下 _is_event_top / _is_event_missions 走 self._wr(...)
        ev_w_nav = GameNavigator(Config(), source=None, touch=None, ocr=None)
        ev_w_nav._frame = np.zeros((720, 1600, 3), dtype=np.uint8)
        # 20:9 右锚 EVENT_GO_ROI: x∈[944, 1264]，在 x=1220 放 GO
        self.assertTrue(ev_w_nav._is_event_top([OcrItem(1200, 620, 50, 30, "GO")]))
        # 20:9 居中 EVENT_CH_ALL_ROI: x∈[432, 608]，在 x=480 放 ALL
        self.assertTrue(ev_w_nav._is_event_missions([OcrItem(90, 25, 60, 28, "任务"), OcrItem(470, 170, 40, 26, "ALL")]))

    def test_high_low_zh_templates_success_prompt_persistence_and_no_fake_fallbacks(self) -> None:
        """硬单测：猜高低 is_success_prompt 不把「挑战加倍成功的话」误判、daily_accounting 持久化、无白牌不盲点 HIGH、不拿 expected 假入账。"""
        from datetime import datetime
        from holodreams_auto.config import Config
        from holodreams_auto.mobile_games.high_low import (
            ASSET_DIR,
            CardRecognizer,
            detect_high_low_state,
            is_success_prompt,
            read_daily_record,
            record_day,
            run_mobile_high_low,
            write_daily_record,
        )
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen
        from holodreams_auto.result_reader import OcrItem

        rec = CardRecognizer(ASSET_DIR)
        self.assertEqual(len(rec.zh_icons), 8)

        # 1) 构造 20:9 (2000×900) 含 chance_zh 模板的帧 + OCR 含「挑战加倍成功的话」-> is_success_prompt 必为 False！
        def _paste_zh_tpl(key: str) -> np.ndarray:
            canvas = np.full((1080, 1920, 3), 20, dtype=np.uint8)
            tpl = rec.zh_icons[key]
            th, tw = tpl.shape[:2]
            bgr_tpl = cv2.cvtColor(tpl, cv2.COLOR_GRAY2BGR)
            canvas[200 : 200 + th, 500 : 500 + tw] = bgr_tpl
            wide = np.full((900, 2000, 3), 20, dtype=np.uint8)
            wide[:, 200:1800] = cv2.resize(canvas, (1600, 900), interpolation=cv2.INTER_AREA)
            return wide

        f_chance = _paste_zh_tpl("chance")
        f_success = _paste_zh_tpl("success")
        self.assertFalse(is_success_prompt(f_chance, rec), "chance_zh 帧严禁误判为翻倍成功态")
        self.assertTrue(is_success_prompt(f_success, rec), "success_zh 帧应准确判为翻倍成功态")
        self.assertEqual(detect_high_low_state(f_chance, [OcrItem(400, 300, 300, 30, "挑战加倍成功的话奖励翻倍")], rec), "ASK_CHALLENGE")

        # 2) 永久删除「两对以上可获得加倍/翻倍」误判，且 START_BET / HOLD_CARDS 优先于 ASK_CHALLENGE
        blank = np.zeros((900, 2000, 3), dtype=np.uint8)
        self.assertEqual(detect_high_low_state(blank, [OcrItem(400, 120, 300, 30, "两对以上可获得加倍机会")], rec), "UNKNOWN")
        self.assertEqual(detect_high_low_state(blank, [OcrItem(400, 580, 140, 30, "押注并开始游戏"), OcrItem(400, 120, 220, 30, "加倍挑战说明")], rec), "START_BET")
        self.assertEqual(detect_high_low_state(blank, [OcrItem(400, 580, 100, 30, "替换"), OcrItem(400, 120, 220, 30, "加倍挑战说明")], rec), "HOLD_CARDS")

        # 3) daily_accounting 持久化（同日延续，04:00 跨日重置）
        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "high_low_daily_coins.json"
            day1 = record_day(datetime(2026, 12, 31, 12, 0))
            day_before_4am = record_day(datetime(2027, 1, 1, 3, 30))
            day_after_4am = record_day(datetime(2027, 1, 1, 4, 5))
            self.assertEqual(day1, day_before_4am)
            self.assertNotEqual(day1, day_after_4am)
            write_daily_record(rp, {"date": day1, "day_start_hour": 4, "coins": 6400, "fails": 2, "wins": 1, "wins_complete": True, "phased_stage": 2})
            reloaded = read_daily_record(rp, today=day1)
            self.assertEqual(reloaded["coins"], 6400)
            self.assertEqual(reloaded["phased_stage"], 2)
            rolled = read_daily_record(rp, today=day_after_4am)
            self.assertEqual(rolled["coins"], 0)
            self.assertEqual(rolled["phased_stage"], 0)

            # 4) 无白牌绝不盲点 HIGH；RESULT 读不到真实数字绝不拿 expected 假入账
            class _StrictHlNav(GameNavigator):
                def __init__(self, seq) -> None:
                    super().__init__(Config(), source=None, touch=None, ocr=None)
                    self._seq = list(seq)
                    self._idx = 0
                    self.taps: list[str] = []

                def _sleep(self, _s: float) -> None:
                    pass

                def tap(self, _pt, what: str = "") -> None:
                    self.taps.append(what)

                def look(self, still_ok: bool = False):
                    if self._idx >= len(self._seq):
                        self.stop.set()
                        return Screen.UNKNOWN, []
                    frm, its = self._seq[self._idx]
                    self._idx += 1
                    self._frame = frm
                    self._items = its
                    return Screen.UNKNOWN, its

            no_card_nav = _StrictHlNav([
                (blank, [OcrItem(400, 450, 80, 30, "HIGH"), OcrItem(400, 550, 80, 30, "LOW")]),
                (blank, [OcrItem(400, 450, 80, 30, "HIGH"), OcrItem(400, 550, 80, 30, "LOW")]),
            ])
            run_mobile_high_low(no_card_nav, auto_nav=False, recognizer_override=rec, record_path=Path(td) / "no_blind.json")
            self.assertEqual(no_card_nav.taps, [], "HIGH_LOW 未识别到白牌时严禁盲点 HIGH")

            fake_res_nav = _StrictHlNav([(blank, [OcrItem(500, 300, 120, 30, "获得代币")])] * 3)
            res_out = run_mobile_high_low(fake_res_nav, auto_nav=False, recognizer_override=rec, record_path=Path(td) / "no_fake.json")
            self.assertEqual(res_out["wins"], 0, "RESULT 读不到真实数字时绝不能假入账")
            self.assertEqual(res_out["coins_collected"], 0)

    def test_puka_csharp_aligned_solver_guards_and_fishing_right_slice(self) -> None:
        """硬单测：浮排叶子吃王判杀 + 禁送王 + 3x4开局最优 + t_sqs置信度排序 + 4s动画/死锁/打入前实机复核 + 钓鱼右切片轨道。"""
        from holodreams_auto.config import Config
        from holodreams_auto.mobile_games.fishing import analyze_wide as analyze_fishing_wide
        from holodreams_auto.mobile_games.puka_fight import (
            EMPTY,
            P1_DOLPHIN,
            P1_LEADER,
            P1_TURTLE,
            P1_WHALE,
            P2_DOLPHIN,
            P2_LEADER,
            P2_TURTLE,
            P2_WHALE,
            HandSlotIcon,
            PukaAnimalShogiSolver,
            PukaBoardObservation,
            PukaMatchTracker,
            PukaScreenPhase,
            PukaVision,
            _MATE_THRESHOLD,
            _can_capture_leader,
            apply_move,
            generate_legal_moves,
            initial_board,
            initial_hands,
            run_mobile_puka_fight,
        )
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen
        from holodreams_auto.result_reader import OcrItem

        solver = PukaAnimalShogiSolver()
        h0 = initial_hands()

        # 1) 3×4 先手开局必走 PC 全解库最优开局（绿帽 (5) 吃敌绿帽 (6)）
        open_a = solver.analyze(initial_board(3), h0, 1, rows=3)
        assert open_a.best_move is not None
        self.assertEqual((open_a.best_move.from_sq, open_a.best_move.to_sq, open_a.best_move.piece), (5, 6, P1_TURTLE))

        # 2) 叶子 depth<=0 吃王必直接判杀（返回 >= _MATE_THRESHOLD），绝不仅在静态估值加 220 分
        b_leaf = [EMPTY] * 12
        b_leaf[4] = P1_LEADER
        b_leaf[6] = P1_DOLPHIN
        b_leaf[7] = P2_LEADER
        sc_leaf, _, _ = solver._negamax(tuple(b_leaf), tuple(h0), 1, 3, 0, 1, -30000, 30000, time.perf_counter() + 1.0, {})
        self.assertGreaterEqual(sc_leaf, _MATE_THRESHOLD, "depth<=0 叶子能吃敌王必须直接返回必胜杀分")

        # 3) 禁贪吃送王：我王在 (1,0)=4，敌蓝帽在 (0,1)=1 威胁我王，我方粉帽在 (2,2)=10 可贪吃 (1,2)=6 但放任送王（敌王在远处 (0,3)=3）
        b_trap = [EMPTY] * 12
        b_trap[4] = P1_LEADER
        b_trap[1] = P2_WHALE  # 斜吃 (1,0)=4
        b_trap[10] = P1_DOLPHIN
        b_trap[6] = P2_DOLPHIN  # 诱饵：我粉帽 (10) 可贪吃 (6)，但吃完我王即被 (1) 吃掉！
        b_trap[3] = P2_LEADER
        safe_mvs, imm_w = generate_legal_moves(b_trap, h0, 1, rows=3)
        self.assertIsNone(imm_w)
        self.assertTrue(all(not _can_capture_leader(m.next_board, 2, 3) for m in safe_mvs), "严禁保留任何走完后送王的走法")
        self.assertFalse(any(m.from_sq == 10 and m.to_sq == 6 for m in safe_mvs), "严禁贪吃 (6) 放任敌蓝帽吃我王")
        trap_a = solver.analyze(b_trap, h0, 1, rows=3, time_budget_s=0.3)
        assert trap_a.best_move is not None
        nb_t, _, _, _ = apply_move(b_trap, h0, 1, trap_a.best_move.from_sq, trap_a.best_move.to_sq, trap_a.best_move.piece, rows=3)
        self.assertFalse(_can_capture_leader(nb_t, 2, 3))

        # 4) t_sqs 置信度排序降级验证（保证低置信度格被降级、高置信度真棋子不被格子号误覆盖）
        vis_src = Path("holodreams_auto/mobile_games/puka_fight.py").read_text(encoding="utf-8")
        self.assertIn("t_sqs.sort(key=_alt_margin, reverse=True)", vis_src)

        # 5) 5 大 runner 守卫：打入手牌前实机底部无该子 -> 自动校准并改走盘面合法步（绝不盲点空槽）
        class _PukaGuardTouch:
            def __init__(self) -> None:
                self.taps: list[tuple[int, int]] = []
                self.released = 0

            def down(self, f, x, y):
                self.taps.append((x, y))

            def up(self, f):
                pass

            def flush(self):
                pass

            def release_all(self):
                self.released += 1

        # 构造盘面：我方缺 1 蓝帽，tracker 假定手牌有蓝帽，但实机 p1_hand_icons 为空 -> 求解器若建议打入必被校准重算
        b_drop_guard = [EMPTY] * 12
        b_drop_guard[4] = P1_LEADER
        b_drop_guard[11] = P2_LEADER
        b_drop_guard[10] = P2_TURTLE
        fake_obs_no_hand = PukaBoardObservation(
            rows=3,
            board=tuple(b_drop_guard),
            hands=(1, 0, 0, 0, 0, 0),  # 故意给出错误初始手牌 1 蓝帽
            turn_hint=1,
            confidence=0.95,
            cell_confidences=(0.95,) * 12,
            has_both_leaders=True,
            p1_hand_icons=(),  # 实机底部空无一物！
            p2_hand_icons=(),
        )

        class _DropGuardNav(GameNavigator):
            def __init__(self) -> None:
                self._pt = _PukaGuardTouch()
                super().__init__(Config(), source=None, touch=self._pt, ocr=None)  # type: ignore[arg-type]
                self._frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
                self._cnt = 0

            def look(self, still_ok: bool = False):
                self._cnt += 1
                if self._cnt >= 6:
                    self.stop.set()
                its = [OcrItem(580, 20, 120, 26, "我方的回合")]
                self._items = its
                return Screen.UNKNOWN, its

        dg_nav = _DropGuardNav()
        with mock.patch.object(PukaVision, "observe_board", return_value=fake_obs_no_hand), mock.patch(
            "holodreams_auto.mobile_games.puka_fight.sleep_cancelable", return_value=False
        ):
            dg_res = run_mobile_puka_fight(dg_nav, board_size="3x4", auto_nav=False)
        self.assertGreaterEqual(dg_res["moves_made"], 1)
        # 确认点击的起手坐标不是底部手牌栏 (y=665)，而是盘面棋子 (y<560)
        self.assertTrue(all(y < 600 for _, y in dg_nav._pt.taps), f"实机底部无手牌绝不能盲点手牌槽：{dg_nav._pt.taps}")

        # 6) 自动钓鱼 20:9 右切片同时采纳 dr.track_present（当金色轨道位于宽屏偏右 x∈[1520..1620] 仅落在右切片内时）
        def _hsv_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
            px = cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
            return int(px[0]), int(px[1]), int(px[2])

        f20_rtrack = np.full((900, 2000, 3), (35, 25, 20), dtype=np.uint8)
        # 右切片为 x∈[400..2000] (w=1600)；轨道放在全图 x=1500..1610（右切片内 x_rel=1100..1210 ∈ [0.60w,0.79w]，完全超出居中切片轨道 ROI 右缘 1464）
        rtx, rty, rtw, rth = 1500, 80, 110, 680
        cv2.rectangle(f20_rtrack, (rtx, rty), (rtx + rtw, rty + rth), _hsv_bgr(17, 220, 210), 10)
        f20_rtrack[480:600, rtx + 18 : rtx + 58] = _hsv_bgr(28, 200, 240)
        f20_rtrack[260:312, rtx + 16 : rtx + 66] = _hsv_bgr(94, 220, 230)
        d_rt = analyze_fishing_wide(f20_rtrack)
        self.assertTrue(d_rt.track_present, "20:9 右切片复检必须采纳 dr.track_present")
        self.assertTrue(d_rt.minigame)
        assert d_rt.player_center is not None
        self.assertGreater(d_rt.player_center[0], 1500.0)

    def test_mobile_cooking_20_9_onnx_bridge_sha256_zero_stamina_and_daily_compat(self) -> None:
        """APK v11 硬单测：拼配厨房 20:9 坐标映射、Android ORT 桥接、SHA-256 校验、0 体力/0 钻石拦截与 daily 桩兼容。"""
        import os

        from holodreams_auto.config import Config
        from holodreams_auto.device.android_local import (
            get_android_local_host,
            register_android_local_host,
            unregister_android_local_host,
        )
        from holodreams_auto.mobile_games.cooking import (
            DEFAULT_BOOST_MIN_XY,
            _is_boost_popup_zero,
            cooking_slice_px_to_design,
            cooking_slice_px_to_full_px,
            run_mobile_cooking,
        )
        from holodreams_auto.mobile_games.cooking_models import (
            MobileCookingModelError,
            _validate_host_allowed,
            check_mobile_cooking_models,
            extract_verified_mobile_cooking_archive,
        )
        from holodreams_auto.mobile_games.kitchen_bot.inference_backend import (
            InferenceRuntime,
            ModelSession,
            release_android_cooking_models,
        )
        from holodreams_auto.nav.daily import DailyMixin
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen
        from holodreams_auto.result_reader import OcrItem

        # 1) 16:9 恒等与 20:9 (2000×900) 居中 16:9 切片坐标逆映射
        self.assertEqual(cooking_slice_px_to_full_px(640, 360, offset_x=0, full_w=1280, full_h=720), (640, 360))
        self.assertEqual(cooking_slice_px_to_full_px(800, 450, offset_x=200, full_w=2000, full_h=900), (1000, 450))
        self.assertEqual(
            cooking_slice_px_to_design(640, 360, offset_x=0, slice_w=1280, slice_h=720, full_w=1280, full_h=720),
            (640, 360),
        )
        dx20, dy20 = cooking_slice_px_to_design(0, 450, offset_x=200, slice_w=1600, slice_h=900, full_w=2000, full_h=900)
        self.assertEqual((dx20, dy20), (128, 360))

        # 2) Android ORT 桥接 Mock：验证 ModelSession.infer 走 ort_run_float32_model（单 float32 + 双 int64/float32）及释放
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td) / "cooking_models"
            mdir.mkdir(parents=True, exist_ok=True)
            fake_onnx = mdir / "segmenter-adapted.onnx"
            fake_bytes = b"FAKE_ONNX_PAYLOAD_V11"
            fake_onnx.write_bytes(fake_bytes)
            fake_sha = hashlib.sha256(fake_bytes).hexdigest()
            (mdir / "segmenter-adapted.json").write_text(
                json.dumps({"kind": "segmenter", "onnx_sha256": fake_sha, "labels": ["bg", "ham"]}),
                encoding="utf-8",
            )

            ort_calls: list[tuple[str, str, list[int], list[str]]] = []
            released_cnt = [0]

            class _FakeCookingOrtHost:
                def ort_run_float32_model(self, mp, in_name, shp, raw_bytes, out_names):
                    ort_calls.append((mp, in_name, list(shp), list(out_names)))
                    if list(out_names) == ["probabilities"]:
                        out_arr = np.full((1, 2, 4, 4), 0.75, dtype="<f4")
                        return ((list(out_arr.shape), out_arr.tobytes(), "float32"),)
                    lbl = np.ones((1, 4, 4), dtype="<i8")
                    conf = np.full((1, 4, 4), 0.95, dtype="<f4")
                    return (
                        (list(lbl.shape), lbl.tobytes(), "int64"),
                        (list(conf.shape), conf.tobytes(), "float32"),
                    )

                def ort_release_cooking_models(self):
                    released_cnt[0] += 1
                    return 1

            prev_host = get_android_local_host()
            prev_env = os.environ.get("COOKING_MODEL_DIR")
            try:
                os.environ["COOKING_MODEL_DIR"] = str(mdir)
                register_android_local_host(_FakeCookingOrtHost())
                rt = InferenceRuntime("auto")
                self.assertEqual(rt.backend, "android_ort")
                sess = ModelSession("segmenter-adapted", rt)
                inp = np.zeros((1, 3, 4, 4), dtype=np.float32)
                probs = sess.infer(inp)
                self.assertEqual(probs.shape, (1, 2, 4, 4))
                self.assertAlmostEqual(float(probs[0, 0, 0, 0]), 0.75, places=5)
                dual = sess.infer(inp, ("labels", "confidence"))
                self.assertEqual(dual["labels"].dtype, np.int64)
                self.assertEqual(int(dual["labels"][0, 0, 0]), 1)
                self.assertAlmostEqual(float(dual["confidence"][0, 0, 0]), 0.95, places=5)
                self.assertEqual(len(ort_calls), 2)
                self.assertEqual(release_android_cooking_models(), 1)
                self.assertEqual(released_cnt[0], 1)
            finally:
                if prev_env is None:
                    os.environ.pop("COOKING_MODEL_DIR", None)
                else:
                    os.environ["COOKING_MODEL_DIR"] = prev_env
                if prev_host is not None:
                    register_android_local_host(prev_host)
                else:
                    unregister_android_local_host()

            # 3) 模型下载域名白名单 & 压缩包 SHA-256 篡改拦截 + 合法解压校验
            with self.assertRaises(MobileCookingModelError):
                _validate_host_allowed("http://github.com/a/b.zip")
            with self.assertRaises(MobileCookingModelError):
                _validate_host_allowed("https://evil.example.com/models.zip")
            self.assertTrue(_validate_host_allowed("https://objects.githubusercontent.com/x/models.zip").startswith("https://"))

            # 构造小型合法 manifest + zip，测试合法解压与篡改拦截
            p_icon_onnx = b"ICON_ONNX_TEST"
            p_icon_json = json.dumps({"onnx_sha256": hashlib.sha256(p_icon_onnx).hexdigest()}).encode("utf-8")
            p_r18_onnx = b"R18_ONNX_TEST"
            p_r18_json = json.dumps({"onnx_sha256": hashlib.sha256(p_r18_onnx).hexdigest()}).encode("utf-8")
            zip_p = Path(td) / "test_models.zip"
            with zipfile.ZipFile(zip_p, "w") as zf:
                zf.writestr("models/inference/icon-classifier.onnx", p_icon_onnx)
                zf.writestr("models/inference/icon-classifier.json", p_icon_json)
                zf.writestr("models/inference/point-classifier-resnet18.onnx", p_r18_onnx)
                zf.writestr("models/inference/point-classifier-resnet18.json", p_r18_json)
            zip_raw = zip_p.read_bytes()
            mini_manifest = {
                "archive_bytes": len(zip_raw),
                "archive_sha256": hashlib.sha256(zip_raw).hexdigest(),
                "files": {
                    "models/inference/icon-classifier.onnx": {
                        "bytes": len(p_icon_onnx),
                        "sha256": hashlib.sha256(p_icon_onnx).hexdigest(),
                    },
                    "models/inference/icon-classifier.json": {
                        "bytes": len(p_icon_json),
                        "sha256": hashlib.sha256(p_icon_json).hexdigest(),
                    },
                },
                "archive_only": [
                    "models/inference/point-classifier-resnet18.onnx",
                    "models/inference/point-classifier-resnet18.json",
                ],
            }
            out_m = Path(td) / "extracted"
            extract_verified_mobile_cooking_archive(zip_p, out_m, mini_manifest)
            self.assertTrue((out_m / "point-classifier-resnet18.onnx").is_file())
            # 篡改 SHA-256 必须抛出 MobileCookingModelError
            bad_manifest = dict(mini_manifest, archive_sha256="0" * 64)
            with self.assertRaises(MobileCookingModelError):
                extract_verified_mobile_cooking_archive(zip_p, out_m, bad_manifest)

        # 4) 20:9 BOOST 弹窗 0 消耗视觉判断 + run_mobile_cooking 0 钻石拦截与释放
        f20_boost = np.full((900, 2000, 3), 25, dtype=np.uint8)
        # 右对齐 16:9 切片 (x=400..2000 -> 1280×720) 内绘禁用灰蓝「<<」按钮 (V≈210) 且无青蓝进度条
        r_slice = np.full((720, 1280, 3), 30, dtype=np.uint8)
        bx, by = DEFAULT_BOOST_MIN_XY
        r_slice[by - 20 : by + 20, bx - 20 : bx + 20] = (205, 195, 185)  # V=205 < 235
        f20_boost[:, 400:2000] = cv2.resize(r_slice, (1600, 900), interpolation=cv2.INTER_AREA)
        self.assertTrue(_is_boost_popup_zero(f20_boost))

        class _CookTouch:
            def __init__(self) -> None:
                self.released = 0

            def down(self, f, x, y):
                pass

            def up(self, f):
                pass

            def flush(self):
                pass

            def release_all(self):
                self.released += 1

        class _CookDangerNav(GameNavigator):
            def __init__(self) -> None:
                self._ct = _CookTouch()
                self.size = (2000, 900)
                super().__init__(Config(), source=self, touch=self._ct, ocr=None)  # type: ignore[arg-type]
                self._frame = f20_boost
                self.taps: list[str] = []

            def grab(self):
                return self._frame, time.perf_counter()

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, _pt, what: str = "") -> None:
                self.taps.append(what)

            def look(self, still_ok: bool = False):
                its = [OcrItem(520, 320, 220, 30, "消耗红色钻石继续"), OcrItem(440, 540, 90, 30, "取消")]
                self._items = its
                return Screen.UNKNOWN, its

        class _DummyModel:
            device = "android_ort"

            def normalize(self, im):
                return cv2.resize(im, (1536, 864)), 0, 1.0

            class screen_state:
                @staticmethod
                def classify(_c):
                    return {"phase": "unknown"}

        c_nav = _CookDangerNav()
        cres = run_mobile_cooking(c_nav, auto_nav=False, model_override=_DummyModel())
        self.assertTrue(cres["danger_blocked"])
        self.assertTrue(any("安全取消付费提示" in t for t in c_nav.taps))
        self.assertGreaterEqual(c_nav._ct.released, 1)

        # 5) daily.py 静态调用 DailyMixin._holowork_claim_btn(items) 与无 _screen_size 最小桩兼容
        hw_btn = DailyMixin._holowork_claim_btn([
            OcrItem(107, 53, 120, 30, "holowork"),
            OcrItem(540, 110, 120, 30, "获得奖励"),
            OcrItem(1060, 620, 70, 26, "领取"),
        ])
        self.assertIsNotNone(hw_btn)

        class _MinimalStub(DailyMixin):
            def __init__(self) -> None:
                self._frame = np.full((720, 1280, 3), (255, 203, 68), dtype=np.uint8)

            def _patch(self, pt, radius: int = 3):
                return self._frame[600:607, 1000:1007]

            def _lit(self, pt, threshold: float = 150.0):
                return True

        self.assertTrue(_MinimalStub()._cyan_btn_lit(OcrItem(1080, 630, 80, 24, "一键领取")))

    def test_k60_20_9_puka_4x4_edge_cooking_order_settle_and_high_low_exit(self) -> None:
        """K60 20:9 真机 3 项回归：浮排 4×4 sq=12/15 不被名牌框误擦、厨房 Order2 放宽与未结算不虚报、猜高低退桌。"""
        from holodreams_auto.config import Config
        from holodreams_auto.mobile_games.cooking import run_mobile_cooking
        from holodreams_auto.mobile_games.high_low import CardRecognizer, run_mobile_high_low
        from holodreams_auto.mobile_games.kitchen_bot.counters import Counters
        from holodreams_auto.mobile_games.kitchen_bot.planner import Planner
        from holodreams_auto.mobile_games.puka_fight import (
            P1_LEADER,
            P2_LEADER,
            PukaCalibrationConfig,
            PukaVision,
            _CANON_DST80,
            _TICK_ZONES,
        )
        from holodreams_auto.nav.daily import DailyMixin
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen, wide_point
        from holodreams_auto.result_reader import OcrItem

        # 1) 浮排大战 4×4：sq=12 蓝领队(1) + sq=15 橙领队(6) 刻度绝不能被名牌擦除框砍掉
        def _hsv_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
            px = cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
            return int(px[0]), int(px[1]), int(px[2])

        cal = PukaCalibrationConfig()
        grid4 = cal.grid_for_rows(4)
        board_img = np.full((720, 1280, 3), (235, 235, 235), dtype=np.uint8)
        blue_bgr = _hsv_bgr(102, 235, 240)
        orange_bgr = _hsv_bgr(10, 235, 245)

        def _paint_leader(img_dst: np.ndarray, sq: int, color_bgr: tuple[int, int, int]) -> None:
            q = grid4.tile_quad_np(sq)
            assert q is not None
            canon = np.full((80, 80, 3), (235, 235, 235), dtype=np.uint8)
            for (x0, y0, x1, y1) in _TICK_ZONES:
                canon[y0:y1, x0:x1] = color_bgr
            M = cv2.getPerspectiveTransform(q, _CANON_DST80)
            warped = cv2.warpPerspective(canon, M, (1280, 720), flags=cv2.WARP_INVERSE_MAP)
            mask = cv2.warpPerspective(
                np.full((80, 80), 255, dtype=np.uint8), M, (1280, 720), flags=cv2.WARP_INVERSE_MAP
            ) > 127
            img_dst[mask] = warped[mask]

        _paint_leader(board_img, 12, blue_bgr)
        _paint_leader(board_img, 15, orange_bgr)
        # 在最外侧安全名牌区(x<95 与 x>1185)放蓝/橙干扰色，确认外侧仍会被正常擦除
        board_img[540:575, 10:90] = blue_bgr
        board_img[540:575, 1190:1270] = orange_bgr
        obs4 = PukaVision(cal).observe_board(board_img, rows_hint=4)
        self.assertIsNotNone(obs4)
        assert obs4 is not None
        self.assertEqual(obs4.rows, 4)
        self.assertTrue(obs4.has_both_leaders, f"4×4 sq=12/15 领队被误擦：{obs4.board}")
        self.assertEqual(obs4.board[12], P1_LEADER)
        self.assertEqual(obs4.board[15], P2_LEADER)

        # 2A) 拼配厨房 20:9 Order 2 位于 x=1492..1513 正确返回 2，且 16:9 贴边竖线不误报
        counters = Counters()
        canon_ok = np.full((864, 1536, 3), 245, dtype=np.uint8)
        d2_glyph = cv2.resize(counters.digits[2], (21, 38), interpolation=cv2.INTER_NEAREST)
        patch = canon_ok[146:184, 1492:1513]
        patch[d2_glyph > 128] = (25, 25, 25)
        # 叠加右侧贴边竖线噪点，确认被过滤
        canon_ok[134:194, 1533:1536] = (20, 20, 20)
        self.assertEqual(counters.order(canon_ok), 2)

        canon_border_only = np.full((864, 1536, 3), 245, dtype=np.uint8)
        canon_border_only[134:194, 1533:1536] = (20, 20, 20)
        self.assertIsNone(counters.order(canon_border_only))

        # 2B) Planner 爆槽过渡 settling 提升到 4.5s（3.0s 仍 wait，4.6s 才 stop）
        pl = Planner(burst_after_dish=True)
        pl.order = 1
        pl.recipe = ["ham", "cucumber", "potato"]
        with mock.patch("holodreams_auto.mobile_games.kitchen_bot.planner.time.monotonic", side_effect=[100.0, 100.5, 103.5, 105.2]):
            act_comp = pl.propose({"phase": "dish_complete", "complete_overlay": True, "overlay": False, "scale": 1.0, "top": 0})
            self.assertEqual(act_comp["kind"], "continue")
            self.assertTrue(pl.bursting)
            act_u0 = pl.propose({"phase": "unknown"})
            self.assertEqual(act_u0["kind"], "wait")
            act_u3 = pl.propose({"phase": "unknown"})
            self.assertEqual(act_u3["kind"], "wait")
            act_u47 = pl.propose({"phase": "unknown"})
            self.assertEqual(act_u47["kind"], "stop")

        # 2C) cooking.py：settled=False & ocr_tickets=None 时绝不虚报 +2 自动券；settled=True 时回退 +2
        class _DummyTouch:
            def release_all(self):
                pass

        class _DummyCookNav(GameNavigator):
            def __init__(self) -> None:
                self.size = (2000, 900)
                super().__init__(Config(), source=self, touch=_DummyTouch(), ocr=None)  # type: ignore[arg-type]
                self._frame = np.full((900, 2000, 3), 40, dtype=np.uint8)

            def grab(self):
                return self._frame, time.perf_counter()

            def _sleep(self, _s: float) -> None:
                pass

            def look(self, still_ok: bool = False):
                return Screen.UNKNOWN, []

        class _DummyCookModel:
            device = "android_ort"

            def normalize(self, im):
                return cv2.resize(im, (1536, 864)), 0, 1.0

            class screen_state:
                @staticmethod
                def classify(_c):
                    return {"phase": "unknown"}

        with (
            mock.patch("holodreams_auto.mobile_games.cooking._prepare_and_enter_round", return_value=(True, "", False)),
            mock.patch(
                "holodreams_auto.mobile_games.cooking._play_single_cooking_game",
                return_value={"natural_end": False, "burst_detected": True, "dishes": 1, "score": None, "duration_s": 5.0},
            ),
            mock.patch("holodreams_auto.mobile_games.cooking._settle_after_round", return_value=(False, None, "", False)),
        ):
            r_unsettled = run_mobile_cooking(_DummyCookNav(), once=True, auto_nav=False, model_override=_DummyCookModel())
            self.assertEqual(r_unsettled["games_played"], 1)
            self.assertEqual(r_unsettled["dishes_completed"], 1)
            self.assertEqual(r_unsettled["auto_tickets_earned"], 0)

        with (
            mock.patch("holodreams_auto.mobile_games.cooking._prepare_and_enter_round", return_value=(True, "", False)),
            mock.patch(
                "holodreams_auto.mobile_games.cooking._play_single_cooking_game",
                return_value={"natural_end": True, "burst_detected": True, "dishes": 1, "score": 1000, "duration_s": 5.0},
            ),
            mock.patch("holodreams_auto.mobile_games.cooking._settle_after_round", return_value=(True, None, "", False)),
        ):
            r_settled = run_mobile_cooking(_DummyCookNav(), once=True, auto_nav=False, model_override=_DummyCookModel())
            self.assertEqual(r_settled["auto_tickets_earned"], 2)

        # 3A) 20:9 K60 3200×1440 猜高低紫 × 视觉精准检测（圆心 (2844, 97) ∈ x[2786..2902]）及 (1102,48) 右锚兜底
        from holodreams_auto.mobile_games.cooking import (
            DEFAULT_NEXT_BTN_XY,
            DEFAULT_PLAY_BTN_XY,
            _prepare_and_enter_round,
            _settle_after_round,
        )
        from holodreams_auto.mobile_games.high_low import HL_TABLE_CLOSE_XY, detect_high_low_close_button

        k60_hl = np.full((1440, 3200, 3), 45, dtype=np.uint8)
        purple_bgr = _hsv_bgr(142, 180, 210)
        cv2.circle(k60_hl, (2844, 97), 58, purple_bgr, -1)
        cv2.line(k60_hl, (2816, 69), (2872, 125), (250, 250, 250), 14)
        cv2.line(k60_hl, (2872, 69), (2816, 125), (250, 250, 250), 14)
        det_pt = detect_high_low_close_button(k60_hl)
        self.assertIsNotNone(det_pt)
        assert det_pt is not None
        det_px_x = det_pt[0] * 3200.0 / 1280.0
        det_px_y = det_pt[1] * 1440.0 / 720.0
        self.assertTrue(2786.0 <= det_px_x <= 2902.0 and abs(det_px_x - 2844.0) <= 6.0, f"视觉落点偏移：{det_pt} -> ({det_px_x},{det_px_y})")
        self.assertTrue(39.0 <= det_px_y <= 156.0 and abs(det_px_y - 97.0) <= 6.0, f"视觉 y 偏移：{det_pt} -> ({det_px_x},{det_px_y})")

        # 实机白底紫环 ×（纯紫 fill_ratio≈0.266，白心+紫环合并占比>=0.50）：必须直接命中视觉定位
        k60_ring = np.full((1440, 3200, 3), 45, dtype=np.uint8)
        cv2.circle(k60_ring, (2844, 97), 56, (250, 250, 250), -1)
        cv2.circle(k60_ring, (2844, 97), 54, purple_bgr, 8)
        cv2.line(k60_ring, (2822, 75), (2866, 119), purple_bgr, 6)
        cv2.line(k60_ring, (2866, 75), (2822, 119), purple_bgr, 6)
        det_ring = detect_high_low_close_button(k60_ring)
        self.assertIsNotNone(det_ring, "白底紫环实机样式(fill_ratio≈0.26)应直接命中视觉检测")
        assert det_ring is not None
        self.assertLess(abs(det_ring[0] * 3200.0 / 1280.0 - 2844.0), 8.0)
        self.assertLess(abs(det_ring[1] * 1440.0 / 720.0 - 97.0), 8.0)

        # 无紫 × 时返回 None，且兜底 wide_point(HL_TABLE_CLOSE_XY, 3200, 1440, "right") 精准落于 x∈[2786..2902]
        k60_blank = np.full((1440, 3200, 3), 50, dtype=np.uint8)
        self.assertIsNone(detect_high_low_close_button(k60_blank))
        fb_k60 = wide_point(HL_TABLE_CLOSE_XY, 3200, 1440, anchor="right")
        fb_k60_px_x = fb_k60[0] * 3200.0 / 1280.0
        self.assertTrue(2786.0 <= fb_k60_px_x <= 2902.0, f"兜底坐标偏出圆外：{fb_k60} -> x={fb_k60_px_x}")

        # 挖孔屏左移场景（如紫 × 移至 (2700, 97)）：视觉检测应动态追踪而非硬编码
        k60_shifted = np.full((1440, 3200, 3), 45, dtype=np.uint8)
        cv2.circle(k60_shifted, (2700, 97), 56, purple_bgr, -1)
        cv2.line(k60_shifted, (2674, 71), (2726, 123), (250, 250, 250), 14)
        cv2.line(k60_shifted, (2726, 71), (2674, 123), (250, 250, 250), 14)
        det_shift = detect_high_low_close_button(k60_shifted)
        self.assertIsNotNone(det_shift)
        assert det_shift is not None
        self.assertLess(abs(det_shift[0] * 3200.0 / 1280.0 - 2700.0), 8.0)

        # 3B) daily.py _leave_unknown_screen 在 20:9 下识别 High&Low 牌桌页（含视觉命中与无紫 × 兜底）
        wide_blank = np.full((900, 2000, 3), 50, dtype=np.uint8)
        exp_close_20_9 = wide_point(HL_TABLE_CLOSE_XY, 2000, 900, anchor="right")

        class _DailyHlNav(GameNavigator):
            def __init__(self, seq, frame=None):
                self._seq = list(seq)
                self._idx = 0
                self._use_frame = frame if frame is not None else wide_blank
                self.size = (self._use_frame.shape[1], self._use_frame.shape[0])
                super().__init__(Config(), source=self, touch=_DummyTouch(), ocr=None)  # type: ignore[arg-type]
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, pt, what: str = "") -> None:
                self.taps.append(((int(pt[0]), int(pt[1])), what))

            def look(self, still_ok: bool = False):
                sc, its = self._seq[min(self._idx, len(self._seq) - 1)]
                self._idx += 1
                self._frame = self._use_frame
                self._items = its
                return sc, its

        hl_daily_nav = _DailyHlNav([
            (Screen.UNKNOWN, [OcrItem(40, 40, 120, 32, "HighgLow"), OcrItem(520, 560, 220, 30, "押注并开始游戏")]),
            (Screen.UNKNOWN, [OcrItem(480, 300, 260, 30, "确定中途离开房间吗？"), OcrItem(620, 520, 120, 34, "退出房间")]),
            (Screen.HOME, []),
        ])
        hl_daily_nav.go_home(timeout_s=3.0)
        self.assertIn((exp_close_20_9, "关闭猜高低牌桌"), hl_daily_nav.taps)
        self.assertTrue(any(lbl == "退出猜高低房间" for _, lbl in hl_daily_nav.taps))

        # K60 实机合成紫 × 时，daily.py 直接命中视觉检测点 det_shift
        hl_vis_nav = _DailyHlNav(
            [
                (Screen.UNKNOWN, [OcrItem(40, 40, 120, 32, "High&Low"), OcrItem(520, 560, 220, 30, "押注并开始游戏")]),
                (Screen.HOME, []),
            ],
            frame=k60_shifted,
        )
        hl_vis_nav.go_home(timeout_s=3.0)
        self.assertIn((det_shift, "关闭猜高低牌桌"), hl_vis_nav.taps)

        # 3C) high_low.py 正常达标退出前若仍停在 START_BET 牌桌，主动点击右上角退出牌桌并返回乐园
        with tempfile.TemporaryDirectory() as td_hl_exit:
            rec_p = Path(td_hl_exit) / "hl_exit.json"
            hl_exit_nav = _DailyHlNav([
                (Screen.UNKNOWN, [OcrItem(520, 560, 220, 30, "押注并开始游戏")]),
                (Screen.UNKNOWN, [OcrItem(480, 300, 260, 30, "确定中途离开房间吗？"), OcrItem(620, 520, 120, 34, "退出房间")]),
                (Screen.PARK, []),
            ])
            hl_rec = CardRecognizer()
            from holodreams_auto.mobile_games.high_low import empty_daily_record, record_day, write_daily_record

            r_full = empty_daily_record(record_day())
            r_full["coins"] = 20000
            write_daily_record(rec_p, r_full)
            hl_res = run_mobile_high_low(
                hl_exit_nav,
                strategy="legacy",
                max_coins=20000,
                auto_nav=False,
                recognizer_override=hl_rec,
                record_path=rec_p,
            )
            self.assertFalse(hl_res["danger_blocked"])
            self.assertIn((exp_close_20_9, "移动猜高低·退出牌桌"), hl_exit_nav.taps)
            self.assertTrue(any(lbl == "移动猜高低·确认退出牌桌" for _, lbl in hl_exit_nav.taps))

        # 4) cooking.py 结算/准备视觉兜底锚点：center_has_next=True 用 anchor="center"，仅 right_has_next 或 in_lobby 用 anchor="right"
        tapped_pts: list[tuple[int, int]] = []

        def _rec_tap(_touch, x, y, **_kw):
            tapped_pts.append((int(x), int(y)))

        class _AnchorNav(GameNavigator):
            def __init__(self, seq):
                self._seq = list(seq)
                self._idx = 0
                self.size = (3200, 1440)
                super().__init__(Config(), source=self, touch=_DummyTouch(), ocr=None)  # type: ignore[arg-type]

            def look(self, still_ok: bool = False):
                frm, its = self._seq[min(self._idx, len(self._seq) - 1)]
                self._idx += 1
                self._frame = frm
                self._items = its
                return Screen.UNKNOWN, its

        # 4A) _settle_after_round：仅 center_has_next=True -> anchor="center" (2505px ∈ [2298..2799])
        center_frame = np.full((1440, 3200, 3), 20, dtype=np.uint8)
        # 居中切片 320..2880 (w=2560) 放标记色 200，右切片 640..3200 右缘保持 20
        center_frame[:, 320:640] = 200
        anav_c = _AnchorNav([(center_frame, []), (center_frame, [OcrItem(900, 650, 80, 30, "BOOST"), OcrItem(1100, 650, 80, 30, "游玩")])])

        def _has_next_center_only(canon):
            # 居中切片左侧有 200，右切片左侧为 20
            return bool(float(canon[:, :100].mean()) > 100.0)

        tapped_pts.clear()
        with (
            mock.patch("holodreams_auto.mobile_games.cooking.safe_pointer_tap", side_effect=_rec_tap),
            mock.patch("holodreams_auto.mobile_games.cooking.sleep_cancelable", return_value=False),
        ):
            ok_c, _, _, _ = _settle_after_round(
                nav=anav_c,
                touch=anav_c.touch,
                model=_DummyCookModel(),
                has_next_button_fn=_has_next_center_only,
                will_continue=True,
                stop=threading.Event(),
                timeout_s=10.0,
            )
        self.assertTrue(ok_c)
        exp_center_pt = wide_point(DEFAULT_NEXT_BTN_XY, 3200, 1440, anchor="center")
        self.assertEqual(tapped_pts[0], exp_center_pt)
        px_cx = tapped_pts[0][0] * 3200.0 / 1280.0
        self.assertTrue(2298.0 <= px_cx <= 2799.0, f"结算居中兜底落点越界：{tapped_pts[0]} -> {px_cx}")

        # 4B) _settle_after_round：center_has_next=False & right_has_next=True -> anchor="right"
        right_frame = np.full((1440, 3200, 3), 20, dtype=np.uint8)
        right_frame[:, 2900:3200] = 200
        anav_r = _AnchorNav([(right_frame, []), (right_frame, [OcrItem(900, 650, 80, 30, "BOOST"), OcrItem(1100, 650, 80, 30, "游玩")])])

        def _has_next_right_only(canon):
            return bool(float(canon[:, -100:].mean()) > 100.0)

        tapped_pts.clear()
        with (
            mock.patch("holodreams_auto.mobile_games.cooking.safe_pointer_tap", side_effect=_rec_tap),
            mock.patch("holodreams_auto.mobile_games.cooking.sleep_cancelable", return_value=False),
        ):
            ok_r, _, _, _ = _settle_after_round(
                nav=anav_r,
                touch=anav_r.touch,
                model=_DummyCookModel(),
                has_next_button_fn=_has_next_right_only,
                will_continue=True,
                stop=threading.Event(),
                timeout_s=10.0,
            )
        self.assertTrue(ok_r)
        self.assertEqual(tapped_pts[0], wide_point(DEFAULT_NEXT_BTN_XY, 3200, 1440, anchor="right"))

        # 4C) _prepare_and_enter_round：非大厅且 center_has_next=True -> anchor="center"
        class _EnterPlayingModel:
            device = "android_ort"

            def __init__(self) -> None:
                self.calls = 0

            def normalize(self, im):
                return cv2.resize(im, (1536, 864)), 0, 1.0

            @property
            def screen_state(self):
                m = self

                class _SS:
                    @staticmethod
                    def classify(_c):
                        m.calls += 1
                        return {"phase": "unknown" if m.calls <= 1 else "playing"}

                return _SS

        anav_p = _AnchorNav([(center_frame, []), (center_frame, [])])
        tapped_pts.clear()
        with (
            mock.patch("holodreams_auto.mobile_games.cooking.safe_pointer_tap", side_effect=_rec_tap),
            mock.patch("holodreams_auto.mobile_games.cooking.sleep_cancelable", return_value=False),
        ):
            ok_p, _, _ = _prepare_and_enter_round(
                nav=anav_p,
                touch=anav_p.touch,
                model=_EnterPlayingModel(),
                has_next_button_fn=_has_next_center_only,
                zero_stamina=False,
                boost_verified_state={"zero_verified": True},
                stop=threading.Event(),
                timeout_s=10.0,
            )
        self.assertTrue(ok_p)
        self.assertEqual(tapped_pts[0], exp_center_pt)

    def test_android_board_webp_bitmapfactory_fallback_and_summary_counts(self) -> None:
        """K60 自动点面板 2 项回归：Chaquopy 无 libwebp 时 BitmapFactory 解码并缓存 PNG，以及 _execute_board_spec 双返回结构统计。"""
        import types
        from holodreams_auto import android_entry
        from holodreams_auto.board_optimizer import (
            ConnectCardSlot,
            _decode_image_bytes_bgr,
            fetch_connect_card_thumb,
        )
        from holodreams_auto.config import Config

        # 1) 构造真 PNG 字节与伪 WebP 字节；模拟 cv2.imdecode 对 WebP 返回 None、对 PNG 正常返回
        sample_img = np.zeros((32, 32, 3), dtype=np.uint8)
        sample_img[:, :] = (40, 120, 220)
        ok_enc, png_buf = cv2.imencode(".png", sample_img)
        self.assertTrue(ok_enc)
        real_png_bytes = png_buf.tobytes()
        self.assertEqual(real_png_bytes[0], 0x89)
        fake_webp_bytes = b"RIFF\x20\x00\x00\x00WEBPFAKEPAYLOAD"

        # 构造带负值 signed Java byte（例如 0x89 -> -119）的 mock Chaquopy android.graphics / java.io
        signed_java_png = [b - 256 if b >= 128 else b for b in real_png_bytes]
        self.assertEqual(signed_java_png[0], -119)
        recycled = [0]

        class _FakeBaos:
            def __init__(self) -> None:
                self._data: list[int] = []

            def toByteArray(self) -> list[int]:
                return list(self._data)

        class _FakeCompressFormat:
            PNG = "PNG"

        class _FakeBitmap:
            CompressFormat = _FakeCompressFormat

            def compress(self, fmt, quality, baos) -> bool:
                assert fmt == "PNG" and quality == 100
                baos._data = list(signed_java_png)
                return True

            def recycle(self) -> None:
                recycled[0] += 1

        class _FakeBitmapFactory:
            @staticmethod
            def decodeByteArray(data, offset, length):
                if bytes(data)[offset : offset + length] == fake_webp_bytes:
                    return _FakeBitmap()
                return None

        mod_android = types.ModuleType("android")
        mod_graphics = types.ModuleType("android.graphics")
        mod_graphics.Bitmap = _FakeBitmap  # type: ignore[attr-defined]
        mod_graphics.BitmapFactory = _FakeBitmapFactory  # type: ignore[attr-defined]
        mod_android.graphics = mod_graphics  # type: ignore[attr-defined]

        mod_java = types.ModuleType("java")
        mod_java_io = types.ModuleType("java.io")
        mod_java_io.ByteArrayOutputStream = _FakeBaos  # type: ignore[attr-defined]
        mod_java.io = mod_java_io  # type: ignore[attr-defined]

        orig_imdecode = cv2.imdecode

        def _fake_imdecode(buf, flags):
            raw = bytes(buf)
            if raw.startswith(b"RIFF"):
                return None
            return orig_imdecode(buf, flags)

        class _FakeResp:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_content(self, chunk_size: int = 65536):
                yield fake_webp_bytes

        fake_mods = {
            "android": mod_android,
            "android.graphics": mod_graphics,
            "java": mod_java,
            "java.io": mod_java_io,
        }
        with mock.patch.dict(sys.modules, fake_mods), mock.patch(
            "holodreams_auto.board_optimizer.cv2.imdecode", side_effect=_fake_imdecode
        ):
            decoded = _decode_image_bytes_bgr(fake_webp_bytes)
            self.assertIsNotNone(decoded)
            assert decoded is not None
            self.assertEqual(decoded.shape, (32, 32, 3))
            self.assertEqual(tuple(int(x) for x in decoded[16, 16]), (40, 120, 220))
            self.assertEqual(recycled[0], 1)

            with tempfile.TemporaryDirectory() as td:
                slot = ConnectCardSlot(
                    col=0,
                    row=0,
                    card_id="00015-5-uniq-0067-00",
                    card_url="https://cdn.holodori.dev/assets/assetbundles/img_card_thumb_00015-5-uniq-0067-00/img_card_thumb_00015-5-uniq-0067-00.webp",
                )
                with mock.patch("holodreams_auto.board_optimizer.requests.get", return_value=_FakeResp()):
                    thumb = fetch_connect_card_thumb(slot, cache_dir=td)
                self.assertIsNotNone(thumb)
                assert thumb is not None
                self.assertEqual(thumb.shape, (32, 32, 3))
                cached_png = Path(td) / "00015-5-uniq-0067-00.png"
                self.assertTrue(cached_png.is_file())
                self.assertEqual(cached_png.read_bytes()[:4], b"\x89PNG")
                self.assertEqual(recycled[0], 2)

                # 缓存写入失败时也不丢弃已解码成功的 img
                with (
                    mock.patch("holodreams_auto.board_optimizer.requests.get", return_value=_FakeResp()),
                    mock.patch("holodreams_auto.board_optimizer._atomic_write_bytes", side_effect=PermissionError("ro")),
                ):
                    slot2 = ConnectCardSlot(
                        col=7,
                        row=0,
                        card_id="00014-5-uniq-0013-00",
                        card_url="https://cdn.holodori.dev/assets/assetbundles/img_card_thumb_00014-5-uniq-0013-00/img_card_thumb_00014-5-uniq-0013-00.webp",
                    )
                    thumb2 = fetch_connect_card_thumb(slot2, cache_dir=td)
                    self.assertIsNotNone(thumb2)

        # 2) _execute_board_spec：reconcile=False（按成员分桶返回，无报告文件）与 reconcile=True（带 summary 与真实报告）
        with tempfile.TemporaryDirectory() as td_b:
            missing_report = Path(td_b) / "board_audit_report.json"
            logs_normal: list[str] = []
            spec_normal = {
                "summary_in": {"member_count": 2, "total_resets": 3, "total_unlocks": 9, "total_connect_cards": 4},
                "report_path": missing_report,
                "run_cfg": Config(),
                "plan": object(),
                "fast_path": True,
                "dry_run": False,
                "reconcile": False,
                "equip_connect_cards": True,
                "skip_if_matched": True,
            }
            per_member_ret = {
                "Hoshimachi Suisei": {"resets": 1, "unlocks": 4, "connect_cards": 2},
                "Sakura Miko": {"resets": 2, "unlocks": 5, "connect_cards": 2},
            }
            with mock.patch("holodreams_auto.board_optimizer.run_board_plan", return_value=per_member_ret):
                android_entry._execute_board_spec(
                    spec_normal,
                    threading.Event(),
                    lambda _lvl, msg: logs_normal.append(msg),
                )
            final_normal = logs_normal[-1]
            self.assertEqual(final_normal, "自动点面板已完成：执行重置=3，解锁=9，连结卡=4")
            self.assertNotIn("board_audit_report.json", final_normal)

            real_report = Path(td_b) / "board_audit_report.json"
            real_report.write_text("{}", encoding="utf-8")
            logs_rec: list[str] = []
            spec_rec = dict(spec_normal, reconcile=True, report_path=real_report)
            summary_ret = {
                "summary": {"resets_clicked": 2, "unlocks_clicked": 6, "connect_cards": 3},
                "members": {},
            }
            with mock.patch("holodreams_auto.board_optimizer.run_board_plan", return_value=summary_ret):
                android_entry._execute_board_spec(
                    spec_rec,
                    threading.Event(),
                    lambda _lvl, msg: logs_rec.append(msg),
                )
            self.assertEqual(
                logs_rec[-1],
                "自动点面板已完成：执行重置=2，解锁=6，连结卡=3（报告=board_audit_report.json）",
            )

    def test_multi_difficulty_16x9_lb_cost_slide_in_refresh_and_roi(self) -> None:
        """16:9 共同演出难度页：首帧滑入未读出 ×3 时先刷新 1 帧复检跳过充能设定；×0/×3 不被左界截断且不误读右侧礼物 ×17。"""
        import numpy as np

        from holodreams_auto.config import Config
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen
        from holodreams_auto.result_reader import OcrItem

        frm = np.full((720, 1280, 3), 80, dtype=np.uint8)
        frm[0:240, 0:240] = 220  # std > 5.0
        # 在 16:9 (560, 654) 处绘制橙红火焰钮（r>=200, 65<=g<=175, b<=85）
        frm[638:670, 544:576] = (40, 110, 235)

        base_items = [
            OcrItem(554, 22, 178, 26, "正在选择难度"),
            OcrItem(1066, 42, 63, 24, "10/10"),
            OcrItem(936, 668, 72, 22, "EXPERT"),
            OcrItem(1129, 642, 48, 25, "决定"),
        ]
        settled_items = [*base_items, OcrItem(505, 593, 120, 26, "×3|×17")]

        class _SlideInMultiNav(GameNavigator):
            def __init__(self) -> None:
                class _Src:
                    size = (1280, 720)

                    @staticmethod
                    def grab():
                        return frm.copy(), 0.0

                class _Ocr:
                    @staticmethod
                    def read(_frame):
                        return list(settled_items)

                    @staticmethod
                    def read_text(_frame, _roi):
                        return ""

                super().__init__(Config(), source=_Src(), touch=None, ocr=_Ocr())
                self._frame = frm.copy()
                self._items = list(base_items)
                self.last_screen = Screen.MULTI_DIFFICULTY
                self._last_look_ts = 1e18
                self.taps: list[str] = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, _point, label: str = "") -> None:
                self.taps.append(label)

        nav = _SlideInMultiNav()
        used = nav.set_boost_cost(3)
        self.assertEqual(used, 3)
        self.assertEqual(nav.taps, [], f"首帧滑入过渡刷新复检已读到 ×3，不应点开充能设定：{nav.taps}")

        nav_roi = GameNavigator(Config(), source=None, touch=None, ocr=None)
        nav_roi.last_screen = Screen.MULTI_DIFFICULTY
        nav_roi._frame = frm.copy()
        nav_roi._items = [*base_items, OcrItem(554, 593, 32, 24, "×0")]
        self.assertEqual(nav_roi._displayed_lb_cost(), (0, False))

        nav_roi._items = [*base_items, OcrItem(552, 593, 32, 24, "×3"), OcrItem(585, 593, 40, 24, "×17")]
        self.assertEqual(nav_roi._displayed_lb_cost(), (3, False))

        nav_roi._items = [*base_items, OcrItem(585, 593, 40, 24, "×17")]
        self.assertEqual(nav_roi._displayed_lb_cost(), (None, False))


if __name__ == "__main__":
    unittest.main()
