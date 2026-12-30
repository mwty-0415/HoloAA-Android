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

    def test_batch_c_mobile_minigames_pure_python_engines_and_zero_diamond_guard(self) -> None:
        """批次 C：移动端纯净 Python 小游戏（猜高低/自动钓鱼/浮排大战）决策、求解器、触点释放与 0 钻石拦截。"""
        from holodreams_auto.config import Config
        from holodreams_auto.mobile_minigames import (
            HighLowEngine,
            PukaFightSolver,
            decide_fishing_hold,
            detect_fishing_bar_state,
            detect_puka_board,
            parse_card_rank,
            run_mobile_fishing,
            run_mobile_high_low,
            run_mobile_puka_fight,
        )
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen, wide_roi
        from holodreams_auto.result_reader import OcrItem

        # 1) 猜高低概率决策引擎（牌面解析、极值必选、Joker 规则、记牌与止盈）
        self.assertEqual(parse_card_rank("A"), 14)
        self.assertEqual(parse_card_rank("10"), 10)
        self.assertEqual(parse_card_rank("JOKER"), 15)
        eng = HighLowEngine(strategy="balanced", include_jokers=1)
        self.assertEqual(eng.decide(2, current_coins=0, max_coins=20000).action, "high")
        self.assertEqual(eng.decide(15, current_coins=0, max_coins=20000).action, "low")
        self.assertEqual(eng.decide(7, current_coins=25000, max_coins=20000).action, "cashout")
        # 记牌：把所有 2..7 记完后，当前 8 必然选 high
        for r in range(2, 8):
            for _ in range(4):
                eng.record_seen(r)
        self.assertEqual(eng.decide(8, current_coins=0, max_coins=20000).action, "high")

        # 猜高低 0 钻石拦截验证
        class _DangerMiniNav(GameNavigator):
            def __init__(self, items_seq) -> None:
                super().__init__(Config(), source=None, touch=_DummyTouch(), ocr=None)  # type: ignore[arg-type]
                self._frame = np.zeros((720, 1600, 3), dtype=np.uint8)
                self._seq = list(items_seq)
                self._idx = 0
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, what: str = "") -> None:
                self.taps.append(((int(point[0]), int(point[1])), what))

            def look(self, still_ok: bool = False):
                its = self._seq[min(self._idx, len(self._seq) - 1)]
                self._idx += 1
                self._items = its
                self.last_screen = Screen.UNKNOWN
                return Screen.UNKNOWN, its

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

        hl_danger = _DangerMiniNav(
            [[OcrItem(520, 320, 240, 30, "消耗红色钻石继续"), OcrItem(440, 540, 90, 30, "取消")]]
        )
        hl_res = run_mobile_high_low(hl_danger, auto_nav=False)
        self.assertTrue(hl_res["danger_blocked"])
        self.assertTrue(any("安全取消付费提示" in lbl for _, lbl in hl_danger.taps))
        self.assertGreaterEqual(hl_danger.touch.released, 1)

        # 2) 自动钓鱼：20:9 张力条视觉检测 + 前瞻控条 + 完整抛竿/咬钩/结算循环与触点释放
        bar_frm = np.zeros((720, 1600, 3), dtype=np.uint8)
        rx, ry, rw, rh = wide_roi((360, 560, 560, 95), 1600, 720, anchor="center")
        bx0, by0 = round(rx * 1600 / 1280), round(ry)
        bx1, by1 = round((rx + rw) * 1600 / 1280), round(ry + rh)
        bw = bx1 - bx0
        # 绿色安全区放在 [0.55..0.80]，白色游标放在 0.25（在目标左侧，应按住）
        bar_frm[by0 + 15 : by1 - 15, bx0 + int(bw * 0.55) : bx0 + int(bw * 0.80)] = (80, 230, 60)
        bar_frm[by0 + 10 : by1 - 10, bx0 + int(bw * 0.24) : bx0 + int(bw * 0.26)] = (255, 255, 255)
        bar_st = detect_fishing_bar_state(bar_frm)
        self.assertTrue(bar_st.active)
        self.assertLess(bar_st.cursor, bar_st.zone_low)
        self.assertTrue(decide_fishing_hold(bar_st, lead=0.20))

        class _FishNav(GameNavigator):
            def __init__(self) -> None:
                self._dummy_touch = _DummyTouch()
                self._src_frames = [bar_frm, np.zeros((720, 1600, 3), dtype=np.uint8)]
                self._src_idx = 0
                super().__init__(Config(), source=self, touch=self._dummy_touch, ocr=None)  # type: ignore[arg-type]
                self.size = (1600, 720)
                self._frame = np.zeros((720, 1600, 3), dtype=np.uint8)
                self.step = 0
                self.taps: list[str] = []

            def grab(self):
                f = self._src_frames[min(self._src_idx, len(self._src_frames) - 1)]
                self._src_idx += 1
                return f, time.perf_counter()

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, what: str = "") -> None:
                self.taps.append(what)

            def look(self, still_ok: bool = False):
                self.step += 1
                if self.step == 1:
                    self._frame = np.zeros((720, 1600, 3), dtype=np.uint8)
                    its = [OcrItem(1040, 570, 90, 30, "抛竿")]
                elif self.step == 2:
                    self._frame = np.zeros((720, 1600, 3), dtype=np.uint8)
                    its = [OcrItem(600, 260, 100, 30, "咬钩")]
                else:
                    self._frame = np.zeros((720, 1600, 3), dtype=np.uint8)
                    its = [OcrItem(580, 260, 120, 30, "钓到了"), OcrItem(600, 600, 90, 30, "继续")]
                self._items = its
                self.last_screen = Screen.UNKNOWN
                return Screen.UNKNOWN, its

        fnav = _FishNav()
        fres = run_mobile_fishing(fnav, once=True, auto_nav=False, fps=60)
        self.assertEqual(fres["catches"], 1)
        self.assertEqual(fres["streak"], 1)
        self.assertIn("移动钓鱼·抛竿", fnav.taps)
        self.assertIn("移动钓鱼·咬钩提竿", fnav.taps)
        self.assertIn("移动钓鱼·结算继续", fnav.taps)
        self.assertGreaterEqual(fnav._dummy_touch.downs, 1)
        self.assertGreaterEqual(fnav._dummy_touch.released, 1)

        # 3) 浮排大战：3×4 与 4×4 纯 Python 求解器（必胜、必堵、胜负判定、<120ms）与盘面视觉识别
        s34 = PukaFightSolver(3, 4)
        # 3×4 第一行已有两枚我方棋子 (0,0),(0,1)，必胜落子应为 (0,2)
        b_win34 = (1, 1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0)
        t0 = time.perf_counter()
        mv_w34 = s34.best_move(b_win34, player=1)
        self.assertEqual(mv_w34, (0, 2))
        self.assertLess(time.perf_counter() - t0, 0.12)
        self.assertEqual(s34.check_winner(s34.apply_move(b_win34, 2, 1)), 1)

        # 3×4 敌方第二行两连 (-1,-1,0,0)，我方无一步胜，必须堵在 (1,2)
        b_blk34 = (1, 0, 0, 0, -1, -1, 0, 0, 0, 0, 0, 0)
        self.assertEqual(s34.best_move(b_blk34, player=1), (1, 2))

        # 4×4 求解器：主对角线 3 连必胜落 (3,3) 且耗时 < 120ms
        s44 = PukaFightSolver(4, 4)
        b_win44 = (
            1, 0, 0, -1,
            0, 1, 0, -1,
            0, 0, 1, 0,
            0, 0, 0, 0,
        )
        t1 = time.perf_counter()
        self.assertEqual(s44.best_move(b_win44, player=1), (3, 3))
        self.assertLess(time.perf_counter() - t1, 0.12)

        # 4×4 20:9 宽屏盘面视觉识别
        puka_frm = np.full((720, 1600, 3), 35, dtype=np.uint8)
        prx, pry, prw, prh = wide_roi((300, 120, 680, 480), 1600, 720, anchor="center")
        # 在 (0,0) 绘蓝色我方棋子，(0,1) 绘红色敌方棋子
        c00_x = round((prx + prw / 8.0) * 1600 / 1280)
        c00_y = round(pry + prh / 8.0)
        c01_x = round((prx + 3.0 * prw / 8.0) * 1600 / 1280)
        cv2.circle(puka_frm, (c00_x, c00_y), 26, (235, 160, 30), -1)  # BGR 蓝
        cv2.circle(puka_frm, (c01_x, c00_y), 26, (30, 40, 235), -1)  # BGR 红
        det_b = detect_puka_board(puka_frm, board_size="4x4")
        self.assertIsNotNone(det_b)
        assert det_b is not None
        self.assertEqual(det_b.board[0], 1)
        self.assertEqual(det_b.board[1], -1)
        self.assertEqual(det_b.board[2], 0)

        puka_danger = _DangerMiniNav(
            [[OcrItem(520, 320, 220, 30, "购买钻石入场券"), OcrItem(440, 540, 90, 30, "取消")]]
        )
        pres = run_mobile_puka_fight(puka_danger, once=True, auto_nav=False)
        self.assertTrue(pres["danger_blocked"])
        self.assertGreaterEqual(puka_danger.touch.released, 1)


if __name__ == "__main__":
    unittest.main()
