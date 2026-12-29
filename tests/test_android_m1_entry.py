"""里程碑 M1 单元测试：android_entry.py 运行时入口 + android/ 工程与 CI 静态体检。"""

from __future__ import annotations

import array
import hashlib
import json
import sys
import tempfile
import threading
import time
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import yaml

from holodreams_auto import android_entry
from holodreams_auto.config import load_config
from holodreams_auto.device.android_local import (
    ANDROID_TOUCH_OP_DOWN,
    ANDROID_TOUCH_OP_UP,
    AndroidLocalSource,
    decode_touch_batch,
    get_android_local_host,
    unregister_android_local_host,
)
from holodreams_auto.player.chart import BpmPoint, Chart, SlideNote, SlidePoint, SpeedPoint, TapNote
from holodreams_auto.player.guard import DESIGN_W, PAUSE_POS, life_bar_roi_rect, load_template

REPO_ROOT = Path(__file__).resolve().parent.parent


class _MockAndroidHost:
    def __init__(self, width: int = 1600, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.batches: list[bytes] = []
        self._rgba = np.zeros((height, width, 4), dtype=np.uint8).tobytes()

    def get_frame_size(self) -> tuple[int, int]:
        return (self.width, self.height)

    def grab_frame(self):
        time.sleep(0.008)
        return (self._rgba, self.width, self.height, "RGBA", time.perf_counter())

    def touch_flush_batch(self, payload: bytes) -> None:
        self.batches.append(bytes(payload))

    def app_running(self, _pkg: str) -> bool:
        return True

    def app_in_front(self, _pkg: str) -> bool:
        return True

    def get_capture_fps(self) -> float:
        return 119.5


class TestAndroidM1EntryAndProject(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_sys_path = list(sys.path)
        android_entry.stop_play(timeout_s=2.0)
        unregister_android_local_host()

    def tearDown(self) -> None:
        android_entry.stop_play(timeout_s=2.0)
        unregister_android_local_host()
        sys.path[:] = self._orig_sys_path

    def test_init_runtime_config_persistence_and_core_override_validation(self) -> None:
        host = _MockAndroidHost()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) 无热更目录时正常初始化，创建 data/charts 与默认 android_local config.yaml
            res = json.loads(android_entry.init_runtime(str(root), host))
            self.assertTrue(res["ok"])
            registered = get_android_local_host()
            self.assertIsInstance(registered, android_entry._HostAdapter)
            self.assertIs(registered._raw, host)
            self.assertFalse(res["override"]["active"])
            self.assertTrue((root / "data" / "charts").is_dir())
            cfg_path = root / "config.yaml"
            self.assertTrue(cfg_path.is_file())
            cfg = load_config(cfg_path)
            self.assertEqual(cfg.device.backend, "android_local")
            self.assertAlmostEqual(cfg.play.chart_offset_ms, -20.0, places=5)

            # 2) update_offset 持久化到 config.yaml 并同步 get_status
            up = json.loads(android_entry.update_offset(-26.5))
            self.assertTrue(up["ok"])
            self.assertAlmostEqual(up["offset_ms"], -26.5, places=5)
            self.assertAlmostEqual(load_config(cfg_path).play.chart_offset_ms, -26.5, places=5)
            st = json.loads(android_entry.get_status())
            self.assertFalse(st["running"])
            self.assertAlmostEqual(st["offset_ms"], -26.5, places=5)

            # 3) 合法 core_override 热更包校验通过并置入 sys.path[0]
            ov_root = root / "core_override"
            ov_pkg = ov_root / "holodreams_auto"
            ov_pkg.mkdir(parents=True, exist_ok=True)
            init_bytes = b'__version__ = "0.1.0-hotfix"\n'
            (ov_pkg / "__init__.py").write_bytes(init_bytes)
            manifest = {
                "version": "0.1.0-hotfix",
                "min_apk_api_version": 1,
                "file_count": 1,
                "files_sha256": {
                    "holodreams_auto/__init__.py": hashlib.sha256(init_bytes).hexdigest(),
                },
            }
            (ov_root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            res_ov = json.loads(android_entry.init_runtime(str(root), host))
            self.assertTrue(res_ov["ok"])
            self.assertTrue(res_ov["override"]["active"])
            self.assertEqual(sys.path[0], str(ov_root.resolve()))

            # 4) SHA-256 篡改时拒绝激活热更目录
            sys.path[:] = self._orig_sys_path
            (ov_pkg / "__init__.py").write_bytes(b"tampered = True\n")
            res_bad = json.loads(android_entry.init_runtime(str(root), host))
            self.assertTrue(res_bad["ok"])
            self.assertFalse(res_bad["override"]["active"])
            self.assertIn("sha256_mismatch", res_bad["override"]["reason"])
            self.assertNotIn(str(ov_root.resolve()), sys.path)

            # 5) 路径穿越 manifest 拒绝激活
            bad_manifest = {
                "version": "0.1.0-evil",
                "min_apk_api_version": 1,
                "file_count": 1,
                "files_sha256": {
                    "../config.yaml": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
                },
            }
            (ov_root / "manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
            res_trav = json.loads(android_entry.init_runtime(str(root), host))
            self.assertFalse(res_trav["override"]["active"])
            self.assertIn("path_traversal", res_trav["override"]["reason"])

    def test_list_songs_cached_and_offline_refresh_fallback(self) -> None:
        host = _MockAndroidHost()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            android_entry.init_runtime(str(root), host)
            idx_file = root / "data" / "charts" / "song_index.json"
            sample_idx = {
                "version": 1,
                "count": 2,
                "songs": {
                    "m0075": {
                        "music_id": "m0075",
                        "titles": {"chs": "BIBBIDIBA", "eng": "BIBBIDIBA", "jpn": "ビビデバ"},
                        "difficulties": {"easy": {}, "hard": {}, "expert": {}},
                    },
                    "m0369": {
                        "music_id": "m0369",
                        "titles": {"chs": "怪宴奇观", "eng": "KaienSpectacle", "jpn": "怪宴スペクタクル"},
                        "difficulties": {"normal": {}, "expert": {}},
                    },
                },
            }
            idx_file.write_text(json.dumps(sample_idx, ensure_ascii=False), encoding="utf-8")

            songs = json.loads(android_entry.list_songs(refresh=False))
            self.assertEqual([s["music_id"] for s in songs], ["m0075", "m0369"])
            self.assertEqual(songs[0]["title"], "BIBBIDIBA")
            self.assertIn("ビビデバ", songs[0]["aliases"])
            self.assertEqual(songs[0]["difficulties"], ["easy", "hard", "expert"])

            # 无网刷新失败时优雅回退本地缓存
            with mock.patch("holodreams_auto.android_entry.refresh_song_index", side_effect=OSError("offline")):
                songs_fb = json.loads(android_entry.list_songs(refresh=True))
                self.assertEqual(len(songs_fb), 2)

    def test_start_standalone_play_and_stop_play_with_logs_and_release_all(self) -> None:
        host = _MockAndroidHost(width=1600, height=720)
        synth_chart = Chart(
            music_id="m_m1_test",
            difficulty="expert",
            score_level=25,
            measure_count=4,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=[TapNote(beat=1.0, time_s=0.5, lane=2, width=2, is_flick=False)],
            slides=[
                SlideNote(
                    channel=0,
                    is_critical=False,
                    points=[
                        SlidePoint(beat=2.0, time_s=1.0, lane=6, width=2, kind="start"),
                        SlidePoint(beat=3.0, time_s=1.5, lane=6, width=2, kind="end"),
                    ],
                )
            ],
        )

        logs: list[tuple[str, str]] = []
        entered_run = threading.Event()
        captured_run_kwargs: list[dict[str, object]] = []

        def _fake_player_run(self_player, source, *, stop=None, **kwargs):
            captured_run_kwargs.append(dict(kwargs))
            # 模拟按下 1 根手指后等待停止信号，验证退出时 release_all() 干净释放
            self_player.backend.down(0, 400, 580)
            self_player.backend.flush()
            entered_run.set()
            if stop is not None:
                stop.wait(2.0)
            from holodreams_auto.player.chart_player import ChartPlayStats

            return ChartPlayStats(
                frames=30,
                fps=120.0,
                actions_sent=4,
                actions_total=10,
                actions_skipped_late=0,
                max_late_ms=1.2,
                mean_late_ms=0.3,
                exit_reason="completed",
                sync_summary={
                    "locked": True,
                    "abs_err_p50_ms": 0.85,
                    "signed_median_ms": -0.15,
                    "first_lock_lead_ms": 88.0,
                },
            )

        with tempfile.TemporaryDirectory() as tmp:
            android_entry.init_runtime(tmp, host)
            with (
                mock.patch("holodreams_auto.android_entry.load_chart", return_value=synth_chart),
                mock.patch("holodreams_auto.android_entry.load_template", return_value=None),
                mock.patch("holodreams_auto.android_entry.ChartPlayer.run", new=_fake_player_run),
            ):
                start_res = json.loads(
                    android_entry.start_standalone_play(
                        song_query="m_m1_test",
                        difficulty="expert",
                        offset_ms=-22.0,
                        note_speed=10.5,
                        loop_mode=True,
                        log_callback=lambda lvl, msg: logs.append((lvl, msg)),
                    )
                )
                self.assertTrue(start_res["ok"])
                self.assertTrue(entered_run.wait(timeout=3.0))

                # 运行中再次启动应被安全拒绝
                dup_res = json.loads(android_entry.start_standalone_play("m_m1_test"))
                self.assertFalse(dup_res["ok"])

                stop_res = json.loads(android_entry.stop_play(timeout_s=3.0))
                self.assertTrue(stop_res["ok"])
                self.assertTrue(stop_res["stopped"])

            st = json.loads(android_entry.get_status())
            self.assertFalse(st["running"])
            self.assertAlmostEqual(st["offset_ms"], -22.0, places=5)
            # 校验向 player.run() 透传 M1.7 低抖动调优参数
            self.assertEqual(len(captured_run_kwargs), 1)
            run_kw = captured_run_kwargs[0]
            self.assertAlmostEqual(float(run_kw["guard_lost_s"]), 3.5, places=6)
            self.assertIs(run_kw["raise_visual_priority"], False)
            self.assertAlmostEqual(float(run_kw["post_lock_yield_s"]), 0.016, places=6)
            self.assertIs(run_kw["disable_gc"], True)

            # 校验关键日志均已实时回调（含退出原因与 4/10 总动作进度）
            joined_logs = "\n".join(msg for _, msg in logs)
            self.assertIn("谱面就绪：m_m1_test", joined_logs)
            self.assertIn("第 1 局结束（completed）：锁拍=是", joined_logs)
            self.assertIn("动作=4/10（跳过=0）", joined_logs)
            self.assertIn("硬件截帧=119.5FPS", joined_logs)
            self.assertIn("对拍p50=0.85ms / 中位=-0.15ms", joined_logs)
            self.assertIn("单机打歌已停止", joined_logs)
            # 校验手指 0 既有 DOWN 也有退出 release_all() 补发的 UP
            all_evs = [ev for b in host.batches for ev in decode_touch_batch(b)]
            self.assertTrue(any(ev[0] == ANDROID_TOUCH_OP_DOWN and ev[1] == 0 for ev in all_evs))
            self.assertTrue(any(ev[0] == ANDROID_TOUCH_OP_UP and ev[1] == 0 for ev in all_evs))

    def test_android_project_static_audit_and_workflow_yaml(self) -> None:
        android_root = REPO_ROOT / "android"
        self.assertTrue((android_root / "settings.gradle.kts").is_file())
        self.assertTrue((android_root / "build.gradle.kts").is_file())
        self.assertTrue((android_root / "gradle.properties").is_file())

        root_gradle = (android_root / "build.gradle.kts").read_text(encoding="utf-8")
        self.assertIn('id("com.android.application") version "8.7.3"', root_gradle)
        self.assertIn('id("org.jetbrains.kotlin.android") version "2.0.21"', root_gradle)
        self.assertIn('id("com.chaquo.python") version "17.2.0"', root_gradle)

        app_gradle = (android_root / "app" / "build.gradle.kts").read_text(encoding="utf-8")
        for token in (
            'namespace = "dev.holoaa.app"',
            'applicationId = "dev.holoaa.app"',
            "compileSdk = 35",
            "minSdk = 30",
            "targetSdk = 34",
            '"arm64-v8a"',
            "aidl = true",
            "viewBinding = true",
            'version = "3.10"',
            "chaquopy.buildPython",
            "syncCorePython",
            "device/pc_win32.py",
            "device/mumu_ipc.py",
            "gui.py",
            "corner_popup.py",
            "play_pause.png",
            'into("assets")',
            'it.name != "syncCorePython"',
            'it.name.contains("Python", ignoreCase = true)',
            "dev.rikka.shizuku:api:13.1.5",
            "dev.rikka.shizuku:provider:13.1.5",
            "org.lsposed.hiddenapibypass:hiddenapibypass:4.3",
            "com.microsoft.onnxruntime:onnxruntime-android:1.20.0",
            'install("numpy")',
            'install("opencv-python-headless")',
            'install("PyYAML")',
            'install("requests")',
        ):
            self.assertIn(token, app_gradle, f"app/build.gradle.kts 缺少关键配置: {token}")

        # AndroidManifest.xml 合法性 + mediaProjection 前台服务 + ShizukuProvider + Theme.HoloAA
        manifest_path = android_root / "app" / "src" / "main" / "AndroidManifest.xml"
        manifest_txt = manifest_path.read_text(encoding="utf-8")
        ET.fromstring(manifest_txt)
        for token in (
            "FOREGROUND_SERVICE_MEDIA_PROJECTION",
            "SYSTEM_ALERT_WINDOW",
            "POST_NOTIFICATIONS",
            "<queries>",
            'android:name="moe.shizuku.privileged.api"',
            'android:theme="@style/Theme.HoloAA"',
            'android:foregroundServiceType="mediaProjection"',
            "rikka.shizuku.ShizukuProvider",
            "${applicationId}.shizuku",
            ".ui.MainActivity",
            ".ui.BoardWebViewActivity",
            ".ui.FloatingControlService",
            ".capture.ScreenCaptureService",
        ):
            self.assertIn(token, manifest_txt, f"AndroidManifest.xml 缺少声明: {token}")

        # 主题与品牌文案校验
        themes_txt = (android_root / "app" / "src" / "main" / "res" / "values" / "themes.xml").read_text(encoding="utf-8")
        self.assertIn("Theme.HoloAA", themes_txt)
        strings_txt = (android_root / "app" / "src" / "main" / "res" / "values" / "strings.xml").read_text(encoding="utf-8")
        self.assertIn(">HoloAA<", strings_txt)
        self.assertIn("HoloAA (M1 独立单机版)", strings_txt)
        self.assertFalse((android_root / "app" / "src" / "main" / "java" / "dev" / "holodreams").exists())
        self.assertFalse((android_root / "app" / "src" / "main" / "aidl" / "dev" / "holodreams").exists())

        # AIDL 协议完整性
        aidl_txt = (
            android_root / "app" / "src" / "main" / "aidl" / "dev" / "holoaa" / "app" / "ITouchInjectorService.aidl"
        ).read_text(encoding="utf-8")
        self.assertIn("package dev.holoaa.app;", aidl_txt)
        for sig in ("dispatchBatch", "releaseAll", "isAlive", "destroy"):
            self.assertIn(sig, aidl_txt)

        # TouchInjectorService：HiddenApiBypass + 双路径反射 + 6 字节小端协议 + recycle()
        injector_txt = (
            android_root
            / "app"
            / "src"
            / "main"
            / "java"
            / "dev"
            / "holoaa"
            / "app"
            / "shizuku"
            / "TouchInjectorService.kt"
        ).read_text(encoding="utf-8")
        for token in (
            "package dev.holoaa.app.shizuku",
            "HiddenApiBypass.addHiddenApiExemptions",
            "android.hardware.input.InputManagerGlobal",
            "InputManager::class.java",
            "injectInputEvent",
            "ByteOrder.LITTLE_ENDIAN",
            "ACTION_POINTER_DOWN",
            "ACTION_POINTER_UP",
            "MotionEvent.ACTION_UP",
            "0.0f",
            "c.pressure =",
            "SOURCE_TOUCHSCREEN",
            "event.recycle()",
            "override fun releaseAll()",
        ):
            self.assertIn(token, injector_txt, f"TouchInjectorService.kt 缺少关键逻辑: {token}")

        # ShizukuTouchClient：dispatchBatch 热路径绝不再调用 isConnected()（避免 3x Binder IPC 抖动）
        client_txt = (
            android_root
            / "app"
            / "src"
            / "main"
            / "java"
            / "dev"
            / "holoaa"
            / "app"
            / "shizuku"
            / "ShizukuTouchClient.kt"
        ).read_text(encoding="utf-8")
        self.assertIn("fun isConnected(): Boolean", client_txt)
        disp_start = client_txt.index("fun dispatchBatch(")
        disp_end = client_txt.index("fun releaseAll()", disp_start)
        dispatch_body = client_txt[disp_start:disp_end]
        self.assertNotIn("isConnected()", dispatch_body, "dispatchBatch 热路径不得调用 isConnected()")
        self.assertIn("if (svc == null)", dispatch_body)

        # ScreenCaptureService 与 AndroidHostBridge：必须使用 System.nanoTime()（CLOCK_MONOTONIC）而非 elapsedRealtimeNanos()
        cap_txt = (
            android_root
            / "app"
            / "src"
            / "main"
            / "java"
            / "dev"
            / "holoaa"
            / "app"
            / "capture"
            / "ScreenCaptureService.kt"
        ).read_text(encoding="utf-8")
        for token in (
            "package dev.holoaa.app.capture",
            "MediaProjection.Callback",
            "FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION",
            "ImageReader.newInstance(capW, capH, PixelFormat.RGBA_8888, 3)",
            "Process.THREAD_PRIORITY_DISPLAY",
            "frontBuffer",
            "backBuffer",
            "frameSeq",
            "notifyAll()",
            "fun grabRegion(",
            "fun grabRect(",
            "fun getCaptureFps()",
            "onProjectionStoppedListener",
            "rowStride",
            "image.close()",
            "System.nanoTime()",
        ):
            self.assertIn(token, cap_txt, f"ScreenCaptureService.kt 缺少关键逻辑: {token}")
        self.assertNotIn("elapsedRealtimeNanos", cap_txt)

        bridge_txt = (
            android_root
            / "app"
            / "src"
            / "main"
            / "java"
            / "dev"
            / "holoaa"
            / "app"
            / "bridge"
            / "AndroidHostBridge.kt"
        ).read_text(encoding="utf-8")
        self.assertIn("package dev.holoaa.app.bridge", bridge_txt)
        self.assertIn("System.nanoTime()", bridge_txt)
        for token in (
            "lastRegionSeq",
            "fun grab_region(",
            "fun grab_rect(",
            "ScreenCaptureService.grabRegion(",
            "ScreenCaptureService.grabRect(",
            "fun set_current_thread_high_priority(",
            "THREAD_PRIORITY_URGENT_AUDIO",
            "fun get_capture_fps()",
            "fun addLogListener(",
            "fun removeLogListener(",
            "fun getRecentLogsText()",
            "fun recordLog(",
            "fun clearLogs()",
            "截屏权限被系统录屏或其他应用抢占",
            "AndroidOnnxOcrRunner",
            "fun isOcrReady()",
            "fun testOcrOnce()",
            "autoDetect: Boolean = false",
            "fun ort_ocr_status()",
            "fun ort_run_det(",
            "fun ort_run_rec_ctc(",
            "fun startAutoTask(",
            "fun getBoardExtractorJs()",
            "fun saveBoardPlanJson(",
            "fun getSavedBoardPlanSummary()",
            "fun startBoardOptimize(",
            "CoreHotUpdater.prepareOverrideForPythonBoot",
            "CoreHotUpdater.markPythonBootSucceeded",
            "CoreHotUpdater.rollbackToBuiltin",
            'py.getModule("sys").get("path")!!.callAttr("insert", 0, overridePath)',
        ):
            self.assertIn(token, bridge_txt, f"AndroidHostBridge.kt 缺少 M1.5/M2/M2-C 逻辑: {token}")
        self.assertNotIn("elapsedRealtimeNanos", bridge_txt)
        self.assertNotIn('builtins.callAttr("eval"', bridge_txt)
        self.assertNotIn("eval(", bridge_txt)
        self.assertNotIn("import com.chaquo.python.PyObject", bridge_txt)

        # CoreHotUpdater：M2-C 一键热更新器安全白名单、路径防穿越与 .booting 崩溃自救静态体检
        hot_updater_txt = (
            android_root
            / "app"
            / "src"
            / "main"
            / "java"
            / "dev"
            / "holoaa"
            / "app"
            / "update"
            / "CoreHotUpdater.kt"
        ).read_text(encoding="utf-8")
        for token in (
            "package dev.holoaa.app.update",
            "https://github.com/mwty-0415/HoloAA-Android/releases/download/core-latest/",
            "githubusercontent.com",
            "MAX_BUNDLE_BYTES",
            'BOOTING_SENTINEL = ".booting"',
            "fun checkUpdate(",
            "fun downloadAndInstall(",
            "fun rollbackToBuiltin(",
            "fun prepareOverrideForPythonBoot(",
            "fun markPythonBootSucceeded(",
            "canonicalFile",
        ):
            self.assertIn(token, hot_updater_txt, f"CoreHotUpdater.kt 缺少关键安全逻辑: {token}")

        # AndroidOnnxOcrRunner：原生 ONNX Runtime 推理器静态体检
        ocr_runner_txt = (
            android_root
            / "app"
            / "src"
            / "main"
            / "java"
            / "dev"
            / "holoaa"
            / "app"
            / "ocr"
            / "AndroidOnnxOcrRunner.kt"
        ).read_text(encoding="utf-8")
        for token in (
            "package dev.holoaa.app.ocr",
            "OrtEnvironment.getEnvironment()",
            "OrtSession.SessionOptions()",
            "setIntraOpNumThreads(2)",
            "OptLevel.ALL_OPT",
            "fun ortOcrStatus()",
            "fun ortRunDet(",
            "fun ortRunRecCtc(",
            "fun close()",
        ):
            self.assertIn(token, ocr_runner_txt, f"AndroidOnnxOcrRunner.kt 缺少关键逻辑: {token}")

        # MainActivity / FloatingControlService 与布局/文案：Shizuku 引导、日志复制、自动识曲开关与测一次识屏
        main_act_txt = (
            android_root
            / "app"
            / "src"
            / "main"
            / "java"
            / "dev"
            / "holoaa"
            / "app"
            / "ui"
            / "MainActivity.kt"
        ).read_text(encoding="utf-8")
        for token in (
            "moe.shizuku.privileged.api",
            "https://shizuku.rikka.app/zh-hans/download/",
            "getLaunchIntentForPackage",
            "btnOpenOrDownloadShizuku",
            "Intent.ACTION_VIEW",
            "ClipboardManager",
            "btnCopyLogs",
            "btnClearLogs",
            "getRecentLogsText",
            "addLogListener",
            "removeLogListener",
            "txtCaptureWarning",
            "btnTestOcr",
            "switchAutoDetect",
            "EXTRA_AUTO_DETECT",
            "bridge.isOcrReady()",
            "bridge.testOcrOnce()",
            "OCR: ",
            "BoardWebViewActivity",
            "spinnerTaskMode",
            "EXTRA_TASK_MODE",
            "EXTRA_TASK_PAYLOAD_JSON",
            "btnOpenBoardWebview",
            "btnImportBoardClipboard",
            "bridge.saveBoardPlanJson",
            "bridge.getSavedBoardPlanSummary",
            'lbOptions.indexOf("自动")',
            'taskMode == "clear_boost" && lbSel == "0"',
            "spinnerApsDifficulties",
            "全难度 (EASY~EXPERT)",
            "CoreHotUpdater",
            "btnCheckHotUpdate",
            "btnRollbackCore",
            "cardModeDaily",
            "cardModeMulti",
            "multi_grade",
            "multi_party",
        ):
            self.assertIn(token, main_act_txt, f"MainActivity.kt 缺少关键逻辑: {token}")

        # BoardWebViewActivity 与布局：域名白名单、受控 JS 桥、轮询 __HOLO_BOARD_JSON、文件选择与下载导出
        board_web_txt = (
            android_root
            / "app"
            / "src"
            / "main"
            / "java"
            / "dev"
            / "holoaa"
            / "app"
            / "ui"
            / "BoardWebViewActivity.kt"
        ).read_text(encoding="utf-8")
        for token in (
            "https://holodori.best/tools/optimizer",
            "holodori.best",
            "www.holodori.best",
            "@JavascriptInterface",
            "HoloBoardBridge",
            "__HOLO_BOARD_JSON",
            "bridge.getBoardExtractorJs()",
            "bridge.saveBoardPlanJson(",
            "onShowFileChooser",
            "ACTION_OPEN_DOCUMENT",
            "setDownloadListener",
            "DownloadManager",
            "MediaStore.Downloads",
            "onFileDownloaded",
        ):
            self.assertIn(token, board_web_txt, f"BoardWebViewActivity.kt 缺少关键逻辑: {token}")

        board_layout_txt = (
            android_root / "app" / "src" / "main" / "res" / "layout" / "activity_board_webview.xml"
        ).read_text(encoding="utf-8")
        ET.fromstring(board_layout_txt)
        for token in ("web_board", "btn_board_back", "btn_board_refresh", "btn_board_extract", "txt_board_web_status"):
            self.assertIn(token, board_layout_txt, f"activity_board_webview.xml 缺少元素: {token}")

        floating_txt = (
            android_root
            / "app"
            / "src"
            / "main"
            / "java"
            / "dev"
            / "holoaa"
            / "app"
            / "ui"
            / "FloatingControlService.kt"
        ).read_text(encoding="utf-8")
        for token in (
            "EXTRA_AUTO_DETECT",
            "EXTRA_TASK_MODE",
            "EXTRA_TASK_PAYLOAD_JSON",
            "autoDetect = autoDetect",
            "自动识曲中",
            "bridge.startAutoTask(",
            "bridge.startBoardOptimize(",
            "autoCollapse = true",
            "setCollapsed(true)",
            '"daily"',
            '"multi_grade"',
            '"multi_party"',
        ):
            self.assertIn(token, floating_txt, f"FloatingControlService.kt 缺少多模式逻辑: {token}")

        layout_txt = (android_root / "app" / "src" / "main" / "res" / "layout" / "activity_main.xml").read_text(
            encoding="utf-8"
        )
        ET.fromstring(layout_txt)
        for token in (
            "btn_open_or_download_shizuku",
            "@string/label_offset_ms",
            "@string/label_note_speed",
            "txt_capture_warning",
            "btn_copy_logs",
            "btn_clear_logs",
            "switch_auto_detect",
            "btn_test_ocr",
            "card_hot_update",
            "txt_core_status",
            "btn_check_hot_update",
            "btn_rollback_core",
            "spinner_task_mode",
            "card_mode_standalone",
            "card_mode_farm",
            "card_mode_aps",
            "spinner_aps_difficulties",
            "card_mode_board",
            "card_mode_daily",
            "switch_daily_park",
            "switch_daily_capsule",
            "switch_daily_missions",
            "switch_daily_pass",
            "switch_daily_event",
            "switch_daily_shop",
            "switch_daily_gifts",
            "card_mode_multi",
            "spinner_multi_room_type",
            "spinner_multi_difficulty",
            "spinner_multi_lb_cost",
            "btn_open_board_webview",
            "btn_import_board_clipboard",
        ):
            self.assertIn(token, layout_txt, f"activity_main.xml 缺少界面元素: {token}")
        self.assertNotIn("edit_aps_difficulties", layout_txt)
        for token in (
            "偏移(ms):",
            "流速:",
            "下载 / 打开 Shizuku",
            "https://shizuku.rikka.app/zh-hans/download/",
            "复制日志",
            "清空日志",
            "自动识曲（免手选曲）",
            "测一次识屏",
        ):
            self.assertIn(token, strings_txt, f"strings.xml 缺少引导文案: {token}")

        # .gitignore 排除 OCR 二进制模型目录
        gitignore_txt = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("android/app/src/main/assets/ocr/", gitignore_txt)

        # GitHub Actions workflow YAML 语法与步骤校验（含 OCR 模型缓存与拉取）
        wf_path = REPO_ROOT / ".github" / "workflows" / "android-apk.yml"
        self.assertTrue(wf_path.is_file())
        wf_txt = wf_path.read_text(encoding="utf-8")
        wf_data = yaml.safe_load(wf_txt)
        self.assertIsInstance(wf_data, dict)
        self.assertIn("jobs", wf_data)
        self.assertIn("8.11.1", wf_txt)
        self.assertIn("build_core_bundle.py --verify-imports", wf_txt)
        self.assertIn("actions/cache@v4", wf_txt)
        self.assertIn("holodreams_auto/ocr_models.py", wf_txt)
        self.assertIn("android/app/src/main/assets/ocr", wf_txt)
        self.assertIn("assembleDebug", wf_txt)
        self.assertIn("app-debug.apk", wf_txt)
        self.assertIn("holoaa-android-m1-artifacts", wf_txt)
        self.assertIn("holoaa-core-bundle.zip", wf_txt)
        self.assertIn("dist/core-latest.json", wf_txt)
        self.assertEqual(wf_data.get("permissions", {}).get("contents"), "write")
        self.assertIn("Publish Core Hot-Update Bundle (core-latest release)", wf_txt)
        self.assertIn("gh release view core-latest", wf_txt)
        self.assertIn("gh release upload core-latest", wf_txt)
        self.assertIn("gh release create core-latest", wf_txt)

    def test_host_adapter_signed_java_byte_array_and_clock_domain_guard(self) -> None:
        """校验 _HostAdapter 零拷贝解码有符号 int8 数组（含 -128..-1）与异常时钟戳自动拉回 perf_counter()。"""

        class _NoBufferSignedSeq:
            """模拟不实现 buffer 协议的有符号 Java byte[] 序列。"""

            def __init__(self, vals: list[int]) -> None:
                self._vals = vals

            def __len__(self) -> int:
                return len(self._vals)

            def __getitem__(self, idx: int) -> int:
                return self._vals[idx]

            def __iter__(self):
                return iter(self._vals)

        # 2x2 RGBA 帧：像素值为 RGBA=(128, 255, 0, 255) -> 有符号 int8 为 (-128, -1, 0, -1)
        signed_vals = [-128, -1, 0, -1] * 4
        buf_jarray = array.array("b", signed_vals)
        seq_jarray = _NoBufferSignedSeq(signed_vals)

        for label, payload, bad_ts in (
            ("buffer_protocol_signed_int8", buf_jarray, time.perf_counter() + 7200.0),
            ("sequence_fallback_signed_int8", seq_jarray, -5.0),
        ):
            raw_host = type(
                "_RawJavaHost",
                (),
                {
                    "get_frame_size": lambda self: [2, 2],
                    "grab_frame": lambda self, p=payload, t=bad_ts: [p, 2, 2, "RGBA", t],
                },
            )()
            adapter = android_entry._HostAdapter(raw_host)
            t_before = time.perf_counter()
            out_buf, w, h, fmt, ts = adapter.grab_frame()
            t_after = time.perf_counter()

            self.assertEqual((w, h, fmt), (2, 2, "RGBA"), label)
            self.assertIsInstance(out_buf, np.ndarray, label)
            self.assertEqual(out_buf.dtype, np.uint8, label)
            self.assertEqual(out_buf[:4].tolist(), [128, 255, 0, 255], label)
            # 异常时钟域（+7200s 或 <=0）已被拉回当前 time.perf_counter()
            self.assertGreaterEqual(ts, t_before - 1e-3, label)
            self.assertLessEqual(ts, t_after + 1e-3, label)

            # 进一步贯通 AndroidLocalSource.grab()：RGBA(128,255,0,255) -> BGR(0,255,128)
            bgr, src_ts = AndroidLocalSource(adapter).grab()
            self.assertEqual(bgr.shape, (2, 2, 3), label)
            self.assertEqual(tuple(int(v) for v in bgr[0, 0]), (0, 255, 128), label)
            self.assertGreaterEqual(src_ts, t_before - 1e-3, label)

        # 合法时钟戳（与 perf_counter() 差值 <= 1.0s）保持原值不变
        good_ts = time.perf_counter() - 0.05
        raw_ok = type(
            "_RawOkHost",
            (),
            {"grab_frame": lambda self: [buf_jarray, 2, 2, "RGBA", good_ts]},
        )()
        _, _, _, _, kept_ts = android_entry._HostAdapter(raw_ok).grab_frame()
        self.assertAlmostEqual(kept_ts, good_ts, places=6)

    def test_start_standalone_play_waits_for_hud_pause_and_life_bar(self) -> None:
        """校验 wait_for_hud=True 时先等待暂停键+血条就绪，且连打一局结束后等暂停键消失再进入下局。"""
        tpl = load_template()
        self.assertIsNotNone(tpl, "仓库应存在 resource/image/play_pause.png 模板")
        assert tpl is not None

        w, h = 1600, 720
        blank_bgr = np.full((h, w, 3), 20, dtype=np.uint8)
        hud_bgr = blank_bgr.copy()
        th, tw = tpl.shape[:2]
        # 20:9 (1600x720, scale=1.0) 下暂停键右锚位置与满血亮血条
        px = round(w - (DESIGN_W - PAUSE_POS[0]))
        py = PAUSE_POS[1]
        hud_bgr[py : py + th, px : px + tw] = tpl
        lx, ly, lw, lh = life_bar_roi_rect(w, h)
        hud_bgr[ly : ly + lh, lx : lx + lw] = (235, 235, 235)

        blank_rgba = cv2.cvtColor(blank_bgr, cv2.COLOR_BGR2RGBA).tobytes()
        hud_rgba = cv2.cvtColor(hud_bgr, cv2.COLOR_BGR2RGBA).tobytes()

        frame_state = {"mode": "blank", "grabs": 0}

        class _HudSeqHost(_MockAndroidHost):
            def grab_frame(self):
                frame_state["grabs"] += 1
                buf = hud_rgba if frame_state["mode"] == "hud" else blank_rgba
                return (buf, w, h, "RGBA", time.perf_counter())

        host = _HudSeqHost(width=w, height=h)
        synth_chart = Chart(
            music_id="m_hud_wait",
            difficulty="expert",
            score_level=24,
            measure_count=4,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=[TapNote(beat=1.0, time_s=0.5, lane=2, width=2, is_flick=False)],
            slides=[],
        )

        logs: list[tuple[str, str]] = []
        run_calls = {"count": 0}
        first_run_started = threading.Event()
        second_run_started = threading.Event()

        def _fake_player_run(self_player, source, *, stop=None, **_kwargs):
            run_calls["count"] += 1
            if run_calls["count"] == 1:
                first_run_started.set()
            elif run_calls["count"] == 2:
                second_run_started.set()
                if stop is not None:
                    stop.wait(1.0)
            from holodreams_auto.player.chart_player import ChartPlayStats

            return ChartPlayStats(
                frames=10,
                fps=60.0,
                actions_sent=1,
                actions_skipped_late=0,
                max_late_ms=0.5,
                mean_late_ms=0.1,
                sync_summary={"locked": True},
            )

        with tempfile.TemporaryDirectory() as tmp:
            android_entry.init_runtime(tmp, host)
            with (
                mock.patch("holodreams_auto.android_entry.load_chart", return_value=synth_chart),
                mock.patch("holodreams_auto.android_entry.ChartPlayer.run", new=_fake_player_run),
            ):
                res = json.loads(
                    android_entry.start_standalone_play(
                        song_query="m_hud_wait",
                        difficulty="expert",
                        offset_ms=-20.0,
                        note_speed=10.0,
                        loop_mode=True,
                        log_callback=lambda lvl, msg: logs.append((lvl, msg)),
                        wait_for_hud=True,
                    )
                )
                self.assertTrue(res["ok"])

                # 1) 纯黑非打歌帧期间必须处于等待状态，不提前启动 ChartPlayer.run
                time.sleep(0.25)
                self.assertEqual(run_calls["count"], 0)
                self.assertTrue(any("等待进入打歌界面" in msg for _, msg in logs))

                # 2) 切到带暂停键 + 血条的打歌帧，立即进入第 1 局
                frame_state["mode"] = "hud"
                self.assertTrue(first_run_started.wait(timeout=2.0))

                # 3) 第 1 局结束后若暂停键仍在（未离开本局），不应直接开第 2 局
                time.sleep(0.35)
                self.assertEqual(run_calls["count"], 1)

                # 4) 切回非打歌帧（暂停键消失），随后再切回打歌帧 -> 进入第 2 局
                frame_state["mode"] = "blank"
                time.sleep(0.35)
                frame_state["mode"] = "hud"
                self.assertTrue(second_run_started.wait(timeout=2.5))
                self.assertEqual(run_calls["count"], 2)

                stop_res = json.loads(android_entry.stop_play(timeout_s=3.0))
                self.assertTrue(stop_res["ok"])
                self.assertTrue(stop_res["stopped"])

    def test_emit_log_supports_non_callable_kotlin_listener_with_onLog(self) -> None:
        """校验 _emit_log 兼容带 onLog(level, msg) 方法的非 callable Java/Kotlin 监听器对象。"""
        received: list[tuple[str, str]] = []

        class _KotlinLogListener:
            def onLog(self, level: str, message: str) -> None:
                received.append((level, message))

        listener = _KotlinLogListener()
        self.assertFalse(callable(listener))

        android_entry._emit_log(listener, "info", "锁拍成功 p50=0.8ms")
        android_entry._emit_log(listener, "ERROR", "测试异常回调")
        self.assertEqual(
            received,
            [
                ("INFO", "锁拍成功 p50=0.8ms"),
                ("ERROR", "测试异常回调"),
            ],
        )

    def test_init_runtime_wraps_custom_kotlin_module_host_and_preserves_missing_batch_fallback(self) -> None:
        """校验自定义模块名（如 dev.holoaa.app.bridge）的宿主统一走 _HostAdapter 并正确解码 int8 jarray。"""
        signed_vals = [-128, -1, 0, -1] * 4  # 2x2 RGBA=(128,255,0,255) -> BGR=(0,255,128)
        buf_jarray = array.array("b", signed_vals)

        _KotlinBridgeClass = type(
            "AndroidHostBridge",
            (),
            {
                "__module__": "dev.holoaa.app.bridge",
                "get_frame_size": lambda self: array.array("i", [2, 2]),
                "grab_frame": lambda self: [buf_jarray, 2, 2, "RGBA", time.perf_counter() + 3600.0],
                "touch_flush_batch": lambda self, payload: None,
            },
        )
        kotlin_host = _KotlinBridgeClass()

        with tempfile.TemporaryDirectory() as tmp:
            res = json.loads(android_entry.init_runtime(tmp, kotlin_host))
            self.assertTrue(res["ok"])
            reg = get_android_local_host()
            self.assertIsInstance(reg, android_entry._HostAdapter)
            self.assertIs(reg._raw, kotlin_host)

            src = AndroidLocalSource(reg)
            self.assertEqual(src.size, (2, 2))
            t0 = time.perf_counter()
            bgr, ts = src.grab()
            t1 = time.perf_counter()
            self.assertEqual(bgr.shape, (2, 2, 3))
            self.assertEqual(bgr.dtype, np.uint8)
            self.assertEqual(tuple(int(v) for v in bgr[0, 0]), (0, 255, 128))
            self.assertGreaterEqual(ts, t0 - 1e-3)
            self.assertLessEqual(ts, t1 + 1e-3)

            # 无 touch_flush_batch 的宿主经 _HostAdapter 包装后不得伪造该方法（保留逐条回退能力）
            _NoBatchHost = type(
                "NoBatchHost",
                (),
                {
                    "__module__": "dev.holoaa.app.bridge",
                    "get_frame_size": lambda self: [2, 2],
                    "grab_frame": lambda self: [buf_jarray, 2, 2, "RGBA", time.perf_counter()],
                },
            )
            adapted_nb = android_entry._wrap_host_if_needed(_NoBatchHost())
            self.assertIsNone(getattr(adapted_nb, "touch_flush_batch", None))
            self.assertIsNone(getattr(adapted_nb, "grab_region", None))
            self.assertIsNone(getattr(adapted_nb, "grab_rect", None))

    def test_host_adapter_normalizes_grab_region_and_grab_rect_signed_int8_and_clock(self) -> None:
        """校验 _HostAdapter 对 grab_region / grab_rect 同样执行有符号 int8 零拷贝与异常时钟域拉回。"""
        # 3x2 RGBA=(128, 255, 10, 255) -> int8=(-128, -1, 10, -1) -> BGR=(10, 255, 128)
        region_jarray = array.array("b", [-128, -1, 10, -1] * (3 * 2))
        # 2x1 RGBA=(200, 129, 254, 255) -> int8=(-56, -127, -2, -1) -> BGR=(254, 129, 200)
        rect_jarray = array.array("b", [-56, -127, -2, -1] * (2 * 1))
        good_ts = time.perf_counter() - 0.02

        _KotlinCropHost = type(
            "AndroidHostBridge",
            (),
            {
                "__module__": "dev.holoaa.app.bridge",
                "get_frame_size": lambda self: array.array("i", [3, 4]),
                "grab_frame": lambda self: [region_jarray, 3, 2, "RGBA", good_ts],
                "grab_region": lambda self, y0, y1: [region_jarray, 3, 2, "RGBA", time.perf_counter() + 5000.0],
                "grab_rect": lambda self, x, y, w, h: [rect_jarray, 2, 1, "RGBA", -10.0],
            },
        )
        adapter = android_entry._wrap_host_if_needed(_KotlinCropHost())
        src = AndroidLocalSource(adapter)

        t0 = time.perf_counter()
        reg_bgr, reg_ts = src.grab_region(1, 3)
        rect_bgr, rect_ts = src.grab_rect(0, 0, 2, 1)
        t1 = time.perf_counter()

        self.assertEqual(reg_bgr.shape, (2, 3, 3))
        self.assertEqual(tuple(int(v) for v in reg_bgr[0, 0]), (10, 255, 128))
        self.assertGreaterEqual(reg_ts, t0 - 1e-3)
        self.assertLessEqual(reg_ts, t1 + 1e-3)

        self.assertEqual(rect_bgr.shape, (1, 2, 3))
        self.assertEqual(tuple(int(v) for v in rect_bgr[0, 1]), (254, 129, 200))
        self.assertGreaterEqual(rect_ts, t0 - 1e-3)
        self.assertLessEqual(rect_ts, t1 + 1e-3)

    def test_song_detect_wide_unit_confirm_and_song_select_active_difficulty(self) -> None:
        """M2-A1：detect_song_and_difficulty_from_ocr 兼容 20:9 编队确认页与选曲页高亮难度。"""
        from holodreams_auto.nav.screens import SONG_DIFF_PILL_CENTERS, wide_x, wide_x_scale
        from holodreams_auto.nav.song_detect import detect_song_and_difficulty_from_ocr
        from holodreams_auto.result_reader import OcrItem

        with tempfile.TemporaryDirectory() as tmp:
            charts_dir = Path(tmp)
            idx = {
                "version": 1,
                "count": 2,
                "songs": {
                    "m0075": {
                        "music_id": "m0075",
                        "titles": {"chs": "BIBBIDIBA", "eng": "BIBBIDIBA", "jpn": "ビビデバ"},
                        "difficulties": {"easy": {}, "normal": {}, "hard": {}, "expert": {}},
                    },
                    "m0369": {
                        "music_id": "m0369",
                        "titles": {"chs": "怪宴奇观", "eng": "KaienSpectacle", "jpn": "怪宴スペクタクル"},
                        "difficulties": {"easy": {}, "normal": {}, "hard": {}, "expert": {}},
                    },
                },
            }
            (charts_dir / "song_index.json").write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")

            # 1) 20:9 UNIT_CONFIRM：仅出现单个难度 HARD + 曲名 BIBBIDIBA
            uc_items = [
                OcrItem(140.0, 28.0, 200.0, 32.0, "BIBBIDIBA"),
                OcrItem(380.0, 28.0, 80.0, 28.0, "HARD"),
                OcrItem(920.0, 620.0, 140.0, 40.0, "开始演出"),
            ]
            hit_uc = detect_song_and_difficulty_from_ocr(uc_items, cache_dir=charts_dir)
            self.assertIsNotNone(hit_uc)
            assert hit_uc is not None
            self.assertEqual(hit_uc[0], "m0075")
            self.assertEqual(hit_uc[2], "BIBBIDIBA")
            self.assertEqual(hit_uc[3], "hard")

            # 2) 20:9 (1600x720) SONG_SELECT：底部 4 个难度同时出现，亮白椭圆高亮落在 HARD
            fw, fh = 1600, 720
            frm = np.full((fh, fw, 3), 30, dtype=np.uint8)
            sx = wide_x_scale(fw, fh)
            hard_cx, hard_cy = wide_x(SONG_DIFF_PILL_CENTERS["hard"][0], fw, fh, anchor="right"), SONG_DIFF_PILL_CENTERS["hard"][1]
            # 在 HARD 椭圆区涂满亮白像素（设计坐标 -> 像素坐标）
            px_scale_x = fw / 1280.0
            px0 = int(round((hard_cx - 32.0 * sx) * px_scale_x))
            px1 = int(round((hard_cx + 32.0 * sx) * px_scale_x))
            py0 = int(round(hard_cy - 18.0))
            py1 = int(round(hard_cy + 26.0))
            frm[py0:py1, px0:px1] = (255, 255, 255)

            ss_items = [
                OcrItem(220.0, 210.0, 240.0, 36.0, "KaienSpectacle"),
                OcrItem(wide_x(SONG_DIFF_PILL_CENTERS["easy"][0], fw, fh, anchor="right") - 20.0, 648.0, 40.0, 20.0, "EASY"),
                OcrItem(wide_x(SONG_DIFF_PILL_CENTERS["normal"][0], fw, fh, anchor="right") - 24.0, 648.0, 48.0, 20.0, "NORMAL"),
                OcrItem(hard_cx - 20.0, 648.0, 40.0, 20.0, "HARD"),
                OcrItem(wide_x(SONG_DIFF_PILL_CENTERS["expert"][0], fw, fh, anchor="right") - 24.0, 648.0, 48.0, 20.0, "EXPERT"),
            ]
            hit_ss = detect_song_and_difficulty_from_ocr(ss_items, cache_dir=charts_dir, frame=frm)
            self.assertIsNotNone(hit_ss)
            assert hit_ss is not None
            self.assertEqual(hit_ss[0], "m0369")
            self.assertEqual(hit_ss[3], "hard")

    def test_auto_detect_standalone_play_retry_hot_switch_vision_fallback_and_test_ocr_once(self) -> None:
        """M2-A1：auto_detect=True 支持空曲名自动识曲、重来续谱、切歌热切换、无谱回退视觉与 test_ocr_once()。"""
        tpl = load_template()
        self.assertIsNotNone(tpl)
        assert tpl is not None

        w, h = 1600, 720
        blank_bgr = np.full((h, w, 3), 20, dtype=np.uint8)
        hud_bgr = blank_bgr.copy()
        th, tw = tpl.shape[:2]
        px = round(w - (DESIGN_W - PAUSE_POS[0]))
        py = PAUSE_POS[1]
        hud_bgr[py : py + th, px : px + tw] = tpl
        lx, ly, lw, lh = life_bar_roi_rect(w, h)
        hud_bgr[ly : ly + lh, lx : lx + lw] = (235, 235, 235)

        blank_rgba = cv2.cvtColor(blank_bgr, cv2.COLOR_BGR2RGBA).tobytes()
        hud_rgba = cv2.cvtColor(hud_bgr, cv2.COLOR_BGR2RGBA).tobytes()

        state = {"screen": "song_a", "ocr_items": []}

        class _AutoDetectHost(_MockAndroidHost):
            def grab_frame(self):
                buf = hud_rgba if state["screen"] == "hud" else blank_rgba
                return (buf, w, h, "RGBA", time.perf_counter())

            def ocr_read(self, _bgr_bytes: bytes, fw: int, fh: int, _roi):
                sx = fw / 1280.0
                if state["screen"] == "song_a":
                    return [
                        {"x": 140 * sx, "y": 28, "w": 200 * sx, "h": 30, "text": "BIBBIDIBA"},
                        {"x": 380 * sx, "y": 28, "w": 80 * sx, "h": 28, "text": "EXPERT"},
                    ]
                if state["screen"] == "song_b":
                    return [
                        {"x": 140 * sx, "y": 28, "w": 200 * sx, "h": 30, "text": "怪宴奇观"},
                        {"x": 380 * sx, "y": 28, "w": 80 * sx, "h": 28, "text": "HARD"},
                    ]
                return []

        def _make_chart(mid: str, diff: str) -> Chart:
            return Chart(
                music_id=mid,
                difficulty=diff,
                score_level=25,
                measure_count=4,
                wave_offset_s=0.0,
                base_bpm=120.0,
                bpms=[BpmPoint(0.0, 120.0, 0.0)],
                speeds=[SpeedPoint(0.0, 1.0, 0.0)],
                taps=[TapNote(1.0, 0.5, 2, 2, False)],
                slides=[],
            )

        charts_by_key = {
            ("m0075", "expert"): _make_chart("m0075", "expert"),
            ("m0369", "hard"): _make_chart("m0369", "hard"),
        }

        host = _AutoDetectHost(width=w, height=h)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            init_res = json.loads(android_entry.init_runtime(str(root), host))
            self.assertTrue(init_res["ok"])
            self.assertTrue(init_res["ocr_ready"])

            idx_file = root / "data" / "charts" / "song_index.json"
            idx_file.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "count": 2,
                        "songs": {
                            "m0075": {
                                "music_id": "m0075",
                                "titles": {"chs": "BIBBIDIBA", "eng": "BIBBIDIBA", "jpn": "ビビデバ"},
                                "difficulties": {"expert": {}},
                            },
                            "m0369": {
                                "music_id": "m0369",
                                "titles": {"chs": "怪宴奇观", "eng": "KaienSpectacle", "jpn": "怪宴スペクタクル"},
                                "difficulties": {"hard": {}},
                            },
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            # 1) test_ocr_once() 正确返回识别数量、耗时与命中曲目
            ocr_test = json.loads(android_entry.test_ocr_once())
            self.assertTrue(ocr_test["ok"])
            self.assertEqual(ocr_test["count"], 2)
            self.assertGreaterEqual(ocr_test["elapsed_ms"], 0.0)
            self.assertEqual(ocr_test["detected"], {"music_id": "m0075", "title": "BIBBIDIBA", "difficulty": "expert"})

            # 2) auto_detect=False 时仍拒绝空曲名（100% 向后兼容）
            reject_empty = json.loads(android_entry.start_standalone_play("", auto_detect=False))
            self.assertFalse(reject_empty["ok"])

            # 3) auto_detect=True：第 1 局自动锁定 m0075 -> 第 2 局「重来」续谱 m0075 -> 第 3 局切歌热切 m0369 [HARD]
            played: list[tuple[str, str]] = []
            round_events = [threading.Event(), threading.Event(), threading.Event()]
            logs: list[tuple[str, str]] = []

            def _fake_chart_run(self_player, source, *, stop=None, **_kwargs):
                idx_r = len(played)
                played.append((self_player.chart.music_id, self_player.chart.difficulty))
                if idx_r < len(round_events):
                    round_events[idx_r].set()
                from holodreams_auto.player.chart_player import ChartPlayStats

                return ChartPlayStats(
                    frames=12,
                    fps=60.0,
                    actions_sent=2,
                    actions_total=2,
                    actions_skipped_late=0,
                    exit_reason="completed",
                    sync_summary={"locked": True},
                )

            with (
                mock.patch(
                    "holodreams_auto.android_entry.load_chart",
                    side_effect=lambda mid, diff, **_kw: charts_by_key[(mid, diff)],
                ),
                mock.patch("holodreams_auto.android_entry.ChartPlayer.run", new=_fake_chart_run),
            ):
                res = json.loads(
                    android_entry.start_standalone_play(
                        song_query="",
                        difficulty="expert",
                        offset_ms=-20.0,
                        note_speed=10.0,
                        loop_mode=True,
                        log_callback=lambda lvl, msg: logs.append((lvl, msg)),
                        wait_for_hud=True,
                        auto_detect=True,
                    )
                )
                self.assertTrue(res["ok"])
                self.assertTrue(res["auto_detect"])

                # 等待自动识曲锁定 song_a (m0075) 后进第 1 局
                deadline = time.monotonic() + 2.5
                while time.monotonic() < deadline and not any("自动识曲锁定：《BIBBIDIBA》" in m for _, m in logs):
                    time.sleep(0.05)
                self.assertTrue(any("自动识曲锁定：《BIBBIDIBA》[EXPERT] (m0075)" in m for _, m in logs))

                state["screen"] = "hud"
                self.assertTrue(round_events[0].wait(timeout=2.5))

                # 第 1 局结束 -> 模拟点「重来」（暂停键短暂消失，无识曲新曲）-> 自动保留 m0075 打第 2 局
                state["screen"] = "blank"
                time.sleep(0.35)
                state["screen"] = "hud"
                self.assertTrue(round_events[1].wait(timeout=3.0))

                # 第 2 局结束 -> 退出到选曲页选中 song_b (m0369 HARD) -> 热切换打第 3 局
                state["screen"] = "song_b"
                deadline2 = time.monotonic() + 3.0
                while time.monotonic() < deadline2 and not any("自动识曲锁定：《怪宴奇观》" in m for _, m in logs):
                    time.sleep(0.05)
                self.assertTrue(any("自动识曲锁定：《怪宴奇观》[HARD] (m0369)" in m for _, m in logs))
                state["screen"] = "hud"
                self.assertTrue(round_events[2].wait(timeout=2.5))

                stop_res = json.loads(android_entry.stop_play(timeout_s=3.0))
                self.assertTrue(stop_res["ok"])

            self.assertEqual(played[:3], [("m0075", "expert"), ("m0075", "expert"), ("m0369", "hard")])

            # 4) 无识别进歌 HUD 时优雅回退 VisionPlayer，不崩溃不卡死
            state["screen"] = "hud"
            vision_ran = threading.Event()
            v_logs: list[tuple[str, str]] = []

            def _fake_vision_run(self_vp, source, *, stop=None, **_kwargs):
                vision_ran.set()
                from holodreams_auto.player.vision import VisionStats

                return VisionStats(frames=20, taps=3, flicks=1, holds=2, duration_s=0.333)

            with mock.patch("holodreams_auto.android_entry.VisionPlayer.run", new=_fake_vision_run):
                res_v = json.loads(
                    android_entry.start_standalone_play(
                        song_query="",
                        difficulty="expert",
                        loop_mode=False,
                        log_callback=lambda lvl, msg: v_logs.append((lvl, msg)),
                        wait_for_hud=True,
                        auto_detect=True,
                    )
                )
                self.assertTrue(res_v["ok"])
                self.assertTrue(vision_ran.wait(timeout=2.5))
                android_entry.stop_play(timeout_s=3.0)
            self.assertTrue(any("vision_fallback" in m for _, m in v_logs))

    def test_guard_load_template_falls_back_to_bundled_apk_asset(self) -> None:
        """M2-A2：当 TEMPLATE_PATH 缺失时，guard.load_template() 自动回退随包 assets/play_pause.png。"""
        from holodreams_auto.player import guard as guard_mod

        real_tpl = load_template()
        self.assertIsNotNone(real_tpl)
        assert real_tpl is not None
        ok_enc, png_bytes = cv2.imencode(".png", real_tpl)
        self.assertTrue(ok_enc)

        with tempfile.TemporaryDirectory() as tmp:
            fake_pkg_root = Path(tmp) / "holodreams_auto"
            fake_guard_py = fake_pkg_root / "player" / "guard.py"
            fake_asset = fake_pkg_root / "assets" / "play_pause.png"
            fake_guard_py.parent.mkdir(parents=True, exist_ok=True)
            fake_asset.parent.mkdir(parents=True, exist_ok=True)
            fake_asset.write_bytes(png_bytes.tobytes())

            missing_default = Path(tmp) / "missing_resource" / "play_pause.png"
            with (
                mock.patch.object(guard_mod, "TEMPLATE_PATH", missing_default),
                mock.patch.object(guard_mod, "__file__", str(fake_guard_py)),
            ):
                loaded = guard_mod.load_template(missing_default)
                self.assertIsNotNone(loaded)
                assert loaded is not None
                self.assertEqual(loaded.shape, real_tpl.shape)

                # 传入显式不存在的非默认路径时不得回退
                explicit_missing = Path(tmp) / "other_missing.png"
                self.assertIsNone(guard_mod.load_template(explicit_missing))

    def test_play_session_play_chart_android_local_vs_pc_tuning(self) -> None:
        """M2-A2：PlaySession.play_chart 在 android_local 下跳过外层提优并透传 M1.7 参数，PC 端保持原行为。"""
        from contextlib import contextmanager
        from holodreams_auto.config import Config
        from holodreams_auto.player.chart_player import ChartPlayStats
        from holodreams_auto.player.session import PlaySession

        synth_chart = Chart(
            music_id="m_sess_m2",
            difficulty="expert",
            score_level=26,
            measure_count=4,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(0.0, 120.0, 0.0)],
            speeds=[SpeedPoint(0.0, 1.0, 0.0)],
            taps=[TapNote(1.0, 0.5, 2, 2, False)],
            slides=[],
        )

        class _StubSource:
            size = (1600, 720)

            def grab(self):
                return np.zeros((720, 1600, 3), dtype=np.uint8), time.perf_counter()

        class _StubTouch:
            is_keyboard_lanes = False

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

        for backend_name in ("android_local", "pc"):
            cfg = Config()
            cfg.device.backend = backend_name
            cfg.play.guard_lost_s = 2.0
            prio_entered = {"count": 0}
            captured_kwargs: list[dict[str, object]] = []

            @contextmanager
            def _fake_prio():
                prio_entered["count"] += 1
                yield

            def _fake_run(self_cp, source, **kwargs):
                captured_kwargs.append(dict(kwargs))
                return ChartPlayStats(frames=10, fps=60.0, actions_sent=2, actions_total=2)

            with (
                mock.patch("holodreams_auto.player.session.raised_thread_priority", side_effect=_fake_prio),
                mock.patch("holodreams_auto.player.session.ChartPlayer.run", new=_fake_run),
            ):
                sess = PlaySession(cfg, _StubSource(), _StubTouch())  # type: ignore[arg-type]
                outcome = sess.play_chart("m_sess_m2", "expert", preloaded_chart=synth_chart)

            self.assertEqual(outcome.actual_method, "chart")
            self.assertEqual(len(captured_kwargs), 1)
            kw = captured_kwargs[0]
            if backend_name == "android_local":
                self.assertEqual(prio_entered["count"], 0, "android_local 不得进入外层 raised_thread_priority()")
                self.assertGreaterEqual(float(kw["guard_lost_s"]), 3.5)
                self.assertIs(kw["raise_visual_priority"], False)
                self.assertAlmostEqual(float(kw["post_lock_yield_s"]), 0.016, places=6)
                self.assertIs(kw["disable_gc"], True)
            else:
                self.assertEqual(prio_entered["count"], 1, "PC 端必须保留外层 raised_thread_priority()")
                self.assertAlmostEqual(float(kw["guard_lost_s"]), 2.0, places=6)
                self.assertNotIn("raise_visual_priority", kw)
                self.assertNotIn("post_lock_yield_s", kw)
                self.assertNotIn("disable_gc", kw)

    def test_start_auto_task_modes_validation_and_realtime_log_forwarding(self) -> None:
        """M2-A2：start_auto_task 覆盖 target_score / clear_boost / ap_s 参数校验、配置映射与日志实时转发。"""
        import logging as _logging

        class _OcrHost(_MockAndroidHost):
            def ocr_read(self, _bgr, _w, _h, _roi):
                return []

        host = _OcrHost(width=1600, height=720)
        with tempfile.TemporaryDirectory() as tmp:
            android_entry.init_runtime(tmp, host)

            # 1) 参数校验拦截
            self.assertFalse(json.loads(android_entry.start_auto_task("{bad json"))["ok"])
            self.assertFalse(json.loads(android_entry.start_auto_task(json.dumps({"mode": "unknown"})))["ok"])
            self.assertFalse(
                json.loads(android_entry.start_auto_task(json.dumps({"mode": "target_score", "target_score": 0})))["ok"]
            )
            self.assertFalse(
                json.loads(
                    android_entry.start_auto_task(json.dumps({"mode": "clear_boost", "difficulty": "master"}))
                )["ok"]
            )

            # 2) 三模式完整跑通并校验 Runner 配置与实时日志转发
            cases = [
                (
                    "target_score",
                    {
                        "mode": "target_score",
                        "target_score": "2,963,619",
                        "song": "BIBBIDIBA",
                        "difficulty": "expert",
                        "lb_cost": 0,
                        "runs": 5,
                        "offset_ms": -18.5,
                        "note_speed": 10.2,
                    },
                ),
                (
                    "clear_boost",
                    {
                        "mode": "clear_boost",
                        "difficulty": "hard",
                        "lb_auto": True,
                        "runs": 0,
                        "offset_ms": -19.0,
                        "note_speed": 10.0,
                    },
                ),
                (
                    "ap_s",
                    {
                        "mode": "ap_s",
                        "ap_s_target": "ap",
                        "ap_s_difficulties": "hard,expert",
                        "ap_s_max_retries": 3,
                        "ap_s_use_filter": False,
                        "lb_cost": 0,
                    },
                ),
            ]

            for expected_mode, payload in cases:
                captured_cfg: list[object] = []
                logs: list[tuple[str, str]] = []
                done_ev = threading.Event()
                status_while_running: list[dict[str, object]] = []

                class _FakeRunner:
                    def __init__(self, cfg, nav, session, store, stop=None) -> None:
                        captured_cfg.append(cfg)
                        self.last_ap_s_summary = "补打汇总：完成 2 局" if expected_mode == "ap_s" else ""

                    def run(self) -> int:
                        status_while_running.append(json.loads(android_entry.get_status()))
                        _logging.getLogger("holodreams_auto.runner").info("模拟核心日志：模式=%s 得分=3000000", expected_mode)
                        done_ev.set()
                        return 2

                with (
                    mock.patch("holodreams_auto.android_entry.make_navigator") as m_nav,
                    mock.patch("holodreams_auto.android_entry.PlaySession") as m_sess,
                    mock.patch("holodreams_auto.android_entry.Runner", new=_FakeRunner),
                ):
                    m_nav.return_value = mock.MagicMock(humanizer=None)
                    m_sess.return_value = mock.MagicMock()
                    res = json.loads(
                        android_entry.start_auto_task(
                            json.dumps(payload, ensure_ascii=False),
                            log_callback=lambda lvl, msg: logs.append((lvl, msg)),
                        )
                    )
                    self.assertTrue(res["ok"], f"{expected_mode} 启动失败: {res}")
                    self.assertEqual(res["mode"], expected_mode)
                    self.assertTrue(done_ev.wait(timeout=3.0))
                    stop_res = json.loads(android_entry.stop_play(timeout_s=3.0))
                    self.assertTrue(stop_res["ok"])

                self.assertEqual(len(captured_cfg), 1)
                rcfg = captured_cfg[0]
                self.assertEqual(rcfg.device.backend, "android_local")
                self.assertEqual(rcfg.play.mode, "chart")
                self.assertEqual(rcfg.game.play_method, "chart")
                self.assertFalse(rcfg.loop.auto_live)
                self.assertEqual(status_while_running[0]["mode"], expected_mode)
                self.assertEqual(json.loads(android_entry.get_status())["mode"], "")

                if expected_mode == "target_score":
                    self.assertEqual(rcfg.loop.target_score, 2963619)
                    self.assertEqual(rcfg.loop.song, "BIBBIDIBA")
                    self.assertEqual(rcfg.loop.runs, 5)
                    self.assertEqual(rcfg.game.lb_cost, 0)
                    self.assertAlmostEqual(rcfg.play.chart_offset_ms, -18.5, places=5)
                elif expected_mode == "clear_boost":
                    self.assertTrue(rcfg.loop.clear_boost)
                    self.assertTrue(rcfg.game.lb_auto)
                    self.assertIsNone(rcfg.game.lb_cost)
                    self.assertEqual(rcfg.game.difficulty, "hard")
                elif expected_mode == "ap_s":
                    self.assertEqual(rcfg.loop.ap_s_target, "ap")
                    self.assertEqual(rcfg.loop.ap_s_difficulties, "hard,expert")
                    self.assertEqual(rcfg.loop.ap_s_max_retries, 3)
                    self.assertFalse(rcfg.loop.ap_s_use_filter)
                    self.assertEqual(rcfg.game.lb_cost, 0)

                joined = "\n".join(msg for _, msg in logs)
                self.assertIn(f"模拟核心日志：模式={expected_mode} 得分=3000000", joined)
                self.assertIn("全自动任务已完成", joined)

    def test_board_optimizer_mobile_pipeline_and_ort_open_ocr_bridge(self) -> None:
        """M2-B：校验提取 JS、方案校验原子写盘、摘要读取、run_board_plan 调度及 ORT-only 宿主直连 open_ocr。"""
        import logging as _logging
        from holodreams_auto.context import open_ocr

        # 1) 提取 JS 含官方 window.__HOLO_BOARD_JSON 标记
        js = android_entry.get_board_extractor_js()
        self.assertTrue(len(js) > 200)
        self.assertIn("window.__HOLO_BOARD_JSON", js)

        class _OrtOnlyHost(_MockAndroidHost):
            def ort_ocr_status(self) -> str:
                return json.dumps({"ready": True, "keys_path": "", "error": ""})

            def ort_run_det(self, _inp: bytes, h: int, w: int):
                return np.zeros((h, w), dtype="<f4").tobytes()

            def ort_run_rec_ctc(self, _inp: bytes, b: int, h: int, w: int):
                return (np.zeros((b, 1), dtype="<i4").tobytes(), np.zeros((b, 1), dtype="<f4").tobytes(), b, 1)

        host = _OrtOnlyHost(width=1600, height=720)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            android_entry.init_runtime(str(root), host)

            # 校验 ORT-only 宿主经 _HostAdapter 包装后，context.open_ocr() 也能无报错直接拿到 AndroidLocalOcr（供 run_board_plan 使用）
            cfg_check = load_config(root / "config.yaml")
            ocr_via_ctx = open_ocr(cfg_check)
            self.assertIsNotNone(ocr_via_ctx)
            self.assertIsNotNone(getattr(ocr_via_ctx, "_rapid", None))

            # 2) 未保存前摘要返回 exists=False；直接启动报错
            empty_sum = json.loads(android_entry.get_saved_board_plan_summary())
            self.assertTrue(empty_sum["ok"])
            self.assertFalse(empty_sum["exists"])
            no_plan_start = json.loads(android_entry.start_board_optimize("{}"))
            self.assertFalse(no_plan_start["ok"])

            # 3) 非法或空成员 JSON 必须被拒绝
            self.assertFalse(json.loads(android_entry.save_board_plan_json_str("not json"))["ok"])
            self.assertFalse(json.loads(android_entry.save_board_plan_json_str('{"version":5,"members":[]}'))["ok"])

            # 4) 合法多成员方案原子写盘并返回准确摘要
            sample_plan_json = json.dumps(
                {
                    "version": 5,
                    "members": [
                        {
                            "member": "Hoshimachi Suisei",
                            "reset_nodes": [[1, 0]],
                            "unlock_nodes": [[0, 1], [0, 2]],
                            "target_unlocked": [[0, 1], [0, 2]],
                            "connect_cards": [{"slot": [0, 0], "card_id": "00014-5-uniq-0013-00"}],
                        }
                    ],
                },
                ensure_ascii=False,
            )
            saved = json.loads(android_entry.save_board_plan_json_str(sample_plan_json))
            self.assertTrue(saved["ok"])
            self.assertEqual(saved["member_count"], 1)
            self.assertEqual(saved["total_resets"], 1)
            self.assertEqual(saved["total_unlocks"], 2)
            self.assertEqual(saved["total_connect_cards"], 1)
            plan_file = root / "data" / "board_plans" / "latest_plan.json"
            self.assertTrue(plan_file.is_file())

            summary = json.loads(android_entry.get_saved_board_plan_summary())
            self.assertTrue(summary["ok"])
            self.assertTrue(summary["exists"])
            self.assertEqual(summary["members"][0]["member"], "Hoshimachi Suisei")

            # 5) start_board_optimize 透传参数与绝对 report_path 给 run_board_plan，并转发日志
            captured: list[dict[str, object]] = []
            board_logs: list[tuple[str, str]] = []
            done_ev = threading.Event()

            def _fake_run_board_plan(cfg, plan, **kwargs):
                captured.append({"cfg": cfg, "plan": plan, "kwargs": dict(kwargs)})
                _logging.getLogger("holodreams_auto.board_optimizer").warning("面板重置弹窗：检测到钻石字样，立即安全关闭")
                done_ev.set()
                return {"summary": {"resets_clicked": 1, "unlocks_clicked": 2}}

            with mock.patch("holodreams_auto.board_optimizer.run_board_plan", side_effect=_fake_run_board_plan):
                res_b = json.loads(
                    android_entry.start_board_optimize(
                        json.dumps(
                            {
                                "fast_path": True,
                                "dry_run": True,
                                "reconcile": True,
                                "equip_connect_cards": False,
                                "skip_if_matched": False,
                            }
                        ),
                        log_callback=lambda lvl, msg: board_logs.append((lvl, msg)),
                    )
                )
                self.assertTrue(res_b["ok"])
                self.assertEqual(res_b["mode"], "board")
                self.assertTrue(done_ev.wait(timeout=3.0))
                android_entry.stop_play(timeout_s=3.0)

            self.assertEqual(len(captured), 1)
            kw_b = captured[0]["kwargs"]
            self.assertIs(kw_b["fast_path"], True)
            self.assertIs(kw_b["dry_run"], True)
            self.assertIs(kw_b["reconcile"], True)
            self.assertIs(kw_b["equip_connect_cards"], False)
            self.assertIs(kw_b["skip_if_matched"], False)
            expected_report = (root / "data" / "board_audit_report.json").resolve()
            self.assertEqual(Path(str(kw_b["report_path"])).resolve(), expected_report)
            joined_b = "\n".join(m for _, m in board_logs)
            self.assertIn("检测到钻石字样，立即安全关闭", joined_b)
            self.assertIn("自动点面板已完成：执行重置=1，解锁=2", joined_b)

    def test_m2c_build_core_bundle_latest_json_and_m3_daily_and_multi_modes(self) -> None:
        """M2-C + M3：校验 core-latest.json 元数据生成，以及 start_auto_task('daily' / 'multi_grade' / 'multi_party') 闭环。"""
        import logging as _logging
        from holodreams_auto.nav.daily import DAILY_JOBS
        from tools.build_core_bundle import (
            BUNDLE_NAME,
            DEFAULT_DOWNLOAD_URL,
            LATEST_META_NAME,
            MOBILE_CORE_MODULES,
            build_core_bundle,
        )

        # 1) M2-C：build_core_bundle 纳入 minigames & park_mover，并原子生成 core-latest.json
        self.assertIn("holodreams_auto.minigames", MOBILE_CORE_MODULES)
        self.assertIn("holodreams_auto.nav.park_mover", MOBILE_CORE_MODULES)
        with tempfile.TemporaryDirectory() as tmp_out:
            res = build_core_bundle(out_dir=tmp_out)
            latest_path = Path(res["latest_meta_path"])
            self.assertTrue(latest_path.is_file())
            self.assertEqual(latest_path.name, LATEST_META_NAME)
            meta = json.loads(latest_path.read_text(encoding="utf-8"))
            for key in (
                "version",
                "min_apk_api_version",
                "file_count",
                "size_bytes",
                "bundle_name",
                "bundle_sha256",
                "git_commit",
                "built_at_utc",
                "download_url",
            ):
                self.assertIn(key, meta)
            self.assertEqual(meta["bundle_name"], BUNDLE_NAME)
            self.assertEqual(meta["bundle_sha256"], res["sha256"])
            self.assertEqual(meta["size_bytes"], res["size_bytes"])
            self.assertEqual(meta["file_count"], res["file_count"])
            self.assertEqual(meta["min_apk_api_version"], 1)
            self.assertEqual(meta["download_url"], DEFAULT_DOWNLOAD_URL)

            import zipfile

            pause_arc = "holodreams_auto/assets/play_pause.png"
            with zipfile.ZipFile(res["zip_path"], "r") as zf:
                self.assertIn(pause_arc, set(zf.namelist()))
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                self.assertIn(pause_arc, manifest["files_sha256"])
                self.assertEqual(
                    manifest["files_sha256"][pause_arc],
                    hashlib.sha256(zf.read(pause_arc)).hexdigest(),
                )

        class _OcrHost(_MockAndroidHost):
            def ocr_read(self, _bgr, _w, _h, _roi):
                return []

        host = _OcrHost(width=1600, height=720)
        with tempfile.TemporaryDirectory() as tmp:
            android_entry.init_runtime(tmp, host)

            # 2) M3 一键日常：非法项目拦截 + 默认 7 项与子集闭环执行
            bad_daily = json.loads(
                android_entry.start_auto_task(json.dumps({"mode": "daily", "daily_jobs": ["park", "invalid_job"]}))
            )
            self.assertFalse(bad_daily["ok"])
            empty_daily = json.loads(
                android_entry.start_auto_task(json.dumps({"mode": "daily", "daily_jobs": []}))
            )
            self.assertFalse(empty_daily["ok"])

            called_go_home: list[float] = []
            called_daily_jobs: list[list[str]] = []
            daily_logs: list[tuple[str, str]] = []
            done_daily = threading.Event()

            class _FakeDailyNav:
                humanizer = None

                def go_home(self, timeout_s: float = 60.0) -> None:
                    called_go_home.append(timeout_s)

                def run_daily(self, jobs) -> list[str]:
                    called_daily_jobs.append(list(jobs))
                    _logging.getLogger("holodreams_auto.nav.daily").info("扭蛋明猩：0 钻每日 3 抽完成")
                    done_daily.set()
                    return []

            with mock.patch("holodreams_auto.android_entry.make_navigator", return_value=_FakeDailyNav()):
                res_d = json.loads(
                    android_entry.start_auto_task(
                        json.dumps({"mode": "daily"}),
                        log_callback=lambda lvl, msg: daily_logs.append((lvl, msg)),
                    )
                )
                self.assertTrue(res_d["ok"])
                self.assertEqual(res_d["mode"], "daily")
                self.assertEqual(res_d["daily_jobs"], list(DAILY_JOBS.keys()))
                self.assertTrue(done_daily.wait(timeout=3.0))
                android_entry.stop_play(timeout_s=3.0)

            self.assertEqual(called_go_home, [90.0])
            self.assertEqual(called_daily_jobs, [list(DAILY_JOBS.keys())])
            joined_d = "\n".join(m for _, m in daily_logs)
            self.assertIn("扭蛋明猩：0 钻每日 3 抽完成", joined_d)
            self.assertIn("一键日常已全部完成（共 7 项）", joined_d)

            # 3) M3 共同演出：multi_grade 与 multi_party 均走 10 指看谱并正确透传 live_mode
            for m_mode in ("multi_grade", "multi_party"):
                captured_cfg: list[object] = []
                m_logs: list[tuple[str, str]] = []
                done_m = threading.Event()

                class _FakeMultiRunner:
                    last_ap_s_summary = ""

                    def __init__(self, cfg, nav, session, store, stop=None) -> None:
                        captured_cfg.append(cfg)

                    def run(self) -> int:
                        _logging.getLogger("holodreams_auto.runner").info("共同演出 %s 完成 1 局", m_mode)
                        done_m.set()
                        return 1

                with (
                    mock.patch("holodreams_auto.android_entry.make_navigator") as m_nav,
                    mock.patch("holodreams_auto.android_entry.PlaySession") as m_sess,
                    mock.patch("holodreams_auto.android_entry.Runner", new=_FakeMultiRunner),
                ):
                    m_nav.return_value = mock.MagicMock(humanizer=None)
                    m_sess.return_value = mock.MagicMock()
                    res_m = json.loads(
                        android_entry.start_auto_task(
                            json.dumps(
                                {
                                    "mode": m_mode,
                                    "difficulty": "hard",
                                    "runs": 3,
                                    "clear_boost": True,
                                    "lb_auto": True,
                                }
                            ),
                            log_callback=lambda lvl, msg: m_logs.append((lvl, msg)),
                        )
                    )
                    self.assertTrue(res_m["ok"])
                    self.assertEqual(res_m["mode"], m_mode)
                    self.assertEqual(res_m["live_mode"], m_mode)
                    self.assertTrue(done_m.wait(timeout=3.0))
                    android_entry.stop_play(timeout_s=3.0)

                self.assertEqual(len(captured_cfg), 1)
                rcfg = captured_cfg[0]
                self.assertEqual(rcfg.device.backend, "android_local")
                self.assertEqual(rcfg.game.live_mode, m_mode)
                self.assertEqual(rcfg.game.difficulty, "hard")
                self.assertEqual(rcfg.game.play_method, "chart")
                self.assertEqual(rcfg.play.mode, "chart")
                self.assertFalse(rcfg.loop.auto_live)
                self.assertFalse(rcfg.loop.multi_reselect_leader)
                self.assertTrue(rcfg.loop.clear_boost)
                self.assertTrue(rcfg.game.lb_auto)
                self.assertEqual(rcfg.loop.runs, 3)
                self.assertIn(f"共同演出 {m_mode} 完成 1 局", "\n".join(m for _, m in m_logs))


if __name__ == "__main__":
    unittest.main()
