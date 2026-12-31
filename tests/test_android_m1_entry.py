"""里程碑 M1 单元测试：android_entry.py 运行时入口 + android/ 工程与 CI 静态体检。"""

from __future__ import annotations

import array
import hashlib
import json
import os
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
        self._orig_debug_env = os.environ.get("HOLODREAMS_DEBUG_DIR")
        android_entry.stop_play(timeout_s=2.0)
        unregister_android_local_host()

    def tearDown(self) -> None:
        android_entry.stop_play(timeout_s=2.0)
        unregister_android_local_host()
        sys.path[:] = self._orig_sys_path
        android_entry._debug_dir = None
        android_entry._ui_state_file_path = None
        android_entry._active_profile_id = android_entry.DEFAULT_PROFILE_ID
        if self._orig_debug_env is None:
            os.environ.pop("HOLODREAMS_DEBUG_DIR", None)
        else:
            os.environ["HOLODREAMS_DEBUG_DIR"] = self._orig_debug_env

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
            "gui_web.py",
            "corner_popup.py",
            "ui_assets/**",
            "portal_minigames/**",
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
            'android:name="game.qualiarts.hololive.dreams.com"',
            'android:name="game.qualiarts.hololive.dreams.jp"',
            "<intent>",
            'android:name="android.intent.action.MAIN"',
            'android:name="android.intent.category.LAUNCHER"',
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
            "fun startTaskQueue(",
            "当前热更核心版本过旧，不支持多任务队列",
            "private val initLock = Any()",
            "cachedInitResultJson",
            "fun loadUiState(",
            "fun saveUiState(",
            "fun listDebugScreenshots(",
            "fun clearDebugScreenshots(",
            "fun getDebugDirPath(",
            "fun getPlayRecords(",
            "fun clearPlayRecords(",
            "fun listProfiles(",
            "fun createProfile(",
            "fun switchProfile(",
            "fun renameProfile(",
            "fun deleteProfile(",
            "fun launch_game_app(",
            'targetPkg.equals("auto", ignoreCase = true)',
            '"game.qualiarts.hololive.dreams.com"',
            '"game.qualiarts.hololive.dreams.jp"',
            "interface StateListener",
            "fun addStateListener(",
            "fun removeStateListener(",
            "fun notifyUiStateChanged(",
            "getExternalFilesDir(null)",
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
            "fun getCurrentApkVersionCode(",
            "apk_version_code",
            "currentApkVersionCode > 0L && currentApkVersionCode > savedApkVersionCode",
            "已自动清除旧版热更覆盖层并启用新版内置核心",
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

        # Batch B/D：AndroidUiStateStore、TaskConfigDialogHelper 与 DebugScreenshotExporter 静态审计
        ui_dir = android_root / "app" / "src" / "main" / "java" / "dev" / "holoaa" / "app" / "ui"
        state_store_txt = (ui_dir / "AndroidUiStateStore.kt").read_text(encoding="utf-8")
        for token in (
            "object AndroidUiStateStore",
            'TASK_START_GAME = "start_game"',
            'TASK_DAILY = "daily"',
            'TASK_CLEAR_SOLO = "clear_solo"',
            'TASK_MULTI_GRADE = "multi_grade"',
            'TASK_MULTI_PARTY = "multi_party"',
            'TASK_TARGET_SCORE = "target_score"',
            'TASK_AP_S = "ap_s"',
            'TASK_HIGH_LOW = "high_low"',
            'TASK_FISHING = "fishing"',
            'TASK_PUKA_FIGHT = "puka_fight"',
            'TASK_BOARD = "board"',
            'TASK_STANDALONE = "standalone"',
            "QUEUE_TASK_KEYS",
            "VALID_PROFILE_ID_REGEX",
            "fun resolveActiveProfileStateFile(",
            "fun preloadFromDiskSync(",
            "fun reloadAfterProfileSwitch(",
            "fun loadFromBridge(",
            "fun updateState(",
            "fun toggleQueueItem(",
            "fun moveQueueItem(",
            "fun checkStartPrerequisites(",
            "fun buildTaskQueuePayloadJson(",
            "fun buildStandaloneStepQueueJson(",
            "fun buildBoardStepQueueJson(",
            "fun taskSummary(",
            "multi_pickup",
            "multi_reselect_leader",
            "lb_refill",
            "lb_refill_limit",
            "chart_humanize_enabled",
            "notify_channel",
            "notify_target",
            "notify_events",
            "no_life_guard",
            "fast_path",
        ):
            self.assertIn(token, state_store_txt, f"AndroidUiStateStore.kt 缺少关键逻辑: {token}")

        dialog_helper_txt = (ui_dir / "TaskConfigDialogHelper.kt").read_text(encoding="utf-8")
        for token in (
            "object TaskConfigDialogHelper",
            "fun showTaskConfigDialog(",
            "DialogConfigDailyBinding",
            "ViewLiveTaskSectionBinding",
            "DialogConfigApsBinding",
            "DialogConfigMinigameBinding",
            "清体力模式不能使用 0 能耗",
            "AndroidUiStateStore.updateState",
        ):
            self.assertIn(token, dialog_helper_txt, f"TaskConfigDialogHelper.kt 缺少关键逻辑: {token}")

        exporter_txt = (ui_dir / "DebugScreenshotExporter.kt").read_text(encoding="utf-8")
        for token in (
            "object DebugScreenshotExporter",
            "MediaStore.Images.Media",
            "HoloAA_Debug",
            "IS_PENDING",
            "fun exportDirectoryToGallery(",
        ):
            self.assertIn(token, exporter_txt, f"DebugScreenshotExporter.kt 缺少关键逻辑: {token}")

        # MainActivity：4 分页重构、排序放主界面、小工具独立、丝滑日志、记录与多配置方案管理、权限防呆
        main_act_txt = (ui_dir / "MainActivity.kt").read_text(encoding="utf-8")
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
            "addStateListener",
            "removeStateListener",
            "txtCaptureWarning",
            "btnTestOcr",
            "switchAutoDetect",
            "bridge.isOcrReady()",
            "bridge.testOcrOnce()",
            "OCR: ",
            "BoardWebViewActivity",
            "btnOpenBoardWebview",
            "btnImportBoardClipboard",
            "bridge.saveBoardPlanJson",
            "bridge.getSavedBoardPlanSummary",
            "CoreHotUpdater",
            "btnCheckHotUpdate",
            "btnRollbackCore",
            "selectMainTab(",
            "selectRecordsSubTab(",
            "rebuildMainQueueCards(",
            "makeMainOrderPill(",
            "TaskConfigDialogHelper.showTaskConfigDialog",
            "AndroidUiStateStore.preloadFromDiskSync",
            "AndroidUiStateStore.reloadAfterProfileSwitch",
            "AndroidUiStateStore.checkStartPrerequisites",
            "AndroidUiStateStore.buildStandaloneStepQueueJson",
            "AndroidUiStateStore.buildBoardStepQueueJson",
            "AndroidUiStateStore.loadFromBridge",
            "AndroidUiStateStore.updateState",
            "bindingDepth",
            "runWhileBinding(deferUnlock = true)",
            "setSpinnerSelection(",
            "bridge.getPlayRecords(",
            "bridge.clearPlayRecords(",
            "bridge.listProfiles(",
            "bridge.createProfile(",
            "bridge.switchProfile(",
            "bridge.renameProfile(",
            "bridge.deleteProfile(",
            "DebugScreenshotExporter.exportDirectoryToGallery",
            "bridge.listDebugScreenshots",
            "bridge.clearDebugScreenshots",
        ):
            self.assertIn(token, main_act_txt, f"MainActivity.kt 缺少关键逻辑: {token}")
        # 凭据安全红线：绝不将 notifyTarget 输出到日志或 Toast
        self.assertNotIn('appendLog("INFO", state.notifyTarget', main_act_txt)
        self.assertNotIn("Log.d(", main_act_txt)
        self.assertNotIn("Log.i(", main_act_txt)

        # BoardWebViewActivity 与布局：域名白名单、受控 JS 桥、轮询 __HOLO_BOARD_JSON、文件选择与下载导出
        board_web_txt = (ui_dir / "BoardWebViewActivity.kt").read_text(encoding="utf-8")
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

        # 清爽版悬浮窗：严禁使用 Material 控件，移除 ↑/↓ 调序，保留小工具快捷启动与权限防呆
        floating_txt = (ui_dir / "FloatingControlService.kt").read_text(encoding="utf-8")
        for token in (
            "FLAG_NOT_FOCUSABLE",
            "AndroidUiStateStore.preloadFromDiskSync",
            "AndroidUiStateStore.loadFromBridge",
            "AndroidUiStateStore.buildTaskQueuePayloadJson",
            "AndroidUiStateStore.buildStandaloneStepQueueJson",
            "AndroidUiStateStore.buildBoardStepQueueJson",
            "AndroidUiStateStore.checkStartPrerequisites",
            "AndroidUiStateStore.toggleQueueItem",
            "bridge.startTaskQueue(",
            "bridge.addStateListener(",
            "bridge.removeStateListener(",
            "bridge.stopPlay()",
            "bridge.touchClient.releaseAll()",
            "setCollapsed(true)",
            "任务队列已停止",
            "单机打歌已停止",
            "自动任务已停止",
            "自动点面板已停止",
            "btn_float_quick_standalone",
            "btn_float_quick_board",
            "btn_float_offset_toggle",
            "layout_float_offset_row",
            "btn_float_settings",
            "MainActivity::class.java",
        ):
            self.assertIn(token, floating_txt, f"FloatingControlService.kt 缺少常驻队列逻辑: {token}")
        self.assertNotIn("SwitchMaterial", floating_txt, "悬浮窗 Service 严禁使用 SwitchMaterial")
        self.assertNotIn("MaterialButton", floating_txt, "悬浮窗 Service 严禁使用 MaterialButton")
        self.assertNotIn("moveQueueItem", floating_txt, "悬浮窗已移除 ↑/↓ 调序按钮（排序归回主界面）")

        layout_dir = android_root / "app" / "src" / "main" / "res" / "layout"
        layout_txt = (layout_dir / "activity_main.xml").read_text(encoding="utf-8")
        live_sec_txt = (layout_dir / "view_live_task_section.xml").read_text(encoding="utf-8")
        hum_sec_txt = (layout_dir / "view_humanize_section.xml").read_text(encoding="utf-8")
        daily_dlg_txt = (layout_dir / "dialog_config_daily.xml").read_text(encoding="utf-8")
        aps_dlg_txt = (layout_dir / "dialog_config_aps.xml").read_text(encoding="utf-8")
        mini_dlg_txt = (layout_dir / "dialog_config_minigame.xml").read_text(encoding="utf-8")
        float_bar_txt = (layout_dir / "view_floating_bar.xml").read_text(encoding="utf-8")
        main_xml_root = ET.fromstring(layout_txt)
        ET.fromstring(live_sec_txt)
        ET.fromstring(hum_sec_txt)
        ET.fromstring(daily_dlg_txt)
        ET.fromstring(aps_dlg_txt)
        ET.fromstring(mini_dlg_txt)
        ET.fromstring(float_bar_txt)

        # 关键防回归：scroll_logs 必须是独立顶层 ScrollView，其所有祖先节点中绝不能再套 ScrollView（彻底根治日志拖不动）
        parent_map = {child: parent for parent in main_xml_root.iter() for child in parent}
        scroll_logs_el = next(
            (el for el in main_xml_root.iter() if el.attrib.get("{http://schemas.android.com/apk/res/android}id") == "@+id/scroll_logs"),
            None,
        )
        self.assertIsNotNone(scroll_logs_el, "activity_main.xml 缺少 @+id/scroll_logs")
        cur_p = parent_map.get(scroll_logs_el)
        while cur_p is not None:
            self.assertNotIn("ScrollView", cur_p.tag, f"scroll_logs 外层严禁嵌套 {cur_p.tag}")
            cur_p = parent_map.get(cur_p)

        for token in (
            "page_queue",
            "page_tools",
            "page_records_logs",
            "page_settings",
            "btn_nav_queue",
            "btn_nav_tools",
            "btn_nav_records",
            "btn_nav_settings",
            "layout_main_queue_list",
            "card_queue_perm_banner",
            "btn_start_queue_main",
            "switch_continue_on_error",
            "card_tool_standalone",
            "spinner_standalone_play_method",
            "switch_auto_detect",
            "btn_test_ocr",
            "switch_standalone_no_life_guard",
            "btn_start_standalone_tool",
            "card_tool_board",
            "switch_board_fast_path",
            "btn_open_board_webview",
            "btn_import_board_clipboard",
            "btn_start_board_tool",
            "card_debug_screenshots",
            "txt_debug_dir_path",
            "txt_debug_count",
            "btn_export_debug_album",
            "btn_clear_debug_screenshots",
            "btn_subtab_logs",
            "btn_subtab_records",
            "chk_log_auto_scroll",
            "btn_logs_bottom",
            "btn_copy_logs",
            "btn_clear_logs",
            'android:textIsSelectable="true"',
            "txt_stat_total_plays",
            "txt_stat_ap_summary",
            "txt_stat_best_score",
            "txt_stat_avg_score",
            "layout_records_list",
            "btn_open_or_download_shizuku",
            "txt_capture_warning",
            "spinner_profiles",
            "btn_profile_create",
            "btn_profile_rename",
            "btn_profile_delete",
            "card_global_settings",
            "@string/label_offset_ms",
            "@string/label_note_speed",
            "edit_vision_offset_ms",
            "spinner_notify_channel",
            "edit_notify_target",
            'android:inputType="textPassword"',
            "chk_notify_done",
            "chk_notify_error",
            "chk_notify_maintenance",
            "card_hot_update",
            "txt_core_status",
            "btn_check_hot_update",
            "btn_rollback_core",
        ):
            self.assertIn(token, layout_txt, f"activity_main.xml 缺少界面元素: {token}")
        for token in (
            "switch_daily_park",
            "switch_daily_capsule",
            "switch_daily_missions",
            "switch_daily_pass",
            "switch_daily_event",
            "switch_daily_shop",
            "switch_daily_gifts",
        ):
            self.assertIn(token, daily_dlg_txt, f"dialog_config_daily.xml 缺少元素: {token}")
        for token in (
            "chk_aps_easy",
            "chk_aps_normal",
            "chk_aps_hard",
            "chk_aps_expert",
            "edit_aps_runs",
            "switch_aps_lb_refill",
            "@layout/view_humanize_section",
        ):
            self.assertIn(token, aps_dlg_txt, f"dialog_config_aps.xml 缺少元素: {token}")
        for token in (
            "section_start_game",
            "section_high_low",
            "section_fishing",
            "section_puka_fight",
            "spinner_hl_strategy",
            "edit_fish_lead",
            "spinner_puka_board_size",
        ):
            self.assertIn(token, mini_dlg_txt, f"dialog_config_minigame.xml 缺少元素: {token}")
        for token in (
            "switch_multi_pickup",
            "switch_multi_reselect_leader",
            "switch_live_lb_refill",
            "edit_live_lb_refill_limit",
            "edit_target_event_pt",
            "edit_target_event_badges",
            "@layout/view_humanize_section",
        ):
            self.assertIn(token, live_sec_txt, f"view_live_task_section.xml 缺少元素: {token}")
        for token in (
            "txt_float_title",
            "layout_float_queue_list",
            "btn_float_quick_standalone",
            "btn_float_quick_board",
            "btn_float_settings",
            "btn_float_offset_toggle",
            "layout_float_offset_row",
            'android:visibility="gone"',
        ):
            self.assertIn(token, float_bar_txt, f"view_floating_bar.xml 缺少元素: {token}")
        self.assertNotIn("SwitchMaterial", float_bar_txt)
        self.assertNotIn("MaterialButton", float_bar_txt)

        # 严格静态交叉核验：所有 XML @string/@drawable/@layout 引用、R.string.*、R.id.* 与 ViewBinding 属性 0 拼写错误
        import re as _re

        strings_root = ET.fromstring(strings_txt)
        defined_strings = {el.attrib["name"] for el in strings_root.findall("string") if "name" in el.attrib}
        drawable_names = {
            p.stem for p in (android_root / "app" / "src" / "main" / "res" / "drawable").glob("*.xml")
        }
        layout_names = {p.stem for p in layout_dir.glob("*.xml")}

        def _extract_xml_ids(xml_str: str) -> set[str]:
            return set(_re.findall(r'android:id="@\+id/([a-zA-Z0-9_]+)"', xml_str))

        def _snake_to_camel(s: str) -> str:
            parts = s.split("_")
            return parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:] if p)

        for xml_name, xml_str in (
            ("activity_main.xml", layout_txt),
            ("view_live_task_section.xml", live_sec_txt),
            ("view_humanize_section.xml", hum_sec_txt),
            ("dialog_config_daily.xml", daily_dlg_txt),
            ("dialog_config_aps.xml", aps_dlg_txt),
            ("dialog_config_minigame.xml", mini_dlg_txt),
            ("view_floating_bar.xml", float_bar_txt),
            ("activity_board_webview.xml", board_layout_txt),
        ):
            for ref in _re.findall(r"@string/([a-zA-Z0-9_]+)", xml_str):
                self.assertIn(ref, defined_strings, f"{xml_name} 引用了未定义的 @string/{ref}")
            for ref in _re.findall(r"@drawable/([a-zA-Z0-9_]+)", xml_str):
                self.assertIn(ref, drawable_names, f"{xml_name} 引用了未定义的 @drawable/{ref}")
            for ref in _re.findall(r"@layout/([a-zA-Z0-9_]+)", xml_str):
                self.assertIn(ref, layout_names, f"{xml_name} 引用了未定义的 @layout/{ref}")

        main_binding_props = {_snake_to_camel(i) for i in _extract_xml_ids(layout_txt)} | {"root"}
        live_binding_props = {_snake_to_camel(i) for i in _extract_xml_ids(live_sec_txt)} | {"root"}
        hum_binding_props = {_snake_to_camel(i) for i in _extract_xml_ids(hum_sec_txt)} | {"root"}
        daily_binding_props = {_snake_to_camel(i) for i in _extract_xml_ids(daily_dlg_txt)} | {"root"}
        aps_binding_props = {_snake_to_camel(i) for i in _extract_xml_ids(aps_dlg_txt)} | {"root"}
        mini_binding_props = {_snake_to_camel(i) for i in _extract_xml_ids(mini_dlg_txt)} | {"root"}
        float_ids = _extract_xml_ids(float_bar_txt)

        for prop in _re.findall(r"\bbinding\.([a-zA-Z0-9_]+)", main_act_txt):
            self.assertIn(prop, main_binding_props, f"MainActivity.kt 引用了不存在的 binding.{prop}")
        for prop in _re.findall(r"\bh\.([a-zA-Z0-9_]+)", main_act_txt):
            self.assertIn(prop, hum_binding_props, f"MainActivity.kt 引用了不存在的 h.{prop}")
        for prop in _re.findall(r"\bs\.([a-zA-Z0-9_]+)", dialog_helper_txt):
            self.assertIn(prop, live_binding_props, f"TaskConfigDialogHelper.kt 引用了不存在的 s.{prop}")
        for prop in _re.findall(r"\bh\.([a-zA-Z0-9_]+)", dialog_helper_txt):
            self.assertIn(prop, hum_binding_props, f"TaskConfigDialogHelper.kt 引用了不存在的 h.{prop}")
        all_dlg_props = daily_binding_props | aps_binding_props | mini_binding_props
        for prop in _re.findall(r"\bb\.([a-zA-Z0-9_]+)", dialog_helper_txt):
            self.assertIn(prop, all_dlg_props, f"TaskConfigDialogHelper.kt 引用了不存在的 b.{prop}")
        for rid in _re.findall(r"\bR\.id\.([a-zA-Z0-9_]+)", floating_txt):
            self.assertIn(rid, float_ids, f"FloatingControlService.kt 引用了不存在的 R.id.{rid}")
        for kt_name, kt_src in (
            ("MainActivity.kt", main_act_txt),
            ("TaskConfigDialogHelper.kt", dialog_helper_txt),
            ("FloatingControlService.kt", floating_txt),
            ("AndroidUiStateStore.kt", state_store_txt),
            ("DebugScreenshotExporter.kt", exporter_txt),
        ):
            for sref in _re.findall(r"\bR\.string\.([a-zA-Z0-9_]+)", kt_src):
                self.assertIn(sref, defined_strings, f"{kt_name} 引用了未定义的 R.string.{sref}")
            for dref in _re.findall(r"\bR\.drawable\.([a-zA-Z0-9_]+)", kt_src):
                self.assertIn(dref, drawable_names, f"{kt_name} 引用了未定义的 R.drawable.{dref}")

        for token in (
            "偏移(ms):",
            "流速:",
            "下载 / 打开 Shizuku",
            "https://shizuku.rikka.app/zh-hans/download/",
            "复制日志",
            "清空日志",
            "自动识曲（免手选曲）",
            "测一次识屏",
            "仅用恢复饮料，绝不消耗红/蓝钻石",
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

    def test_batch_a_full_pc_config_passthrough_humanize_isolation_notify_and_standalone_vision(self) -> None:
        """批次 A：全量 PC 参数透传、拟人化关闭防 config.yaml 串味、notify 同步与 standalone 视觉/无血条守卫。"""

        class _OcrHost(_MockAndroidHost):
            def ocr_read(self, _bgr, _w, _h, _roi):
                return []

        host = _OcrHost(width=1600, height=720)
        with tempfile.TemporaryDirectory() as tmp:
            android_entry.init_runtime(tmp, host)

            # 预先在 config.yaml 写入残留的 chart_humanize_enabled=True，验证任务入参关闭时显式清零不串味
            with android_entry._STATE_LOCK:
                android_entry._cfg.play.chart_humanize_enabled = True
                android_entry._cfg.play.chart_humanize_count = 15
                android_entry._persist_config_locked()

            # 1) 多人模式全量参数透传：auto_ticket + song_mode=list + multi_pickup=False + multi_reselect_leader=True
            #    + target_event_pt/badges + lb_refill/limit + notify + 显式关闭拟人化
            captured: list[object] = []
            done_ev = threading.Event()

            class _CapRunner:
                last_ap_s_summary = ""

                def __init__(self, cfg, nav, session, store, stop=None) -> None:
                    captured.append(cfg)

                def run(self) -> int:
                    done_ev.set()
                    return 2

            with (
                mock.patch("holodreams_auto.android_entry.make_navigator", return_value=mock.MagicMock(humanizer=None)),
                mock.patch("holodreams_auto.android_entry.PlaySession", return_value=mock.MagicMock()),
                mock.patch("holodreams_auto.android_entry.Runner", new=_CapRunner),
            ):
                res = json.loads(
                    android_entry.start_auto_task(
                        json.dumps(
                            {
                                "mode": "multi_grade",
                                "play_method": "auto_ticket",
                                "difficulty": "hard",
                                "song_mode": "list",
                                "song_list": "BIBBIDIBA, HOT DUCK!",
                                "multi_pickup": False,
                                "multi_reselect_leader": True,
                                "target_event_pt": "120,000",
                                "target_event_badges": 5000,
                                "lb_cost": 5,
                                "lb_refill": True,
                                "lb_refill_limit": 3,
                                "runs": 8,
                                "chart_humanize_enabled": False,
                                "notify_channel": "ntfy",
                                "notify_target": "holoaa_test_topic",
                                "notify_events": "done,error",
                            },
                            ensure_ascii=False,
                        )
                    )
                )
                self.assertTrue(res["ok"], res)
                self.assertTrue(done_ev.wait(timeout=3.0))
                android_entry.stop_play(timeout_s=3.0)

            self.assertEqual(len(captured), 1)
            rcfg = captured[0]
            self.assertEqual(rcfg.game.play_method, "auto_ticket")
            self.assertTrue(rcfg.loop.auto_live)
            self.assertEqual(rcfg.loop.song_mode, "list")
            self.assertEqual(rcfg.loop.song_list, "BIBBIDIBA, HOT DUCK!")
            self.assertEqual(rcfg.loop.song, "BIBBIDIBA")
            self.assertFalse(rcfg.loop.multi_pickup)
            self.assertTrue(rcfg.loop.multi_reselect_leader)
            self.assertEqual(rcfg.loop.target_event_pt, 120000)
            self.assertEqual(rcfg.loop.target_event_badges, 5000)
            self.assertEqual(rcfg.game.lb_cost, 5)
            self.assertTrue(rcfg.game.lb_refill)
            self.assertEqual(rcfg.game.lb_refill_limit, 3)
            self.assertEqual(rcfg.loop.runs, 8)
            self.assertFalse(rcfg.play.chart_humanize_enabled)
            self.assertEqual(rcfg.play.chart_humanize_count, 0)
            self.assertEqual(rcfg.notify.channel, "ntfy")
            self.assertEqual(rcfg.notify.target, "holoaa_test_topic")
            self.assertEqual(rcfg.notify.events, "done,error")

            # 2) ap_s 支持 runs 上限、逗号组合难度与独立开启拟人化
            captured.clear()
            done_ev.clear()
            with (
                mock.patch("holodreams_auto.android_entry.make_navigator", return_value=mock.MagicMock(humanizer=None)),
                mock.patch("holodreams_auto.android_entry.PlaySession", return_value=mock.MagicMock()),
                mock.patch("holodreams_auto.android_entry.Runner", new=_CapRunner),
            ):
                res_ap = json.loads(
                    android_entry.start_auto_task(
                        json.dumps(
                            {
                                "mode": "ap_s",
                                "play_method": "chart",
                                "ap_s_target": "both",
                                "ap_s_difficulties": "hard,expert",
                                "runs": 12,
                                "chart_humanize_enabled": True,
                                "chart_humanize_count": 6,
                                "chart_humanize_min_ms": 25.0,
                                "chart_humanize_max_ms": 38.0,
                            }
                        )
                    )
                )
                self.assertTrue(res_ap["ok"], res_ap)
                self.assertTrue(done_ev.wait(timeout=3.0))
                android_entry.stop_play(timeout_s=3.0)

            ap_cfg = captured[0]
            self.assertEqual(ap_cfg.loop.runs, 12)
            self.assertEqual(ap_cfg.loop.ap_s_difficulties, "hard,expert")
            self.assertFalse(ap_cfg.loop.multi_pickup, "非多人模式 multi_pickup 必须显式为 False")
            self.assertTrue(ap_cfg.play.chart_humanize_enabled)
            self.assertEqual(ap_cfg.play.chart_humanize_count, 6)
            self.assertAlmostEqual(ap_cfg.play.chart_humanize_min_ms, 25.0)
            self.assertAlmostEqual(ap_cfg.play.chart_humanize_max_ms, 38.0)

            # 2b) 非多人模式即使显式传入 multi_pickup=True 也必须压成 False
            captured.clear()
            done_ev.clear()
            with (
                mock.patch("holodreams_auto.android_entry.make_navigator", return_value=mock.MagicMock(humanizer=None)),
                mock.patch("holodreams_auto.android_entry.PlaySession", return_value=mock.MagicMock()),
                mock.patch("holodreams_auto.android_entry.Runner", new=_CapRunner),
            ):
                res_solo = json.loads(
                    android_entry.start_auto_task(
                        json.dumps({"mode": "clear_solo", "difficulty": "expert", "multi_pickup": True})
                    )
                )
                self.assertTrue(res_solo["ok"], res_solo)
                self.assertFalse(res_solo["multi_pickup"])
                self.assertTrue(done_ev.wait(timeout=3.0))
                android_entry.stop_play(timeout_s=3.0)
            self.assertFalse(captured[0].loop.multi_pickup)

            # 3) standalone 支持 play_method="vision" 与 no_life_guard=False，且单步优先使用 spec["note_speed"]（实时 offset 仍读 _current_offset_ms）
            vision_calls: list[dict[str, object]] = []
            done_v = threading.Event()

            class _FakeVisionPlayer:
                def __init__(self, geo, vision_p, touch_p, backend=None, offset_ms=0.0, note_speed=10.0) -> None:
                    vision_calls.append({"offset_ms": offset_ms, "note_speed": note_speed})

                def run(self, source, **kwargs):
                    done_v.set()
                    return mock.MagicMock(fps=60.0, taps=10, flicks=2, hold_ticks=5)

            with android_entry._STATE_LOCK:
                android_entry._current_note_speed = 9.0
            with mock.patch("holodreams_auto.android_entry.VisionPlayer", new=_FakeVisionPlayer):
                res_v = json.loads(
                    android_entry.start_task_queue(
                        json.dumps(
                            {
                                "tasks": [
                                    {
                                        "mode": "standalone",
                                        "song_query": "",
                                        "difficulty": "expert",
                                        "play_method": "vision",
                                        "note_speed": 11.4,
                                        "no_life_guard": False,
                                        "loop_mode": False,
                                        "wait_for_hud": False,
                                    }
                                ]
                            }
                        )
                    )
                )
                self.assertTrue(res_v["ok"], res_v)
                self.assertTrue(done_v.wait(timeout=3.0))
                android_entry.stop_play(timeout_s=3.0)
            self.assertEqual(len(vision_calls), 1)
            self.assertAlmostEqual(float(vision_calls[0]["note_speed"]), 11.4, places=3)

            # standalone 直接入口仍向后兼容并返回 play_method / no_life_guard
            vision_calls.clear()
            done_v.clear()
            with mock.patch("holodreams_auto.android_entry.VisionPlayer", new=_FakeVisionPlayer):
                res_v2 = json.loads(
                    android_entry.start_standalone_play(
                        song_query="",
                        difficulty="expert",
                        play_method="vision",
                        no_life_guard=False,
                        loop_mode=False,
                        wait_for_hud=False,
                    )
                )
                self.assertTrue(res_v2["ok"], res_v2)
                self.assertEqual(res_v2["play_method"], "vision")
                self.assertFalse(res_v2["no_life_guard"])
                self.assertTrue(done_v.wait(timeout=3.0))
                android_entry.stop_play(timeout_s=3.0)
            self.assertEqual(len(vision_calls), 1)

            # standalone 不支持 auto_ticket
            bad_st = json.loads(
                android_entry.start_standalone_play(song_query="m0001", play_method="auto_ticket")
            )
            self.assertFalse(bad_st["ok"])

    def test_batch_a_task_queue_serial_progress_stop_and_error_policies(self) -> None:
        """批次 A：start_task_queue 多步串行、get_status 队列进度、stop 中断、异常继续/即停与权限丢失中止。"""

        class _OcrHost(_MockAndroidHost):
            def ocr_read(self, _bgr, _w, _h, _roi):
                return []

        host = _OcrHost(width=1600, height=720)
        with tempfile.TemporaryDirectory() as tmp:
            android_entry.init_runtime(tmp, host)

            # 保存一份合法面板方案供队列中的 board 步骤使用
            board_json = json.dumps(
                {
                    "schema_version": 1,
                    "members": [
                        {
                            "member": "Tokino Sora",
                            "reset_nodes": [],
                            "unlock_nodes": [[1, 0]],
                            "connect_cards": [],
                        }
                    ],
                },
                ensure_ascii=False,
            )
            self.assertTrue(json.loads(android_entry.save_board_plan_json_str(board_json))["ok"])

            # 1) 串行执行 daily -> clear_solo -> board，校验顺序、进度字段与 board 参数透传
            events: list[str] = []
            statuses: list[dict[str, object]] = []
            board_kwargs: list[dict[str, object]] = []
            runner_cfgs: list[object] = []
            logs: list[tuple[str, str]] = []
            done_q = threading.Event()

            class _FakeNav:
                humanizer = None

                def go_home(self, timeout_s: float = 60.0) -> None:
                    events.append(f"go_home:{int(timeout_s)}")

                def run_daily(self, jobs) -> list[str]:
                    statuses.append(json.loads(android_entry.get_status()))
                    events.append(f"daily:{','.join(jobs)}")
                    return []

            class _FakeRunner:
                last_ap_s_summary = ""

                def __init__(self, cfg, nav, session, store, stop=None) -> None:
                    runner_cfgs.append(cfg)

                def run(self) -> int:
                    statuses.append(json.loads(android_entry.get_status()))
                    events.append(f"runner:{runner_cfgs[-1].game.live_mode}")
                    return 1

            def _fake_board(cfg, plan, **kwargs):
                statuses.append(json.loads(android_entry.get_status()))
                board_kwargs.append(kwargs)
                events.append("board")
                done_q.set()
                return {"summary": {"resets_clicked": 0, "unlocks_clicked": 1}}

            queue_payload = {
                "continue_on_error": True,
                "offset_ms": -21.0,
                "notify_channel": "bark",
                "notify_target": "https://api.day.app/demo_key",
                "tasks": [
                    {"mode": "daily", "daily_jobs": ["park", "gifts"]},
                    {"mode": "clear_solo", "difficulty": "hard", "lb_auto": True, "runs": 2},
                    {
                        "mode": "board",
                        "fast_path": False,
                        "equip_connect_cards": False,
                        "skip_if_matched": False,
                        "reconcile": True,
                        "dry_run": True,
                    },
                ],
            }
            with (
                mock.patch("holodreams_auto.android_entry.make_navigator", return_value=_FakeNav()),
                mock.patch("holodreams_auto.android_entry.PlaySession", return_value=mock.MagicMock()),
                mock.patch("holodreams_auto.android_entry.Runner", new=_FakeRunner),
                mock.patch("holodreams_auto.board_optimizer.run_board_plan", side_effect=_fake_board),
            ):
                res = json.loads(
                    android_entry.start_task_queue(
                        json.dumps(queue_payload, ensure_ascii=False),
                        log_callback=lambda lvl, msg: logs.append((lvl, msg)),
                    )
                )
                self.assertTrue(res["ok"], res)
                self.assertEqual(res["queue_total"], 3)
                self.assertTrue(done_q.wait(timeout=3.0))
                android_entry.stop_play(timeout_s=3.0)

            self.assertEqual(events, ["go_home:90", "daily:park,gifts", "runner:solo", "board"])
            self.assertEqual([s["queue_index"] for s in statuses], [1, 2, 3])
            self.assertEqual([s["queue_total"] for s in statuses], [3, 3, 3])
            self.assertTrue(all(bool(s["current_step_label"]) for s in statuses))
            self.assertEqual(json.loads(android_entry.get_status())["queue_total"], 0)
            self.assertEqual(board_kwargs[0]["fast_path"], False)
            self.assertEqual(board_kwargs[0]["equip_connect_cards"], False)
            self.assertEqual(board_kwargs[0]["skip_if_matched"], False)
            self.assertEqual(board_kwargs[0]["reconcile"], True)
            self.assertEqual(board_kwargs[0]["dry_run"], True)
            self.assertEqual(runner_cfgs[0].notify.channel, "bark")
            joined = "\n".join(m for _, m in logs)
            self.assertIn("[队列 1/3] 开始执行", joined)
            self.assertIn("[队列 3/3] 已完成", joined)

            # 2) 单步普通异常：continue_on_error=True 时安全回主页并继续执行第 2 步
            events_err: list[str] = []
            done_err = threading.Event()

            class _ErrThenOkNav:
                humanizer = None

                def go_home(self, timeout_s: float = 60.0) -> None:
                    events_err.append(f"go_home:{int(timeout_s)}")

                def run_daily(self, jobs) -> list[str]:
                    raise RuntimeError("模拟单步网络波动")

            class _OkStep2Runner:
                last_ap_s_summary = ""

                def __init__(self, cfg, nav, session, store, stop=None) -> None:
                    pass

                def run(self) -> int:
                    events_err.append("step2_ok")
                    done_err.set()
                    return 1

            with (
                mock.patch("holodreams_auto.android_entry.make_navigator", return_value=_ErrThenOkNav()),
                mock.patch("holodreams_auto.android_entry.PlaySession", return_value=mock.MagicMock()),
                mock.patch("holodreams_auto.android_entry.Runner", new=_OkStep2Runner),
            ):
                res_e = json.loads(
                    android_entry.start_task_queue(
                        json.dumps(
                            {
                                "continue_on_error": True,
                                "tasks": [
                                    {"mode": "daily", "daily_jobs": ["gifts"]},
                                    {"mode": "clear_boost", "difficulty": "expert"},
                                ],
                            }
                        )
                    )
                )
                self.assertTrue(res_e["ok"])
                self.assertTrue(done_err.wait(timeout=3.0))
                android_entry.stop_play(timeout_s=3.0)
            self.assertIn("go_home:25", events_err)
            self.assertIn("step2_ok", events_err)

            # 2b) continue_on_error=False 时单步普通异常应立即停止后续任务
            step2_stop_on_err = threading.Event()

            class _StopOnErrRunner:
                last_ap_s_summary = ""

                def __init__(self, cfg, nav, session, store, stop=None) -> None:
                    pass

                def run(self) -> int:
                    step2_stop_on_err.set()
                    return 1

            with (
                mock.patch("holodreams_auto.android_entry.make_navigator", return_value=_ErrThenOkNav()),
                mock.patch("holodreams_auto.android_entry.PlaySession", return_value=mock.MagicMock()),
                mock.patch("holodreams_auto.android_entry.Runner", new=_StopOnErrRunner),
            ):
                res_e2 = json.loads(
                    android_entry.start_task_queue(
                        json.dumps(
                            {
                                "continue_on_error": False,
                                "tasks": [
                                    {"mode": "daily", "daily_jobs": ["gifts"]},
                                    {"mode": "clear_boost", "difficulty": "expert"},
                                ],
                            }
                        )
                    )
                )
                self.assertTrue(res_e2["ok"])
                for _ in range(40):
                    if not json.loads(android_entry.get_status())["running"]:
                        break
                    time.sleep(0.05)
                android_entry.stop_play(timeout_s=3.0)
            self.assertFalse(step2_stop_on_err.is_set())

            # 3) Shizuku/截屏权限丢失即使 continue_on_error=True 也立即终止整个队列
            step2_ran = threading.Event()
            queue_logs_fatal: list[str] = []

            class _FatalNav:
                humanizer = None

                def go_home(self, timeout_s: float = 60.0) -> None:
                    raise RuntimeError("Shizuku service disconnected: permission denied")

            class _NeverRunRunner:
                last_ap_s_summary = ""

                def __init__(self, cfg, nav, session, store, stop=None) -> None:
                    pass

                def run(self) -> int:
                    step2_ran.set()
                    return 1

            with (
                mock.patch("holodreams_auto.android_entry.make_navigator", return_value=_FatalNav()),
                mock.patch("holodreams_auto.android_entry.PlaySession", return_value=mock.MagicMock()),
                mock.patch("holodreams_auto.android_entry.Runner", new=_NeverRunRunner),
            ):
                res_f = json.loads(
                    android_entry.start_task_queue(
                        json.dumps(
                            {
                                "continue_on_error": True,
                                "tasks": [
                                    {"mode": "daily", "daily_jobs": ["gifts"]},
                                    {"mode": "clear_boost", "difficulty": "expert"},
                                ],
                            }
                        ),
                        log_callback=lambda _lvl, msg: queue_logs_fatal.append(msg),
                    )
                )
                self.assertTrue(res_f["ok"])
                for _ in range(40):
                    if not json.loads(android_entry.get_status())["running"]:
                        break
                    time.sleep(0.05)
                android_entry.stop_play(timeout_s=3.0)
            self.assertFalse(step2_ran.is_set())
            self.assertTrue(any("立即终止整个队列" in m for m in queue_logs_fatal))

            # 4) 中途 stop_play 立刻中断并跳过后续队列
            started_s1 = threading.Event()
            step2_after_stop = threading.Event()

            class _BlockingRunner:
                last_ap_s_summary = ""

                def __init__(self, cfg, nav, session, store, stop=None) -> None:
                    self._stop = stop

                def run(self) -> int:
                    if not started_s1.is_set():
                        started_s1.set()
                        self._stop.wait(5.0)
                        return 0
                    step2_after_stop.set()
                    return 1

            with (
                mock.patch("holodreams_auto.android_entry.make_navigator", return_value=mock.MagicMock(humanizer=None)),
                mock.patch("holodreams_auto.android_entry.PlaySession", return_value=mock.MagicMock()),
                mock.patch("holodreams_auto.android_entry.Runner", new=_BlockingRunner),
            ):
                res_s = json.loads(
                    android_entry.start_task_queue(
                        json.dumps(
                            {
                                "tasks": [
                                    {"mode": "clear_boost", "difficulty": "expert"},
                                    {"mode": "multi_grade", "difficulty": "expert"},
                                ]
                            }
                        )
                    )
                )
                self.assertTrue(res_s["ok"])
                self.assertTrue(started_s1.wait(timeout=3.0))
                stop_r = json.loads(android_entry.stop_play(timeout_s=3.0))
                self.assertTrue(stop_r["ok"])
                self.assertTrue(stop_r["stopped"])
            self.assertFalse(step2_after_stop.is_set())

    def test_batch_a_ui_state_atomic_persistence_and_debug_screenshot_management(self) -> None:
        """批次 A：load_ui_state/save_ui_state 原子持久化 + init_runtime debug_dir 与截图列举/清理。"""
        host = _MockAndroidHost()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "files"
            custom_dbg = Path(tmp) / "ext_debug"
            init_res = json.loads(android_entry.init_runtime(str(root), host, debug_dir=str(custom_dbg)))
            self.assertTrue(init_res["ok"])
            self.assertEqual(Path(init_res["debug_dir"]).resolve(), custom_dbg.resolve())
            self.assertEqual(os.environ.get("HOLODREAMS_DEBUG_DIR"), str(custom_dbg.resolve()))
            self.assertTrue(custom_dbg.is_dir())

            # 1) UI 状态首次读取不存在 -> 保存后原子写入并同步 notify 配置 -> 重启 init_runtime 后仍可读取
            empty_st = json.loads(android_entry.load_ui_state())
            self.assertTrue(empty_st["ok"])
            self.assertFalse(empty_st["exists"])
            self.assertEqual(empty_st["state"], {})

            ui_payload = {
                "task_order": ["daily", "clear_solo", "multi_grade"],
                "queue_daily": True,
                "grade_multi_pickup": False,
                "notify_channel": "ntfy",
                "notify_target": "my_phone_topic",
                "notify_events": "done,error",
            }
            save_res = json.loads(android_entry.save_ui_state(json.dumps(ui_payload, ensure_ascii=False)))
            self.assertTrue(save_res["ok"])
            self.assertTrue((root / "android_ui_state.json").is_file())
            self.assertEqual(list(root.glob("*.tmp")), [])

            loaded = json.loads(android_entry.load_ui_state())
            self.assertTrue(loaded["ok"])
            self.assertTrue(loaded["exists"])
            self.assertEqual(loaded["state"], ui_payload)

            # 重新 init_runtime 后，配置中的 notify 字段也同步保持
            android_entry.init_runtime(str(root), host)
            self.assertEqual(android_entry._cfg.notify.channel, "ntfy")
            self.assertEqual(android_entry._cfg.notify.target, "my_phone_topic")
            self.assertEqual(os.environ.get("HOLODREAMS_DEBUG_DIR"), str((root / "debug" / "nav").resolve()))

            # 2) list_debug_screenshots / clear_debug_screenshots
            dbg_now = root / "debug" / "nav"
            for idx in range(5):
                p = dbg_now / f"20261230_00000{idx}_diag.png"
                p.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes([idx]) * 16)
                os.utime(p, (1_700_000_000 + idx * 5, 1_700_000_000 + idx * 5))
            listed = json.loads(android_entry.list_debug_screenshots(limit=3))
            self.assertTrue(listed["ok"])
            self.assertEqual(listed["total"], 5)
            self.assertEqual(len(listed["items"]), 3)
            self.assertEqual(listed["items"][0]["name"], "20261230_000004_diag.png")

            cleared = json.loads(android_entry.clear_debug_screenshots())
            self.assertTrue(cleared["ok"])
            self.assertEqual(cleared["deleted"], 5)
            after_clear = json.loads(android_entry.list_debug_screenshots())
            self.assertEqual(after_clear["total"], 0)

    def test_batch_c_records_profiles_security_and_minigame_task_queue(self) -> None:
        """批次 C：演出记录统计/清空、多配置方案 CRUD + 路径防穿越、小游戏与 start_game 连续队列编排。"""
        from holodreams_auto.records import PlayResult, RecordStore
        from holodreams_auto.result_reader import ResultCounts

        class _LaunchOcrHost(_MockAndroidHost):
            def __init__(self) -> None:
                super().__init__(width=1600, height=720)
                self.launched_pkgs: list[str] = []

            def ocr_read(self, _bgr, _w, _h, _roi):
                return []

            def launch_game_app(self, pkg: str) -> bool:
                self.launched_pkgs.append(pkg)
                return True

        host = _LaunchOcrHost()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            init_r = json.loads(android_entry.init_runtime(str(root), host))
            self.assertTrue(init_r["ok"])
            self.assertEqual(init_r["active_profile_id"], "default")

            # 1) 演出记录：写入 3 条记录（含 2 条 AP），验证统计与时间倒序查询及清空
            store = RecordStore(str(root / "data"))
            store.append(
                PlayResult(
                    timestamp="2026-12-30T10:00:00",
                    song_title="Song A",
                    difficulty="hard",
                    method="chart",
                    counts=ResultCounts(counts={"perfect": 500, "great": 2, "good": 0, "bad": 0, "miss": 0}, score=1_800_000),
                    offset_ms=-20.0,
                    max_late_ms=5.2,
                    live_mode="solo",
                )
            )
            store.append(
                PlayResult(
                    timestamp="2026-12-30T10:05:00",
                    song_title="BIBBIDIBA",
                    difficulty="expert",
                    method="chart",
                    counts=ResultCounts(counts={"perfect": 700, "great": 0, "good": 0, "bad": 0, "miss": 0}, score=2_400_000),
                    offset_ms=-19.5,
                    max_late_ms=3.1,
                    live_mode="multi_grade",
                )
            )
            store.append(
                PlayResult(
                    timestamp="2026-12-30T10:10:00",
                    song_title="六兆年",
                    difficulty="expert",
                    method="chart",
                    counts=ResultCounts(counts={"perfect": 900, "great": 0, "good": 0, "bad": 0, "miss": 0}, score=3_000_000),
                    offset_ms=-20.0,
                    max_late_ms=4.0,
                    live_mode="solo",
                )
            )
            recs = json.loads(android_entry.get_play_records(limit=2))
            self.assertTrue(recs["ok"])
            self.assertEqual(recs["total_plays"], 3)
            self.assertEqual(recs["ap_count"], 2)
            self.assertAlmostEqual(recs["ap_rate"], 66.67, places=2)
            self.assertEqual(recs["avg_score"], 2_400_000)
            self.assertEqual(recs["best_score"], 3_000_000)
            self.assertEqual(len(recs["items"]), 2)
            self.assertEqual(recs["items"][0]["title"], "六兆年")
            self.assertTrue(recs["items"][0]["is_ap"])
            self.assertEqual(recs["items"][1]["title"], "BIBBIDIBA")

            clr = json.loads(android_entry.clear_play_records())
            self.assertTrue(clr["ok"])
            self.assertEqual(clr["cleared"], 3)
            self.assertEqual(json.loads(android_entry.get_play_records())["total_plays"], 0)

            # 2) 多配置方案 CRUD、隔离持久化与路径穿越安全拦截
            lp0 = json.loads(android_entry.list_profiles())
            self.assertTrue(lp0["ok"])
            self.assertEqual(lp0["active_id"], "default")
            self.assertEqual(len(lp0["profiles"]), 1)

            android_entry.save_ui_state(json.dumps({"tag": "default_ui"}))
            created = json.loads(android_entry.create_profile("小号冲榜"))
            self.assertTrue(created["ok"], created)
            pid = created["profile"]["id"]
            self.assertTrue(pid.startswith("p_"))

            sw = json.loads(android_entry.switch_profile(pid))
            self.assertTrue(sw["ok"], sw)
            self.assertEqual(sw["active_id"], pid)
            android_entry.save_ui_state(json.dumps({"tag": "alt_ui"}))
            android_entry.update_offset(-12.0)

            # 切回 default 验证 UI 状态、offset 与文件目录严格隔离
            sw_back = json.loads(android_entry.switch_profile("default"))
            self.assertTrue(sw_back["ok"])
            self.assertEqual(json.loads(android_entry.load_ui_state())["state"]["tag"], "default_ui")
            self.assertAlmostEqual(sw_back["offset_ms"], -20.0, places=3)
            self.assertTrue((root / "profiles" / pid / "android_ui_state.json").is_file())
            self.assertTrue((root / "profiles" / pid / "config.yaml").is_file())

            # 重命名与非法路径穿越/删除默认配置拦截
            rn = json.loads(android_entry.rename_profile(pid, "活动专用"))
            self.assertTrue(rn["ok"])
            self.assertEqual(rn["profile"]["name"], "活动专用")
            self.assertFalse(json.loads(android_entry.switch_profile("../evil"))["ok"])
            self.assertFalse(json.loads(android_entry.delete_profile("../evil"))["ok"])
            self.assertFalse(json.loads(android_entry.delete_profile("p_bad/path"))["ok"])
            self.assertFalse(json.loads(android_entry.delete_profile("default"))["ok"])

            # 删除当前激活方案自动切回 default
            android_entry.switch_profile(pid)
            dl = json.loads(android_entry.delete_profile(pid))
            self.assertTrue(dl["ok"])
            self.assertEqual(dl["active_id"], "default")
            self.assertFalse((root / "profiles" / pid).exists())

            # 3) start_task_queue 串联 start_game -> daily -> fishing -> high_low -> puka_fight
            order_log: list[tuple[str, dict[str, object]]] = []
            done_q = threading.Event()

            class _QueueNav:
                humanizer = None

                def _sleep(self, _s: float) -> None:
                    pass

                def ensure_in_game(self, timeout_s: float = 90.0) -> None:
                    order_log.append(("ensure_in_game", {"timeout_s": timeout_s}))

                def go_home(self, timeout_s: float = 60.0) -> None:
                    order_log.append(("go_home", {"timeout_s": timeout_s}))

                def run_daily(self, jobs) -> list[str]:
                    order_log.append(("daily", {"jobs": list(jobs)}))
                    return []

            def _fake_fish(nav, **kw):
                order_log.append(("fishing", kw))
                return {"catches": 3, "best_streak": 3}

            def _fake_hl(nav, **kw):
                order_log.append(("high_low", kw))
                return {"games": 2, "wins": 2, "coins_collected": 4000}

            def _fake_puka(nav, **kw):
                order_log.append(("puka_fight", kw))
                done_q.set()
                return {"games": 2, "wins": 2}

            with (
                mock.patch("holodreams_auto.android_entry.make_navigator", return_value=_QueueNav()),
                mock.patch("holodreams_auto.mobile_minigames.run_mobile_fishing", side_effect=_fake_fish),
                mock.patch("holodreams_auto.mobile_minigames.run_mobile_high_low", side_effect=_fake_hl),
                mock.patch("holodreams_auto.mobile_minigames.run_mobile_puka_fight", side_effect=_fake_puka),
            ):
                qres = json.loads(
                    android_entry.start_task_queue(
                        json.dumps(
                            {
                                "continue_on_error": False,
                                "tasks": [
                                    {"mode": "start_game", "package": "com.example.holo", "timeout_s": 45},
                                    {"mode": "daily", "daily_jobs": ["park", "gifts"]},
                                    {"mode": "fishing", "target_catches": 5, "lead": 0.22, "fps": 30, "auto_nav": False},
                                    {"mode": "high_low", "strategy": "conservative", "max_coins": 15000, "auto_nav": False},
                                    {"mode": "puka_fight", "difficulty": "hard", "board_size": "4x4", "target_wins": 2, "auto_nav": False},
                                ],
                            },
                            ensure_ascii=False,
                        )
                    )
                )
                self.assertTrue(qres["ok"], qres)
                self.assertEqual(qres["queue_total"], 5)
                self.assertTrue(done_q.wait(timeout=3.0))
                android_entry.stop_play(timeout_s=3.0)

            self.assertEqual(host.launched_pkgs, ["com.example.holo"])
            self.assertEqual(
                [name for name, _ in order_log],
                ["ensure_in_game", "go_home", "daily", "fishing", "high_low", "puka_fight"],
            )
            fish_kw = dict(order_log[3][1])
            self.assertEqual(fish_kw["target_catches"], 5)
            self.assertAlmostEqual(float(fish_kw["lead"]), 0.22, places=3)
            hl_kw = dict(order_log[4][1])
            # 历史值 "conservative" 必须静默兼容映射为 "legacy"
            self.assertEqual(hl_kw["strategy"], "legacy")
            self.assertEqual(hl_kw["max_coins"], 15000)
            puka_kw = dict(order_log[5][1])
            self.assertEqual(puka_kw["difficulty"], "hard")
            self.assertEqual(puka_kw["board_size"], "4x4")
            self.assertEqual(puka_kw["target_wins"], 2)

    def test_apk_v11_static_audit_blob_hook_hl_2_strategies_cooking_ui_and_entry(self) -> None:
        """APK v11 静态与入口回归：holodori.best blob 下载 Hook、猜高低 2 策略兼容、拼配厨房 ONNX 桥与 UI 队列接入。"""
        app_java = REPO_ROOT / "android" / "app" / "src" / "main" / "java" / "dev" / "holoaa" / "app"
        res_layout = REPO_ROOT / "android" / "app" / "src" / "main" / "res" / "layout"

        # 1. BoardWebViewActivity.kt blob 下载 Hook & 独立 onDownloadError
        bw_txt = (app_java / "ui" / "BoardWebViewActivity.kt").read_text(encoding="utf-8")
        for tok in (
            "__HOLOAA_BLOB_DL_HOOKED__",
            "URL.createObjectURL",
            "URL.revokeObjectURL",
            "HTMLAnchorElement.prototype.click",
            "fun onDownloadError(",
            "injectBlobDownloadHook(",
            "MediaStore.Downloads",
            "isAllowedHolodoriHost(",
        ):
            self.assertIn(tok, bw_txt, f"BoardWebViewActivity.kt 缺少：{tok}")

        # 2. AndroidOnnxModelRunner.kt & AndroidHostBridge.kt
        onnx_runner_txt = (app_java / "onnx" / "AndroidOnnxModelRunner.kt").read_text(encoding="utf-8")
        for tok in (
            "fun ortRunFloat32Model(",
            "fun ortReleaseCookingModels(",
            "appContext.filesDir.canonicalFile",
            "OnnxJavaType.FLOAT",
            "OnnxJavaType.INT64",
        ):
            self.assertIn(tok, onnx_runner_txt, f"AndroidOnnxModelRunner.kt 缺少：{tok}")

        bridge_txt = (app_java / "bridge" / "AndroidHostBridge.kt").read_text(encoding="utf-8")
        for tok in (
            "ort_run_float32_model",
            "ort_release_cooking_models",
            "fun checkCookingModels(",
            "fun downloadCookingModels(",
        ):
            self.assertIn(tok, bridge_txt, f"AndroidHostBridge.kt 缺少：{tok}")

        # 3. 猜高低 2 策略 + 拼配厨房队列/配置弹窗
        store_txt = (app_java / "ui" / "AndroidUiStateStore.kt").read_text(encoding="utf-8")
        for tok in (
            'listOf("phased", "legacy")',
            "三阶段翻倍策略 (phased，推荐)",
            "稳健普通策略 (legacy)",
            'const val TASK_COOKING = "cooking"',
            "data class CookingConfig(",
            '"balanced", "aggressive", "conservative" -> "legacy"',
        ):
            self.assertIn(tok, store_txt, f"AndroidUiStateStore.kt 缺少：{tok}")

        dlg_xml = (res_layout / "dialog_config_minigame.xml").read_text(encoding="utf-8")
        for tok in (
            "最大局数（0 = 不限）",
            "最长运行秒数（0 = 不限）",
            "section_cooking",
            "spinner_cooking_mode",
            "spinner_cooking_point_model",
            "switch_cooking_zero_stamina",
            "txt_cooking_model_status",
            "btn_cooking_download_models",
        ):
            self.assertIn(tok, dlg_xml, f"dialog_config_minigame.xml 缺少：{tok}")

        # 4. android_entry.py 策略兼容 + cooking / auto_ticket 模式解析 + check_cooking_models
        with tempfile.TemporaryDirectory() as td:
            host = _MockAndroidHost(1600, 720)
            init_res = json.loads(android_entry.init_runtime(td, host))
            self.assertTrue(init_res["ok"])
            spec_hl_def = android_entry._prepare_auto_step_spec({"mode": "high_low"})
            self.assertEqual(spec_hl_def["minigame_opts"]["strategy"], "phased")
            for old_st in ("balanced", "aggressive", "conservative"):
                spec_old = android_entry._prepare_auto_step_spec({"mode": "high_low", "strategy": old_st})
                self.assertEqual(spec_old["minigame_opts"]["strategy"], "legacy")

            spec_ck = android_entry._prepare_auto_step_spec({
                "mode": "auto_ticket",
                "burst_after_dish": True,
                "zero_stamina": True,
                "point_model": "resnet18",
                "target_tickets": 10,
            })
            self.assertEqual(spec_ck["mode"], "cooking")
            self.assertTrue(spec_ck["minigame_opts"]["burst_after_dish"])
            self.assertTrue(spec_ck["minigame_opts"]["zero_stamina"])
            self.assertEqual(spec_ck["minigame_opts"]["point_model"], "resnet18")
            self.assertEqual(spec_ck["minigame_opts"]["target_tickets"], 10)

            chk = json.loads(android_entry.check_cooking_models("resnet18"))
            self.assertTrue(chk["ok"])
            self.assertFalse(chk["ready"])
            self.assertIn("missing_files", chk)


if __name__ == "__main__":
    unittest.main()
