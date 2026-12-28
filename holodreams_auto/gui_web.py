"""HoloDreams-Auto 现代 GPU 桌面端（pywebview + Edge WebView2 桥接后端）。

特点：
1. 原生 Windows Edge WebView2 GPU 加速渲染：120fps 丝滑动画与窗口缩放，0 黑块、0 卡顿、原生 HiDPI 清晰字号。
2. 100% 复用 ``config.yaml``、``gui_state.json``、多配置方案 ``ProfileManager``、CLI 子命令拼装、谱面同步、面板优化器与全局停止热键。
3. 精简冗余项：去除打歌页无效简报与视觉校准、移除拖动提示与开发者调试工具（轨道/网格/OCR/坐标拾取），聚焦一键日常、自动调面板、演出记录与设备设置。
"""

from __future__ import annotations

import base64
import ctypes
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageGrab

from . import __version__
from .config import (
    Config,
    load_config,
    parse_int_number,
    save_config,
    sync_config_aliases,
)
from .context import open_device
try:
    from .corner_popup import show_corner_popup
except ImportError:
    show_corner_popup = None  # type: ignore[assignment]
from .device.base import hidden_subprocess_kwargs
from .gui import (
    AP_S_DIFFICULTY_LABELS,
    AP_S_TARGET_LABELS,
    APP_ICON_ICO,
    APP_ICON_PNG,
    BACKEND_LABELS,
    BACKEND_TO_LABEL,
    CLEAR_MODE_SPECS,
    CLEAR_TASK_TO_PREFIX,
    DAILY_JOB_DEFS,
    FISHING_LANGUAGE_OPTIONS,
    GUI_STATE_FILE,
    HIGH_LOW_STRATEGY_LABELS,
    LANG_MODEL_LABELS,
    LANG_MODEL_TO_LABEL,
    PACKAGE_LABELS,
    PACKAGE_TO_LABEL,
    PC_INPUT_LABELS,
    PC_INPUT_TO_LABEL,
    PLAY_METHOD_LABELS,
    PLAY_METHOD_TO_LABEL,
    POST_ACTION_VALUES,
    ROOT,
    SONG_MODE_LABELS,
    TASK_QUEUE_DEFS,
    TASK_TITLE_MAP,
    TOUCH_LABELS,
    TOUCH_TO_LABEL,
    HoloDreamsApp,
    CHART_HUMANIZE_PREFIXES,
    _append_chart_humanize_args,
    _is_windows_admin,
    _resolve_worker_python,
    _set_windows_app_id,
    build_task_queue_steps,
    detect_mumu_path,
    format_chart_humanize_ms,
    format_chart_offset_ms,
    normalize_chart_humanize_fields,
    normalize_task_order,
    parse_chart_humanize_count,
    parse_chart_humanize_ms,
    parse_chart_offset_ms,
)
from .hotkey import GlobalHotkeyWatcher, normalize_stop_hotkey
from .player.chart import ChartError, cached_chart_count, cached_chart_stats, sync_all_charts
from .profiles import ProfileEntry, ProfileError, ProfileManager
from .records import RecordStore

UI_ASSETS_DIR = Path(__file__).resolve().parent / "ui_assets"
UI_INDEX_HTML = UI_ASSETS_DIR / "index.html"


def _win_clipboard_get_text() -> str:
    """在 Windows 下直接读取剪贴板文本（避免依赖 Tk 主线程）。"""
    if os.name == "nt":
        try:
            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            CF_UNICODETEXT = 13
            if not user32.OpenClipboard(None):
                return ""
            try:
                user32.GetClipboardData.restype = ctypes.c_void_p
                handle = user32.GetClipboardData(CF_UNICODETEXT)
                if not handle:
                    return ""
                kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
                kernel32.GlobalLock.restype = ctypes.c_void_p
                kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
                ptr = kernel32.GlobalLock(handle)
                if not ptr:
                    return ""
                try:
                    return ctypes.wstring_at(ptr)
                finally:
                    kernel32.GlobalUnlock(handle)
            finally:
                user32.CloseClipboard()
        except Exception:
            pass
    try:
        import tkinter as tk

        r = tk.Tk()
        r.withdraw()
        try:
            return r.clipboard_get()
        finally:
            r.destroy()
    except Exception:
        return ""


def _win_clipboard_set_text(text: str) -> bool:
    """在 Windows 下直接写入剪贴板文本（避免依赖 Tk 主线程）。"""
    if os.name == "nt":
        try:
            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            CF_UNICODETEXT = 13
            GMEM_MOVEABLE = 0x0002
            data = text.encode("utf-16-le") + b"\x00\x00"
            if not user32.OpenClipboard(None):
                return False
            try:
                user32.EmptyClipboard()
                kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
                kernel32.GlobalAlloc.restype = ctypes.c_void_p
                kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
                kernel32.GlobalLock.restype = ctypes.c_void_p
                kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
                user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
                user32.SetClipboardData.restype = ctypes.c_void_p
                hmem = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
                if not hmem:
                    return False
                ptr = kernel32.GlobalLock(hmem)
                if not ptr:
                    return False
                try:
                    ctypes.memmove(ptr, data, len(data))
                finally:
                    kernel32.GlobalUnlock(hmem)
                user32.SetClipboardData(CF_UNICODETEXT, hmem)
                return True
            finally:
                user32.CloseClipboard()
        except Exception:
            pass
    try:
        import tkinter as tk

        r = tk.Tk()
        r.withdraw()
        try:
            r.clipboard_clear()
            r.clipboard_append(text)
            r.update()
            return True
        finally:
            r.destroy()
    except Exception:
        return False


def _atomic_write_json(path: Path, payload_obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(payload_obj, ensure_ascii=False, indent=2).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class DesktopBridge:
    """暴露给 WebView2 前端的线程安全 API 桥接器（所有内部状态均以下划线开头）。"""

    def __init__(self, config_path: str | Path = "config.yaml", profile: str | None = None) -> None:
        self._window: Any = None
        self._lock = threading.RLock()
        self._profile_mgr = ProfileManager(
            default_config_path=Path(config_path),
            default_gui_state_path=GUI_STATE_FILE,
        )
        if profile:
            chosen = self._profile_mgr.get_profile(profile) or self._profile_mgr.active_profile()
        elif Path(config_path).name.lower() != "config.yaml":
            chosen = self._profile_mgr.get_profile("default") or self._profile_mgr.active_profile()
        else:
            chosen = self._profile_mgr.active_profile()
        self._active_profile: ProfileEntry = chosen
        self._config_path = chosen.config_path
        self._gui_state_path = chosen.gui_state_path
        self._cfg: Config = load_config(self._config_path)
        self._gui_state: dict[str, Any] = self._load_gui_state_from_disk()
        self._selected_task: str = "daily"
        self._debug_log: bool = False

        self._logs: deque[dict[str, Any]] = deque(maxlen=2000)
        self._log_seq: int = 0
        self._worker_proc: subprocess.Popen | None = None
        self._worker_thread: threading.Thread | None = None
        self._stop_requested = threading.Event()
        self._running: bool = False
        self._status_text: str = "空闲就绪"

        self._chart_sync_stop = threading.Event()
        self._chart_sync_thread: threading.Thread | None = None
        self._chart_syncing: bool = False
        self._chart_status_text: str = self._format_chart_cache_status()

        self._board_plans: list[Any] = []
        self._board_materials: dict[str, Any] = {}
        self._board_selected_idx: int = 0
        self._board_fast_path: bool = True
        self._board_connect: bool = True
        self._board_skip_matched: bool = True
        self._board_reconcile: bool = False
        self._board_dry_run: bool = False

        self._hotkey_watcher = GlobalHotkeyWatcher(
            self._cfg.device.stop_hotkey,
            self._on_global_stop_hotkey,
        )
        self._hotkey_watcher.start()

        hk = normalize_stop_hotkey(self._cfg.device.stop_hotkey)
        hk_tip = f"；游戏前台运行中按 {hk} 可随时停止任务" if hk != "none" else ""
        self._append_log(
            "INFO",
            f"HoloDreams-Auto v{__version__} 已就绪（配置方案：{self._active_profile.name}{hk_tip}）。",
        )

    def _attach_window(self, window: Any) -> None:
        self._window = window

    def _window_title(self) -> str:
        admin_tag = " [管理员]" if (os.name == "nt" and _is_windows_admin()) else ""
        return f"HoloDreams-Auto v{__version__} [{self._active_profile.name}]{admin_tag}"

    def _update_window_title(self) -> None:
        win = self._window
        if win is not None:
            try:
                win.set_title(self._window_title())
            except Exception:
                pass

    # ------------------------------------------------------------ 状态读取与持久化

    def _default_gui_state(self) -> dict[str, Any]:
        default_pm = PLAY_METHOD_TO_LABEL.get(self._cfg.game.play_method, list(PLAY_METHOD_LABELS.keys())[0])
        default_diff = (self._cfg.game.difficulty or "expert").upper()
        if default_diff not in ("EASY", "NORMAL", "HARD", "EXPERT"):
            default_diff = "EXPERT"
        st: dict[str, Any] = {
            "queue_start": True,
            "queue_daily": True,
            "queue_clear_solo": True,
            "queue_clear_multi_grade": False,
            "queue_clear_multi_party": False,
            "queue_score": False,
            "queue_ap_s": False,
            "queue_high_low": False,
            "queue_fishing": False,
            "task_order": [k for k, _, _ in TASK_QUEUE_DEFS],
            "post_action": "无动作",
            "score_lb_cost": "0",
            "score_max_plays": "0",
            "score_play_method": default_pm,
            "score_difficulty": default_diff,
            "score_song_mode": "当前曲目 (current)",
            "score_song_list": "",
            "aps_target": list(AP_S_TARGET_LABELS.keys())[0],
            "aps_difficulty": "EXPERT",
            "aps_retries": "2",
            "aps_lb_cost": "0",
            "aps_max_plays": "0",
            "aps_play_method": default_pm,
            "aps_use_filter": True,
            "high_low_strategy": list(HIGH_LOW_STRATEGY_LABELS.keys())[0],
            "high_low_max_coins": "20000",
            "high_low_auto_nav": True,
            "fishing_language": "auto",
            "fishing_target_catches": "0",
            "fishing_target_streak": "0",
            "fishing_max_seconds": "0",
            "fishing_lead": "0.20",
            "fishing_fps": "40",
            "fishing_once": False,
            "fishing_auto_nav": True,
            "standalone_play_method": "看谱打歌（推荐）",
            "standalone_song": "",
            "standalone_difficulty": "EXPERT",
            "standalone_loop": True,
            "standalone_no_life_guard": True,
            "standalone_offset_ms": format_chart_offset_ms(float(getattr(self._cfg.play, "chart_offset_ms", 0.0) or 0.0)),
            "daily_jobs": {k: default for k, _, default in DAILY_JOB_DEFS},
        }
        for prefix, spec in CLEAR_MODE_SPECS.items():
            st.update(
                {
                    f"{prefix}_play_method": default_pm,
                    f"{prefix}_difficulty": default_diff,
                    f"{prefix}_song_mode": "当前曲目 (current)",
                    f"{prefix}_song_list": "",
                    f"{prefix}_multi_pickup": bool(spec["default_pickup"]),
                    f"{prefix}_multi_reselect_leader": bool(spec["default_reselect"]),
                    f"{prefix}_lb_cost": spec["default_lb_cost"],
                    f"{prefix}_max_plays": "0",
                    f"{prefix}_target_event_pt": "0",
                    f"{prefix}_target_event_badges": "0",
                    f"{prefix}_lb_refill": False,
                    f"{prefix}_refill_limit": "0",
                }
            )
        for hp in CHART_HUMANIZE_PREFIXES:
            st[f"{hp}_humanize_enabled"] = False
            st[f"{hp}_humanize_count"] = "8"
            st[f"{hp}_humanize_min_ms"] = "28"
            st[f"{hp}_humanize_max_ms"] = "42"
        return st

    def _normalize_gui_state(self, base: dict[str, Any]) -> dict[str, Any]:
        # 兼容旧版 queue_clear 字段
        if not any(k in base for k in ("queue_clear_solo", "queue_clear_multi_grade", "queue_clear_multi_party")):
            legacy = bool(base.get("queue_clear", True))
            base["queue_clear_solo"] = legacy
            base["queue_clear_multi_grade"] = False
            base["queue_clear_multi_party"] = False
        base["task_order"] = normalize_task_order(base.get("task_order"))
        dj = dict(base.get("daily_jobs") or {})
        base["daily_jobs"] = {k: bool(dj.get(k, default)) for k, _, default in DAILY_JOB_DEFS}
        if base.get("post_action") not in POST_ACTION_VALUES:
            base["post_action"] = "无动作"
        for prefix, spec in CLEAR_MODE_SPECS.items():
            pm = str(base.get(f"{prefix}_play_method", ""))
            if pm not in PLAY_METHOD_LABELS:
                base[f"{prefix}_play_method"] = PLAY_METHOD_TO_LABEL.get(
                    self._cfg.game.play_method, list(PLAY_METHOD_LABELS.keys())[0]
                )
            diff = str(base.get(f"{prefix}_difficulty", "EXPERT")).strip().upper()
            base[f"{prefix}_difficulty"] = diff if diff in ("EASY", "NORMAL", "HARD", "EXPERT") else "EXPERT"
            sm = str(base.get(f"{prefix}_song_mode", "当前曲目 (current)"))
            base[f"{prefix}_song_mode"] = sm if sm in SONG_MODE_LABELS else "当前曲目 (current)"
            if not str(base.get(f"{prefix}_lb_cost", "")).strip():
                base[f"{prefix}_lb_cost"] = spec["default_lb_cost"]
        if str(base.get("standalone_play_method", "")) not in ("看谱打歌（推荐）", "实时视觉"):
            base["standalone_play_method"] = "看谱打歌（推荐）"
        if str(base.get("standalone_difficulty", "")).strip() not in ("自动识别", "EXPERT", "HARD", "NORMAL", "EASY"):
            base["standalone_difficulty"] = "EXPERT"
        for hp in CHART_HUMANIZE_PREFIXES:
            h_en, h_cnt, h_min, h_max = normalize_chart_humanize_fields(
                base.get(f"{hp}_humanize_enabled", False),
                base.get(f"{hp}_humanize_count", "8"),
                base.get(f"{hp}_humanize_min_ms", "28"),
                base.get(f"{hp}_humanize_max_ms", "42"),
            )
            base[f"{hp}_humanize_enabled"] = h_en
            base[f"{hp}_humanize_count"] = h_cnt
            base[f"{hp}_humanize_min_ms"] = h_min
            base[f"{hp}_humanize_max_ms"] = h_max
        return base

    def _load_gui_state_from_disk(self) -> dict[str, Any]:
        base = self._default_gui_state()
        loaded: dict[str, Any] | None = None
        if self._gui_state_path.is_file():
            try:
                raw = json.loads(self._gui_state_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    loaded = raw
                    base.update(loaded)
            except Exception:
                pass
        # 老用户平滑迁移：cfg.play.chart_offset_ms == 0 且旧 gui_state.json 有非零 standalone_offset_ms 时迁移一次
        cfg_off = parse_chart_offset_ms(getattr(self._cfg.play, "chart_offset_ms", 0.0))
        if cfg_off is None:
            cfg_off = 0.0
        if abs(cfg_off) < 1e-9 and loaded is not None and "standalone_offset_ms" in loaded:
            legacy_off = parse_chart_offset_ms(loaded.get("standalone_offset_ms"))
            if legacy_off is not None and abs(legacy_off) >= 1e-9:
                cfg_off = legacy_off
                self._cfg.play.chart_offset_ms = cfg_off
                try:
                    save_config(self._cfg, self._config_path)
                except Exception:
                    pass
        self._cfg.play.chart_offset_ms = cfg_off
        base["standalone_offset_ms"] = format_chart_offset_ms(cfg_off)
        return self._normalize_gui_state(base)

    def _chart_cache_dir_path(self) -> Path:
        raw = str(getattr(self._cfg.play, "chart_cache_dir", "data/charts") or "data/charts")
        p = Path(raw)
        return p if p.is_absolute() else (ROOT / p)

    def _format_chart_cache_status(self) -> str:
        cnt = cached_chart_count(self._chart_cache_dir_path())
        return f"已缓存 {cnt} 份谱面"

    def _config_to_dict(self) -> dict[str, Any]:
        cfg = self._cfg
        ch = (cfg.notify.channel or "").strip()
        return {
            "backend_label": BACKEND_TO_LABEL.get(cfg.device.backend, "MuMu 模拟器 (12/15)"),
            "backend": cfg.device.backend,
            "mumu_path": detect_mumu_path(cfg.device.mumu_path),
            "instance": str(cfg.device.instance),
            "touch": TOUCH_TO_LABEL.get(cfg.device.touch, list(TOUCH_LABELS.keys())[0]),
            "package": PACKAGE_TO_LABEL.get(cfg.device.package, list(PACKAGE_LABELS.keys())[0]),
            "lang_model": LANG_MODEL_TO_LABEL.get(cfg.loop.ocr_model, list(LANG_MODEL_LABELS.keys())[0]),
            "win_title": cfg.device.window_title or "hololive",
            "pc_input": PC_INPUT_TO_LABEL.get(cfg.device.pc_input_mode, list(PC_INPUT_LABELS.keys())[0]),
            "pc_keys": cfg.device.pc_lane_keys or "S,D,F,J,K,L",
            "stop_hotkey": normalize_stop_hotkey(cfg.device.stop_hotkey),
            "target_score": str(cfg.loop.target_score or 0),
            "note_speed": f"{cfg.game.note_speed:g}",
            "chart_offset_ms": format_chart_offset_ms(float(getattr(cfg.play, "chart_offset_ms", 0.0) or 0.0)),
            "chart_humanize_enabled": bool(getattr(cfg.play, "chart_humanize_enabled", False)),
            "chart_humanize_count": str(max(0, min(500, int(getattr(cfg.play, "chart_humanize_count", 8) or 0)))),
            "chart_humanize_min_ms": format_chart_humanize_ms(float(getattr(cfg.play, "chart_humanize_min_ms", 28.0))),
            "chart_humanize_max_ms": format_chart_humanize_ms(float(getattr(cfg.play, "chart_humanize_max_ms", 42.0))),
            "notify_channel": ch if ch else "关闭",
            "notify_target": cfg.notify.target or "",
        }

    def _serialize_bootstrap(self) -> dict[str, Any]:
        icon_data_url = ""
        try:
            if APP_ICON_PNG.is_file():
                b64 = base64.b64encode(APP_ICON_PNG.read_bytes()).decode("ascii")
                icon_data_url = f"data:image/png;base64,{b64}"
        except Exception:
            pass
        return {
            "version": __version__,
            "is_admin": os.name == "nt" and _is_windows_admin(),
            "icon_data_url": icon_data_url,
            "active_profile": {"id": self._active_profile.id, "name": self._active_profile.name},
            "profiles": [
                {"id": p.id, "name": p.name, "is_default": p.id == "default"}
                for p in self._profile_mgr.list_profiles()
            ],
            "config": self._config_to_dict(),
            "gui_state": dict(self._gui_state),
            "selected_task": self._selected_task,
            "debug_log": self._debug_log,
            "running": self._running,
            "status_text": self._status_text,
            "chart_syncing": self._chart_syncing,
            "chart_status_text": self._chart_status_text,
            "options": {
                "backends": list(BACKEND_LABELS.keys()),
                "play_methods": list(PLAY_METHOD_LABELS.keys()),
                "song_modes": list(SONG_MODE_LABELS.keys()),
                "packages": list(PACKAGE_LABELS.keys()),
                "touches": list(TOUCH_LABELS.keys()),
                "lang_models": list(LANG_MODEL_LABELS.keys()),
                "hl_strategies": list(HIGH_LOW_STRATEGY_LABELS.keys()),
                "aps_targets": list(AP_S_TARGET_LABELS.keys()),
                "aps_difficulties": list(AP_S_DIFFICULTY_LABELS.keys()),
                "fishing_languages": list(FISHING_LANGUAGE_OPTIONS),
                "post_actions": list(POST_ACTION_VALUES),
                "notify_channels": ["关闭", "ntfy", "serverchan", "bark", "webhook"],
                "daily_jobs": [{"key": k, "label": lbl, "default": d} for k, lbl, d in DAILY_JOB_DEFS],
                "tasks": [{"key": k, "title": title, "default": d} for k, title, d in TASK_QUEUE_DEFS],
                "clear_specs": CLEAR_MODE_SPECS,
                "standalone_methods": ["看谱打歌（推荐）", "实时视觉"],
                "standalone_difficulties": ["自动识别", "EXPERT", "HARD", "NORMAL", "EASY"],
            },
        }

    # ------------------------------------------------------------ 暴露给 JS 的核心 API

    def get_bootstrap(self) -> dict[str, Any]:
        with self._lock:
            return self._serialize_bootstrap()

    def poll_updates(self, after_seq: int = 0) -> dict[str, Any]:
        with self._lock:
            new_logs = [entry for entry in self._logs if entry["seq"] > after_seq]
            return {
                "logs": new_logs,
                "last_seq": self._log_seq,
                "running": self._running,
                "status_text": self._status_text,
                "chart_syncing": self._chart_syncing,
                "chart_status_text": self._chart_status_text,
                "stop_hotkey": normalize_stop_hotkey(self._cfg.device.stop_hotkey),
            }

    def save_state(self, payload: dict[str, Any], notify_log: bool = False) -> dict[str, Any]:
        with self._lock:
            cfg_in = dict(payload.get("config") or {})
            st_in = dict(payload.get("gui_state") or {})
            if "selected_task" in payload and (
                str(payload["selected_task"]) in TASK_TITLE_MAP
                or str(payload["selected_task"]) == "standalone_play"
            ):
                self._selected_task = str(payload["selected_task"])
            if "debug_log" in payload:
                self._debug_log = bool(payload["debug_log"])

            prev_cfg_off = parse_chart_offset_ms(getattr(self._cfg.play, "chart_offset_ms", 0.0))
            if prev_cfg_off is None:
                prev_cfg_off = 0.0
            prev_st_off = parse_chart_offset_ms(self._gui_state.get("standalone_offset_ms"))
            if prev_st_off is None:
                prev_st_off = prev_cfg_off

            if st_in:
                self._gui_state.update(st_in)
            self._normalize_gui_state(self._gui_state)

            cfg = self._cfg
            new_cfg_off = parse_chart_offset_ms(cfg_in.get("chart_offset_ms")) if "chart_offset_ms" in cfg_in else None
            new_st_off = (
                parse_chart_offset_ms(st_in.get("standalone_offset_ms")) if "standalone_offset_ms" in st_in else None
            )
            cfg_off_changed = new_cfg_off is not None and abs(new_cfg_off - prev_cfg_off) > 1e-9
            st_off_changed = new_st_off is not None and abs(new_st_off - prev_st_off) > 1e-9
            if cfg_off_changed:
                chosen_chart_off = new_cfg_off
            elif st_off_changed:
                chosen_chart_off = new_st_off
            else:
                chosen_chart_off = prev_cfg_off
            cfg.play.chart_offset_ms = chosen_chart_off
            self._gui_state["standalone_offset_ms"] = format_chart_offset_ms(chosen_chart_off)
            if cfg_in:
                if "backend_label" in cfg_in:
                    cfg.device.backend = BACKEND_LABELS.get(str(cfg_in["backend_label"]), cfg.device.backend)
                if "mumu_path" in cfg_in:
                    cfg.device.mumu_path = str(cfg_in["mumu_path"]).strip() or r"D:\MuMuPlayer"
                if "instance" in cfg_in:
                    try:
                        cfg.device.instance = max(0, int(str(cfg_in["instance"]).strip() or "0"))
                    except ValueError:
                        cfg.device.instance = 0
                if "touch" in cfg_in:
                    cfg.device.touch = TOUCH_LABELS.get(str(cfg_in["touch"]), "mumu")
                if "package" in cfg_in:
                    cfg.device.package = PACKAGE_LABELS.get(str(cfg_in["package"]), "auto")
                if "lang_model" in cfg_in:
                    cfg.loop.ocr_model = LANG_MODEL_LABELS.get(str(cfg_in["lang_model"]), "")
                if "win_title" in cfg_in:
                    cfg.device.window_title = str(cfg_in["win_title"]).strip() or "hololive"
                if "pc_input" in cfg_in:
                    cfg.device.pc_input_mode = PC_INPUT_LABELS.get(str(cfg_in["pc_input"]), "sendinput")
                if "pc_keys" in cfg_in:
                    cfg.device.pc_lane_keys = str(cfg_in["pc_keys"]).strip() or "S,D,F,J,K,L"
                if "stop_hotkey" in cfg_in:
                    hk = normalize_stop_hotkey(str(cfg_in["stop_hotkey"]))
                    cfg.device.stop_hotkey = hk
                    self._hotkey_watcher.set_hotkey(hk)
                if "target_score" in cfg_in:
                    try:
                        cfg.loop.target_score = max(0, parse_int_number(str(cfg_in["target_score"]), default=0))
                    except ValueError:
                        cfg.loop.target_score = 0
                if "note_speed" in cfg_in:
                    raw_sp = str(cfg_in["note_speed"]).strip()
                    if raw_sp:
                        try:
                            cfg.game.note_speed = max(1.0, min(12.0, float(raw_sp)))
                        except ValueError:
                            pass
                if "chart_humanize_enabled" in cfg_in:
                    cfg.play.chart_humanize_enabled = bool(cfg_in["chart_humanize_enabled"])
                if "chart_humanize_count" in cfg_in:
                    parsed_cnt = parse_chart_humanize_count(cfg_in["chart_humanize_count"])
                    if parsed_cnt is not None:
                        cfg.play.chart_humanize_count = parsed_cnt
                if "chart_humanize_min_ms" in cfg_in:
                    parsed_min = parse_chart_humanize_ms(cfg_in["chart_humanize_min_ms"])
                    if parsed_min is not None:
                        cfg.play.chart_humanize_min_ms = parsed_min
                if "chart_humanize_max_ms" in cfg_in:
                    parsed_max = parse_chart_humanize_ms(cfg_in["chart_humanize_max_ms"])
                    if parsed_max is not None:
                        cfg.play.chart_humanize_max_ms = parsed_max
                if cfg.play.chart_humanize_min_ms > cfg.play.chart_humanize_max_ms:
                    cfg.play.chart_humanize_min_ms, cfg.play.chart_humanize_max_ms = (
                        cfg.play.chart_humanize_max_ms,
                        cfg.play.chart_humanize_min_ms,
                    )
                if "notify_channel" in cfg_in:
                    ch = str(cfg_in["notify_channel"]).strip()
                    cfg.notify.channel = "" if ch == "关闭" else ch
                if "notify_target" in cfg_in:
                    cfg.notify.target = str(cfg_in["notify_target"]).strip()

            # 同步兼容字段到 config.yaml（按当前选中的清体力模式，绝不串扰）
            sync_prefix = self._active_clear_sync_prefix()
            spec = CLEAR_MODE_SPECS[sync_prefix]
            st = self._gui_state
            cfg.game.live_mode = spec["live_mode"]
            pm = PLAY_METHOD_LABELS.get(str(st.get(f"{sync_prefix}_play_method", "")), "vision")
            cfg.game.play_method = pm
            cfg.loop.auto_live = pm == "auto_ticket"
            cfg.play.mode = "chart" if pm == "chart" else "vision"
            diff = str(st.get(f"{sync_prefix}_difficulty", "expert")).strip().lower() or "expert"
            cfg.game.difficulty = diff
            cfg.loop.difficulty = diff
            sm = (
                SONG_MODE_LABELS.get(str(st.get(f"{sync_prefix}_song_mode", "")), "current")
                if spec["has_song_select"]
                else "current"
            )
            cfg.loop.song_mode = sm
            cfg.loop.random_each = sm == "random"
            song_txt = str(st.get(f"{sync_prefix}_song_list", "")).strip() if spec["has_song_select"] else ""
            cfg.loop.song_list = song_txt
            cfg.loop.song = song_txt if song_txt else None
            cfg.loop.multi_pickup = (
                bool(st.get(f"{sync_prefix}_multi_pickup", spec["default_pickup"])) if spec["has_pickup"] else False
            )
            cfg.loop.multi_reselect_leader = (
                bool(st.get(f"{sync_prefix}_multi_reselect_leader", False)) if spec["has_reselect"] else False
            )
            lb_auto, lb_cost = HoloDreamsApp._parse_lb_cost_label(
                str(st.get(f"{sync_prefix}_lb_cost", spec["default_lb_cost"])),
                default_cost=int(spec["default_lb_cost"]),
            )
            cfg.game.lb_auto = lb_auto
            cfg.game.lb_cost = lb_cost
            try:
                cfg.loop.runs = max(0, int(str(st.get(f"{sync_prefix}_max_plays", "0")).strip() or "0"))
            except ValueError:
                cfg.loop.runs = 0
            try:
                cfg.loop.target_event_pt = max(0, parse_int_number(str(st.get(f"{sync_prefix}_target_event_pt", "0")), default=0))
            except ValueError:
                cfg.loop.target_event_pt = 0
            try:
                cfg.loop.target_event_badges = max(
                    0, parse_int_number(str(st.get(f"{sync_prefix}_target_event_badges", "0")), default=0)
                )
            except ValueError:
                cfg.loop.target_event_badges = 0
            cfg.game.lb_refill = bool(st.get(f"{sync_prefix}_lb_refill", False))
            try:
                cfg.game.lb_refill_limit = max(0, int(str(st.get(f"{sync_prefix}_refill_limit", "0")).strip() or "0"))
            except ValueError:
                cfg.game.lb_refill_limit = 0

            sync_config_aliases(cfg)
            save_config(cfg, self._config_path)
            _atomic_write_json(self._gui_state_path, self._gui_state)
            if notify_log:
                self._append_log("OK", f"已保存配置到 {self._config_path.name}")
            return {"ok": True, "config": self._config_to_dict(), "gui_state": dict(self._gui_state)}

    def _active_clear_sync_prefix(self) -> str:
        if self._selected_task in CLEAR_TASK_TO_PREFIX:
            return CLEAR_TASK_TO_PREFIX[self._selected_task]
        st = self._gui_state
        if st.get("queue_clear_multi_grade") and not st.get("queue_clear_solo"):
            return "grade"
        if st.get("queue_clear_multi_party") and not st.get("queue_clear_solo"):
            return "party"
        return "solo"

    # ------------------------------------------------------------ 命令参数拼装（与 GUI 完全一致）

    def _args_for_clear_mode(self, prefix: str) -> list[str]:
        spec = CLEAR_MODE_SPECS[prefix]
        st = self._gui_state
        lb_auto, lb_cost = HoloDreamsApp._parse_lb_cost_label(
            str(st.get(f"{prefix}_lb_cost", spec["default_lb_cost"])),
            default_cost=int(spec["default_lb_cost"]),
        )

        def _num(field: str) -> int:
            try:
                return max(0, parse_int_number(str(st.get(f"{prefix}_{field}", "0")), default=0))
            except ValueError:
                return 0

        runs_val = _num("max_plays")
        is_party = spec["live_mode"] == "multi_party"
        return HoloDreamsApp._assemble_live_args(
            difficulty=str(st.get(f"{prefix}_difficulty", "expert")).strip().lower() or "expert",
            live_mode=spec["live_mode"],
            song_mode=SONG_MODE_LABELS.get(str(st.get(f"{prefix}_song_mode", "")), "current")
            if spec["has_song_select"]
            else "current",
            song=(str(st.get(f"{prefix}_song_list", "")).strip() or None) if spec["has_song_select"] else None,
            multi_pickup=bool(st.get(f"{prefix}_multi_pickup", spec["default_pickup"])) if spec["has_pickup"] else False,
            multi_reselect_leader=bool(st.get(f"{prefix}_multi_reselect_leader", False))
            if spec["has_reselect"]
            else False,
            play_method=PLAY_METHOD_LABELS.get(str(st.get(f"{prefix}_play_method", "")), "vision"),
            runs=runs_val if runs_val > 0 else None,
            target_pt=_num("target_event_pt"),
            target_badges=_num("target_event_badges"),
            target_score=0,
            lb_auto=lb_auto,
            lb_cost=lb_cost,
            lb_refill=bool(st.get(f"{prefix}_lb_refill", False)),
            lb_refill_limit=_num("refill_limit"),
            clear_boost=False if is_party else bool(spec["clear_boost"]),
            explicit_no_clear=is_party,
            chart_humanize=(
                st.get(f"{prefix}_humanize_enabled", False),
                st.get(f"{prefix}_humanize_count", "8"),
                st.get(f"{prefix}_humanize_min_ms", "28"),
                st.get(f"{prefix}_humanize_max_ms", "42"),
            ),
        )

    def _args_for_score(self) -> list[str]:
        st = self._gui_state
        try:
            score_runs = max(0, int(str(st.get("score_max_plays", "0")).strip() or "0"))
        except ValueError:
            score_runs = 0
        lb_auto, lb_cost = HoloDreamsApp._parse_lb_cost_label(str(st.get("score_lb_cost", "0")), default_cost=0)
        return HoloDreamsApp._assemble_live_args(
            difficulty=str(st.get("score_difficulty", "expert")).strip().lower() or "expert",
            live_mode="solo",
            song_mode=SONG_MODE_LABELS.get(str(st.get("score_song_mode", "")), "current"),
            song=str(st.get("score_song_list", "")).strip() or None,
            multi_pickup=False,
            multi_reselect_leader=False,
            play_method=PLAY_METHOD_LABELS.get(str(st.get("score_play_method", "")), "vision"),
            runs=score_runs,
            target_pt=0,
            target_badges=0,
            target_score=self._cfg.loop.target_score,
            lb_auto=lb_auto,
            lb_cost=lb_cost,
            explicit_no_clear=True,
            chart_humanize=(
                st.get("score_humanize_enabled", False),
                st.get("score_humanize_count", "8"),
                st.get("score_humanize_min_ms", "28"),
                st.get("score_humanize_max_ms", "42"),
            ),
        )

    def _args_for_ap_s(self) -> list[str]:
        st = self._gui_state
        target = AP_S_TARGET_LABELS.get(str(st.get("aps_target", "")), "both")
        diff = AP_S_DIFFICULTY_LABELS.get(str(st.get("aps_difficulty", "")), "expert")
        try:
            retries = max(1, int(str(st.get("aps_retries", "2")).strip() or "2"))
        except ValueError:
            retries = 2
        try:
            max_plays = max(0, int(str(st.get("aps_max_plays", "0")).strip() or "0"))
        except ValueError:
            max_plays = 0
        play_method = PLAY_METHOD_LABELS.get(str(st.get("aps_play_method", "")), "vision")
        lb_raw = str(st.get("aps_lb_cost", "0")).strip()
        args = [
            "ap-s",
            "--target",
            target,
            "-d",
            diff,
            "--retries",
            str(retries),
            "-n",
            str(max_plays),
            "--play-mode",
            play_method,
        ]
        if lb_raw.startswith("自动"):
            args.append("--lb-auto")
        elif lb_raw.startswith("保持"):
            args.append("--lb-keep")
        else:
            try:
                lb_val = max(0, min(10, int(lb_raw or "0")))
            except ValueError:
                lb_val = 0
            args += ["--lb-cost", str(lb_val)]
        if not bool(st.get("aps_use_filter", True)):
            args.append("--no-game-filter")
        if play_method == "chart":
            _append_chart_humanize_args(
                args,
                st.get("aps_humanize_enabled", False),
                st.get("aps_humanize_count", "8"),
                st.get("aps_humanize_min_ms", "28"),
                st.get("aps_humanize_max_ms", "42"),
            )
        return args

    def _args_for_high_low(self) -> list[str]:
        st = self._gui_state
        strat = HIGH_LOW_STRATEGY_LABELS.get(str(st.get("high_low_strategy", "")), "legacy")
        try:
            cap = max(0, int(str(st.get("high_low_max_coins", "20000")).strip() or "20000"))
        except ValueError:
            cap = 20000
        args = ["high-low", "--strategy", strat, "--max-coins", str(cap)]
        if not bool(st.get("high_low_auto_nav", True)):
            args.append("--no-auto-nav")
        return args

    def _args_for_fishing(self) -> list[str]:
        st = self._gui_state

        def _i(k: str, d: int) -> int:
            try:
                return max(0, int(str(st.get(k, d)).strip() or str(d)))
            except ValueError:
                return d

        def _f(k: str, d: float, lo: float) -> float:
            try:
                return max(lo, float(str(st.get(k, d)).strip() or str(d)))
            except ValueError:
                return d

        lang = str(st.get("fishing_language", "auto")).strip()
        if lang not in FISHING_LANGUAGE_OPTIONS:
            lang = "auto"
        args = [
            "fishing",
            "--stop-hotkey",
            "none",
            "--language",
            lang,
            "--target-catches",
            str(_i("fishing_target_catches", 0)),
            "--target-streak",
            str(_i("fishing_target_streak", 0)),
            "--max-seconds",
            f"{_f('fishing_max_seconds', 0.0, 0.0):g}",
            "--lead",
            f"{_f('fishing_lead', 0.20, 0.0):g}",
            "--fps",
            f"{_f('fishing_fps', 40.0, 1.0):g}",
        ]
        if bool(st.get("fishing_once", False)):
            args.append("--once")
        if not bool(st.get("fishing_auto_nav", True)):
            args.append("--no-auto-nav")
        return args

    def _args_for_standalone_play(self) -> list[str]:
        import re

        st = self._gui_state
        pm_label = str(st.get("standalone_play_method", "看谱打歌（推荐）")).strip()
        pm = "vision" if pm_label == "实时视觉" else "chart"
        raw_song = str(st.get("standalone_song", "")).strip()
        m_id = re.search(r"\((m\d{4})\)\s*$", raw_song, re.I)
        song_arg = m_id.group(1).lower() if m_id else raw_song

        diff_raw = str(st.get("standalone_difficulty", "EXPERT")).strip()
        diff_arg = "auto" if diff_raw == "自动识别" else (diff_raw.lower() if diff_raw.upper() in ("EASY", "NORMAL", "HARD", "EXPERT") else "expert")

        args = ["play", "--play-mode", pm, "-d", diff_arg]
        if song_arg:
            args += ["--song", song_arg]
        elif pm == "chart":
            args.append("--auto-detect")
        if bool(st.get("standalone_loop", True)):
            args.append("--loop")
        if bool(st.get("standalone_no_life_guard", True)):
            args.append("--no-life-guard")
        else:
            args.append("--life-guard")
        if pm == "chart":
            off_val = parse_chart_offset_ms(getattr(self._cfg.play, "chart_offset_ms", 0.0))
            args += ["--offset", format_chart_offset_ms(0.0 if off_val is None else off_val)]
            _append_chart_humanize_args(
                args,
                st.get("standalone_humanize_enabled", False),
                st.get("standalone_humanize_count", "8"),
                st.get("standalone_humanize_min_ms", "28"),
                st.get("standalone_humanize_max_ms", "42"),
            )
        return args

    def get_chart_songs(self, query: str = "") -> dict[str, Any]:
        """只读返回本地 data/charts/song_index.json 曲库轻量列表（缺失时优雅返回空列表）。"""
        with self._lock:
            cache_dir = self._chart_cache_dir_path()
        try:
            cache_resolved = cache_dir.resolve()
            idx_path = (cache_resolved / "song_index.json").resolve()
            if not idx_path.is_relative_to(cache_resolved) or not idx_path.is_file():
                return {"ok": True, "songs": []}
            data = json.loads(idx_path.read_text(encoding="utf-8"))
        except Exception:
            return {"ok": True, "songs": []}
        songs_map = data.get("songs") if isinstance(data, dict) else None
        if not isinstance(songs_map, dict):
            return {"ok": True, "songs": []}

        q = str(query or "").strip().lower()
        out: list[dict[str, Any]] = []
        for mid, info in sorted(songs_map.items()):
            if not isinstance(info, dict):
                continue
            mid_s = str(mid or "").strip().lower()
            if not mid_s:
                continue
            # 默认隐藏内部教程号段（m9000+），仅在用户显式搜索时展示
            if mid_s.startswith("m") and mid_s[1:].isdigit() and int(mid_s[1:]) >= 9000 and mid_s not in q:
                continue
            titles = info.get("titles") or {}
            chs = str(titles.get("chs") or "").strip()
            eng = str(titles.get("eng") or "").strip()
            jpn = str(titles.get("jpn") or "").strip()
            primary = chs or eng or jpn or mid_s
            alts = [t for t in (eng, jpn) if t and t != primary]
            label = f"{primary} ({mid_s})"
            sub = " / ".join(alts)
            search_blob = f"{mid_s} {chs} {eng} {jpn}".lower()
            if q and q not in search_blob:
                continue
            out.append(
                {
                    "music_id": mid_s,
                    "chs": chs,
                    "eng": eng,
                    "jpn": jpn,
                    "primary": primary,
                    "sub": sub,
                    "label": label,
                }
            )
        return {"ok": True, "songs": out}

    # ------------------------------------------------------------ 任务执行与停止

    def _is_busy(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.is_alive()

    def start_task_queue(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.save_state(payload, notify_log=False)
        with self._lock:
            if self._is_busy():
                return {"ok": False, "error": "当前已有任务正在运行，请先点击「停止任务」。"}
            st = self._gui_state
            enabled = {k: bool(st.get(f"queue_{k}", False)) for k, _, _ in TASK_QUEUE_DEFS}
            jobs = [k for k, _, _ in DAILY_JOB_DEFS if (st.get("daily_jobs") or {}).get(k, False)]
            steps = build_task_queue_steps(
                list(st.get("task_order") or []),
                enabled,
                jobs,
                None,
                self._args_for_score() if enabled.get("score") else None,
                self._args_for_high_low() if enabled.get("high_low") else None,
                self._args_for_fishing() if enabled.get("fishing") else None,
                ap_s_args=self._args_for_ap_s() if enabled.get("ap_s") else None,
                clear_solo_args=self._args_for_clear_mode("solo") if enabled.get("clear_solo") else None,
                clear_multi_grade_args=self._args_for_clear_mode("grade") if enabled.get("clear_multi_grade") else None,
                clear_multi_party_args=self._args_for_clear_mode("party") if enabled.get("clear_multi_party") else None,
            )
            if not steps:
                return {"ok": False, "error": "请在左侧任务列表中至少勾选一项要执行的任务！"}
            self._start_worker_sequence(steps)
            return {"ok": True}

    def run_single_task(self, task_key: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.save_state(payload, notify_log=False)
        with self._lock:
            if self._is_busy():
                return {"ok": False, "error": "当前已有任务正在运行，请先点击「停止任务」。"}
            st = self._gui_state
            if task_key == "start":
                steps = [(["start"], "启动游戏")]
            elif task_key == "daily":
                jobs = [k for k, _, _ in DAILY_JOB_DEFS if (st.get("daily_jobs") or {}).get(k, False)]
                jobs = jobs or [k for k, _, _ in DAILY_JOB_DEFS]
                steps = [(["daily", "--jobs", ",".join(jobs)], "领取奖励")]
            elif task_key in CLEAR_TASK_TO_PREFIX:
                steps = [(self._args_for_clear_mode(CLEAR_TASK_TO_PREFIX[task_key]), TASK_TITLE_MAP[task_key])]
            elif task_key == "score":
                steps = [(self._args_for_score(), "目标刷分")]
            elif task_key == "ap_s":
                steps = [(self._args_for_ap_s(), "补 AP/S")]
            elif task_key == "high_low":
                steps = [(self._args_for_high_low(), "猜高低")]
            elif task_key == "fishing":
                steps = [(self._args_for_fishing(), "自动钓鱼")]
            elif task_key == "standalone_play":
                steps = [(self._args_for_standalone_play(), "独立打歌（仅打歌）")]
            elif task_key == "notify_test":
                steps = [(["notify-test"], "推送测试")]
            else:
                return {"ok": False, "error": f"未知任务：{task_key}"}
            self._start_worker_sequence(steps)
            return {"ok": True}

    def _start_worker_sequence(self, steps: list[tuple[list[str], str]]) -> None:
        self._stop_requested.clear()
        summary_name = " → ".join(label for _, label in steps)
        self._running = True
        self._status_text = summary_name
        worker_py = _resolve_worker_python()
        debug_log = bool(self._debug_log)
        config_path_str = str(self._config_path)
        post_action = str(self._gui_state.get("post_action", "无动作"))

        def worker() -> None:
            all_ok = True
            for idx, (sub_argv, label) in enumerate(steps, 1):
                if self._stop_requested.is_set():
                    all_ok = False
                    break
                self._append_log("INFO", f"─── [{idx}/{len(steps)}] {label} ───")
                cmd = [
                    worker_py,
                    "-m",
                    "holodreams_auto",
                    "-c",
                    config_path_str,
                    "--json-log",
                    "--stdin-stop",
                ]
                if debug_log:
                    cmd.append("-v")
                cmd.extend(sub_argv)

                proc: subprocess.Popen | None = None
                try:
                    sub_env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(ROOT),
                        env=sub_env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        **hidden_subprocess_kwargs(pipe_stdin=True),
                    )
                    self._worker_proc = proc
                    assert proc.stdout is not None
                    for raw in proc.stdout:
                        line = raw.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                            lvl = str(rec.get("level", "INFO"))
                            msg = str(rec.get("msg", line))
                            self._append_log(lvl, msg)
                        except ValueError:
                            self._append_log("INFO", line)
                    rc = proc.wait()
                    self._worker_proc = None
                    if self._stop_requested.is_set():
                        self._append_log("WARNING", f"已手动停止：{label}")
                        all_ok = False
                        break
                    if rc != 0:
                        self._append_log("ERROR", f"✖ {label} 执行中断（退出码 {rc}）")
                        all_ok = False
                        break
                    self._append_log("OK", f"✔ {label} 已完成")
                except Exception as exc:
                    self._append_log("ERROR", f"✖ 启动子进程失败：{exc}")
                    all_ok = False
                    break
                finally:
                    HoloDreamsApp._close_proc_pipes(proc)
                    if self._worker_proc is proc:
                        self._worker_proc = None

            with self._lock:
                self._running = False
                self._status_text = "空闲就绪"
                final_post_action = str(self._gui_state.get("post_action", post_action))
            if all_ok and not self._stop_requested.is_set():
                if final_post_action == "完成后提示音":
                    try:
                        import winsound

                        winsound.MessageBeep(winsound.MB_ICONASTERISK)
                    except Exception:
                        pass
                elif final_post_action == "完成后弹窗通知":
                    if show_corner_popup is not None:
                        show_corner_popup(
                            title="HoloDreams-Auto · 任务完成",
                            message=f"已完成：{summary_name}\n全部已勾选任务均已执行完毕。",
                        )

        self._worker_thread = threading.Thread(target=worker, name="gui-worker", daemon=True)
        self._worker_thread.start()

    def stop_current_task(self, wait: bool = False) -> dict[str, Any]:
        self._stop_requested.set()
        proc = self._worker_proc
        if proc is not None and proc.poll() is None:
            self._append_log("WARNING", "正在发送停止信号...")
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.write("stop\n")
                    proc.stdin.flush()
                    proc.stdin.close()
            except (OSError, ValueError):
                pass
            if wait:
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
                if proc.poll() is None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=1.5)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                if proc.poll() is None:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            else:
                def _escalate() -> None:
                    if proc.poll() is not None:
                        return
                    try:
                        proc.terminate()
                        proc.wait(timeout=2.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                    if proc.poll() is None:
                        try:
                            proc.kill()
                        except OSError:
                            pass

                threading.Timer(2.5, _escalate).start()
        return {"ok": True}

    def _on_global_stop_hotkey(self) -> None:
        if not (self._running or self._is_busy()):
            return
        hk = normalize_stop_hotkey(self._cfg.device.stop_hotkey)
        self._append_log("WARNING", f"已按全局停止快捷键 ({hk})，立即停止任务...")
        self.stop_current_task(wait=False)

    # ------------------------------------------------------------ 日志与剪贴板

    def _append_log(self, level: str, message: str) -> None:
        lvl = level.upper()
        tag = "info"
        if lvl in ("ERROR", "CRITICAL") or message.startswith("✖"):
            tag = "err"
        elif lvl == "WARNING" or lvl == "WARN":
            tag = "warn"
        elif lvl == "DEBUG":
            tag = "debug"
        elif lvl == "OK" or message.startswith("✔") or "已完成" in message or "已领取" in message:
            tag = "ok"
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self._log_seq += 1
            self._logs.append({"seq": self._log_seq, "ts": ts, "tag": tag, "msg": str(message)})

    def clear_logs(self) -> dict[str, Any]:
        with self._lock:
            self._logs.clear()
        return {"ok": True}

    def copy_logs(self) -> dict[str, Any]:
        with self._lock:
            txt = "\n".join(f"{e['ts']} {e['msg']}" for e in self._logs)
        ok = _win_clipboard_set_text(txt)
        return {"ok": ok, "count": len(self._logs)}

    def open_debug_folder(self) -> dict[str, Any]:
        path = ROOT / "debug"
        path.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(path))
        return {"ok": True}

    # ------------------------------------------------------------ 谱面同步

    def toggle_chart_sync(self) -> dict[str, Any]:
        with self._lock:
            if self._chart_sync_thread is not None and self._chart_sync_thread.is_alive():
                self._chart_sync_stop.set()
                self._chart_status_text = "正在取消同步..."
                self._append_log("WARN", "已请求取消谱面库同步，等待当前下载收尾...")
                return {"ok": True, "syncing": True, "status": self._chart_status_text}

            cache_dir = self._chart_cache_dir_path()
            self._chart_sync_stop.clear()
            self._chart_syncing = True
            self._chart_status_text = "正在刷新曲目索引..."
            self._append_log("INFO", f"开始增量同步全部公开谱面至 {cache_dir} ...")
            stop_ev = self._chart_sync_stop

            def _worker() -> None:
                t0 = time.monotonic()
                last_ui = [0.0]

                def _progress(done: int, total: int, st: dict[str, int]) -> None:
                    now_ts = time.monotonic()
                    if done < total and (now_ts - last_ui[0]) < 0.15:
                        return
                    last_ui[0] = now_ts
                    with self._lock:
                        self._chart_status_text = f"同步中 {done}/{total}（+{st['downloaded']}）"

                try:
                    stats = sync_all_charts(
                        cache_dir=cache_dir,
                        refresh_index=True,
                        force=False,
                        max_workers=6,
                        progress_cb=_progress,
                        stop=stop_ev,
                    )
                    elapsed = time.monotonic() - t0
                    cnt, total_bytes = cached_chart_stats(cache_dir)
                    total_mb = total_bytes / (1024.0 * 1024.0)
                    cancel_part = f"、已取消 {stats['cancelled']}" if stats.get("cancelled") else ""
                    lvl = "WARN" if stop_ev.is_set() or stats.get("failed", 0) > 0 else "OK"
                    self._append_log(
                        lvl,
                        f"谱面同步结束（{elapsed:.1f}s）：新增 {stats['downloaded']}、跳过 {stats['skipped']}、"
                        f"无谱 {stats['missing']}、失败 {stats['failed']}{cancel_part}；"
                        f"本地共缓存 {cnt} 份（{total_mb:.2f} MB）。",
                    )
                except (ChartError, OSError, ValueError) as exc:
                    self._append_log("ERROR", f"谱面库同步失败：{exc}")
                finally:
                    with self._lock:
                        self._chart_syncing = False
                        self._chart_status_text = self._format_chart_cache_status()

            t = threading.Thread(target=_worker, name="chart-sync", daemon=True)
            self._chart_sync_thread = t
            t.start()
            return {"ok": True, "syncing": True, "status": self._chart_status_text}

    # ------------------------------------------------------------ 多配置方案（Profiles）

    def switch_profile(self, name_or_id: str, current_payload: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            if self._running or self._is_busy():
                return {"ok": False, "error": "当前有任务正在运行，请先停止任务再切换配置方案。"}
        if current_payload:
            self.save_state(current_payload, notify_log=False)
        with self._lock:
            try:
                old_name = self._active_profile.name
                entry = self._profile_mgr.set_active(name_or_id)
                if entry is None:
                    return {"ok": False, "error": f"找不到配置方案：{name_or_id}"}
                self._active_profile = entry
                self._config_path = entry.config_path
                self._gui_state_path = entry.gui_state_path
                self._cfg = load_config(self._config_path)
                self._gui_state = self._load_gui_state_from_disk()
                self._hotkey_watcher.set_hotkey(self._cfg.device.stop_hotkey)
                self._chart_status_text = self._format_chart_cache_status()
                self._update_window_title()
                self._append_log("OK", f"已切换配置方案：{old_name} → {entry.name}")
                return {"ok": True, "bootstrap": self._serialize_bootstrap()}
            except ProfileError as exc:
                return {"ok": False, "error": str(exc)}

    def create_profile(self, name: str, clone_from: str | None = None) -> dict[str, Any]:
        with self._lock:
            if self._running or self._is_busy():
                return {"ok": False, "error": "任务运行中不可修改配置方案。"}
            try:
                entry = self._profile_mgr.create_profile(name, clone_from=clone_from)
                self._append_log("OK", f"已新建配置方案：{entry.name}")
                return {"ok": True, "entry": {"id": entry.id, "name": entry.name}, "bootstrap": self._serialize_bootstrap()}
            except ProfileError as exc:
                return {"ok": False, "error": str(exc)}

    def rename_profile(self, profile_id: str, new_name: str) -> dict[str, Any]:
        with self._lock:
            try:
                entry = self._profile_mgr.rename_profile(profile_id, new_name)
                if entry.id == self._active_profile.id:
                    self._active_profile = entry
                    self._update_window_title()
                self._append_log("INFO", f"已重命名配置方案为：{entry.name}")
                return {"ok": True, "bootstrap": self._serialize_bootstrap()}
            except ProfileError as exc:
                return {"ok": False, "error": str(exc)}

    def delete_profile(self, profile_id: str) -> dict[str, Any]:
        with self._lock:
            if self._running or self._is_busy():
                return {"ok": False, "error": "任务运行中不可删除配置方案。"}
            try:
                self._profile_mgr.delete_profile(profile_id)
                cur = self._profile_mgr.active_profile()
                self._active_profile = cur
                self._config_path = cur.config_path
                self._gui_state_path = cur.gui_state_path
                self._cfg = load_config(self._config_path)
                self._gui_state = self._load_gui_state_from_disk()
                self._update_window_title()
                self._append_log("INFO", f"已删除配置方案，当前激活：{cur.name}")
                return {"ok": True, "bootstrap": self._serialize_bootstrap()}
            except ProfileError as exc:
                return {"ok": False, "error": str(exc)}

    # ------------------------------------------------------------ 设备设置与连接测试

    def browse_mumu_path(self) -> dict[str, Any]:
        win = self._window
        if win is None:
            return {"ok": False, "path": ""}
        try:
            import webview

            res = win.create_file_dialog(webview.FileDialog.FOLDER, directory=self._cfg.device.mumu_path or "")
            if res and len(res) > 0:
                return {"ok": True, "path": str(res[0])}
        except Exception:
            pass
        return {"ok": False, "path": ""}

    def auto_detect_mumu(self) -> dict[str, Any]:
        found = detect_mumu_path("")
        self._append_log("INFO", f"自动检测 MuMu 安装目录：{found}")
        return {"ok": True, "path": found}

    def set_stop_hotkey(self, hotkey: str) -> dict[str, Any]:
        with self._lock:
            hk = normalize_stop_hotkey(hotkey)
            self._cfg.device.stop_hotkey = hk
            self._hotkey_watcher.set_hotkey(hk)
            save_config(self._cfg, self._config_path)
            self._append_log("INFO", f"已设置全局停止快捷键为：{hk if hk != 'none' else '关闭'}")
            return {"ok": True, "stop_hotkey": hk}

    def set_hotkey_paused(self, paused: bool) -> dict[str, Any]:
        self._hotkey_watcher.set_paused(bool(paused))
        return {"ok": True}

    def test_connection_capture(self, payload: dict[str, Any]) -> dict[str, Any]:
        """精简后的连接测试：截取一帧实时画面并返回分辨率与预览图，确认连接无误。"""
        self.save_state(payload, notify_log=False)
        try:
            with open_device(self._cfg) as (source, _):
                frame, _ = source.grab()
            h, w = frame.shape[:2]
            out_dir = ROOT / "debug"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / "gui_preview_raw.png"
            cv2.imwrite(str(out_path), frame)
            # 缩放至合适预览尺寸并 JPEG 编码传输
            scale = min(1.0, 960.0 / max(1, w))
            disp = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale)))) if scale < 1.0 else frame
            ok_enc, buf = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if not ok_enc:
                return {"ok": False, "error": "画面编码失败"}
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            self._append_log("OK", f"连接测试成功：{w}×{h}（平台={self._cfg.device.backend}）")
            return {
                "ok": True,
                "width": w,
                "height": h,
                "backend": self._cfg.device.backend,
                "saved_file": out_path.name,
                "image_data_url": f"data:image/jpeg;base64,{b64}",
            }
        except Exception as exc:
            self._append_log("ERROR", f"连接测试失败：{exc}")
            return {"ok": False, "error": str(exc)}

    def launch_minigame_ui(self, kind: str) -> dict[str, Any]:
        from .minigames import launch_upstream_minigame_ui

        try:
            launch_upstream_minigame_ui(kind)
            self._append_log("INFO", f"已打开原版独立窗口 ({kind})")
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    # ------------------------------------------------------------ 演出统计记录

    def get_records(self) -> dict[str, Any]:
        store = RecordStore(ROOT / "data")
        all_recs = store.history(limit=None)
        recent = all_recs[-60:][::-1]
        fc_count = sum(1 for r in all_recs if r.is_fc)
        ap_count = sum(1 for r in all_recs if r.is_ap)
        items = []
        for r in recent:
            items.append(
                {
                    "timestamp": r.timestamp,
                    "title": r.title,
                    "difficulty": (r.difficulty or "").upper(),
                    "is_ap": bool(r.is_ap),
                    "is_fc": bool(r.is_fc),
                    "summary": r.counts.summary(),
                    "score": r.counts.score,
                    "offset_ms": round(float(r.offset_ms), 1),
                    "event_pt_gained": r.event_pt_gained,
                    "event_pt_total": r.event_pt_total,
                    "event_badges_gained": r.event_badges_gained,
                    "event_badges_held": r.event_badges_held,
                }
            )
        return {
            "total": len(all_recs),
            "fc": fc_count,
            "ap": ap_count,
            "learned_offset_ms": round(float(store.learned_offset_ms), 1),
            "items": items,
        }

    # ------------------------------------------------------------ 自动调面板（Holo 成员面板）

    def _serialize_board_state(self) -> dict[str, Any]:
        from .board_optimizer import (
            STANDARD_BOARD_CELLS,
            _CONNECT_SLOT_CELLS,
            compute_reset_roots,
            compute_unlock_targets,
            format_board_materials_lines,
            get_board_node_state,
        )

        members_summary = []
        active_detail = None
        if self._board_plans:
            self._board_selected_idx = max(0, min(self._board_selected_idx, len(self._board_plans) - 1))
        for i, m in enumerate(self._board_plans):
            roots = compute_reset_roots(m.reset_nodes, kept_nodes=m.target_unlocked or None)
            tips = compute_unlock_targets(m.unlock_nodes, fast_path=self._board_fast_path, kept_nodes=m.target_unlocked or None)
            ccs = getattr(m, "connect_cards", None) or []
            members_summary.append(
                {
                    "index": i,
                    "member": m.member or f"未命名成员#{i + 1}",
                    "reset_count": len(m.reset_nodes),
                    "reset_clicks": len(roots),
                    "unlock_count": len(m.unlock_nodes),
                    "unlock_clicks": len(tips),
                    "kept_count": len(m.target_unlocked),
                    "connect_count": len(ccs),
                    "points_remaining": getattr(m, "points_remaining", None),
                }
            )
            if i == self._board_selected_idx:
                all_cells = sorted(
                    set(STANDARD_BOARD_CELLS) | set(m.reset_nodes) | set(m.unlock_nodes) | set(m.target_unlocked)
                )
                roots_set = set(roots)
                tips_set = set(tips)
                cc_map = {(cc.col, cc.row): cc for cc in ccs}
                nodes = []
                for c, r in all_cells:
                    cell = (c, r)
                    st = get_board_node_state(m, cell)
                    arm = HoloDreamsApp._board_arm_color(m, c, r) if cell != (0, 0) else "origin"
                    cc_info = None
                    if cell in cc_map:
                        cc = cc_map[cell]
                        owner = cc.resolved_owner()
                        cc_info = f"{cc.card_name or cc.card_id}" + (f" [{owner}]" if owner else "")
                    nodes.append(
                        {
                            "c": c,
                            "r": r,
                            "state": st,
                            "arm": arm,
                            "is_socket": cell in _CONNECT_SLOT_CELLS,
                            "is_tip": cell in tips_set,
                            "is_root": cell in roots_set,
                            "connect_card": cc_info,
                        }
                    )
                active_detail = {
                    "index": i,
                    "member": m.member or f"未命名成员#{i + 1}",
                    "nodes": nodes,
                    "points_remaining": getattr(m, "points_remaining", None),
                }

        mat_lines = format_board_materials_lines(self._board_materials) if self._board_materials else []
        return {
            "members": members_summary,
            "selected_idx": self._board_selected_idx,
            "active": active_detail,
            "materials_lines": mat_lines,
            "options": {
                "fast_path": self._board_fast_path,
                "connect": self._board_connect,
                "skip_matched": self._board_skip_matched,
                "reconcile": self._board_reconcile,
                "dry_run": self._board_dry_run,
            },
        }

    def get_board_state(self) -> dict[str, Any]:
        with self._lock:
            return self._serialize_board_state()

    def set_board_options(self, opts: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            for key in ("fast_path", "connect", "skip_matched", "reconcile", "dry_run"):
                if key in opts:
                    setattr(self, f"_board_{key}", bool(opts[key]))
            if "selected_idx" in opts and self._board_plans:
                try:
                    self._board_selected_idx = max(0, min(int(opts["selected_idx"]), len(self._board_plans) - 1))
                except ValueError:
                    pass
            return self._serialize_board_state()

    def _merge_board_plans(self, new_members: list[Any], *, replace_if_multi: bool = False) -> None:
        from .board_optimizer import canonical_member_name

        if replace_if_multi and len(new_members) > 1:
            self._board_plans = list(new_members)
            self._board_selected_idx = 0
            return
        idx_by_canon = {
            canonical_member_name(m.member): i for i, m in enumerate(self._board_plans) if m.member
        }
        for m in new_members:
            canon = canonical_member_name(m.member) if m.member else ""
            if canon and canon in idx_by_canon:
                self._board_plans[idx_by_canon[canon]] = m
            else:
                if canon:
                    idx_by_canon[canon] = len(self._board_plans)
                self._board_plans.append(m)

    def board_copy_extractor_js(self) -> dict[str, Any]:
        from .board_optimizer import HOLODORI_BROWSER_EXTRACTOR_JS

        ok = _win_clipboard_set_text(HOLODORI_BROWSER_EXTRACTOR_JS)
        return {
            "ok": ok,
            "message": "已复制网页提取脚本：在 holodori.best 优化结果页按 F12 打开 Console 粘贴回车，再回本工具点「粘贴网页 JSON」即可！",
        }

    def board_paste_json(self) -> dict[str, Any]:
        text = _win_clipboard_get_text()
        if not text.strip():
            return {"ok": False, "error": "剪贴板为空，请先在浏览器控制台运行网页提取脚本。"}
        from .board_optimizer import load_board_plan_json_text

        try:
            plan = load_board_plan_json_text(text)
            with self._lock:
                self._merge_board_plans(plan.members, replace_if_multi=True)
                if plan.materials:
                    self._board_materials = dict(plan.materials)
                elif len(plan.members) > 1:
                    self._board_materials = {}
                st = self._serialize_board_state()
            self._append_log("OK", f"已从剪贴板导入 {len(plan.members)} 位成员面板方案")
            return {"ok": True, "count": len(plan.members), "board": st}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def board_import_json(self) -> dict[str, Any]:
        win = self._window
        if win is None:
            return {"ok": False, "error": "窗口未就绪"}
        try:
            import webview

            res = win.create_file_dialog(
                webview.FileDialog.OPEN,
                allow_multiple=False,
                file_types=("JSON 面板方案 (*.json)", "所有文件 (*.*)"),
            )
            if not res:
                return {"ok": False, "cancelled": True}
            from .board_optimizer import load_board_plan_json

            plan = load_board_plan_json(str(res[0]))
            with self._lock:
                self._merge_board_plans(plan.members, replace_if_multi=True)
                if plan.materials:
                    self._board_materials = dict(plan.materials)
                elif len(plan.members) > 1:
                    self._board_materials = {}
                st = self._serialize_board_state()
            self._append_log("OK", f"已导入 {len(plan.members)} 位成员面板方案")
            return {"ok": True, "count": len(plan.members), "board": st}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def board_export_json(self) -> dict[str, Any]:
        win = self._window
        with self._lock:
            if not self._board_plans:
                return {"ok": False, "error": "当前没有可导出的面板方案。"}
        if win is None:
            return {"ok": False, "error": "窗口未就绪"}
        try:
            import webview

            res = win.create_file_dialog(
                webview.FileDialog.SAVE,
                save_filename="board_plan.json",
                file_types=("JSON 文件 (*.json)",),
            )
            if not res:
                return {"ok": False, "cancelled": True}
            path = str(res[0] if isinstance(res, (list, tuple)) else res)
            from .board_optimizer import BoardPlan, save_board_plan_json

            with self._lock:
                save_board_plan_json(
                    BoardPlan(members=list(self._board_plans), materials=dict(self._board_materials)),
                    path,
                )
                cnt = len(self._board_plans)
            return {"ok": True, "count": cnt, "path": path}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def board_import_screenshots(self) -> dict[str, Any]:
        win = self._window
        if win is None:
            return {"ok": False, "error": "窗口未就绪"}
        try:
            import webview

            res = win.create_file_dialog(
                webview.FileDialog.OPEN,
                allow_multiple=True,
                file_types=("图片文件 (*.png;*.jpg;*.jpeg;*.webp)",),
            )
            if not res:
                return {"ok": False, "cancelled": True}
            from .board_optimizer import parse_holodori_screenshot

            imported = []
            for p in res:
                raw = np.fromfile(str(p), dtype=np.uint8)
                bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                plan_m, _vis = parse_holodori_screenshot(bgr)
                imported.append(plan_m)
            if not imported:
                return {"ok": False, "error": "未能解析任何截图"}
            with self._lock:
                self._merge_board_plans(imported, replace_if_multi=False)
                st = self._serialize_board_state()
            return {"ok": True, "count": len(imported), "board": st}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def board_paste_screenshot(self) -> dict[str, Any]:
        try:
            im = ImageGrab.grabclipboard()
            if not isinstance(im, Image.Image):
                return {"ok": False, "error": "剪贴板中没有图片，请先截图（Win+Shift+S）。"}
            bgr = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)
            from .board_optimizer import parse_holodori_screenshot

            plan_m, _vis = parse_holodori_screenshot(bgr)
            with self._lock:
                self._merge_board_plans([plan_m], replace_if_multi=False)
                st = self._serialize_board_state()
            return {"ok": True, "member": plan_m.member, "board": st}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def board_edit_cell(self, col: int, row: int, mode: str) -> dict[str, Any]:
        from .board_optimizer import set_board_node_state

        with self._lock:
            if not (0 <= self._board_selected_idx < len(self._board_plans)):
                return {"ok": False, "error": "无选中成员"}
            plan = self._board_plans[self._board_selected_idx]
            new_st = set_board_node_state(plan, (int(col), int(row)), str(mode))
            return {"ok": True, "new_state": new_st, "board": self._serialize_board_state()}

    def board_swap_lr_colors(self) -> dict[str, Any]:
        with self._lock:
            if not (0 <= self._board_selected_idx < len(self._board_plans)):
                return {"ok": False, "error": "无选中成员"}
            plan = self._board_plans[self._board_selected_idx]
            cur_left = HoloDreamsApp._board_arm_color(plan, -2, 0)
            new_left = "yellow" if cur_left == "blue" else "blue"
            new_right = "blue" if new_left == "yellow" else "yellow"
            plan.arm_colors = {"top": "red", "bottom": "green", "left": new_left, "right": new_right}
            return {"ok": True, "board": self._serialize_board_state()}

    def board_clear_plans(self) -> dict[str, Any]:
        with self._lock:
            self._board_plans.clear()
            self._board_materials = {}
            self._board_selected_idx = 0
            return {"ok": True, "board": self._serialize_board_state()}

    def board_get_audit_report(self) -> dict[str, Any]:
        report_path = ROOT / "data" / "board_audit_report.json"
        if not report_path.exists():
            return {
                "ok": False,
                "error": "尚未生成全盘校对报告。请勾选「全盘扫描校对」并点击「开始自动调面板」（可先勾「干跑校验」只查不改）。",
            }
        try:
            data = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"ok": False, "error": f"读取报告失败：{exc}"}
        sm = data.get("summary", {})
        lines = [
            f"=== 全盘视觉扫描校对报告（{'干跑只查不改' if data.get('dry_run') else '自动修正模式'}） ===",
            f"合计：多开 {sm.get('total_extra_in_game', 0)} 格 | 漏开 {sm.get('total_missing_in_game', 0)} 格"
            f" | 重置 {sm.get('resets_clicked', 0)} 次 / 解锁 {sm.get('unlocks_clicked', 0)} 次",
            "-" * 52,
        ]
        for name, entry in (data.get("members") or {}).items():
            extra = entry.get("extra_in_game") or []
            missing = entry.get("missing_in_game") or []
            warn_red = entry.get("report_only_unexpected_leader") or []
            g_pts = entry.get("game_points_remaining")
            e_pts = entry.get("expected_points_remaining")
            pts_m = entry.get("points_match")
            pts_tag = ""
            if g_pts is not None and e_pts is not None:
                pts_tag = f" | 余点: 游戏{g_pts}/预期{e_pts}({'一致' if pts_m else '偏差'})"
            lines.append(
                f"● {name}  已激活 {entry.get('scanned_unlocked_count', 0)} 格"
                f" (重置 {entry.get('resets', 0)} / 解锁 {entry.get('unlocks', 0)}){pts_tag}"
            )
            if extra:
                lines.append(f"   ⚠ 多开 ({len(extra)}): {extra}")
            if warn_red:
                lines.append(f"   ⚠ 上方领队格 ({len(warn_red)}，仅报告): {warn_red}")
            if missing:
                lines.append(f"   ⚠ 漏开 ({len(missing)}): {missing}")
            if not extra and not missing and not warn_red:
                lines.append("   ✔ 全盘一致")
        return {"ok": True, "text": "\n".join(lines)}

    def board_start_apply(self, payload: dict[str, Any], member_override: str = "") -> dict[str, Any]:
        self.save_state(payload, notify_log=False)
        with self._lock:
            if self._is_busy():
                return {"ok": False, "error": "当前已有任务正在运行，请先停止任务。"}
            if not self._board_plans:
                return {"ok": False, "error": "请先导入至少一份 holodori.best 面板 JSON 或截图方案。"}
            from .board_optimizer import BoardPlan, save_board_plan_json

            ov = (member_override or "").strip()
            if len(self._board_plans) == 1 and ov:
                self._board_plans[0].member = ov
            out_path = ROOT / "data" / "board_plan_active.json"
            save_board_plan_json(
                BoardPlan(members=list(self._board_plans), materials=dict(self._board_materials)),
                out_path,
            )
            argv = ["board-apply", "--plan", str(out_path)]
            if not self._board_fast_path:
                argv.append("--step-by-step")
            if not self._board_connect:
                argv.append("--no-equip-connect")
            if self._board_skip_matched:
                argv.append("--skip-if-matched")
            if self._board_reconcile:
                argv.append("--reconcile")
            if self._board_dry_run:
                argv.append("--dry-run")
            label = "全盘扫描校对面板" if self._board_reconcile else "自动调面板"
            self._start_worker_sequence([(argv, label)])
            return {"ok": True}

    # ------------------------------------------------------------ 生命周期收尾

    def shutdown(self) -> None:
        self._chart_sync_stop.set()
        if self._is_busy():
            self.stop_current_task(wait=True)
        try:
            self._hotkey_watcher.stop()
        except Exception:
            pass
        try:
            save_config(self._cfg, self._config_path)
            _atomic_write_json(self._gui_state_path, self._gui_state)
        except Exception:
            pass


def launch_web_gui(config_path: str = "config.yaml", profile: str | None = None) -> int:
    """启动原生 Edge WebView2 GPU 加速可视化界面。"""
    import webview

    if not UI_INDEX_HTML.is_file():
        raise FileNotFoundError(f"前端资源缺失：{UI_INDEX_HTML}")

    _set_windows_app_id()
    bridge = DesktopBridge(config_path=config_path, profile=profile)
    window = webview.create_window(
        title=bridge._window_title(),
        url=str(UI_INDEX_HTML),
        js_api=bridge,
        width=1240,
        height=780,
        min_size=(1020, 640),
        resizable=True,
        background_color="#F4F8FF",
        text_select=True,
    )
    bridge._attach_window(window)

    def _on_closing() -> bool:
        bridge.shutdown()
        return True

    window.events.closing += _on_closing

    icon_arg = str(APP_ICON_ICO) if APP_ICON_ICO.is_file() else None
    webview.start(
        gui="edgechromium" if os.name == "nt" else None,
        http_server=True,
        icon=icon_arg,
        debug=False,
    )
    bridge.shutdown()
    return 0
