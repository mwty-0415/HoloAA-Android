"""独立 Android APK（Chaquopy）Python 运行时入口。

面向脱离电脑运行的独立 Android APK：
- 仅依赖 Python 标准库、numpy、cv2、PyYAML、requests 与 ``holodreams_auto`` 移动端核心；
- 供 Kotlin 层通过 Chaquopy 直接调用：
  - :func:`init_runtime`：初始化可写目录、只读根目录保护、可选 <1MB 核心热更覆盖层与本机宿主注册；
  - :func:`list_songs`：查询/刷新公开曲库索引供手机端选曲；
  - :func:`start_standalone_play` / :func:`start_auto_task` / :func:`start_board_optimize` / :func:`stop_play`：
    后台守护线程驱动单机看谱打歌、全自动挂机任务（目标刷分/清体力/补 AP-S）与 0 钻石安全自动点面板；
  - :func:`get_board_extractor_js` / :func:`save_board_plan_json_str` / :func:`get_saved_board_plan_summary`：
    配合内置 WebView 与剪贴板完成面板方案提取、校验与原子持久化；
  - :func:`update_offset` / :func:`get_status` / :func:`test_ocr_once`：偏移微调、运行态查询与离线识屏自检。
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    Config,
    load_config,
    parse_ap_s_difficulties,
    parse_int_number,
    save_config,
    sync_config_aliases,
)
from .context import make_navigator
from .device.android_local import (
    AndroidLocalOcr,
    AndroidLocalSource,
    _has_ort_ocr_callbacks,
    get_android_local_host,
    open_android_local_device,
    open_android_local_ocr,
    register_android_local_host,
)
from .device.ppocr_onnx import PpOcrOnnxEngine, _as_uint8_array
from .geometry import Geometry
from .nav.daily import DAILY_JOBS
from .nav.song_detect import detect_song_and_difficulty_from_ocr
from .player.chart import (
    Chart,
    ChartError,
    load_chart,
    load_song_index,
    refresh_song_index,
)
from .player.chart_player import ChartPlayer
from .player.guard import MATCH_THRESHOLD, life_fill, load_template, pause_match
from .player.session import PlaySession
from .player.vision import VisionPlayer
from .profiles import (
    DEFAULT_PROFILE_ID,
    ProfileEntry,
    ProfileError,
    ProfileManager,
    is_valid_profile_id,
)
from .records import RecordStore
from .runner import Runner

logger = logging.getLogger(__name__)

APK_API_VERSION = 1
_VALID_DIFFICULTIES = frozenset(("easy", "normal", "hard", "expert"))
_VALID_PLAY_METHODS = frozenset(("chart", "vision", "auto_ticket"))
_VALID_STANDALONE_PLAY_METHODS = frozenset(("chart", "vision"))
_VALID_SONG_MODES = frozenset(("current", "random", "list"))
_VALID_AUTO_MODES = frozenset(
    (
        "solo",
        "clear_boost",
        "clear_solo",
        "target_score",
        "ap_s",
        "daily",
        "multi_grade",
        "multi_party",
        "fishing",
        "high_low",
        "puka_fight",
        "cooking",
        "auto_ticket",
        "start_game",
    )
)
_VALID_QUEUE_MODES = frozenset((*_VALID_AUTO_MODES, "board", "standalone"))
_VALID_HIGH_LOW_STRATEGIES = frozenset(("phased", "legacy", "aggressive", "balanced", "conservative"))
_LEGACY_HIGH_LOW_ALIAS_SET = frozenset(("aggressive", "balanced", "conservative"))
_VALID_COOKING_POINT_MODELS = frozenset(("resnet18", "resnet101"))
_VALID_PUKA_DIFFICULTIES = frozenset(("auto", "easy", "normal", "hard"))
_VALID_PUKA_BOARD_SIZES = frozenset(("auto", "3x4", "4x4"))
_VALID_AP_S_TARGETS = frozenset(("both", "ap", "s"))
_VALID_NOTIFY_CHANNELS = frozenset(("", "ntfy", "serverchan", "bark", "webhook"))
_FATAL_ANDROID_ERROR_TOKENS = (
    "shizuku",
    "mediaprojection",
    "截屏权限",
    "录屏权限",
    "悬浮窗权限",
    "permission denied",
    "projection stopped",
    "service disconnected",
    "binder dead",
    "宿主未注册",
)

_STATE_LOCK = threading.RLock()
_files_dir: Path | None = None
_config_path: Path | None = None
_ui_state_file_path: Path | None = None
_active_profile_id: str = DEFAULT_PROFILE_ID
_charts_dir: Path | None = None
_debug_dir: Path | None = None
_cfg: Config = Config()

_stop_event = threading.Event()
_worker_thread: threading.Thread | None = None
_active_touch: Any | None = None

_running: bool = False
_current_mode: str = ""
_current_song: str = ""
_current_difficulty: str = "expert"
_current_offset_ms: float = -20.0
_current_note_speed: float = 10.0
_last_message: str = "未初始化"
_queue_index: int = 0
_queue_total: int = 0
_current_step_label: str = ""
_override_info: dict[str, Any] = {"active": False, "reason": "not_checked"}


class _HostAdapter:
    """将 Kotlin/Chaquopy 宿主返回值安全规范化为原生 Python tuple/bytes，同时透明兼容纯 Python Mock 宿主。"""

    def __init__(self, raw_host: Any) -> None:
        self._raw = raw_host
        self._ort_ppocr: PpOcrOnnxEngine | None = None

    def get_frame_size(self) -> tuple[int, int]:
        fn = getattr(self._raw, "get_frame_size", None)
        if not callable(fn):
            raise RuntimeError("Android 本机宿主缺少 get_frame_size() 方法")
        res = fn()
        seq = res if isinstance(res, tuple) else tuple(res)
        if len(seq) != 2:
            raise RuntimeError(f"Android 本机宿主 get_frame_size() 返回长度非法：{len(seq)}")
        return int(seq[0]), int(seq[1])

    @staticmethod
    def _normalize_frame_tuple(res: Any) -> tuple[Any, ...]:
        seq = res if isinstance(res, tuple) else tuple(res)
        if len(seq) == 5:
            buf, w, h, fmt, ts_raw = seq
            if isinstance(buf, np.ndarray):
                if buf.dtype == np.int8:
                    buf = buf.view(np.uint8)
            elif not isinstance(buf, (bytes, bytearray, memoryview)):
                try:
                    buf = np.frombuffer(buf, dtype=np.uint8)
                except (TypeError, ValueError):
                    try:
                        buf = np.asarray(buf, dtype=np.int8).view(np.uint8)
                    except TypeError:
                        buf = np.fromiter(buf, dtype=np.int8).view(np.uint8)
            ts = float(ts_raw)
            now_t = time.perf_counter()
            if ts <= 0.0 or abs(ts - now_t) > 1.0:
                ts = now_t
            return (buf, int(w), int(h), str(fmt), ts)
        if len(seq) == 2:
            img, ts_raw = seq
            ts = float(ts_raw)
            now_t = time.perf_counter()
            if ts <= 0.0 or abs(ts - now_t) > 1.0:
                ts = now_t
            return (img, ts)
        return seq

    @staticmethod
    def _normalize_rec_ctc_tuple(res: Any) -> tuple[np.ndarray, np.ndarray, int, int]:
        seq = res if isinstance(res, tuple) else tuple(res)
        if len(seq) != 4:
            raise RuntimeError(f"Android 本机宿主 ort_run_rec_ctc() 返回长度非法：{len(seq)}")
        idx_buf, score_buf, out_b, seq_len = seq
        return (_as_uint8_array(idx_buf), _as_uint8_array(score_buf), int(out_b), int(seq_len))

    def _get_ort_ppocr(self) -> PpOcrOnnxEngine:
        if self._ort_ppocr is None:
            self._ort_ppocr = PpOcrOnnxEngine(self)
        return self._ort_ppocr

    def _ort_ocr_read_bridge(
        self,
        bgr_bytes: bytes,
        width: int,
        height: int,
        roi_px: tuple[int, int, int, int] | None = None,
    ) -> list[dict[str, Any]]:
        arr = np.frombuffer(bgr_bytes, dtype=np.uint8).reshape((int(height), int(width), 3))
        return self._get_ort_ppocr().read_boxes(arr, roi_px=roi_px)

    def _ort_ocr_rec_only_bridge(self, bgr_bytes: bytes, width: int, height: int) -> str:
        arr = np.frombuffer(bgr_bytes, dtype=np.uint8).reshape((int(height), int(width), 3))
        return self._get_ort_ppocr().rec_only(arr)

    def grab_frame(self) -> tuple[Any, ...]:
        fn = getattr(self._raw, "grab_frame", None)
        if not callable(fn):
            raise RuntimeError("Android 本机宿主缺少 grab_frame() 方法")
        return self._normalize_frame_tuple(fn())

    def __getattr__(self, name: str) -> Any:
        try:
            attr = getattr(self._raw, name)
        except AttributeError:
            # 当宿主仅暴露低层 ORT OCR 回调时，透明补齐 ocr_read / ocr_rec_only，
            # 让 context.open_ocr()（如 board_optimizer.run_board_plan）无需修改即可直连原生 PP-OCRv6
            if name == "ocr_read" and _has_ort_ocr_callbacks(self._raw):
                return self._ort_ocr_read_bridge
            if name == "ocr_rec_only" and _has_ort_ocr_callbacks(self._raw):
                return self._ort_ocr_rec_only_bridge
            raise
        if name == "grab_region" and callable(attr):
            return lambda y0, y1: self._normalize_frame_tuple(attr(int(y0), int(y1)))
        if name == "grab_rect" and callable(attr):
            return lambda x, y, w, h: self._normalize_frame_tuple(attr(int(x), int(y), int(w), int(h)))
        if name == "ort_ocr_status" and callable(attr):
            return lambda: str(attr())
        if name == "ort_run_det" and callable(attr):
            return lambda inp, h, w: _as_uint8_array(attr(inp, int(h), int(w)))
        if name == "ort_run_rec_ctc" and callable(attr):
            return lambda inp, b, h, w: self._normalize_rec_ctc_tuple(attr(inp, int(b), int(h), int(w)))
        if name == "ort_run_float32_model" and callable(attr):
            return lambda mp, in_name, shp, inp, outs: tuple(
                attr(str(mp), str(in_name), [int(d) for d in shp], inp, [str(o) for o in outs])
            )
        if name == "ort_release_cooking_models" and callable(attr):
            return lambda: int(attr() or 0)
        return attr


def _wrap_host_if_needed(host: Any) -> Any:
    """将任意非空本机宿主统一包入 :class:`_HostAdapter`（兼容 Kotlin/Chaquopy 代理类与纯 Python Mock 宿主）。"""
    if host is None or isinstance(host, _HostAdapter):
        return host
    return _HostAdapter(host)


def _set_last_message(msg: str) -> None:
    global _last_message
    with _STATE_LOCK:
        _last_message = str(msg)


def _dispatch_log_callback(log_callback: Any, level: str, msg: str) -> None:
    _set_last_message(msg)
    lvl = str(level or "INFO").upper()
    if callable(log_callback):
        try:
            log_callback(lvl, str(msg))
        except Exception:
            logger.debug("Kotlin log_callback 回调异常（已忽略）", exc_info=True)
    elif hasattr(log_callback, "onLog") and callable(log_callback.onLog):
        try:
            log_callback.onLog(lvl, str(msg))
        except Exception:
            logger.debug("Kotlin log_callback.onLog 回调异常（已忽略）", exc_info=True)


def _emit_log(log_callback: Any, level: str, msg: str) -> None:
    lvl = str(level or "INFO").upper()
    if lvl == "ERROR":
        logger.error("[android_entry] %s", msg)
    elif lvl == "WARNING":
        logger.warning("[android_entry] %s", msg)
    else:
        logger.info("[android_entry] %s", msg)
    _dispatch_log_callback(log_callback, lvl, msg)


class _CallbackLogHandler(logging.Handler):
    """将 ``holodreams_auto`` 核心日志（INFO / WARNING / ERROR）实时转发至移动端回调。"""

    def __init__(self, log_callback: Any) -> None:
        super().__init__(level=logging.INFO)
        self._callback = log_callback

    def emit(self, record: logging.LogRecord) -> None:
        if record.name == __name__:
            return
        try:
            msg = record.getMessage()
            if not msg:
                return
            lvl = record.levelname.upper()
            if lvl not in ("INFO", "WARNING", "ERROR"):
                lvl = "ERROR" if record.levelno >= logging.ERROR else "INFO"
            _dispatch_log_callback(self._callback, lvl, msg)
        except Exception:
            pass


def _data_dir() -> Path:
    with _STATE_LOCK:
        if _files_dir is not None:
            return (_files_dir / "data").resolve()
        if _charts_dir is not None:
            return _charts_dir.parent.resolve()
    return Path("data").resolve()


def _board_plan_path() -> Path:
    return _data_dir() / "board_plans" / "latest_plan.json"


def _board_report_path() -> Path:
    return _data_dir() / "board_audit_report.json"


class _AndroidProfileManager(ProfileManager):
    """移动端多配置方案管理器：自定义方案隔离在 ``<files_dir>/profiles/<id>/{config.yaml, android_ui_state.json, records.jsonl}``。"""

    def _paths_for(self, profile_id: str) -> tuple[Path, Path]:
        if profile_id == DEFAULT_PROFILE_ID:
            return self.default_config_path, self.default_gui_state_path
        folder = self._safe_profile_dir(profile_id)
        return folder / "config.yaml", folder / "android_ui_state.json"


def _profile_manager() -> _AndroidProfileManager:
    with _STATE_LOCK:
        root = _files_dir if _files_dir is not None else _data_dir().parent
    return _AndroidProfileManager(
        default_config_path=root / "config.yaml",
        default_gui_state_path=root / "android_ui_state.json",
        index_path=root / "profiles.json",
        profiles_dir=root / "profiles",
    )


def _active_records_dir() -> Path:
    with _STATE_LOCK:
        pid = _active_profile_id
        root = _files_dir
    if pid != DEFAULT_PROFILE_ID and root is not None:
        return _profile_manager()._safe_profile_dir(pid)
    return _data_dir()


def _ui_state_path() -> Path:
    with _STATE_LOCK:
        if _ui_state_file_path is not None:
            return _ui_state_file_path.resolve()
        if _files_dir is not None:
            return (_files_dir / "android_ui_state.json").resolve()
    return (_data_dir().parent / "android_ui_state.json").resolve()


def _serialize_profile_entry(entry: ProfileEntry, active_id: str) -> dict[str, Any]:
    return {
        "id": entry.id,
        "name": entry.name,
        "is_default": entry.is_default,
        "active": entry.id == active_id,
    }


def _load_profile_into_runtime_locked(entry: ProfileEntry) -> dict[str, Any]:
    """在持 ``_STATE_LOCK`` 下将指定配置方案加载为当前活跃方案。"""
    global _active_profile_id, _config_path, _ui_state_file_path, _cfg
    global _current_offset_ms, _current_note_speed

    charts_dir = _charts_dir or (_data_dir() / "charts")
    entry.config_path.parent.mkdir(parents=True, exist_ok=True)
    entry.gui_state_path.parent.mkdir(parents=True, exist_ok=True)

    if entry.config_path.is_file():
        cfg = load_config(entry.config_path)
    else:
        cfg = Config()
        cfg.device.backend = "android_local"
        cfg.play.mode = "chart"
        cfg.play.chart_offset_ms = -20.0
        cfg.game.play_method = "chart"
        cfg.game.note_speed = 10.0

    cfg.device.backend = "android_local"
    cfg.play.chart_cache_dir = str(charts_dir)

    ui_state: dict[str, Any] = {}
    if entry.gui_state_path.is_file():
        try:
            parsed_ui = json.loads(entry.gui_state_path.read_text(encoding="utf-8"))
            if isinstance(parsed_ui, dict):
                ui_state = parsed_ui
                _apply_notify_dict(cfg, parsed_ui)
        except Exception as exc:
            logger.debug("读取方案 UI 状态通知配置失败（已忽略）：%s", exc)

    sync_config_aliases(cfg)
    _active_profile_id = entry.id
    _config_path = entry.config_path
    _ui_state_file_path = entry.gui_state_path
    _cfg = cfg
    _current_offset_ms = float(cfg.play.chart_offset_ms)
    _current_note_speed = float(cfg.game.note_speed)
    _persist_config_locked()
    return ui_state


def get_play_records(limit: int = 50) -> str:
    """查询当前配置方案的本地演奏记录统计与最新 ``limit`` 条明细（时间倒序），返回 JSON。"""
    max_items = max(1, int(limit or 50))
    try:
        store = RecordStore(str(_active_records_dir()))
        all_recs = store.history(limit=None)
        total_plays = len(all_recs)
        ap_count = sum(1 for r in all_recs if r.is_ap)
        ap_rate = round((ap_count / total_plays) * 100.0, 2) if total_plays > 0 else 0.0
        scores = [int(r.score) for r in all_recs if r.score is not None and int(r.score) > 0]
        avg_score = round(sum(scores) / len(scores)) if scores else 0
        best_score = max(scores) if scores else 0

        items: list[dict[str, Any]] = []
        for r in reversed(all_recs[-max_items:]):
            ts_str = r.timestamp or (
                datetime.fromtimestamp(r.ts).isoformat(timespec="seconds") if r.ts else ""
            )
            items.append(
                {
                    "ts": ts_str,
                    "title": r.title or r.song_title or "未知曲目",
                    "difficulty": str(r.difficulty or "expert"),
                    "method": str(r.method or "vision"),
                    "score": r.score,
                    "perfect": int(r.counts_dict.get("perfect", 0)),
                    "great": int(r.counts_dict.get("great", 0)),
                    "good": int(r.counts_dict.get("good", 0)),
                    "bad": int(r.counts_dict.get("bad", 0)),
                    "miss": int(r.counts_dict.get("miss", 0)),
                    "is_ap": bool(r.is_ap),
                    "live_mode": str(r.live_mode or "solo"),
                    "offset_ms": float(r.offset_ms),
                    "max_late_ms": float(r.max_late_ms),
                }
            )
        return json.dumps(
            {
                "ok": True,
                "total_plays": total_plays,
                "ap_count": ap_count,
                "ap_rate": ap_rate,
                "avg_score": avg_score,
                "best_score": best_score,
                "items": items,
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


def clear_play_records() -> str:
    """清空当前配置方案的 ``records.jsonl`` 演奏记录，返回 JSON。"""
    try:
        store = RecordStore(str(_active_records_dir()))
        rec_path = store.records_path
        cleared = 0
        if rec_path.is_file():
            try:
                cleared = sum(1 for ln in rec_path.read_text(encoding="utf-8").splitlines() if ln.strip())
            except OSError:
                cleared = 0
            rec_path.unlink()
        return json.dumps({"ok": True, "cleared": cleared, "path": str(rec_path)}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


def list_profiles() -> str:
    """列出移动端全部配置方案及当前激活方案，返回 JSON。"""
    try:
        pm = _profile_manager()
        active = pm.active_profile()
        entries = pm.list_profiles()
        return json.dumps(
            {
                "ok": True,
                "active_id": active.id,
                "profiles": [_serialize_profile_entry(e, active.id) for e in entries],
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


def create_profile(name: str) -> str:
    """新建自定义配置方案（复制当前活跃方案配置，独立目录隔离），返回 JSON。"""
    try:
        with _STATE_LOCK:
            _persist_config_locked()
            cur_id = _active_profile_id
            pm = _profile_manager()
            entry = pm.create_profile(name, copy_from=cur_id, activate=False)
            active = pm.active_profile()
            entries = pm.list_profiles()
        return json.dumps(
            {
                "ok": True,
                "active_id": active.id,
                "profile": _serialize_profile_entry(entry, active.id),
                "profiles": [_serialize_profile_entry(e, active.id) for e in entries],
            },
            ensure_ascii=False,
        )
    except ProfileError as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


def switch_profile(profile_id: str) -> str:
    """切换当前活跃配置方案并热重载 ``config.yaml`` 与 ``android_ui_state.json``，返回 JSON。"""
    pid = str(profile_id or "").strip()
    if not is_valid_profile_id(pid):
        return json.dumps({"ok": False, "error": f"非法的配置方案 ID：{profile_id!r}"}, ensure_ascii=False)
    try:
        with _STATE_LOCK:
            if _running and _worker_thread is not None and _worker_thread.is_alive():
                return json.dumps({"ok": False, "error": "任务运行中不可切换配置方案，请先停止"}, ensure_ascii=False)
            pm = _profile_manager()
            if pm.get_profile(pid) is None:
                return json.dumps({"ok": False, "error": f"未找到配置方案：{pid!r}"}, ensure_ascii=False)
            entry = pm.set_active(pid)
            ui_state = _load_profile_into_runtime_locked(entry)
            entries = pm.list_profiles()
            off_now = _current_offset_ms
            spd_now = _current_note_speed
        return json.dumps(
            {
                "ok": True,
                "active_id": entry.id,
                "profile": _serialize_profile_entry(entry, entry.id),
                "profiles": [_serialize_profile_entry(e, entry.id) for e in entries],
                "offset_ms": off_now,
                "note_speed": spd_now,
                "ui_state": ui_state,
            },
            ensure_ascii=False,
        )
    except ProfileError as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


def rename_profile(profile_id: str, new_name: str) -> str:
    """重命名指定配置方案，返回 JSON。"""
    pid = str(profile_id or "").strip()
    if not is_valid_profile_id(pid):
        return json.dumps({"ok": False, "error": f"非法的配置方案 ID：{profile_id!r}"}, ensure_ascii=False)
    try:
        with _STATE_LOCK:
            pm = _profile_manager()
            entry = pm.rename_profile(pid, new_name)
            active = pm.active_profile()
            entries = pm.list_profiles()
        return json.dumps(
            {
                "ok": True,
                "active_id": active.id,
                "profile": _serialize_profile_entry(entry, active.id),
                "profiles": [_serialize_profile_entry(e, active.id) for e in entries],
            },
            ensure_ascii=False,
        )
    except ProfileError as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


def delete_profile(profile_id: str) -> str:
    """删除自定义配置方案及其独立文件（拒绝删除 ``default`` 与非法路径 ID），返回 JSON。"""
    pid = str(profile_id or "").strip()
    if not is_valid_profile_id(pid):
        return json.dumps({"ok": False, "error": f"非法的配置方案 ID：{profile_id!r}"}, ensure_ascii=False)
    try:
        with _STATE_LOCK:
            if _running and _worker_thread is not None and _worker_thread.is_alive():
                return json.dumps({"ok": False, "error": "任务运行中不可删除配置方案，请先停止"}, ensure_ascii=False)
            pm = _profile_manager()
            was_active = _active_profile_id == pid
            new_active = pm.delete_profile(pid)
            if was_active or new_active.id != _active_profile_id:
                _load_profile_into_runtime_locked(new_active)
            entries = pm.list_profiles()
        return json.dumps(
            {
                "ok": True,
                "deleted_id": pid,
                "active_id": new_active.id,
                "profiles": [_serialize_profile_entry(e, new_active.id) for e in entries],
            },
            ensure_ascii=False,
        )
    except ProfileError as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


def _resolve_debug_dir() -> Path:
    with _STATE_LOCK:
        if _debug_dir is not None:
            return _debug_dir
        files_root = _files_dir
    env_dir = os.environ.get("HOLODREAMS_DEBUG_DIR", "").strip()
    if env_dir:
        return Path(env_dir).resolve()
    if files_root is not None:
        return (files_root / "debug" / "nav").resolve()
    return Path("debug/nav").resolve()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _parse_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on", "y"):
        return True
    if s in ("0", "false", "no", "off", "n", ""):
        return False
    return bool(val)


def _normalize_notify_channel(raw: Any) -> str:
    ch = str(raw or "").strip().lower()
    if ch in ("", "关闭", "关", "off", "none", "disabled"):
        return ""
    if ch not in _VALID_NOTIFY_CHANNELS:
        raise ValueError(f"不支持的推送渠道：{raw!r}")
    return ch


def _apply_notify_dict(cfg: Config, data: dict[str, Any]) -> bool:
    """将扁平或嵌套的 notify 配置同步到 ``cfg.notify``（保持白名单与安全脱敏链路）。"""
    nested = data.get("notify") if isinstance(data.get("notify"), dict) else {}
    has_ch = "notify_channel" in data or "channel" in nested
    has_tgt = "notify_target" in data or "target" in nested
    has_ev = "notify_events" in data or "events" in nested
    if not (has_ch or has_tgt or has_ev):
        return False
    if has_ch:
        raw_ch = data.get("notify_channel") if "notify_channel" in data else nested.get("channel")
        cfg.notify.channel = _normalize_notify_channel(raw_ch)
    if has_tgt:
        raw_tgt = data.get("notify_target") if "notify_target" in data else nested.get("target")
        cfg.notify.target = str(raw_tgt or "").strip()
    if has_ev:
        raw_ev = data.get("notify_events") if "notify_events" in data else nested.get("events")
        if isinstance(raw_ev, (list, tuple)):
            ev_str = ",".join(str(x or "").strip().lower() for x in raw_ev if str(x or "").strip())
        else:
            ev_str = str(raw_ev or "").strip()
        cfg.notify.events = ev_str or "done,error,maintenance"
    return True


def _parse_humanize_params(data: dict[str, Any], *, is_chart: bool) -> tuple[bool, int, float, float]:
    """按单任务入参独立解析看谱拟人化参数；非看谱或未启用时显式归零，避免串味到 config.yaml 残留。"""
    if not is_chart:
        return False, 0, 28.0, 42.0
    enabled = _parse_bool(data.get("chart_humanize_enabled"), False)
    if not enabled:
        return False, 0, 28.0, 42.0
    raw_cnt = data.get("chart_humanize_count", 8)
    raw_min = data.get("chart_humanize_min_ms", 28.0)
    raw_max = data.get("chart_humanize_max_ms", 42.0)
    cnt = max(0, min(500, int(8 if raw_cnt is None or str(raw_cnt).strip() == "" else raw_cnt)))
    h_min = max(0.0, min(120.0, float(28.0 if raw_min is None or str(raw_min).strip() == "" else raw_min)))
    h_max = max(0.0, min(120.0, float(42.0 if raw_max is None or str(raw_max).strip() == "" else raw_max)))
    if h_min > h_max:
        h_min, h_max = h_max, h_min
    return True, cnt, h_min, h_max


def _is_fatal_android_host_error(exc: BaseException) -> bool:
    if isinstance(exc, PermissionError):
        return True
    msg = str(exc or "").lower()
    return any(tok in msg for tok in _FATAL_ANDROID_ERROR_TOKENS)


def load_ui_state() -> str:
    """读取 ``<files_dir>/android_ui_state.json``，供 Kotlin 主界面与悬浮窗共享全量配置与队列顺序。"""
    path = _ui_state_path()
    if not path.is_file():
        return json.dumps({"ok": True, "exists": False, "path": str(path), "state": {}}, ensure_ascii=False)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return json.dumps(
                {"ok": False, "exists": True, "path": str(path), "state": {}, "error": "UI 状态文件不是 JSON 对象"},
                ensure_ascii=False,
            )
        return json.dumps({"ok": True, "exists": True, "path": str(path), "state": raw}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps(
            {"ok": False, "exists": True, "path": str(path), "state": {}, "error": str(exc)},
            ensure_ascii=False,
        )


def save_ui_state(state_json: str) -> str:
    """原子持久化移动端 UI 状态至 ``<files_dir>/android_ui_state.json``，并同步推送配置到运行时配置。"""
    if isinstance(state_json, dict):
        data = dict(state_json)
    else:
        try:
            data = json.loads(str(state_json or "{}"))
        except (TypeError, json.JSONDecodeError) as exc:
            return json.dumps({"ok": False, "error": f"UI 状态 JSON 解析失败：{exc}"}, ensure_ascii=False)
    if not isinstance(data, dict):
        return json.dumps({"ok": False, "error": "UI 状态必须为 JSON 对象"}, ensure_ascii=False)

    path = _ui_state_path()
    try:
        with _STATE_LOCK:
            cfg_probe = copy.deepcopy(_cfg)
            notify_changed = _apply_notify_dict(cfg_probe, data)
            _atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
            if notify_changed:
                _cfg.notify = cfg_probe.notify
                _persist_config_locked()
        return json.dumps({"ok": True, "path": str(path)}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


def list_debug_screenshots(limit: int = 50) -> str:
    """列出调试截图目录中的最新 ``.png`` 文件信息，供 Kotlin 层展示数量与导出相册。"""
    debug_dir = _resolve_debug_dir()
    max_items = max(1, int(limit or 50))
    if not debug_dir.is_dir():
        return json.dumps({"ok": True, "debug_dir": str(debug_dir), "total": 0, "items": []}, ensure_ascii=False)
    try:
        entries: list[tuple[int, str, Path, os.stat_result]] = []
        for p in debug_dir.iterdir():
            if not p.is_file() or p.suffix.lower() != ".png":
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            entries.append((st.st_mtime_ns, p.name, p, st))
        entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
        items = [
            {
                "name": name,
                "path": str(p),
                "size_bytes": int(st.st_size),
                "mtime_ms": int(st.st_mtime_ns // 1_000_000),
            }
            for _, name, p, st in entries[:max_items]
        ]
        return json.dumps(
            {"ok": True, "debug_dir": str(debug_dir), "total": len(entries), "items": items},
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"ok": False, "debug_dir": str(debug_dir), "error": str(exc)}, ensure_ascii=False)


def clear_debug_screenshots() -> str:
    """一键清理调试截图目录中的全部 ``.png`` 截图，返回删除数量 JSON。"""
    debug_dir = _resolve_debug_dir()
    deleted = 0
    if debug_dir.is_dir():
        try:
            for p in list(debug_dir.iterdir()):
                if p.is_file() and p.suffix.lower() == ".png":
                    try:
                        p.unlink()
                        deleted += 1
                    except OSError:
                        pass
        except Exception as exc:
            return json.dumps(
                {"ok": False, "debug_dir": str(debug_dir), "deleted": deleted, "error": str(exc)},
                ensure_ascii=False,
            )
    return json.dumps({"ok": True, "debug_dir": str(debug_dir), "deleted": deleted}, ensure_ascii=False)


def _try_activate_core_override(files_dir: Path) -> dict[str, Any]:
    """校验并在安全通过时将 ``<files_dir>/core_override`` 置入 ``sys.path[0]``。"""
    override_root = (files_dir / "core_override").resolve()
    manifest_file = override_root / "manifest.json"
    pkg_dir = override_root / "holodreams_auto"

    if not manifest_file.is_file() or not pkg_dir.is_dir():
        return {"active": False, "reason": "not_present"}

    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"active": False, "reason": f"invalid_manifest: {exc}"}

    if not isinstance(manifest, dict):
        return {"active": False, "reason": "manifest_not_object"}

    min_api = int(manifest.get("min_apk_api_version", 1) or 1)
    if min_api > APK_API_VERSION:
        return {"active": False, "reason": f"apk_api_too_old: need {min_api}, have {APK_API_VERSION}"}

    files_sha = manifest.get("files_sha256")
    if not isinstance(files_sha, dict) or not files_sha:
        return {"active": False, "reason": "missing_files_sha256"}

    if not (pkg_dir / "__init__.py").is_file():
        return {"active": False, "reason": "missing_package_init"}

    for rel_str, expected_sha in files_sha.items():
        if not isinstance(rel_str, str) or not isinstance(expected_sha, str):
            return {"active": False, "reason": "invalid_sha_entry"}
        candidate = (override_root / rel_str).resolve()
        if not candidate.is_relative_to(override_root):
            return {"active": False, "reason": f"path_traversal: {rel_str}"}
        if not candidate.is_file():
            return {"active": False, "reason": f"missing_file: {rel_str}"}
        actual_sha = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if actual_sha.lower() != expected_sha.strip().lower():
            return {"active": False, "reason": f"sha256_mismatch: {rel_str}"}

    override_str = str(override_root)
    if override_str in sys.path:
        sys.path.remove(override_str)
    sys.path.insert(0, override_str)
    return {
        "active": True,
        "path": override_str,
        "version": str(manifest.get("version", "")),
        "file_count": len(files_sha),
    }


def _persist_config_locked() -> None:
    if _config_path is None:
        return
    try:
        save_config(_cfg, _config_path)
    except Exception as exc:
        logger.warning("保存 Android 本机配置失败 (%s)：%s", _config_path, exc)


def _query_host_ocr_ready(host: Any) -> bool:
    """轻量检查本机宿主离线 OCR 是否就绪（不强制触发重型 OrtSession 冷加载）。"""
    if host is None:
        return False
    if callable(getattr(host, "ocr_read", None)):
        return True
    status_fn = getattr(host, "ort_ocr_status", None)
    if callable(status_fn):
        try:
            raw = status_fn()
            data = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else dict(raw)
            return bool(data.get("ready", False))
        except Exception:
            return False
    return False


def init_runtime(files_dir: str, host: Any, debug_dir: str | None = None) -> str:
    """初始化独立 Android APK 的 Python 运行时，返回 JSON 状态字符串。"""
    global _files_dir, _config_path, _charts_dir, _debug_dir, _cfg
    global _current_offset_ms, _current_note_speed, _override_info

    raw_dir = str(files_dir or "").strip()
    if not raw_dir:
        return json.dumps({"ok": False, "error": "files_dir 不能为空"}, ensure_ascii=False)
    if host is None:
        return json.dumps({"ok": False, "error": "host 不能为空"}, ensure_ascii=False)

    root = Path(raw_dir).resolve()
    charts_dir = root / "data" / "charts"
    config_path = root / "config.yaml"
    raw_debug = str(debug_dir or "").strip()
    resolved_debug_dir = Path(raw_debug).resolve() if raw_debug else (root / "debug" / "nav").resolve()
    charts_dir.mkdir(parents=True, exist_ok=True)
    (root / "data" / "board_plans").mkdir(parents=True, exist_ok=True)
    (root / "cooking_models").mkdir(parents=True, exist_ok=True)
    resolved_debug_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HOLOAA_FILES_DIR"] = str(root)
    os.environ["HOLODREAMS_DEBUG_DIR"] = str(resolved_debug_dir)

    # Android 真机默认 cwd 为只读 "/"，自动切换至应用可写根目录；可写环境（如桌面测试）不改变 cwd
    try:
        if not os.access(os.getcwd(), os.W_OK):
            os.chdir(root)
    except OSError:
        try:
            os.chdir(root)
        except OSError:
            pass

    override = _try_activate_core_override(root)
    adapted_host = _wrap_host_if_needed(host)
    register_android_local_host(adapted_host)

    with _STATE_LOCK:
        _files_dir = root
        _charts_dir = charts_dir
        _debug_dir = resolved_debug_dir
        _override_info = override

        pm = _profile_manager()
        active_entry = pm.active_profile()
        _load_profile_into_runtime_locked(active_entry)
        _set_last_message("运行时已初始化")

        ocr_ready = _query_host_ocr_ready(adapted_host)
        return json.dumps(
            {
                "ok": True,
                "files_dir": str(root),
                "charts_dir": str(charts_dir),
                "debug_dir": str(resolved_debug_dir),
                "config_path": str(_config_path),
                "active_profile_id": active_entry.id,
                "active_profile_name": active_entry.name,
                "offset_ms": _current_offset_ms,
                "note_speed": _current_note_speed,
                "ocr_ready": ocr_ready,
                "override": override,
            },
            ensure_ascii=False,
        )


def test_ocr_once() -> str:
    """抓取当前 1 帧画面执行一次离线 OCR + 自动识曲诊断，返回 JSON。"""
    host = get_android_local_host()
    if host is None:
        return json.dumps({"ok": False, "error": "Android 本机宿主未注册，请先调用 init_runtime()"}, ensure_ascii=False)
    with _STATE_LOCK:
        charts_dir = _charts_dir or Path(_cfg.play.chart_cache_dir)
        default_diff = _current_difficulty
        cfg_snapshot = _cfg

    try:
        src = AndroidLocalSource(host)
        frame, _ = src.grab()
        ocr = open_android_local_ocr(cfg_snapshot)
        t0 = time.perf_counter()
        items = ocr.read(frame)
        hit = detect_song_and_difficulty_from_ocr(
            items,
            cache_dir=charts_dir,
            frame=frame,
            explicit_difficulty=None,
            default_difficulty=default_diff,
            auto_fetch=False,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        detected = (
            {"music_id": hit[0], "title": hit[2], "difficulty": hit[3]}
            if hit is not None
            else None
        )
        sample_texts = [it.text for it in items[:20]]
        return json.dumps(
            {
                "ok": True,
                "elapsed_ms": elapsed_ms,
                "count": len(items),
                "detected": detected,
                "sample_texts": sample_texts,
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


def list_songs(refresh: bool = False) -> str:
    """查询公开曲库索引（无网回退本地缓存），返回精简 JSON 列表。"""
    with _STATE_LOCK:
        charts_dir = _charts_dir or Path("data/charts")

    idx: dict[str, Any]
    if refresh:
        try:
            idx = refresh_song_index(cache_dir=charts_dir)
        except Exception as exc:
            logger.warning("刷新远程曲库索引失败，回退本地缓存：%s", exc)
            idx = load_song_index(cache_dir=charts_dir, auto_fetch=False)
    else:
        idx = load_song_index(cache_dir=charts_dir, auto_fetch=False)
        if not idx.get("songs"):
            try:
                idx = load_song_index(cache_dir=charts_dir, auto_fetch=True)
            except Exception as exc:
                logger.warning("自动拉取曲库索引失败，返回本地缓存：%s", exc)
                idx = load_song_index(cache_dir=charts_dir, auto_fetch=False)

    songs_map = idx.get("songs", {}) if isinstance(idx, dict) else {}
    out: list[dict[str, Any]] = []
    for mid in sorted(songs_map.keys()):
        info = songs_map[mid]
        if not isinstance(info, dict):
            continue
        titles = info.get("titles", {}) if isinstance(info.get("titles"), dict) else {}
        eng = str(titles.get("eng", "") or "").strip()
        chs = str(titles.get("chs", "") or "").strip()
        jpn = str(titles.get("jpn", "") or "").strip()
        primary = chs or eng or jpn or str(mid)
        aliases: list[str] = []
        for cand in (chs, eng, jpn):
            if cand and cand != primary and cand not in aliases:
                aliases.append(cand)
        raw_diffs = info.get("difficulties", {})
        if isinstance(raw_diffs, dict):
            diffs = [d for d in ("easy", "normal", "hard", "expert") if d in raw_diffs]
        elif isinstance(raw_diffs, list):
            diffs = [str(d).lower() for d in raw_diffs]
        else:
            diffs = []
        out.append(
            {
                "music_id": str(mid),
                "title": primary,
                "aliases": aliases,
                "difficulties": diffs,
            }
        )
    return json.dumps(out, ensure_ascii=False)


def update_offset(offset_ms: float) -> str:
    """更新并持久化看谱时间偏移（下一局自动生效），返回 JSON。"""
    global _current_offset_ms
    val = float(offset_ms)
    with _STATE_LOCK:
        _current_offset_ms = val
        _cfg.play.chart_offset_ms = val
        _persist_config_locked()
        _set_last_message(f"偏移已更新为 {val:+.1f} ms")
        return json.dumps({"ok": True, "offset_ms": val}, ensure_ascii=False)


def get_status() -> str:
    """返回当前移动端任务运行状态 JSON。"""
    with _STATE_LOCK:
        alive = bool(_worker_thread is not None and _worker_thread.is_alive())
        running_now = bool(_running and alive)
        return json.dumps(
            {
                "running": running_now,
                "mode": _current_mode if running_now else "",
                "song": _current_song,
                "difficulty": _current_difficulty,
                "offset_ms": _current_offset_ms,
                "note_speed": _current_note_speed,
                "last_message": _last_message,
                "override_active": bool(_override_info.get("active", False)),
                "queue_index": _queue_index if running_now else 0,
                "queue_total": _queue_total if running_now else 0,
                "current_step_label": _current_step_label if running_now else "",
            },
            ensure_ascii=False,
        )


def _load_pause_template() -> np.ndarray | None:
    """优先读取随 APK 同步打包的 ``assets/play_pause.png``，缺失时回退 :func:`load_template`。"""
    bundled = Path(__file__).resolve().parent / "assets" / "play_pause.png"
    if bundled.is_file():
        tpl = load_template(bundled)
        if tpl is not None:
            return tpl
    return load_template()


def _merge_step_payload(data: dict[str, Any], defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    if defaults:
        for k, v in defaults.items():
            if k not in ("tasks", "steps", "queue", "continue_on_error"):
                merged[k] = v
    nested_params = data.get("params")
    if isinstance(nested_params, dict):
        merged.update(nested_params)
    for k, v in data.items():
        if k != "params":
            merged[k] = v
    return merged


def _prepare_standalone_spec(
    data: dict[str, Any],
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged = _merge_step_payload(data, defaults)
    with _STATE_LOCK:
        base_offset = _current_offset_ms
        base_speed = _current_note_speed
        base_diff = _current_difficulty
        base_cfg = copy.deepcopy(_cfg)
        charts_dir = _charts_dir or Path(_cfg.play.chart_cache_dir)

    play_method = str(merged.get("play_method", "chart") or "chart").strip().lower()
    if play_method not in _VALID_STANDALONE_PLAY_METHODS:
        raise ValueError(f"单机打歌仅支持 chart / vision，不支持：{play_method!r}")

    query = str(merged.get("song_query", merged.get("song", "")) or "").strip()
    diff = str(merged.get("difficulty", base_diff) or base_diff).strip().lower()
    use_auto_detect = _parse_bool(merged.get("auto_detect"), False)
    if play_method == "chart" and not use_auto_detect and not query:
        raise ValueError("曲目名称或 ID 不能为空")
    if diff not in _VALID_DIFFICULTIES:
        raise ValueError(f"不支持的难度：{diff!r}")

    off_val = float(merged["offset_ms"]) if merged.get("offset_ms") is not None else float(base_offset)
    spd_val = max(
        1.0,
        min(15.0, float(merged["note_speed"]) if merged.get("note_speed") is not None else float(base_speed)),
    )
    loop_mode = _parse_bool(merged.get("loop_mode"), True)
    wait_for_hud = _parse_bool(merged.get("wait_for_hud"), True)
    no_life_guard = _parse_bool(merged.get("no_life_guard"), True)
    h_en, h_cnt, h_min, h_max = _parse_humanize_params(merged, is_chart=(play_method == "chart"))

    run_cfg = copy.deepcopy(base_cfg)
    run_cfg.device.backend = "android_local"
    run_cfg.play.mode = play_method
    run_cfg.game.play_method = play_method
    run_cfg.play.chart_offset_ms = off_val
    if merged.get("vision_offset_ms") is not None:
        run_cfg.play.offset_ms = float(merged["vision_offset_ms"])
    run_cfg.play.chart_cache_dir = str(charts_dir)
    run_cfg.play.chart_humanize_enabled = h_en
    run_cfg.play.chart_humanize_count = h_cnt
    run_cfg.play.chart_humanize_min_ms = h_min
    run_cfg.play.chart_humanize_max_ms = h_max
    run_cfg.game.note_speed = spd_val
    run_cfg.game.difficulty = diff
    run_cfg.loop.auto_live = False
    _apply_notify_dict(run_cfg, merged)
    sync_config_aliases(run_cfg)

    pm_tag = "视觉" if play_method == "vision" else "看谱"
    song_desc = query or ("自动识曲" if use_auto_detect else "视觉实时打歌")
    return {
        "kind": "standalone",
        "mode": "standalone",
        "label": f"单机打歌·{pm_tag}（{song_desc} [{diff.upper()}]）",
        "song_query": query,
        "difficulty": diff,
        "offset_ms": off_val,
        "note_speed": spd_val,
        "loop_mode": loop_mode,
        "wait_for_hud": wait_for_hud,
        "auto_detect": use_auto_detect,
        "play_method": play_method,
        "no_life_guard": no_life_guard,
        "charts_dir": charts_dir,
        "run_cfg": run_cfg,
    }


def _prepare_auto_step_spec(
    data: dict[str, Any],
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged = _merge_step_payload(data, defaults)
    mode = str(merged.get("mode", merged.get("type", merged.get("task", ""))) or "").strip().lower()
    if mode not in _VALID_AUTO_MODES:
        raise ValueError(f"不支持的自动任务模式：{mode!r}")

    with _STATE_LOCK:
        base_offset = _current_offset_ms
        base_speed = _current_note_speed
        base_diff = _current_difficulty
        base_cfg = copy.deepcopy(_cfg)
        charts_dir = _charts_dir or Path(_cfg.play.chart_cache_dir)
        data_dir = _data_dir()
        records_dir = _active_records_dir()

    off_val = float(merged["offset_ms"]) if merged.get("offset_ms") is not None else float(base_offset)
    spd_val = max(
        1.0,
        min(15.0, float(merged["note_speed"]) if merged.get("note_speed") is not None else float(base_speed)),
    )
    runs_val = max(0, int(merged.get("runs", 0) or 0))

    play_method = str(merged.get("play_method", "chart") or "chart").strip().lower()
    if play_method not in _VALID_PLAY_METHODS:
        raise ValueError(f"不支持的打歌方式：{play_method!r}")

    song_mode = str(merged.get("song_mode", "current") or "current").strip().lower()
    if song_mode not in _VALID_SONG_MODES:
        raise ValueError(f"不支持的选曲模式：{song_mode!r}")

    song_val = str(merged.get("song", "") or "").strip() or None
    raw_song_list = merged.get("song_list", "")
    if isinstance(raw_song_list, (list, tuple)):
        song_list_val = ",".join(str(x or "").strip() for x in raw_song_list if str(x or "").strip())
    else:
        song_list_val = str(raw_song_list or "").strip()

    diff_val = str(merged.get("difficulty", base_diff) or base_diff).strip().lower()
    if mode in ("solo", "target_score", "clear_boost", "clear_solo", "multi_grade", "multi_party") and diff_val not in _VALID_DIFFICULTIES:
        raise ValueError(f"不支持的难度：{diff_val!r}")

    minigame_opts: dict[str, Any] = {}
    if mode == "fishing":
        minigame_opts = {
            "target_catches": max(0, int(merged.get("target_catches", 0) or 0)),
            "target_streak": max(0, int(merged.get("target_streak", 0) or 0)),
            "max_seconds": max(0.0, float(merged.get("max_seconds", 0.0) or 0.0)),
            "once": _parse_bool(merged.get("once"), False),
            "auto_nav": _parse_bool(merged.get("auto_nav"), True),
            "lead": max(0.0, min(0.8, float(merged.get("lead", 0.20) if merged.get("lead") is not None else 0.20))),
            "fps": max(10, min(60, int(merged.get("fps", 30) or 30))),
        }
    elif mode == "high_low":
        raw_hl_st = str(merged.get("strategy", "phased") or "phased").strip().lower()
        if raw_hl_st not in _VALID_HIGH_LOW_STRATEGIES:
            raise ValueError(f"不支持的猜高低策略：{raw_hl_st!r}")
        hl_strategy = "legacy" if raw_hl_st in _LEGACY_HIGH_LOW_ALIAS_SET else raw_hl_st
        minigame_opts = {
            "strategy": hl_strategy,
            "max_coins": max(0, parse_int_number(merged.get("max_coins", 20000), default=20000)),
            "max_games": max(0, int(merged.get("max_games", 0) or 0)),
            "max_seconds": max(0.0, float(merged.get("max_seconds", 0.0) or 0.0)),
            "auto_nav": _parse_bool(merged.get("auto_nav"), True),
        }
    elif mode in ("cooking", "auto_ticket"):
        mode = "cooking"
        pm_raw = str(merged.get("point_model", "resnet18") or "resnet18").strip().lower()
        if pm_raw not in _VALID_COOKING_POINT_MODELS:
            raise ValueError(f"不支持的拼配厨房点位模型：{pm_raw!r}")
        minigame_opts = {
            "burst_after_dish": _parse_bool(merged.get("burst_after_dish"), True),
            "zero_stamina": _parse_bool(merged.get("zero_stamina"), True),
            "point_model": pm_raw,
            "target_games": max(0, int(merged.get("target_games", 0) or 0)),
            "target_tickets": max(0, int(merged.get("target_tickets", 0) or 0)),
            "max_seconds": max(0.0, float(merged.get("max_seconds", 0.0) or 0.0)),
            "once": _parse_bool(merged.get("once"), False),
            "auto_nav": _parse_bool(merged.get("auto_nav"), True),
            "auto_download_models": _parse_bool(merged.get("auto_download_models"), True),
        }
        diff_val = base_diff
    elif mode == "puka_fight":
        puka_diff = str(merged.get("difficulty", "auto") or "auto").strip().lower()
        if puka_diff not in _VALID_PUKA_DIFFICULTIES:
            raise ValueError(f"不支持的浮排大战难度：{puka_diff!r}")
        puka_size = str(merged.get("board_size", "auto") or "auto").strip().lower().replace("×", "x")
        if puka_size not in _VALID_PUKA_BOARD_SIZES:
            raise ValueError(f"不支持的浮排大战棋盘尺寸：{puka_size!r}")
        minigame_opts = {
            "difficulty": puka_diff,
            "board_size": puka_size,
            "target_games": max(0, int(merged.get("target_games", 0) or 0)),
            "target_wins": max(0, int(merged.get("target_wins", 0) or 0)),
            "max_seconds": max(0.0, float(merged.get("max_seconds", 0.0) or 0.0)),
            "move_delay": max(0.05, min(3.0, float(merged.get("move_delay", 0.35) if merged.get("move_delay") is not None else 0.35))),
            "once": _parse_bool(merged.get("once"), False),
            "auto_nav": _parse_bool(merged.get("auto_nav"), True),
        }
        diff_val = base_diff
    elif mode == "start_game":
        minigame_opts = {
            "package": str(merged.get("package", base_cfg.device.package) or base_cfg.device.package).strip(),
            "timeout_s": max(5.0, min(300.0, float(merged.get("timeout_s", 90.0) or 90.0))),
        }

    daily_jobs: list[str] = []
    if mode == "daily":
        raw_jobs = merged.get("daily_jobs", None)
        if raw_jobs is None:
            daily_jobs = list(DAILY_JOBS.keys())
        elif isinstance(raw_jobs, str):
            daily_jobs = [part.strip().lower() for part in raw_jobs.split(",") if part.strip()]
        elif isinstance(raw_jobs, (list, tuple)):
            daily_jobs = [str(item or "").strip().lower() for item in raw_jobs if str(item or "").strip()]
        else:
            raise ValueError("daily_jobs 参数必须为列表或逗号分隔字符串")
        if not daily_jobs:
            raise ValueError("请至少选择 1 项日常任务")
        unknown_jobs = [j for j in daily_jobs if j not in DAILY_JOBS]
        if unknown_jobs:
            raise ValueError(f"包含未知日常项目：{', '.join(unknown_jobs)}")

    target_score_val = 0
    if mode == "target_score":
        target_score_val = parse_int_number(merged.get("target_score", 0))
        if target_score_val <= 0:
            raise ValueError("目标刷分模式必须设置大于 0 的 target_score")

    target_event_pt = max(0, parse_int_number(merged.get("target_event_pt", 0), default=0))
    target_event_badges = max(0, parse_int_number(merged.get("target_event_badges", 0), default=0))

    ap_s_target = ""
    ap_s_diffs = "expert"
    ap_s_max_retries = 2
    ap_s_use_filter = True
    if mode == "ap_s":
        ap_s_target = str(merged.get("ap_s_target", "both") or "both").strip().lower()
        if ap_s_target not in _VALID_AP_S_TARGETS:
            raise ValueError(f"不支持的补 AP/S 目标：{ap_s_target!r}")
        ap_s_diffs = str(merged.get("ap_s_difficulties", "expert") or "expert").strip().lower()
        parsed_diffs = parse_ap_s_difficulties(ap_s_diffs)
        if not parsed_diffs:
            raise ValueError("补 AP/S 难度列表为空")
        diff_val = parsed_diffs[0]
        ap_s_max_retries = max(1, int(merged.get("ap_s_max_retries", 2) or 2))
        ap_s_use_filter = _parse_bool(merged.get("ap_s_use_filter"), True)

    raw_lb_cost = merged.get("lb_cost", None)
    lb_auto = _parse_bool(merged.get("lb_auto"), False)
    lb_cost: int | None = None
    if lb_auto or (isinstance(raw_lb_cost, str) and raw_lb_cost.strip().lower() == "auto"):
        lb_auto = True
        lb_cost = None
    elif raw_lb_cost is not None and str(raw_lb_cost).strip() != "":
        lb_cost = max(0, min(10, int(raw_lb_cost)))
    elif mode in ("ap_s", "target_score"):
        lb_cost = 0

    # 0 钻石红线：lb_refill 仅在「用道具」页使用恢复饮料，绝不触碰红/蓝钻石
    lb_refill = _parse_bool(merged.get("lb_refill"), False)
    lb_refill_limit = max(0, int(merged.get("lb_refill_limit", 0) or 0))

    if mode == "clear_boost":
        clear_boost_flag = _parse_bool(merged.get("clear_boost"), True)
    elif mode == "clear_solo":
        clear_boost_flag = _parse_bool(merged.get("clear_boost"), True)
    else:
        clear_boost_flag = _parse_bool(merged.get("clear_boost"), False)

    is_multi_mode = mode in ("multi_grade", "multi_party")
    live_mode_val = mode if is_multi_mode else "solo"
    multi_pickup = _parse_bool(merged.get("multi_pickup"), True) if is_multi_mode else False
    multi_reselect_leader = _parse_bool(merged.get("multi_reselect_leader"), False) if is_multi_mode else False

    h_en, h_cnt, h_min, h_max = _parse_humanize_params(
        merged,
        is_chart=(play_method == "chart" and mode not in ("daily", "fishing", "high_low", "puka_fight", "cooking", "start_game")),
    )

    run_cfg = copy.deepcopy(base_cfg)
    run_cfg.device.backend = "android_local"
    if play_method == "auto_ticket":
        run_cfg.game.play_method = "auto_ticket"
        run_cfg.play.mode = "vision"
        run_cfg.loop.auto_live = True
    elif play_method == "vision":
        run_cfg.game.play_method = "vision"
        run_cfg.play.mode = "vision"
        run_cfg.loop.auto_live = False
    else:
        run_cfg.game.play_method = "chart"
        run_cfg.play.mode = "chart"
        run_cfg.loop.auto_live = False

    run_cfg.play.chart_offset_ms = off_val
    if merged.get("vision_offset_ms") is not None:
        run_cfg.play.offset_ms = float(merged["vision_offset_ms"])
    run_cfg.play.chart_cache_dir = str(charts_dir)
    run_cfg.play.chart_humanize_enabled = h_en
    run_cfg.play.chart_humanize_count = h_cnt
    run_cfg.play.chart_humanize_min_ms = h_min
    run_cfg.play.chart_humanize_max_ms = h_max
    run_cfg.game.note_speed = spd_val
    run_cfg.game.difficulty = diff_val
    run_cfg.game.live_mode = live_mode_val
    run_cfg.game.lb_auto = lb_auto
    run_cfg.game.lb_cost = lb_cost
    run_cfg.game.lb_refill = lb_refill
    run_cfg.game.lb_refill_limit = lb_refill_limit
    run_cfg.loop.multi_pickup = multi_pickup
    run_cfg.loop.multi_reselect_leader = multi_reselect_leader
    run_cfg.loop.difficulty = diff_val
    run_cfg.loop.runs = runs_val
    run_cfg.loop.song = song_val
    run_cfg.loop.song_mode = song_mode
    run_cfg.loop.song_list = song_list_val
    run_cfg.loop.clear_boost = clear_boost_flag
    run_cfg.loop.target_score = target_score_val if mode == "target_score" else 0
    run_cfg.loop.target_event_pt = target_event_pt
    run_cfg.loop.target_event_badges = target_event_badges
    run_cfg.loop.ap_s_target = ap_s_target if mode == "ap_s" else ""
    run_cfg.loop.ap_s_difficulties = ap_s_diffs
    run_cfg.loop.ap_s_max_retries = ap_s_max_retries
    run_cfg.loop.ap_s_use_filter = ap_s_use_filter
    _apply_notify_dict(run_cfg, merged)
    sync_config_aliases(run_cfg)

    mode_labels = {
        "solo": f"单人演出（难度={diff_val.upper()}）",
        "target_score": f"目标刷分（目标={target_score_val:,}）",
        "clear_boost": "自动清体力",
        "clear_solo": "单人清体力",
        "ap_s": f"自动补 AP/S（目标={ap_s_target}, 难度={ap_s_diffs}）",
        "daily": f"一键日常（{len(daily_jobs)} 项，0 钻石保护）",
        "multi_grade": f"共同演出·公开匹配（难度={diff_val.upper()}）",
        "multi_party": f"共同演出·派对房（难度={diff_val.upper()}，含退房保护）",
        "fishing": "自动钓鱼（0 钻石保护）",
        "high_low": f"猜高低（策略={minigame_opts.get('strategy', 'phased')}，0 钻石保护）",
        "puka_fight": f"浮排大战（{minigame_opts.get('board_size', 'auto')}，0 钻石保护）",
        "cooking": (
            f"拼配厨房（{'1轮爆槽刷自动券' if minigame_opts.get('burst_after_dish', True) else '完整料理'}，"
            f"{minigame_opts.get('point_model', 'resnet18')}，0 钻石保护）"
        ),
        "start_game": "启动游戏并进入主页",
    }
    return {
        "kind": "auto",
        "mode": mode,
        "label": mode_labels.get(mode, mode),
        "live_mode": live_mode_val,
        "difficulty": diff_val,
        "song": song_val or "",
        "offset_ms": off_val,
        "note_speed": spd_val,
        "play_method": run_cfg.game.play_method,
        "song_mode": run_cfg.loop.song_mode,
        "multi_pickup": run_cfg.loop.multi_pickup,
        "multi_reselect_leader": run_cfg.loop.multi_reselect_leader,
        "lb_refill": run_cfg.game.lb_refill,
        "lb_refill_limit": run_cfg.game.lb_refill_limit,
        "runs": run_cfg.loop.runs,
        "target_score": target_score_val,
        "clear_boost": clear_boost_flag,
        "daily_jobs": daily_jobs,
        "minigame_opts": minigame_opts,
        "data_dir": data_dir,
        "records_dir": records_dir,
        "run_cfg": run_cfg,
    }


def _prepare_board_step_spec(
    data: dict[str, Any],
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from .board_optimizer import load_board_plan_json

    merged = _merge_step_payload(data, defaults)
    plan_path = _board_plan_path()
    if not plan_path.is_file():
        raise ValueError("尚未保存面板方案，请先通过内置浏览器抓取或从剪贴板导入 JSON")
    plan = load_board_plan_json(plan_path)
    if not plan.members:
        raise ValueError("已保存的面板方案为空")

    fast_path = _parse_bool(merged.get("fast_path"), True)
    dry_run = _parse_bool(merged.get("dry_run"), False)
    reconcile = _parse_bool(merged.get("reconcile"), False)
    equip_connect_cards = _parse_bool(merged.get("equip_connect_cards"), True)
    skip_if_matched = _parse_bool(merged.get("skip_if_matched"), True)

    with _STATE_LOCK:
        run_cfg = copy.deepcopy(_cfg)
    run_cfg.device.backend = "android_local"
    _apply_notify_dict(run_cfg, merged)
    report_path = _board_report_path()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    summary_in = _summarize_board_plan(plan)
    return {
        "kind": "board",
        "mode": "board",
        "label": f"自动点面板（{summary_in['member_count']} 名成员，0 钻石保护）",
        "plan": plan,
        "summary_in": summary_in,
        "fast_path": fast_path,
        "dry_run": dry_run,
        "reconcile": reconcile,
        "equip_connect_cards": equip_connect_cards,
        "skip_if_matched": skip_if_matched,
        "report_path": report_path,
        "run_cfg": run_cfg,
    }


def _prepare_step_spec(
    data: dict[str, Any],
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    mode = str(data.get("mode", data.get("type", data.get("task", ""))) or "").strip().lower()
    if mode not in _VALID_QUEUE_MODES:
        raise ValueError(f"不支持的任务模式：{mode!r}")
    if mode == "board":
        return _prepare_board_step_spec(data, defaults)
    if mode == "standalone":
        return _prepare_standalone_spec(data, defaults)
    return _prepare_auto_step_spec(data, defaults)


def _execute_standalone_spec(spec: dict[str, Any], stop_ev: threading.Event, log_callback: Any) -> None:
    global _active_touch, _current_song, _current_difficulty
    query = str(spec["song_query"])
    diff = str(spec["difficulty"])
    loop_mode = bool(spec["loop_mode"])
    wait_for_hud = bool(spec["wait_for_hud"])
    use_auto_detect = bool(spec["auto_detect"])
    play_method = str(spec["play_method"])
    no_life_guard = bool(spec["no_life_guard"])
    charts_dir: Path = spec["charts_dir"]
    cfg_snapshot: Config = spec["run_cfg"]

    touch_ref: Any | None = None
    try:
        current_chart: Chart | None = None
        current_diff: str = diff
        detected_key: tuple[str, str] | None = None
        ocr_engine: AndroidLocalOcr | None = None

        if play_method == "chart" and query:
            _emit_log(log_callback, "INFO", f"正在解析并加载谱面：{query} [{diff.upper()}]")
            try:
                current_chart = load_chart(
                    query,
                    diff,
                    cache_dir=charts_dir,
                    auto_fetch=bool(cfg_snapshot.play.chart_auto_download),
                )
                detected_key = (current_chart.music_id, current_chart.difficulty)
                current_diff = current_chart.difficulty
                with _STATE_LOCK:
                    _current_song = current_chart.music_id
                    _current_difficulty = current_diff
                _emit_log(
                    log_callback,
                    "INFO",
                    f"谱面就绪：{current_chart.music_id} [{current_chart.difficulty.upper()}] Lv.{current_chart.score_level} "
                    f"(Taps={len(current_chart.taps)}, Slides={len(current_chart.slides)})",
                )
            except ChartError:
                if not use_auto_detect:
                    raise
                _emit_log(log_callback, "WARNING", f"初始曲目 {query!r} 加载失败，切换为自动识曲")

        if play_method == "chart" and use_auto_detect:
            try:
                ocr_engine = open_android_local_ocr(cfg_snapshot)
                idx_now = load_song_index(cache_dir=charts_dir, auto_fetch=False)
                if not idx_now.get("songs"):
                    try:
                        load_song_index(cache_dir=charts_dir, auto_fetch=True)
                    except Exception:
                        pass
            except Exception as exc:
                ocr_engine = None
                _emit_log(log_callback, "WARNING", f"离线 OCR 初始化失败（自动识曲不可用）：{exc}")

        def _try_auto_detect_and_preload(frm: np.ndarray) -> None:
            nonlocal current_chart, current_diff, detected_key
            if ocr_engine is None:
                return
            try:
                items = ocr_engine.read(frm)
                hit = detect_song_and_difficulty_from_ocr(
                    items,
                    cache_dir=charts_dir,
                    frame=frm,
                    explicit_difficulty=None,
                    default_difficulty=current_diff,
                    auto_fetch=False,
                )
            except Exception as exc:
                logger.debug("自动识曲 OCR 异常：%s", exc)
                return
            if hit is None:
                return
            mid, _info, title, det_diff = hit
            key = (mid, det_diff)
            if key == detected_key and current_chart is not None:
                return
            try:
                new_chart = load_chart(
                    mid,
                    det_diff,
                    cache_dir=charts_dir,
                    auto_fetch=bool(cfg_snapshot.play.chart_auto_download),
                )
            except ChartError as exc:
                _emit_log(log_callback, "WARNING", f"自动识曲命中《{title}》[{det_diff.upper()}] 但谱面加载失败：{exc}")
                return
            current_chart = new_chart
            current_diff = det_diff
            detected_key = key
            with _STATE_LOCK:
                _current_song = mid
                _current_difficulty = det_diff
            _emit_log(
                log_callback,
                "INFO",
                f"🎵 自动识曲锁定：《{title}》[{det_diff.upper()}] ({mid})",
            )

        try:
            pause_tpl = _load_pause_template()
        except Exception:
            pause_tpl = None

        with open_android_local_device(cfg_snapshot.device) as (source, touch):
            touch_ref = touch
            with _STATE_LOCK:
                _active_touch = touch
            geo = Geometry(*source.size)
            round_idx = 0
            while not stop_ev.is_set():
                if wait_for_hud and pause_tpl is not None:
                    last_wait_log = 0.0
                    last_ocr_t = 0.0
                    hud_ready = False
                    while not stop_ev.is_set():
                        try:
                            frm, _ = source.grab()
                            if isinstance(frm, np.ndarray) and frm.size > 0:
                                score, shift_d = pause_match(frm, pause_tpl)
                                life_ok = (life_fill(frm, x_shift_design=shift_d) > 0.05) if no_life_guard else True
                                if score >= MATCH_THRESHOLD and life_ok:
                                    hud_ready = True
                                    break
                                now_ocr = time.monotonic()
                                if (
                                    play_method == "chart"
                                    and use_auto_detect
                                    and ocr_engine is not None
                                    and (now_ocr - last_ocr_t) >= 0.75
                                ):
                                    last_ocr_t = now_ocr
                                    _try_auto_detect_and_preload(frm)
                        except Exception as exc:
                            logger.debug("等待打歌 HUD 抓帧异常：%s", exc)
                        now_w = time.monotonic()
                        if now_w - last_wait_log >= 2.0:
                            wait_msg = (
                                "自动识曲中，等待进入打歌界面…"
                                if (play_method == "chart" and use_auto_detect and current_chart is None)
                                else "等待进入打歌界面…"
                            )
                            _emit_log(log_callback, "INFO", wait_msg)
                            last_wait_log = now_w
                        stop_ev.wait(0.15)
                    if not hud_ready or stop_ev.is_set():
                        break
                elif play_method == "chart" and use_auto_detect and ocr_engine is not None and current_chart is None:
                    try:
                        frm0, _ = source.grab()
                        if isinstance(frm0, np.ndarray) and frm0.size > 0:
                            _try_auto_detect_and_preload(frm0)
                    except Exception as exc:
                        logger.debug("自动识曲即时抓帧异常：%s", exc)

                round_idx += 1
                with _STATE_LOCK:
                    cur_offset = _current_offset_ms
                    cur_speed = float(spec["note_speed"]) if spec.get("note_speed") is not None else _current_note_speed

                if play_method == "chart" and current_chart is not None:
                    _emit_log(
                        log_callback,
                        "INFO",
                        f"第 {round_idx} 局启动：{current_chart.music_id} [{current_diff.upper()}] "
                        f"({geo.width}x{geo.height}, offset={cur_offset:+.1f}ms, speed={cur_speed:.1f})",
                    )
                    player = ChartPlayer(
                        current_chart,
                        geo,
                        cfg_snapshot.play.vision,
                        cfg_snapshot.play.touch,
                        touch,
                        offset_ms=cur_offset,
                        note_speed=cur_speed,
                        humanize_enabled=bool(cfg_snapshot.play.chart_humanize_enabled),
                        humanize_count=int(cfg_snapshot.play.chart_humanize_count),
                        humanize_min_ms=float(cfg_snapshot.play.chart_humanize_min_ms),
                        humanize_max_ms=float(cfg_snapshot.play.chart_humanize_max_ms),
                    )
                    stats = player.run(
                        source,
                        stop=stop_ev,
                        pause_template=pause_tpl,
                        guard_lost_s=3.5,
                        check_life_zero=no_life_guard,
                        raise_visual_priority=False,
                        post_lock_yield_s=0.016,
                        disable_gc=True,
                    )
                    sync_locked = bool(stats.sync_summary.get("locked", False))
                    p50_ms = float(stats.sync_summary.get("abs_err_p50_ms", 0.0))
                    med_ms = float(stats.sync_summary.get("signed_median_ms", 0.0))
                    lead_ms = float(stats.sync_summary.get("first_lock_lead_ms", 0.0))
                    reason_tag = stats.exit_reason or "unknown"
                    total_act = int(getattr(stats, "actions_total", 0) or 0)
                    act_str = f"{stats.actions_sent}/{total_act}" if total_act > 0 else f"{stats.actions_sent}"
                    cap_fps_part = ""
                    host_now = get_android_local_host()
                    get_cap_fps = getattr(host_now, "get_capture_fps", None) if host_now is not None else None
                    if callable(get_cap_fps):
                        try:
                            cap_fps = float(get_cap_fps())
                            if cap_fps > 0.0:
                                cap_fps_part = f"（硬件截帧={cap_fps:.1f}FPS）"
                        except Exception:
                            pass
                    _emit_log(
                        log_callback,
                        "INFO",
                        f"第 {round_idx} 局结束（{reason_tag}）：锁拍={'是' if sync_locked else '否'}（预锁={lead_ms:.1f}ms），"
                        f"FPS={stats.fps:.1f}{cap_fps_part}，动作={act_str}（跳过={stats.actions_skipped_late}），"
                        f"对拍p50={p50_ms:.2f}ms / 中位={med_ms:+.2f}ms，"
                        f"均值延迟={stats.mean_late_ms:+.2f}ms / 最大={stats.max_late_ms:.1f}ms",
                    )
                else:
                    if play_method == "vision":
                        _emit_log(
                            log_callback,
                            "INFO",
                            f"第 {round_idx} 局启动（实时视觉打歌）：{geo.width}x{geo.height}, "
                            f"offset={float(cfg_snapshot.play.offset_ms):+.1f}ms, speed={cur_speed:.1f}",
                        )
                    else:
                        _emit_log(
                            log_callback,
                            "WARNING",
                            f"第 {round_idx} 局未在进歌前识别到谱面，自动回退实时视觉打歌",
                        )
                    v_player = VisionPlayer(
                        geo,
                        cfg_snapshot.play.vision,
                        cfg_snapshot.play.touch,
                        backend=touch,
                        offset_ms=float(cfg_snapshot.play.offset_ms),
                        note_speed=cur_speed,
                    )
                    v_stats = v_player.run(
                        source,
                        stop=stop_ev,
                        pause_template=pause_tpl,
                        guard_lost_s=3.5,
                    )
                    tag = "vision" if play_method == "vision" else "vision_fallback"
                    _emit_log(
                        log_callback,
                        "INFO",
                        f"第 {round_idx} 局结束（{tag}）：FPS={v_stats.fps:.1f}，"
                        f"单点={v_stats.taps}，滑键={v_stats.flicks}，长条={v_stats.hold_ticks}",
                    )

                if not loop_mode or stop_ev.is_set():
                    break
                if wait_for_hud and pause_tpl is not None:
                    while not stop_ev.is_set():
                        try:
                            frm_after, _ = source.grab()
                            if isinstance(frm_after, np.ndarray) and frm_after.size > 0:
                                sc_after, _ = pause_match(frm_after, pause_tpl)
                                if sc_after < MATCH_THRESHOLD:
                                    break
                        except Exception:
                            break
                        stop_ev.wait(0.25)
                    if stop_ev.is_set():
                        break
                if stop_ev.wait(0.8):
                    break
    finally:
        if touch_ref is not None:
            try:
                touch_ref.release_all()
            except Exception:
                pass
        with _STATE_LOCK:
            _active_touch = None


def _execute_auto_spec(spec: dict[str, Any], stop_ev: threading.Event, log_callback: Any) -> None:
    global _active_touch
    mode = str(spec["mode"])
    run_cfg: Config = spec["run_cfg"]
    records_dir: Path = spec.get("records_dir") or spec["data_dir"]
    daily_jobs: list[str] = list(spec.get("daily_jobs") or [])
    mg_opts: dict[str, Any] = dict(spec.get("minigame_opts") or {})
    touch_ref: Any | None = None
    try:
        ocr = open_android_local_ocr(run_cfg)
        with open_android_local_device(run_cfg.device) as (src, touch):
            touch_ref = touch
            with _STATE_LOCK:
                _active_touch = touch
            store = RecordStore(str(records_dir))
            nav = make_navigator(run_cfg, src, touch, ocr=ocr, stop=stop_ev, store=store)
            if mode == "daily":
                nav.go_home(timeout_s=90.0)
                failed = nav.run_daily(daily_jobs)
                if failed:
                    _emit_log(
                        log_callback,
                        "WARNING",
                        f"一键日常已完成（部分失败：{', '.join(failed)}）",
                    )
                else:
                    _emit_log(
                        log_callback,
                        "INFO",
                        f"一键日常已全部完成（共 {len(daily_jobs)} 项）",
                    )
            elif mode == "fishing":
                from .mobile_minigames import run_mobile_fishing

                res = run_mobile_fishing(nav, **mg_opts)
                _emit_log(
                    log_callback,
                    "INFO",
                    f"自动钓鱼已完成：钓获 {res.get('catches', 0)} 条，最高连钓 {res.get('best_streak', 0)}",
                )
            elif mode == "high_low":
                from .mobile_minigames import run_mobile_high_low

                res = run_mobile_high_low(nav, **mg_opts)
                _emit_log(
                    log_callback,
                    "INFO",
                    f"猜高低已完成：共 {res.get('games', 0)} 局，胜 {res.get('wins', 0)}，收获 {res.get('coins_collected', 0)} 币",
                )
            elif mode == "puka_fight":
                from .mobile_minigames import run_mobile_puka_fight

                res = run_mobile_puka_fight(nav, **mg_opts)
                _emit_log(
                    log_callback,
                    "INFO",
                    f"浮排大战已完成：共 {res.get('games', 0)} 局，胜 {res.get('wins', 0)} 场",
                )
            elif mode == "cooking":
                from .mobile_minigames import run_mobile_cooking

                with _STATE_LOCK:
                    c_model_dir = (_files_dir / "cooking_models") if _files_dir is not None else None
                res = run_mobile_cooking(nav, model_dir=c_model_dir, **mg_opts)
                _emit_log(
                    log_callback,
                    "INFO",
                    f"拼配厨房已完成：共 {res.get('games_played', 0)} 局，料理 {res.get('dishes_completed', 0)} 轮，"
                    f"自动券 +{res.get('auto_tickets_earned', 0)} 张（{res.get('stopped_reason') or '完成'}）",
                )
            elif mode == "start_game":
                host_now = get_android_local_host()
                launch_fn = getattr(host_now, "launch_game_app", None) if host_now is not None else None
                pkg = str(mg_opts.get("package") or run_cfg.device.package or "")
                timeout_s = float(mg_opts.get("timeout_s", 90.0) or 90.0)
                if callable(launch_fn):
                    _emit_log(log_callback, "INFO", f"正在拉起游戏应用：{pkg or '默认包名'}")
                    try:
                        launch_fn(pkg)
                    except TypeError:
                        launch_fn()
                    nav._sleep(1.5)
                    try:
                        nav.ensure_in_game(timeout_s=timeout_s)
                    except Exception as exc:
                        _emit_log(log_callback, "WARNING", f"拉起游戏后等待进主页提示：{exc}")
                else:
                    _emit_log(log_callback, "INFO", "当前宿主未暴露 launch_game_app 回调，尝试直接返回游戏主界面...")
                    nav.go_home(timeout_s=min(60.0, timeout_s))
                _emit_log(log_callback, "INFO", "启动游戏步骤已完成")
            else:
                session = PlaySession(
                    run_cfg,
                    src,
                    touch,
                    learned_offset_ms=store.learned_offset_ms,
                    humanizer=nav.humanizer,
                )
                runner = Runner(run_cfg, nav, session, store, stop=stop_ev)
                completed = runner.run()
                extra = f" | {runner.last_ap_s_summary}" if getattr(runner, "last_ap_s_summary", "") else ""
                _emit_log(
                    log_callback,
                    "INFO",
                    f"全自动任务已完成（{mode}）：共完成 {completed} 局{extra}",
                )
    finally:
        if touch_ref is not None:
            try:
                touch_ref.release_all()
            except Exception:
                pass
        with _STATE_LOCK:
            _active_touch = None


def _execute_board_spec(spec: dict[str, Any], stop_ev: threading.Event, log_callback: Any) -> None:
    from .board_optimizer import run_board_plan

    summary_in = spec["summary_in"]
    report_path: Path = spec["report_path"]
    _emit_log(
        log_callback,
        "INFO",
        f"启动自动点面板（0 钻石保护）：共 {summary_in['member_count']} 名成员 "
        f"(重置={summary_in['total_resets']}, 解锁={summary_in['total_unlocks']}, "
        f"连结卡={summary_in['total_connect_cards']}, dry_run={spec['dry_run']}, reconcile={spec['reconcile']})",
    )
    result = run_board_plan(
        spec["run_cfg"],
        spec["plan"],
        fast_path=bool(spec["fast_path"]),
        dry_run=bool(spec["dry_run"]),
        reconcile=bool(spec["reconcile"]),
        equip_connect_cards=bool(spec["equip_connect_cards"]),
        skip_if_matched=bool(spec["skip_if_matched"]),
        report_path=report_path,
        stop=stop_ev,
    )
    resets_done = 0
    unlocks_done = 0
    cards_done = 0
    if isinstance(result, dict):
        raw_summary = result.get("summary")
        if isinstance(raw_summary, dict):
            resets_done = int(raw_summary.get("resets_clicked", raw_summary.get("resets", 0)) or 0)
            unlocks_done = int(raw_summary.get("unlocks_clicked", raw_summary.get("unlocks", 0)) or 0)
            if "connect_cards" in raw_summary or "connect_cards_clicked" in raw_summary:
                cards_done = int(raw_summary.get("connect_cards", raw_summary.get("connect_cards_clicked", 0)) or 0)
            elif isinstance(result.get("members"), dict):
                cards_done = sum(
                    int(m.get("connect_cards", 0) or 0)
                    for m in result["members"].values()
                    if isinstance(m, dict)
                )
        else:
            for v in result.values():
                if isinstance(v, dict):
                    resets_done += int(v.get("resets", 0) or 0)
                    unlocks_done += int(v.get("unlocks", 0) or 0)
                    cards_done += int(v.get("connect_cards", 0) or 0)
    report_suffix = f"（报告={report_path.name}）" if report_path.exists() else ""
    _emit_log(
        log_callback,
        "INFO",
        f"自动点面板已完成：执行重置={resets_done}，解锁={unlocks_done}，连结卡={cards_done}{report_suffix}",
    )


def _try_safe_go_home(run_cfg: Config, stop_ev: threading.Event, log_callback: Any) -> None:
    """队列单步失败且继续执行下一步前，尽力安全回到主页，失败不影响后续步骤尝试。"""
    if stop_ev.is_set():
        return
    try:
        ocr = open_android_local_ocr(run_cfg)
        with open_android_local_device(run_cfg.device) as (src, touch):
            store = RecordStore(str(_data_dir()))
            nav = make_navigator(run_cfg, src, touch, ocr=ocr, stop=stop_ev, store=store)
            nav.go_home(timeout_s=25.0)
    except Exception as exc:
        _emit_log(log_callback, "WARNING", f"队列异常后回主页兜底失败（已忽略，继续下一步）：{exc}")


def start_standalone_play(
    song_query: str = "",
    difficulty: str = "expert",
    offset_ms: float = -20.0,
    note_speed: float = 10.0,
    loop_mode: bool = True,
    log_callback: Any = None,
    wait_for_hud: bool = True,
    auto_detect: bool = False,
    play_method: str = "chart",
    no_life_guard: bool = True,
    chart_humanize_enabled: bool = False,
    chart_humanize_count: int = 8,
    chart_humanize_min_ms: float = 28.0,
    chart_humanize_max_ms: float = 42.0,
    vision_offset_ms: float | None = None,
) -> str:
    """在后台守护线程启动单机 10 指看谱/实时视觉打歌（支持连打循环与离线 OCR 自动识曲），返回 JSON。"""
    global _worker_thread, _running, _current_mode, _current_song, _current_difficulty
    global _current_offset_ms, _current_note_speed, _active_touch
    global _queue_index, _queue_total, _current_step_label

    if get_android_local_host() is None:
        return json.dumps({"ok": False, "error": "Android 本机宿主未注册，请先调用 init_runtime()"}, ensure_ascii=False)

    payload: dict[str, Any] = {
        "song_query": song_query,
        "difficulty": difficulty,
        "offset_ms": offset_ms,
        "note_speed": note_speed,
        "loop_mode": loop_mode,
        "wait_for_hud": wait_for_hud,
        "auto_detect": auto_detect,
        "play_method": play_method,
        "no_life_guard": no_life_guard,
        "chart_humanize_enabled": chart_humanize_enabled,
        "chart_humanize_count": chart_humanize_count,
        "chart_humanize_min_ms": chart_humanize_min_ms,
        "chart_humanize_max_ms": chart_humanize_max_ms,
    }
    if vision_offset_ms is not None:
        payload["vision_offset_ms"] = vision_offset_ms

    try:
        spec = _prepare_standalone_spec(payload)
    except (TypeError, ValueError) as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    with _STATE_LOCK:
        if _running and _worker_thread is not None and _worker_thread.is_alive():
            return json.dumps({"ok": False, "error": "已有任务正在运行，请先停止"}, ensure_ascii=False)

        _stop_event.clear()
        _running = True
        _current_mode = "standalone"
        _current_song = spec["song_query"]
        _current_difficulty = spec["difficulty"]
        _current_offset_ms = spec["offset_ms"]
        _current_note_speed = spec["note_speed"]
        _queue_index = 1
        _queue_total = 1
        _current_step_label = spec["label"]
        _cfg.play.chart_offset_ms = spec["offset_ms"]
        _cfg.game.note_speed = spec["note_speed"]
        _cfg.game.difficulty = spec["difficulty"]
        _persist_config_locked()

        stop_ev = _stop_event

        def _worker() -> None:
            global _running, _current_mode, _active_touch
            global _queue_index, _queue_total, _current_step_label
            try:
                _execute_standalone_spec(spec, stop_ev, log_callback)
            except ChartError as exc:
                _emit_log(log_callback, "ERROR", f"谱面加载失败：{exc}")
            except Exception as exc:
                _emit_log(log_callback, "ERROR", f"打歌运行异常：{exc}")
            finally:
                with _STATE_LOCK:
                    _active_touch = None
                    _running = False
                    _current_mode = ""
                    _queue_index = 0
                    _queue_total = 0
                    _current_step_label = ""
                _emit_log(log_callback, "INFO", "单机打歌已停止")

        t = threading.Thread(target=_worker, name="AndroidStandalonePlay", daemon=True)
        _worker_thread = t
        t.start()

    return json.dumps(
        {
            "ok": True,
            "mode": "standalone",
            "play_method": spec["play_method"],
            "song": spec["song_query"],
            "difficulty": spec["difficulty"],
            "offset_ms": spec["offset_ms"],
            "note_speed": spec["note_speed"],
            "loop_mode": spec["loop_mode"],
            "auto_detect": spec["auto_detect"],
            "no_life_guard": spec["no_life_guard"],
        },
        ensure_ascii=False,
    )


def start_auto_task(task_json: str, log_callback: Any = None) -> str:
    """在后台守护线程启动全自动挂机任务（solo / clear_boost / clear_solo / target_score / ap_s / daily / multi_grade / multi_party），返回 JSON。"""
    global _worker_thread, _running, _current_mode, _current_song, _current_difficulty
    global _current_offset_ms, _current_note_speed, _active_touch
    global _queue_index, _queue_total, _current_step_label

    if get_android_local_host() is None:
        return json.dumps({"ok": False, "error": "Android 本机宿主未注册，请先调用 init_runtime()"}, ensure_ascii=False)

    if isinstance(task_json, dict):
        data = dict(task_json)
    else:
        try:
            data = json.loads(str(task_json or "{}"))
        except (TypeError, json.JSONDecodeError) as exc:
            return json.dumps({"ok": False, "error": f"任务参数 JSON 解析失败：{exc}"}, ensure_ascii=False)
    if not isinstance(data, dict):
        return json.dumps({"ok": False, "error": "任务参数必须为 JSON 对象"}, ensure_ascii=False)

    try:
        spec = _prepare_auto_step_spec(data)
    except (TypeError, ValueError) as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    mode = spec["mode"]
    with _STATE_LOCK:
        if _running and _worker_thread is not None and _worker_thread.is_alive():
            return json.dumps({"ok": False, "error": "已有任务正在运行，请先停止"}, ensure_ascii=False)

        _stop_event.clear()
        _running = True
        _current_mode = mode
        _current_song = spec["song"]
        _current_difficulty = spec["difficulty"]
        _current_offset_ms = spec["offset_ms"]
        _current_note_speed = spec["note_speed"]
        _queue_index = 1
        _queue_total = 1
        _current_step_label = spec["label"]
        _cfg.play.chart_offset_ms = spec["offset_ms"]
        _cfg.game.note_speed = spec["note_speed"]
        _cfg.game.difficulty = spec["difficulty"]
        _persist_config_locked()

        stop_ev = _stop_event

        def _worker() -> None:
            global _running, _current_mode, _active_touch
            global _queue_index, _queue_total, _current_step_label
            pkg_logger = logging.getLogger("holodreams_auto")
            log_handler = _CallbackLogHandler(log_callback)
            prev_level = pkg_logger.level
            try:
                if pkg_logger.getEffectiveLevel() > logging.INFO:
                    pkg_logger.setLevel(logging.INFO)
                pkg_logger.addHandler(log_handler)
                _emit_log(log_callback, "INFO", f"启动全自动任务：{spec['label']}")
                _execute_auto_spec(spec, stop_ev, log_callback)
            except Exception as exc:
                _emit_log(log_callback, "ERROR", f"全自动任务异常中断（{mode}）：{exc}")
            finally:
                pkg_logger.removeHandler(log_handler)
                pkg_logger.setLevel(prev_level)
                with _STATE_LOCK:
                    _active_touch = None
                    _running = False
                    _current_mode = ""
                    _queue_index = 0
                    _queue_total = 0
                    _current_step_label = ""
                _emit_log(log_callback, "INFO", "自动任务已停止")

        t = threading.Thread(target=_worker, name=f"AndroidAutoTask-{mode}", daemon=True)
        _worker_thread = t
        t.start()

    return json.dumps(
        {
            "ok": True,
            "mode": mode,
            "live_mode": spec["live_mode"],
            "play_method": spec["play_method"],
            "difficulty": spec["difficulty"],
            "song_mode": spec["song_mode"],
            "multi_pickup": spec["multi_pickup"],
            "multi_reselect_leader": spec["multi_reselect_leader"],
            "lb_refill": spec["lb_refill"],
            "lb_refill_limit": spec["lb_refill_limit"],
            "runs": spec["runs"],
            "offset_ms": spec["offset_ms"],
            "note_speed": spec["note_speed"],
            "target_score": spec["target_score"],
            "clear_boost": spec["clear_boost"],
            **({"daily_jobs": spec["daily_jobs"]} if mode == "daily" else {}),
        },
        ensure_ascii=False,
    )


def _summarize_board_plan(plan: Any) -> dict[str, Any]:
    members_info = [
        {
            "member": str(m.member),
            "resets": len(m.reset_nodes),
            "unlocks": len(m.unlock_nodes),
            "connect_cards": len(m.connect_cards),
        }
        for m in plan.members
    ]
    return {
        "member_count": len(plan.members),
        "total_resets": sum(item["resets"] for item in members_info),
        "total_unlocks": sum(item["unlocks"] for item in members_info),
        "total_connect_cards": sum(item["connect_cards"] for item in members_info),
        "members": members_info,
    }


def get_board_extractor_js() -> str:
    """返回 ``holodori.best`` 官方一键面板方案提取 JS 脚本。"""
    from .board_optimizer import HOLODORI_BROWSER_EXTRACTOR_JS

    return HOLODORI_BROWSER_EXTRACTOR_JS


def save_board_plan_json_str(raw_json: str) -> str:
    """校验面板 JSON 方案并原子落盘至 ``<files_dir>/data/board_plans/latest_plan.json``，返回摘要 JSON。"""
    from .board_optimizer import load_board_plan_json_text, save_board_plan_json

    try:
        plan = load_board_plan_json_text(str(raw_json or ""))
        if not plan.members:
            return json.dumps({"ok": False, "error": "面板方案至少需要包含 1 名成员"}, ensure_ascii=False)
        plan_path = _board_plan_path()
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        save_board_plan_json(plan, plan_path)
        summary = _summarize_board_plan(plan)
        return json.dumps({"ok": True, "path": str(plan_path), **summary}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


def get_saved_board_plan_summary() -> str:
    """读取已保存的 ``latest_plan.json`` 并返回摘要 JSON；未保存时返回 ``{"ok": true, "exists": false}``。"""
    from .board_optimizer import load_board_plan_json

    plan_path = _board_plan_path()
    if not plan_path.is_file():
        return json.dumps({"ok": True, "exists": False}, ensure_ascii=False)
    try:
        plan = load_board_plan_json(plan_path)
        summary = _summarize_board_plan(plan)
        return json.dumps({"ok": True, "exists": True, "path": str(plan_path), **summary}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"ok": False, "exists": False, "error": str(exc)}, ensure_ascii=False)


def start_board_optimize(options_json: str = "{}", log_callback: Any = None) -> str:
    """在后台守护线程执行 0 钻石安全自动点面板（复用 ``board_optimizer.run_board_plan``），返回 JSON。"""
    global _worker_thread, _running, _current_mode, _active_touch
    global _queue_index, _queue_total, _current_step_label

    if get_android_local_host() is None:
        return json.dumps({"ok": False, "error": "Android 本机宿主未注册，请先调用 init_runtime()"}, ensure_ascii=False)

    if isinstance(options_json, dict):
        opts = dict(options_json)
    else:
        try:
            opts = json.loads(str(options_json or "{}"))
        except (TypeError, json.JSONDecodeError) as exc:
            return json.dumps({"ok": False, "error": f"面板参数 JSON 解析失败：{exc}"}, ensure_ascii=False)
    if not isinstance(opts, dict):
        return json.dumps({"ok": False, "error": "面板参数必须为 JSON 对象"}, ensure_ascii=False)

    try:
        spec = _prepare_board_step_spec(opts)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    with _STATE_LOCK:
        if _running and _worker_thread is not None and _worker_thread.is_alive():
            return json.dumps({"ok": False, "error": "已有任务正在运行，请先停止"}, ensure_ascii=False)

        _stop_event.clear()
        _running = True
        _current_mode = "board"
        _queue_index = 1
        _queue_total = 1
        _current_step_label = spec["label"]
        stop_ev = _stop_event

        def _worker() -> None:
            global _running, _current_mode, _active_touch
            global _queue_index, _queue_total, _current_step_label
            pkg_logger = logging.getLogger("holodreams_auto")
            log_handler = _CallbackLogHandler(log_callback)
            prev_level = pkg_logger.level
            try:
                if pkg_logger.getEffectiveLevel() > logging.INFO:
                    pkg_logger.setLevel(logging.INFO)
                pkg_logger.addHandler(log_handler)
                _execute_board_spec(spec, stop_ev, log_callback)
            except Exception as exc:
                _emit_log(log_callback, "ERROR", f"自动点面板异常中断：{exc}")
            finally:
                pkg_logger.removeHandler(log_handler)
                pkg_logger.setLevel(prev_level)
                with _STATE_LOCK:
                    _active_touch = None
                    _running = False
                    _current_mode = ""
                    _queue_index = 0
                    _queue_total = 0
                    _current_step_label = ""
                _emit_log(log_callback, "INFO", "自动点面板已停止")

        t = threading.Thread(target=_worker, name="AndroidBoardOptimize", daemon=True)
        _worker_thread = t
        t.start()

    return json.dumps(
        {
            "ok": True,
            "mode": "board",
            "member_count": spec["summary_in"]["member_count"],
            "fast_path": spec["fast_path"],
            "equip_connect_cards": spec["equip_connect_cards"],
            "skip_if_matched": spec["skip_if_matched"],
            "dry_run": spec["dry_run"],
            "reconcile": spec["reconcile"],
        },
        ensure_ascii=False,
    )


def start_task_queue(queue_json: str, log_callback: Any = None) -> str:
    """按给定顺序在单一后台工作线程中串行执行多任务队列（共用 ``_stop_event``），返回 JSON。"""
    global _worker_thread, _running, _current_mode, _current_song, _current_difficulty
    global _current_offset_ms, _current_note_speed, _active_touch
    global _queue_index, _queue_total, _current_step_label

    if get_android_local_host() is None:
        return json.dumps({"ok": False, "error": "Android 本机宿主未注册，请先调用 init_runtime()"}, ensure_ascii=False)

    if isinstance(queue_json, (dict, list)):
        parsed = queue_json
    else:
        try:
            parsed = json.loads(str(queue_json or "{}"))
        except (TypeError, json.JSONDecodeError) as exc:
            return json.dumps({"ok": False, "error": f"任务队列 JSON 解析失败：{exc}"}, ensure_ascii=False)

    defaults: dict[str, Any] = {}
    continue_on_error = True
    if isinstance(parsed, list):
        raw_tasks = parsed
    elif isinstance(parsed, dict):
        defaults = dict(parsed)
        continue_on_error = _parse_bool(parsed.get("continue_on_error"), True)
        raw_tasks = parsed.get("tasks", parsed.get("steps", parsed.get("queue")))
    else:
        return json.dumps({"ok": False, "error": "任务队列必须为 JSON 对象或任务数组"}, ensure_ascii=False)

    if not isinstance(raw_tasks, list) or not raw_tasks:
        return json.dumps({"ok": False, "error": "任务队列不能为空，请至少勾选 1 个任务"}, ensure_ascii=False)

    specs: list[dict[str, Any]] = []
    for idx, step in enumerate(raw_tasks, start=1):
        if not isinstance(step, dict):
            return json.dumps({"ok": False, "error": f"第 {idx} 步任务必须为 JSON 对象"}, ensure_ascii=False)
        try:
            specs.append(_prepare_step_spec(step, defaults=defaults))
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"第 {idx} 步任务参数无效：{exc}"}, ensure_ascii=False)

    total_steps = len(specs)
    with _STATE_LOCK:
        if _running and _worker_thread is not None and _worker_thread.is_alive():
            return json.dumps({"ok": False, "error": "已有任务正在运行，请先停止"}, ensure_ascii=False)

        _stop_event.clear()
        _running = True
        _current_mode = specs[0]["mode"]
        _current_song = str(specs[0].get("song", specs[0].get("song_query", "")) or "")
        _current_difficulty = str(specs[0].get("difficulty", _current_difficulty) or _current_difficulty)
        _queue_index = 1
        _queue_total = total_steps
        _current_step_label = specs[0]["label"]
        if defaults.get("offset_ms") is not None:
            _current_offset_ms = float(defaults["offset_ms"])
            _cfg.play.chart_offset_ms = _current_offset_ms
        if defaults.get("note_speed") is not None:
            _current_note_speed = max(1.0, min(15.0, float(defaults["note_speed"])))
            _cfg.game.note_speed = _current_note_speed
        _apply_notify_dict(_cfg, defaults)
        _persist_config_locked()

        stop_ev = _stop_event

        def _worker() -> None:
            global _running, _current_mode, _current_song, _current_difficulty, _active_touch
            global _queue_index, _queue_total, _current_step_label
            pkg_logger = logging.getLogger("holodreams_auto")
            log_handler = _CallbackLogHandler(log_callback)
            prev_level = pkg_logger.level
            succeeded = 0
            failed = 0
            try:
                if pkg_logger.getEffectiveLevel() > logging.INFO:
                    pkg_logger.setLevel(logging.INFO)
                pkg_logger.addHandler(log_handler)
                _emit_log(
                    log_callback,
                    "INFO",
                    f"启动多任务连续队列（共 {total_steps} 步，异常继续={'开启' if continue_on_error else '关闭'}）",
                )
                for step_idx, spec in enumerate(specs, start=1):
                    if stop_ev.is_set():
                        _emit_log(log_callback, "INFO", f"已触发停止，跳过剩余 {total_steps - step_idx + 1} 步任务")
                        break
                    step_label = str(spec["label"])
                    with _STATE_LOCK:
                        _current_mode = str(spec["mode"])
                        _current_song = str(spec.get("song", spec.get("song_query", "")) or "")
                        if spec.get("difficulty"):
                            _current_difficulty = str(spec["difficulty"])
                        _queue_index = step_idx
                        _queue_total = total_steps
                        _current_step_label = step_label
                    _emit_log(log_callback, "INFO", f"[队列 {step_idx}/{total_steps}] 开始执行：{step_label}")
                    try:
                        kind = spec["kind"]
                        if kind == "board":
                            _execute_board_spec(spec, stop_ev, log_callback)
                        elif kind == "standalone":
                            _execute_standalone_spec(spec, stop_ev, log_callback)
                        else:
                            _execute_auto_spec(spec, stop_ev, log_callback)
                        succeeded += 1
                        _emit_log(log_callback, "INFO", f"[队列 {step_idx}/{total_steps}] 已完成：{step_label}")
                    except Exception as exc:
                        failed += 1
                        _emit_log(log_callback, "ERROR", f"[队列 {step_idx}/{total_steps}] 执行异常（{step_label}）：{exc}")
                        if stop_ev.is_set():
                            break
                        if _is_fatal_android_host_error(exc):
                            _emit_log(
                                log_callback,
                                "ERROR",
                                f"[队列 {step_idx}/{total_steps}] 检测到 Shizuku/截屏权限或宿主连接丢失，立即终止整个队列",
                            )
                            break
                        if not continue_on_error:
                            _emit_log(log_callback, "WARNING", "队列配置为遇错即停，终止后续任务")
                            break
                        if step_idx < total_steps:
                            _emit_log(log_callback, "WARNING", "尝试安全回到主页后继续执行下一步任务...")
                            _try_safe_go_home(spec["run_cfg"], stop_ev, log_callback)
                _emit_log(
                    log_callback,
                    "INFO",
                    f"多任务连续队列结束：成功 {succeeded}/{total_steps} 步，异常 {failed} 步",
                )
            finally:
                pkg_logger.removeHandler(log_handler)
                pkg_logger.setLevel(prev_level)
                with _STATE_LOCK:
                    touch_ref = _active_touch
                if touch_ref is not None:
                    try:
                        touch_ref.release_all()
                    except Exception:
                        pass
                with _STATE_LOCK:
                    _active_touch = None
                    _running = False
                    _current_mode = ""
                    _queue_index = 0
                    _queue_total = 0
                    _current_step_label = ""
                _emit_log(log_callback, "INFO", "任务队列已停止")

        t = threading.Thread(target=_worker, name="AndroidTaskQueue", daemon=True)
        _worker_thread = t
        t.start()

    return json.dumps(
        {
            "ok": True,
            "mode": "queue",
            "queue_total": total_steps,
            "continue_on_error": continue_on_error,
            "steps": [{"mode": s["mode"], "label": s["label"]} for s in specs],
        },
        ensure_ascii=False,
    )


def check_cooking_models(point_model: str = "resnet18", verify_hash: bool = False) -> str:
    """检查手机端拼配厨房 ONNX 模型就绪状态，返回 JSON。"""
    from .mobile_games.cooking_models import check_mobile_cooking_models, resolve_mobile_cooking_models_dir

    with _STATE_LOCK:
        model_dir = (_files_dir / "cooking_models") if _files_dir is not None else resolve_mobile_cooking_models_dir()
    try:
        pm = str(point_model or "resnet18").strip().lower()
        if pm not in _VALID_COOKING_POINT_MODELS:
            pm = "resnet18"
        st = check_mobile_cooking_models(model_dir, point_model=pm, verify_hash=bool(verify_hash))
        payload = st.to_dict()
        payload["ok"] = True
        return json.dumps(payload, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"ok": False, "ready": False, "error": str(exc), "summary": f"检查失败：{exc}"}, ensure_ascii=False)


def download_cooking_models(point_model: str = "resnet18", log_callback: Any = None, force_redownload: bool = False) -> str:
    """按需从官方 GitHub Releases 下载并校验拼配厨房 ONNX 权重至 ``<files_dir>/cooking_models/``，返回 JSON。"""
    from .mobile_games.cooking_models import download_mobile_cooking_models, resolve_mobile_cooking_models_dir

    with _STATE_LOCK:
        model_dir = (_files_dir / "cooking_models") if _files_dir is not None else resolve_mobile_cooking_models_dir()
    pm = str(point_model or "resnet18").strip().lower()
    if pm not in _VALID_COOKING_POINT_MODELS:
        pm = "resnet18"
    last_pct = [-1]

    def _progress(done: int, total: int) -> None:
        pct = int(min(100, done * 100 // max(1, total)))
        if pct >= last_pct[0] + 10 or pct == 100:
            last_pct[0] = pct
            _emit_log(
                log_callback,
                "INFO",
                f"拼配厨房模型下载进度：{done / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB ({pct}%)",
            )

    try:
        _emit_log(log_callback, "INFO", f"开始检查/下载拼配厨房 ONNX 模型（{pm}）→ {model_dir}")
        st = download_mobile_cooking_models(
            model_dir,
            point_model=pm,
            force_redownload=bool(force_redownload),
            progress_cb=_progress,
        )
        _emit_log(log_callback, "INFO", f"拼配厨房模型就绪：{st.summary_text()}")
        payload = st.to_dict()
        payload["ok"] = True
        return json.dumps(payload, ensure_ascii=False)
    except Exception as exc:
        _emit_log(log_callback, "WARNING", f"拼配厨房模型下载/校验失败：{exc}")
        return json.dumps({"ok": False, "ready": False, "error": str(exc), "summary": f"下载失败：{exc}"}, ensure_ascii=False)


def stop_play(timeout_s: float = 5.0) -> str:
    """停止正在运行的任意移动端任务线程并兜底释放所有活跃手指，返回 JSON。"""
    global _running, _current_mode, _active_touch
    global _queue_index, _queue_total, _current_step_label
    _stop_event.set()
    with _STATE_LOCK:
        worker = _worker_thread
        touch_ref = _active_touch
    if worker is not None and worker.is_alive() and worker is not threading.current_thread():
        worker.join(timeout=max(0.2, float(timeout_s)))
    if touch_ref is not None:
        try:
            touch_ref.release_all()
        except Exception:
            pass
    with _STATE_LOCK:
        if _worker_thread is None or not _worker_thread.is_alive():
            _running = False
            _current_mode = ""
            _active_touch = None
            _queue_index = 0
            _queue_total = 0
            _current_step_label = ""
        _set_last_message("已停止")
        stopped = not _running
    return json.dumps({"ok": True, "stopped": stopped}, ensure_ascii=False)
