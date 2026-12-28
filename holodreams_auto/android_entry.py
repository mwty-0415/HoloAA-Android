"""独立 Android APK（Chaquopy）Python 运行时入口。

面向脱离电脑运行的独立 Android APK：
- 仅依赖 Python 标准库、numpy、cv2、PyYAML、requests 与 ``holodreams_auto`` 移动端核心；
- 供 Kotlin 层通过 Chaquopy 直接调用：
  - :func:`init_runtime`：初始化可写目录、可选 <1MB 核心热更覆盖层与本机宿主注册；
  - :func:`list_songs`：查询/刷新公开曲库索引供手机端选曲；
  - :func:`start_standalone_play` / :func:`stop_play`：后台守护线程驱动 :class:`ChartPlayer` 单机 10 指看谱打歌；
  - :func:`update_offset` / :func:`get_status`：持久化偏移微调与实时运行态查询。
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config, load_config, save_config
from .device.android_local import (
    AndroidLocalOcr,
    AndroidLocalSource,
    get_android_local_host,
    open_android_local_device,
    open_android_local_ocr,
    register_android_local_host,
)
from .device.ppocr_onnx import _as_uint8_array
from .geometry import Geometry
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
from .player.vision import VisionPlayer

logger = logging.getLogger(__name__)

APK_API_VERSION = 1
_VALID_DIFFICULTIES = frozenset(("easy", "normal", "hard", "expert"))

_STATE_LOCK = threading.RLock()
_files_dir: Path | None = None
_config_path: Path | None = None
_charts_dir: Path | None = None
_cfg: Config = Config()

_stop_event = threading.Event()
_worker_thread: threading.Thread | None = None
_active_touch: Any | None = None

_running: bool = False
_current_song: str = ""
_current_difficulty: str = "expert"
_current_offset_ms: float = -20.0
_current_note_speed: float = 10.0
_last_message: str = "未初始化"
_override_info: dict[str, Any] = {"active": False, "reason": "not_checked"}


class _HostAdapter:
    """将 Kotlin/Chaquopy 宿主返回值安全规范化为原生 Python tuple/bytes，同时透明兼容纯 Python Mock 宿主。"""

    def __init__(self, raw_host: Any) -> None:
        self._raw = raw_host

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

    def grab_frame(self) -> tuple[Any, ...]:
        fn = getattr(self._raw, "grab_frame", None)
        if not callable(fn):
            raise RuntimeError("Android 本机宿主缺少 grab_frame() 方法")
        return self._normalize_frame_tuple(fn())

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._raw, name)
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


def _emit_log(log_callback: Any, level: str, msg: str) -> None:
    _set_last_message(msg)
    lvl = str(level or "INFO").upper()
    if lvl == "ERROR":
        logger.error("[android_entry] %s", msg)
    elif lvl == "WARNING":
        logger.warning("[android_entry] %s", msg)
    else:
        logger.info("[android_entry] %s", msg)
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


def init_runtime(files_dir: str, host: Any) -> str:
    """初始化独立 Android APK 的 Python 运行时，返回 JSON 状态字符串。"""
    global _files_dir, _config_path, _charts_dir, _cfg
    global _current_offset_ms, _current_note_speed, _override_info

    raw_dir = str(files_dir or "").strip()
    if not raw_dir:
        return json.dumps({"ok": False, "error": "files_dir 不能为空"}, ensure_ascii=False)
    if host is None:
        return json.dumps({"ok": False, "error": "host 不能为空"}, ensure_ascii=False)

    root = Path(raw_dir).resolve()
    charts_dir = root / "data" / "charts"
    config_path = root / "config.yaml"
    charts_dir.mkdir(parents=True, exist_ok=True)

    override = _try_activate_core_override(root)
    adapted_host = _wrap_host_if_needed(host)
    register_android_local_host(adapted_host)

    with _STATE_LOCK:
        _files_dir = root
        _charts_dir = charts_dir
        _config_path = config_path
        _override_info = override

        if config_path.is_file():
            cfg = load_config(config_path)
        else:
            cfg = Config()
            cfg.device.backend = "android_local"
            cfg.play.mode = "chart"
            cfg.play.chart_offset_ms = -20.0
            cfg.game.play_method = "chart"
            cfg.game.note_speed = 10.0

        cfg.device.backend = "android_local"
        cfg.play.mode = "chart"
        cfg.game.play_method = "chart"
        cfg.play.chart_cache_dir = str(charts_dir)
        _cfg = cfg
        _current_offset_ms = float(cfg.play.chart_offset_ms)
        _current_note_speed = float(cfg.game.note_speed)
        _persist_config_locked()
        _set_last_message("运行时已初始化")

        ocr_ready = _query_host_ocr_ready(adapted_host)
        return json.dumps(
            {
                "ok": True,
                "files_dir": str(root),
                "charts_dir": str(charts_dir),
                "config_path": str(config_path),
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
    """返回当前单机打歌运行状态 JSON。"""
    with _STATE_LOCK:
        alive = bool(_worker_thread is not None and _worker_thread.is_alive())
        return json.dumps(
            {
                "running": bool(_running and alive),
                "song": _current_song,
                "difficulty": _current_difficulty,
                "offset_ms": _current_offset_ms,
                "note_speed": _current_note_speed,
                "last_message": _last_message,
                "override_active": bool(_override_info.get("active", False)),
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


def start_standalone_play(
    song_query: str,
    difficulty: str = "expert",
    offset_ms: float = -20.0,
    note_speed: float = 10.0,
    loop_mode: bool = True,
    log_callback: Any = None,
    wait_for_hud: bool = True,
    auto_detect: bool = False,
) -> str:
    """在后台守护线程启动单机 10 指看谱打歌（支持连打循环与离线 OCR 自动识曲），返回 JSON。"""
    global _worker_thread, _running, _current_song, _current_difficulty
    global _current_offset_ms, _current_note_speed, _active_touch

    query = str(song_query or "").strip()
    diff = str(difficulty or "expert").strip().lower()
    use_auto_detect = bool(auto_detect)
    if not use_auto_detect and not query:
        return json.dumps({"ok": False, "error": "曲目名称或 ID 不能为空"}, ensure_ascii=False)
    if diff not in _VALID_DIFFICULTIES:
        return json.dumps({"ok": False, "error": f"不支持的难度：{difficulty!r}"}, ensure_ascii=False)
    if get_android_local_host() is None:
        return json.dumps({"ok": False, "error": "Android 本机宿主未注册，请先调用 init_runtime()"}, ensure_ascii=False)

    off_val = float(offset_ms)
    spd_val = max(1.0, min(15.0, float(note_speed)))

    with _STATE_LOCK:
        if _running and _worker_thread is not None and _worker_thread.is_alive():
            return json.dumps({"ok": False, "error": "已有打歌任务正在运行，请先停止"}, ensure_ascii=False)

        _stop_event.clear()
        _running = True
        _current_song = query
        _current_difficulty = diff
        _current_offset_ms = off_val
        _current_note_speed = spd_val
        _cfg.play.chart_offset_ms = off_val
        _cfg.game.note_speed = spd_val
        _cfg.game.difficulty = diff
        _persist_config_locked()

        charts_dir = _charts_dir or Path(_cfg.play.chart_cache_dir)
        cfg_snapshot = _cfg
        stop_ev = _stop_event

        def _worker() -> None:
            global _running, _active_touch, _current_song, _current_difficulty
            touch_ref: Any | None = None
            try:
                current_chart: Chart | None = None
                current_diff: str = diff
                detected_key: tuple[str, str] | None = None
                ocr_engine: AndroidLocalOcr | None = None

                if query:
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

                if use_auto_detect:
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
                                        if score >= MATCH_THRESHOLD and life_fill(frm, x_shift_design=shift_d) > 0.05:
                                            hud_ready = True
                                            break
                                        now_ocr = time.monotonic()
                                        if use_auto_detect and ocr_engine is not None and (now_ocr - last_ocr_t) >= 0.75:
                                            last_ocr_t = now_ocr
                                            _try_auto_detect_and_preload(frm)
                                except Exception as exc:
                                    logger.debug("等待打歌 HUD 抓帧异常：%s", exc)
                                now_w = time.monotonic()
                                if now_w - last_wait_log >= 2.0:
                                    wait_msg = (
                                        "自动识曲中，等待进入打歌界面…"
                                        if (use_auto_detect and current_chart is None)
                                        else "等待进入打歌界面…"
                                    )
                                    _emit_log(log_callback, "INFO", wait_msg)
                                    last_wait_log = now_w
                                stop_ev.wait(0.15)
                            if not hud_ready or stop_ev.is_set():
                                break
                        elif use_auto_detect and ocr_engine is not None and current_chart is None:
                            try:
                                frm0, _ = source.grab()
                                if isinstance(frm0, np.ndarray) and frm0.size > 0:
                                    _try_auto_detect_and_preload(frm0)
                            except Exception as exc:
                                logger.debug("自动识曲即时抓帧异常：%s", exc)

                        round_idx += 1
                        with _STATE_LOCK:
                            cur_offset = _current_offset_ms
                            cur_speed = _current_note_speed

                        if current_chart is not None:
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
                                check_life_zero=True,
                                raise_visual_priority=False,
                                post_lock_yield_s=0.012,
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
                            _emit_log(
                                log_callback,
                                "INFO",
                                f"第 {round_idx} 局结束（vision_fallback）：FPS={v_stats.fps:.1f}，"
                                f"单点={v_stats.taps}，滑键={v_stats.flicks}，长条={v_stats.hold_ticks}",
                            )

                        if not loop_mode or stop_ev.is_set():
                            break
                        if wait_for_hud and pause_tpl is not None:
                            # 先等待本局暂停键消失（已离开演奏画面），再进入下一局 HUD 等待（若玩家点「重来」则自动保留上一局谱面）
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
            except ChartError as exc:
                _emit_log(log_callback, "ERROR", f"谱面加载失败：{exc}")
            except Exception as exc:
                _emit_log(log_callback, "ERROR", f"打歌运行异常：{exc}")
            finally:
                if touch_ref is not None:
                    try:
                        touch_ref.release_all()
                    except Exception:
                        pass
                with _STATE_LOCK:
                    _active_touch = None
                    _running = False
                _emit_log(log_callback, "INFO", "单机打歌已停止")

        t = threading.Thread(target=_worker, name="AndroidStandalonePlay", daemon=True)
        _worker_thread = t
        t.start()

    return json.dumps(
        {
            "ok": True,
            "song": query,
            "difficulty": diff,
            "offset_ms": off_val,
            "note_speed": spd_val,
            "loop_mode": bool(loop_mode),
            "auto_detect": use_auto_detect,
        },
        ensure_ascii=False,
    )


def stop_play(timeout_s: float = 5.0) -> str:
    """停止正在运行的单机打歌线程并兜底释放所有活跃手指，返回 JSON。"""
    global _running, _active_touch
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
            _active_touch = None
        _set_last_message("已停止")
        stopped = not _running
    return json.dumps({"ok": True, "stopped": stopped}, ensure_ascii=False)
