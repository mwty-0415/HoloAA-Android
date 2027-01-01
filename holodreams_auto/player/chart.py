"""hololive Dreams 谱面获取、Holodori SUS 解析与 PC 6 键无冲突事件编译模块。

数据来源：
- 官方公开静态 CDN（无鉴权、无跳转）：
  ``https://cdn.holodori.dev/assets/resources/chart_{music_id}_{difficulty}.sus/chart_{music_id}_{difficulty}.sus``
- 本地离线缓存目录：``data/charts/``（原子写落盘，严格校验路径边界与 HTTPS 白名单）。

坐标系与键位映射：
- 游戏内标准谱面为 12 子轨（``lane ∈ [0..11]``，``width ∈ [1..12]``，``lane + width <= 12``），
  在 SUS 中以 ``base62(lane + 2)``（字符 ``'2'..'d'``）编码；
- ``#VISION_SUS_FORMAT_VERSION >= 4``（Ver.1.3.100+）采用 24 子轨（``'2'..'p'``，全宽 ``'o'=24``），
  解析合并阶段保持原始整数坐标，输出 ``TapNote`` / ``SlidePoint`` 时归一化回标准 ``[0.0, 12.0]`` 坐标系（奇数半子轨保留 ``.5``）；
- PC 端 6 键（``S, D, F, J, K, L``，索引 ``0..5``）分别覆盖子轨区间 ``[2k, 2k+2)``；
- 普通长条（无尾滑）无尾判，编译时延后至 ``t_end + tail_margin_s`` 并保证在同键下一音符前至少 ``11ms`` 抬键；
- 带尾滑长条（``LONG_FLICK_END``）在精确 ``t_end`` 抬键触发判定。
"""

from __future__ import annotations

import bisect
import difflib
import heapq
import json
import logging
import math
import os
import random
import re
import tempfile
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse
import threading

import requests

logger = logging.getLogger(__name__)

NUM_SUB_LANES = 12
NUM_SUB_LANES_V4 = 24
NUM_PC_KEYS = 6

CHART_ALLOWED_HOSTS = frozenset({"cdn.holodori.dev", "api.holodori.best", "holodori.best"})
SONG_INDEX_ALLOWED_HOSTS = frozenset({"raw.githubusercontent.com"})
CHART_MAX_BYTES = 2 * 1024 * 1024  # 2 MB
SONG_INDEX_MAX_BYTES = 10 * 1024 * 1024  # 10 MB

VALID_DIFFICULTIES = frozenset({"easy", "normal", "hard", "expert", "master"})
_DIFF_TYPE_TO_NAME = {
    1: "easy",
    2: "normal",
    3: "hard",
    4: "expert",
    5: "master",
}
_MUSIC_ID_RE = re.compile(r"^m\d{3,6}$")

# SUS 解析正则
_MEASURE_LEN_RE = re.compile(r"^#(\d{3})02:[ \t]*([0-9]+(?:\.[0-9]+)?)\s*$")
_MEASURE_COUNT_RE = re.compile(r"^#MEASURE_COUNT[ \t]+(\d+)\s*$")
_WAVEOFFSET_RE = re.compile(r"^#WAVEOFFSET[ \t]+([^\s]+)\s*$")
_BASEBPM_RE = re.compile(r"^#BASEBPM[ \t]+([^\s]+)\s*$")
_BPM_DEF_RE = re.compile(r"^#BPM([0-9a-zA-Z]{2}):[ \t]*([^\s]+)\s*$")
_NMS_DEF_RE = re.compile(r"^#NMS([0-9a-zA-Z]{2}):[ \t]*([^\s]+)\s*$")
_NOTE_RE = re.compile(r"^#(\d{3})([0-9a-z])([0-9a-zA-Z]):[ \t]*([0-9a-zA-Z]+)\s*$")
_LONG_RE = re.compile(r"^#(\d{3})([234])([0-9a-z])([0-9a-zA-Z]):[ \t]*([0-9a-zA-Z]+)\s*$")
_GHOST_RE = re.compile(r"^#(\d{3})6([0-9a-z])([0-9a-zA-Z])([0-9A-Fa-f]{4}):[ \t]*([0-9a-zA-Z]+)\s*$")

# 内部音符类型编码（对齐 Holodori SusConverter）
_NT_NORMAL = 1
_NT_LONG_START = 2
_NT_LONG_END = 3
_NT_LONG_FLICK_END = 4
_NT_RELAY_ACTIVE = 5
_NT_RELAY_DEACTIVE = 6
_NT_BEZIER = 7
_NT_FLICK = 9
_NT_DAMAGE = 10


class ChartError(RuntimeError):
    """谱面获取、校验或解析失败。"""


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(data)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _safe_cache_path(cache_dir: str | Path, filename: str) -> Path:
    root = Path(cache_dir).resolve()
    cand = (root / filename).resolve()
    if not cand.is_relative_to(root):
        raise ChartError(f"拒绝越界缓存路径：{filename!r}")
    return cand


def _http_get_limited(
    url: str,
    *,
    allowed_hosts: frozenset[str],
    max_bytes: int,
    timeout_s: float = 12.0,
) -> bytes:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host not in allowed_hosts:
        raise ChartError(f"拒绝访问非白名单地址：{parsed.scheme}://{host}")
    try:
        with requests.get(
            url,
            timeout=timeout_s,
            allow_redirects=False,
            stream=True,
            headers={"User-Agent": "HoloDreams-Auto/1.0"},
        ) as resp:
            if resp.status_code != 200:
                raise ChartError(f"下载失败 (HTTP {resp.status_code})：{parsed.path}")
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise ChartError(f"响应体超过大小上限 ({max_bytes} 字节)：{parsed.path}")
                chunks.append(chunk)
            return b"".join(chunks)
    except ChartError:
        raise
    except Exception as exc:
        raise ChartError(f"网络请求失败 ({host}{parsed.path})：{exc}") from exc


def validate_chart_id(music_id: str, difficulty: str) -> tuple[str, str]:
    mid = str(music_id or "").strip().lower()
    diff = str(difficulty or "").strip().lower()
    if not _MUSIC_ID_RE.fullmatch(mid):
        raise ChartError(f"非法曲目 ID：{music_id!r}（须为 m0001 格式）")
    if diff not in VALID_DIFFICULTIES:
        raise ChartError(f"非法难度名：{difficulty!r}（须为 {sorted(VALID_DIFFICULTIES)} 之一）")
    return mid, diff


def chart_cdn_url(music_id: str, difficulty: str) -> str:
    mid, diff = validate_chart_id(music_id, difficulty)
    asset = f"chart_{mid}_{diff}"
    return f"https://cdn.holodori.dev/assets/resources/{asset}.sus/{asset}.sus"


def fetch_holodori_sus(
    music_id: str,
    difficulty: str,
    *,
    cache_dir: str | Path = "data/charts",
    force_refresh: bool = False,
    auto_fetch: bool = True,
    timeout_s: float = 12.0,
) -> tuple[str, Path]:
    """加载指定曲目与难度的原生 ``.sus`` 谱面文本（优先读本地缓存，缺失时按 ``auto_fetch`` 决定是否从官方 CDN 下载并原子缓存）。"""
    mid, diff = validate_chart_id(music_id, difficulty)
    cache_file = _safe_cache_path(cache_dir, f"{mid}_{diff}.sus")
    if not force_refresh and cache_file.exists():
        text = cache_file.read_text(encoding="utf-8", errors="replace")
        if text.strip():
            return text, cache_file

    if not auto_fetch:
        raise ChartError(f"本地缓存缺少谱面 {mid}_{diff}.sus 且已禁用自动联网拉谱")

    url = chart_cdn_url(mid, diff)
    raw = _http_get_limited(
        url,
        allowed_hosts=CHART_ALLOWED_HOSTS,
        max_bytes=CHART_MAX_BYTES,
        timeout_s=timeout_s,
    )
    if not raw.strip():
        raise ChartError(f"CDN 返回空谱面：{mid}_{diff}")
    _atomic_write_bytes(cache_file, raw)
    return raw.decode("utf-8", errors="replace"), cache_file


def refresh_song_index(
    *,
    cache_dir: str | Path = "data/charts",
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """从 HolodoriDB 公开 master 数据仓库构建本地曲目索引（``song_index.json``），供离线按曲名查 ``music_id``。"""
    base_chs = "https://raw.githubusercontent.com/HolodoriDB/holodori-db-chs-diff/main"
    base_eng = "https://raw.githubusercontent.com/HolodoriDB/holodori-db-eng-diff/main"
    base_jpn = "https://raw.githubusercontent.com/HolodoriDB/holodori-db-jpn-diff/main"

    def _get_json(url: str) -> Any:
        raw = _http_get_limited(
            url,
            allowed_hosts=SONG_INDEX_ALLOWED_HOSTS,
            max_bytes=SONG_INDEX_MAX_BYTES,
            timeout_s=timeout_s,
        )
        return json.loads(raw.decode("utf-8"))

    music_list = _get_json(f"{base_chs}/Music.json")
    lang_chs = {x["id"]: x.get("data", {}).get("text", "") for x in _get_json(f"{base_chs}/LangMusic_Chs.json")}
    lang_eng = {x["id"]: x.get("data", {}).get("text", "") for x in _get_json(f"{base_eng}/LangMusic_Eng.json")}
    lang_jpn = {x["id"]: x.get("data", {}).get("text", "") for x in _get_json(f"{base_jpn}/LangMusic_Jpn.json")}
    diffs = _get_json(f"{base_chs}/MusicDifficulty.json")
    diff_charts = _get_json(f"{base_chs}/MusicDifficultyChart.json")

    fc_map = {
        (x["music_id"], int(x["difficulty_type"])): int(x.get("data", {}).get("fullComboNoteCount", 0))
        for x in diff_charts
    }
    diff_by_mid: dict[str, dict[str, Any]] = {}
    for x in diffs:
        mid = str(x["music_id"])
        dtype = int(x["difficulty_type"])
        dname = _DIFF_TYPE_TO_NAME.get(dtype)
        if not dname:
            continue
        ddata = x.get("data", {})
        diff_by_mid.setdefault(mid, {})[dname] = {
            "level": int(ddata.get("difficultyLevel", 0)),
            "fc_count": fc_map.get((mid, dtype), 0),
            "chart_asset_id": str(ddata.get("chartAssetId", f"chart_{mid}_{dname}")),
        }

    songs: dict[str, Any] = {}
    for m in music_list:
        mid = str(m["id"])
        tid = str(m.get("data", {}).get("titleLangId", ""))
        songs[mid] = {
            "music_id": mid,
            "titles": {
                "eng": lang_eng.get(tid, ""),
                "chs": lang_chs.get(tid, ""),
                "jpn": lang_jpn.get(tid, ""),
            },
            "difficulties": diff_by_mid.get(mid, {}),
        }

    payload = {"version": 1, "count": len(songs), "songs": songs}
    idx_file = _safe_cache_path(cache_dir, "song_index.json")
    _atomic_write_bytes(idx_file, json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"))
    return payload


def load_song_index(
    *,
    cache_dir: str | Path = "data/charts",
    auto_fetch: bool = False,
) -> dict[str, Any]:
    idx_file = _safe_cache_path(cache_dir, "song_index.json")
    if idx_file.exists():
        try:
            data = json.loads(idx_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("songs"), dict):
                return data
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("读取 song_index.json 失败：%s", exc)
    if auto_fetch:
        return refresh_song_index(cache_dir=cache_dir)
    return {"version": 1, "count": 0, "songs": {}}


_CACHED_SUS_RE = re.compile(r"^m\d{4,}_(easy|normal|hard|expert)\.sus$")


def cached_chart_stats(cache_dir: str | Path = "data/charts") -> tuple[int, int]:
    """统计本地谱面缓存目录中的有效 ``.sus`` 谱面份数与总字节数。"""
    root = Path(cache_dir)
    if not root.is_dir():
        return 0, 0
    count = 0
    total_bytes = 0
    try:
        with os.scandir(root) as it:
            for entry in it:
                if not entry.is_file():
                    continue
                if not _CACHED_SUS_RE.fullmatch(entry.name):
                    continue
                try:
                    sz = entry.stat().st_size
                except OSError:
                    continue
                if sz > 0:
                    count += 1
                    total_bytes += sz
    except OSError:
        return 0, 0
    return count, total_bytes


def cached_chart_count(cache_dir: str | Path = "data/charts") -> int:
    """快速统计本地已缓存的有效 ``.sus`` 谱面份数。"""
    return cached_chart_stats(cache_dir)[0]


def sync_all_charts(
    cache_dir: str | Path = "data/charts",
    *,
    difficulties: tuple[str, ...] | list[str] = ("easy", "normal", "hard", "expert"),
    refresh_index: bool = True,
    force: bool = False,
    max_workers: int = 6,
    progress_cb: Callable[[int, int, dict[str, int]], None] | None = None,
    stop: threading.Event | None = None,
    timeout_s: float = 12.0,
) -> dict[str, int]:
    """一键增量同步/预下载公开谱面库到本地缓存。

    - 按需先调用 :func:`refresh_song_index` 刷新曲目索引；
    - 非 ``force`` 时增量跳过本地已存在的非空 ``.sus`` 文件；
    - 通过礼貌线程池并发复用白名单 :func:`fetch_holodori_sus` 原子写缓存；
    - 支持 ``stop: threading.Event`` 随时安全取消与 ``progress_cb(done, total, stats)`` 进度回调。
    """
    target_diffs: list[str] = []
    for d in difficulties:
        dn = str(d or "").strip().lower()
        if dn in VALID_DIFFICULTIES and dn not in target_diffs:
            target_diffs.append(dn)
    if not target_diffs:
        raise ChartError(f"未指定有效难度（支持 {sorted(VALID_DIFFICULTIES)}）")

    workers = max(1, min(16, int(max_workers or 6)))
    stats: dict[str, int] = {
        "songs": 0,
        "total": 0,
        "downloaded": 0,
        "skipped": 0,
        "missing": 0,
        "failed": 0,
        "cancelled": 0,
    }
    if stop is not None and stop.is_set():
        return stats

    if refresh_index:
        idx = refresh_song_index(cache_dir=cache_dir)
    else:
        idx = load_song_index(cache_dir=cache_dir, auto_fetch=True)

    songs = idx.get("songs", {}) if isinstance(idx, dict) else {}
    stats["songs"] = len(songs)

    tasks: list[tuple[str, str]] = []
    for mid, info in sorted(songs.items()):
        mid_norm = str(mid or "").strip().lower()
        if not _MUSIC_ID_RE.fullmatch(mid_norm):
            continue
        song_diffs = (info or {}).get("difficulties") or {}
        for diff in target_diffs:
            if song_diffs and diff not in song_diffs:
                continue
            tasks.append((mid_norm, diff))

    total = len(tasks)
    stats["total"] = total
    if total == 0:
        if progress_cb is not None:
            progress_cb(0, 0, dict(stats))
        return stats

    pending: list[tuple[str, str]] = []
    for mid, diff in tasks:
        if stop is not None and stop.is_set():
            stats["cancelled"] += total - (stats["skipped"] + len(pending))
            if progress_cb is not None:
                progress_cb(stats["skipped"], total, dict(stats))
            return stats
        cache_file = _safe_cache_path(cache_dir, f"{mid}_{diff}.sus")
        if not force and cache_file.exists():
            try:
                if cache_file.stat().st_size > 0:
                    stats["skipped"] += 1
                    continue
            except OSError:
                pass
        pending.append((mid, diff))

    done = stats["skipped"]
    if progress_cb is not None:
        progress_cb(done, total, dict(stats))

    if not pending:
        return stats

    def _fetch_one(mid: str, diff: str) -> str:
        if stop is not None and stop.is_set():
            return "cancelled"
        try:
            fetch_holodori_sus(
                mid,
                diff,
                cache_dir=cache_dir,
                force_refresh=force,
                timeout_s=timeout_s,
            )
            return "downloaded"
        except ChartError as exc:
            msg = str(exc)
            if "HTTP 404" in msg or "HTTP 403" in msg or "空谱面" in msg:
                logger.debug("远端无谱面 %s_%s：%s", mid, diff, exc)
                return "missing"
            logger.warning("下载谱面 %s_%s 失败：%s", mid, diff, exc)
            return "failed"
        except OSError as exc:
            logger.warning("写入谱面缓存 %s_%s 失败：%s", mid, diff, exc)
            return "failed"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_fetch_one, mid, diff) for mid, diff in pending]
        cancelled_remaining = False
        for fut in as_completed(futs):
            if stop is not None and stop.is_set() and not cancelled_remaining:
                cancelled_remaining = True
                for other in futs:
                    if not other.done():
                        other.cancel()
            if fut.cancelled():
                stats["cancelled"] += 1
                continue
            try:
                res = fut.result()
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("谱面同步线程异常：%s", exc)
                res = "failed"
            if res in stats:
                stats[res] += 1
            else:
                stats["failed"] += 1
            if res != "cancelled":
                done += 1
            if progress_cb is not None:
                progress_cb(done, total, dict(stats))

    return stats


_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_PLACEHOLDER_TITLES = frozenset({"未知曲目", "unknown", "none", "null", "n/a", "untitled"})
_OCR_CONFUSABLE_TRANS = str.maketrans(
    {
        "ω": "w",
        "ϖ": "w",
        "ώ": "w",
        "α": "a",
        "β": "b",
        "ε": "e",
        "η": "n",
        "ι": "i",
        "κ": "k",
        "μ": "u",
        "ν": "v",
        "ο": "o",
        "ρ": "p",
        "τ": "t",
        "υ": "u",
        "χ": "x",
        "\u02bc": "",
        "\u02bb": "",
        "\u02b9": "",
    }
)


def _normalize_song_title(text: str) -> str:
    """将曲名做 NFKC 全半角/希腊形近字归一、小写化并剥离空白与标点，用于抗 OCR 噪声匹配。"""
    # 注：ϖ (U+03D6) 经 NFKC 会分解为 π，须在 NFKC 前先归一为 w
    raw = str(text or "").replace("\u03d6", "w")
    norm = unicodedata.normalize("NFKC", raw).strip().lower().translate(_OCR_CONFUSABLE_TRANS)
    return re.sub(r"[\s\W_]+", "", norm)


def _has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text))


def _best_window_similarity(needle: str, haystack: str) -> float:
    """在较长标题中滑动查找与截断 OCR 片段最接近的子串相似度。"""
    n = len(needle)
    h = len(haystack)
    if n < 8 or h <= n:
        return 0.0
    sm_full = difflib.SequenceMatcher(None, needle, haystack)
    longest = sm_full.find_longest_match(0, n, 0, h)
    if longest.size < max(4, int(n * 0.45)):
        return 0.0
    start = max(0, longest.b - longest.a - 2)
    best = 0.0
    for off in range(max(0, start - 2), min(h - n + 1, start + 4)):
        win = haystack[off : off + n]
        r = difflib.SequenceMatcher(None, needle, win).ratio()
        if r > best:
            best = r
    return best


_NOTE_ICON_OCR_CHARS = frozenset("门月日几凡∏П♪♫♬♩🎵🎶")
_SINGLE_CHAR_SPACE_PREFIX_RE = re.compile(r"^[^\s]\s+(.+)$")
_INTERNAL_MUSIC_ID_MIN = 9000


def _is_internal_music_id(music_id: str) -> bool:
    """判定是否为内部测试/新手教程号段（如 ``m9999``，数值 >= 9000）。"""
    mid = str(music_id or "").strip().lower()
    return mid.startswith("m") and mid[1:].isdigit() and int(mid[1:]) >= _INTERNAL_MUSIC_ID_MIN


def _song_query_variants(raw: str) -> list[str]:
    """生成曲名候选变体（原串 + 剥离单字符空格前缀 + 剥离无空格粘连音符图标误识前缀）。"""
    variants: list[str] = [raw]
    m_sp = _SINGLE_CHAR_SPACE_PREFIX_RE.match(raw)
    if m_sp:
        rest = m_sp.group(1).strip()
        if rest and rest not in variants:
            variants.append(rest)
    if len(raw) >= 3 and raw[0] in _NOTE_ICON_OCR_CHARS and raw[1].isascii() and raw[1].isalnum():
        rest = raw[1:].strip()
        if rest and rest not in variants:
            variants.append(rest)
    return variants


def resolve_song(
    song_name: str,
    difficulty: str | None = None,
    *,
    level: int | None = None,
    cache_dir: str | Path = "data/charts",
    auto_fetch: bool = True,
) -> tuple[str, dict[str, Any]] | None:
    """面向游戏内 OCR 曲名的高置信度唯一曲目解析器。

    特性：
    - 忽略大小写、全半角、空格、标点，支持中/英/日别名、音符图标噪点前缀（含空格及无空格粘连，如
      ``门Homenobi`` / ``门You & alzu``）及 OCR 偶发粘连/错字/走马灯截断；
    - 若指定 ``difficulty``，验证该曲目确有该难度谱面；若指定 ``level``，辅助消歧与过滤错级模糊匹配；
    - 同名正式曲优先于内部测试/教程号段（``music_id >= 9000``，如 ``m9999``），同时保留显式 ``m9999`` ID 解析；
    - **宁缺毋滥红线**：低置信度或存在多个相近候选时返回 ``None``（调用方回退纯视觉），绝不误匹配错歌。
    """
    raw = str(song_name or "").strip()
    if not raw or raw.lower() in _PLACEHOLDER_TITLES:
        return None

    diff_norm: str | None = None
    if difficulty is not None:
        diff_norm = str(difficulty).strip().lower()
        if diff_norm not in VALID_DIFFICULTIES:
            return None

    target_level: int | None = int(level) if (level is not None and int(level) > 0) else None

    # 直接 music_id（如 m0369 / m9999）
    if _MUSIC_ID_RE.fullmatch(raw.lower()):
        mid = raw.lower()
        idx = load_song_index(cache_dir=cache_dir, auto_fetch=False)
        info = idx.get("songs", {}).get(mid)
        if info is None and auto_fetch:
            try:
                idx = load_song_index(cache_dir=cache_dir, auto_fetch=True)
                info = idx.get("songs", {}).get(mid)
            except ChartError:
                info = None
        if info is None:
            info = {"music_id": mid, "titles": {}, "difficulties": {}}
        diffs = info.get("difficulties") or {}
        if diff_norm and diffs and diff_norm not in diffs:
            return None
        return mid, info

    qn_variants: list[str] = []
    for v in _song_query_variants(raw):
        vn = _normalize_song_title(v)
        if not vn or vn in qn_variants:
            continue
        # 支持 1 字日/中文官方曲名（如 'ぽ' / '唱'）的严格精确匹配，严禁单字母或音符误识字放行
        if len(vn) >= 2 or (len(vn) == 1 and _has_cjk(vn) and vn not in _NOTE_ICON_OCR_CHARS):
            qn_variants.append(vn)
    if not qn_variants:
        return None

    try:
        idx = load_song_index(cache_dir=cache_dir, auto_fetch=auto_fetch)
    except ChartError as exc:
        logger.warning("加载曲目索引失败（将回退纯视觉）：%s", exc)
        return None

    songs: dict[str, Any] = idx.get("songs", {})
    if not songs:
        return None

    candidates: list[tuple[float, bool, str, dict[str, Any]]] = []

    for mid, info in songs.items():
        if not isinstance(info, dict):
            continue
        diffs = info.get("difficulties") or {}
        if diff_norm and diffs and diff_norm not in diffs:
            continue

        song_level: int | None = None
        if diff_norm and isinstance(diffs.get(diff_norm), dict):
            raw_lv = diffs[diff_norm].get("level")
            if isinstance(raw_lv, int) and raw_lv > 0:
                song_level = raw_lv
        level_matched = target_level is not None and song_level is not None and song_level == target_level
        level_mismatched = target_level is not None and song_level is not None and song_level != target_level

        titles = info.get("titles") or {}
        best_song_score = 0.0
        for qn in qn_variants:
            q_cjk = _has_cjk(qn)
            for t in titles.values():
                tn = _normalize_song_title(str(t or ""))
                if not tn:
                    continue
                sc = 0.0
                if qn == tn:
                    sc = 1.00
                elif len(qn) < 2:
                    # 单字曲名仅允许严格精确相等，绝不走子串或模糊匹配
                    continue
                elif qn in tn:
                    cov = len(qn) / len(tn)
                    if (q_cjk and (len(qn) >= 3 or (len(qn) >= 2 and cov >= 0.50))) or (
                        not q_cjk and (len(qn) >= 6 or (len(qn) >= 4 and cov >= 0.55))
                    ):
                        sc = 0.86 + 0.12 * cov
                elif tn in qn:
                    t_cjk = _has_cjk(tn)
                    cov = len(tn) / len(qn)
                    if (t_cjk and (len(tn) >= 3 or (len(tn) >= 2 and cov >= 0.50))) or (
                        not t_cjk and (len(tn) >= 5 or (len(tn) >= 4 and cov >= 0.55))
                    ):
                        sc = 0.85 + 0.12 * cov
                elif len(qn) >= 4 and len(tn) >= 4:
                    len_ratio = min(len(qn), len(tn)) / max(len(qn), len(tn))
                    if len_ratio >= 0.72:
                        sim = difflib.SequenceMatcher(None, qn, tn).ratio()
                        if sim >= 0.84:
                            # 将 [0.84, 1.00] 线性映射至 [0.82, 0.96]，避免 7 字单字误识（如 l/I）落入死区
                            sc = 0.82 + 0.14 * ((sim - 0.84) / 0.16)
                    if sc == 0.0 and len(qn) >= 8 and len(tn) > len(qn):
                        win_sim = _best_window_similarity(qn, tn)
                        if win_sim >= 0.88:
                            sc = win_sim * 0.88
                if sc > best_song_score:
                    best_song_score = sc

        if level_mismatched and best_song_score < 0.999:
            best_song_score -= 0.08
        if best_song_score >= 0.82:
            candidates.append((best_song_score, level_matched, mid, info))

    if not candidates:
        return None

    # 非精确 ID 查询中若存在正式曲目（music_id < 9000），自动过滤内部测试/新手教程号段（如 m9999）
    official_candidates = [c for c in candidates if not _is_internal_music_id(c[2])]
    if official_candidates:
        candidates = official_candidates

    # 若指定了目标等级且多候选中存在等级一致者，优先在同等级候选中消歧
    if target_level is not None and len(candidates) >= 2:
        lv_hits = [c for c in candidates if c[1]]
        if lv_hits:
            candidates = lv_hits

    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    top_score, _, top_mid, top_info = candidates[0]
    if len(candidates) >= 2:
        sec_score, _, sec_mid, _ = candidates[1]
        if (top_score >= 0.999 and sec_score >= 0.999) or (
            top_score < 0.999 and (top_score - sec_score) < 0.05
        ):
            logger.warning(
                "曲名 %r 存在多个相近候选（%s=%.3f vs %s=%.3f），放弃看谱以防错谱",
                song_name,
                top_mid,
                top_score,
                sec_mid,
                sec_score,
            )
            return None
    return top_mid, top_info


def resolve_song_query(
    query: str,
    *,
    cache_dir: str | Path = "data/charts",
    auto_fetch: bool = True,
) -> tuple[str, dict[str, Any]]:
    """根据 ``music_id``（如 ``m0369``）或曲名关键字（如 ``KaienSpectacle`` / ``BIBBIDIBA`` / ``怪宴``）解析曲目。"""
    q = str(query or "").strip()
    if not q:
        raise ChartError("曲目查询关键字不能为空")
    hit = resolve_song(q, cache_dir=cache_dir, auto_fetch=auto_fetch)
    if hit is not None:
        return hit

    idx = load_song_index(cache_dir=cache_dir, auto_fetch=auto_fetch)
    songs: dict[str, Any] = idx.get("songs", {})
    ql = q.lower()
    q_compact = _normalize_song_title(q)
    best: tuple[int, str, dict[str, Any]] | None = None
    for mid, info in songs.items():
        titles = info.get("titles", {})
        for t in titles.values():
            tl = str(t or "").strip().lower()
            if not tl:
                continue
            tc = _normalize_song_title(tl)
            score = 0
            if tl == ql or tc == q_compact:
                score = 100
            elif tl.startswith(ql) or (q_compact and tc.startswith(q_compact)):
                score = 80
            elif ql in tl or (q_compact and q_compact in tc):
                score = 60
            if score > 0 and (best is None or score > best[0]):
                best = (score, mid, info)
    if best is None:
        raise ChartError(f"未在曲目索引中找到匹配曲目：{query!r}")
    return best[1], best[2]


# ------------------------------------------------------------ Holodori SUS 解析器


def _char_to_int(ch: str) -> int:
    o = ord(ch)
    if 48 <= o <= 57:
        return o - 48
    if 97 <= o <= 122:
        return o - 87
    if 65 <= o <= 90:
        return o - 29
    return 0


def _parse_holodori_cells(data: str) -> tuple[list[tuple[int, int, int]], int]:
    """解析带 ``0xNN`` 压缩空位（RLE）的音符行，返回 ``([(pos, kind, width), ...], total_slots)``。"""
    parsed: list[tuple[int, int, int]] = []
    i = 0
    pos = 0
    n = len(data)
    while i < n:
        if i + 4 <= n and data[i] == "0" and data[i + 1] == "x":
            pos += _char_to_int(data[i + 2]) * 62 + _char_to_int(data[i + 3])
            i += 4
        elif i + 2 <= n:
            if data[i] != "0" or data[i + 1] != "0":
                parsed.append((pos, _char_to_int(data[i]), _char_to_int(data[i + 1])))
            pos += 1
            i += 2
        else:
            break
    return parsed, pos


def _parse_meta_cells(data: str) -> list[tuple[int, str, int]]:
    total = len(data) // 2
    out: list[tuple[int, str, int]] = []
    for pos in range(total):
        cell = data[pos * 2 : pos * 2 + 2]
        if cell != "00":
            out.append((pos, cell, total))
    return out


def _invalid_lane(lane: int, width: int, max_lanes: int = NUM_SUB_LANES) -> bool:
    return lane < 0 or lane > max_lanes or width <= 0 or width > max_lanes or lane + width > max_lanes


def _normalize_sublane(val: int, raw_sub_lanes: int) -> int | float:
    """将原始子轨坐标/宽度归一化到标准 12 子轨坐标系（整除保 ``int``，奇数半子轨保留 ``float``）。"""
    if raw_sub_lanes == NUM_SUB_LANES:
        return int(val)
    num = val * NUM_SUB_LANES
    if num % raw_sub_lanes == 0:
        return num // raw_sub_lanes
    return num / raw_sub_lanes


@dataclass(frozen=True)
class BpmPoint:
    beat: float
    bpm: float
    time_s: float


@dataclass(frozen=True)
class SpeedPoint:
    beat: float
    multiplier: float
    time_s: float


@dataclass(frozen=True)
class TapNote:
    beat: float
    time_s: float
    lane: float      # 0.0..12.0（标准 12 子轨坐标；v4 奇数半子轨保留 .5）
    width: float     # 0.5..12.0
    is_flick: bool = False
    is_critical: bool = False
    is_damage: bool = False

    @property
    def right(self) -> float:
        return self.lane + self.width

    @property
    def center(self) -> float:
        return self.lane + 0.5 * self.width

    def covered_keys(self) -> tuple[int, ...]:
        return keys_for_span(float(self.lane), float(self.right))


@dataclass(frozen=True)
class SlidePoint:
    beat: float
    time_s: float
    lane: float      # 0.0..12.0（标准 12 子轨坐标；v4 奇数半子轨保留 .5）
    width: float     # 0.5..12.0
    kind: str        # "start" | "relay_active" | "relay_inactive" | "bezier" | "end" | "flick_end"
    ease: str = "linear"  # "linear" | "in" | "out"
    is_critical: bool = False
    ignored_geometry: bool = False  # ch1 v==3 自动插值忽略中继：计入连击与总物量，但不作为几何锚点

    @property
    def right(self) -> float:
        return self.lane + self.width


@dataclass
class SlideNote:
    channel: int
    is_critical: bool
    points: list[SlidePoint]

    @property
    def start(self) -> SlidePoint:
        return self.points[0]

    @property
    def end(self) -> SlidePoint:
        return self.points[-1]

    @property
    def has_flick_end(self) -> bool:
        return self.points[-1].kind == "flick_end"

    @property
    def start_time_s(self) -> float:
        return self.points[0].time_s

    @property
    def end_time_s(self) -> float:
        return self.points[-1].time_s

    def span_at_beat(self, beat: float) -> tuple[float, float]:
        """计算指定拍位下长条覆盖的 12 子轨区间 ``(left, right)``（支持线性、缓入/缓出与二次贝塞尔）。"""
        pts = self.points
        if not pts:
            return (0.0, 2.0)
        if beat <= pts[0].beat:
            return (float(pts[0].lane), float(pts[0].right))
        if beat >= pts[-1].beat:
            return (float(pts[-1].lane), float(pts[-1].right))

        # 将非 bezier 且非 ignored_geometry（ch1 v==3 自动插值中继）的真实锚点分段；
        # 若相邻锚点间存在 bezier 控制点则按二次/高阶贝塞尔插值
        anchors = [i for i, p in enumerate(pts) if p.kind != "bezier" and not p.ignored_geometry]
        if len(anchors) < 2:
            return (float(pts[0].lane), float(pts[0].right))

        for seg_idx in range(len(anchors) - 1):
            i0 = anchors[seg_idx]
            i1 = anchors[seg_idx + 1]
            p0 = pts[i0]
            p1 = pts[i1]
            if beat <= p1.beat + 1e-9:
                db = p1.beat - p0.beat
                if db <= 1e-9:
                    return (float(p1.lane), float(p1.right))
                u = max(0.0, min(1.0, (beat - p0.beat) / db))
                bez_pts = [pts[k] for k in range(i0 + 1, i1) if pts[k].kind == "bezier"]
                if bez_pts:
                    ctrl_l = [float(p0.lane)] + [float(b.lane) for b in bez_pts] + [float(p1.lane)]
                    ctrl_r = [float(p0.right)] + [float(b.right) for b in bez_pts] + [float(p1.right)]
                    return (_de_casteljau(ctrl_l, u), _de_casteljau(ctrl_r, u))
                if p0.ease == "in":
                    t_e = u * u
                elif p0.ease == "out":
                    t_e = 1.0 - (1.0 - u) * (1.0 - u)
                else:
                    t_e = u
                left = p0.lane + (p1.lane - p0.lane) * t_e
                right = p0.right + (p1.right - p0.right) * t_e
                return (left, right)
        return (float(pts[-1].lane), float(pts[-1].right))


def _de_casteljau(ctrl: list[float], u: float) -> float:
    vals = list(ctrl)
    for _ in range(len(vals) - 1):
        vals = [vals[i] * (1.0 - u) + vals[i + 1] * u for i in range(len(vals) - 1)]
    return vals[0]


def keys_for_span(left12: float, right12: float, eps: float = 1e-6) -> tuple[int, ...]:
    """将 12 子轨区间 ``[left12, right12)`` 映射到重叠的 PC 6 键索引集合 ``0..5``。"""
    out: list[int] = []
    for k in range(NUM_PC_KEYS):
        kl = float(2 * k)
        kr = float(2 * (k + 1))
        if min(right12, kr) - max(left12, kl) > eps:
            out.append(k)
    if not out:
        mid = 0.5 * (left12 + right12)
        out.append(max(0, min(NUM_PC_KEYS - 1, int(mid // 2.0))))
    return tuple(out)


def key_overlap(left12: float, right12: float, key: int) -> float:
    return max(0.0, min(right12, float(2 * (key + 1))) - max(left12, float(2 * key)))


def core_keys_for_span(left12: float, right12: float, eps: float = 1e-6) -> tuple[int, ...]:
    """返回区间 ``[left12, right12)`` 的核心覆盖键（完整重叠 ``>= 2.0`` 或键中心严格落在区间内距边界 ``>= 0.5``）。"""
    return tuple(
        k
        for k in keys_for_span(left12, right12, eps=eps)
        if key_overlap(left12, right12, k) >= 2.0 - eps
        or (left12 + 0.5 - eps <= float(2 * k + 1) <= right12 - 0.5 + eps)
    )


def _slide_step_teleports(slide: SlideNote, max_dt_s: float = 0.012) -> list[tuple[float, float]]:
    """识别阶梯瞬移滑键段：相邻非忽略几何锚点 ``0 < dt <= max_dt_s`` 且起止区间互不重叠。"""
    geom = [p for p in slide.points if p.kind != "bezier" and not p.ignored_geometry]
    out: list[tuple[float, float]] = []
    for i in range(len(geom) - 1):
        p0, p1 = geom[i], geom[i + 1]
        dt = p1.time_s - p0.time_s
        if 0.0 < dt <= max_dt_s and (
            float(p0.right) <= float(p1.lane) + 1e-6 or float(p1.right) <= float(p0.lane) + 1e-6
        ):
            out.append((p0.time_s, p1.time_s))
    return out


@dataclass
class Chart:
    music_id: str
    difficulty: str
    score_level: int
    measure_count: int
    wave_offset_s: float
    base_bpm: float
    bpms: list[BpmPoint]
    speeds: list[SpeedPoint]
    taps: list[TapNote]
    slides: list[SlideNote]
    headers: dict[str, str] = field(default_factory=dict)
    header_fc_count: int = 0
    computed_continue_count: int = 0
    sus_version: int = 1

    def beat_to_time(self, beat: float) -> float:
        keys = [b.beat for b in self.bpms]
        idx = max(0, bisect.bisect_right(keys, beat + 1e-9) - 1)
        seg = self.bpms[idx]
        return seg.time_s + (beat - seg.beat) * 60.0 / seg.bpm

    def time_to_beat(self, time_s: float) -> float:
        times = [b.time_s for b in self.bpms]
        idx = max(0, bisect.bisect_right(times, time_s + 1e-9) - 1)
        seg = self.bpms[idx]
        return seg.beat + (time_s - seg.time_s) * seg.bpm / 60.0

    @property
    def normal_count(self) -> int:
        return sum(1 for t in self.taps if not t.is_flick and not t.is_damage)

    @property
    def flick_count(self) -> int:
        return sum(1 for t in self.taps if t.is_flick and not t.is_damage)

    @property
    def long_start_count(self) -> int:
        return len(self.slides)

    @property
    def long_end_count(self) -> int:
        return sum(1 for s in self.slides if not s.has_flick_end)

    @property
    def long_flick_end_count(self) -> int:
        return sum(1 for s in self.slides if s.has_flick_end)

    @property
    def long_relay_count(self) -> int:
        return sum(1 for s in self.slides for p in s.points if p.kind == "relay_active")

    @property
    def computed_note_count(self) -> int:
        return (
            self.normal_count
            + self.flick_count
            + self.long_start_count
            + self.long_end_count
            + self.long_flick_end_count
            + self.long_relay_count
            + self.computed_continue_count
        )

    @property
    def total_note_count(self) -> int:
        return self.header_fc_count if self.header_fc_count > 0 else self.computed_note_count

    @property
    def duration_s(self) -> float:
        ts = [t.time_s for t in self.taps] + [s.end_time_s for s in self.slides]
        return max(ts) if ts else 0.0

    def onset_notes(self) -> list[tuple[float, float, float, str]]:
        """返回按到达时刻排序的所有起手音符 ``(time_s, lane12, width12, kind)``，供视觉对拍使用。"""
        out: list[tuple[float, float, float, str]] = []
        for t in self.taps:
            if t.is_damage:
                continue
            out.append((t.time_s, t.lane, t.width, "flick" if t.is_flick else "tap"))
        for s in self.slides:
            st = s.start
            out.append((st.time_s, st.lane, st.width, "hold_start"))
        out.sort(key=lambda x: (x[0], x[1]))
        return out


@dataclass
class _RawNote:
    nid: int
    ntype: int
    crit: int
    line: int           # 0=none, 1=linear, 2=in, 3=out
    lane: int
    width: int
    channel: int        # -1 for tap/flick
    measure: int
    prog: Fraction
    lc: bool = True
    owner: tuple[bool, int] | None = None
    # 合并源计数：对齐 Holodori SusConverter 的 _Src
    src_def: int = 0
    src_crit: int = 0
    src_dir: int = 0
    src_flick: int = 0
    ignored_geom: bool = False
    removed: bool = False


def parse_holodori_sus(
    sus_text: str,
    *,
    music_id: str = "",
    difficulty: str = "",
) -> Chart:
    """将 Holodori 原生 ``.sus`` 谱面文本解析为结构化 :class:`Chart`。"""
    raw_lines = [ln.strip() for ln in sus_text.splitlines() if ln.strip()]
    headers: dict[str, str] = {}
    bar_lengths: dict[int, float] = {}
    bpm_defs: dict[str, float] = {}
    nms_defs: dict[str, float] = {}
    bpm_events_raw: list[tuple[int, int, int, str]] = []
    nms_events_raw: list[tuple[int, int, int, str]] = []
    measure_count = 0
    wave_offset = 0.0
    base_bpm = 120.0
    sus_version = 1

    # Phase 1: headers, measure lengths, BPM/NMS defs & events
    for ln in raw_lines:
        if ln.startswith("#VISION_SUS_FORMAT_VERSION"):
            parts = ln.split()
            if len(parts) >= 2:
                ver_str = parts[1].strip().strip('"')
                headers["VISION_SUS_FORMAT_VERSION"] = ver_str
                try:
                    sus_version = int(ver_str.split(".")[0])
                except ValueError:
                    pass
            continue
        if ln.startswith("#") and ":" not in ln:
            parts = ln[1:].split(None, 1)
            if len(parts) == 2:
                headers[parts[0].upper()] = parts[1].strip().strip('"')
        m = _MEASURE_LEN_RE.match(ln)
        if m:
            mm = int(m.group(1))
            val = float(m.group(2))
            if val > 0 and mm not in bar_lengths:
                bar_lengths[mm] = val
            continue
        m = _MEASURE_COUNT_RE.match(ln)
        if m:
            measure_count = int(m.group(1))
            continue
        m = _WAVEOFFSET_RE.match(ln)
        if m:
            try:
                wave_offset = float(m.group(1))
            except ValueError:
                pass
            continue
        m = _BASEBPM_RE.match(ln)
        if m:
            try:
                base_bpm = float(m.group(1))
            except ValueError:
                pass
            continue
        m = _BPM_DEF_RE.match(ln)
        if m:
            try:
                bpm_defs[m.group(1)] = float(m.group(2))
            except ValueError:
                pass
            continue
        m = _NMS_DEF_RE.match(ln)
        if m:
            try:
                nms_defs[m.group(1)] = float(m.group(2))
            except ValueError:
                pass
            continue
        m = _NOTE_RE.match(ln)
        if m and m.group(2) == "0":
            mm = int(m.group(1))
            lch = m.group(3)
            cells = m.group(4)
            if lch == "8":
                for pos, cell, tot in _parse_meta_cells(cells):
                    bpm_events_raw.append((mm, pos, tot, cell))
            elif lch == "A":
                for pos, cell, tot in _parse_meta_cells(cells):
                    nms_events_raw.append((mm, pos, tot, cell))

    raw_sub_lanes = NUM_SUB_LANES_V4 if sus_version >= 4 else NUM_SUB_LANES

    # Phase 2: Parse all tap/flick/long note lines
    notes_by_m: dict[int, list[_RawNote]] = {}
    longs_by_m: dict[int, list[_RawNote]] = {}
    long_attrs: dict[tuple[int, Fraction, int, int, int, int], tuple[int, bool, int]] = {}
    next_id = 1
    pending_owner: tuple[bool, int] | None = None
    last_measure = measure_count

    def _add_tap_or_flick(
        base: int,
        mm: int,
        lane: int,
        data: str,
        owner: tuple[bool, int] | None,
    ) -> None:
        nonlocal next_id
        cells, total = _parse_holodori_cells(data)
        if total <= 0:
            return
        lst = notes_by_m.setdefault(mm, [])
        for pos, v, w in cells:
            if _invalid_lane(lane, w, max_lanes=raw_sub_lanes):
                continue
            prog = Fraction(pos, total)
            nt: int | None = None
            crit = 0
            line = 0
            s_def = s_crit = s_dir = s_flick = 0
            if base == _NT_NORMAL:
                if v == 1:
                    nt, s_def = _NT_NORMAL, 1
                elif v == 2:
                    nt, crit, s_crit = _NT_NORMAL, 1, 1
                elif v == 3:
                    nt = _NT_RELAY_ACTIVE
                elif v == 8:
                    nt = _NT_DAMAGE
                else:
                    continue
            else:  # base == _NT_FLICK (channel 5)
                if v == 1:
                    nt, s_dir, s_flick = _NT_FLICK, 1, 1
                elif v == 2:
                    nt, line, s_dir = _NT_RELAY_DEACTIVE, 2, 1
                elif v == 6:
                    nt, line, s_dir = _NT_RELAY_DEACTIVE, 3, 1
                else:
                    continue

            # 同坐标 tap / flick / critical 合并
            merged_idx = -1
            for idx in range(len(lst) - 1, -1, -1):
                ex = lst[idx]
                if ex.channel == -1 and ex.prog == prog and ex.lane == lane and ex.width == w:
                    if owner is not None and ex.owner == owner:
                        merged_idx = idx
                        break
                    if owner is None and ex.owner is None:
                        merged_idx = idx
                        break
            if merged_idx >= 0:
                ex = lst[merged_idx]
                ex.src_def += s_def
                ex.src_crit += s_crit
                ex.src_dir += s_dir
                ex.src_flick += s_flick
                if crit:
                    ex.crit = 1
                if line and ex.line == 0:
                    ex.line = line
                if nt == _NT_FLICK or ex.src_flick > 0:
                    ex.ntype = _NT_FLICK
                elif nt == _NT_RELAY_ACTIVE and ex.ntype == _NT_NORMAL:
                    ex.ntype = _NT_RELAY_ACTIVE
                elif nt == _NT_NORMAL and ex.ntype == _NT_RELAY_DEACTIVE:
                    ex.ntype = _NT_NORMAL
                continue

            rn = _RawNote(
                nid=next_id,
                ntype=nt,
                crit=crit,
                line=line,
                lane=lane,
                width=w,
                channel=-1,
                measure=mm,
                prog=prog,
                lc=True,
                owner=owner,
                src_def=s_def,
                src_crit=s_crit,
                src_dir=s_dir,
                src_flick=s_flick,
            )
            next_id += 1
            lst.append(rn)

    long_type_map = {
        1: _NT_LONG_START,
        2: _NT_LONG_END,
        3: _NT_RELAY_ACTIVE,
        4: _NT_BEZIER,
        5: _NT_RELAY_DEACTIVE,
    }

    for ln in raw_lines:
        if ln.startswith("#VISION_NOTE_OWNER"):
            parts = ln.split()
            if len(parts) == 3 and parts[1] in ("L", "I"):
                try:
                    pending_owner = (parts[1] == "L", int(parts[2]))
                except ValueError:
                    pending_owner = None
            continue
        if ln.startswith("#VISION_LONG_NOTE_ATTRIBUTES"):
            parts = ln.split()
            if len(parts) == 10 and "/" in parts[3]:
                try:
                    ch = int(parts[1])
                    mm = int(parts[2])
                    num_s, den_s = parts[3].split("/", 1)
                    prog = Fraction(int(num_s), int(den_s))
                    lane = _char_to_int(parts[4]) - 2
                    width = _char_to_int(parts[5])
                    ltype = long_type_map.get(int(parts[6]))
                    crit = int(parts[7])
                    lc = int(parts[8]) == 1
                    lstyle = int(parts[9])
                    if ltype is not None and not _invalid_lane(lane, width, max_lanes=raw_sub_lanes):
                        key = (mm, prog, lane, width, ch, ltype)
                        long_attrs.setdefault(key, (crit, lc, lstyle))
                except (ValueError, ZeroDivisionError):
                    pass
            continue
        if _GHOST_RE.match(ln):
            pending_owner = None
            continue
        m = _NOTE_RE.match(ln)
        if m and m.group(2) in ("1", "5"):
            mm = int(m.group(1))
            last_measure = max(last_measure, mm)
            lane = _char_to_int(m.group(3)) - 2
            _add_tap_or_flick(_NT_NORMAL if m.group(2) == "1" else _NT_FLICK, mm, lane, m.group(4), pending_owner)
            pending_owner = None
            continue
        pending_owner = None
        m = _LONG_RE.match(ln)
        if m:
            mm = int(m.group(1))
            last_measure = max(last_measure, mm)
            lane = _char_to_int(m.group(3)) - 2
            ch = _char_to_int(m.group(4))
            cells, total = _parse_holodori_cells(m.group(5))
            if total <= 0:
                continue
            lst = longs_by_m.setdefault(mm, [])
            for pos, v, w in cells:
                ltype = long_type_map.get(v)
                if ltype is None or _invalid_lane(lane, w, max_lanes=raw_sub_lanes):
                    continue
                rn = _RawNote(
                    nid=next_id,
                    ntype=ltype,
                    crit=0,
                    line=1,
                    lane=lane,
                    width=w,
                    channel=ch,
                    measure=mm,
                    prog=Fraction(pos, total),
                    lc=True,
                )
                next_id += 1
                lst.append(rn)

    # Phase 3: Merge long points with coincident tap/flick/ease tokens
    for mm, long_list in longs_by_m.items():
        tap_list = notes_by_m.setdefault(mm, [])
        for lnote in long_list:
            # 找同坐标的 tap/flick 修饰符（优先匹配带 owner 的）
            match_s: _RawNote | None = None
            for cand in tap_list:
                if cand.removed or cand.channel != -1:
                    continue
                if cand.prog == lnote.prog and cand.lane == lnote.lane and cand.width == lnote.width:
                    if cand.owner is not None:
                        if cand.owner[0] and cand.owner[1] == lnote.channel:
                            match_s = cand
                            break
                        continue
                    match_s = cand
                    break
            if match_s is not None:
                if lnote.ntype == _NT_LONG_START:
                    if match_s.crit or match_s.src_crit > 0:
                        lnote.crit = 1
                    if match_s.line in (2, 3):
                        lnote.line = match_s.line
                    # 消耗一个 tap/ease 标记；若还有额外独立 flick/tap 则保留残余
                    if match_s.src_flick == 0:
                        match_s.removed = True
                    else:
                        match_s.src_def = max(0, match_s.src_def - 1)
                        match_s.src_crit = max(0, match_s.src_crit - 1)
                        if match_s.src_def == 0 and match_s.src_crit == 0 and match_s.src_flick == 0:
                            match_s.removed = True
                elif lnote.ntype == _NT_LONG_END:
                    if match_s.ntype == _NT_FLICK or match_s.src_flick > 0:
                        lnote.ntype = _NT_LONG_FLICK_END
                        if match_s.crit or match_s.src_crit > 0:
                            lnote.crit = 1
                        match_s.src_flick = max(0, match_s.src_flick - 1)
                        match_s.src_dir = max(0, match_s.src_dir - 1)
                        match_s.src_crit = max(0, match_s.src_crit - 1)
                        match_s.src_def = max(0, match_s.src_def - 1)
                        if match_s.src_def == 0 and match_s.src_crit == 0 and match_s.src_flick == 0:
                            match_s.removed = True
                    elif match_s.crit or match_s.src_crit > 0 or match_s.src_def > 0:
                        if match_s.crit or match_s.src_crit > 0:
                            lnote.crit = 1
                        match_s.removed = True
                    elif match_s.ntype == _NT_RELAY_DEACTIVE:
                        match_s.removed = True
                else:
                    # RELAY_ACTIVE / RELAY_DEACTIVE / BEZIER
                    if match_s.line in (2, 3):
                        lnote.line = match_s.line
                    if match_s.crit or match_s.src_crit > 0:
                        lnote.crit = 1
                    if match_s.ntype == _NT_RELAY_ACTIVE:
                        # SUS 规范：通道 1 同坐标 v==3 为自动插值忽略中继（Ignored Step），
                        # 保留连击/物量计数，但不作为几何路径锚点（避免 lane=0 占位坐标扭曲轨迹）
                        lnote.ntype = _NT_RELAY_ACTIVE
                        lnote.ignored_geom = True
                        match_s.removed = True
                    elif match_s.src_def == 0 and match_s.src_flick == 0:
                        # 纯缓动/纯金中继修饰符，无独立可打单键/滑键，合并消耗
                        match_s.removed = True
                    else:
                        # 叠在中继点上的真实可打 Tap/Flick（如 m0341/m0388/m0404/m0405/m0459/m0549），
                        # 仅借用其缓动/金键修饰，绝不可删除真实单键/滑键！
                        match_s.line = 0

            # 应用显式 #VISION_LONG_NOTE_ATTRIBUTES
            attr_type = _NT_LONG_END if lnote.ntype == _NT_LONG_FLICK_END else lnote.ntype
            attr = long_attrs.get((mm, lnote.prog, lnote.lane, lnote.width, lnote.channel, attr_type))
            if attr is not None:
                lnote.crit, lnote.lc, lnote.line = attr

            tap_list.append(lnote)

    # 清理被合并消耗掉的孤立标记（含无归属的 RELAY_DEACTIVE 缓动标记）
    for mm, lst in notes_by_m.items():
        notes_by_m[mm] = [
            n for n in lst
            if not n.removed and not (n.channel == -1 and n.ntype in (_NT_RELAY_DEACTIVE, _NT_RELAY_ACTIVE))
        ]
        notes_by_m[mm].sort(key=lambda n: (n.prog, n.nid))

    # Phase 4: Build measure beat offsets & BPM/NMS timelines
    max_m = max([last_measure, measure_count] + list(bar_lengths.keys()) + list(notes_by_m.keys())) + 2
    m_beat = [0.0] * (max_m + 1)
    m_len = [4.0] * (max_m + 1)
    cur_len = 4.0
    cur_b = 0.0
    for mm in range(max_m + 1):
        if mm in bar_lengths:
            cur_len = bar_lengths[mm]
        m_beat[mm] = cur_b
        m_len[mm] = cur_len
        cur_b += cur_len

    def _to_beat(mm: int, prog: Fraction) -> float:
        return m_beat[mm] + float(prog) * m_len[mm]

    raw_bpms: list[tuple[float, float]] = []
    for mm, pos, tot, cell in bpm_events_raw:
        b = m_beat[mm] + (pos / tot) * m_len[mm]
        raw_bpms.append((b, bpm_defs.get(cell, base_bpm)))
    raw_bpms.sort(key=lambda x: x[0])
    if not raw_bpms:
        raw_bpms = [(0.0, base_bpm)]
    elif raw_bpms[0][0] > 1e-9:
        raw_bpms.insert(0, (0.0, raw_bpms[0][1]))

    bpm_points: list[BpmPoint] = []
    elapsed = 0.0
    for i, (b, bpm_val) in enumerate(raw_bpms):
        if i > 0:
            prev = bpm_points[-1]
            elapsed = prev.time_s + (b - prev.beat) * 60.0 / prev.bpm
        bpm_points.append(BpmPoint(beat=b, bpm=max(1.0, bpm_val), time_s=elapsed))

    bpm_beats = [bp.beat for bp in bpm_points]

    def _beat_to_sec(beat: float) -> float:
        idx = max(0, bisect.bisect_right(bpm_beats, beat + 1e-9) - 1)
        seg = bpm_points[idx]
        return seg.time_s + (beat - seg.beat) * 60.0 / seg.bpm

    speed_points: list[SpeedPoint] = []
    raw_nms: list[tuple[float, float]] = []
    for mm, pos, tot, cell in nms_events_raw:
        b = m_beat[mm] + (pos / tot) * m_len[mm]
        raw_nms.append((b, nms_defs.get(cell, 1.0)))
    raw_nms.sort(key=lambda x: x[0])
    if not raw_nms or raw_nms[0][0] > 1e-9:
        raw_nms.insert(0, (0.0, 1.0))
    for b, mul in raw_nms:
        speed_points.append(SpeedPoint(beat=b, multiplier=mul, time_s=_beat_to_sec(b)))

    # Phase 5: Pair Start -> Relays -> End per channel
    stock_start: list[_RawNote] = []
    stock_relay: list[_RawNote] = []
    taps: list[TapNote] = []
    slides: list[SlideNote] = []
    ease_name = {2: "in", 3: "out"}

    def _time_key(rn: _RawNote) -> tuple[int, Fraction]:
        return (rn.measure, rn.prog)

    for mm in sorted(notes_by_m.keys()):
        for rn in notes_by_m[mm]:
            if rn.ntype in (_NT_NORMAL, _NT_FLICK, _NT_DAMAGE):
                b = _to_beat(rn.measure, rn.prog)
                taps.append(
                    TapNote(
                        beat=b,
                        time_s=_beat_to_sec(b),
                        lane=_normalize_sublane(rn.lane, raw_sub_lanes),
                        width=_normalize_sublane(rn.width, raw_sub_lanes),
                        is_flick=(rn.ntype == _NT_FLICK),
                        is_critical=(rn.crit == 1),
                        is_damage=(rn.ntype == _NT_DAMAGE),
                    )
                )
            elif rn.ntype == _NT_LONG_START:
                stock_start.append(rn)
            elif rn.ntype in (_NT_RELAY_ACTIVE, _NT_RELAY_DEACTIVE, _NT_BEZIER):
                stock_relay.append(rn)
            elif rn.ntype in (_NT_LONG_END, _NT_LONG_FLICK_END):
                # 取该 channel 最近一个严格早于 end 的 start
                start_idx = -1
                for j in range(len(stock_start) - 1, -1, -1):
                    if stock_start[j].channel == rn.channel and _time_key(stock_start[j]) < _time_key(rn):
                        start_idx = j
                        break
                if start_idx < 0:
                    continue
                st = stock_start.pop(start_idx)
                relays: list[_RawNote] = []
                for j in range(len(stock_relay) - 1, -1, -1):
                    r = stock_relay[j]
                    if r.channel == st.channel and _time_key(st) < _time_key(r) < _time_key(rn):
                        relays.append(stock_relay.pop(j))
                relays.sort(key=lambda x: (_time_key(x), x.nid))
                is_crit = (st.crit == 1)

                pts: list[SlidePoint] = []
                sb = _to_beat(st.measure, st.prog)
                pts.append(
                    SlidePoint(
                        beat=sb,
                        time_s=_beat_to_sec(sb),
                        lane=_normalize_sublane(st.lane, raw_sub_lanes),
                        width=_normalize_sublane(st.width, raw_sub_lanes),
                        kind="start",
                        ease=ease_name.get(st.line, "linear"),
                        is_critical=is_crit,
                    )
                )
                for r in relays:
                    rb = _to_beat(r.measure, r.prog)
                    if r.ntype == _NT_BEZIER:
                        rk = "bezier"
                    elif r.ntype == _NT_RELAY_ACTIVE:
                        rk = "relay_active"
                    else:
                        rk = "relay_inactive"
                    pts.append(
                        SlidePoint(
                            beat=rb,
                            time_s=_beat_to_sec(rb),
                            lane=_normalize_sublane(r.lane, raw_sub_lanes),
                            width=_normalize_sublane(r.width, raw_sub_lanes),
                            kind=rk,
                            ease=ease_name.get(r.line, "linear"),
                            is_critical=(is_crit or r.crit == 1),
                            ignored_geometry=bool(r.ignored_geom),
                        )
                    )
                eb = _to_beat(rn.measure, rn.prog)
                pts.append(
                    SlidePoint(
                        beat=eb,
                        time_s=_beat_to_sec(eb),
                        lane=_normalize_sublane(rn.lane, raw_sub_lanes),
                        width=_normalize_sublane(rn.width, raw_sub_lanes),
                        kind="flick_end" if rn.ntype == _NT_LONG_FLICK_END else "end",
                        ease="linear",
                        is_critical=(is_crit or rn.crit == 1),
                    )
                )
                slides.append(SlideNote(channel=st.channel, is_critical=is_crit, points=pts))

    taps.sort(key=lambda t: (t.time_s, t.lane))
    slides.sort(key=lambda s: (s.start_time_s, s.start.lane, s.channel))

    # 计算长条持续判定点（游戏内按每 0.5 拍八分音符网格严格落在 (b0, b1) 区间内生成）
    continue_count = 0
    for s in slides:
        b0 = s.start.beat
        b1 = s.end.beat
        step = 0.5
        k_start = int(math.floor(b0 / step + 1e-9)) + 1
        k_end = int(math.ceil(b1 / step - 1e-9)) - 1
        if k_end >= k_start:
            continue_count += (k_end - k_start + 1)

    resolved_mid = music_id or headers.get("MUSIC_ID", "")
    score_level = int(headers.get("SCORE_LEVEL", "0") or 0)
    header_fc = int(headers.get("FULL_COMBO_NOTE_COUNT", headers.get("TOTAL_NOTE_COUNT", "0")) or 0)

    return Chart(
        music_id=resolved_mid,
        difficulty=difficulty,
        score_level=score_level,
        measure_count=measure_count or last_measure + 1,
        wave_offset_s=wave_offset,
        base_bpm=base_bpm,
        bpms=bpm_points,
        speeds=speed_points,
        taps=taps,
        slides=slides,
        headers=headers,
        header_fc_count=header_fc,
        computed_continue_count=continue_count,
        sus_version=sus_version,
    )


def load_chart(
    song: str,
    difficulty: str,
    *,
    cache_dir: str | Path = "data/charts",
    force_refresh: bool = False,
    auto_fetch: bool = True,
) -> Chart:
    """一步解析曲名/ID、拉取或读缓存 ``.sus`` 并返回结构化 :class:`Chart`。"""
    mid, _ = resolve_song_query(song, cache_dir=cache_dir, auto_fetch=auto_fetch)
    text, _ = fetch_holodori_sus(
        mid,
        difficulty,
        cache_dir=cache_dir,
        force_refresh=force_refresh,
        auto_fetch=auto_fetch,
    )
    return parse_holodori_sus(text, music_id=mid, difficulty=difficulty.lower())


# ------------------------------------------------------------ PC 6 键无冲突事件编译器


@dataclass(frozen=True)
class KeyAction:
    time_s: float       # 相对曲目零点 t0 的精确执行时刻（秒）
    key: int            # PC 6 键索引 0..5（S,D,F,J,K,L）
    op: str             # "down" | "up"
    reason: str         # "tap" | "flick" | "hold_start" | "slide_switch" | "hold_end" | "hold_flick_end" | "retrigger_gap"
    note_time_s: float  # 对应谱面音符理论判定时刻（用于日志与对齐诊断）
    is_flick_end: bool = False


@dataclass
class ChartPlan:
    music_id: str
    difficulty: str
    actions: list[KeyAction]
    tap_assignments: list[tuple[float, int, str]]      # (time_s, key, kind)
    slide_segments: list[tuple[int, int, float, float, bool]]  # (slide_idx, key, t_on, t_off, is_flick_end)
    stats: dict[str, int] = field(default_factory=dict)


def _rank_keys_for_span(left12: float, right12: float) -> list[int]:
    cands = list(keys_for_span(left12, right12))
    center = 0.5 * (left12 + right12)
    cands.sort(key=lambda k: (-key_overlap(left12, right12, k), abs((2 * k + 1) - center), k))
    return cands


def _assign_distinct_keys(
    spans: list[tuple[float, float]],
    busy_keys: set[int] | None = None,
    recent_keys: set[int] | None = None,
    extra_key_costs: list[dict[int, float]] | None = None,
) -> list[int]:
    """为同一时刻的多颗并排音符分配互不冲突的 PC 6 键（绝不把相邻双押误合并，同时宽键去重为单键）。

    - ``busy_keys``：当前持按中长条占用键（+60.0，避免闯入活跃长条或尾滑键）；
    - ``recent_keys``：过去 25ms 内刚触发真实音符的键（+24.0，根治错拍阶梯连撞同键）；
    - ``extra_key_costs``：每颗音符的可选逐键附加避让代价（如未来 0..215ms 音符 ek/nk 避让）。
    """
    n = len(spans)
    if n == 0:
        return []
    busy = busy_keys or set()
    recent = recent_keys or set()
    cand_lists = []
    for idx_s, (l12, r12) in enumerate(spans):
        ranked = _rank_keys_for_span(l12, r12)
        ext_map = extra_key_costs[idx_s] if (extra_key_costs is not None and idx_s < len(extra_key_costs)) else None
        # 优先避开正在持按长条键与近 25ms 实键，再结合覆盖度、未来避让代价与中心距离排序
        ranked.sort(
            key=lambda k: (
                1 if k in busy else 0,
                1 if k in recent else 0,
                (2.0 - key_overlap(l12, r12, k)) * 2.0 + (ext_map.get(k, 0.0) if ext_map else 0.0),
                abs((2 * k + 1) - 0.5 * (l12 + r12)),
            )
        )
        cand_lists.append(ranked)

    # 按候选项数量升序搜索最优无碰撞指派（同时音符数 <= 6，回溯极快）
    order = sorted(range(n), key=lambda i: (len(cand_lists[i]), spans[i][0]))
    best_assign: list[int] | None = None
    best_cost = float("inf")
    cur = [-1] * n
    used: set[int] = set()

    def _dfs(depth: int, cost: float) -> None:
        nonlocal best_assign, best_cost
        if cost >= best_cost:
            return
        if depth == n:
            best_cost = cost
            best_assign = list(cur)
            return
        idx = order[depth]
        l12, r12 = spans[idx]
        center = 0.5 * (l12 + r12)
        ext_map = extra_key_costs[idx] if (extra_key_costs is not None and idx_s_ok(idx)) else None
        for k in cand_lists[idx]:
            if k in used:
                continue
            ov = key_overlap(l12, r12, k)
            c = (
                (2.0 - ov) * 2.0
                + 0.1 * abs((2 * k + 1) - center)
                + (60.0 if k in busy else 0.0)
                + (24.0 if k in recent else 0.0)
                + (ext_map.get(k, 0.0) if ext_map else 0.0)
            )
            used.add(k)
            cur[idx] = k
            _dfs(depth + 1, cost + c)
            used.remove(k)

    def idx_s_ok(i: int) -> bool:
        return extra_key_costs is not None and i < len(extra_key_costs)

    _dfs(0, 0.0)
    if best_assign is not None:
        return best_assign
    # 极端兜底：允许重叠（如两颗完全同位音符）时仍保证每颗音符拿到最佳覆盖键
    return [cands[0] for cands in cand_lists]


def _plan_slide_keys_dp(
    chart: Chart,
    slide: SlideNote,
    *,
    slide_idx: int = -1,
    forced_start_key: int | None = None,
    occupied_intervals: list[tuple[Any, ...]] | None = None,
    flick_end_reserved: list[tuple[int, float]] | None = None,
    tap_time_keys: list[tuple[float, tuple[int, ...]]] | None = None,
    future_hit_keys: list[tuple[Any, ...]] | None = None,
    handover_lead_s: float = 0.015,
    switch_cost: float = 12.0,
) -> list[tuple[int, float, float]]:
    """对单条长条/滑键运行最小换键动态规划（DP），输出 ``[(key, t_start, t_end), ...]``。

    - 高频锯齿长条（如 KaienSpectacle m46-50）若存在公共覆盖键，换键次数 = 0，稳按到底绝不抽风；
    - 宽斜滑 / 大 X 交叉双长条自动选择最少换键且尽量避开已被另一条长条占用的键；
    - 换轨落点主动避让未来 ``0..235ms``（含 0..22ms 盲区与 215..235ms BAD FAST 外沿）内所有单键/滑键/长条起手的精确覆盖键与 ±1 子轨邻键；
    - 严禁仅为了末端核心键而在最后 ``60ms`` 内凭空多加一次换键。
    """
    pts = slide.points
    if not pts:
        return []
    b0 = pts[0].beat
    b1 = pts[-1].beat
    if b1 <= b0 + 1e-6:
        k = forced_start_key if forced_start_key is not None else _rank_keys_for_span(float(pts[0].lane), float(pts[0].right))[0]
        return [(k, pts[0].time_s, pts[-1].time_s)]

    # 采样点：所有非 bezier 顶点 + 每 0.25 拍网格 + 长条持续期间的独立 Tap 时刻 + 真实几何锚点的时间/拍位双重加密
    sample_beats: set[float] = {b0, b1}
    for p in pts:
        if p.kind != "bezier":
            sample_beats.add(p.beat)
    k_s = int(math.floor(b0 / 0.25 + 1e-9)) + 1
    k_e = int(math.ceil(b1 / 0.25 - 1e-9)) - 1
    for ki in range(k_s, k_e + 1):
        sample_beats.add(ki * 0.25)

    geom_anchors = [p for p in pts if p.kind != "bezier" and not p.ignored_geometry]
    teleports = _slide_step_teleports(slide)

    # 筛选长条附近可能产生抢判冲突的未来音符（TAP/FLICK/HOLD_START），并把落在该长条时域内的 Tap 时刻纳入采样
    # 注意：若 Tap 恰好压在阶梯瞬移段（dt <= 12ms 且起止分离）内，严禁对其插入线性插值中点假采样！
    t_slide_start = slide.start_time_s
    t_slide_end = slide.end_time_s
    # 统一归一化为 5 元组 (ht, ek, nk10, nk12, owner_si)，兼容历史 4 元组调用
    nearby_hits: list[tuple[float, tuple[int, ...], tuple[int, ...], tuple[int, ...], int]] = []
    if future_hit_keys is not None:
        for entry in future_hit_keys:
            if len(entry) == 5:
                ht, ek, nk10, nk12, owner_si = entry
            else:
                ht, ek, nk10, owner_si = entry
                nk12 = ()
            if owner_si == slide_idx and abs(ht - t_slide_start) <= 1e-4:
                continue
            if t_slide_start - 0.020 <= ht <= t_slide_end + 0.250:
                nearby_hits.append((ht, ek, nk10, nk12, owner_si))
                if owner_si < 0 and t_slide_start + 0.005 < ht < t_slide_end - 0.005:
                    if any(tp0 - 1e-4 <= ht <= tp1 + 1e-4 for tp0, tp1 in teleports):
                        continue
                    tb = chart.time_to_beat(ht)
                    if b0 + 1e-6 < tb < b1 - 1e-6:
                        sample_beats.add(tb)
    elif tap_time_keys:
        for tt, tks in tap_time_keys:
            if t_slide_start - 0.020 <= tt <= t_slide_end + 0.250:
                nearby_hits.append((tt, tks, (), (), -1))
                if t_slide_start + 0.005 < tt < t_slide_end - 0.005:
                    if any(tp0 - 1e-4 <= tt <= tp1 + 1e-4 for tp0, tp1 in teleports):
                        continue
                    tb = chart.time_to_beat(tt)
                    if b0 + 1e-6 < tb < b1 - 1e-6:
                        sample_beats.add(tb)

    for i in range(len(geom_anchors) - 1):
        p0, p1 = geom_anchors[i], geom_anchors[i + 1]
        dt_seg = p1.time_s - p0.time_s
        db_seg = p1.beat - p0.beat
        shift12 = abs((p1.lane + 0.5 * p1.width) - (p0.lane + 0.5 * p0.width))
        keys_changed = keys_for_span(float(p0.lane), float(p0.right)) != keys_for_span(float(p1.lane), float(p1.right))
        if db_seg > 1e-6 and (
            (dt_seg >= 0.020 and keys_changed)
            or (dt_seg >= 0.025 and (p0.ease != "linear" or shift12 >= 2.0 or db_seg > 0.26))
        ):
            # 急弯/横移/窄斜滑跨键按 <=15ms 加密采样，避免跳过中间过渡键（如 Mogu Mogu S83）
            max_step_s = 0.015 if (keys_changed or p0.ease != "linear" or shift12 >= 2.0) else 0.080
            steps = max(2, int(math.ceil(dt_seg / max_step_s)))
            steps = min(steps, 64)
            for si in range(1, steps):
                sample_beats.add(p0.beat + db_seg * (si / steps))

    dense_beats = sorted(
        b
        for b in sample_beats
        if not any(
            p0.beat + 1e-6 < b < p1.beat - 1e-6
            for p0, p1 in zip(geom_anchors, geom_anchors[1:])
            if 0.0 < (p1.time_s - p0.time_s) <= 0.012
            and (float(p0.right) <= float(p1.lane) + 1e-6 or float(p1.right) <= float(p0.lane) + 1e-6)
        )
    )

    occ_raw = occupied_intervals or []
    # 兼容 3 元组 (k, t0, t1) 与 4 元组 (k, t0, t1, is_flick_end)
    occ: list[tuple[int, float, float, bool]] = [
        (int(x[0]), float(x[1]), float(x[2]), bool(x[3]) if len(x) >= 4 else False)
        for x in occ_raw
    ]
    flick_res = flick_end_reserved or []
    end_keys = set(keys_for_span(float(slide.end.lane), float(slide.end.right)))

    samples: list[tuple[float, float, float, float, tuple[int, ...], tuple[int, ...]]] = []
    for b in dense_beats:
        t_s = chart.beat_to_time(b)
        l12, r12 = slide.span_at_beat(b)
        ks = keys_for_span(l12, r12)
        cks = core_keys_for_span(l12, r12)
        samples.append((b, t_s, l12, r12, ks, cks))

    m = len(samples)
    # 若存在单一物理键可全程无换键覆盖整条滑轨（如高频锯齿弹簧长条），保留 0 换键稳按；
    # 否则在起手与宽终点（width >= 4）优先核心覆盖键，同时严禁在最后 60ms 内凭空多加一次换键！
    common_all = set(samples[0][4])
    for smp in samples[1:]:
        common_all.intersection_update(smp[4])
    enforce_core_anchors = not common_all

    inf = 1e18
    dp: list[list[float]] = [[inf] * NUM_PC_KEYS for _ in range(m)]
    parent: list[list[int]] = [[-1] * NUM_PC_KEYS for _ in range(m)]

    def _node_cost(idx: int, k: int) -> float:
        _b_val, t_s, l12, r12, ks, cks = samples[idx]
        ov = key_overlap(l12, r12, k)
        center = 0.5 * (l12 + r12)
        # 按采样点数 m 归一化几何微调代价，确保长条无论加密采多少点，全长几何偏好总和远小于 switch_cost (12.0)，
        # 彻底杜绝存在 common_all 公共覆盖键时被累加边缘微差逼出多余换键（如 Bloom Again S25 / KANADE S1）
        c = ((2.0 - ov) * 0.8 + 0.05 * abs((2 * k + 1) - center)) / max(1, m)
        if enforce_core_anchors and cks and k not in cks:
            if idx == 0:
                c += 16.0
            elif idx == m - 1 and (r12 - l12) >= 4.0 - 1e-6:
                # 仅引导宽终点（如 [0,5)/[7,12)）在早期换键时直达核心键；权重 < 末端 60ms 惩罚，绝不触发末端补按
                c += 16.0
        # 强并发双长条隔离：只要当前覆盖区间还有 >=2 个可选键，严厉惩罚抢占并发长条（尤其 flick_end 长条）已用键，
        # 杜绝两条并发/不同终点尾滑长条单键化并互相破坏释放时机（如 BIBBIDIBA / PSYCHO / Heart&Peace）；
        # 已在 t_slide_start 之前结束的前序非尾滑长条属串行接续（Step 3 自动留重触发间隙），不视为并发冲突（如 m0349 S29->S30）
        for ok, ot0, ot1, o_fe in occ:
            if not o_fe and ot1 <= t_slide_start + 0.005:
                continue
            if ok == k and ot0 - 0.025 <= t_s <= ot1 + 0.025:
                if len(ks) >= 2:
                    c += 90.0 if (o_fe and (slide.has_flick_end or abs(ot1 - t_slide_end) > 0.012)) else 45.0
                else:
                    c += 8.0
                break
        # 严厉避让另一条长条尾滑精确抬键时刻的同一物理键
        for fk, ft in flick_res:
            if fk == k and abs(t_s - ft) <= 0.045:
                c += 95.0
                break
        return c

    # 0 换键快速通路：若存在全程公共覆盖键且不与并发占用/尾滑冲突（且兼容 forced_start_key），直接稳按单一公共键
    if common_all:
        valid_common: list[tuple[float, int]] = []
        for ck in sorted(common_all):
            if forced_start_key is not None and forced_start_key in samples[0][4] and ck != forced_start_key:
                continue
            has_occ = any(
                ok == ck
                and not (not _o_fe and ot1 <= t_slide_start + 0.005)
                and ot0 - 0.025 <= t_slide_end + 0.025
                and ot1 + 0.025 >= t_slide_start - 0.025
                for ok, ot0, ot1, _o_fe in occ
            )
            has_flick = any(
                fk == ck and t_slide_start - 0.045 <= ft <= t_slide_end + 0.045
                for fk, ft in flick_res
            )
            if not has_occ and not has_flick:
                tot_geom = sum(_node_cost(idx_s, ck) for idx_s in range(m))
                valid_common.append((tot_geom, ck))
        if valid_common:
            valid_common.sort()
            best_ck = valid_common[0][1]
            return [(best_ck, samples[0][1], samples[-1][1])]

    # 初始化第 0 个采样点
    start_cands = [forced_start_key] if (forced_start_key is not None and forced_start_key in samples[0][4]) else list(samples[0][4])
    for k in start_cands:
        dp[0][k] = _node_cost(0, k)

    for i in range(1, m):
        t_s = samples[i][1]
        t_sw_est = max(t_slide_start, t_s - handover_lead_s)
        valid_ks = samples[i][4]
        in_tail_60ms = (t_slide_end - t_s) <= 0.060 + 1e-6
        for k in valid_ks:
            nc = _node_cost(i, k)
            # 严格分层的 0..235ms 预抢吃惩罚（区分 ek 精确键、nk10 严格 ±1.0 邻键、nk12 奇数边界 1.0..1.2 邻键）：
            # - 规则 1（大 X 交叉共击豁免）：若当前 (t_s, k) 命中真实单键共击（owner_si < 0, |ht - t_s| <= 15ms, k in ek），
            #   该次 down 会被当前单键消费合并为 slide_switch_tap，不再为后续 150ms 音符误加预抢判罚分！
            # - 0.002 < dt <= 0.215：ek=240.0, nk10=110.0, nk12=55.0（绝不允许外沿/奇数邻键惩罚反超精确键直撞！）
            # - 0.215 < dt <= 0.235：ek=35.0, nk10=25.0, nk12=15.0
            pre_steal_pen = 0.0
            is_stacked_tap = False
            if nearby_hits:
                is_stacked_tap = any(
                    owner_si < 0 and abs(ht - t_s) <= 0.015 and k in ek
                    for ht, ek, _nk10, _nk12, owner_si in nearby_hits
                )
                if not is_stacked_tap:
                    for ht, ek, nk10, nk12, owner_si in nearby_hits:
                        dt_early = ht - t_sw_est
                        if 0.002 < dt_early <= 0.215:
                            if k in ek:
                                pre_steal_pen = max(pre_steal_pen, 240.0)
                            elif k in nk10:
                                pre_steal_pen = max(pre_steal_pen, 110.0)
                            elif k in nk12:
                                pre_steal_pen = max(pre_steal_pen, 55.0)
                        elif 0.215 < dt_early <= 0.235:
                            if k in ek:
                                pre_steal_pen = max(pre_steal_pen, 35.0)
                            elif k in nk10:
                                pre_steal_pen = max(pre_steal_pen, 25.0)
                            elif k in nk12:
                                pre_steal_pen = max(pre_steal_pen, 15.0)
            best_c = inf
            best_p = -1
            for pk in range(NUM_PC_KEYS):
                if dp[i - 1][pk] >= inf * 0.5:
                    continue
                if pk == k:
                    trans = 0.0
                else:
                    dk = abs(k - pk)
                    # 仅当原键 pk 既覆盖当前采样点 valid_ks 且持续覆盖到长条终点 s.end（pk in end_keys）时，
                    # 最后 60ms 内换键才属多余；若 pk 根本覆盖不到终点（如 KINGWORLD S94 旧键 J 盖不到 [8..12)），
                    # 换键属于必需操作，tail_pen 必须为 0.0！
                    tail_pen = (
                        48.0
                        if (in_tail_60ms and (pk in valid_ks) and (pk in end_keys) and not is_stacked_tap)
                        else 0.0
                    )
                    trans = switch_cost + (6.0 * (dk - 1) if dk >= 2 else 0.0) + pre_steal_pen + tail_pen
                tot = dp[i - 1][pk] + trans + nc
                if tot < best_c:
                    best_c = tot
                    best_p = pk
            dp[i][k] = best_c
            parent[i][k] = best_p

    # 回溯最优键位序列
    last_k = min(samples[-1][4], key=lambda k: dp[-1][k])
    chosen = [0] * m
    chosen[-1] = last_k
    for i in range(m - 1, 0, -1):
        pk = parent[i][chosen[i]]
        chosen[i - 1] = pk if pk >= 0 else samples[i - 1][4][0]

    # 压缩为连续持按区间 [(key, t_on, t_off), ...]
    segs: list[tuple[int, float, float]] = []
    cur_k = chosen[0]
    seg_t0 = samples[0][1]
    for i in range(1, m):
        if chosen[i] != cur_k:
            t_sw = samples[i][1]
            segs.append((cur_k, seg_t0, t_sw))
            cur_k = chosen[i]
            seg_t0 = t_sw
    segs.append((cur_k, seg_t0, samples[-1][1]))

    # 规则 3（无尾滑长条末端贴边零换轨豁免）：
    # 若末段无尾滑、时长 <= 300ms、段内无 relay_active、换轨会抢判未来 0.002..0.215s 音符（非共击），
    # 且倒数第二键 k_prev 在末段全采样点距滑轨边缘间隙 <= 0.5 子轨且无并发/尾滑冲突，直接延伸 k_prev 零换轨！
    if not slide.has_flick_end and len(segs) >= 2 and nearby_hits:
        relay_active_times = [p.time_s for p in pts if p.kind == "relay_active"]
        while len(segs) >= 2:
            k_prev, t_p0, _t_p1 = segs[-2]
            k_last, t_l0, t_l1 = segs[-1]
            if abs(k_last - k_prev) != 1:
                break
            if (t_l1 - t_l0) > 0.30 + 1e-6:
                break
            if any((t_l0 - 1e-6) <= rt <= (t_l1 + 1e-6) for rt in relay_active_times):
                break
            is_last_stacked = any(
                owner_si < 0 and abs(ht - t_l0) <= 0.015 and k_last in ek
                for ht, ek, _nk10, _nk12, owner_si in nearby_hits
            )
            if is_last_stacked:
                break
            t_sw_last = max(t_slide_start, t_l0 - handover_lead_s)
            hits_future_last = any(
                0.002 < (ht - t_sw_last) <= 0.215 + 1e-6
                and (k_last in ek or k_last in nk10 or k_last in nk12)
                for ht, ek, nk10, nk12, _owner_si in nearby_hits
            )
            if not hits_future_last:
                break
            tail_samples = [
                (l12, r12) for _b_v, ts_v, l12, r12, _ks_v, _cks_v in samples if (t_l0 - 1e-6) <= ts_v <= (t_l1 + 1e-6)
            ]
            if not tail_samples:
                tail_samples = [(samples[-1][2], samples[-1][3])]
            k_left, k_right = float(2 * k_prev), float(2 * k_prev + 2)
            edge_ok = all(max(0.0, l12 - k_right, k_left - r12) <= 0.5 + 1e-6 for l12, r12 in tail_samples)
            if not edge_ok:
                break
            has_occ_conflict = any(
                ok == k_prev
                and not (not _o_fe and ot1 <= t_slide_start + 0.005)
                and ot0 - 0.025 <= t_l1 + 0.025
                and ot1 + 0.025 >= t_l0 - 0.025
                for ok, ot0, ot1, _o_fe in occ
            )
            if has_occ_conflict:
                break
            has_flick_conflict = any(
                fk == k_prev and (t_l0 - 0.045) <= ft <= (t_l1 + 0.045)
                for fk, ft in flick_res
            )
            if has_flick_conflict:
                break
            segs[-2] = (k_prev, t_p0, t_l1)
            segs.pop()

    return segs


def compile_6key_plan(
    chart: Chart,
    *,
    tap_hold_s: float = 0.022,
    normal_hold_tail_margin_s: float = 0.035,
    handover_lead_s: float = 0.015,
    handover_overlap_s: float = 0.035,
    same_key_gap_s: float = 0.011,
) -> ChartPlan:
    """将结构化 :class:`Chart` 编译为 PC 6 键无冲突、最小换键的精确按键时间线。

    核心不变量：
    1. 宽键单押只按 1 个最优覆盖键，同时双押/多押严格分配互异键位；
    2. 高频锯齿长条通过 DP 稳定保持公共覆盖键，0 无效换键；
    3. 大 X 交叉双长条通过并发感知 DP + 按键区间合并，绝不互相抢占或提前抬起共享键；
    4. 普通长条（无尾判）延后 ``+normal_hold_tail_margin_s`` 按满，同键遇下一音符前自动于 ``t_next - 11ms`` 抬键；
    5. 尾滑长条（``LONG_FLICK_END``）于精确 ``t_end`` 抬键，绝不延后拖尾。
    """
    # 1. 为所有长条运行并发感知最小换键 DP
    # 先收集每一时刻同时起手的 slide starts，避免同拍双长条抢同一个起手键
    slide_start_groups: dict[int, list[int]] = {}
    for s_idx, s in enumerate(chart.slides):
        bucket = int(round(s.start_time_s * 1000.0))
        slide_start_groups.setdefault(bucket, []).append(s_idx)

    forced_slide_start_key: dict[int, int] = {}
    for _bucket, s_indices in sorted(slide_start_groups.items()):
        if len(s_indices) >= 2:
            spans = [(float(chart.slides[i].start.lane), float(chart.slides[i].start.right)) for i in s_indices]
            # 若同时起手的某条长条存在全程公共键 common_all，优先分配其公共键以实现 0 换键
            start_extra: list[dict[int, float]] = []
            for i in s_indices:
                s_i = chart.slides[i]
                g_pts = [p for p in s_i.points if p.kind != "bezier" and not p.ignored_geometry]
                if g_pts:
                    c_all = set(keys_for_span(float(g_pts[0].lane), float(g_pts[0].right)))
                    b_start, b_end = g_pts[0].beat, g_pts[-1].beat
                    c_beats = {p.beat for p in g_pts}
                    if b_end > b_start + 1e-6:
                        n_st = min(24, max(2, int(math.ceil((b_end - b_start) / 0.25))))
                        for st_j in range(1, n_st):
                            c_beats.add(b_start + (b_end - b_start) * (st_j / n_st))
                    for cb in c_beats:
                        sl12, sr12 = s_i.span_at_beat(cb)
                        c_all.intersection_update(keys_for_span(sl12, sr12))
                        if not c_all:
                            break
                    if c_all:
                        start_ks = keys_for_span(float(s_i.start.lane), float(s_i.start.right))
                        start_extra.append({sk: (0.0 if sk in c_all else 6.0) for sk in start_ks})
                    else:
                        start_extra.append({})
                else:
                    start_extra.append({})
            assigned = _assign_distinct_keys(spans, extra_key_costs=start_extra)
            for s_idx, k in zip(s_indices, assigned):
                forced_slide_start_key[s_idx] = k

    occupied_intervals: list[tuple[int, float, float, bool]] = []
    flick_end_reserved: list[tuple[int, float]] = []
    # 可变滑键片段记录：[s_idx, key, t_on, t_off, is_flick_end, nt0, nt1, is_start_seg, prev_rec_idx, cohit_tap_t]
    raw_slide_recs: list[list[Any]] = []
    total_slide_switches = 0
    bridge_keys_added = 0

    # 预先统计所有未来音符（TAP/FLICK + HOLD_START）的精确键 ek、严格 ±1.0 邻键 nk10、奇数边界 1.0..1.2 邻键 nk12，
    # 供 DP、危险区兜底修正、跨键补键与同瞬共击合并按严格分层权重避让 0..235ms 预抢吃窗口
    tap_time_keys: list[tuple[float, tuple[int, ...]]] = [
        (tp.time_s, keys_for_span(float(tp.lane), float(tp.right)))
        for tp in chart.taps
        if not tp.is_damage
    ]
    future_hit_keys: list[tuple[float, tuple[int, ...], tuple[int, ...], tuple[int, ...], int]] = []
    for tp in chart.taps:
        if tp.is_damage:
            continue
        l12, r12 = float(tp.lane), float(tp.right)
        ek = keys_for_span(l12, r12)
        nk10 = tuple(k for k in keys_for_span(max(0.0, l12 - 1.0), min(12.0, r12 + 1.0)) if k not in ek)
        nk12 = tuple(
            k for k in keys_for_span(max(0.0, l12 - 1.2), min(12.0, r12 + 1.2)) if k not in ek and k not in nk10
        )
        future_hit_keys.append((tp.time_s, ek, nk10, nk12, -1))
    for si_h, s_h in enumerate(chart.slides):
        l12, r12 = float(s_h.start.lane), float(s_h.start.right)
        ek = keys_for_span(l12, r12)
        nk10 = tuple(k for k in keys_for_span(max(0.0, l12 - 1.0), min(12.0, r12 + 1.0)) if k not in ek)
        nk12 = tuple(
            k for k in keys_for_span(max(0.0, l12 - 1.2), min(12.0, r12 + 1.2)) if k not in ek and k not in nk10
        )
        future_hit_keys.append((s_h.start_time_s, ek, nk10, nk12, si_h))

    for s_idx, s in enumerate(chart.slides):
        segs = _plan_slide_keys_dp(
            chart,
            s,
            slide_idx=s_idx,
            forced_start_key=forced_slide_start_key.get(s_idx),
            occupied_intervals=occupied_intervals,
            flick_end_reserved=flick_end_reserved,
            tap_time_keys=tap_time_keys,
            future_hit_keys=future_hit_keys,
            handover_lead_s=handover_lead_s,
        )
        teleports = _slide_step_teleports(s)
        end_core_ks = core_keys_for_span(float(s.end.lane), float(s.end.right))
        total_slide_switches += max(0, len(segs) - 1)
        prev_main_rec_idx: int | None = None
        for seg_i, (k, t0, t1) in enumerate(segs):
            is_first = (seg_i == 0)
            is_last = (seg_i == len(segs) - 1)
            is_flick_end = is_last and s.has_flick_end
            # 换轨交接：新键提前按下、旧键延迟松手，保持重叠窗口不漏中继点；
            # 规则 1：若非首段在 ±15ms 内命中同键精确 Tap（stacked_tap），令 eff_on = tt 精确对齐共击不提前 15ms 预按，
            # 并同步延伸前段 prev_rec 覆盖至 eff_on + handover_overlap_s（不超终点上限）；
            # 若无尾滑且旧键仍为核心覆盖终点键且距终点 <= 145ms 才延伸到终点+余量，
            # 已完全脱离滑轨区间的起点旧键交接完成后及时松手，不滞留拖到终点同抬
            stacked_tap_t: float | None = None
            if not is_first:
                best_dt = 0.015 + 1e-9
                for tt, tks in tap_time_keys:
                    dt_t = abs(tt - t0)
                    if dt_t <= best_dt and k in tks:
                        if is_flick_end and (t1 - tt) < 0.010 - 1e-6:
                            continue
                        best_dt = dt_t
                        stacked_tap_t = tt
            if is_first:
                eff_on = t0
            elif stacked_tap_t is not None:
                eff_on = stacked_tap_t
                if prev_main_rec_idx is not None:
                    prev_rec = raw_slide_recs[prev_main_rec_idx]
                    if not prev_rec[4]:
                        prev_limit = s.end_time_s if s.has_flick_end else (s.end_time_s + normal_hold_tail_margin_s)
                        prev_rec[3] = min(prev_limit, max(float(prev_rec[3]), eff_on + handover_overlap_s))
            else:
                eff_on = max(s.start_time_s, t0 - handover_lead_s)
            if not is_first and stacked_tap_t is None and eff_on < t0:
                # 防止提前 15ms 预按撞入 0..22ms 盲区抢判同拍 HOLD_START 或 ±1.2 邻键（非即将共击的精确 Tap）
                for ht, ek, nk10, nk12, owner_si in future_hit_keys:
                    if owner_si == s_idx:
                        continue
                    dt_hit = ht - eff_on
                    if 0.002 < dt_hit <= 0.022 and (k in ek or k in nk10 or k in nk12):
                        if owner_si < 0 and (k in ek) and abs(ht - t0) <= 0.015:
                            continue  # 允许后续 Step 2 精确共击合并至 ht
                        safe_on = min(max(t0, ht + 0.001), max(t0, t1 - 0.004))
                        if safe_on > eff_on:
                            eff_on = safe_on
                if eff_on > t0 and prev_main_rec_idx is not None:
                    prev_rec = raw_slide_recs[prev_main_rec_idx]
                    if not prev_rec[4]:
                        prev_limit = s.end_time_s if s.has_flick_end else (s.end_time_s + normal_hold_tail_margin_s)
                        prev_rec[3] = min(prev_limit, max(float(prev_rec[3]), eff_on + handover_overlap_s))
            if is_last:
                eff_off = t1 if is_flick_end else (t1 + normal_hold_tail_margin_s)
            else:
                if not s.has_flick_end and (s.end_time_s - t1) <= 0.145 and (k in end_core_ks):
                    eff_off = s.end_time_s + normal_hold_tail_margin_s
                else:
                    # 若新键 next_k 在交接点 t1 处重叠度仍较薄（<1.0 子轨，如为避让 235ms 预抢吃而提前切入），
                    # 则旧键持续覆护至 next_k 重叠充足（>=1.0）或旧键脱离滑轨（<0.5）后再松手，防漏接中继
                    next_k_g = segs[seg_i + 1][0]
                    guard_t = t1
                    l_t1, r_t1 = s.span_at_beat(chart.time_to_beat(t1))
                    if key_overlap(l_t1, r_t1, next_k_g) < 1.0 - 1e-6:
                        t_probe = t1
                        while t_probe < s.end_time_s - 1e-6:
                            t_probe = min(s.end_time_s, t_probe + 0.015)
                            l_p, r_p = s.span_at_beat(chart.time_to_beat(t_probe))
                            if key_overlap(l_p, r_p, k) < 0.5 - 1e-6:
                                break
                            guard_t = t_probe
                            if key_overlap(l_p, r_p, next_k_g) >= 1.0 - 1e-6:
                                break
                    eff_off = min(s.end_time_s, guard_t + handover_overlap_s)
            if eff_off <= eff_on + 0.004:
                eff_off = eff_on + 0.008

            # 危险抢判区兜底修正（22ms < t_tap - eff_on <= 235ms）：
            # 仅当 prev_k 在整段 [t0, tt] 每 15ms 采样点均持续覆盖滑轨（或 tt - t0 <= 22ms）时，
            # 才允许推迟换轨按下至 t_tap 精准对齐共击，绝不因中间滑轨离键挖出断档（如 Round and Round S49/S50）！
            if not is_first and prev_main_rec_idx is not None:
                prev_rec = raw_slide_recs[prev_main_rec_idx]
                prev_k = int(prev_rec[1])
                for tt, tks in tap_time_keys:
                    if k in tks and 0.022 < (tt - eff_on) <= 0.235 and tt <= s.end_time_s + 0.005:
                        tb = chart.time_to_beat(tt)
                        l12, r12 = s.span_at_beat(tb)
                        ks_at_tt = keys_for_span(l12, r12)
                        if k not in ks_at_tt:
                            continue
                        prev_covers_all = (tt - t0) <= 0.012 + 1e-6
                        if not prev_covers_all and (prev_k in ks_at_tt):
                            prev_covers_all = True
                            t_chk = t0
                            while t_chk < tt - 1e-6:
                                l_c, r_c = s.span_at_beat(chart.time_to_beat(t_chk))
                                if prev_k not in keys_for_span(l_c, r_c):
                                    prev_covers_all = False
                                    break
                                t_chk += 0.015
                        if prev_covers_all:
                            eff_on = tt
                            if eff_off <= eff_on + 0.008:
                                eff_off = eff_on + (0.012 if not is_flick_end else max(0.004, t1 - eff_on))
                            if not prev_rec[4]:  # prev not flick_end
                                prev_limit = s.end_time_s if s.has_flick_end else (s.end_time_s + normal_hold_tail_margin_s)
                                prev_rec[3] = min(prev_limit, max(float(prev_rec[3]), tt + handover_overlap_s))
                            break

            rec_idx = len(raw_slide_recs)
            occ_off = min(eff_off, t1) if (is_last and not is_flick_end) else eff_off
            occupied_intervals.append((k, eff_on, occ_off, is_flick_end))
            if is_flick_end:
                flick_end_reserved.append((k, t1))
            raw_slide_recs.append([s_idx, k, eff_on, eff_off, is_flick_end, t0, t1, is_first, prev_main_rec_idx, None])
            prev_main_rec_idx = rec_idx

            # 跨 >=2 键瞬移过渡补键：按移动方向依次补入中间过渡键（如 F -> D -> S），
            # 防止极短时间跨越两轨漏判中间轨迹；阶梯瞬移叠贴条宽 Tap、或落入未来 0..235ms 精确/±1.2邻轨判定箱时严禁补键
            if not is_last:
                next_k = segs[seg_i + 1][0]
                is_step_tp_tap = (
                    any(tp0 - 0.006 <= t1 <= tp1 + 0.006 for tp0, tp1 in teleports)
                    and any(abs(tt - t1) <= 0.025 for tt, _ in tap_time_keys)
                )
                if abs(next_k - k) >= 2 and not is_step_tp_tap:
                    step = 1 if next_k > k else -1
                    mids = list(range(k + step, next_k, step))
                    n_mids = len(mids)
                    for mi, k_mid in enumerate(mids):
                        # 若同拍 ±25ms 内已有独立单键踩在 k_mid 上（如阶梯连打桥接单键），单键本身即可过桥
                        if any(abs(tt - t1) <= 0.025 and k_mid in tks for tt, tks in tap_time_keys):
                            continue
                        # 避让并发长条的尾滑精确抬键
                        if any(fk == k_mid and abs(ft - t1) <= 0.045 for fk, ft in flick_end_reserved):
                            continue
                        # 按移动方向微错开按下时刻（从 t1 - 24ms 顺次扫到 t1 - 6ms），持续覆盖至 t1 + 28ms
                        frac = (mi + 1) / (n_mids + 1)
                        b_on = max(s.start_time_s, t1 - 0.026 + 0.018 * frac)
                        # 严禁补键落入未来 0..235ms 内任何单键/滑键/长条起手的精确覆盖键或 ±1.2 子轨邻键！
                        if any(
                            0.002 < (ht - b_on) <= 0.235 and (k_mid in ek or k_mid in nk10 or k_mid in nk12)
                            for ht, ek, nk10, nk12, owner_si in future_hit_keys
                            if owner_si != s_idx
                        ):
                            continue
                        # 严禁在长条最后 60ms 内额外插入无贴条单键的补键
                        if (s.end_time_s - b_on) <= 0.060 + 1e-6:
                            continue
                        b_off = min(
                            s.end_time_s if s.has_flick_end else (s.end_time_s + normal_hold_tail_margin_s),
                            max(b_on + 0.018, t1 + 0.028),
                        )
                        # 若 k_mid 已被某条并发长条（尤其 flick_end 长条）完整持按覆盖 [b_on, b_off]，键已按下无需冗余补键
                        if any(
                            ok == k_mid and ot0 <= b_on + 0.002 and ot1 >= b_off - 0.002
                            for ok, ot0, ot1, _o_fe in occupied_intervals
                        ):
                            continue
                        occupied_intervals.append((k_mid, b_on, b_off, False))
                        raw_slide_recs.append([s_idx, k_mid, b_on, b_off, False, t1, t1, False, rec_idx, None])
                        bridge_keys_added += 1

    # 规则 2（回旋镖 / 短间隔同键续按防重按，Boomerang Hold-Through）：
    # 在进入 Step 1.5 / Step 2 前，若非首段且非共击的换轨按下 eff_on 落入未来 0.002..0.235s 预抢判窗，
    # 且同物理键 k 在 <=350ms 前刚有一条非尾滑前驱段、期间无必须由键 k 独立触发的音符或尾滑约束，
    # 则直接将前驱段延续合并至该段终点，彻底消除多余抬键与重按 down 沿！
    if raw_slide_recs:
        _r2_tap_buckets: dict[int, list[tuple[int, ...]]] = {}
        for tp in chart.taps:
            if tp.is_damage:
                continue
            bk = int(round(tp.time_s * 1000.0))
            _r2_tap_buckets.setdefault(bk, []).append(keys_for_span(float(tp.lane), float(tp.right)))
        _r2_tap_groups: list[tuple[float, list[tuple[int, ...]]]] = [
            (bk / 1000.0, ks_list) for bk, ks_list in sorted(_r2_tap_buckets.items())
        ]
        _r2_tap_times = [g[0] for g in _r2_tap_groups]

        def _tap_requires_key(key_k: int, t_lo: float, t_hi: float) -> bool:
            pos = bisect.bisect_right(_r2_tap_times, t_lo)
            n_g = len(_r2_tap_groups)
            while pos < n_g and _r2_tap_times[pos] < t_hi:
                grp = _r2_tap_groups[pos][1]
                with_k = [tks for tks in grp if key_k in tks]
                if with_k:
                    # 任一单键仅覆盖 k，或去掉 k 后可用键不足以分配同拍全部音符 -> 必须保留 k 独立触发
                    if any(len(tks) == 1 for tks in with_k):
                        return True
                    alt_union = {alt_k for tks in with_k for alt_k in tks if alt_k != key_k}
                    if len(alt_union) < len(with_k):
                        return True
                    all_alt_union = {alt_k for tks in grp for alt_k in tks if alt_k != key_k}
                    if len(all_alt_union) < len(grp):
                        return True
                pos += 1
            return False

        merged_away_recs: set[int] = set()
        ordered_rec_indices = sorted(range(len(raw_slide_recs)), key=lambda i: (float(raw_slide_recs[i][2]), i))
        for idx in ordered_rec_indices:
            if idx in merged_away_recs:
                continue
            rec = raw_slide_recs[idx]
            if rec[7] or rec[9] is not None:  # is_start_seg or cohit_tap_t
                continue
            r_sidx, rk = int(rec[0]), int(rec[1])
            r_on, r_off, r_fe, r_nt1 = float(rec[2]), float(rec[3]), bool(rec[4]), float(rec[6])
            # 已被同键更早重叠段覆盖时本身不产生新 down 沿
            if any(
                o_idx != idx
                and o_idx not in merged_away_recs
                and int(orec[1]) == rk
                and float(orec[2]) <= r_on - 1e-6
                and r_on <= float(orec[3]) + 0.004
                for o_idx, orec in enumerate(raw_slide_recs)
            ):
                continue
            # 若即将与 ±15ms 精确 Tap 共击合并（slide_switch_tap），保留 down 沿给 Step 2
            if any(
                owner_si < 0 and abs(ht - r_on) <= 0.015 and rk in ek
                for ht, ek, _nk10, _nk12, owner_si in future_hit_keys
            ):
                continue
            hits_future = any(
                owner_si != r_sidx
                and 0.002 < (ht - r_on) <= 0.235 + 1e-6
                and (rk in ek or rk in nk10 or rk in nk12)
                for ht, ek, nk10, nk12, owner_si in future_hit_keys
            )
            if not hits_future:
                continue

            # 查找同键最近前驱（优先同条长条，也允许紧邻前一条长条），间隔 <= 350ms 且非 flick_end
            cand_prevs: list[tuple[int, float, int]] = []
            for p_idx, prec in enumerate(raw_slide_recs):
                if p_idx == idx or p_idx in merged_away_recs or int(prec[1]) != rk:
                    continue
                if prec[4]:  # prev is_flick_end -> 绝不破坏尾滑精确抬键
                    continue
                p_off = float(prec[3])
                gap_s = r_on - p_off
                if 0.0 < gap_s <= 0.35 + 1e-6:
                    same_slide_rank = 0 if int(prec[0]) == r_sidx else 1
                    cand_prevs.append((same_slide_rank, gap_s, p_idx))
            if not cand_prevs:
                continue
            cand_prevs.sort()

            chosen_p_idx = -1
            for _sr, _gap, p_idx in cand_prevs:
                p_off = float(raw_slide_recs[p_idx][3])
                t_lo, t_hi = p_off - 0.005, r_on + 0.005
                # 期间不可有同键上的其他未合并滑条段（特别是另一长条 HOLD_START）
                if any(
                    o_idx not in (idx, p_idx)
                    and o_idx not in merged_away_recs
                    and int(orec[1]) == rk
                    and float(orec[2]) < t_hi
                    and float(orec[3]) > t_lo
                    for o_idx, orec in enumerate(raw_slide_recs)
                ):
                    continue
                # 期间不可有 flick_end_reserved 占用键 k
                if any(fk == rk and t_lo <= ft <= t_hi for fk, ft in flick_end_reserved):
                    continue
                # 期间不可有必须由键 k 独立触发的真实 Tap/Flick
                if _tap_requires_key(rk, t_lo, t_hi):
                    continue
                chosen_p_idx = p_idx
                break

            if chosen_p_idx >= 0:
                prev_same = raw_slide_recs[chosen_p_idx]
                if r_fe:
                    prev_same[3] = r_off
                    prev_same[6] = r_nt1
                    prev_same[4] = True
                elif r_off > float(prev_same[3]):
                    prev_same[3] = r_off
                    prev_same[6] = max(float(prev_same[6]), r_nt1)
                occupied_intervals.append((rk, float(prev_same[2]), float(prev_same[3]), bool(prev_same[4])))
                merged_away_recs.add(idx)
                for orec in raw_slide_recs:
                    if orec[8] == idx:
                        orec[8] = chosen_p_idx

        if merged_away_recs:
            old_to_new: dict[int, int] = {}
            new_recs: list[list[Any]] = []
            for old_i, rec in enumerate(raw_slide_recs):
                if old_i in merged_away_recs:
                    continue
                old_to_new[old_i] = len(new_recs)
                new_recs.append(rec)
            for rec in new_recs:
                if rec[8] is not None:
                    rec[8] = old_to_new.get(int(rec[8]))
            raw_slide_recs = new_recs
            total_slide_switches = max(0, total_slide_switches - len(merged_away_recs))

    # 1.5 识别所有会真正产生新 KeyDown 边沿的 slide_switch（未被同键更早/重叠长条覆盖），
    #     用于与 ±22ms 内重叠宽 Tap/Flick 执行「1 键两用」同瞬共击合并，杜绝多余 KeyDown 抢吃下一拍 BAD FAST
    fresh_switch_indices: list[int] = []
    for idx, rec in enumerate(raw_slide_recs):
        if rec[7]:  # is_start_seg
            continue
        rk, r_on = int(rec[1]), float(rec[2])
        already_held = False
        for o_idx, orec in enumerate(raw_slide_recs):
            if o_idx == idx or int(orec[1]) != rk:
                continue
            if float(orec[2]) <= r_on - 1e-6 and r_on <= float(orec[3]) + 0.004:
                already_held = True
                break
        if not already_held:
            fresh_switch_indices.append(idx)

    # 2. 为所有 Tap / Flick 分配互不冲突的 6 键（先与 ±22ms 内覆盖该 Tap 判定箱的 slide_switch 1-to-1 共击合并）
    tap_groups: dict[int, list[TapNote]] = {}
    for tap in chart.taps:
        if tap.is_damage:
            continue
        bucket = int(round(tap.time_s * 1000.0))
        tap_groups.setdefault(bucket, []).append(tap)

    tap_assignments: list[tuple[float, int, str]] = []
    used_switch_recs: set[int] = set()
    slide_tap_merges = 0
    # 每键原始占用事件：(t_on, t_off, down_reason, up_reason, note_t_on, note_t_off, is_flick_end, is_hold)
    per_key_spans: list[list[tuple[float, float, str, str, float, float, bool, bool]]] = [
        [] for _ in range(NUM_PC_KEYS)
    ]

    # 预构建按时间排序的全谱真音符索引（TAP/FLICK/HOLD_START），供 Step 2 避让未来 0..215ms 精确/±1.2 邻键判定箱
    all_real_hits: list[tuple[float, tuple[int, ...], tuple[int, ...], bool]] = []
    for tp in chart.taps:
        if tp.is_damage:
            continue
        l12, r12 = float(tp.lane), float(tp.right)
        ek = keys_for_span(l12, r12)
        nk = tuple(k for k in keys_for_span(max(0.0, l12 - 1.2), min(12.0, r12 + 1.2)) if k not in ek)
        all_real_hits.append((tp.time_s, ek, nk, bool(tp.is_flick)))
    for s_h in chart.slides:
        l12, r12 = float(s_h.start.lane), float(s_h.start.right)
        ek = keys_for_span(l12, r12)
        nk = tuple(k for k in keys_for_span(max(0.0, l12 - 1.2), min(12.0, r12 + 1.2)) if k not in ek)
        all_real_hits.append((s_h.start_time_s, ek, nk, False))
    all_real_hits.sort(key=lambda x: x[0])
    all_real_hit_times = [x[0] for x in all_real_hits]

    # 追踪近 25ms 已触发的真实按键（含长条起手与前序 Tap/Flick），防止错拍阶梯连撞同一物理键（如 VOICE 10ms 阶梯）
    recent_real_keys: list[tuple[float, int]] = [
        (float(rec[2]), int(rec[1])) for rec in raw_slide_recs if rec[7]
    ]

    for _bucket, tlist in sorted(tap_groups.items()):
        t_ref = tlist[0].time_s
        # 先按宽度从小到大尝试 1-to-1 同瞬共击合并（|t_tap - eff_on| <= 22ms）
        remaining_taps: list[TapNote] = []
        cohit_keys: set[int] = set()
        for tp in sorted(tlist, key=lambda x: (x.width, x.lane)):
            tks = keys_for_span(float(tp.lane), float(tp.right))
            best_sw_idx = -1
            best_rank: tuple[int, float, float] | None = None
            for sw_idx in fresh_switch_indices:
                if sw_idx in used_switch_recs:
                    continue
                rec = raw_slide_recs[sw_idx]
                sw_k = int(rec[1])
                if sw_k not in tks or sw_k in cohit_keys:
                    continue
                # 若该换轨段为尾滑终点且距抬键不足 min_hold_safe (10ms)（如 Lethal Dose 19.800s tp == t_end），
                # 禁止合并为 slide_switch_tap，以免被 Step 3 向前拉偏真实音符按下时刻或破坏尾滑释放！
                if rec[4] and (float(rec[3]) - tp.time_s) < 0.010 - 1e-6:
                    continue
                sw_on = float(rec[2])
                dt = abs(tp.time_s - sw_on)
                if dt <= 0.022 + 1e-9:
                    # 若向后对齐至 tp.time_s 会将换轨按下推迟超过该段起点 nt0 + 12ms（如阶梯瞬移后贴条单键 m0014 S42/S74），
                    # 仅当前驱键 prev_k 在 tp.time_s 处仍实际覆盖滑轨时才允许合并，严禁挖出长条断档！
                    if tp.time_s > float(rec[5]) + 0.012:
                        p_idx_chk = rec[8]
                        if p_idx_chk is None:
                            continue
                        p_k_chk = int(raw_slide_recs[p_idx_chk][1])
                        l_chk, r_chk = chart.slides[int(rec[0])].span_at_beat(chart.time_to_beat(tp.time_s))
                        if p_k_chk not in keys_for_span(l_chk, r_chk):
                            continue
                    # 优先合并原本会在 tp.time_s 之前抢按的 switch（避免留下提前 15ms 的未合并按键抢吃 tp），
                    # 再按重叠度更高与时差更小排序
                    is_early = 0 if sw_on <= tp.time_s + 0.002 else 1
                    ov = key_overlap(float(tp.lane), float(tp.right), sw_k)
                    rank = (is_early, -ov, dt)
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        best_sw_idx = sw_idx
            if best_sw_idx >= 0:
                rec = raw_slide_recs[best_sw_idx]
                sw_k = int(rec[1])
                used_switch_recs.add(best_sw_idx)
                cohit_keys.add(sw_k)
                # 将换轨按下精确对齐至 tp.time_s（0ms PERFECT 共击），并确保前段持按延伸覆盖交接重叠
                rec[2] = tp.time_s
                if not rec[4]:  # not flick_end
                    rec[3] = max(float(rec[3]), tp.time_s + 0.014)
                prev_idx = rec[8]
                if prev_idx is not None:
                    prev_rec = raw_slide_recs[prev_idx]
                    if not prev_rec[4]:
                        s_ref = chart.slides[int(prev_rec[0])]
                        prev_limit = max(
                            float(prev_rec[3]),
                            s_ref.end_time_s if s_ref.has_flick_end else (s_ref.end_time_s + normal_hold_tail_margin_s),
                        )
                        prev_rec[3] = min(prev_limit, max(float(prev_rec[3]), tp.time_s + handover_overlap_s))
                rec[9] = tp.time_s  # cohit_tap_t
                tap_assignments.append((tp.time_s, sw_k, "slide_tap_merge"))
                recent_real_keys.append((tp.time_s, sw_k))
                slide_tap_merges += 1
            else:
                remaining_taps.append(tp)

        if not remaining_taps:
            continue
        busy = {
            int(rec[1])
            for rec in raw_slide_recs
            if float(rec[2]) - 0.030 <= t_ref <= float(rec[3]) + 0.015
        } | cohit_keys
        recent = {
            rk for rt, rk in recent_real_keys if 0.001 < (t_ref - rt) <= 0.025 + 1e-6
        }

        # 为具有 >=2 个核心候选键（ov >= 1.5）的宽音符计算未来 (2ms, 215ms] 近邻音符 ek/nk 避让代价：
        # - 高速连续 FLICK（<=65ms）：对落入下颗 ek/nk 的键施加强惩罚（+18.0/+12.0）；
        # - 普通 TAP/FLICK：对落入未来 (2ms, 215ms] 音符 ek/nk 的键施加适度惩罚（+8.0/+5.0，严格小于 busy +12.0）；
        # - 非核心边缘键（ov < 1.5）赋予不低于核心键最大偏置的底线，绝不因未来偏置牺牲满覆盖度选到擦边键！
        extra_costs: list[dict[int, float]] = []
        hi_start = bisect.bisect_right(all_real_hit_times, t_ref + 0.002)
        for tp in remaining_taps:
            l12, r12 = float(tp.lane), float(tp.right)
            cands = keys_for_span(l12, r12)
            core_cands = [k for k in cands if key_overlap(l12, r12, k) >= 1.5 - 1e-6]
            if len(core_cands) < 2:
                extra_costs.append({})
                continue
            pen: dict[int, float] = {k: 0.0 for k in core_cands}
            hit_cnt: dict[int, int] = {k: 0 for k in core_cands}
            j = hi_start
            n_hits = len(all_real_hits)
            while j < n_hits:
                ht, ek, nk, h_is_flick = all_real_hits[j]
                dt_h = ht - tp.time_s
                if dt_h > 0.215 + 1e-6:
                    break
                if dt_h > 0.002:
                    fast_flk = bool(tp.is_flick and h_is_flick and dt_h <= 0.065 + 1e-6)
                    for ck in core_cands:
                        if ck in ek:
                            p_val = 18.0 if fast_flk else 8.0
                            if p_val > pen[ck]:
                                pen[ck] = p_val
                            hit_cnt[ck] += 1
                        elif ck in nk:
                            p_val = 12.0 if fast_flk else 5.0
                            if p_val > pen[ck]:
                                pen[ck] = p_val
                            hit_cnt[ck] += 1
                j += 1
            for ck in core_cands:
                if hit_cnt[ck] > 1:
                    # 微调区分命中次数，同时确保普通 TAP/FLICK 偏置严格 < busy_keys (12.0)
                    cap = 19.5 if pen[ck] >= 12.0 else 9.5
                    pen[ck] = min(cap, pen[ck] + 0.25 * (hit_cnt[ck] - 1))
            max_core_pen = max(pen.values())
            min_core_pen = min(pen.values())
            if max_core_pen > min_core_pen + 1e-9:
                # 保护非核心擦边键（ov < 1.5）：不得因未来避让偏置反超核心满覆盖键
                for k_c in cands:
                    if k_c not in pen:
                        pen[k_c] = max_core_pen
                extra_costs.append(pen)
            else:
                extra_costs.append({})

        spans = [(float(tp.lane), float(tp.right)) for tp in remaining_taps]
        assigned = _assign_distinct_keys(
            spans,
            busy_keys=busy,
            recent_keys=recent,
            extra_key_costs=extra_costs,
        )
        for tp, k in zip(remaining_taps, assigned):
            kind = "flick" if tp.is_flick else "tap"
            tap_assignments.append((tp.time_s, k, kind))
            recent_real_keys.append((tp.time_s, k))
            per_key_spans[k].append(
                (tp.time_s, tp.time_s + tap_hold_s, kind, f"{kind}_up", tp.time_s, tp.time_s, False, False)
            )

    # Step 2.5：若某条原本预留给同瞬共击合并的 slide_switch 未被任何 Tap 匹配（例如该 Tap 已被另一条换轨吃掉），
    # 绝不允许其保留提前 15ms 的 eff_on 撞进 0..22ms 盲区抢判！将其安全收敛至 t0 / ht 之后
    for rec in raw_slide_recs:
        if rec[7] or rec[9] is not None:  # is_start_seg or already co-hit merged
            continue
        r_sidx, rk = int(rec[0]), int(rec[1])
        r_on, r_off, r_t0, r_t1 = float(rec[2]), float(rec[3]), float(rec[5]), float(rec[6])
        if r_on < r_t0 - 1e-6:
            new_on = r_on
            for ht, ek, nk10, nk12, owner_si in future_hit_keys:
                if owner_si == r_sidx:
                    continue
                dt_hit = ht - new_on
                if 0.002 < dt_hit <= 0.022 and (rk in ek or rk in nk10 or rk in nk12):
                    safe_on = min(max(r_t0, ht + 0.001), max(r_t0, r_t1 - 0.004))
                    if safe_on > new_on:
                        new_on = safe_on
            if new_on > r_on:
                rec[2] = new_on
                if r_off <= new_on + 0.008:
                    rec[3] = new_on + (0.010 if not rec[4] else max(0.004, r_t1 - new_on))
                prev_idx = rec[8]
                if prev_idx is not None:
                    prev_rec = raw_slide_recs[prev_idx]
                    if not prev_rec[4]:
                        s_ref = chart.slides[int(prev_rec[0])]
                        prev_limit = max(
                            float(prev_rec[3]),
                            s_ref.end_time_s if s_ref.has_flick_end else (s_ref.end_time_s + normal_hold_tail_margin_s),
                        )
                        prev_rec[3] = min(prev_limit, max(float(prev_rec[3]), new_on + handover_overlap_s))

    for s_idx, k, eff_on, eff_off, is_flick_end, nt0, nt1, is_start_seg, _prev_idx, cohit_t in raw_slide_recs:
        if is_start_seg:
            d_reason = "hold_start"
        elif cohit_t is not None:
            d_reason = "slide_switch_tap"
        else:
            d_reason = "slide_switch"
        u_reason = "hold_flick_end" if is_flick_end else "hold_end"
        per_key_spans[int(k)].append(
            (float(eff_on), float(eff_off), d_reason, u_reason, float(nt0), float(nt1), bool(is_flick_end), True)
        )

    # 3. 每键独立时间线归并与防冲突裁剪：
    #    - 并发长条覆盖同一物理键时自动合并持按（避免前一条松手打断后一条）；
    #    - 任意新按（tap/flick/hold_start/slide_switch_tap）到来前，确保上一条已在 >= same_key_gap_s 前抬键；
    #    - 尾滑长条（is_flick_end=True）严格按精确 t_end 抬键。
    actions: list[KeyAction] = []
    retrigger_clamps = 0
    merged_overlaps = 0
    merged_real_notes = 0

    for k in range(NUM_PC_KEYS):
        spans_k = sorted(per_key_spans[k], key=lambda x: (x[0], 0 if not x[7] else 1, x[1]))
        if not spans_k:
            continue

        # 合并与安全帧门限（跨越 120 FPS 游戏单帧 8.33ms，杜绝 Unity 吞键）：
        #   - 最小有效按下时长 >= 10ms，最小抬键间隔 >= 9ms；
        #   - 使用最小堆按 t_on 严格单调推进：任何因保护 flick_end 而拆出的未来续段重新入堆排序，
        #     数学上彻底杜绝乱序压入导致的 DOUBLE_DOWN / STRAY_UP（D_conflicts 恒为 0）！
        min_hold_safe = 0.010
        min_gap_safe = max(0.009, min(same_key_gap_s, 0.009))
        heap: list[tuple[float, int, float, int, tuple[Any, ...]]] = []
        seq_id = 0
        for item in spans_k:
            heapq.heappush(heap, (float(item[0]), 0 if not item[7] else 1, float(item[1]), seq_id, item))
            seq_id += 1

        def _push_cont(c_on: float, c_off: float, c_u: str, c_nt0: float, c_nt1: float, c_fe: bool) -> None:
            nonlocal seq_id
            if c_off >= c_on + min_hold_safe:
                c_item = (c_on, c_off, "slide_switch", c_u, c_nt0, c_nt1, c_fe, True)
                heapq.heappush(heap, (c_on, 1, c_off, seq_id, c_item))
                seq_id += 1

        resolved: list[list[Any]] = []
        while heap:
            _h0, _h1, _h2, _h3, item = heapq.heappop(heap)
            t_on, t_off, d_reason, u_reason, nt_on, nt_off, is_fe, is_hold = item
            # 保障单段自身按下时长 >= 10ms：仅纯 slide_switch 允许为保尾滑释放点向前微扩 t_on；
            # 真实音符（tap/flick/hold_start/slide_switch_tap）严禁向前拉偏 >2ms（如 Lethal Dose 19.800s）
            if t_off - t_on < min_hold_safe:
                if (
                    is_fe
                    and d_reason == "slide_switch"
                    and (not resolved or (t_off - min_hold_safe) >= resolved[-1][1] + min_gap_safe)
                ):
                    t_on = t_off - min_hold_safe
                else:
                    t_off = t_on + min_hold_safe

            if not resolved:
                resolved.append([t_on, t_off, d_reason, u_reason, nt_on, nt_off, is_fe, is_hold])
                continue
            prev = resolved[-1]

            # 1) 同物理键极近起手合并（<= 12ms）严格门控：
            #    严禁把两颗独立真音符（tap / flick / 不同时刻的 hold_start）合并吞掉！
            #    仅允许 2 种合法场景：
            #      (a) 至少一方是纯 slide_switch（非音符判定）；
            #      (b) 双方均是 hold_start 且时间差 <= 2ms（同毫秒叠放的艺术扇形长条起手，如 SUPERNOVA / TAKO）
            if (t_on - prev[0]) <= 0.012 + 1e-9:
                is_art_fan_hold = (
                    prev[2] == "hold_start"
                    and d_reason == "hold_start"
                    and abs(t_on - prev[0]) <= 0.002 + 1e-9
                )
                can_merge = (prev[2] == "slide_switch") or (d_reason == "slide_switch") or is_art_fan_hold
                if can_merge:
                    if prev[2] == "slide_switch" and d_reason != "slide_switch":
                        prev[0] = t_on
                        prev[2] = d_reason
                        prev[4] = nt_on
                    if prev[6]:
                        # prev 有精确尾滑：若新段真实终点 nt_off <= prev[5] + 4ms（仅因普通长条 +35ms 余量显得更长），
                        # 直接在精确 prev[1] 处释放尾滑满足两者；若确实更晚，则将余段重新入堆在 prev[1]+gap 后续按！
                        if t_off <= prev[1] + 0.004 or ((not is_fe) and nt_off <= prev[5] + 0.004):
                            merged_overlaps += 1
                            continue
                        _push_cont(prev[1] + min_gap_safe, t_off, u_reason, nt_on, nt_off, is_fe)
                        merged_overlaps += 1
                        continue
                    if is_fe and prev[5] <= nt_off + 0.004 and t_off >= prev[0] + min_hold_safe:
                        # prev 为无尾判普通长条且其真实终点 <= 新尾滑终点：采纳精确尾滑释放点
                        prev[1] = t_off
                        prev[3] = u_reason
                        prev[5] = nt_off
                        prev[6] = True
                    elif t_off > prev[1] + 0.004:
                        prev[1] = t_off
                        prev[3] = u_reason
                        prev[5] = nt_off
                        prev[6] = is_fe
                    elif is_fe and abs(t_off - prev[1]) <= 0.004:
                        prev[1] = max(prev[0] + min_hold_safe, t_off)
                        prev[3] = u_reason
                        prev[5] = nt_off
                        prev[6] = True
                    prev[7] = bool(prev[7] or is_hold)
                    merged_overlaps += 1
                    continue

            # 2) 纯 slide_switch 落在旧区间内（无论 prev 是否为精确尾滑，均绝不可落入规则 4 腰斩 prev！）
            if d_reason == "slide_switch" and t_on <= prev[1] + 0.004:
                if prev[6]:
                    if t_off <= prev[1] + 0.004 or ((not is_fe) and nt_off <= prev[5] + 0.004):
                        merged_overlaps += 1
                        continue
                    _push_cont(prev[1] + min_gap_safe, t_off, u_reason, nt_on, nt_off, is_fe)
                    merged_overlaps += 1
                    continue
                if is_fe and prev[5] <= nt_off + 0.004 and t_off >= prev[0] + min_hold_safe:
                    prev[1] = t_off
                    prev[3] = u_reason
                    prev[5] = nt_off
                    prev[6] = True
                elif t_off > prev[1] + 0.004:
                    prev[1] = t_off
                    prev[3] = u_reason
                    prev[5] = nt_off
                    prev[6] = is_fe
                elif is_fe and abs(t_off - prev[1]) <= 0.004:
                    prev[1] = max(prev[0] + min_hold_safe, t_off)
                    prev[3] = u_reason
                    prev[5] = nt_off
                    prev[6] = True
                merged_overlaps += 1
                continue

            # 3) 若前段仅为纯 slide_switch 短过渡且距新音符不足 min_hold_safe + min_gap_safe (19ms)，
            #    直接将其吸收进新音符（避免产生 <10ms 的无意义换轨残片 + <9ms 抬键间隔）
            if prev[2] == "slide_switch" and (t_on - prev[0]) < (min_hold_safe + min_gap_safe) and not prev[6]:
                prev_keep_tail = prev[1] > t_off + 0.004
                prev[0] = t_on
                prev[1] = max(t_off, prev[1], t_on + min_hold_safe)
                prev[2] = d_reason
                prev[4] = nt_on
                if not prev_keep_tail:
                    prev[3] = u_reason
                    prev[5] = nt_off
                    prev[6] = is_fe
                prev[7] = bool(prev[7] or is_hold)
                merged_overlaps += 1
                continue

            # 4) 需要独立 KeyDown 边沿：裁剪前一条结束时刻，保证 >= min_hold_safe (10ms) 且 >= min_gap_safe (9ms)；
            #    若被裁剪的是活跃长条且原终点晚于新段 t_off，新段必须继承并延续剩余尾巴（绝不丢尾断档或留假尾滑！）
            max_prev_off = t_on - same_key_gap_s
            if prev[1] > max_prev_off:
                prev_orig_off = float(prev[1])
                prev_orig_u_reason = str(prev[3])
                prev_orig_nt_off = float(prev[5])
                prev_orig_is_fe = bool(prev[6])
                prev_was_hold = bool(prev[7])

                avail = t_on - prev[0]
                if avail >= (0.012 + same_key_gap_s) and not prev[7]:
                    min_hold = 0.012
                else:
                    min_hold = min_hold_safe
                clamped_off = max(prev[0] + min_hold, max_prev_off)
                # 若刚好介于 min_hold_safe+min_gap_safe 与 min_hold+same_key_gap_s 之间，优先保 t_on 零偏移
                if clamped_off > t_on - min_gap_safe and avail >= (min_hold_safe + min_gap_safe):
                    clamped_off = t_on - min_gap_safe
                prev[1] = clamped_off
                if (prev_orig_off - clamped_off) > 0.010 or not prev[6]:
                    prev[3] = "retrigger_gap"
                    prev[6] = False
                if t_on < clamped_off + min_gap_safe:
                    t_on = clamped_off + min_gap_safe
                    t_off = max(t_off, t_on + min_hold_safe)
                if prev_was_hold and prev_orig_off > t_off + 0.004:
                    if is_fe and prev_orig_nt_off > nt_off + 0.004:
                        # 新段自身有更早的精确尾滑终点：先保新段尾滑释放，再把旧长条剩余尾巴入堆续接
                        resolved.append([t_on, t_off, d_reason, u_reason, nt_on, nt_off, is_fe, is_hold])
                        _push_cont(t_off + min_gap_safe, prev_orig_off, prev_orig_u_reason, nt_on, prev_orig_nt_off, prev_orig_is_fe)
                        retrigger_clamps += 1
                        continue
                    if not (is_fe and prev_orig_nt_off <= nt_off + 0.004):
                        t_off = prev_orig_off
                        u_reason = prev_orig_u_reason
                        nt_off = prev_orig_nt_off
                        is_fe = prev_orig_is_fe
                        is_hold = True
                elif prev_was_hold and prev_orig_is_fe and abs(prev_orig_off - t_off) <= 0.004:
                    t_off = max(t_on + min_hold_safe, prev_orig_off)
                    u_reason = prev_orig_u_reason
                    nt_off = prev_orig_nt_off
                    is_fe = True
                    is_hold = True
                retrigger_clamps += 1
            resolved.append([t_on, t_off, d_reason, u_reason, nt_on, nt_off, is_fe, is_hold])

        for seg in resolved:
            t_on, t_off, d_reason, u_reason, nt_on, nt_off, is_fe, _is_hold = seg
            actions.append(KeyAction(time_s=t_on, key=k, op="down", reason=d_reason, note_time_s=nt_on, is_flick_end=False))
            actions.append(KeyAction(time_s=t_off, key=k, op="up", reason=u_reason, note_time_s=nt_off, is_flick_end=is_fe))

    actions.sort(key=lambda a: (a.time_s, 0 if a.op == "up" else 1, a.key))
    return ChartPlan(
        music_id=chart.music_id,
        difficulty=chart.difficulty,
        actions=actions,
        tap_assignments=tap_assignments,
        slide_segments=[(int(r[0]), int(r[1]), float(r[2]), float(r[3]), bool(r[4])) for r in raw_slide_recs],
        stats={
            "taps": len(tap_assignments),
            "slides": len(chart.slides),
            "slide_switches": total_slide_switches,
            "bridge_keys_added": bridge_keys_added,
            "slide_tap_merges": slide_tap_merges,
            "retrigger_clamps": retrigger_clamps,
            "merged_overlaps": merged_overlaps,
            "merged_real_notes": merged_real_notes,
            "total_actions": len(actions),
        },
    )


_HUMANIZE_SAFE_REASONS = frozenset(("tap",))
_HUMANIZE_SAFE_UP_REASONS = frozenset(("tap_up", "tap"))
_HUMANIZE_SLIDE_GUARD_REASONS = frozenset(("slide_switch", "slide_switch_tap", "hold_flick_end", "hold_start"))


def apply_humanize_to_plan(
    plan: ChartPlan | TouchChartPlan,
    *,
    count: int,
    min_ms: float = 28.0,
    max_ms: float = 42.0,
    skip_opening_s: float = 10.0,
    rng: random.Random | None = None,
) -> tuple[Any, dict[str, Any]]:
    """纯函数：从 ``ChartPlan`` / ``TouchChartPlan`` 中随机挑选最多 ``count`` 颗安全孤立普通单键施加 ``±[min_ms, max_ms]`` 偏移。

    安全不变量：
    - 绝不原地修改入参 ``plan``，便于 ``--loop`` 连续多局每局独立重新抽签；
    - 仅挑选 ``reason == "tap"`` 且同键紧邻配对 ``down/up`` 的普通单键（排除所有 ``flick`` 上滑、长条/换轨/尾滑/短连按）；
    - 跳过开头保护窗（默认首拍后 ``10.0s`` 内的所有音符，即 ``note_time_s <= first_note_time_s + skip_opening_s``）；
    - 跨键滑条保护：``[down.time_s, up.time_s]`` 前后 ``0.15s`` 内，同键或邻键 ``k ± 1`` 存在滑条/长条关键事件则排除；
    - 贪心动态防撞：实时校验已偏移邻居区间，保证同键前后间隔严格 ``>= 18ms`` 且 ``new_down >= 0.0``；
    - 输出 ``actions`` 按 ``(time_s, 0 if op == 'up' else 1, key)`` 重新稳定排序。
    """
    if isinstance(plan, TouchChartPlan):
        return apply_humanize_to_touch_plan(
            plan,
            count=count,
            min_ms=min_ms,
            max_ms=max_ms,
            skip_opening_s=skip_opening_s,
            rng=rng,
        )
    try:
        req_count = max(0, min(500, int(count)))
    except (TypeError, ValueError):
        req_count = 0
    try:
        lo_ms = float(min_ms)
    except (TypeError, ValueError):
        lo_ms = 0.0
    try:
        hi_ms = float(max_ms)
    except (TypeError, ValueError):
        hi_ms = 0.0
    try:
        opening_guard_s = float(skip_opening_s)
    except (TypeError, ValueError):
        opening_guard_s = 10.0
    opening_guard_s = max(0.0, opening_guard_s if math.isfinite(opening_guard_s) else 10.0)
    lo_ms = max(0.0, min(120.0, lo_ms if math.isfinite(lo_ms) else 0.0))
    hi_ms = max(0.0, min(120.0, hi_ms if math.isfinite(hi_ms) else 0.0))
    if lo_ms > hi_ms:
        lo_ms, hi_ms = hi_ms, lo_ms

    if req_count <= 0 or hi_ms <= 0.0 or not plan.actions:
        return plan, {
            "applied": 0,
            "requested": req_count,
            "candidates": 0,
            "fast": 0,
            "slow": 0,
            "min_ms": lo_ms,
            "max_ms": hi_ms,
        }

    # 1. 计算开局首拍时刻与各键滑条/长条保护事件表
    down_note_times = [a.note_time_s for a in plan.actions if a.op == "down"]
    first_note_time_s = min(down_note_times) if down_note_times else min(a.note_time_s for a in plan.actions)

    slide_guard_times: list[list[float]] = [[] for _ in range(NUM_PC_KEYS)]
    per_key_actions: list[list[tuple[int, KeyAction]]] = [[] for _ in range(NUM_PC_KEYS)]
    for idx, act in enumerate(plan.actions):
        if 0 <= act.key < NUM_PC_KEYS:
            per_key_actions[act.key].append((idx, act))
            if act.reason in _HUMANIZE_SLIDE_GUARD_REASONS or act.is_flick_end:
                slide_guard_times[act.key].append(act.time_s)
    for k in range(NUM_PC_KEYS):
        slide_guard_times[k].sort()

    def _near_slide_event(key: int, t_lo: float, t_hi: float) -> bool:
        for nk in range(max(0, key - 1), min(NUM_PC_KEYS, key + 2)):
            ts = slide_guard_times[nk]
            if not ts:
                continue
            pos = bisect.bisect_left(ts, t_lo)
            if pos < len(ts) and ts[pos] <= t_hi:
                return True
        return False

    # 2. 按键构建紧邻 down/up 区间表并筛选安全孤立单键候选
    key_intervals: list[list[list[float]]] = [[] for _ in range(NUM_PC_KEYS)]
    # 每个区间对应的原始 action 下标 (down_idx, up_idx)，若存在异常单边事件记 None
    key_seg_indices: list[list[tuple[int, int] | None]] = [[] for _ in range(NUM_PC_KEYS)]
    candidates: list[tuple[int, int]] = []

    for k in range(NUM_PC_KEYS):
        seq = per_key_actions[k]
        i = 0
        n_seq = len(seq)
        while i < n_seq:
            idx_d, act_d = seq[i]
            if act_d.op == "down" and (i + 1) < n_seq and seq[i + 1][1].op == "up":
                idx_u, act_u = seq[i + 1]
                seg_pos = len(key_intervals[k])
                key_intervals[k].append([act_d.time_s, act_u.time_s])
                key_seg_indices[k].append((idx_d, idx_u))

                prev_is_retrigger = i > 0 and seq[i - 1][1].reason == "retrigger_gap"
                is_safe_pair = (
                    act_d.reason in _HUMANIZE_SAFE_REASONS
                    and act_u.reason in _HUMANIZE_SAFE_UP_REASONS
                    and not prev_is_retrigger
                    and not act_d.is_flick_end
                    and not act_u.is_flick_end
                    and act_d.note_time_s > (first_note_time_s + opening_guard_s)
                    and not _near_slide_event(k, act_d.time_s - 0.15, act_u.time_s + 0.15)
                )
                if is_safe_pair:
                    candidates.append((k, seg_pos))
                i += 2
            else:
                # 兜底保留非配对事件边界，避免后续偏移撞上
                key_intervals[k].append([act_d.time_s, act_d.time_s])
                key_seg_indices[k].append(None)
                i += 1

    num_candidates = len(candidates)
    if num_candidates == 0:
        return (
            ChartPlan(
                music_id=plan.music_id,
                difficulty=plan.difficulty,
                actions=list(plan.actions),
                tap_assignments=list(plan.tap_assignments),
                slide_segments=list(plan.slide_segments),
                stats=dict(plan.stats),
            ),
            {
                "applied": 0,
                "requested": req_count,
                "candidates": 0,
                "fast": 0,
                "slow": 0,
                "min_ms": lo_ms,
                "max_ms": hi_ms,
            },
        )

    # 3. 贪心动态防撞抽签
    rand = rng if rng is not None else random.Random()
    rand.shuffle(candidates)

    min_s = lo_ms / 1000.0
    max_s = hi_ms / 1000.0
    guard_gap_s = 0.018
    shifts_by_action_idx: dict[int, float] = {}
    applied = 0
    fast = 0
    slow = 0

    for k, seg_pos in candidates:
        if applied >= req_count:
            break
        pair = key_seg_indices[k][seg_pos]
        if pair is None:
            continue
        cur_down, cur_up = key_intervals[k][seg_pos]
        prev_up = key_intervals[k][seg_pos - 1][1] if seg_pos > 0 else -1e9
        next_down = key_intervals[k][seg_pos + 1][0] if (seg_pos + 1) < len(key_intervals[k]) else 1e9

        first_sign = rand.choice((-1.0, 1.0))
        for sgn in (first_sign, -first_sign):
            mag = rand.uniform(min_s, max_s)
            delta_s = sgn * mag
            new_down = cur_down + delta_s
            new_up = cur_up + delta_s
            if new_down < 0.0:
                continue
            if (new_down - prev_up) < (guard_gap_s + 1e-6):
                continue
            if (next_down - new_up) < (guard_gap_s + 1e-6):
                continue
            key_intervals[k][seg_pos][0] = new_down
            key_intervals[k][seg_pos][1] = new_up
            idx_d, idx_u = pair
            shifts_by_action_idx[idx_d] = delta_s
            shifts_by_action_idx[idx_u] = delta_s
            applied += 1
            if delta_s < 0.0:
                fast += 1
            else:
                slow += 1
            break

    # 4. 生成新 actions 拷贝并稳定重排
    new_actions: list[KeyAction] = []
    for idx, act in enumerate(plan.actions):
        delta_s = shifts_by_action_idx.get(idx)
        if delta_s is not None:
            new_actions.append(replace(act, time_s=act.time_s + delta_s))
        else:
            new_actions.append(act)
    new_actions.sort(key=lambda a: (a.time_s, 0 if a.op == "up" else 1, a.key))

    return (
        ChartPlan(
            music_id=plan.music_id,
            difficulty=plan.difficulty,
            actions=new_actions,
            tap_assignments=list(plan.tap_assignments),
            slide_segments=list(plan.slide_segments),
            stats=dict(plan.stats),
        ),
        {
            "applied": applied,
            "requested": req_count,
            "candidates": num_candidates,
            "fast": fast,
            "slow": slow,
            "min_ms": lo_ms,
            "max_ms": hi_ms,
        },
    )


# ---------------------------------------------------------------------------
# 10 指 12 小格触屏看谱编译器与触屏拟人化（独立于 PC 6 键主链路）
# ---------------------------------------------------------------------------

NUM_TOUCH_FINGERS = 10
_TOUCH_OP_ORDER = {"up": 0, "down": 1, "move": 2}


@dataclass(frozen=True)
class TouchEvent:
    """触屏单步底层事件（基于 12 小格浮点坐标与屏高比例纵向偏移，与分辨率解耦）。"""

    time_s: float  # 相对乐曲 t0 的绝对触发时刻（秒）
    finger: int  # 触屏手指槽位 0..9
    op: str  # "down" | "move" | "up"
    sublane: float  # 12 小格连续横坐标（0.0..12.0，Tap 中心 = lane + 0.5 * width）
    y_offset: float = 0.0  # 相对判定线的纵向偏移（占屏高比例，负值向上，用于上划 flick）
    note_time_s: float = 0.0  # 关联谱面原始判定时刻（秒）
    reason: str = ""  # "tap" | "tap_up" | "flick" | "flick_move" | "flick_up" | "slide_start" | "slide_move" | "slide_end" | "slide_flick_move" | "slide_flick_up"
    note_id: int = -1  # 归属逻辑音符组 ID


@dataclass
class TouchChartPlan:
    """10 指 12 小格触屏演奏计划（所有 Flick 均在编译期展开为多步带时间戳上划事件，执行期零阻塞）。"""

    music_id: str
    difficulty: str
    events: list[TouchEvent]
    note_assignments: list[dict[str, Any]]
    stats: dict[str, int]


def _can_coalesce_stacked_slides(group: list[SlideNote], cand: SlideNote, chart: Chart) -> bool:
    """判定同起手时刻的堆叠装饰长条是否可被单根手指全程无损覆盖（交集宽度 >= 0.5 小格且尾滑兼容）。"""
    t0 = group[0].start_time_s
    if abs(cand.start_time_s - t0) > 0.002:
        return False
    all_s = group + [cand]
    max_end = max(s.end_time_s for s in all_s)
    flicks = [s for s in all_s if s.has_flick_end]
    if flicks:
        ft = flicks[0].end_time_s
        if any(abs(f.end_time_s - ft) > 0.002 for f in flicks):
            return False
        if abs(max_end - ft) > 0.002:
            return False

    sample_times: set[float] = {t0, max_end}
    for s in all_s:
        for pt in s.points:
            if pt.kind != "bezier" and not pt.ignored_geometry:
                sample_times.add(pt.time_s)
    t_cur = t0
    while t_cur <= max_end + 1e-6:
        sample_times.add(min(t_cur, max_end))
        t_cur += 0.015

    for t in sorted(sample_times):
        active = [s for s in all_s if s.start_time_s - 1e-6 <= t <= s.end_time_s + 1e-6]
        if len(active) <= 1:
            continue
        beat = chart.time_to_beat(t)
        il = max(s.span_at_beat(beat)[0] for s in active)
        ir = min(s.span_at_beat(beat)[1] for s in active)
        if ir - il < 0.5 - 1e-6:
            return False
    return True


def _slide_group_center(group: list[SlideNote], chart: Chart, t: float) -> float:
    """计算（单条或堆叠合并后的）长条组在时刻 ``t`` 的 12 小格安全中心位置。"""
    beat = chart.time_to_beat(t)
    if len(group) == 1:
        l12, r12 = group[0].span_at_beat(beat)
        return max(0.0, min(12.0, 0.5 * (l12 + r12)))
    active = [s for s in group if s.start_time_s - 1e-6 <= t <= s.end_time_s + 1e-6]
    if not active:
        active = [max(group, key=lambda s: s.end_time_s)]
    il = max(s.span_at_beat(beat)[0] for s in active)
    ir = min(s.span_at_beat(beat)[1] for s in active)
    if ir >= il:
        return max(0.0, min(12.0, 0.5 * (il + ir)))
    l12, r12 = active[0].span_at_beat(beat)
    return max(0.0, min(12.0, 0.5 * (l12 + r12)))


def _build_slide_sample_times(group: list[SlideNote], t_start: float, t_track_end: float, step_s: float) -> list[float]:
    """生成覆盖全部几何锚点且相邻间隔严格 <= ``step_s`` 的单调采样时刻序列（不含起点 ``t_start``）。"""
    if t_track_end <= t_start + 1e-4:
        return []
    anchors: list[float] = [t_start]
    for s in group:
        for pt in s.points:
            if pt.kind != "bezier" and not pt.ignored_geometry:
                if t_start + 1e-4 < pt.time_s < t_track_end - 1e-4:
                    anchors.append(pt.time_s)
    anchors.append(t_track_end)
    anchors.sort()

    # 去重极近锚点（保留 >= 0.5ms 差异以完整刻画阶梯瞬移）
    dedup: list[float] = [anchors[0]]
    for t in anchors[1:]:
        if t - dedup[-1] >= 0.0005:
            dedup.append(t)
    if dedup[-1] < t_track_end - 1e-6:
        dedup.append(t_track_end)

    out: list[float] = []
    for i in range(len(dedup) - 1):
        ta, tb = dedup[i], dedup[i + 1]
        dt = tb - ta
        n_seg = max(1, int(math.ceil(dt / step_s - 1e-9)))
        for k in range(1, n_seg + 1):
            ts = ta + dt * (k / n_seg)
            if not out or ts - out[-1] >= 0.0003:
                out.append(ts)
    return out


def compile_chart_to_touch(
    chart: Chart,
    *,
    max_fingers: int = NUM_TOUCH_FINGERS,
    tap_hold_s: float = 0.035,
    flick_duration_s: float = 0.042,
    flick_steps: int = 4,
    flick_distance: float = 0.18,
    tap_flick_lead_ms: float = 14.0,
    end_flick_lead_ms: float = 12.0,
    slide_sample_s: float = 0.012,
    normal_slide_release_s: float = 0.015,
    prefer_cooldown_s: float = 0.025,
    min_cooldown_s: float = 0.015,
) -> TouchChartPlan:
    """将结构化 :class:`Chart` 编译为 10 指 12 小格原生触屏异步事件计划。

    核心不变量：
    1. 维护 ``0..max_fingers-1``（默认 10 根）手指池，优先复用冷却 ``>= 25ms`` 的最久空闲手指，绝不抢占长条手指；
    2. Tap 落在 12 小格浮点正中心 ``lane + 0.5 * width``，按住 ``~35ms`` 后抬起；
    3. 单滑（``TapNote.is_flick``）与长条尾滑（``SlideNote.has_flick_end``）在编译期展开为 3~4 步平滑上划
       ``move`` + ``up`` 带时间戳事件序列（支持 ``tap_flick_lead_ms`` / ``end_flick_lead_ms`` 独立微调），
       执行循环零阻塞，绝不拖慢其它并发手指；
    4. 长条（直条/斜滑/贝塞尔弯条/阶梯跳条）按 ``10~15ms`` 步长沿 ``span_at_beat()`` 中心连续 ``move``，
       同拍堆叠装饰多长条自动按空间交集无损合并，普通尾微延 ``~15ms`` 抬起，尾滑无缝衔接上划。
    """
    n_fingers = max(1, min(NUM_TOUCH_FINGERS, int(max_fingers)))
    hold_s = max(0.012, float(tap_hold_s))
    f_dur = max(0.016, float(flick_duration_s))
    f_steps = max(3, min(6, int(flick_steps)))
    f_dist = max(0.04, min(0.35, float(flick_distance)))
    tap_f_lead_s = float(tap_flick_lead_ms) / 1000.0
    end_f_lead_s = float(end_flick_lead_ms) / 1000.0
    s_step = max(0.008, min(0.015, float(slide_sample_s)))
    s_rel = max(0.004, float(normal_slide_release_s))
    pref_cd = max(0.015, float(prefer_cooldown_s))
    hard_cd = max(0.010, min(pref_cd, float(min_cooldown_s)))

    # 1. 合并同起手时刻且全程空间相交的堆叠装饰长条，确保全库并发长条数严格 <= 10
    slide_groups: list[tuple[list[int], list[SlideNote]]] = []
    for s_idx, s in enumerate(chart.slides):
        placed = False
        for idxs, grp in slide_groups:
            if _can_coalesce_stacked_slides(grp, s, chart):
                idxs.append(s_idx)
                grp.append(s)
                placed = True
                break
        if not placed:
            slide_groups.append(([s_idx], [s]))

    # 2. 构建统一逻辑触控任务列表并按起始时刻排序（同时刻长条优先占指，绝不被单键抢占）
    # item: (t_start, priority, center_sublane, note_id, kind, payload)
    tasks: list[tuple[float, int, float, int, str, Any]] = []
    next_note_id = 0

    for idxs, grp in slide_groups:
        t_start = min(s.start_time_s for s in grp)
        t_end = max(s.end_time_s for s in grp)
        has_flick = any(s.has_flick_end for s in grp)
        c0 = _slide_group_center(grp, chart, t_start)
        tasks.append((t_start, 0, c0, next_note_id, "slide_flick" if has_flick else "slide", (idxs, grp, t_start, t_end, has_flick)))
        next_note_id += 1

    for t_idx, tap in enumerate(chart.taps):
        if tap.is_damage:
            continue
        t_down = max(0.0, tap.time_s - tap_f_lead_s) if tap.is_flick else tap.time_s
        tasks.append((t_down, 1, float(tap.center), next_note_id, "flick" if tap.is_flick else "tap", (t_idx, tap, t_down)))
        next_note_id += 1

    tasks.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

    # 3. 10 指池分配器（LRU 优先复用冷却 >= 25ms 手指，绝不抢占长条手指）
    finger_free_at: list[float] = [-1e9] * n_fingers
    finger_is_slide: list[bool] = [False] * n_fingers
    # 记录每根手指最近一次普通 tap 的 (up_event_index, down_time_s)，仅用于极端并发压力下的防重叠兜底
    finger_last_tap: list[tuple[int, float] | None] = [None] * n_fingers

    events: list[TouchEvent] = []
    note_assignments: list[dict[str, Any]] = []
    coalesced_slides = 0
    tap_count = 0
    flick_count = 0
    slide_count = 0
    slide_flick_count = 0
    fallback_short_cd = 0

    def _acquire_finger(t_start: float, is_slide: bool) -> int:
        nonlocal fallback_short_cd
        # Pass 1: 优先冷却 >= 25ms 的最久空闲手指（LRU）
        best_f = -1
        best_free = 1e18
        for f in range(n_fingers):
            if (t_start - finger_free_at[f]) >= pref_cd - 1e-9:
                if finger_free_at[f] < best_free:
                    best_free = finger_free_at[f]
                    best_f = f
        if best_f >= 0:
            return best_f

        # Pass 2: 回退到冷却 >= 15ms 的最久空闲手指
        for f in range(n_fingers):
            if (t_start - finger_free_at[f]) >= hard_cd - 1e-9:
                if finger_free_at[f] < best_free:
                    best_free = finger_free_at[f]
                    best_f = f
        if best_f >= 0:
            fallback_short_cd += 1
            return best_f

        # Pass 3: 极端 10 指高密场景下仅允许略微缩短早期已按够 >=12ms 的普通非滑键 Tap 释放时间，绝不抢占长条
        best_tap_f = -1
        best_tap_down = 1e18
        for f in range(n_fingers):
            if finger_is_slide[f]:
                continue
            info = finger_last_tap[f]
            if info is not None:
                up_idx, d_t = info
                target_up = t_start - hard_cd
                if target_up >= d_t + 0.012 - 1e-9 and d_t < best_tap_down:
                    best_tap_down = d_t
                    best_tap_f = f
        if best_tap_f >= 0:
            up_idx, _ = finger_last_tap[best_tap_f]  # type: ignore[misc]
            new_up_t = t_start - hard_cd
            events[up_idx] = replace(events[up_idx], time_s=new_up_t)
            finger_free_at[best_tap_f] = new_up_t
            fallback_short_cd += 1
            return best_tap_f

        # 最终兜底：选非长条的最早释放手指（若全为长条则选最早释放者）
        non_slide = [f for f in range(n_fingers) if not finger_is_slide[f]]
        pool = non_slide if non_slide else list(range(n_fingers))
        fallback_short_cd += 1
        return min(pool, key=lambda f: finger_free_at[f])

    for _t0, _prio, _c0, nid, kind, payload in tasks:
        if kind in ("tap", "flick"):
            t_idx, tap, t_down = payload
            finger = _acquire_finger(t_down, is_slide=False)
            center = max(0.0, min(12.0, float(tap.center)))
            if kind == "tap":
                tap_count += 1
                t_up = t_down + hold_s
                events.append(
                    TouchEvent(
                        time_s=t_down,
                        finger=finger,
                        op="down",
                        sublane=center,
                        y_offset=0.0,
                        note_time_s=tap.time_s,
                        reason="tap",
                        note_id=nid,
                    )
                )
                up_idx = len(events)
                events.append(
                    TouchEvent(
                        time_s=t_up,
                        finger=finger,
                        op="up",
                        sublane=center,
                        y_offset=0.0,
                        note_time_s=tap.time_s,
                        reason="tap_up",
                        note_id=nid,
                    )
                )
                finger_free_at[finger] = t_up
                finger_is_slide[finger] = False
                finger_last_tap[finger] = (up_idx, t_down)
                note_assignments.append(
                    {
                        "kind": "tap",
                        "tap_index": t_idx,
                        "note_id": nid,
                        "finger": finger,
                        "time_s": tap.time_s,
                        "down_s": t_down,
                        "up_s": t_up,
                        "sublane": center,
                    }
                )
            else:
                flick_count += 1
                t_up = t_down + f_dur
                # 到达最终上划位移后 2ms 立即抬手，杜绝末帧停顿导致上划速度归零
                f_move_span = max(0.012, f_dur - 0.002)
                events.append(
                    TouchEvent(
                        time_s=t_down,
                        finger=finger,
                        op="down",
                        sublane=center,
                        y_offset=0.0,
                        note_time_s=tap.time_s,
                        reason="flick",
                        note_id=nid,
                    )
                )
                for step_k in range(1, f_steps + 1):
                    frac = step_k / float(f_steps)
                    t_mv = t_down + f_move_span * frac
                    events.append(
                        TouchEvent(
                            time_s=t_mv,
                            finger=finger,
                            op="move",
                            sublane=center,
                            y_offset=-f_dist * frac,
                            note_time_s=tap.time_s,
                            reason="flick_move",
                            note_id=nid,
                        )
                    )
                events.append(
                    TouchEvent(
                        time_s=t_up,
                        finger=finger,
                        op="up",
                        sublane=center,
                        y_offset=-f_dist,
                        note_time_s=tap.time_s,
                        reason="flick_up",
                        note_id=nid,
                    )
                )
                finger_free_at[finger] = t_up
                finger_is_slide[finger] = False
                finger_last_tap[finger] = None
                note_assignments.append(
                    {
                        "kind": "flick",
                        "tap_index": t_idx,
                        "note_id": nid,
                        "finger": finger,
                        "time_s": tap.time_s,
                        "down_s": t_down,
                        "up_s": t_up,
                        "sublane": center,
                        "flick_steps": f_steps,
                    }
                )
        else:
            idxs, grp, t_start, t_end, has_flick = payload
            slide_count += len(idxs)
            if len(idxs) > 1:
                coalesced_slides += len(idxs) - 1
            if has_flick:
                slide_flick_count += sum(1 for s in grp if s.has_flick_end)

            finger = _acquire_finger(t_start, is_slide=True)
            c_start = _slide_group_center(grp, chart, t_start)
            events.append(
                TouchEvent(
                    time_s=t_start,
                    finger=finger,
                    op="down",
                    sublane=c_start,
                    y_offset=0.0,
                    note_time_s=t_start,
                    reason="slide_start",
                    note_id=nid,
                )
            )

            if has_flick:
                t_track_end = max(t_start + 0.004, t_end - end_f_lead_s)
                sample_ts = _build_slide_sample_times(grp, t_start, t_track_end, s_step)
                prev_emitted_sublane = c_start
                prev_emitted_t = t_start
                last_sublane = c_start
                last_track_t = t_start
                last_skipped: tuple[float, float] | None = None
                for idx_ts, ts in enumerate(sample_ts):
                    cur_sublane = _slide_group_center(grp, chart, ts)
                    last_sublane = cur_sublane
                    is_final_track = idx_ts == len(sample_ts) - 1
                    # 零位移 slide_move 瘦身：坐标位移 <0.02 且距上次输出 <0.12s 跳过冗余发包（尾滑前若有微小偏移仍准确对齐）
                    if (
                        abs(cur_sublane - prev_emitted_sublane) < 0.02
                        and (ts - prev_emitted_t) < 0.12 - 1e-6
                        and not (is_final_track and abs(cur_sublane - prev_emitted_sublane) >= 1e-4)
                    ):
                        last_skipped = (ts, cur_sublane)
                        continue
                    if (
                        last_skipped is not None
                        and (ts - prev_emitted_t) > s_step + 0.002
                        and last_skipped[0] > prev_emitted_t + 1e-6
                    ):
                        events.append(
                            TouchEvent(
                                time_s=last_skipped[0],
                                finger=finger,
                                op="move",
                                sublane=last_skipped[1],
                                y_offset=0.0,
                                note_time_s=last_skipped[0],
                                reason="slide_move",
                                note_id=nid,
                            )
                        )
                        prev_emitted_sublane = last_skipped[1]
                        prev_emitted_t = last_skipped[0]
                        last_track_t = last_skipped[0]
                    events.append(
                        TouchEvent(
                            time_s=ts,
                            finger=finger,
                            op="move",
                            sublane=cur_sublane,
                            y_offset=0.0,
                            note_time_s=ts,
                            reason="slide_move",
                            note_id=nid,
                        )
                    )
                    prev_emitted_sublane = cur_sublane
                    prev_emitted_t = ts
                    last_track_t = ts
                    last_skipped = None
                # 尾滑终点位置（若采样终点早于 t_end 则直接对齐终点中心平滑上划，到达最终上划位移后 2ms 立即抬手杜绝末帧停顿）
                end_sublane = _slide_group_center(grp, chart, t_end)
                t_flick_base = max(t_track_end, last_track_t)
                f_move_span = max(0.012, f_dur - 0.002)
                for step_k in range(1, f_steps + 1):
                    frac = step_k / float(f_steps)
                    t_mv = t_flick_base + f_move_span * frac
                    mv_sub = last_sublane + (end_sublane - last_sublane) * frac
                    events.append(
                        TouchEvent(
                            time_s=t_mv,
                            finger=finger,
                            op="move",
                            sublane=mv_sub,
                            y_offset=-f_dist * frac,
                            note_time_s=t_end,
                            reason="slide_flick_move",
                            note_id=nid,
                        )
                    )
                t_up = t_flick_base + f_dur
                events.append(
                    TouchEvent(
                        time_s=t_up,
                        finger=finger,
                        op="up",
                        sublane=end_sublane,
                        y_offset=-f_dist,
                        note_time_s=t_end,
                        reason="slide_flick_up",
                        note_id=nid,
                    )
                )
            else:
                sample_ts = _build_slide_sample_times(grp, t_start, t_end, s_step)
                prev_emitted_sublane = c_start
                prev_emitted_t = t_start
                end_sublane = c_start
                last_emitted_t = t_start
                last_skipped = None
                for idx_ts, ts in enumerate(sample_ts):
                    cur_sublane = _slide_group_center(grp, chart, ts)
                    end_sublane = cur_sublane
                    is_final_track = idx_ts == len(sample_ts) - 1
                    if (
                        abs(cur_sublane - prev_emitted_sublane) < 0.02
                        and (ts - prev_emitted_t) < 0.12 - 1e-6
                        and not (is_final_track and abs(cur_sublane - prev_emitted_sublane) >= 1e-4)
                    ):
                        last_skipped = (ts, cur_sublane)
                        continue
                    if (
                        last_skipped is not None
                        and (ts - prev_emitted_t) > s_step + 0.002
                        and last_skipped[0] > prev_emitted_t + 1e-6
                    ):
                        events.append(
                            TouchEvent(
                                time_s=last_skipped[0],
                                finger=finger,
                                op="move",
                                sublane=last_skipped[1],
                                y_offset=0.0,
                                note_time_s=last_skipped[0],
                                reason="slide_move",
                                note_id=nid,
                            )
                        )
                        prev_emitted_sublane = last_skipped[1]
                        prev_emitted_t = last_skipped[0]
                        last_emitted_t = last_skipped[0]
                    events.append(
                        TouchEvent(
                            time_s=ts,
                            finger=finger,
                            op="move",
                            sublane=cur_sublane,
                            y_offset=0.0,
                            note_time_s=ts,
                            reason="slide_move",
                            note_id=nid,
                        )
                    )
                    prev_emitted_sublane = cur_sublane
                    prev_emitted_t = ts
                    last_emitted_t = ts
                    last_skipped = None
                t_up = max(t_end + s_rel, last_emitted_t + 0.004)
                events.append(
                    TouchEvent(
                        time_s=t_up,
                        finger=finger,
                        op="up",
                        sublane=end_sublane,
                        y_offset=0.0,
                        note_time_s=t_end,
                        reason="slide_end",
                        note_id=nid,
                    )
                )

            finger_free_at[finger] = t_up
            finger_is_slide[finger] = True
            finger_last_tap[finger] = None
            for s_idx, s in zip(idxs, grp):
                note_assignments.append(
                    {
                        "kind": "slide_flick" if s.has_flick_end else "slide",
                        "slide_index": s_idx,
                        "note_id": nid,
                        "finger": finger,
                        "start_time_s": s.start_time_s,
                        "end_time_s": s.end_time_s,
                        "up_s": t_up,
                        "has_flick_end": s.has_flick_end,
                        "coalesced_group_size": len(idxs),
                    }
                )

    events.sort(key=lambda e: (e.time_s, _TOUCH_OP_ORDER.get(e.op, 1), e.finger))

    # 统计峰值并发手指数
    active_f: set[int] = set()
    peak_fingers = 0
    for ev in events:
        if ev.op == "down":
            active_f.add(ev.finger)
            if len(active_f) > peak_fingers:
                peak_fingers = len(active_f)
        elif ev.op == "up":
            active_f.discard(ev.finger)

    return TouchChartPlan(
        music_id=chart.music_id,
        difficulty=chart.difficulty,
        events=events,
        note_assignments=note_assignments,
        stats={
            "tap_count": tap_count,
            "flick_count": flick_count,
            "slide_count": slide_count,
            "slide_flick_count": slide_flick_count,
            "coalesced_slides": coalesced_slides,
            "peak_fingers": peak_fingers,
            "fallback_short_cd": fallback_short_cd,
            "total_events": len(events),
        },
    )


_TOUCH_HUMANIZE_SAFE_KINDS = frozenset(("tap",))
_TOUCH_SLIDE_REASONS = frozenset(("slide_start", "slide_move", "slide_end", "slide_flick_move", "slide_flick_up"))


def apply_humanize_to_touch_plan(
    plan: TouchChartPlan,
    *,
    count: int,
    min_ms: float = 28.0,
    max_ms: float = 42.0,
    skip_opening_s: float = 10.0,
    rng: random.Random | None = None,
) -> tuple[TouchChartPlan, dict[str, Any]]:
    """纯函数：对 :class:`TouchChartPlan` 中最多 ``count`` 颗安全孤立普通单键施加 ``±[min_ms, max_ms]`` 偏移。

    安全不变量：
    - 绝不原地修改入参 ``plan``；
    - 仅偏移归属于孤立普通 ``tap``（事件 ``reason in ("tap", "tap_up")``）的完整 ``note_id`` 事件组，绝不触碰任何 ``flick`` 上滑/长条/尾滑；
    - 跳过开头保护窗（默认首拍后 ``10.0s`` 内的所有音符，即 ``note_time_s <= first_note_time_s + skip_opening_s``）；
    - 滑条邻域保护：前后 ``0.15s`` 且横向 ``<= 3.0`` 小格内存在长条事件则跳过；
    - 同指动态防撞：实时校验同指前后事件间隔严格 ``>= 18ms`` 且 ``new_down >= 0.0``。
    """
    try:
        req_count = max(0, min(500, int(count)))
    except (TypeError, ValueError):
        req_count = 0
    try:
        lo_ms = float(min_ms)
    except (TypeError, ValueError):
        lo_ms = 0.0
    try:
        hi_ms = float(max_ms)
    except (TypeError, ValueError):
        hi_ms = 0.0
    try:
        opening_guard_s = float(skip_opening_s)
    except (TypeError, ValueError):
        opening_guard_s = 10.0
    opening_guard_s = max(0.0, opening_guard_s if math.isfinite(opening_guard_s) else 10.0)
    lo_ms = max(0.0, min(120.0, lo_ms if math.isfinite(lo_ms) else 0.0))
    hi_ms = max(0.0, min(120.0, hi_ms if math.isfinite(hi_ms) else 0.0))
    if lo_ms > hi_ms:
        lo_ms, hi_ms = hi_ms, lo_ms

    if req_count <= 0 or hi_ms <= 0.0 or not plan.events:
        return plan, {
            "applied": 0,
            "requested": req_count,
            "candidates": 0,
            "fast": 0,
            "slow": 0,
            "min_ms": lo_ms,
            "max_ms": hi_ms,
        }

    down_note_times = [e.note_time_s for e in plan.events if e.op == "down"]
    first_note_time_s = min(down_note_times) if down_note_times else min(e.note_time_s for e in plan.events)

    # 按 note_id 聚合事件下标，同时构建同指区间表和长条邻域保护索引
    note_event_indices: dict[int, list[int]] = {}
    slide_events: list[tuple[float, float]] = []  # (time_s, sublane)
    for idx, ev in enumerate(plan.events):
        note_event_indices.setdefault(ev.note_id, []).append(idx)
        if ev.reason in _TOUCH_SLIDE_REASONS:
            slide_events.append((ev.time_s, ev.sublane))
    slide_events.sort(key=lambda x: x[0])
    slide_ts = [x[0] for x in slide_events]

    def _near_slide(sublane: float, t_lo: float, t_hi: float) -> bool:
        pos = bisect.bisect_left(slide_ts, t_lo)
        while pos < len(slide_events) and slide_events[pos][0] <= t_hi:
            if abs(slide_events[pos][1] - sublane) <= 3.0:
                return True
            pos += 1
        return False

    # 为每根手指按时间顺序构建逻辑音符占用区间表
    per_finger_notes: list[list[tuple[float, float, int]]] = [[] for _ in range(NUM_TOUCH_FINGERS)]
    note_kind_by_id: dict[int, str] = {}
    for a in plan.note_assignments:
        nid = int(a.get("note_id", -1))
        if nid >= 0 and nid not in note_kind_by_id:
            note_kind_by_id[nid] = str(a.get("kind", ""))

    for nid, idxs in note_event_indices.items():
        evs = [plan.events[i] for i in idxs]
        f = evs[0].finger
        if 0 <= f < NUM_TOUCH_FINGERS:
            t_min = min(e.time_s for e in evs)
            t_max = max(e.time_s for e in evs)
            per_finger_notes[f].append((t_min, t_max, nid))

    finger_intervals: list[list[list[float]]] = [[] for _ in range(NUM_TOUCH_FINGERS)]
    candidates: list[tuple[int, int, int]] = []  # (finger, seg_pos, note_id)
    for f in range(NUM_TOUCH_FINGERS):
        per_finger_notes[f].sort(key=lambda x: (x[0], x[1]))
        for seg_pos, (t_min, t_max, nid) in enumerate(per_finger_notes[f]):
            finger_intervals[f].append([t_min, t_max])
            kind = note_kind_by_id.get(nid, "")
            if kind not in _TOUCH_HUMANIZE_SAFE_KINDS:
                continue
            evs = [plan.events[i] for i in note_event_indices[nid]]
            if any(e.reason in _TOUCH_SLIDE_REASONS for e in evs):
                continue
            if any(e.reason not in ("tap", "tap_up") for e in evs):
                continue
            down_ev = next((e for e in evs if e.op == "down"), None)
            if down_ev is None or down_ev.note_time_s <= (first_note_time_s + opening_guard_s):
                continue
            if _near_slide(down_ev.sublane, t_min - 0.15, t_max + 0.15):
                continue
            candidates.append((f, seg_pos, nid))

    num_candidates = len(candidates)
    if num_candidates == 0:
        return (
            TouchChartPlan(
                music_id=plan.music_id,
                difficulty=plan.difficulty,
                events=list(plan.events),
                note_assignments=list(plan.note_assignments),
                stats=dict(plan.stats),
            ),
            {
                "applied": 0,
                "requested": req_count,
                "candidates": 0,
                "fast": 0,
                "slow": 0,
                "min_ms": lo_ms,
                "max_ms": hi_ms,
            },
        )

    rand = rng if rng is not None else random.Random()
    rand.shuffle(candidates)

    min_s = lo_ms / 1000.0
    max_s = hi_ms / 1000.0
    guard_gap_s = 0.018
    shifts_by_idx: dict[int, float] = {}
    applied = 0
    fast = 0
    slow = 0

    for f, seg_pos, nid in candidates:
        if applied >= req_count:
            break
        cur_start, cur_end = finger_intervals[f][seg_pos]
        prev_end = finger_intervals[f][seg_pos - 1][1] if seg_pos > 0 else -1e9
        next_start = finger_intervals[f][seg_pos + 1][0] if (seg_pos + 1) < len(finger_intervals[f]) else 1e9

        first_sign = rand.choice((-1.0, 1.0))
        for sgn in (first_sign, -first_sign):
            delta_s = sgn * rand.uniform(min_s, max_s)
            new_start = cur_start + delta_s
            new_end = cur_end + delta_s
            if new_start < 0.0:
                continue
            if (new_start - prev_end) < (guard_gap_s + 1e-6):
                continue
            if (next_start - new_end) < (guard_gap_s + 1e-6):
                continue
            finger_intervals[f][seg_pos][0] = new_start
            finger_intervals[f][seg_pos][1] = new_end
            for ev_i in note_event_indices[nid]:
                shifts_by_idx[ev_i] = delta_s
            applied += 1
            if delta_s < 0.0:
                fast += 1
            else:
                slow += 1
            break

    new_events: list[TouchEvent] = []
    for idx, ev in enumerate(plan.events):
        delta_s = shifts_by_idx.get(idx)
        if delta_s is not None:
            new_events.append(replace(ev, time_s=ev.time_s + delta_s))
        else:
            new_events.append(ev)
    new_events.sort(key=lambda e: (e.time_s, _TOUCH_OP_ORDER.get(e.op, 1), e.finger))

    return (
        TouchChartPlan(
            music_id=plan.music_id,
            difficulty=plan.difficulty,
            events=new_events,
            note_assignments=list(plan.note_assignments),
            stats=dict(plan.stats),
        ),
        {
            "applied": applied,
            "requested": req_count,
            "candidates": num_candidates,
            "fast": fast,
            "slow": slow,
            "min_ms": lo_ms,
            "max_ms": hi_ms,
        },
    )
