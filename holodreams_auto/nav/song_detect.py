"""纯移动端单机自动识曲模块（零桌面依赖，兼容 16:9 与 20:9 / 21:9 宽屏选曲页及编队确认页）。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from .screens import (
    DIFFICULTIES,
    parse_difficulty,
    parse_level,
    song_select_active_difficulty,
    unit_confirm_song,
)
from ..player.chart import resolve_song

_STANDALONE_OCR_NOISE_EXACT = frozenset(
    {
        "大家一起玩节奏游戏",
        "大家一起玩",
        "节奏游戏",
        "分数比拼",
        "技术比拼",
        "悠闲技术比拼",
        "错漏比拼",
        "生存比拼",
        "选择模式",
        "模式选择",
        "匹配中",
        "正在匹配",
        "等待其他玩家",
        "等待玩家",
        "等待房主",
        "多人等候室",
        "共同演出",
        "个人演出",
        "编队确认",
        "乐曲选择",
        "演出首页",
        "开始演出",
        "自动演出",
        "消耗lb",
        "合计加成",
        "活动获得加成",
        "演出前选项设置",
        "节奏图示速度",
        "小队总分",
        "评定值",
        "筛选",
        "搜索",
        "随机选曲",
        "系统生成",
        "pickup",
        "livestart",
        "multimode",
        "solomode",
        "grademode",
        "private",
        "free",
        "waiting",
        "loading",
        "nowloading",
        "connecting",
        "perfect",
        "great",
        "good",
        "bad",
        "miss",
        "combo",
        "score",
        "rank",
        "clear",
        "fullcombo",
        "allperfect",
        "result",
        "next",
        "retry",
        "cancel",
        "confirm",
        "ok",
        "决定",
        "确定",
        "取消",
        "返回",
        "准备",
        "准备完成",
        "开始",
        "结束",
    }
)

_STANDALONE_OCR_NOISE_SUBSTR = (
    "大家一起玩节奏游戏",
    "悠闲技术比拼",
    "分数比拼",
    "技术比拼",
    "错漏比拼",
    "生存比拼",
    "选择模式",
    "等待其他玩家",
    "匹配中",
    "正在匹配",
    "多人等候室",
    "合计加成",
    "活动获得加成",
    "节奏图示速度",
    "演出前选项设置",
    "nowloading",
    "searchingforplayers",
)

_STANDALONE_SINGLE_CHAR_BLOCK = frozenset("门月日几凡上下左右中开关是否好新全无选定退回大小高中低人房队曲")


def _clean_ocr_compact(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", str(text or "")).lower()


def _is_standalone_noise_text(text: str) -> bool:
    raw = str(text or "").strip()
    if not raw:
        return True
    comp = _clean_ocr_compact(raw)
    if not comp:
        return True
    if comp in _STANDALONE_OCR_NOISE_EXACT:
        return True
    if any(sub in comp for sub in _STANDALONE_OCR_NOISE_SUBSTR):
        return True
    if re.fullmatch(r"[\d/:.,%+xX×-]+", raw):
        return True
    if re.fullmatch(r"(?:lv\.?|level)\s*\d+", raw, re.I):
        return True
    if len(comp) == 1 and comp in _STANDALONE_SINGLE_CHAR_BLOCK:
        return True
    if comp.isascii() and len(comp) < 3:
        return True
    return False


def detect_song_and_difficulty_from_ocr(
    items: list[Any],
    *,
    cache_dir: str | Path,
    frame: np.ndarray | None = None,
    explicit_difficulty: str | None = None,
    default_difficulty: str = "expert",
    auto_fetch: bool = False,
) -> tuple[str, dict[str, Any], str, str] | None:
    """从选曲页、编队确认页或非标准比拼准备页的 OCR 结果中提取高置信度曲目与难度。

    增强兼容：
    - 若未指定 ``explicit_difficulty`` 且画面出现多个难度词（如 ``SONG_SELECT`` 底部同时展示
      ``EASY/NORMAL/HARD/EXPERT``）并传入了 ``frame``，自动调用
      :func:`song_select_active_difficulty` 读取真实高亮难度（兼容 16:9 与 20:9/21:9 宽屏）。

    返回 ``(music_id, info, matched_title, resolved_difficulty)``，未唯一高置信命中时返回 ``None``。
    """
    if not items:
        return None

    uc_title, uc_diff = unit_confirm_song(items)

    exp_diff = str(explicit_difficulty or "").strip().lower()
    if exp_diff in DIFFICULTIES:
        target_diff = exp_diff
    else:
        found_diffs: list[str] = []
        for it in items:
            d = parse_difficulty(it.text)
            if d and d not in found_diffs:
                found_diffs.append(d)

        if len(found_diffs) == 1:
            target_diff = found_diffs[0]
        else:
            active_diff = (
                song_select_active_difficulty(frame, items)
                if (len(found_diffs) >= 2 and isinstance(frame, np.ndarray) and frame.size > 0)
                else None
            )
            if active_diff in DIFFICULTIES:
                target_diff = active_diff
            elif uc_diff in DIFFICULTIES and len(found_diffs) <= 2:
                target_diff = uc_diff
            else:
                target_diff = default_difficulty if default_difficulty in DIFFICULTIES else "expert"

    candidates: list[str] = []
    seen_cands: set[str] = set()

    def _add_cand(txt: str) -> None:
        t = str(txt or "").strip()
        if not t or _is_standalone_noise_text(t):
            return
        if parse_difficulty(t) is not None and _clean_ocr_compact(t) in DIFFICULTIES:
            return
        if parse_level(t) is not None:
            return
        key = _clean_ocr_compact(t)
        if key and key not in seen_cands:
            seen_cands.add(key)
            candidates.append(t)

    if uc_title:
        _add_cand(uc_title)

    # 扫描画面全部 OCR 文本行并支持同行相邻片段拼接（兼容任意位置曲名）
    sorted_items = sorted(items, key=lambda it: (round(it.cy / 16.0), it.x))
    lines: list[list[Any]] = []
    for it in sorted_items:
        if lines and abs(it.cy - lines[-1][0].cy) <= 18.0:
            lines[-1].append(it)
        else:
            lines.append([it])

    for line in lines:
        line_sorted = sorted(line, key=lambda it: it.x)
        if len(line_sorted) >= 2:
            joined_parts = [it.text.strip() for it in line_sorted if not _is_standalone_noise_text(it.text)]
            if len(joined_parts) >= 2:
                _add_cand(" ".join(joined_parts))
        for it in line_sorted:
            _add_cand(it.text)

    for cand in candidates:
        hit = resolve_song(cand, target_diff, cache_dir=cache_dir, auto_fetch=auto_fetch)
        if hit is not None:
            music_id, info = hit
            titles = info.get("titles") or {}
            matched_title = titles.get("chs") or titles.get("eng") or titles.get("jpn") or music_id
            return music_id, info, matched_title, target_diff
    return None
