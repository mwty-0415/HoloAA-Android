"""猜高低（强欲扑克）移动端纯 Python 1:1 真移植（零桌面依赖 / 零 numba / 支持 16:9 & 20:9）。

对照只读源：
- ``third_party/high_low/poker_core.py``（53 牌编码 + 10 级赔率 + 32 掩码精确期望，纯 Python 组合 DP 加速至 < 15ms）
- ``third_party/high_low/recognizer.py``（``CardRecognizer`` 完整形态/色相/宽比/白边校验 + 46 张通用模板）
- ``third_party/high_low/reward_vision.py`` / ``challenge_reward.py`` / ``settlement.py`` / ``phased_strategy.py``
- ``third_party/high_low/auto_bot.py``（7 状态机 + ``HighLowCounter`` + 双风控策略 + 连拍追踪下一张明牌）
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from ..minigames import _FISHING_READY_TOKENS, _enter_minigame_from_park, _is_high_low_backdrop, _navigate_via_map
from ..nav.navigator import GameNavigator
from ..nav.screens import Screen, _compact, center, classify, wide_point
from .viewport import (
    DESIGN_H,
    DESIGN_W,
    cancel_danger_prompt,
    crop_center_16_9,
    find_any_ci,
    has_danger_prompt,
    is_loading_or_tips_screen,
    match_template_height_scaled,
    nav_size,
    read_image_unicode,
    safe_release_all,
    slice_px_to_design,
)

logger = logging.getLogger(__name__)

ASSET_DIR = Path(__file__).resolve().parent.parent / "assets" / "high_low"

# 1:1 复刻原版常量（1920×1080 基准）
REF_W = 1920
REF_H = 1080
TARGET_LIMIT = 19800
ENTRY_FEE = 50.0
ENGINE_VERSION = "1.0.0-py"
CATEGORY_NAMES: tuple[str, ...] = (
    "未中奖／一对",
    "两对",
    "三条",
    "顺子",
    "同花",
    "葫芦",
    "四条",
    "同花顺",
    "五条",
    "皇家同花顺",
)
PRIZES: tuple[int, ...] = (0, 200, 200, 400, 700, 800, 1500, 3000, 7000, 10000)
CHALLENGE_BASE_PRIZES: tuple[int, ...] = (200, 400, 700, 800, 1500, 3000, 7000, 10000)
RANK_LABELS: tuple[str, ...] = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")
SUIT_SYMBOLS: tuple[str, ...] = ("♠", "♥", "♦", "♣")
SUIT_NAMES: tuple[str, ...] = ("黑桃", "红桃", "方块", "梅花")
JOKER_ID = 52

HIGH_LOW_SEARCH_ZONE: tuple[int, int, int, int] = (42, 358, 1256, 451)
REWARD_ZONE: tuple[int, int, int, int] = (606, 389, 870, 253)
RESULT_REWARD_ZONE: tuple[int, int, int, int] = (990, 290, 600, 150)

# 多语言 OCR 状态提示词（仅作模板未命中时的兜底；永久移除「两对以上可获得加倍/翻倍」等说明文防误判）
_FULL_WORDS: tuple[str, ...] = ("已达上限", "达到上限", "上限に達", "limitreached", "dailylimit", "maxlimit", "今天已达", "本日の上限")
_FAIL_WORDS: tuple[str, ...] = ("toobad", "遗憾", "残念", "失败", "挑战失败", "失敗", "lose", "failed", "tryagain", "下次加油", "惜しい")
_RESULT_WORDS: tuple[str, ...] = ("获得奖励", "获得代币", "獲得コイン", "result", "reward", "恭喜获得", "结算", "earned", "coinsacquired", "코인획득")
_ASK_CHANCE_WORDS: tuple[str, ...] = (
    "doubleup",
    "加倍挑战",
    "继续挑战",
    "是否继续",
    "是否挑战",
    "doublechance",
    "ダブルアップ",
    "チャレンジ",
    "挑战机会",
    "見好就收",
    "见好就收",
    "collect",
)
_PROCEED_WORDS: tuple[str, ...] = ("taptocontinue", "点击继续", "点击屏幕", "画面をタップ", "taptoskip", "taptoproceed", "点击任意", "タップして")
_START_WORDS: tuple[str, ...] = ("押注并开始游戏", "押注并开始", "betandstart", "bet&start", "ベットして開始", "下注并开始", "开始游戏", "押注", "bet", "start")
_HOLD_REPLACE_WORDS: tuple[str, ...] = ("替换", "换牌", "replace", "交換", "교체")

ENTRY_COST = 50
DAY_START_HOUR = 4


def record_day(now: datetime | None = None) -> str:
    """1:1 复刻 ``daily_accounting.py:record_day``（每日 04:00 切日）。"""
    cur = datetime.now() if now is None else now
    return (cur - timedelta(hours=DAY_START_HOUR)).date().isoformat()


def empty_daily_record(day: str | None = None) -> dict[str, Any]:
    return {
        "date": record_day() if day is None else day,
        "day_start_hour": DAY_START_HOUR,
        "coins": 0,
        "fails": 0,
        "wins": 0,
        "wins_complete": True,
        "phased_stage": 0,
    }


def read_daily_record(path: Path, today: str | None = None, now: datetime | None = None) -> dict[str, Any]:
    """1:1 复刻 ``daily_accounting.py:read_record``（跨日自动归零，兼容凌晨 00:00..04:00）。"""
    cur = datetime.now() if now is None else now
    day = record_day(cur) if today is None else today
    if not path.exists():
        return empty_daily_record(day)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("猜高低当日记录读取异常，重置为空白记录：%s", exc)
        return empty_daily_record(day)
    if not isinstance(data, dict):
        return empty_daily_record(day)
    saved_day = data.get("date")
    if (
        data.get("day_start_hour") != DAY_START_HOUR
        and cur.hour < DAY_START_HOUR
        and saved_day == cur.date().isoformat()
    ):
        saved_day = record_day(cur)
    if saved_day != day:
        return empty_daily_record(day)
    out = empty_daily_record(day)
    out.update(data)
    out["date"] = day
    out["day_start_hour"] = DAY_START_HOUR
    return out


def write_daily_record(path: Path, data: dict[str, Any]) -> None:
    """1:1 复刻 ``daily_accounting.py:write_record``（原子替换写盘）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def calculate_net_profit(coins: int, fails: int, wins: int, complete: bool = True) -> int | None:
    return coins - ENTRY_COST * (fails + wins) if complete else None


def _resolve_daily_record_path(nav: Any, record_path: str | Path | None = None) -> Path:
    if record_path is not None:
        return Path(record_path)
    store = getattr(nav, "store", None)
    store_path = getattr(store, "path", None)
    if store_path is not None:
        return Path(store_path).parent / "high_low_daily_coins.json"
    env_dir = os.environ.get("HOLOAA_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / "high_low_daily_coins.json"
    return Path("data") / "high_low_daily_coins.json"


# ---------------------------------------------------------------------------
# 1. 纯 Python 精确 poker_core（去 numba，组合 DP + 精确同花/顺子容斥，<15ms）
# ---------------------------------------------------------------------------

_ROYAL_5_MASK = 0x1F00  # 10,J,Q,K,A (indices 8..12)
_NONROYAL_5_MASKS: tuple[int, ...] = (0x100F,) + tuple(0x1F << low for low in range(0, 8))  # A2345 + 2..K
_ALL_5_STRAIGHT_MASKS: tuple[int, ...] = (_ROYAL_5_MASK,) + _NONROYAL_5_MASKS


def _build_4_straight_masks() -> tuple[tuple[int, ...], tuple[int, ...]]:
    royal_4: set[int] = set()
    for bits in combinations((8, 9, 10, 11, 12), 4):
        m = 0
        for b in bits:
            m |= 1 << b
        royal_4.add(m)

    nonroyal_4: set[int] = set()
    for wm in _NONROYAL_5_MASKS:
        pos = [r for r in range(13) if wm & (1 << r)]
        for bits in combinations(pos, 4):
            m = 0
            for b in bits:
                m |= 1 << b
            if m not in royal_4:
                nonroyal_4.add(m)
    return tuple(sorted(royal_4)), tuple(sorted(nonroyal_4))


_ROYAL_4_MASKS, _NONROYAL_4_MASKS = _build_4_straight_masks()


@dataclass(frozen=True)
class StrategyResult:
    mask: int
    held_indices: tuple[int, ...]
    discarded_indices: tuple[int, ...]
    total_outcomes: int
    category_counts: tuple[int, ...]
    win_probability: float
    expected_payout: float
    expected_net: float
    return_rate: float


def card_id(rank: str, suit: str) -> int:
    if rank.upper() in {"JOKER", "王"}:
        return JOKER_ID
    rank_u = rank.upper()
    suit_u = suit.upper()
    return RANK_LABELS.index(rank_u) * 4 + ("S", "H", "D", "C").index(suit_u)


def card_text(cid: int) -> str:
    if cid == JOKER_ID:
        return "王"
    return f"{SUIT_SYMBOLS[cid % 4]}{RANK_LABELS[cid // 4]}"


def evaluate_category5(c0: int, c1: int, c2: int, c3: int, c4: int) -> int:
    """1:1 复刻 ``third_party/high_low/poker_core.py:_evaluate_category5``。"""
    rank_counts = [0] * 15
    suit_counts = [0] * 4
    jokers = 0
    ordinary_count = 0
    rank_mask = 0

    for cid in (c0, c1, c2, c3, c4):
        if cid == JOKER_ID:
            jokers += 1
        else:
            rank = 2 + cid // 4
            suit = cid % 4
            rank_counts[rank] += 1
            suit_counts[suit] += 1
            rank_mask |= 1 << rank
            ordinary_count += 1

    unique_ranks = 0
    max_count = 0
    pair_ranks = 0
    singleton_ranks = 0
    has_three = False
    has_two = False
    for r in range(2, 15):
        cnt = rank_counts[r]
        if cnt:
            unique_ranks += 1
            if cnt > max_count:
                max_count = cnt
            if cnt >= 2:
                pair_ranks += 1
            if cnt == 1:
                singleton_ranks += 1
            if cnt == 3:
                has_three = True
            if cnt == 2:
                has_two = True

    flush_possible = any(suit_counts[s] + jokers == 5 for s in range(4))
    straight_possible = False
    if unique_ranks == ordinary_count and unique_ranks + jokers == 5:
        target = (1 << 14) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)
        if (rank_mask & ~target) == 0:
            straight_possible = True
        if not straight_possible:
            for low in range(2, 11):
                target = 0
                for r in range(low, low + 5):
                    target |= 1 << r
                if (rank_mask & ~target) == 0:
                    straight_possible = True
                    break

    royal_mask = (1 << 10) | (1 << 11) | (1 << 12) | (1 << 13) | (1 << 14)
    if flush_possible and unique_ranks == ordinary_count and unique_ranks + jokers == 5:
        if (rank_mask & ~royal_mask) == 0:
            return 9
    if jokers > 0 and max_count + jokers >= 5:
        return 8
    if flush_possible and straight_possible:
        return 7
    if max_count + jokers >= 4:
        return 6
    if jokers == 0:
        if has_three and has_two:
            return 5
    elif jokers == 1:
        first = 0
        second = 0
        for r in range(2, 15):
            cnt = rank_counts[r]
            if cnt > first:
                second = first
                first = cnt
            elif cnt > second:
                second = cnt
        if (first == 3 and second == 1) or (first == 2 and second == 2):
            return 5
    if flush_possible:
        return 4
    if straight_possible:
        return 3
    if max_count + jokers >= 3:
        return 2
    if pair_ranks >= 2 or (jokers == 1 and pair_ranks >= 1 and singleton_ranks >= 1):
        return 1
    return 0


def _count_mask_ways(window_mask: int, held_mask: int, avail_counts: Sequence[int]) -> int:
    if held_mask & ~window_mask:
        return 0
    need = window_mask & ~held_mask
    ways = 1
    while need:
        lsb = need & -need
        r = lsb.bit_length() - 1
        c = avail_counts[r]
        if c == 0:
            return 0
        ways *= c
        need ^= lsb
    return ways


def _eval_ordinary_branch(
    held_ord: Sequence[int],
    jokers: int,
    pool_ord_counts: Sequence[int],
    pool_suit_masks: Sequence[int],
    out_counts: list[int],
) -> int:
    """精确组合 DP 计算给定 ``jokers ∈ {0, 1}`` 分支下全部牌型频次（零近似误差）。"""
    n_ord = 5 - jokers
    draw_ord = n_ord - len(held_ord)
    if draw_ord < 0:
        return 0
    pool_total = sum(pool_ord_counts)
    if draw_ord > pool_total:
        return 0

    h_cnt = [0] * 13
    held_mask = 0
    held_suits: set[int] = set()
    for cid in held_ord:
        r = cid // 4
        s = cid % 4
        h_cnt[r] += 1
        held_mask |= 1 << r
        held_suits.add(s)

    # 1. Rank-only multiplicity DP: state = (drawn, n4, n3, n2)
    dp: dict[tuple[int, int, int, int], int] = {(0, 0, 0, 0): 1}
    for r in range(13):
        hr = h_cnt[r]
        pr = pool_ord_counts[r]
        if hr == 0 and pr == 0:
            continue
        max_t = min(pr, draw_ord)
        nxt: dict[tuple[int, int, int, int], int] = {}
        comb_tbl = [math.comb(pr, t) for t in range(max_t + 1)]
        for (drawn, n4, n3, n2), ways in dp.items():
            rem = draw_ord - drawn
            lim = max_t if max_t < rem else rem
            for t in range(lim + 1):
                f = hr + t
                if f > 4:
                    continue
                nd = drawn + t
                key = (
                    nd,
                    n4 + (1 if f == 4 else 0),
                    n3 + (1 if f == 3 else 0),
                    n2 + (1 if f == 2 else 0),
                )
                nxt[key] = nxt.get(key, 0) + ways * comb_tbl[t]
        dp = nxt

    distinct_all = dp.get((draw_ord, 0, 0, 0), 0)
    all_held_distinct = all(hc <= 1 for hc in h_cnt)

    # 2. Straight counts (only in distinct_all)
    royal_all = 0
    nonroyal_straight_all = 0
    if all_held_distinct and distinct_all > 0:
        if jokers == 0:
            royal_all = _count_mask_ways(_ROYAL_5_MASK, held_mask, pool_ord_counts)
            for wm in _NONROYAL_5_MASKS:
                nonroyal_straight_all += _count_mask_ways(wm, held_mask, pool_ord_counts)
        else:
            for wm in _ROYAL_4_MASKS:
                royal_all += _count_mask_ways(wm, held_mask, pool_ord_counts)
            for wm in _NONROYAL_4_MASKS:
                nonroyal_straight_all += _count_mask_ways(wm, held_mask, pool_ord_counts)

    # 3. Exact Flush / Straight Flush / Royal Flush counts (only in distinct_all)
    flush_total = 0
    sf_royal = 0
    sf_nonroyal = 0
    if all_held_distinct and len(held_suits) <= 1 and distinct_all > 0:
        suit_iter = tuple(held_suits) if held_suits else (0, 1, 2, 3)
        for s in suit_iter:
            smask = pool_suit_masks[s]
            avail_s = smask.bit_count()
            if avail_s < draw_ord:
                continue
            flush_total += math.comb(avail_s, draw_ord)
            sp_cnt = [(smask >> r) & 1 for r in range(13)]
            if jokers == 0:
                sf_royal += _count_mask_ways(_ROYAL_5_MASK, held_mask, sp_cnt)
                for wm in _NONROYAL_5_MASKS:
                    sf_nonroyal += _count_mask_ways(wm, held_mask, sp_cnt)
            else:
                for wm in _ROYAL_4_MASKS:
                    sf_royal += _count_mask_ways(wm, held_mask, sp_cnt)
                for wm in _NONROYAL_4_MASKS:
                    sf_nonroyal += _count_mask_ways(wm, held_mask, sp_cnt)

    straight_all = royal_all + nonroyal_straight_all
    flush_only = flush_total - sf_royal - sf_nonroyal
    straight_only = straight_all - sf_royal - sf_nonroyal
    high_only = distinct_all - straight_all - flush_only

    out_counts[9] += sf_royal
    out_counts[7] += sf_nonroyal
    out_counts[4] += flush_only
    out_counts[3] += straight_only
    out_counts[0] += high_only

    if jokers == 0:
        out_counts[6] += dp.get((draw_ord, 1, 0, 0), 0)
        out_counts[5] += dp.get((draw_ord, 0, 1, 1), 0)
        out_counts[2] += dp.get((draw_ord, 0, 1, 0), 0)
        out_counts[1] += dp.get((draw_ord, 0, 0, 2), 0)
        out_counts[0] += dp.get((draw_ord, 0, 0, 1), 0)
    else:
        out_counts[8] += dp.get((draw_ord, 1, 0, 0), 0)
        out_counts[6] += dp.get((draw_ord, 0, 1, 0), 0)
        out_counts[5] += dp.get((draw_ord, 0, 0, 2), 0)
        out_counts[2] += dp.get((draw_ord, 0, 0, 1), 0)
        out_counts[0] += 0  # (0,0,0) already accounted via distinct_all

    return math.comb(pool_total, draw_ord)


def calculate_best_pure_python(
    cards: Sequence[int],
    draw_mode: str = "standard",
) -> tuple[StrategyResult, list[StrategyResult]]:
    """纯 Python 精确最优留牌计算（去 ``numba``，32 掩码结果与原版 ``poker_core.py`` 逐位一致）。"""
    if len(cards) != 5:
        raise ValueError("必须正好输入 5 张牌。")
    if len(set(cards)) != 5:
        raise ValueError("检测到重复牌。")
    if sum(1 for c in cards if c == JOKER_ID) > 1:
        raise ValueError("这套规则只有 1 张王。")
    if any(c < 0 or c > 52 for c in cards):
        raise ValueError("牌 ID 超出范围。")

    standard_mode = draw_mode.lower() == "standard"
    results: list[StrategyResult] = []
    initial = tuple(int(c) for c in cards)

    for mask in range(32):
        held = tuple(i for i in range(5) if mask & (1 << i))
        discarded = tuple(i for i in range(5) if not (mask & (1 << i)))
        held_cards = tuple(initial[i] for i in held)
        held_joker = 1 if JOKER_ID in held_cards else 0
        held_ord = tuple(c for c in held_cards if c != JOKER_ID)

        excluded = set(initial) if standard_mode else set(held_cards)
        joker_in_pool = (JOKER_ID not in excluded) and (held_joker == 0)

        pool_ord_counts = [0] * 13
        pool_suit_masks = [0, 0, 0, 0]
        for cid in range(52):
            if cid in excluded:
                continue
            r = cid // 4
            s = cid % 4
            pool_ord_counts[r] += 1
            pool_suit_masks[s] |= 1 << r

        counts = [0] * 10
        total = 0
        if held_joker == 1:
            total += _eval_ordinary_branch(held_ord, 1, pool_ord_counts, pool_suit_masks, counts)
        else:
            total += _eval_ordinary_branch(held_ord, 0, pool_ord_counts, pool_suit_masks, counts)
            if joker_in_pool and len(held) < 5:
                total += _eval_ordinary_branch(held_ord, 1, pool_ord_counts, pool_suit_masks, counts)

        payout_sum = sum(counts[k] * PRIZES[k] for k in range(10))
        wins = sum(counts[1:])
        expected_payout = float(payout_sum) / float(total) if total > 0 else 0.0
        results.append(
            StrategyResult(
                mask=mask,
                held_indices=held,
                discarded_indices=discarded,
                total_outcomes=total,
                category_counts=tuple(counts),
                win_probability=float(wins) / float(total) if total > 0 else 0.0,
                expected_payout=expected_payout,
                expected_net=expected_payout - ENTRY_FEE,
                return_rate=expected_payout / ENTRY_FEE,
            )
        )

    results.sort(
        key=lambda r: (r.expected_payout, r.win_probability, -len(r.held_indices)),
        reverse=True,
    )
    return results[0], results


# ---------------------------------------------------------------------------
# 2. 1:1 移植 CardRecognizer（对照 third_party/high_low/recognizer.py）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RecognizedCard:
    card_id: int
    rank: str
    suit: str
    rank_score: float
    suit_score: float
    rank_margin: float


class CardRecognizer:
    """1:1 移植 ``third_party/high_low/recognizer.py:CardRecognizer``（默认使用随包 46 张通用模板）。"""

    def __init__(self, template_dir: str | Path | None = None) -> None:
        tdir = Path(template_dir) if template_dir is not None else ASSET_DIR
        self.template_dir = tdir
        self.rank_templates: dict[str, list[np.ndarray]] = {}
        for path in sorted((tdir / "ranks").glob("*.png")):
            label = path.stem.split("_")[0]
            self.rank_templates.setdefault(label, []).append(self._load_mask(path))
        self.suit_templates: dict[str, list[np.ndarray]] = {}
        for path in sorted((tdir / "suits").glob("*.png")):
            label = path.stem[0]
            self.suit_templates.setdefault(label, []).append(self._load_mask(path))
        self.joker_corner = self._load_mask(tdir / "joker_corner.png")
        self.joker_card = read_image_unicode(tdir / "joker_card.png", cv2.IMREAD_GRAYSCALE)
        self.icons: dict[str, np.ndarray] = {}
        for key in ("check", "cross", "high", "low", "replace"):
            icon_path = tdir / "icons" / f"tpl_{key}.png"
            img = read_image_unicode(icon_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                self.icons[key] = img
        self.zh_icons: dict[str, np.ndarray] = {}
        for key in ("start", "proceed", "result", "fail", "toobad", "chance", "success", "full"):
            zh_path = tdir / "icons" / "zh" / f"{key}_zh.png"
            img = read_image_unicode(zh_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                self.zh_icons[key] = img
        if not self.rank_templates or len(self.suit_templates) != 4 or self.joker_card is None:
            raise RuntimeError(f"猜高低通用模板文件不完整：{tdir}")

    @staticmethod
    def _load_mask(path: Path) -> np.ndarray:
        image = read_image_unicode(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"无法读取猜高低模板：{path}")
        return (image > 127).astype(np.uint8) * 255

    @staticmethod
    def _foreground_mask(crop: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        _, s, v = cv2.split(hsv)
        mask = ((v < 155) | ((s > 85) & (v < 250))).astype(np.uint8) * 255
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    @staticmethod
    def _remove_top_left_border_noise(mask: np.ndarray) -> np.ndarray:
        binary = (mask > 0).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        if count <= 1:
            return mask
        largest_area = int(stats[1:, cv2.CC_STAT_AREA].max())
        cleaned = mask.copy()
        for component in range(1, count):
            x, y, _w, _h, area = (int(v) for v in stats[component])
            if x == 0 and y == 0 and area < max(24, int(largest_area * 0.25)):
                cleaned[labels == component] = 0
        return cleaned

    @staticmethod
    def _normalize(mask: np.ndarray, size: int = 64, largest_only: bool = False) -> np.ndarray:
        if largest_only:
            count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
            if count > 1:
                component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                mask = (labels == component).astype(np.uint8) * 255
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return np.zeros((size, size), dtype=np.uint8)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        glyph = mask[y0:y1, x0:x1]
        padding = 5
        max_dim = size - 2 * padding
        scale = min(max_dim / glyph.shape[1], max_dim / glyph.shape[0])
        width = max(1, round(glyph.shape[1] * scale))
        height = max(1, round(glyph.shape[0] * scale))
        resized = cv2.resize(glyph, (width, height), interpolation=cv2.INTER_NEAREST)
        out = np.zeros((size, size), dtype=np.uint8)
        px = (size - width) // 2
        py = (size - height) // 2
        out[py : py + height, px : px + width] = resized
        return out

    @staticmethod
    def _shape_score(a: np.ndarray, b: np.ndarray) -> float:
        best = 0.0
        aa = a > 0
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                transform = np.float32([[1, 0, dx], [0, 1, dy]])
                shifted = cv2.warpAffine(b, transform, (b.shape[1], b.shape[0]), borderValue=0) > 0
                union = np.logical_or(aa, shifted).sum()
                if union:
                    score = float(np.logical_and(aa, shifted).sum()) / float(union)
                    if score > best:
                        best = score
        return best

    @staticmethod
    def _is_red(crop: np.ndarray) -> bool:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        red = (((h < 14) | (h >= 165)) & (s > 90) & (v > 80)).sum()
        black = ((v < 120) & (s < 120)).sum()
        return int(red) > max(12, int(black * 0.30))

    @staticmethod
    def _width_at(mask: np.ndarray, fraction: float) -> float:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return 0.0
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        row = min(mask.shape[0] - 1, max(0, round(y0 + fraction * max(1, y1 - y0))))
        row_x = np.where(mask[row] > 0)[0]
        return 0.0 if len(row_x) == 0 else float(row_x.max() - row_x.min() + 1) / max(1, x1 - x0 + 1)

    @staticmethod
    def _fallback_rects(width: int, height: int) -> list[tuple[int, int, int, int]]:
        starts = (0.0752, 0.2524, 0.4297, 0.6069, 0.7837)
        return [
            (round(xn * width), round(0.3162 * height), round(0.1426 * width), round(0.3606 * height))
            for xn in starts
        ]

    @staticmethod
    def _card_face_score(screen: np.ndarray, rect: tuple[int, int, int, int]) -> float:
        x, y, w, h = rect
        sh, sw = screen.shape[:2]
        x0, x1 = max(0, x), min(sw, x + w)
        y0, y1 = max(0, y), min(sh, y + h)
        if x1 - x0 < 20 or y1 - y0 < 20:
            return 0.0
        crop = screen[y0:y1, x0:x1]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        _, sat, val = cv2.split(hsv)
        ch, cw = val.shape
        yy, xx = np.mgrid[0:ch, 0:cw]
        xn = xx / max(1, cw)
        yn = yy / max(1, ch)
        inside = (xn > 0.04) & (xn < 0.96) & (yn > 0.04) & (yn < 0.96)
        artwork = (xn > 0.18) & (xn < 0.82) & (yn > 0.15) & (yn < 0.88)
        edge_ring = inside & ~artwork
        bottom_strip = (xn > 0.08) & (xn < 0.80) & (yn > 0.84) & (yn < 0.95)
        neutral_bright = (sat < 90) & (val > 155)
        ring_ratio = float(neutral_bright[edge_ring].mean()) if edge_ring.any() else 0.0
        bottom_ratio = float(neutral_bright[bottom_strip].mean()) if bottom_strip.any() else 0.0
        inner = (xn > 0.06) & (xn < 0.94) & (yn > 0.06) & (yn < 0.94)
        inner_ratio = float(neutral_bright[inner].mean()) if inner.any() else 0.0
        return 0.62 * ring_ratio + 0.28 * bottom_ratio + 0.10 * inner_ratio

    def hold_screen_score(
        self,
        screen: np.ndarray,
        rects: list[tuple[int, int, int, int]] | None = None,
    ) -> tuple[bool, float, tuple[float, ...]]:
        height, width = screen.shape[:2]
        if rects is None:
            rects = self._fallback_rects(width, height)
        scores = tuple(self._card_face_score(screen, rect) for rect in rects)
        if len(scores) != 5:
            return False, 0.0, scores
        average = float(sum(scores) / len(scores))
        return (min(scores) >= 0.46 and average >= 0.64), average, scores

    @staticmethod
    def selection_phase_score(screen: np.ndarray) -> tuple[bool, float, tuple[float, float, float, float]]:
        height, width = screen.shape[:2]
        x0, x1 = int(0.39 * width), int(0.61 * width)
        y0, y1 = int(0.755 * height), int(0.855 * height)
        roi = screen[y0:y1, x0:x1]
        if roi.size == 0:
            return False, 0.0, (0.0, 0.0, 0.0, 0.0)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hue, sat, val = cv2.split(hsv)
        purple = ((hue >= 125) & (hue <= 170) & (sat > 80) & (val > 120)).astype(np.uint8) * 255
        white = ((sat < 75) & (val > 215)).astype(np.uint8) * 255
        kernel = np.ones((5, 5), np.uint8)
        purple = cv2.morphologyEx(purple, cv2.MORPH_CLOSE, kernel)
        white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, kernel)

        def best_component(mask: np.ndarray) -> tuple[float, float, float]:
            count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            best = (0.0, 0.0, 0.0)
            rh, rw = mask.shape
            for i in range(1, count):
                _x, _y, w, h, area = (int(v) for v in stats[i])
                cand = (w / max(1, rw), h / max(1, rh), area / max(1, rw * rh))
                if cand > best:
                    best = cand
            return best

        p_w, p_h, p_a = best_component(purple)
        w_w, w_h, w_a = best_component(white)
        valid = p_w >= 0.66 and p_h >= 0.48 and p_a >= 0.22 and w_w >= 0.66 and w_h >= 0.45
        score = min(1.0, 0.30 * p_w + 0.20 * p_h + 0.25 * min(1.0, p_a / 0.45) + 0.15 * w_w + 0.10 * w_h)
        return valid, float(score), (float(p_w), float(p_h), float(w_w), float(w_h))

    def find_card_rects(self, screen: np.ndarray) -> list[tuple[int, int, int, int]]:
        height, width = screen.shape[:2]
        hsv = cv2.cvtColor(screen, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, (0, 0, 220), (180, 60, 255))
        white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(white)
        rects: list[tuple[int, int, int, int]] = []
        for i in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[i])
            if not (0.08 * width < w < 0.20 * width):
                continue
            if not (0.25 * height < h < 0.50 * height):
                continue
            if not (0.20 * height < y < 0.55 * height):
                continue
            if area < 0.025 * width * height:
                continue
            if 0.58 <= w / h <= 0.82:
                rects.append((x, y, w, h))
        rects.sort(key=lambda item: item[0])
        if len(rects) == 5:
            valid, _, _ = self.hold_screen_score(screen, rects)
            if valid:
                return rects
        fallback = self._fallback_rects(width, height)
        valid, _, _ = self.hold_screen_score(screen, fallback)
        return fallback if valid else []

    def _joker_similarity(self, card_crop: np.ndarray) -> float:
        gray = cv2.cvtColor(card_crop, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        inner = gray[int(0.02 * h) : int(0.98 * h), int(0.02 * w) : int(0.98 * w)]
        if inner.size == 0 or self.joker_card is None:
            return 0.0
        resized = cv2.resize(inner, (self.joker_card.shape[1], self.joker_card.shape[0]))
        a = cv2.equalizeHist(resized)
        b = cv2.equalizeHist(self.joker_card)
        return float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])

    def recognize_card(self, screen: np.ndarray, rect: tuple[int, int, int, int]) -> RecognizedCard:
        x, y, w, h = rect
        card = screen[y : y + h, x : x + w]
        rank_crop = card[int(0.015 * h) : int(0.11 * h), int(0.01 * w) : int(0.22 * w)]
        suit_crop = card[int(0.10 * h) : int(0.23 * h), int(0.01 * w) : int(0.20 * w)]

        rank_foreground = self._remove_top_left_border_noise(self._foreground_mask(rank_crop))
        rank_mask = self._normalize(rank_foreground)
        rank_scores = [
            (max(self._shape_score(rank_mask, t) for t in templates), label)
            for label, templates in self.rank_templates.items()
        ]
        rank_scores.sort(reverse=True)
        rank_score, rank = rank_scores[0]
        second_score = rank_scores[1][0] if len(rank_scores) > 1 else 0.0
        rank_margin = float(rank_score - second_score)

        corner = card[0 : int(0.25 * h), 0 : int(0.25 * w)]
        joker_corner_score = self._shape_score(self._normalize(self._foreground_mask(corner)), self.joker_corner)
        joker_card_score = self._joker_similarity(card)
        if rank_score < 0.58 and (joker_corner_score > 0.47 or joker_card_score > 0.42):
            return RecognizedCard(JOKER_ID, "JOKER", "", max(joker_corner_score, joker_card_score), 1.0, 1.0)

        suit_binary = self._normalize(self._foreground_mask(suit_crop), largest_only=True)
        if self._is_red(suit_crop):
            d_score = max(self._shape_score(suit_binary, t) for t in self.suit_templates["D"])
            h_score = max(self._shape_score(suit_binary, t) for t in self.suit_templates["H"])
            if abs(h_score - d_score) >= 0.025:
                suit = "H" if h_score > d_score else "D"
            else:
                suit = "H" if self._width_at(suit_binary, 0.17) > 0.62 else "D"
            suit_score = h_score if suit == "H" else d_score
        else:
            s_score = max(self._shape_score(suit_binary, t) for t in self.suit_templates["S"])
            c_score = max(self._shape_score(suit_binary, t) for t in self.suit_templates["C"])
            if abs(s_score - c_score) >= 0.025:
                suit = "S" if s_score > c_score else "C"
            else:
                suit = "S" if self._width_at(suit_binary, 0.35) > 0.70 else "C"
            suit_score = s_score if suit == "S" else c_score

        return RecognizedCard(card_id(rank, suit), rank, suit, float(rank_score), float(suit_score), rank_margin)

    def recognize(self, screen: np.ndarray) -> tuple[list[RecognizedCard], list[tuple[int, int, int, int]]]:
        rects = self.find_card_rects(screen)
        if not rects:
            return [], []
        return [self.recognize_card(screen, rect) for rect in rects], rects


def normalize_center_16_9_to_1080p(frame: np.ndarray) -> tuple[np.ndarray, int, int, int]:
    """裁剪居中 16:9 视口并等比归一化到 ``1920×1080``，返回 ``(img_1080, offset_x, full_w, full_h)``。"""
    full_h, full_w = frame.shape[:2]
    center_slice, offset_x, slice_w, slice_h = crop_center_16_9(frame)
    if slice_w == REF_W and slice_h == REF_H:
        return center_slice, offset_x, full_w, full_h
    interp = cv2.INTER_AREA if slice_w > REF_W else cv2.INTER_CUBIC
    img_1080 = cv2.resize(center_slice, (REF_W, REF_H), interpolation=interp)
    return img_1080, offset_x, full_w, full_h


def recognize_hand_wide(
    recognizer: CardRecognizer,
    frame: np.ndarray,
) -> tuple[list[RecognizedCard], list[tuple[int, int]]]:
    """在 16:9 或 20:9/21:9 帧上识别 5 张手牌，返回 ``(cards, design_click_centers)``。"""
    img_1080, offset_x, full_w, full_h = normalize_center_16_9_to_1080p(frame)
    cards, rects = recognizer.recognize(img_1080)
    centers_d = [
        slice_px_to_design(
            x + w * 0.5,
            y + h * 0.5,
            offset_x=offset_x,
            slice_w=REF_W,
            slice_h=REF_H,
            full_w=full_w,
            full_h=full_h,
        )
        for (x, y, w, h) in rects
    ]
    return cards, centers_d


def find_all_card_rects(img_1080: np.ndarray, search_zone: tuple[int, int, int, int] = HIGH_LOW_SEARCH_ZONE) -> list[tuple[int, int, int, int]]:
    """1:1 复刻 ``auto_bot.py:find_all_card_rects``（HSV 纯白过滤忽略紫黑暗牌）。"""
    sx, sy, sw, sh = search_zone
    roi = img_1080[sy : sy + sh, sx : sx + sw]
    if roi.size == 0:
        return []
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, (0, 0, 180), (180, 60, 255))
    contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 100 and h > 150:
            rects.append((sx + x, sy + y, w, h))
    rects.sort(key=lambda r: r[0])
    return rects


def get_real_card_value(card: RecognizedCard) -> int:
    """1:1 复刻 ``auto_bot.py:get_real_card_value``。"""
    if card.card_id == JOKER_ID:
        return 0
    raw = str(card.rank).upper().strip()
    if "." in raw:
        raw = raw.split(".")[-1]
    robust_map = {
        "2": 2, "TWO": 2, "3": 3, "THREE": 3, "4": 4, "FOUR": 4, "5": 5, "FIVE": 5,
        "6": 6, "SIX": 6, "7": 7, "SEVEN": 7, "8": 8, "EIGHT": 8, "9": 9, "NINE": 9,
        "10": 10, "TEN": 10, "11": 11, "J": 11, "JACK": 11, "12": 12, "Q": 12, "QUEEN": 12,
        "13": 13, "K": 13, "KING": 13, "14": 14, "A": 14, "ACE": 14, "1": 14,
    }
    return robust_map.get(raw, 8)


# ---------------------------------------------------------------------------
# 3. 1:1 移植记牌器、奖金稳定读数、结算确认与三阶段策略
# ---------------------------------------------------------------------------


class HighLowCounter:
    """1:1 复刻 ``auto_bot.py:HighLowCounter``（52 张普通牌点数计数）。"""

    def __init__(self) -> None:
        self.deck: dict[int, int] = {i: 4 for i in range(2, 15)}

    def reset(self) -> None:
        self.deck = {i: 4 for i in range(2, 15)}

    def remove_cards(self, cards_list: Sequence[int]) -> None:
        for card_val in cards_list:
            if self.deck.get(card_val, 0) > 0:
                self.deck[card_val] -= 1

    def get_best_choice_and_rate(self, current_card: int) -> tuple[str, float]:
        high_count = sum(cnt for val, cnt in self.deck.items() if val > current_card)
        low_count = sum(cnt for val, cnt in self.deck.items() if val < current_card)
        total_valid = high_count + low_count
        if total_valid == 0:
            return "high", 0.5
        high_rate = high_count / total_valid
        low_rate = low_count / total_valid
        return ("high", high_rate) if high_rate >= low_rate else ("low", low_rate)


def valid_next_reward(value: int) -> bool:
    return any(value == prize * (2**n) for prize in CHALLENGE_BASE_PRIZES for n in range(1, 33))


class ChallengeRewardReader:
    """1:1 复刻 ``third_party/high_low/challenge_reward.py:ChallengeRewardReader``。"""

    def __init__(self) -> None:
        self.last: int | None = None
        self.started: float | None = None
        self.candidate: int | None = None
        self.since: float | None = None
        self.samples: int = 0

    def reset_round(self) -> None:
        self.last = None
        self.reset_prompt()

    def reset_prompt(self) -> None:
        self.started = self.candidate = self.since = None
        self.samples = 0

    def observe(self, value: int, now: float) -> int | None:
        if self.started is None:
            self.started = now
        plausible = valid_next_reward(value)
        if self.last is not None:
            plausible = plausible and value in (self.last, self.last * 2)
        if not plausible:
            self.candidate = self.since = None
            self.samples = 0
        elif self.candidate != value:
            self.candidate, self.since, self.samples = value, now, 1
        else:
            self.samples += 1
        if self.samples >= 2 and self.since is not None and (now - self.since) >= 0.25:
            self.last = value
            return value
        if now - self.started >= 8.0:
            raise RuntimeError("挑战奖金无法确认，已停止。不会用错误金额或默认金额决定翻倍，请核对游戏画面。")
        return None


class SettlementReader:
    """1:1 复刻 ``third_party/high_low/settlement.py:SettlementReader``。"""

    def __init__(self) -> None:
        self.started: float | None = None
        self.candidate: int | None = None
        self.since: float | None = None
        self.samples: int = 0

    def reset(self) -> None:
        self.started = self.candidate = self.since = None
        self.samples = 0

    def observe(self, amount: int, now: float, expected: int | None = None) -> int | None:
        if self.started is None:
            self.started = now
        if (now - self.started) < 1.5 or amount <= 0 or (expected is not None and amount != expected):
            self.candidate = self.since = None
            self.samples = 0
        elif amount != self.candidate:
            self.candidate, self.since, self.samples = amount, now, 1
        else:
            self.samples += 1
        if self.samples >= 3 and self.since is not None and (now - self.since) >= 0.6:
            return self.candidate
        if now - self.started >= 8.0:
            raise RuntimeError("结算金额未能稳定确认，已停止且未将此笔入账。")
        return None


class PhasedStrategy:
    """1:1 复刻 ``third_party/high_low/phased_strategy.py:PhasedStrategy``（三阶段冲刺策略）。"""

    def __init__(self, stage: int = 0) -> None:
        if type(stage) is not int or not 0 <= stage <= 3:
            raise ValueError("Invalid saved strategy stage")
        self.stage = stage
        self.base_cash: int | None = None
        self.successes = 0
        self.pending_guess = False
        self.target_wins: int | None = None
        self.settling = False

    @property
    def complete(self) -> bool:
        return self.stage == 3

    def reset_round(self) -> None:
        self.base_cash = None
        self.successes = 0
        self.pending_guess = False
        self.target_wins = None
        self.settling = False

    def start_round(self, base_cash: int, coins: int) -> None:
        if base_cash not in CHALLENGE_BASE_PRIZES:
            raise ValueError(f"Unconfirmed initial poker reward: {base_cash}")
        if self.base_cash is not None:
            return
        self.base_cash = base_cash
        if self.stage == 1:
            candidates = [n for n in range(32) if coins + base_cash * (2**n) < 20000]
            if not candidates:
                raise RuntimeError("本局起手奖金已无法保留第三阶段，请手动处理。")
            self.target_wins = min(candidates, key=lambda n: (abs(base_cash * (2**n) - 6400), n))

    @property
    def expected_cash(self) -> int | None:
        return None if self.base_cash is None else self.base_cash * (2**self.successes)

    def guess_clicked(self) -> None:
        if self.base_cash is None:
            raise RuntimeError("尚未确认本局起手奖励，无法安全计数。")
        self.pending_guess = True

    def confirm_success(self) -> None:
        if self.pending_guess:
            self.successes += 1
            self.pending_guess = False

    def begin_settlement(self, cashout_requested: bool) -> None:
        if not self.settling:
            if not cashout_requested:
                self.confirm_success()
            self.settling = True

    def decide(self) -> str:
        if self.complete:
            return "stop"
        if self.base_cash is None:
            raise RuntimeError("尚未确认本局起手奖励。")
        if self.stage == 1 and self.target_wins is not None and self.successes >= self.target_wins:
            return "cashout"
        return "challenge"

    def stage_after_credit(self, _earned: int) -> int:
        return min(3, self.stage + 1)


def result_number_image(img: np.ndarray, zone: tuple[int, int, int, int]) -> np.ndarray | None:
    """1:1 复刻 ``reward_vision.py:result_number_image``（隔离结算青蓝数字）。"""
    x, y, w, h = zone
    roi = img[y : y + h, x : x + w]
    if roi.size == 0:
        return None
    mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), np.array([80, 90, 80]), np.array([115, 255, 255]))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    ids = [i for i in range(1, count) if stats[i, cv2.CC_STAT_HEIGHT] >= 20 and stats[i, cv2.CC_STAT_AREA] >= 80]
    if not ids:
        return None
    boxes = stats[ids]
    x1, y1 = int(boxes[:, 0].min()), int(boxes[:, 1].min())
    x2 = int((boxes[:, 0] + boxes[:, 2]).max())
    y2 = int((boxes[:, 1] + boxes[:, 3]).max())
    clean = np.isin(labels[y1:y2, x1:x2], ids).astype("uint8") * 255
    clean = cv2.copyMakeBorder(255 - clean, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    return cv2.resize(clean, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)


def challenge_number_image(img: np.ndarray, zone: tuple[int, int, int, int]) -> np.ndarray | None:
    """1:1 复刻 ``reward_vision.py:challenge_number_image``（隔离黄字挑战奖金并按基线聚类）。"""
    x, y, w, h = zone
    roi = img[y : y + h, x : x + w]
    if roi.size == 0:
        return None
    mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), np.array([15, 50, 50]), np.array([45, 255, 255]))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    components = [
        (i, tuple(int(v) for v in stats[i]))
        for i in range(1, count)
        if stats[i, cv2.CC_STAT_HEIGHT] >= 12 and stats[i, cv2.CC_STAT_AREA] >= 30
    ]
    if not components:
        return None
    groups = []
    for _, (_, yy, _, hh, _) in components:
        groups.append([(i, s) for i, s in components if abs(s[1] + s[3] / 2 - yy - hh / 2) < max(hh, s[3]) * 0.4])
    group = max(groups, key=lambda g: sum(s[4] for _, s in g))
    x1 = min(s[0] for _, s in group)
    y1 = min(s[1] for _, s in group)
    x2 = max(s[0] + s[2] for _, s in group)
    y2 = max(s[1] + s[3] for _, s in group)
    clean = np.isin(labels[y1:y2, x1:x2], [i for i, _ in group]).astype("uint8") * 255
    clean = cv2.copyMakeBorder(255 - clean, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
    return cv2.resize(clean, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)


def _ocr_digits_from_prepared(ocr: Any, prepared_gray: np.ndarray | None, *, tolerant: bool = False) -> int:
    if prepared_gray is None or ocr is None:
        return 0
    raw = ""
    rapid = getattr(ocr, "_rapid", None)
    text_rec = getattr(rapid, "text_recognizer", None)
    if callable(text_rec):
        try:
            bgr = cv2.cvtColor(prepared_gray, cv2.COLOR_GRAY2BGR) if prepared_gray.ndim == 2 else prepared_gray
            res, _ = text_rec([bgr])
            if res and res[0]:
                raw = str(res[0][0] or "").strip()
        except Exception:
            raw = ""
    if not raw:
        read_text = getattr(ocr, "read_text", None)
        if callable(read_text):
            try:
                bgr = cv2.cvtColor(prepared_gray, cv2.COLOR_GRAY2BGR) if prepared_gray.ndim == 2 else prepared_gray
                raw = str(read_text(bgr) or "").strip()
            except Exception:
                raw = ""
    cleaned = raw.upper().replace(",", "").replace("，", "").strip()
    if tolerant:
        cleaned = cleaned.translate(str.maketrans({"O": "0", "Q": "0", "I": "1", "L": "1", "S": "5", "B": "8"}))
    if cleaned.isascii() and cleaned.isdigit():
        return int(cleaned)
    m = re.search(r"\d{2,7}", cleaned) if tolerant else None
    return int(m.group(0)) if m else 0


def _read_zone_digits(ocr: Any, img_1080: np.ndarray, zone: tuple[int, int, int, int], *, is_result: bool) -> int:
    prepared = result_number_image(img_1080, zone) if is_result else challenge_number_image(img_1080, zone)
    val = _ocr_digits_from_prepared(ocr, prepared, tolerant=not is_result)
    if val > 0:
        return val
    # 兜底：若二进制裁图未出结果，尝试直接把原图区域交给离线 PP-OCRv6 识别
    read_text = getattr(ocr, "read_text", None)
    if callable(read_text):
        x, y, w, h = zone
        design_roi = (x * DESIGN_W / REF_W, y * DESIGN_H / REF_H, w * DESIGN_W / REF_W, h * DESIGN_H / REF_H)
        try:
            raw = str(read_text(img_1080, design_roi) or "")
            nums = re.findall(r"\d{2,7}", raw.replace(",", "").replace("，", ""))
            if nums:
                return int(nums[0])
        except Exception:
            pass
    return 0


# ---------------------------------------------------------------------------
# 4. 7 状态机检测 + 双策略风控（legacy / phased + 兼容别名）
# ---------------------------------------------------------------------------


def _match_tpl_score(frame: np.ndarray, tpl: np.ndarray | None, *, ref_h: int = REF_H) -> float:
    hit = match_template_height_scaled(frame, tpl, ref_h=ref_h, threshold=0.0)
    return float(hit[2]) if hit is not None else -1.0


def is_success_prompt(frame: np.ndarray, recognizer: CardRecognizer) -> bool:
    """1:1 复刻 PC ``auto_bot.py:is_success_prompt``（比较 ``success_zh.png`` 与 ``chance_zh.png`` 模板分）。

    严禁用 ``"成功" in all_txt``，避免把首轮提示「挑战加倍成功的话」误判为已翻倍成功态。
    """
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return False
    succ_score = _match_tpl_score(frame, recognizer.zh_icons.get("success"), ref_h=REF_H)
    chance_score = _match_tpl_score(frame, recognizer.zh_icons.get("chance"), ref_h=REF_H)
    return succ_score >= 0.80 and succ_score >= chance_score


def detect_high_low_state(
    frame: np.ndarray,
    items: list[Any],
    recognizer: CardRecognizer,
) -> str:
    """模板优先（8 张 ``zh/*.png`` + 5 张通用图标，高度等比缩放适配 16:9/20:9），OCR 仅作兜底。"""
    if is_loading_or_tips_screen(items):
        return "UNKNOWN"

    # 1. 模板优先匹配（1:1 对照 PC auto_bot.py:detect_game_state）
    if isinstance(frame, np.ndarray) and frame.size > 0:
        tpl_th = 0.80
        if match_template_height_scaled(frame, recognizer.zh_icons.get("full"), ref_h=REF_H, threshold=tpl_th) is not None:
            return "FULL"
        if match_template_height_scaled(frame, recognizer.zh_icons.get("start"), ref_h=REF_H, threshold=tpl_th) is not None:
            return "START_BET"
        if match_template_height_scaled(frame, recognizer.icons.get("replace"), ref_h=REF_H, threshold=0.78) is not None:
            return "HOLD_CARDS"
        if match_template_height_scaled(frame, recognizer.zh_icons.get("proceed"), ref_h=REF_H, threshold=tpl_th) is not None:
            return "TAP_TO_PROCEED"
        if match_template_height_scaled(frame, recognizer.icons.get("high"), ref_h=REF_H, threshold=0.78) is not None:
            return "HIGH_LOW"
        if match_template_height_scaled(frame, recognizer.zh_icons.get("result"), ref_h=REF_H, threshold=tpl_th) is not None:
            return "RESULT"
        if (
            match_template_height_scaled(frame, recognizer.zh_icons.get("fail"), ref_h=REF_H, threshold=tpl_th) is not None
            or match_template_height_scaled(frame, recognizer.zh_icons.get("toobad"), ref_h=REF_H, threshold=tpl_th) is not None
        ):
            return "FAIL"
        if (
            match_template_height_scaled(frame, recognizer.zh_icons.get("chance"), ref_h=REF_H, threshold=tpl_th) is not None
            or match_template_height_scaled(frame, recognizer.zh_icons.get("success"), ref_h=REF_H, threshold=tpl_th) is not None
        ):
            return "ASK_CHALLENGE"

    # 2. 视觉留牌页兜底（5 张正面牌 + 紫底白边按钮）
    if isinstance(frame, np.ndarray) and frame.size > 0:
        img_1080, _, _, _ = normalize_center_16_9_to_1080p(frame)
        sel_ok, _, _ = recognizer.selection_phase_score(img_1080)
        if sel_ok and recognizer.hold_screen_score(img_1080)[0]:
            return "HOLD_CARDS"

    # 3. OCR 兜底：START_BET / HOLD_CARDS 严格置于 ASK_CHALLENGE 之前
    all_txt = "".join(_compact(getattr(it, "text", "")).lower() for it in items) if items else ""
    if not all_txt:
        return "UNKNOWN"
    if any(w in all_txt for w in _FULL_WORDS):
        return "FULL"
    if any(w in all_txt for w in _FAIL_WORDS):
        return "FAIL"
    if find_any_ci(items, ("HIGH",)) is not None and find_any_ci(items, ("LOW",)) is not None:
        return "HIGH_LOW"
    if any(w in all_txt for w in _START_WORDS):
        return "START_BET"
    if any(w in all_txt for w in _HOLD_REPLACE_WORDS):
        return "HOLD_CARDS"
    if any(w in all_txt for w in _RESULT_WORDS):
        return "RESULT"
    if any(w in all_txt for w in _ASK_CHANCE_WORDS):
        return "ASK_CHALLENGE"
    if any(w in all_txt for w in _PROCEED_WORDS):
        return "TAP_TO_PROCEED"
    return "UNKNOWN"


def _is_mobile_high_low_ready(frame: np.ndarray, items: list[Any], just_entered: bool = False) -> bool:
    if not items and not _is_high_low_backdrop(frame):
        return False
    screen = classify(items, frame) if items else Screen.UNKNOWN
    if screen is not Screen.UNKNOWN:
        return False
    txt = " ".join(_compact(getattr(it, "text", "")).lower() for it in items) if items else ""
    if any(bad in txt for bad in (*_FISHING_READY_TOKENS, "活动", "演出", "扭蛋", "任务", "成就")):
        return False
    if items:
        if find_any_ci(items, ("HIGH",)) is not None and find_any_ci(items, ("LOW",)) is not None:
            return True
        if any(tok in txt for tok in ("high&low", "highlow", "highelow", "押注并开始", "请选择要留下的卡片", "两对以上")):
            return True
    return just_entered and _is_high_low_backdrop(frame)


def decide_legacy_challenge(
    daily_coins: int,
    current_cashout: int,
    next_reward: int,
    win_rate: float,
    *,
    target_limit: int = TARGET_LIMIT,
    min_win_rate: float = 0.60,
    sprint_cashout: int = 10000,
) -> tuple[str, str]:
    """1:1 复刻 ``auto_bot.py`` 规则 1（冲刺期）与规则 2（19800 垫刀期）风控决策。"""
    if daily_coins >= target_limit:
        if current_cashout >= sprint_cashout:
            return "cashout", f"冲刺期达标（在手 {current_cashout} >= {sprint_cashout}）"
        return "challenge", f"冲刺期追击（在手 {current_cashout} -> {next_reward}）"
    if daily_coins + current_cashout <= target_limit and daily_coins + next_reward > target_limit:
        return "cashout", f"防提前爆破上限（再翻倍将达 {daily_coins + next_reward} > {target_limit}）"
    if daily_coins + current_cashout > target_limit:
        if current_cashout >= sprint_cashout:
            return "cashout", f"意外天胡直接破万（{current_cashout}）"
        return "challenge", f"已超上限且未破万（{current_cashout}），继续搏翻倍"
    if win_rate < min_win_rate:
        return "cashout", f"胜率偏低 ({win_rate:.1%} < {min_win_rate:.0%}) 见好就收垫刀"
    return "challenge", f"利润安全且胜率={win_rate:.1%}，继续翻倍"


def _click_icon_or_text(
    nav: GameNavigator,
    frame: np.ndarray,
    items: list[Any],
    recognizer: CardRecognizer,
    icon_key: str,
    text_words: tuple[str, ...],
    label: str,
    *,
    threshold: float = 0.72,
    fallback_pt_16: tuple[int, int] | None = None,
    zh_icon_key: str | None = None,
) -> bool:
    if zh_icon_key:
        zh_hit = match_template_height_scaled(frame, recognizer.zh_icons.get(zh_icon_key), ref_h=REF_H, threshold=threshold)
        if zh_hit is not None:
            nav.tap((zh_hit[0], zh_hit[1]), label)
            return True
    if icon_key:
        hit = match_template_height_scaled(frame, recognizer.icons.get(icon_key), ref_h=REF_H, threshold=threshold)
        if hit is not None:
            nav.tap((hit[0], hit[1]), label)
            return True
    it = find_any_ci(items, text_words)
    if it is not None:
        nav.tap(center(it), label)
        return True
    if fallback_pt_16 is not None:
        sw, sh = nav_size(nav, frame)
        nav.tap(wide_point(fallback_pt_16, sw, sh, anchor="center"), label)
        return True
    return False


HL_TABLE_CLOSE_XY: tuple[int, int] = (1102, 48)


def detect_high_low_close_button(frame: np.ndarray | None) -> tuple[int, int] | None:
    """视觉定位猜高低牌桌页右上角紫色圆形白 × 按钮，返回 1280×720 归一化设计坐标（未检出返回 None）。"""
    if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim != 3:
        return None
    fh, fw = frame.shape[:2]
    if fw <= 0 or fh <= 0:
        return None
    x0 = max(0, int(round(fw * 0.72)))
    y1 = min(fh, max(1, int(round(fh * 0.16))))
    sub = frame[0:y1, x0:fw]
    if sub.size == 0:
        return None
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    purple = (
        (hsv[:, :, 0] >= 125)
        & (hsv[:, :, 0] <= 158)
        & (hsv[:, :, 1] >= 85)
        & (hsv[:, :, 2] >= 140)
    ).astype(np.uint8) * 255
    scale = fh / float(DESIGN_H)
    min_dim = max(8.0, 30.0 * scale)
    max_dim = max(min_dim + 4.0, 90.0 * scale)
    k = max(3, int(round(3.0 * scale)) | 1)
    closed = cv2.morphologyEx(purple, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, _cc, stats, centroids = cv2.connectedComponentsWithStats(closed, 8)
    white_mask = (hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 210)
    best_pt: tuple[int, int] | None = None
    best_score = -1.0
    for i in range(1, n):
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if not (min_dim <= bw <= max_dim and min_dim <= bh <= max_dim):
            continue
        aspect = bw / float(max(1, bh))
        if not (0.75 <= aspect <= 1.35):
            continue
        sub_white = white_mask[by : by + bh, bx : bx + bw]
        if sub_white.size == 0:
            continue
        yy, xx = np.ogrid[:bh, :bw]
        cy_l = (bh - 1) * 0.5
        cx_l = (bw - 1) * 0.5
        rx = max(1.0, bw * 0.5)
        ry = max(1.0, bh * 0.5)
        in_circle = ((xx - cx_l) / rx) ** 2 + ((yy - cy_l) / ry) ** 2 <= 1.0
        circle_px = int(in_circle.sum())
        if circle_px <= 0:
            continue
        white_in_circle = int((sub_white & in_circle).sum())
        white_ratio = float(white_in_circle) / float(circle_px)
        if white_ratio < 0.10:
            continue
        fill_ratio = float(area) / float(circle_px)
        combined_ratio = float(area + white_in_circle) / float(circle_px)
        if fill_ratio < 0.18 or combined_ratio < 0.50:
            continue
        score = min(1.0, combined_ratio) + min(0.5, fill_ratio) - abs(aspect - 1.0) * 0.5
        if score > best_score:
            best_score = score
            gx = x0 + float(centroids[i][0])
            gy = float(centroids[i][1])
            best_pt = (
                max(0, min(DESIGN_W - 1, int(round(gx * DESIGN_W / float(fw))))),
                max(0, min(DESIGN_H - 1, int(round(gy * DESIGN_H / float(fh))))),
            )
    return best_pt


def _exit_high_low_table_if_open(nav: GameNavigator, card_rec: CardRecognizer) -> bool:
    """任务正常结束前若仍停留在 START_BET 牌桌页，优先视觉检出并点击右上角紫色圆形 × 退出牌桌返回乐园。"""
    closed_once = False
    for _ in range(3):
        if nav.stop.is_set():
            return False
        screen, items = nav.look(still_ok=True)
        if screen in (Screen.HOME, Screen.PARK):
            return True
        if find_any_ci(items, ("确定中途离开房间", "失去已经押注")) is not None:
            leave_btn = find_any_ci(items, ("退出房间",))
            if leave_btn is not None:
                nav.tap(center(leave_btn), "移动猜高低·确认退出牌桌")
                nav._sleep(0.8)
                continue
        frame = getattr(nav, "_frame", None)
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            break
        cur_state = detect_high_low_state(frame, items, card_rec)
        if cur_state == "START_BET" and not closed_once:
            sw, sh = nav_size(nav, frame)
            close_pt = detect_high_low_close_button(frame) or wide_point(HL_TABLE_CLOSE_XY, sw, sh, anchor="right")
            nav.tap(close_pt, "移动猜高低·退出牌桌")
            closed_once = True
            nav._sleep(0.8)
            continue
        break
    return closed_once


def run_mobile_high_low(
    nav: GameNavigator,
    *,
    strategy: str = "balanced",
    max_coins: int = 20000,
    max_games: int = 0,
    max_seconds: float = 0.0,
    auto_nav: bool = True,
    recognizer_override: CardRecognizer | None = None,
    record_path: str | Path | None = None,
) -> dict[str, Any]:
    """移动端 1:1 猜高低（强欲扑克）运行入口（支持 ``legacy``/``phased`` 及 ``balanced``/``aggressive``/``conservative``）。"""
    st_norm = str(strategy or "balanced").strip().lower()
    if st_norm == "phased":
        mode_kind = "phased"
        min_win_rate = 0.60
    elif st_norm == "aggressive":
        mode_kind = "legacy"
        min_win_rate = 0.50
    elif st_norm == "conservative":
        mode_kind = "legacy"
        min_win_rate = 0.70
    else:
        mode_kind = "legacy"
        min_win_rate = 0.60

    eff_max_coins = max(0, int(max_coins))
    eff_max_games = max(0, int(max_games))
    eff_max_s = max(0.0, float(max_seconds))

    if auto_nav and not nav.stop.is_set():
        _, init_items = nav.look(still_ok=True)
        if not (isinstance(nav._frame, np.ndarray) and _is_mobile_high_low_ready(nav._frame, init_items, False)):
            logger.info("移动猜高低：通过地图前往电玩巨蛋城赌场区...")
            _navigate_via_map(nav, "high_low", allow_zone_switch=True)
            if nav.stop.is_set():
                return {"games": 0, "wins": 0, "fails": 0, "coins_collected": 0, "stopped": True, "danger_blocked": False}
            entered = _enter_minigame_from_park(nav, "high_low", _is_mobile_high_low_ready)
            if not entered:
                return {"games": 0, "wins": 0, "fails": 0, "coins_collected": 0, "stopped": nav.stop.is_set(), "danger_blocked": False}

    card_rec = recognizer_override if recognizer_override is not None else CardRecognizer(ASSET_DIR)
    counter = HighLowCounter()
    reward_reader = ChallengeRewardReader()
    settlement_reader = SettlementReader()

    rec_file = _resolve_daily_record_path(nav, record_path=record_path)
    session_day = record_day()
    saved_rec = read_daily_record(rec_file, today=session_day)
    daily_coins = int(saved_rec.get("coins", 0) or 0)
    daily_fails = int(saved_rec.get("fails", 0) or 0)
    daily_wins = int(saved_rec.get("wins", 0) or 0)
    wins_complete = bool(saved_rec.get("wins_complete", True))
    saved_stage = int(saved_rec.get("phased_stage", 0) or 0)
    saved_stage = saved_stage if 0 <= saved_stage <= 3 else 0
    phased = PhasedStrategy(saved_stage) if mode_kind == "phased" else None

    def _persist_daily() -> None:
        stage_to_save = phased.stage if phased is not None else saved_stage
        rec_data = empty_daily_record(session_day)
        rec_data.update(
            coins=daily_coins,
            fails=daily_fails,
            wins=daily_wins,
            wins_complete=wins_complete,
            phased_stage=stage_to_save,
        )
        try:
            write_daily_record(rec_file, rec_data)
        except Exception as exc:
            logger.warning("移动猜高低：保存当日账目失败：%s", exc)

    def _refresh_day() -> None:
        nonlocal session_day, daily_coins, daily_fails, daily_wins, wins_complete, saved_stage
        cur_day = record_day()
        if cur_day != session_day:
            session_day = cur_day
            daily_coins = daily_fails = daily_wins = saved_stage = 0
            wins_complete = True
            if phased is not None:
                phased.stage = 0
            _persist_daily()
            logger.info("移动猜高低：检测到新游戏日 %s，已重置当日代币与三阶段进度", session_day)

    t_start = time.monotonic()
    session_games = 0
    session_wins = 0
    session_fails = 0
    session_coins = 0
    danger_blocked = False
    normal_exit = False
    has_tallied = False
    has_recorded_fail = False
    expected_cashout: int | None = None
    upcoming_card_val: int | None = None
    unknown_streak = 0
    last_state = ""
    target_limit = min(TARGET_LIMIT, eff_max_coins - 200) if eff_max_coins >= 2000 else TARGET_LIMIT

    logger.info(
        "移动猜高低启动：策略=%s | 当日累计代币=%d | 胜=%d / 负=%d | 三阶段=%d/3 | 账本=%s",
        st_norm,
        daily_coins,
        daily_wins,
        daily_fails,
        phased.stage if phased is not None else saved_stage,
        rec_file,
    )

    try:
        while not nav.stop.is_set():
            _refresh_day()
            now = time.monotonic()
            if eff_max_s > 0.0 and (now - t_start) >= eff_max_s:
                logger.info("移动猜高低：已达最大时长 %.1fs，自动停止", eff_max_s)
                normal_exit = True
                break
            if eff_max_games > 0 and session_games >= eff_max_games:
                logger.info("移动猜高低：已达目标局数 %d，自动停止", session_games)
                normal_exit = True
                break
            if eff_max_coins > 0 and daily_coins >= eff_max_coins:
                logger.info("移动猜高低：当日累计入账 %d >= 上限 %d，自动停止", daily_coins, eff_max_coins)
                normal_exit = True
                break
            if phased is not None and phased.complete:
                logger.info("移动猜高低[三阶段]：今日三个阶段已全部入账完成，自动停止")
                normal_exit = True
                break

            _, items = nav.look(still_ok=True)
            frame = getattr(nav, "_frame", None)
            if not isinstance(frame, np.ndarray) or frame.size == 0:
                nav._sleep(0.35)
                continue

            if has_danger_prompt(items):
                cancel_danger_prompt(nav, items, "移动猜高低")
                danger_blocked = True
                break

            state = detect_high_low_state(frame, items, card_rec)
            if state != last_state:
                logger.info("移动猜高低·状态切换：%s -> %s", last_state or "INIT", state)
                last_state = state
            if state != "UNKNOWN":
                unknown_streak = 0
            if state in ("START_BET", "HOLD_CARDS"):
                has_tallied = False
                settlement_reader.reset()
                reward_reader.reset_round()
                expected_cashout = None
                if phased is not None:
                    phased.reset_round()
            elif state in ("HIGH_LOW", "FAIL", "RESULT"):
                reward_reader.reset_prompt()
            if state != "FAIL":
                has_recorded_fail = False

            if state == "FULL":
                logger.info("移动猜高低：检测到今日代币上限提示，安全结束")
                normal_exit = True
                break

            if state == "START_BET":
                counter.reset()
                upcoming_card_val = None
                _click_icon_or_text(
                    nav, frame, items, card_rec, "", _START_WORDS, "移动猜高低·押注并开始",
                    threshold=0.78, fallback_pt_16=(640, 585), zh_icon_key="start",
                )
                nav._sleep(0.9)
                continue

            if state == "HOLD_CARDS":
                cards, centers_d = recognize_hand_wide(card_rec, frame)
                if len(cards) == 5:
                    hand_ids = [c.card_id for c in cards]
                    counter.remove_cards([get_real_card_value(c) for c in cards if c.card_id != JOKER_ID])
                    best, _ = calculate_best_pure_python(hand_ids, "standard")
                    logger.info(
                        "移动猜高低·留牌：%s -> 保留索引 %s (EV=%.2f)",
                        " ".join(card_text(cid) for cid in hand_ids),
                        best.held_indices,
                        best.expected_payout,
                    )
                    for idx in best.held_indices:
                        nav.tap(centers_d[idx], f"移动猜高低·留牌#{idx}")
                        nav._sleep(0.15)
                    nav._sleep(0.25)
                    _click_icon_or_text(
                        nav, frame, items, card_rec, "replace", _HOLD_REPLACE_WORDS,
                        "移动猜高低·换牌", threshold=0.68, fallback_pt_16=(640, 580),
                    )
                    nav._sleep(0.9)
                else:
                    logger.info("移动猜高低·留牌：本帧仅识别到 %d/5 张牌，等待下一帧复检", len(cards))
                    nav._sleep(0.35)
                continue

            if state == "TAP_TO_PROCEED":
                sw, sh = nav_size(nav, frame)
                nav.tap(wide_point((640, 360), sw, sh, anchor="center"), "移动猜高低·点击继续")
                nav._sleep(0.55)
                continue

            if state == "ASK_CHALLENGE":
                if phased is not None:
                    is_succ = is_success_prompt(frame, card_rec)
                    if phased.base_cash is None:
                        if is_succ:
                            logger.warning("移动猜高低[三阶段]：当前已在翻倍途中（检测到 success 模板），无法恢复成功次数，安全退出")
                            break
                        img_1080, _, _, _ = normalize_center_16_9_to_1080p(frame)
                        raw_reward = _read_zone_digits(getattr(nav, "ocr", None), img_1080, REWARD_ZONE, is_result=False)
                        try:
                            next_reward = reward_reader.observe(raw_reward, time.monotonic())
                        except RuntimeError as exc:
                            logger.warning("移动猜高低：%s", exc)
                            break
                        if next_reward is None:
                            nav._sleep(0.25)
                            continue
                        phased.start_round(next_reward // 2, daily_coins)
                    elif is_succ:
                        phased.confirm_success()
                    action = phased.decide()
                    goal = "游戏自动结算" if phased.target_wins is None else f"{phased.target_wins} 次成功"
                    logger.info(
                        "移动猜高低[三阶段]：第 %d/3 阶段 | 已成功 %d 次 | 目标=%s | 决策=%s",
                        phased.stage + 1,
                        phased.successes,
                        goal,
                        "见好就收" if action == "cashout" else "继续翻倍",
                    )
                    if action == "cashout":
                        if _click_icon_or_text(
                            nav, frame, items, card_rec, "cross", ("见好就收", "收手", "collect", "やめる", "取消"),
                            "移动猜高低·见好就收", threshold=0.55, fallback_pt_16=(420, 575),
                        ):
                            expected_cashout = phased.expected_cash
                    else:
                        _click_icon_or_text(
                            nav, frame, items, card_rec, "check", ("挑战", "继续", "double", "チャレンジ", "确定"),
                            "移动猜高低·继续翻倍", threshold=0.55, fallback_pt_16=(860, 575),
                        )
                    nav._sleep(0.55)
                    continue

                img_1080, _, _, _ = normalize_center_16_9_to_1080p(frame)
                raw_reward = _read_zone_digits(getattr(nav, "ocr", None), img_1080, REWARD_ZONE, is_result=False)
                if raw_reward <= 0:
                    m_nums = re.findall(r"\d{3,6}", "".join(_compact(getattr(it, "text", "")) for it in items))
                    if m_nums:
                        cand_n = int(m_nums[0])
                        if valid_next_reward(cand_n):
                            raw_reward = cand_n
                try:
                    next_reward = reward_reader.observe(raw_reward, time.monotonic())
                except RuntimeError as exc:
                    logger.warning("移动猜高低：%s", exc)
                    break
                if next_reward is None:
                    nav._sleep(0.25)
                    continue
                current_cashout = next_reward // 2
                _, wr = counter.get_best_choice_and_rate(upcoming_card_val) if upcoming_card_val is not None else ("high", 1.0)
                action, reason = decide_legacy_challenge(
                    daily_coins,
                    current_cashout,
                    next_reward,
                    wr,
                    target_limit=target_limit,
                    min_win_rate=min_win_rate,
                )
                logger.info("移动猜高低·风控：在手=%d 下轮=%d -> %s（%s）", current_cashout, next_reward, action.upper(), reason)
                if action == "cashout":
                    if _click_icon_or_text(
                        nav, frame, items, card_rec, "cross", ("见好就收", "收手", "collect", "やめる", "取消"),
                        "移动猜高低·见好就收", threshold=0.55, fallback_pt_16=(420, 575),
                    ):
                        expected_cashout = current_cashout
                else:
                    _click_icon_or_text(
                        nav, frame, items, card_rec, "check", ("挑战", "继续", "double", "チャレンジ", "确定"),
                        "移动猜高低·继续翻倍", threshold=0.55, fallback_pt_16=(860, 575),
                    )
                nav._sleep(0.55)
                continue

            if state == "HIGH_LOW":
                if phased is not None and phased.base_cash is None:
                    logger.warning("移动猜高低[三阶段]：当前已在翻倍途中，无法恢复本局成功次数，安全退出")
                    break
                img_1080, _, _, _ = normalize_center_16_9_to_1080p(frame)
                rects = find_all_card_rects(img_1080, HIGH_LOW_SEARCH_ZONE)
                if not rects:
                    logger.warning("移动猜高低：HIGH_LOW 画面未识别到任何白色明牌，拒绝盲点并等待下一帧重试")
                    nav._sleep(0.45)
                    continue
                cur_rect = rects[-1]
                old_right_x = cur_rect[0]
                single = card_rec.recognize_card(img_1080, cur_rect)
                if single.card_id == JOKER_ID:
                    nav._sleep(0.45)
                    continue
                cur_val = get_real_card_value(single)
                counter.remove_cards([cur_val])
                choice, rate = counter.get_best_choice_and_rate(cur_val)
                logger.info("移动猜高低：明牌=%s 选=%s (胜率=%.1f%%)", single.rank, choice.upper(), rate * 100.0)
                if choice == "high":
                    guessed = _click_icon_or_text(
                        nav, frame, items, card_rec, "high", ("HIGH", "高", "大", "ハイ"),
                        "移动猜高低·HIGH", threshold=0.72, fallback_pt_16=(860, 470),
                    )
                else:
                    guessed = _click_icon_or_text(
                        nav, frame, items, card_rec, "low", ("LOW", "低", "小", "ロー"),
                        "移动猜高低·LOW", threshold=0.72, fallback_pt_16=(860, 575),
                    )
                if phased is not None and guessed:
                    phased.guess_clicked()
                upcoming_card_val = None
                src = getattr(nav, "source", None)
                if src is not None and hasattr(src, "grab"):
                    for i_f in range(25):
                        if nav.stop.is_set():
                            break
                        nav._sleep(0.04)
                        flip_raw, _ = src.grab()
                        if not isinstance(flip_raw, np.ndarray) or flip_raw.size == 0:
                            continue
                        flip_1080, _, _, _ = normalize_center_16_9_to_1080p(flip_raw)
                        new_rects = find_all_card_rects(flip_1080, HIGH_LOW_SEARCH_ZONE)
                        if new_rects and new_rects[-1][0] > old_right_x + 50:
                            nc = card_rec.recognize_card(flip_1080, new_rects[-1])
                            if nc.card_id != JOKER_ID:
                                upcoming_card_val = get_real_card_value(nc)
                                logger.info("移动猜高低·预判：第 %d 帧追踪到下一张明牌=%s", i_f + 1, nc.rank)
                                break
                nav._sleep(0.55)
                continue

            if state == "FAIL":
                if not has_recorded_fail:
                    _refresh_day()
                    daily_fails += 1
                    session_fails += 1
                    session_games += 1
                    has_recorded_fail = True
                    _persist_daily()
                    np_val = calculate_net_profit(daily_coins, daily_fails, daily_wins, wins_complete)
                    logger.info("移动猜高低：本局失败（当日累计失败 %d，今日净利润=%s）", daily_fails, np_val)
                nav._sleep(0.7)
                _click_icon_or_text(nav, frame, items, card_rec, "check", ("确定", "继续", "ok"), "移动猜高低·失败确认", threshold=0.55, fallback_pt_16=(640, 585))
                nav._sleep(0.8)
                continue

            if state == "RESULT":
                if not has_tallied:
                    if settlement_reader.started is None:
                        logger.info("移动猜高低：进入结算界面，等待结算蓝字稳定确认...")
                    if phased is not None:
                        phased.begin_settlement(expected_cashout is not None)
                        if phased.expected_cash is None:
                            logger.warning("移动猜高低[三阶段]：缺少本局翻倍记录，无法核对入账，安全退出")
                            break
                        expected_cashout = phased.expected_cash
                    img_1080, _, _, _ = normalize_center_16_9_to_1080p(frame)
                    amount = _read_zone_digits(getattr(nav, "ocr", None), img_1080, RESULT_REWARD_ZONE, is_result=True)
                    try:
                        earned = settlement_reader.observe(amount, time.monotonic(), expected_cashout)
                    except RuntimeError as exc:
                        logger.warning("移动猜高低：%s", exc)
                        break
                    if earned is None:
                        nav._sleep(0.2)
                        continue
                    _refresh_day()
                    daily_coins += earned
                    daily_wins += 1
                    session_coins += earned
                    session_wins += 1
                    session_games += 1
                    has_tallied = True
                    if phased is not None:
                        phased.stage = phased.stage_after_credit(earned)
                    _persist_daily()
                    np_val = calculate_net_profit(daily_coins, daily_fails, daily_wins, wins_complete)
                    logger.info(
                        "移动猜高低：结算真实入账 +%d（当日累计 %d，胜 %d / 负 %d，今日净利润=%s）",
                        earned,
                        daily_coins,
                        daily_wins,
                        daily_fails,
                        np_val,
                    )
                nav._sleep(0.7)
                _click_icon_or_text(nav, frame, items, card_rec, "check", ("确定", "继续", "ok"), "移动猜高低·结算确认", threshold=0.55, fallback_pt_16=(640, 585))
                nav._sleep(0.8)
                if phased is not None and phased.complete:
                    logger.info("移动猜高低[三阶段]：三个目标均已成功入账，停止挂机")
                    normal_exit = True
                    break
                continue

            unknown_streak += 1
            if unknown_streak in (6, 18):
                save_fn = getattr(nav, "save_debug", None)
                if callable(save_fn):
                    try:
                        save_fn("mobile_hl_unknown")
                    except Exception:
                        pass
            nav._sleep(0.45)

        if normal_exit and not nav.stop.is_set() and not danger_blocked:
            _exit_high_low_table_if_open(nav, card_rec)
    finally:
        safe_release_all(nav)

    return {
        "games": session_games,
        "wins": session_wins,
        "fails": session_fails,
        "coins_collected": session_coins,
        "daily_coins": daily_coins,
        "daily_wins": daily_wins,
        "daily_fails": daily_fails,
        "phased_stage": phased.stage if phased is not None else saved_stage,
        "strategy": st_norm,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "stopped": bool(nav.stop.is_set()),
        "danger_blocked": danger_blocked,
    }


# ---------------------------------------------------------------------------
# 5. 轻量化旧签名兼容包装（避免旧导入报错）
# ---------------------------------------------------------------------------


def parse_card_rank(text: str) -> int | None:
    raw = str(text or "").strip().upper()
    if not raw:
        return None
    if "JOKER" in raw or raw == "JK":
        return 15
    mapping = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10, "J": 11, "Q": 12, "K": 13, "A": 14}
    m = re.search(r"\b(10|[2-9JQKA])\b", re.sub(r"[^0-9A-Z]+", " ", raw))
    return mapping.get(m.group(1)) if m else mapping.get(re.sub(r"\s+", "", raw))


@dataclass(frozen=True)
class HighLowDecision:
    action: str
    p_high: float
    p_low: float
    p_tie: float
    win_prob: float
    reason: str


class HighLowEngine(HighLowCounter):
    """兼容旧单测/调用方的轻量接口（底层基于真实 ``HighLowCounter``）。"""

    def __init__(self, *, strategy: str = "balanced", include_jokers: int = 1) -> None:
        super().__init__()
        self.strategy = str(strategy or "balanced").strip().lower()
        self.include_jokers = int(include_jokers)

    def reset_deck(self) -> None:
        self.reset()

    def record_seen(self, rank: int) -> None:
        if 2 <= rank <= 14:
            self.remove_cards([rank])

    def decide(
        self,
        current_rank: int,
        *,
        current_coins: int = 0,
        max_coins: int = 20000,
        streak: int = 0,
    ) -> HighLowDecision:
        if max_coins > 0 and current_coins >= max_coins:
            return HighLowDecision("cashout", 0.0, 0.0, 0.0, 0.0, f"已达止盈上限 {current_coins}>={max_coins}")
        choice, rate = self.get_best_choice_and_rate(0 if current_rank == 15 else current_rank)
        if current_rank == 15:
            choice, rate = "low", 1.0
        high_cnt = sum(cnt for val, cnt in self.deck.items() if val > current_rank)
        low_cnt = sum(cnt for val, cnt in self.deck.items() if val < current_rank)
        tie_cnt = self.deck.get(current_rank, 0)
        tot = max(1, high_cnt + low_cnt + tie_cnt)
        _ = streak
        return HighLowDecision(choice, high_cnt / tot, low_cnt / tot, tie_cnt / tot, rate, f"strategy={self.strategy}")
