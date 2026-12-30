"""移动端纯净 Python 小游戏引擎（M3-B）：自动钓鱼 / 猜高低 / 浮排大战（Puka Puka Fight）。

设计约束：
1. 仅依赖 Python 标准库、``numpy``、``cv2`` 与 ``holodreams_auto`` 移动端核心，严禁导入 ``third_party/`` 或桌面库；
2. 全面支持 16:9 与 20:9/21:9 宽屏，所有坐标与 ROI 经 ``screens.py`` 三锚点辅助换算并保持 16:9 数学恒等；
3. 严格执行 0 钻石红线：遇到红/蓝钻石或付费购买弹窗立即安全取消并停止操作；
4. 所有循环均响应 ``nav.stop`` 并在 ``finally`` 释放全部活跃触点，杜绝卡键/卡触控。
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .geometry import is_wide_aspect
from .minigames import (
    _CAPSULE_DANGER_WORDS,
    _FISHING_READY_TOKENS,
    _enter_minigame_from_park,
    _is_high_low_backdrop,
    _navigate_via_map,
)
from .nav.daily import BTN_TOP_CLOSE, has_confirm
from .nav.navigator import DESIGN_H, DESIGN_W, GameNavigator
from .nav.screens import (
    Rect,
    Screen,
    _compact,
    center,
    classify,
    find,
    frame_size,
    in_roi,
    loading,
    wide_point,
    wide_roi,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 通用安全护栏与坐标工具
# ---------------------------------------------------------------------------

_MOBILE_DANGER_TOKENS: tuple[str, ...] = (
    *_CAPSULE_DANGER_WORDS,
    "使用钻石",
    "消耗钻石",
    "用钻石",
    "充值",
    "purchase",
    "shop",
)
_CANCEL_BUTTON_WORDS: tuple[str, ...] = ("取消", "关闭", "不", "cancel", "close", "no", "戻る", "취소")

# 钓鱼（1280×720 设计坐标，16:9 基准）
FISHING_BAR_ROI_16: Rect = (360, 560, 560, 95)
FISHING_BITE_ROI_16: Rect = (480, 140, 320, 260)
BTN_FISHING_CAST_16: tuple[int, int] = (1085, 585)
BTN_FISHING_REEL_16: tuple[int, int] = (1085, 585)
BTN_FISHING_CONTINUE_16: tuple[int, int] = (640, 610)
_FISHING_CAST_WORDS: tuple[str, ...] = ("抛竿", "投竿", "开始钓鱼", "钓鱼", "cast", "fish", "投げる", "던지기")
_FISHING_BITE_WORDS: tuple[str, ...] = ("咬钩", "拉竿", "收竿", "拉起", "hit", "bite", "pull", "reel", "ヒット", "입질")
_FISHING_RESULT_WORDS: tuple[str, ...] = (
    "钓到了",
    "钓到的鱼",
    "尺寸",
    "刷新纪录",
    "新纪录",
    "继续",
    "再钓一次",
    "下一步",
    "continue",
    "next",
    "ok",
    "つぎへ",
    "다음",
)

# 猜高低（1280×720 设计坐标，16:9 基准）
HIGH_LOW_CARD_ROI_16: Rect = (470, 200, 340, 260)
HIGH_LOW_COINS_ROI_16: Rect = (20, 15, 420, 110)
BTN_HL_HIGH_16: tuple[int, int] = (860, 470)
BTN_HL_LOW_16: tuple[int, int] = (860, 575)
BTN_HL_CASHOUT_16: tuple[int, int] = (420, 575)
BTN_HL_START_16: tuple[int, int] = (640, 585)
_HL_HIGH_WORDS: tuple[str, ...] = ("HIGH", "高", "大", "ハイ", "하이")
_HL_LOW_WORDS: tuple[str, ...] = ("LOW", "低", "小", "ロー", "로우")
_HL_CASHOUT_WORDS: tuple[str, ...] = ("见好就收", "收手", "领取", "结束", "结算", "放弃", "collect", "cashout", "drop", "やめる")
_HL_START_WORDS: tuple[str, ...] = ("押注并开始", "继续挑战", "再次挑战", "再玩一次", "挑战", "开始", "决定", "确定", "bet", "start", "retry", "next")

# 浮排大战 Puka Puka Fight（1280×720 设计坐标，16:9 基准）
PUKA_BOARD_ROI_16: Rect = (300, 120, 680, 480)
_PUKA_READY_WORDS: tuple[str, ...] = (
    "浮排",
    "浮排大战",
    "puka",
    "ぷか",
    "푸카",
    "yourturn",
    "你的回合",
    "轮到你",
    "3x4",
    "4x4",
    "3×4",
    "4×4",
)
_PUKA_WIN_WORDS: tuple[str, ...] = ("win", "victory", "胜利", "你赢了", "勝ち", "승리")
_PUKA_LOSE_WORDS: tuple[str, ...] = ("lose", "defeat", "失败", "败北", "負け", "패배")
_PUKA_DRAW_WORDS: tuple[str, ...] = ("draw", "平局", "引き分け", "무승부")
_PUKA_CONTINUE_WORDS: tuple[str, ...] = ("再玩一次", "再来一局", "继续", "重试", "确定", "决定", "playagain", "retry", "rematch", "continue", "ok")
_PUKA_START_WORDS: tuple[str, ...] = ("开始游戏", "开始对战", "开始", "决定", "确定", "start", "play", "confirm")


def _nav_size(nav: Any, frame: np.ndarray | None = None) -> tuple[int, int]:
    if isinstance(frame, np.ndarray) and frame.size > 0:
        return int(frame.shape[1]), int(frame.shape[0])
    cur = getattr(nav, "_frame", None)
    if isinstance(cur, np.ndarray) and cur.size > 0:
        return int(cur.shape[1]), int(cur.shape[0])
    src = getattr(nav, "source", None)
    if src is not None and hasattr(src, "size"):
        w, h = src.size
        if int(w) > 0 and int(h) > 0:
            return int(w), int(h)
    return DESIGN_W, DESIGN_H


def _design_to_px(pt: tuple[int, int], sw: int, sh: int) -> tuple[int, int]:
    tx = max(0, min(sw - 1, round(pt[0] * sw / DESIGN_W)))
    ty = max(0, min(sh - 1, round(pt[1] * sh / DESIGN_H)))
    return tx, ty


def _crop_design_roi(frame: np.ndarray, roi: Rect) -> np.ndarray:
    fh, fw = frame.shape[:2]
    rx, ry, rw, rh = roi
    x1 = max(0, min(fw - 1, round(rx * fw / DESIGN_W)))
    y1 = max(0, min(fh - 1, round(ry * fh / DESIGN_H)))
    x2 = max(x1 + 1, min(fw, round((rx + rw) * fw / DESIGN_W)))
    y2 = max(y1 + 1, min(fh, round((ry + rh) * fh / DESIGN_H)))
    return frame[y1:y2, x1:x2]


def _has_danger_prompt(items: list[Any]) -> bool:
    """0 钻石红线检查：识别任意红/蓝钻石或付费购买弹窗关键词。"""
    if not items:
        return False
    full = "".join(_compact(getattr(it, "text", "")) for it in items).lower()
    return any(tok in full for tok in _MOBILE_DANGER_TOKENS)


def _cancel_danger_prompt(nav: Any, items: list[Any], tag: str) -> None:
    """安全关闭钻石/付费弹窗，绝不触碰消费确认按钮。"""
    logger.warning("%s：检测到红/蓝钻石或付费提示（0 钻石红线），立即安全取消并退出", tag)
    cancel_it = None
    for kw in _CANCEL_BUTTON_WORDS:
        cancel_it = find(items, kw)
        if cancel_it is not None:
            break
    sw, sh = _nav_size(nav)
    pt = center(cancel_it) if cancel_it is not None else wide_point(BTN_TOP_CLOSE, sw, sh, anchor="right")
    try:
        nav.tap(pt, f"{tag}·安全取消付费提示")
    except Exception:
        pass


def _safe_release_all(nav: Any) -> None:
    touch = getattr(nav, "touch", None)
    if touch is not None:
        try:
            touch.release_all()
        except Exception:
            pass


def _find_any_ci(items: list[Any], words: tuple[str, ...], roi: Rect | None = None) -> Any | None:
    for kw in words:
        kw_low = kw.lower()
        for it in items:
            if roi is not None and not in_roi(it, roi):
                continue
            txt = _compact(getattr(it, "text", "")).lower()
            if txt and kw_low in txt:
                return it
    return None


# ---------------------------------------------------------------------------
# 1. 自动钓鱼（纯 Python + OpenCV + 离线 OCR）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FishingBarState:
    active: bool
    cursor: float = 0.5  # [0.0, 1.0] 游标归一化位置
    zone_low: float = 0.35  # 目标安全区左沿 [0.0, 1.0]
    zone_high: float = 0.65  # 目标安全区右沿 [0.0, 1.0]

    @property
    def zone_center(self) -> float:
        return 0.5 * (self.zone_low + self.zone_high)


def _is_mobile_fishing_ready(frame: np.ndarray, items: list[Any], just_entered: bool = False) -> bool:
    if not items:
        return False
    screen = classify(items, frame)
    if screen is not Screen.UNKNOWN:
        return False
    if loading(items):
        return False
    txt = "".join(_compact(getattr(it, "text", "")).lower() for it in items)
    if any(bad in txt for bad in ("high&low", "highlow", "押注并开始", "活动", "演出", "扭蛋", "任务", "成就")):
        return False
    if any(tok in txt for tok in _FISHING_READY_TOKENS):
        return True
    if just_entered and any(tok in txt for tok in (*_FISHING_CAST_WORDS, *_FISHING_BITE_WORDS)):
        return True
    return False


def detect_fishing_bar_state(frame: np.ndarray | None) -> FishingBarState:
    """识别钓鱼收竿张力条与绿色/青色安全区及白色/橙色游标位置（支持 16:9 与 20:9 宽屏）。"""
    if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 3:
        return FishingBarState(active=False)
    fh, fw = frame.shape[:2]
    bar_roi = wide_roi(FISHING_BAR_ROI_16, fw, fh, anchor="center")
    patch = _crop_design_roi(frame, bar_roi)
    if patch.size == 0 or patch.shape[1] < 24 or patch.shape[0] < 10:
        return FishingBarState(active=False)

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # 绿色/青绿色安全目标区间
    zone_mask = cv2.inRange(hsv, (35, 90, 90), (98, 255, 255))
    zone_cols = np.where(zone_mask.mean(axis=0) >= 40.0)[0]
    if zone_cols.size < max(6, int(patch.shape[1] * 0.05)):
        return FishingBarState(active=False)

    pw = float(patch.shape[1])
    z_lo = float(zone_cols[0]) / pw
    z_hi = float(zone_cols[-1] + 1) / pw

    # 高亮白色或橙黄色鱼标/指针（在条内纵向能量突出的窄峰）
    white_mask = cv2.inRange(hsv, (0, 0, 215), (180, 60, 255))
    orange_mask = cv2.inRange(hsv, (8, 130, 170), (34, 255, 255))
    cursor_mask = cv2.bitwise_or(white_mask, orange_mask)
    col_scores = cursor_mask.mean(axis=0)
    peak_val = float(col_scores.max()) if col_scores.size else 0.0
    if peak_val < 35.0:
        return FishingBarState(active=True, cursor=0.5 * (z_lo + z_hi), zone_low=z_lo, zone_high=z_hi)

    top_cols = np.where(col_scores >= peak_val * 0.75)[0]
    cursor = float(top_cols.mean()) / pw if top_cols.size else 0.5
    return FishingBarState(
        active=True,
        cursor=max(0.0, min(1.0, cursor)),
        zone_low=max(0.0, min(1.0, z_lo)),
        zone_high=max(0.0, min(1.0, z_hi)),
    )


def decide_fishing_hold(
    bar: FishingBarState,
    *,
    prev_cursor: float | None = None,
    dt: float = 0.033,
    lead: float = 0.20,
) -> bool:
    """根据当前游标、速度与前瞻时间 ``lead`` 决定是否按住收竿（True=按住右推，False=松开回落）。"""
    if not bar.active:
        return False
    vel = 0.0
    if prev_cursor is not None and dt > 1e-4:
        vel = max(-3.0, min(3.0, (bar.cursor - prev_cursor) / dt))
    predicted = bar.cursor + vel * max(0.0, min(0.8, float(lead)))
    margin = max(0.015, (bar.zone_high - bar.zone_low) * 0.12)
    target = bar.zone_center - margin * 0.25
    return predicted < target


def detect_fishing_bite(
    frame: np.ndarray | None,
    items: list[Any],
    prev_frame: np.ndarray | None = None,
) -> bool:
    """检测鱼咬钩信号（OCR 关键词或水面中心高亮黄色/红色感叹号突变）。"""
    if items and _find_any_ci(items, _FISHING_BITE_WORDS) is not None:
        return True
    if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 3:
        return False
    fh, fw = frame.shape[:2]
    bite_roi = wide_roi(FISHING_BITE_ROI_16, fw, fh, anchor="center")
    patch = _crop_design_roi(frame, bite_roi)
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # 亮黄/亮红感叹号像素比例
    excl_mask = cv2.bitwise_or(
        cv2.inRange(hsv, (15, 160, 190), (35, 255, 255)),
        cv2.inRange(hsv, (0, 170, 190), (10, 255, 255)),
    )
    ratio = float(cv2.countNonZero(excl_mask)) / float(max(1, excl_mask.size))
    if ratio >= 0.035:
        if prev_frame is None or prev_frame.shape != frame.shape:
            return True
        prev_patch = _crop_design_roi(prev_frame, bite_roi)
        if float(cv2.absdiff(patch, prev_patch).mean()) >= 6.0:
            return True
    return False


def run_mobile_fishing(
    nav: GameNavigator,
    *,
    target_catches: int = 0,
    target_streak: int = 0,
    max_seconds: float = 0.0,
    once: bool = False,
    auto_nav: bool = True,
    lead: float = 0.20,
    fps: int = 30,
) -> dict[str, Any]:
    """移动端纯净 Python 自动钓鱼引擎（16:9 / 20:9 宽屏自适应 + 0 钻石保护 + 触点安全释放）。"""
    eff_target_catches = 1 if (once and target_catches <= 0) else max(0, int(target_catches))
    eff_target_streak = max(0, int(target_streak))
    eff_max_s = max(0.0, float(max_seconds))
    eff_lead = max(0.0, min(0.8, float(lead)))
    step_dt = 1.0 / float(max(10, min(60, int(fps or 30))))

    if auto_nav and not nav.stop.is_set():
        _, init_items = nav.look(still_ok=True)
        if not (isinstance(nav._frame, np.ndarray) and _is_mobile_fishing_ready(nav._frame, init_items, False)):
            logger.info("移动钓鱼：通过地图自动前往冰天雪堡钓场...")
            _navigate_via_map(nav, "fishing", allow_zone_switch=False)
            if nav.stop.is_set():
                return {"catches": 0, "streak": 0, "best_streak": 0, "elapsed_s": 0.0, "stopped": True, "danger_blocked": False}
            entered = _enter_minigame_from_park(nav, "fishing", _is_mobile_fishing_ready)
            if not entered:
                return {"catches": 0, "streak": 0, "best_streak": 0, "elapsed_s": 0.0, "stopped": nav.stop.is_set(), "danger_blocked": False}

    t_start = time.monotonic()
    catches = 0
    streak = 0
    best_streak = 0
    danger_blocked = False
    holding = False
    reeling = False
    prev_cursor: float | None = None
    prev_bar_t = t_start
    prev_frame: np.ndarray | None = None
    last_ocr_t = 0.0
    last_cast_t = 0.0
    bar_lost_frames = 0

    def _set_hold(want: bool, sw: int, sh: int) -> None:
        nonlocal holding
        touch = getattr(nav, "touch", None)
        if touch is None or want == holding:
            return
        pt = wide_point(BTN_FISHING_REEL_16, sw, sh, anchor="right")
        px, py = _design_to_px(pt, sw, sh)
        if want:
            touch.down(9, px, py)
            touch.flush()
            holding = True
        else:
            touch.up(9)
            touch.flush()
            holding = False

    try:
        while not nav.stop.is_set():
            now = time.monotonic()
            if eff_max_s > 0.0 and (now - t_start) >= eff_max_s:
                logger.info("移动钓鱼：已达最大时长 %.1fs，自动停止", eff_max_s)
                break
            if eff_target_catches > 0 and catches >= eff_target_catches:
                logger.info("移动钓鱼：已达目标钓获 %d 条，自动停止", catches)
                break
            if eff_target_streak > 0 and streak >= eff_target_streak:
                logger.info("移动钓鱼：已达目标连钓 %d 次，自动停止", streak)
                break

            if reeling and getattr(nav, "source", None) is not None:
                frame, _ = nav.source.grab()
                nav._frame = frame
                sw, sh = _nav_size(nav, frame)
                bar = detect_fishing_bar_state(frame)
                if bar.active:
                    bar_lost_frames = 0
                    want = decide_fishing_hold(bar, prev_cursor=prev_cursor, dt=max(1e-3, now - prev_bar_t), lead=eff_lead)
                    _set_hold(want, sw, sh)
                    prev_cursor = bar.cursor
                    prev_bar_t = now
                    nav.stop.wait(step_dt)
                    continue
                bar_lost_frames += 1
                if bar_lost_frames < 5:
                    nav.stop.wait(step_dt)
                    continue
                _set_hold(False, sw, sh)
                reeling = False
                prev_cursor = None

            # 非高频拉条态：执行完整 OCR 检查与状态流转
            screen, items = nav.look(still_ok=True)
            frame = getattr(nav, "_frame", None)
            sw, sh = _nav_size(nav, frame)
            last_ocr_t = now

            if _has_danger_prompt(items):
                _set_hold(False, sw, sh)
                _cancel_danger_prompt(nav, items, "移动钓鱼")
                danger_blocked = True
                break

            # 检测张力条直接进入高频收竿
            bar = detect_fishing_bar_state(frame)
            if bar.active:
                reeling = True
                bar_lost_frames = 0
                prev_cursor = bar.cursor
                prev_bar_t = now
                want = decide_fishing_hold(bar, prev_cursor=None, dt=step_dt, lead=eff_lead)
                _set_hold(want, sw, sh)
                continue

            # 钓获结算
            res_it = _find_any_ci(items, _FISHING_RESULT_WORDS)
            if res_it is not None:
                _set_hold(False, sw, sh)
                catches += 1
                streak += 1
                best_streak = max(best_streak, streak)
                logger.info("移动钓鱼：钓获第 %d 条（当前连钓 %d）", catches, streak)
                cont_btn = _find_any_ci(items, ("继续", "再钓一次", "下一步", "ok", "continue", "next"))
                tap_pt = center(cont_btn) if cont_btn is not None else wide_point(BTN_FISHING_CONTINUE_16, sw, sh, anchor="center")
                nav.tap(tap_pt, "移动钓鱼·结算继续")
                prev_frame = None
                nav._sleep(0.8)
                continue

            # 脱钩/失败提示重置连钓
            if _find_any_ci(items, ("逃跑", "失败", "跑掉了", "escaped", "missed", "failed")) is not None:
                _set_hold(False, sw, sh)
                streak = 0
                nav.tap(wide_point(BTN_FISHING_CONTINUE_16, sw, sh, anchor="center"), "移动钓鱼·脱钩确认")
                prev_frame = None
                nav._sleep(0.7)
                continue

            # 咬钩信号
            if detect_fishing_bite(frame, items, prev_frame):
                bite_btn = _find_any_ci(items, _FISHING_BITE_WORDS)
                tap_pt = center(bite_btn) if bite_btn is not None else wide_point(BTN_FISHING_REEL_16, sw, sh, anchor="right")
                nav.tap(tap_pt, "移动钓鱼·咬钩提竿")
                reeling = True
                bar_lost_frames = 0
                prev_cursor = None
                prev_frame = None
                nav._sleep(0.15)
                continue

            # 抛竿
            cast_btn = _find_any_ci(items, _FISHING_CAST_WORDS)
            if cast_btn is not None and (now - last_cast_t) >= 1.2:
                nav.tap(center(cast_btn), "移动钓鱼·抛竿")
                last_cast_t = now
                prev_frame = frame.copy() if isinstance(frame, np.ndarray) else None
                nav._sleep(0.5)
                continue

            if has_confirm(items) or screen in (Screen.POPUP, Screen.OK_POPUP):
                ok_btn = find(items, "确定") or find(items, "确认") or find(items, "OK")
                if ok_btn is not None:
                    nav.tap(center(ok_btn), "移动钓鱼·安全确认")
                    nav._sleep(0.6)
                    continue

            prev_frame = frame.copy() if isinstance(frame, np.ndarray) else None
            nav._sleep(max(0.25, step_dt))
    finally:
        if holding:
            try:
                sw, sh = _nav_size(nav)
                _set_hold(False, sw, sh)
            except Exception:
                pass
        _safe_release_all(nav)

    return {
        "catches": catches,
        "streak": streak,
        "best_streak": best_streak,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "stopped": bool(nav.stop.is_set()),
        "danger_blocked": danger_blocked,
    }


# ---------------------------------------------------------------------------
# 2. 猜高低（纯 Python 记牌概率决策引擎 + 0 钻石保护）
# ---------------------------------------------------------------------------

_RANK_MAP: dict[str, int] = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
    "JOKER": 15,
    "JK": 15,
}
_RANK_RE = re.compile(r"\b(JOKER|JK|10|[2-9JQKA])\b", re.IGNORECASE)


def parse_card_rank(text: str) -> int | None:
    """将 OCR 牌面文本解析为点数（2..10, J=11, Q=12, K=13, A=14, JOKER=15）。"""
    raw = str(text or "").strip().upper()
    if not raw:
        return None
    if "JOKER" in raw or raw == "JK":
        return 15
    compact = re.sub(r"[^0-9A-Z]+", " ", raw).strip()
    m = _RANK_RE.search(compact)
    if m:
        return _RANK_MAP.get(m.group(1).upper())
    # 单字符容错（10 误识为 IO / 1O）
    tight = re.sub(r"\s+", "", raw)
    if tight in ("1O", "IO", "10"):
        return 10
    if tight in _RANK_MAP:
        return _RANK_MAP[tight]
    return None


@dataclass(frozen=True)
class HighLowDecision:
    action: str  # "high" | "low" | "cashout"
    p_high: float
    p_low: float
    p_tie: float
    win_prob: float
    reason: str


class HighLowEngine:
    """纯 Python 猜高低记牌概率决策引擎（支持 aggressive / balanced / conservative）。"""

    def __init__(self, *, strategy: str = "balanced", include_jokers: int = 1) -> None:
        norm = str(strategy or "balanced").strip().lower()
        if norm in ("legacy", "phased"):
            norm = "balanced"
        if norm not in ("aggressive", "balanced", "conservative"):
            norm = "balanced"
        self.strategy = norm
        self.include_jokers = max(0, min(2, int(include_jokers)))
        self.seen_counts: dict[int, int] = {}
        self.reset_deck()

    def reset_deck(self) -> None:
        self.seen_counts = {}

    def record_seen(self, rank: int) -> None:
        if 2 <= rank <= 15:
            cap = self.include_jokers if rank == 15 else 4
            self.seen_counts[rank] = min(cap, self.seen_counts.get(rank, 0) + 1)

    def remaining_deck(self) -> dict[int, int]:
        rem: dict[int, int] = {}
        for r in range(2, 15):
            left = max(0, 4 - self.seen_counts.get(r, 0))
            if left > 0:
                rem[r] = left
        if self.include_jokers > 0:
            left_jk = max(0, self.include_jokers - self.seen_counts.get(15, 0))
            if left_jk > 0:
                rem[15] = left_jk
        return rem

    def decide(
        self,
        current_rank: int,
        *,
        current_coins: int = 0,
        max_coins: int = 20000,
        streak: int = 0,
    ) -> HighLowDecision:
        """计算选 HIGH / LOW / 见好就收（cashout）的最优动作。"""
        if max_coins > 0 and current_coins >= max_coins:
            return HighLowDecision("cashout", 0.0, 0.0, 0.0, 0.0, f"已达止盈目标 {current_coins}>={max_coins}")

        rem = self.remaining_deck()
        total = sum(rem.values())
        if total <= 0:
            self.reset_deck()
            rem = self.remaining_deck()
            total = sum(rem.values())

        # Joker 规则：Joker 点数=15，任意牌遇 Joker 算高/必胜；当前牌若为 Joker 则任意非 Joker 皆为 LOW
        high_cnt = sum(cnt for r, cnt in rem.items() if r > current_rank)
        low_cnt = sum(cnt for r, cnt in rem.items() if r < current_rank)
        tie_cnt = rem.get(current_rank, 0)

        p_high = high_cnt / total
        p_low = low_cnt / total
        p_tie = tie_cnt / total

        # 平局通常重抽或退还，胜率按条件胜率 + 保守平局权重估算
        non_tie = max(1e-6, p_high + p_low)
        if p_high >= p_low:
            best_action = "high"
            win_prob = p_high / non_tie
        else:
            best_action = "low"
            win_prob = p_low / non_tie

        # 策略止盈门控（仅在已有可领取筹码且连胜时考虑见好就收）
        if current_coins > 0 and streak > 0:
            if self.strategy == "conservative":
                if (streak >= 1 and win_prob < 0.72) or (streak >= 2 and win_prob < 0.80):
                    return HighLowDecision("cashout", p_high, p_low, p_tie, win_prob, "保守策略见好就收")
            elif self.strategy == "balanced":
                if (streak >= 3 and win_prob < 0.62) or (max_coins > 0 and current_coins >= max_coins * 0.6 and win_prob < 0.72):
                    return HighLowDecision("cashout", p_high, p_low, p_tie, win_prob, "稳健策略见好就收")
            else:  # aggressive
                if streak >= 6 and win_prob < 0.52:
                    return HighLowDecision("cashout", p_high, p_low, p_tie, win_prob, "激进策略低胜率止盈")

        return HighLowDecision(best_action, p_high, p_low, p_tie, win_prob, f"策略={self.strategy} 胜率={win_prob:.1%}")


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
        if _find_any_ci(items, _HL_HIGH_WORDS) is not None and _find_any_ci(items, _HL_LOW_WORDS) is not None:
            return True
        if any(tok in txt for tok in ("high&low", "highlow", "highelow", "押注并开始", "请选择要留下的卡片", "两对以上")):
            return True
    return just_entered and _is_high_low_backdrop(frame)


def _extract_high_low_coins(items: list[Any], sw: int, sh: int) -> int | None:
    roi = wide_roi(HIGH_LOW_COINS_ROI_16, sw, sh, anchor="left")
    best: int | None = None
    for it in items:
        if not in_roi(it, roi):
            continue
        cleaned = re.sub(r"[,，\s]+", "", getattr(it, "text", ""))
        m = re.search(r"(\d{2,9})", cleaned)
        if m:
            val = int(m.group(1))
            if best is None or val > best:
                best = val
    return best


def _extract_current_card_rank(items: list[Any], sw: int, sh: int) -> int | None:
    roi = wide_roi(HIGH_LOW_CARD_ROI_16, sw, sh, anchor="center")
    for it in items:
        if not in_roi(it, roi):
            continue
        r = parse_card_rank(getattr(it, "text", ""))
        if r is not None:
            return r
    return None


def run_mobile_high_low(
    nav: GameNavigator,
    *,
    strategy: str = "balanced",
    max_coins: int = 20000,
    max_games: int = 0,
    max_seconds: float = 0.0,
    auto_nav: bool = True,
) -> dict[str, Any]:
    """移动端纯净 Python 猜高低引擎（记牌概率 + 策略止盈 + 0 钻石红线）。"""
    engine = HighLowEngine(strategy=strategy)
    eff_max_coins = max(0, int(max_coins))
    eff_max_games = max(0, int(max_games))
    eff_max_s = max(0.0, float(max_seconds))

    if auto_nav and not nav.stop.is_set():
        _, init_items = nav.look(still_ok=True)
        if not (isinstance(nav._frame, np.ndarray) and _is_mobile_high_low_ready(nav._frame, init_items, False)):
            logger.info("移动猜高低：通过地图前往电玩巨蛋城赌场区...")
            _navigate_via_map(nav, "high_low", allow_zone_switch=True)
            if nav.stop.is_set():
                return {"games": 0, "wins": 0, "coins_collected": 0, "stopped": True, "danger_blocked": False}
            entered = _enter_minigame_from_park(nav, "high_low", _is_mobile_high_low_ready)
            if not entered:
                return {"games": 0, "wins": 0, "coins_collected": 0, "stopped": nav.stop.is_set(), "danger_blocked": False}

    t_start = time.monotonic()
    games = 0
    wins = 0
    streak = 0
    current_coins = 0
    coins_collected = 0
    danger_blocked = False
    last_rank: int | None = None

    try:
        while not nav.stop.is_set():
            now = time.monotonic()
            if eff_max_s > 0.0 and (now - t_start) >= eff_max_s:
                logger.info("移动猜高低：已达最大时长 %.1fs，自动停止", eff_max_s)
                break
            if eff_max_games > 0 and games >= eff_max_games:
                logger.info("移动猜高低：已达目标局数 %d，自动停止", games)
                break
            if eff_max_coins > 0 and coins_collected >= eff_max_coins:
                logger.info("移动猜高低：累计收获 %d >= 止盈上限 %d，自动停止", coins_collected, eff_max_coins)
                break

            screen, items = nav.look(still_ok=True)
            frame = getattr(nav, "_frame", None)
            sw, sh = _nav_size(nav, frame)

            if _has_danger_prompt(items):
                _cancel_danger_prompt(nav, items, "移动猜高低")
                danger_blocked = True
                break

            coins_now = _extract_high_low_coins(items, sw, sh)
            if coins_now is not None:
                current_coins = coins_now

            high_btn = _find_any_ci(items, _HL_HIGH_WORDS)
            low_btn = _find_any_ci(items, _HL_LOW_WORDS)
            cash_btn = _find_any_ci(items, _HL_CASHOUT_WORDS)

            if high_btn is not None and low_btn is not None:
                rank = _extract_current_card_rank(items, sw, sh)
                if rank is None:
                    rank = 8  # 未识出点数时保守按中间点数处理
                elif rank != last_rank:
                    engine.record_seen(rank)
                    last_rank = rank
                decision = engine.decide(
                    rank,
                    current_coins=current_coins,
                    max_coins=eff_max_coins,
                    streak=streak,
                )
                logger.info(
                    "移动猜高低：当前牌=%d -> 决策=%s（P_high=%.2f, P_low=%.2f, %s）",
                    rank,
                    decision.action.upper(),
                    decision.p_high,
                    decision.p_low,
                    decision.reason,
                )
                if decision.action == "cashout" and cash_btn is not None:
                    nav.tap(center(cash_btn), "移动猜高低·见好就收")
                    coins_collected += max(0, current_coins)
                    games += 1
                    wins += 1
                    streak = 0
                    engine.reset_deck()
                    last_rank = None
                elif decision.action == "high":
                    nav.tap(center(high_btn), "移动猜高低·HIGH")
                    streak += 1
                else:
                    nav.tap(center(low_btn), "移动猜高低·LOW")
                    streak += 1
                nav._sleep(0.95)
                continue

            # 牌局失败/结算/开局按钮
            if _find_any_ci(items, ("失败", "lose", "gameover", "遗憾", "残念")) is not None:
                games += 1
                streak = 0
                engine.reset_deck()
                last_rank = None

            start_btn = _find_any_ci(items, _HL_START_WORDS)
            if start_btn is not None:
                nav.tap(center(start_btn), f"移动猜高低·{start_btn.text.strip()}")
                nav._sleep(0.85)
                continue

            if has_confirm(items) or screen in (Screen.POPUP, Screen.OK_POPUP):
                ok_btn = find(items, "确定") or find(items, "决定") or find(items, "OK")
                if ok_btn is not None:
                    nav.tap(center(ok_btn), "移动猜高低·确认")
                    nav._sleep(0.7)
                    continue

            nav._sleep(0.6)
    finally:
        _safe_release_all(nav)

    return {
        "games": games,
        "wins": wins,
        "coins_collected": coins_collected,
        "strategy": engine.strategy,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "stopped": bool(nav.stop.is_set()),
        "danger_blocked": danger_blocked,
    }


# ---------------------------------------------------------------------------
# 3. 浮排大战（Puka Puka Fight）纯 Python Alpha-Beta 求解器与视觉引擎
# ---------------------------------------------------------------------------

_EXACT = 0
_LOWER = 1
_UPPER = 2
_INF = 100_000


class PukaFightSolver:
    """浮排大战纯 Python 高效搜索求解器（支持 3×4 与 4×4 棋盘，Alpha-Beta + 置换表 + 移动排序）。

    棋盘状态为长度 ``rows * cols`` 的整型元组：
    - ``0`` = 空浮排格
    - ``1`` = 我方棋子（蓝/青）
    - ``-1`` = 敌方棋子（红/粉）
    - ``2`` = 已沉没/不可落子格

    胜利判定：率先连成 ``win_len``（3×4 为 3 连，4×4 为 4 连）或满盘时子力领先，
    落子同时自动计算相邻夹击/翻转（若启用 ``capture_flips``）与棋型连线估值，
    单步搜索受 ``time_budget_s`` 硬门控（默认 0.10s < 120ms），适配手机端 CPU。
    """

    def __init__(self, rows: int = 3, cols: int = 4, *, capture_flips: bool = False) -> None:
        if (rows, cols) not in ((3, 4), (4, 3), (4, 4)):
            raise ValueError(f"浮排大战仅支持 3x4 / 4x3 / 4x4 棋盘，不支持 {rows}x{cols}")
        self.rows = rows
        self.cols = cols
        self.win_len = 3 if min(rows, cols) == 3 else 4
        self.capture_flips = bool(capture_flips)
        self._lines: tuple[tuple[int, ...], ...] = self._build_lines(rows, cols, self.win_len)
        self._center_weights: tuple[int, ...] = self._build_center_weights(rows, cols)
        self._tt: dict[tuple[tuple[int, ...], int], tuple[int, int, int, int | None]] = {}

    @staticmethod
    def _build_lines(rows: int, cols: int, k: int) -> tuple[tuple[int, ...], ...]:
        lines: list[tuple[int, ...]] = []
        # 水平
        for r in range(rows):
            for c in range(cols - k + 1):
                lines.append(tuple(r * cols + (c + d) for d in range(k)))
        # 垂直
        for c in range(cols):
            for r in range(rows - k + 1):
                lines.append(tuple((r + d) * cols + c for d in range(k)))
        # 主对角线
        for r in range(rows - k + 1):
            for c in range(cols - k + 1):
                lines.append(tuple((r + d) * cols + (c + d) for d in range(k)))
        # 副对角线
        for r in range(rows - k + 1):
            for c in range(k - 1, cols):
                lines.append(tuple((r + d) * cols + (c - d) for d in range(k)))
        return tuple(lines)

    @staticmethod
    def _build_center_weights(rows: int, cols: int) -> tuple[int, ...]:
        cr = (rows - 1) * 0.5
        cc = (cols - 1) * 0.5
        weights: list[int] = []
        for r in range(rows):
            for c in range(cols):
                dist = abs(r - cr) + abs(c - cc)
                weights.append(max(1, round(10 - dist * 3)))
        return tuple(weights)

    def legal_moves(self, board: tuple[int, ...]) -> list[int]:
        return [idx for idx, v in enumerate(board) if v == 0]

    def apply_move(self, board: tuple[int, ...], move_idx: int, player: int) -> tuple[int, ...]:
        if board[move_idx] != 0:
            raise ValueError(f"非法落子位置 {move_idx}（当前状态={board[move_idx]}）")
        nxt = list(board)
        nxt[move_idx] = player
        if self.capture_flips:
            r0, c0 = divmod(move_idx, self.cols)
            opp = -player
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                r1, c1 = r0 + dr, c0 + dc
                r2, c2 = r0 + 2 * dr, c0 + 2 * dc
                if 0 <= r2 < self.rows and 0 <= c2 < self.cols:
                    i1 = r1 * self.cols + c1
                    i2 = r2 * self.cols + c2
                    if nxt[i1] == opp and nxt[i2] == player:
                        nxt[i1] = player
        return tuple(nxt)

    def check_winner(self, board: tuple[int, ...]) -> int | None:
        """返回 ``1``（我方胜）、``-1``（敌方胜）、``0``（平局）或 ``None``（对局进行中）。"""
        for line in self._lines:
            first = board[line[0]]
            if first in (1, -1) and all(board[idx] == first for idx in line[1:]):
                return first
        if 0 not in board:
            p1 = sum(1 for v in board if v == 1)
            p2 = sum(1 for v in board if v == -1)
            if p1 > p2:
                return 1
            if p2 > p1:
                return -1
            return 0
        return None

    def evaluate(self, board: tuple[int, ...], player: int) -> int:
        winner = self.check_winner(board)
        if winner is not None:
            if winner == 0:
                return 0
            return _INF if winner == player else -_INF

        score = 0
        k = self.win_len
        for line in self._lines:
            me = 0
            opp = 0
            blocked = False
            for idx in line:
                v = board[idx]
                if v == 2:
                    blocked = True
                    break
                if v == player:
                    me += 1
                elif v == -player:
                    opp += 1
            if blocked or (me > 0 and opp > 0):
                continue
            if me > 0:
                score += 600 if me == k - 1 else (55 if me == k - 2 else 10)
            elif opp > 0:
                score -= 680 if opp == k - 1 else (60 if opp == k - 2 else 10)

        for idx, v in enumerate(board):
            if v == player:
                score += self._center_weights[idx]
            elif v == -player:
                score -= self._center_weights[idx]
        return score

    def _order_moves(
        self,
        board: tuple[int, ...],
        moves: list[int],
        player: int,
        tt_move: int | None,
    ) -> list[int]:
        def _key(m: int) -> tuple[int, int]:
            if m == tt_move:
                return (3, 999)
            nxt = self.apply_move(board, m, player)
            if self.check_winner(nxt) == player:
                return (2, 999)
            opp_nxt = self.apply_move(board, m, -player)
            if self.check_winner(opp_nxt) == -player:
                return (1, 999)
            return (0, self._center_weights[m])

        return sorted(moves, key=_key, reverse=True)

    def _negamax(
        self,
        board: tuple[int, ...],
        depth: int,
        alpha: int,
        beta: int,
        player: int,
        deadline: float,
    ) -> tuple[int, int | None, bool]:
        if time.perf_counter() >= deadline:
            return self.evaluate(board, player), None, True

        winner = self.check_winner(board)
        if winner is not None:
            if winner == 0:
                return 0, None, False
            # 鼓励更快获胜、延缓失败
            return (_INF + depth) if winner == player else -(_INF + depth), None, False

        if depth <= 0:
            return self.evaluate(board, player), None, False

        alpha_orig = alpha
        tt_key = (board, player)
        tt_entry = self._tt.get(tt_key)
        tt_move: int | None = None
        if tt_entry is not None:
            tt_depth, tt_flag, tt_score, tt_move = tt_entry
            if tt_depth >= depth:
                if tt_flag == _EXACT:
                    return tt_score, tt_move, False
                if tt_flag == _LOWER:
                    alpha = max(alpha, tt_score)
                elif tt_flag == _UPPER:
                    beta = min(beta, tt_score)
                if alpha >= beta:
                    return tt_score, tt_move, False

        moves = self.legal_moves(board)
        if not moves:
            return 0, None, False

        ordered = self._order_moves(board, moves, player, tt_move)
        best_score = -_INF * 2
        best_move: int | None = ordered[0]
        timed_out = False

        for m in ordered:
            nxt = self.apply_move(board, m, player)
            val, _, child_to = self._negamax(nxt, depth - 1, -beta, -alpha, -player, deadline)
            score = -val
            if child_to:
                timed_out = True
                if score > best_score:
                    best_score = score
                    best_move = m
                break
            if score > best_score:
                best_score = score
                best_move = m
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break

        if not timed_out:
            if best_score <= alpha_orig:
                flag = _UPPER
            elif best_score >= beta:
                flag = _LOWER
            else:
                flag = _EXACT
            if len(self._tt) > 65536:
                self._tt.clear()
            self._tt[tt_key] = (depth, flag, best_score, best_move)

        return best_score, best_move, timed_out

    def best_move(
        self,
        board: tuple[int, ...],
        *,
        player: int = 1,
        max_depth: int = 6,
        time_budget_s: float = 0.095,
    ) -> tuple[int, int] | None:
        """返回最佳落子 ``(row, col)``（无合法落子返回 ``None``）；严格受 ``time_budget_s`` 限制。"""
        moves = self.legal_moves(board)
        if not moves:
            return None
        if len(moves) == 1:
            return divmod(moves[0], self.cols)

        # 1. 瞬时战术检查：必胜直接落子，必败立即堵截
        for m in moves:
            if self.check_winner(self.apply_move(board, m, player)) == player:
                return divmod(m, self.cols)
        for m in moves:
            if self.check_winner(self.apply_move(board, m, -player)) == -player:
                return divmod(m, self.cols)

        deadline = time.perf_counter() + max(0.01, float(time_budget_s))
        best_idx = moves[0]
        cap_depth = min(max(1, int(max_depth)), len(moves))
        for d in range(1, cap_depth + 1):
            score, cand, timed_out = self._negamax(board, d, -_INF * 2, _INF * 2, player, deadline)
            if cand is not None:
                best_idx = cand
            if timed_out or abs(score) >= _INF:
                break
        return divmod(best_idx, self.cols)


@dataclass(frozen=True)
class DetectedPukaBoard:
    rows: int
    cols: int
    board: tuple[int, ...]
    cell_centers: dict[tuple[int, int], tuple[int, int]]


def detect_puka_board(
    frame: np.ndarray | None,
    *,
    board_size: str = "auto",
) -> DetectedPukaBoard | None:
    """基于宽屏居中 ROI 视觉识别浮排大战 3×4 / 4×4 棋盘格颜色状态与设计坐标中心（16:9 恒等）。"""
    if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 3:
        return None
    fh, fw = frame.shape[:2]
    roi = wide_roi(PUKA_BOARD_ROI_16, fw, fh, anchor="center")
    rx, ry, rw, rh = roi

    sz_norm = str(board_size or "auto").strip().lower().replace("×", "x")
    if sz_norm == "4x4":
        rows, cols = 4, 4
    elif sz_norm == "4x3":
        rows, cols = 4, 3
    else:
        rows, cols = 3, 4

    board_vals: list[int] = []
    centers: dict[tuple[int, int], tuple[int, int]] = {}
    cw = rw / cols
    ch = rh / rows
    active_color_cells = 0

    for r in range(rows):
        for c in range(cols):
            cx = rx + (c + 0.5) * cw
            cy = ry + (r + 0.5) * ch
            centers[(r, c)] = (round(cx), round(cy))
            cell_roi: Rect = (cx - cw * 0.28, cy - ch * 0.28, cw * 0.56, ch * 0.56)
            patch = _crop_design_roi(frame, cell_roi)
            if patch.size == 0:
                board_vals.append(0)
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            blue_ratio = float(cv2.countNonZero(cv2.inRange(hsv, (90, 95, 95), (135, 255, 255)))) / float(patch.shape[0] * patch.shape[1])
            red_mask = cv2.bitwise_or(
                cv2.inRange(hsv, (0, 100, 100), (14, 255, 255)),
                cv2.inRange(hsv, (162, 100, 100), (180, 255, 255)),
            )
            red_ratio = float(cv2.countNonZero(red_mask)) / float(patch.shape[0] * patch.shape[1])
            if blue_ratio >= 0.18 and blue_ratio >= red_ratio * 1.2:
                board_vals.append(1)
                active_color_cells += 1
            elif red_ratio >= 0.18 and red_ratio > blue_ratio * 1.2:
                board_vals.append(-1)
                active_color_cells += 1
            else:
                board_vals.append(0)

    # 纯黑/纯平无效帧拒绝误判为有效棋盘
    if active_color_cells == 0 and float(np.std(_crop_design_roi(frame, roi))) < 6.0:
        return None
    return DetectedPukaBoard(rows=rows, cols=cols, board=tuple(board_vals), cell_centers=centers)


def _is_puka_fight_screen(items: list[Any], frame: np.ndarray | None) -> bool:
    if items and _find_any_ci(items, _PUKA_READY_WORDS) is not None:
        return True
    if items and (_find_any_ci(items, _PUKA_WIN_WORDS) is not None or _find_any_ci(items, _PUKA_LOSE_WORDS) is not None):
        return True
    return False


def run_mobile_puka_fight(
    nav: GameNavigator,
    *,
    difficulty: str = "auto",
    board_size: str = "auto",
    target_games: int = 0,
    target_wins: int = 0,
    max_seconds: float = 0.0,
    move_delay: float = 0.35,
    once: bool = False,
    auto_nav: bool = True,
) -> dict[str, Any]:
    """移动端纯净 Python 浮排大战引擎（3×4 / 4×4 宽屏视觉 + Alpha-Beta 求解器 + 0 钻石保护）。"""
    eff_target_games = 1 if (once and target_games <= 0) else max(0, int(target_games))
    eff_target_wins = max(0, int(target_wins))
    eff_max_s = max(0.0, float(max_seconds))
    eff_delay = max(0.05, min(3.0, float(move_delay)))
    diff_norm = str(difficulty or "auto").strip().lower()
    size_norm = str(board_size or "auto").strip().lower().replace("×", "x")
    solver_cache: dict[tuple[int, int], PukaFightSolver] = {}

    t_start = time.monotonic()
    games = 0
    wins = 0
    danger_blocked = False
    notified_manual_enter = False
    last_board_sig: tuple[int, ...] | None = None

    try:
        while not nav.stop.is_set():
            now = time.monotonic()
            if eff_max_s > 0.0 and (now - t_start) >= eff_max_s:
                logger.info("移动浮排大战：已达最大时长 %.1fs，自动停止", eff_max_s)
                break
            if eff_target_games > 0 and games >= eff_target_games:
                logger.info("移动浮排大战：已完成目标局数 %d，自动停止", games)
                break
            if eff_target_wins > 0 and wins >= eff_target_wins:
                logger.info("移动浮排大战：已达目标胜场 %d，自动停止", wins)
                break

            screen, items = nav.look(still_ok=True)
            frame = getattr(nav, "_frame", None)
            sw, sh = _nav_size(nav, frame)

            if _has_danger_prompt(items):
                _cancel_danger_prompt(nav, items, "移动浮排大战")
                danger_blocked = True
                break

            # 胜负结算
            is_win = _find_any_ci(items, _PUKA_WIN_WORDS) is not None
            is_lose = _find_any_ci(items, _PUKA_LOSE_WORDS) is not None
            is_draw = _find_any_ci(items, _PUKA_DRAW_WORDS) is not None
            if is_win or is_lose or is_draw:
                games += 1
                if is_win:
                    wins += 1
                last_board_sig = None
                logger.info("移动浮排大战：第 %d 局结束（%s，累计胜场 %d）", games, "胜" if is_win else ("平" if is_draw else "负"), wins)
                cont_btn = _find_any_ci(items, _PUKA_CONTINUE_WORDS)
                tap_pt = center(cont_btn) if cont_btn is not None else wide_point((640, 600), sw, sh, anchor="center")
                nav.tap(tap_pt, "移动浮排大战·结算继续")
                nav._sleep(0.9)
                continue

            # 若不在浮排界面且开启 auto_nav，尝试点击乐园/传送门中可见的「浮排大战」入口，否则友好等待接管
            if auto_nav and screen is Screen.HOME and not _is_puka_fight_screen(items, frame):
                portal_it = _find_any_ci(items, ("浮排大战", "浮排", "puka", "ぷか", "푸카"))
                if portal_it is not None:
                    nav.tap(center(portal_it), f"移动浮排大战·进入({portal_it.text.strip()})")
                    nav._sleep(1.0)
                    continue
                if not notified_manual_enter:
                    logger.info("移动浮排大战：当前位于主页，请在游戏内打开浮排大战界面，将自动接管对局...")
                    notified_manual_enter = True
                nav._sleep(0.9)
                continue

            # 难度 / 棋盘尺寸配置页自动点选
            if diff_norm in ("easy", "normal", "hard"):
                diff_btn = _find_any_ci(items, (diff_norm,))
                start_btn = _find_any_ci(items, _PUKA_START_WORDS)
                if diff_btn is not None and start_btn is not None:
                    nav.tap(center(diff_btn), f"移动浮排大战·难度({diff_norm.upper()})")
                    nav._sleep(0.3)
            if size_norm in ("3x4", "4x4"):
                sz_btn = _find_any_ci(items, (size_norm, size_norm.replace("x", "×")))
                start_btn = _find_any_ci(items, _PUKA_START_WORDS)
                if sz_btn is not None and start_btn is not None:
                    nav.tap(center(sz_btn), f"移动浮排大战·棋盘({size_norm})")
                    nav._sleep(0.3)

            start_btn = _find_any_ci(items, _PUKA_START_WORDS)
            if start_btn is not None and (_is_puka_fight_screen(items, frame) or screen in (Screen.POPUP, Screen.OK_POPUP)):
                nav.tap(center(start_btn), f"移动浮排大战·{start_btn.text.strip()}")
                last_board_sig = None
                nav._sleep(0.8)
                continue

            # 对局盘面视觉识别 + Alpha-Beta 落子
            detected = detect_puka_board(frame, board_size=size_norm)
            if detected is not None and detected.board != last_board_sig:
                key = (detected.rows, detected.cols)
                solver = solver_cache.get(key)
                if solver is None:
                    solver = PukaFightSolver(detected.rows, detected.cols)
                    solver_cache[key] = solver
                if solver.check_winner(detected.board) is None:
                    mv = solver.best_move(detected.board, player=1, max_depth=6, time_budget_s=0.095)
                    if mv is not None:
                        pt = detected.cell_centers[mv]
                        nav.tap(pt, f"移动浮排大战·落子{mv}")
                        last_board_sig = detected.board
                        nav._sleep(eff_delay)
                        continue

            nav._sleep(0.4)
    finally:
        _safe_release_all(nav)

    return {
        "games": games,
        "wins": wins,
        "difficulty": diff_norm,
        "board_size": size_norm,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "stopped": bool(nav.stop.is_set()),
        "danger_blocked": danger_blocked,
    }
