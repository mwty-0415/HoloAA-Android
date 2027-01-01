"""拼配厨房（Collect Cooking）移动端 1:1 完整移植（刷自动券 / 完整料理，支持 16:9 恒等与 20:9/21:9 宽屏）。

严格对照只读源 ``holodreams_auto/portal_minigames/cooking_runner.py``：
- 零桌面依赖，原生复用 Android APK 内置 ``onnxruntime-android``（经 ``AndroidOnnxModelRunner`` 桥接）；
- 传送门寻「拼配厨房 / 食材妙廚房 / そろえてクッキング / Collect Cooking」并点 ``GO!``；
- 大厅 0 体力归零（``zero_stamina=True`` 默认开启，0 钻石红线置顶拦截）；
- 局内完整复用 ``kitchen_bot`` 视觉分割 + 点位分类 + 光流跟踪 + 局部重定位 + 补漏模型：
  - **1 轮爆槽刷自动券模式（``burst_after_dish=True``，默认）**；
  - **完整料理模式（``burst_after_dish=False``）**；
- 20:9 宽屏：游戏画布走 ``crop_center_16_9`` 归一化喂给 ``kitchen_bot`` 并逆映射精准点击；
  大厅/充能弹窗/结算右锚按钮走 ``wide_roi(..., anchor="right")`` 与 ``wide_point``，16:9 严格数学恒等；
- 任务结束 ``finally`` 必调用 ``safe_release_all(nav)`` 与 ``release_android_cooking_models()``。
"""

from __future__ import annotations

import collections
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..geometry import is_wide_aspect
from ..nav.daily import BTN_HOME, BTN_TOP_CLOSE, home_icon
from ..nav.navigator import GameNavigator
from ..nav.screens import Rect, Screen, _compact, center, in_roi, wide_point, wide_roi
from .cooking_models import (
    COOKING_POINT_MODELS,
    ensure_mobile_cooking_models,
    point_model_filename,
    resolve_mobile_cooking_models_dir,
)
from .kitchen_bot.inference_backend import release_android_cooking_models, set_cancel_checker
from .viewport import (
    DESIGN_H,
    DESIGN_W,
    POINTER_FINGER,
    crop_center_16_9,
    crop_right_16_9,
    find_ci,
    find_danger_match,
    is_loading_or_tips_screen,
    nav_size,
    safe_pointer_drag,
    safe_pointer_tap,
    safe_release_all,
    sleep_cancelable,
    slice_px_to_design,
)

logger = logging.getLogger(__name__)

# 多语言传送门、大厅、充能弹窗与结算关键词（1:1 对照 cooking_runner.py）
COOKING_PORTAL_KEYWORDS: tuple[str, ...] = (
    "拼配厨房",
    "食材妙廚房",
    "食材妙厨房",
    "そろえてクッキング",
    "모아쿠킹",
    "collectcooking",
)

_HOME_GAME_ROI: Rect = (740, 20, 180, 95)
_PORTAL_TITLE_ROI: Rect = (40, 15, 480, 95)
_PORTAL_TITLE_KEYWORDS = ("迷你游戏传送门", "迷你游戏", "小游戏", "游戏传送门", "minigame", "mini-game", "ミニゲーム", "미니게임")
_HOME_GAME_KEYWORDS = ("游戏", "小游戏", "ミニゲーム", "ゲーム", "game", "games", "게임")

BOTTOM_RIGHT_BTN_ROI: Rect = (860, 560, 420, 160)
LOBBY_BOTTOM_BTNS_ROI: Rect = (770, 610, 240, 100)
LOBBY_BOOST_BADGE_ROI: Rect = (845, 580, 175, 46)
BOOST_MODAL_ROI: Rect = (670, 90, 580, 620)
CONTINUE_LEFT_ROI: Rect = (220, 420, 420, 240)
CONTINUE_RIGHT_ROI: Rect = (640, 420, 420, 240)
LOBBY_BODY_ROI: Rect = (80, 110, 1120, 590)

DEFAULT_PLAY_BTN_XY: tuple[int, int] = (1108, 654)
DEFAULT_NEXT_BTN_XY: tuple[int, int] = (1093, 654)
DEFAULT_LOBBY_BOOST_BTN_XY: tuple[int, int] = (928, 650)
DEFAULT_BOOST_MIN_XY: tuple[int, int] = (749, 431)
DEFAULT_BOOST_MINUS_XY: tuple[int, int] = (818, 431)
DEFAULT_BOOST_CONFIRM_XY: tuple[int, int] = (1085, 659)
DEFAULT_BOOST_CANCEL_XY: tuple[int, int] = (840, 660)
DEFAULT_MODE_CANCEL_XY: tuple[int, int] = (795, 654)

COOKING_START_KEYWORDS: tuple[str, ...] = ("游玩", "遊玩", "开始", "開始", "play", "start", "あそぶ", "プレイ", "시작")
COOKING_NEXT_KEYWORDS: tuple[str, ...] = ("下一步", "次へ", "next", "ok!", "ok！", "ok", "确定", "確定", "确认", "確認", "다음")
COOKING_REPLAY_KEYWORDS: tuple[str, ...] = ("再次挑战", "再玩一次", "再来一局", "玩下一个", "もう一度", "もういちど", "つぎへ", "retry", "playagain", "again", "다시")
COOKING_END_KEYWORDS: tuple[str, ...] = ("结束游戏", "結束遊戲", "结束", "結束", "算了", "返回", "退出", "放弃", "放棄", "取消", "やめる", "もどる", "おわる", "quit", "exit", "cancel", "back", "종료")
COOKING_BOOST_MODAL_KEYWORDS: tuple[str, ...] = ("充能设定", "充能設定", "迷你游戏能量", "迷你遊戲能量", "消耗数", "消耗數", "ブースト設定", "ミニゲームエナジー", "boostsetting", "minigameenergy")
COOKING_MODE_MODAL_KEYWORDS: tuple[str, ...] = ("选择模式", "選擇模式", "モード選択", "selectmode", "모드선택")
COOKING_SETTLEMENT_KEYWORDS: tuple[str, ...] = ("完成的餐品", "完成的料理", "本次分数", "本次分數", "获得奖励", "獲得獎勵", "抽选次数", "抽選次數", "活动加成", "活動加成", "前往活动首页", "下一步", "ok!", "ok！")
COOKING_STAMINA_CUE_KEYWORDS: tuple[str, ...] = ("体力消耗", "消耗体力", "消費体力", "消费体力", "使用体力", "消耗数", "消耗", "消費", "スタミナ", "stamina", "스태미나")
COOKING_TICKET_KEYWORDS: tuple[str, ...] = ("自动券", "自動券", "オートチケット", "autoticket", "오토티켓")
COOKING_REVIVE_CUE_KEYWORDS: tuple[str, ...] = ("复活", "復活", "续关", "續關", "コンティニュー", "continue?", "revive")

AUTO_TICKETS_PER_COMPLETED_RUN = 2


@dataclass
class MobileCookingStats:
    games_played: int = 0
    dishes_completed: int = 0
    auto_tickets_earned: int = 0
    burst_exits: int = 0
    clicks_made: int = 0
    shuffles_made: int = 0
    elapsed_s: float = 0.0
    stopped_reason: str = ""
    burst_after_dish: bool = True
    danger_blocked: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "games_played": self.games_played,
            "dishes_completed": self.dishes_completed,
            "auto_tickets_earned": self.auto_tickets_earned,
            "burst_exits": self.burst_exits,
            "clicks_made": self.clicks_made,
            "shuffles_made": self.shuffles_made,
            "elapsed_s": round(self.elapsed_s, 2),
            "stopped_reason": self.stopped_reason,
            "burst_after_dish": self.burst_after_dish,
            "danger_blocked": self.danger_blocked,
        }


def cooking_slice_px_to_full_px(
    sx: float,
    sy: float,
    *,
    offset_x: int,
    full_w: int,
    full_h: int,
) -> tuple[int, int]:
    """将居中 16:9 切片内像素坐标精准映射回原始全图（16:9 或 20:9/21:9）像素坐标。"""
    px = max(0, min(max(1, full_w) - 1, int(round(sx)) + int(offset_x)))
    py = max(0, min(max(1, full_h) - 1, int(round(sy))))
    return px, py


def cooking_slice_px_to_design(
    sx: float,
    sy: float,
    *,
    offset_x: int,
    slice_w: int,
    slice_h: int,
    full_w: int,
    full_h: int,
) -> tuple[int, int]:
    """将居中 16:9 切片内像素坐标映射为 1280×720 设计坐标（16:9 数学恒等）。"""
    return slice_px_to_design(
        sx,
        sy,
        offset_x=offset_x,
        slice_w=slice_w,
        slice_h=slice_h,
        full_w=full_w,
        full_h=full_h,
    )


def _tap_native_px(touch: Any, px: int, py: int, *, hold_s: float = 0.045) -> None:
    if hasattr(touch, "down") and hasattr(touch, "up"):
        touch.down(POINTER_FINGER, int(px), int(py))
        try:
            if hasattr(touch, "flush"):
                touch.flush()
            if hold_s > 0:
                time.sleep(hold_s)
        finally:
            touch.up(POINTER_FINGER)
            if hasattr(touch, "flush"):
                touch.flush()
        return
    if hasattr(touch, "tap"):
        touch.tap(int(px), int(py), hold_s=hold_s)


def _find_any_keyword(items: list[Any], keywords: tuple[str, ...], roi: Rect | None = None) -> Any | None:
    for kw in keywords:
        hit = find_ci(items, kw, roi=roi)
        if hit is not None:
            return hit
    return None


def _is_portal_hub(items: list[Any], sw: int, sh: int) -> bool:
    roi = wide_roi(_PORTAL_TITLE_ROI, sw, sh, anchor="left")
    for it in items:
        if in_roi(it, roi) and any(kw in _compact(getattr(it, "text", "")).lower() for kw in _PORTAL_TITLE_KEYWORDS):
            return True
    return False


def _enter_cooking_portal(nav: GameNavigator, stop: threading.Event, timeout_s: float = 35.0) -> bool:
    deadline = time.monotonic() + max(8.0, timeout_s)
    flips = 0
    while time.monotonic() < deadline and not stop.is_set():
        screen, items = nav.look()
        frame = getattr(nav, "_frame", None)
        sw, sh = nav_size(nav, frame)
        if is_loading_or_tips_screen(items):
            if sleep_cancelable(0.4, stop):
                return False
            continue
        if find_danger_match(items) is not None:
            return False
        if _is_portal_hub(items, sw, sh):
            hit = _find_any_keyword(items, COOKING_PORTAL_KEYWORDS)
            if hit is not None:
                hcx, hcy = center(hit)
                go_pt = (hcx, 610)
                best_dx = 150
                for it in items:
                    if _compact(getattr(it, "text", "")).lower() in ("go", "go!", "go！", "前往", "进入"):
                        gx, gy = center(it)
                        if gy > hcy and abs(gx - hcx) < best_dx:
                            best_dx, go_pt = abs(gx - hcx), (gx, gy)
                nav.tap(go_pt, "进入拼配厨房 (GO!)")
                sleep_cancelable(1.5, stop)
                return True
            if flips < 6:
                flips += 1
                nav.tap(wide_point((1238, 360), sw, sh, anchor="right"), "传送门翻页")
                sleep_cancelable(0.7, stop)
                continue
            nav.tap(wide_point((1013, 610), sw, sh, anchor="center"), "进入拼配厨房")
            sleep_cancelable(1.5, stop)
            return True
        if screen in (Screen.HOME, Screen.PARK):
            g_roi = wide_roi(_HOME_GAME_ROI, sw, sh, anchor="right")
            btn = _find_any_keyword(items, _HOME_GAME_KEYWORDS, g_roi)
            if btn is not None:
                bx, _ = center(btn)
                nav.tap((bx, 68), "主界面·游戏（演出左侧）")
            else:
                nav.tap(wide_point((827, 68), sw, sh, anchor="right"), "主界面·游戏（演出左侧）")
            sleep_cancelable(1.2, stop)
            continue
        if home_icon(items, frame=frame):
            nav.tap(wide_point(BTN_HOME, sw, sh, anchor="right"), "返回主界面")
        else:
            nav.tap(wide_point(BTN_TOP_CLOSE, sw, sh, anchor="right"), "返回上一页")
        sleep_cancelable(0.9, stop)
    return False


def _is_boost_popup(items: list[Any], sw: int, sh: int) -> bool:
    roi = wide_roi(BOOST_MODAL_ROI, sw, sh, anchor="right")
    return any(find_ci(items, kw, roi) is not None for kw in COOKING_BOOST_MODAL_KEYWORDS)


def _is_mode_popup(items: list[Any]) -> bool:
    if any(find_ci(items, kw) is not None for kw in COOKING_MODE_MODAL_KEYWORDS):
        return True
    return find_ci(items, "easy") is not None and find_ci(items, "normal") is not None and find_ci(items, "score") is not None


def _is_boost_popup_zero(frame: np.ndarray | None) -> bool:
    """跨语言视觉校验右锚「充能设定」弹窗当前是否为 0 消耗（兼容 16:9 恒等与 20:9 右对齐切片）。"""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return False
    right_slice, _, rw, rh = crop_right_16_9(frame)
    norm = (
        right_slice
        if (rw == DESIGN_W and rh == DESIGN_H)
        else cv2.resize(right_slice, (DESIGN_W, DESIGN_H), interpolation=cv2.INTER_AREA)
    )
    hsv = cv2.cvtColor(norm, cv2.COLOR_BGR2HSV)
    bar = hsv[427:436, 865:1050]
    bar_cyan = float(((bar[:, :, 0] >= 85) & (bar[:, :, 0] <= 112) & (bar[:, :, 1] >= 110) & (bar[:, :, 2] >= 180)).mean())
    bx, by = DEFAULT_BOOST_MIN_XY
    patch = hsv[max(0, by - 18) : min(DESIGN_H, by + 18), max(0, bx - 18) : min(DESIGN_W, bx + 18)]
    btn_v = float(patch[:, :, 2].mean()) if patch.size else 255.0
    knob_strip = (hsv[420:442, 855:1065, 1] < 25) & (hsv[420:442, 855:1065, 2] > 240)
    cols = np.where(knob_strip.mean(axis=0) > 0.65)[0]
    knob_x = int(cols.mean() + 855) if len(cols) else -1
    return (bar_cyan < 0.05) and (btn_v < 235.0) and (knob_x < 0 or knob_x <= 895)


def _lobby_boost_badge_is_zero(items: list[Any], sw: int, sh: int) -> bool | None:
    roi = wide_roi(LOBBY_BOOST_BADGE_ROI, sw, sh, anchor="right")
    for it in items:
        if not in_roi(it, roi):
            continue
        txt = _compact(getattr(it, "text", "")).lower()
        if not txt:
            continue
        if re.search(r"(?:^|[x×])0(?:$|[|x×])", txt):
            return True
        if re.search(r"[x×]?([1-9]\d?)(?:[|]|$)", txt):
            return False
    return None


def _is_cooking_settlement(items: list[Any]) -> bool:
    return any(find_ci(items, kw) is not None for kw in COOKING_SETTLEMENT_KEYWORDS)


def _is_cooking_lobby_or_menu(items: list[Any], sw: int, sh: int) -> bool:
    if _is_boost_popup(items, sw, sh) or _is_mode_popup(items) or _is_cooking_settlement(items):
        return False
    lobby_btns_roi = wide_roi(LOBBY_BOTTOM_BTNS_ROI, sw, sh, anchor="right")
    br_roi = wide_roi(BOTTOM_RIGHT_BTN_ROI, sw, sh, anchor="right")
    has_boost_or_mode = find_ci(items, "boost", lobby_btns_roi) is not None or find_ci(items, "mode", lobby_btns_roi) is not None
    has_play = _find_any_keyword(items, COOKING_START_KEYWORDS, br_roi) is not None
    if has_boost_or_mode and has_play:
        return True
    if has_play and any(find_ci(items, kw, LOBBY_BODY_ROI) is not None for kw in COOKING_STAMINA_CUE_KEYWORDS):
        return True
    return False


def _has_revive_modal(items: list[Any]) -> bool:
    return any(find_ci(items, kw) is not None for kw in COOKING_REVIVE_CUE_KEYWORDS)


def _parse_stamina_cost_from_ocr(items: list[Any]) -> tuple[int | None, tuple[int, int] | None]:
    if not items:
        return None, None
    cue_item = None
    for kw in COOKING_STAMINA_CUE_KEYWORDS:
        hit = find_ci(items, kw, LOBBY_BODY_ROI)
        if hit is not None:
            cue_item = hit
            break
    if cue_item is None:
        return None, None
    cue_xy = center(cue_item)
    cue_txt = _compact(getattr(cue_item, "text", ""))
    if "/" not in cue_txt:
        m = re.search(r"(\d{1,3})", cue_txt)
        if m:
            val = int(m.group(1))
            if 0 <= val <= 200:
                return val, cue_xy
    best_val: int | None = None
    best_dist = 1e9
    for it in items:
        if it is cue_item or not in_roi(it, LOBBY_BODY_ROI):
            continue
        txt = _compact(getattr(it, "text", ""))
        if "/" in txt:
            continue
        m = re.fullmatch(r"[x×]?\s*(\d{1,3})", txt)
        if not m:
            continue
        ix, iy = center(it)
        if abs(iy - cue_xy[1]) > 75:
            continue
        dist = abs(ix - cue_xy[0]) + abs(iy - cue_xy[1]) * 2
        if dist < best_dist:
            val = int(m.group(1))
            if 0 <= val <= 200:
                best_dist = dist
                best_val = val
    return best_val, cue_xy


def _extract_auto_tickets_from_ocr(items: list[Any], frame: np.ndarray | None = None) -> int | None:
    for kw in COOKING_TICKET_KEYWORDS:
        hit = find_ci(items, kw)
        if hit is None:
            continue
        raw = _compact(getattr(hit, "text", ""))
        m = re.search(r"[x×+]\s*(\d{1,3})", raw)
        if m:
            return int(m.group(1))
        hx, hy = center(hit)
        for it in items:
            if it is hit:
                continue
            ix, iy = center(it)
            if abs(ix - hx) <= 130 and abs(iy - hy) <= 90:
                m2 = re.search(r"^[x×+]?(\d{1,3})$", _compact(getattr(it, "text", "")))
                if m2:
                    val = int(m2.group(1))
                    if 1 <= val <= 50:
                        return val

    auto_hit = None
    for it in items:
        if _compact(getattr(it, "text", "")).lower() != "auto":
            continue
        ax, ay = center(it)
        if 480 <= ax <= 1220 and 370 <= ay <= 480:
            auto_hit = it
            break
    if auto_hit is None:
        return None
    ax, ay = center(auto_hit)
    for it in items:
        if it is auto_hit:
            continue
        ix, iy = center(it)
        if abs(ix - ax) <= 42 and 18 <= (iy - ay) <= 56:
            m = re.fullmatch(r"[x×+]?(\d{1,2})", _compact(getattr(it, "text", "")))
            if m:
                val = int(m.group(1))
                if 1 <= val <= 20:
                    return val
    if frame is not None and isinstance(frame, np.ndarray) and frame.size > 0:
        norm = (
            frame
            if (frame.shape[1] == DESIGN_W and frame.shape[0] == DESIGN_H)
            else cv2.resize(frame, (DESIGN_W, DESIGN_H), interpolation=cv2.INTER_AREA)
        )
        y1, y2 = max(0, ay + 29), min(DESIGN_H, ay + 43)
        x1, x2 = max(0, ax - 20), min(DESIGN_W, ax + 20)
        if y2 > y1 + 4 and x2 > x1 + 4:
            hsv = cv2.cvtColor(norm[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
            mask = ((hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 205)).astype(np.uint8) * 255
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            valid = [
                i
                for i in range(1, n)
                if 6 <= stats[i, cv2.CC_STAT_HEIGHT] <= 13
                and 2 <= stats[i, cv2.CC_STAT_WIDTH] <= 14
                and stats[i, cv2.CC_STAT_AREA] >= 10
            ]
            if len(valid) == 1:
                bw = int(stats[valid[0], cv2.CC_STAT_WIDTH])
                bh = int(stats[valid[0], cv2.CC_STAT_HEIGHT])
                if bw <= 6 and bh >= 9 and bw / max(1, bh) <= 0.65:
                    return 1
    return 1


class _WideCenterGrabber:
    """将原始帧（16:9 或 20:9/21:9）自动裁剪为居中 16:9 切片喂给 ``kitchen_bot``，并保留逆映射偏移量。"""

    def __init__(self, source: Any) -> None:
        self._source = source
        self.last_offset_x: int = 0
        self.last_full_size: tuple[int, int] = (DESIGN_W, DESIGN_H)
        self.last_slice_size: tuple[int, int] = (DESIGN_W, DESIGN_H)

    def grab(self) -> tuple[float, np.ndarray]:
        got = self._source.grab()
        raw = got[0] if isinstance(got, tuple) else got
        if not isinstance(raw, np.ndarray) or raw.size == 0:
            raise RuntimeError("无法捕获游戏画面")
        fh, fw = raw.shape[:2]
        center_slice, offset_x, sw, sh = crop_center_16_9(raw)
        self.last_offset_x = int(offset_x)
        self.last_full_size = (int(fw), int(fh))
        self.last_slice_size = (int(sw), int(sh))
        return time.monotonic(), center_slice

    def frame_after(
        self,
        after_ts: float,
        *,
        timeout: float = 0.15,
        stop: threading.Event | None = None,
    ) -> tuple[float, np.ndarray] | None:
        deadline = time.monotonic() + max(0.02, timeout)
        while time.monotonic() < deadline:
            if stop is not None and stop.is_set():
                return None
            now = time.monotonic()
            if now < after_ts:
                time.sleep(min(0.015, after_ts - now))
                continue
            return self.grab()
        return self.grab()


def _should_stop_by_targets(
    stats: MobileCookingStats,
    *,
    target_games: int,
    target_tickets: int,
    max_seconds: float,
    once: bool,
    started_at: float,
) -> str | None:
    if once and stats.games_played >= 1:
        return "已完成单局模式目标"
    if target_games > 0 and stats.games_played >= target_games:
        return f"已达到目标局数 {target_games}"
    if target_tickets > 0 and stats.auto_tickets_earned >= target_tickets:
        return f"已达到目标自动券 {target_tickets} 张"
    if max_seconds > 0.0 and (time.monotonic() - started_at) >= max_seconds:
        return f"已达到最长运行时长 {max_seconds:.0f}s"
    return None


def _prepare_and_enter_round(
    *,
    nav: GameNavigator,
    touch: Any,
    model: Any,
    has_next_button_fn: Any,
    zero_stamina: bool,
    boost_verified_state: dict[str, bool],
    stop: threading.Event,
    timeout_s: float = 45.0,
) -> tuple[bool, str, bool]:
    """返回 ``(entered_ok, stop_reason, danger_blocked)``。"""
    deadline = time.monotonic() + max(10.0, timeout_s)
    boost_zero_attempts = 0
    stamina_adjust_attempts = 0
    last_tap_ts = 0.0

    while time.monotonic() < deadline:
        if stop.is_set():
            return False, "用户手动停止", False
        _, items = nav.look()
        frame = getattr(nav, "_frame", None)
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            if sleep_cancelable(0.25, stop):
                return False, "用户手动停止", False
            continue
        if is_loading_or_tips_screen(items):
            if sleep_cancelable(0.35, stop):
                return False, "用户手动停止", False
            continue

        # 0 钻石红线置顶拦截
        danger = find_danger_match(items)
        if danger is not None:
            kw, raw = danger
            msg = f"检测到钻石/付费提示（命中={kw!r}，原文={raw!r}），严守 0 钻石红线安全中止"
            logger.warning("拼配厨房：%s", msg)
            cancel_btn = _find_any_keyword(items, ("取消", "算了", "关闭"))
            if cancel_btn is not None:
                nav.tap(center(cancel_btn), "拼配厨房·安全取消付费提示")
            return False, msg, True

        sw, sh = nav_size(nav, frame)
        source_size = (sw, sh)

        if _is_portal_hub(items, sw, sh):
            if not _enter_cooking_portal(nav, stop, timeout_s=20.0):
                return False, "未能从迷你游戏传送门进入拼配厨房", False
            continue

        if _is_mode_popup(items):
            cancel_roi = wide_roi((600, 580, 360, 140), sw, sh, anchor="right")
            cancel_btn = _find_any_keyword(items, ("算了", "取消", "cancel"), cancel_roi)
            cx, cy = center(cancel_btn) if cancel_btn is not None else wide_point(DEFAULT_MODE_CANCEL_XY, sw, sh, anchor="right")
            safe_pointer_tap(touch, cx, cy, source_size=source_size)
            logger.info("拼配厨房·关闭模式选择弹窗 @ (%d, %d)", cx, cy)
            last_tap_ts = time.monotonic()
            if sleep_cancelable(0.8, stop):
                return False, "用户手动停止", False
            continue

        if _is_boost_popup(items, sw, sh):
            confirm_pt = wide_point(DEFAULT_BOOST_CONFIRM_XY, sw, sh, anchor="right")
            cancel_pt = wide_point(DEFAULT_BOOST_CANCEL_XY, sw, sh, anchor="right")
            zero_pt = wide_point(DEFAULT_BOOST_MIN_XY, sw, sh, anchor="right")
            if not zero_stamina:
                safe_pointer_tap(touch, confirm_pt[0], confirm_pt[1], source_size=source_size)
                last_tap_ts = time.monotonic()
                if sleep_cancelable(0.8, stop):
                    return False, "用户手动停止", False
                continue
            if _is_boost_popup_zero(frame):
                boost_verified_state["zero_verified"] = True
                safe_pointer_tap(touch, confirm_pt[0], confirm_pt[1], source_size=source_size)
                logger.info("拼配厨房·充能设定已确认为 0 消耗，点击「决定」@ %s", confirm_pt)
                last_tap_ts = time.monotonic()
                if sleep_cancelable(1.2, stop):
                    return False, "用户手动停止", False
                continue
            if boost_zero_attempts >= 3:
                safe_pointer_tap(touch, cancel_pt[0], cancel_pt[1], source_size=source_size)
                msg = "充能设定弹窗多次点击「<<」归零未生效，为防止误耗体力已取消并安全中止"
                logger.warning("拼配厨房：%s", msg)
                return False, msg, False
            boost_zero_attempts += 1
            safe_pointer_tap(touch, zero_pt[0], zero_pt[1], source_size=source_size)
            logger.info("拼配厨房·充能设定点击「<<」一键归 0（第 %d/3 次）@ %s", boost_zero_attempts, zero_pt)
            if sleep_cancelable(0.45, stop):
                return False, "用户手动停止", False
            continue

        in_lobby = _is_cooking_lobby_or_menu(items, sw, sh)
        in_settlement = _is_cooking_settlement(items)
        center_slice, _, _, _ = crop_center_16_9(frame)
        canonical, _, _ = model.normalize(center_slice)
        phase = model.screen_state.classify(canonical).get("phase", "unknown")
        if not in_lobby and not in_settlement and phase in ("order", "playing", "dish_complete"):
            return True, "", False

        if _has_revive_modal(items):
            end_btn = _find_any_keyword(items, COOKING_END_KEYWORDS)
            if end_btn is not None:
                nav.tap(center(end_btn), "拼配厨房·关闭复活弹窗")
                last_tap_ts = time.monotonic()
                if sleep_cancelable(0.8, stop):
                    return False, "用户手动停止", False
                continue
            return False, "检测到复活弹窗且未找到取消按钮，安全中止", False

        if zero_stamina and in_lobby:
            lobby_btns_roi = wide_roi(LOBBY_BOTTOM_BTNS_ROI, sw, sh, anchor="right")
            badge_zero = _lobby_boost_badge_is_zero(items, sw, sh)
            boost_btn = find_ci(items, "boost", lobby_btns_roi)
            if boost_btn is not None and (not boost_verified_state.get("zero_verified") or badge_zero is not True):
                bx, by = center(boost_btn) if boost_btn is not None else wide_point(DEFAULT_LOBBY_BOOST_BTN_XY, sw, sh, anchor="right")
                safe_pointer_tap(touch, bx, by, source_size=source_size)
                logger.info("拼配厨房大厅·打开 BOOST 充能设定校验 0 体力（首次校验=%s, 徽章0=%s）", not boost_verified_state.get("zero_verified"), badge_zero)
                last_tap_ts = time.monotonic()
                if sleep_cancelable(0.85, stop):
                    return False, "用户手动停止", False
                continue
            if boost_btn is None:
                cost_val, cue_xy = _parse_stamina_cost_from_ocr(items)
                if cost_val is not None and cost_val > 0:
                    if stamina_adjust_attempts >= 4:
                        return False, f"检测到体力消耗 {cost_val} 且多次归零未生效，为防误耗体力已安全中止", False
                    stamina_adjust_attempts += 1
                    zpt = wide_point(DEFAULT_BOOST_MIN_XY, sw, sh, anchor="right")
                    safe_pointer_tap(touch, zpt[0], zpt[1], source_size=source_size)
                    sleep_cancelable(0.35, stop)
                    continue
                if cost_val == 0:
                    stamina_adjust_attempts = 0
                    boost_verified_state["zero_verified"] = True

        now = time.monotonic()
        if now - last_tap_ts < 0.85:
            if sleep_cancelable(0.15, stop):
                return False, "用户手动停止", False
            continue

        br_roi = wide_roi(BOTTOM_RIGHT_BTN_ROI, sw, sh, anchor="right")
        cr_roi = wide_roi(CONTINUE_RIGHT_ROI, sw, sh, anchor="center")
        btn = (
            _find_any_keyword(items, COOKING_START_KEYWORDS, br_roi)
            or _find_any_keyword(items, COOKING_NEXT_KEYWORDS, br_roi)
            or _find_any_keyword(items, COOKING_REPLAY_KEYWORDS, cr_roi)
        )
        if btn is not None:
            bx, by = center(btn)
            safe_pointer_tap(touch, bx, by, source_size=source_size)
            logger.info("拼配厨房·点击按钮「%s」@ (%d, %d)", getattr(btn, "text", ""), bx, by)
            last_tap_ts = time.monotonic()
            if sleep_cancelable(1.6 if in_lobby else 0.95, stop):
                return False, "用户手动停止", False
            continue

        center_has_next = bool(has_next_button_fn(canonical))
        right_has_next = False
        if is_wide_aspect(sw, sh):
            right_slice, _, _, _ = crop_right_16_9(frame)
            right_canon, _, _ = model.normalize(right_slice)
            right_has_next = bool(has_next_button_fn(right_canon))
        if center_has_next or right_has_next:
            anchor = "right" if (in_lobby or not center_has_next) else "center"
            pt = wide_point(DEFAULT_PLAY_BTN_XY if in_lobby else DEFAULT_NEXT_BTN_XY, sw, sh, anchor=anchor)
            safe_pointer_tap(touch, pt[0], pt[1], source_size=source_size)
            logger.info("拼配厨房·点击右下角推进按钮 @ %s（anchor=%s）", pt, anchor)
            last_tap_ts = time.monotonic()
            if sleep_cancelable(0.9, stop):
                return False, "用户手动停止", False
            continue

        if sleep_cancelable(0.25, stop):
            return False, "用户手动停止", False

    return False, f"在 {timeout_s:.0f}s 内未能进入拼配厨房对局画面", False


def _play_single_cooking_game(
    *,
    grabber: _WideCenterGrabber,
    touch: Any,
    model: Any,
    planner_cls: Any,
    choose_motion_food_fn: Any,
    choose_relocated_food_fn: Any,
    select_followup_fn: Any,
    adjusted_point_fn: Any,
    shuffle_state_fn: Any,
    result_reader_cls: Any,
    burst_after_dish: bool,
    stats: MobileCookingStats,
    stop: threading.Event,
    max_round_seconds: float = 240.0,
) -> dict[str, Any]:
    planner = planner_cls(burst_after_dish=burst_after_dish)
    round_started = time.monotonic()
    deadline = round_started + max(30.0, max_round_seconds)
    fresh_after = 0.0
    last_frame: np.ndarray | None = None
    natural_end = False
    burst_detected = False
    logged_burst_switch = False
    reject_streak = 0

    def _tap_slice(sx: float, sy: float) -> None:
        fw, fh = grabber.last_full_size
        px, py = cooking_slice_px_to_full_px(sx, sy, offset_x=grabber.last_offset_x, full_w=fw, full_h=fh)
        _tap_native_px(touch, px, py)

    def _frame_after_cb(ts: float, timeout: float = 0.12) -> tuple[float, np.ndarray] | None:
        return grabber.frame_after(ts, timeout=timeout, stop=stop)

    while time.monotonic() < deadline:
        if stop.is_set():
            break
        now = time.monotonic()
        if now < fresh_after:
            if sleep_cancelable(min(0.05, fresh_after - now), stop):
                break
            continue

        stamp, frame = grabber.grab()
        last_frame = frame
        perception = model.analyze(frame, fast=True)
        action = model.supplement.propose(planner, perception, frame)

        if planner.bursting and not logged_burst_switch:
            logged_burst_switch = True
            logger.info(
                "拼配厨房：第 1 轮料理已完成（completed=%d），切换为爆槽模式快速结束本局以领取自动券",
                planner.status().get("completed", 0),
            )

        kind = action.get("kind")
        if kind == "stop":
            phase = perception.get("phase")
            natural_end = phase in ("burst", "ending", "results")
            burst_detected = phase == "burst"
            logger.info(
                "拼配厨房单局结束（phase=%s, reason=%s, 估计完成料理=%d）",
                phase,
                action.get("reason", ""),
                planner.status().get("completed", 0),
            )
            break

        if kind == "wait":
            if sleep_cancelable(0.06, stop):
                break
            continue

        if kind == "continue":
            _tap_slice(float(action["x"]), float(action["y"]))
            fresh_after = time.monotonic() + 0.55
            continue

        if kind == "shuffle":
            latest_ts, latest_frame = grabber.grab()
            canonical_now, _, _ = model.normalize(latest_frame)
            state_now = model.screen_state.classify(canonical_now)
            sh_info = shuffle_state_fn(canonical_now, state_now["phase"])
            if state_now["phase"] == "playing" and sh_info.get("ready", False) and (latest_ts - planner.shuffle_at) >= 5.0:
                _tap_slice(float(action["x"]), float(action["y"]))
                planner.shuffle_at = time.monotonic()
                stats.shuffles_made += 1
                fresh_after = time.monotonic() + 0.85
            else:
                fresh_after = time.monotonic() + 0.12
            continue

        if kind == "food":
            latest = _frame_after_cb(stamp + 0.04, timeout=0.08)
            if latest is None or latest[0] <= stamp:
                planner.planned = None
                if sleep_cancelable(0.04, stop):
                    break
                continue

            chosen = choose_motion_food_fn(
                planner.food_options,
                model,
                frame,
                stamp,
                latest,
                planner.inventory,
                planner.order,
                supplement=model.supplement,
            )
            chosen = choose_relocated_food_fn(
                chosen,
                planner.food_options,
                model,
                planner,
                perception,
                latest,
                _frame_after_cb,
            )
            if chosen.get("execution_packet"):
                latest = chosen["execution_packet"]
                planner.inventory = collections.Counter(chosen["refreshed_inventory"])

            chosen_action = chosen["action"]
            click_pt = chosen["point"]
            planner.planned = chosen["planned"]

            if chosen_action.get("kind") != "food" or click_pt is None:
                reject_streak += 1
                if reject_streak in (5, 15, 30):
                    logger.info(
                        "拼配厨房：连续 %d 帧未通过最新帧复核（reason=%s, bursting=%s）",
                        reject_streak,
                        chosen_action.get("reason", ""),
                        planner.bursting,
                    )
                fresh_after = time.monotonic() + 0.05
                continue
            reject_streak = 0

            _tap_slice(float(click_pt[0]), float(click_pt[1]))
            planner.commit()
            stats.clicks_made += 1

            followup = (
                None
                if planner.bursting or chosen_action.get("source") in ("supplement", "local_relocation")
                else select_followup_fn(chosen_action, perception, planner.inventory)
            )
            if followup is not None:
                tracked = adjusted_point_fn(frame, stamp, latest[1], latest[0], (followup["x"], followup["y"]), lead=0)
                if tracked is not None:
                    pkt2 = _frame_after_cb(time.monotonic() + 0.04, timeout=0.08)
                    if pkt2 is not None:
                        pt2 = adjusted_point_fn(latest[1], latest[0], pkt2[1], pkt2[0], tracked, lead=0.05)
                        if pt2 is not None:
                            c2, top2, sc2 = model.normalize(pkt2[1])
                            cx2 = round(pt2[0] / sc2)
                            cy2 = round((pt2[1] - top2) / sc2)
                            st2 = model.screen_state.classify(c2)
                            crop2 = c2[max(0, cy2 - 32) : min(864, cy2 + 32), max(0, cx2 - 32) : min(1536, cx2 + 32)]
                            chk2 = (
                                model.point_classifier.classify([crop2])[0]
                                if getattr(model, "point_classifier", None) is not None and crop2.size
                                else {}
                            )
                            if (
                                st2["phase"] == "playing"
                                and st2["order"] == planner.order
                                and chk2.get("label") == chosen_action["label"]
                                and chk2.get("score", 0.0) >= 0.995
                            ):
                                _tap_slice(float(pt2[0]), float(pt2[1]))
                                stats.clicks_made += 1

            fresh_after = time.monotonic() + (0.14 if planner.bursting else 0.20)
            continue

    verified_dishes: int | None = None
    verified_score: int | None = None
    if last_frame is not None and natural_end:
        reader = result_reader_cls()
        read_deadline = time.monotonic() + 4.5
        cur_frame = last_frame
        while time.monotonic() < read_deadline and not stop.is_set():
            canonical, _, _ = model.normalize(cur_frame)
            st = model.screen_state.classify(canonical)
            if st.get("phase") == "results":
                res = reader.read(canonical, st)
                if res.get("verified"):
                    verified_dishes = res.get("completed_dishes")
                    verified_score = res.get("score")
                    break
            if sleep_cancelable(0.25, stop):
                break
            _, cur_frame = grabber.grab()

    est_dishes = int(planner.status().get("completed", 0) or 0)
    dishes = int(verified_dishes) if verified_dishes is not None else est_dishes
    return {
        "natural_end": natural_end,
        "burst_detected": burst_detected or planner.bursting,
        "dishes": dishes,
        "score": verified_score,
        "duration_s": time.monotonic() - round_started,
    }


def _settle_after_round(
    *,
    nav: GameNavigator,
    touch: Any,
    model: Any,
    has_next_button_fn: Any,
    will_continue: bool,
    stop: threading.Event,
    timeout_s: float = 35.0,
) -> tuple[bool, int | None, str, bool]:
    """返回 ``(settled_ok, detected_tickets, err_msg, danger_blocked)``。"""
    deadline = time.monotonic() + max(10.0, timeout_s)
    detected_tickets: int | None = None
    last_tap_ts = 0.0

    while time.monotonic() < deadline:
        if stop.is_set():
            return False, detected_tickets, "用户手动停止", False
        _, items = nav.look()
        frame = getattr(nav, "_frame", None)
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            if sleep_cancelable(0.25, stop):
                return False, detected_tickets, "用户手动停止", False
            continue
        if is_loading_or_tips_screen(items):
            if sleep_cancelable(0.35, stop):
                return False, detected_tickets, "用户手动停止", False
            continue

        danger = find_danger_match(items)
        if danger is not None:
            kw, raw = danger
            msg = f"结算阶段检测到钻石/付费提示（命中={kw!r}，原文={raw!r}），严守 0 钻石红线中止"
            logger.warning("拼配厨房：%s", msg)
            cancel_btn = _find_any_keyword(items, ("取消", "算了", "关闭"))
            if cancel_btn is not None:
                nav.tap(center(cancel_btn), "拼配厨房·安全取消付费提示")
            return False, detected_tickets, msg, True

        sw, sh = nav_size(nav, frame)
        source_size = (sw, sh)

        tk_num = _extract_auto_tickets_from_ocr(items, frame)
        if tk_num is not None:
            detected_tickets = tk_num

        if _is_portal_hub(items, sw, sh) or _is_cooking_lobby_or_menu(items, sw, sh):
            return True, detected_tickets, "", False

        center_slice, _, _, _ = crop_center_16_9(frame)
        canonical, _, _ = model.normalize(center_slice)
        phase = model.screen_state.classify(canonical).get("phase", "unknown")
        if will_continue and not _is_cooking_settlement(items) and phase in ("order", "playing"):
            return True, detected_tickets, "", False

        if _has_revive_modal(items):
            end_btn = _find_any_keyword(items, COOKING_END_KEYWORDS)
            if end_btn is not None:
                bx, by = center(end_btn)
                safe_pointer_tap(touch, bx, by, source_size=source_size)
                logger.info("拼配厨房结算·拒绝复活并点击「%s」", getattr(end_btn, "text", ""))
                last_tap_ts = time.monotonic()
                if sleep_cancelable(0.9, stop):
                    return False, detected_tickets, "用户手动停止", False
                continue
            return False, detected_tickets, "爆槽后出现复活弹窗且未识别到取消按钮，安全中止", False

        now = time.monotonic()
        if now - last_tap_ts < 0.75:
            if sleep_cancelable(0.15, stop):
                return False, detected_tickets, "用户手动停止", False
            continue

        br_roi = wide_roi(BOTTOM_RIGHT_BTN_ROI, sw, sh, anchor="right")
        cl_roi = wide_roi(CONTINUE_LEFT_ROI, sw, sh, anchor="center")
        cr_roi = wide_roi(CONTINUE_RIGHT_ROI, sw, sh, anchor="center")

        if not will_continue:
            end_btn = _find_any_keyword(items, COOKING_END_KEYWORDS, cl_roi) or _find_any_keyword(items, COOKING_END_KEYWORDS, br_roi)
            if end_btn is not None:
                bx, by = center(end_btn)
                safe_pointer_tap(touch, bx, by, source_size=source_size)
                logger.info("拼配厨房结算·已达标，点击「%s」结束", getattr(end_btn, "text", ""))
                sleep_cancelable(1.2, stop)
                return True, detected_tickets, "", False

        replay_btn = _find_any_keyword(items, COOKING_REPLAY_KEYWORDS, cr_roi) if will_continue else None
        next_btn = replay_btn or _find_any_keyword(items, COOKING_NEXT_KEYWORDS, br_roi)
        if next_btn is not None:
            bx, by = center(next_btn)
            safe_pointer_tap(touch, bx, by, source_size=source_size)
            logger.info("拼配厨房结算·点击「%s」@ (%d, %d)", getattr(next_btn, "text", ""), bx, by)
            last_tap_ts = time.monotonic()
            if sleep_cancelable(0.95, stop):
                return False, detected_tickets, "用户手动停止", False
            continue

        center_has_next = bool(has_next_button_fn(canonical))
        right_has_next = False
        if is_wide_aspect(sw, sh):
            right_slice, _, _, _ = crop_right_16_9(frame)
            right_canon, _, _ = model.normalize(right_slice)
            right_has_next = bool(has_next_button_fn(right_canon))
        if center_has_next or right_has_next:
            anchor = "center" if center_has_next else "right"
            pt = wide_point(DEFAULT_NEXT_BTN_XY, sw, sh, anchor=anchor)
            safe_pointer_tap(touch, pt[0], pt[1], source_size=source_size)
            logger.info("拼配厨房结算·点击右下角推进按钮 @ %s（anchor=%s）", pt, anchor)
            last_tap_ts = time.monotonic()
            if sleep_cancelable(0.95, stop):
                return False, detected_tickets, "用户手动停止", False
            continue

        if sleep_cancelable(0.25, stop):
            return False, detected_tickets, "用户手动停止", False

    return False, detected_tickets, "", False


def run_mobile_cooking(
    nav: GameNavigator,
    *,
    burst_after_dish: bool = True,
    zero_stamina: bool = True,
    point_model: str = "resnet18",
    target_games: int = 0,
    target_tickets: int = 0,
    max_seconds: float = 0.0,
    once: bool = False,
    auto_nav: bool = True,
    model_dir: str | Path | None = None,
    auto_download_models: bool = True,
    model_override: Any | None = None,
) -> dict[str, Any]:
    """移动端 1:1 拼配厨房（Collect Cooking）自动刷自动券 / 完整料理运行入口。"""
    pm_norm = str(point_model or "resnet18").strip().lower()
    if pm_norm not in COOKING_POINT_MODELS:
        pm_norm = "resnet18"

    stop = nav.stop
    stats = MobileCookingStats(burst_after_dish=bool(burst_after_dish))
    started_at = time.monotonic()
    prev_model_dir_env = os.environ.get("COOKING_MODEL_DIR")

    try:
        resolved_dir = resolve_mobile_cooking_models_dir(model_dir)
        os.environ["COOKING_MODEL_DIR"] = str(resolved_dir)
        set_cancel_checker(stop.is_set)

        from .kitchen_bot.fast_followup import select_followup
        from .kitchen_bot.guarded_local_relocation import choose_relocated_food
        from .kitchen_bot.inference_backend import model_path
        from .kitchen_bot.motion import adjusted_point
        from .kitchen_bot.motion_click import choose_motion_food
        from .kitchen_bot.perception import Perception
        from .kitchen_bot.planner import Planner
        from .kitchen_bot.result_reader import ResultReader
        from .kitchen_bot.session_flow import has_next_button
        from .kitchen_bot.shuffle_state import shuffle_state
        from .kitchen_bot.supplemental_food import SelectedSupplement

        if model_override is not None:
            model = model_override
        else:
            ensure_mobile_cooking_models(
                resolved_dir,
                point_model=pm_norm,
                download=auto_download_models,
                stop=stop,
            )
            pm_file = point_model_filename(pm_norm)
            logger.info("移动拼配厨房：正在加载 ONNX 模型（point=%s, dir=%s）...", pm_file, resolved_dir)
            model = Perception(point_model=pm_file, backend="auto")
            model.supplement = SelectedSupplement(model, model_path("segmenter-positive-surfaces"))
            logger.info("移动拼配厨房：模型加载完成，推理后端=%s", model.device)

        if auto_nav and not stop.is_set():
            _, init_items = nav.look()
            init_frame = getattr(nav, "_frame", None)
            sw0, sh0 = nav_size(nav, init_frame)
            in_cooking = False
            if isinstance(init_frame, np.ndarray) and init_frame.size > 0:
                cs0, _, _, _ = crop_center_16_9(init_frame)
                c0, _, _ = model.normalize(cs0)
                p0 = model.screen_state.classify(c0).get("phase", "unknown")
                in_cooking = p0 in ("order", "playing", "dish_complete", "burst", "ending", "results")
            if not in_cooking and not _is_cooking_lobby_or_menu(init_items, sw0, sh0):
                go_home_fn = getattr(nav, "go_home", None)
                if callable(go_home_fn):
                    try:
                        go_home_fn(timeout_s=25.0)
                    except Exception as exc:
                        logger.warning("移动拼配厨房进场前返回主界面异常（继续尝试传送门）：%s", exc)
                if not _enter_cooking_portal(nav, stop):
                    stats.stopped_reason = "未能从主界面进入拼配厨房"
                    stats.elapsed_s = time.monotonic() - started_at
                    return stats.to_dict()

        grabber = _WideCenterGrabber(nav.source)
        boost_verified_state = {"zero_verified": False}
        eff_target_games = max(0, int(target_games))
        eff_target_tickets = max(0, int(target_tickets))
        eff_max_s = max(0.0, float(max_seconds))

        while not stop.is_set():
            stop_msg = _should_stop_by_targets(
                stats,
                target_games=eff_target_games,
                target_tickets=eff_target_tickets,
                max_seconds=eff_max_s,
                once=once,
                started_at=started_at,
            )
            if stop_msg:
                stats.stopped_reason = stop_msg
                break

            ready, err_msg, d_blk = _prepare_and_enter_round(
                nav=nav,
                touch=nav.touch,
                model=model,
                has_next_button_fn=has_next_button,
                zero_stamina=zero_stamina,
                boost_verified_state=boost_verified_state,
                stop=stop,
            )
            if d_blk:
                stats.danger_blocked = True
            if not ready:
                stats.stopped_reason = err_msg or "未能进入拼配厨房对局"
                break

            round_info = _play_single_cooking_game(
                grabber=grabber,
                touch=nav.touch,
                model=model,
                planner_cls=Planner,
                choose_motion_food_fn=choose_motion_food,
                choose_relocated_food_fn=choose_relocated_food,
                select_followup_fn=select_followup,
                adjusted_point_fn=adjusted_point,
                shuffle_state_fn=shuffle_state,
                result_reader_cls=ResultReader,
                burst_after_dish=burst_after_dish,
                stats=stats,
                stop=stop,
            )
            stats.games_played += 1
            dishes = int(round_info.get("dishes", 0) or 0)
            stats.dishes_completed += dishes
            if round_info.get("burst_detected"):
                stats.burst_exits += 1

            provisional_tickets = AUTO_TICKETS_PER_COMPLETED_RUN if dishes >= 1 else 0
            next_stop_msg = _should_stop_by_targets(
                MobileCookingStats(
                    games_played=stats.games_played,
                    dishes_completed=stats.dishes_completed,
                    auto_tickets_earned=stats.auto_tickets_earned + provisional_tickets,
                    burst_after_dish=burst_after_dish,
                ),
                target_games=eff_target_games,
                target_tickets=eff_target_tickets,
                max_seconds=eff_max_s,
                once=once,
                started_at=started_at,
            )
            will_continue = (next_stop_msg is None) and (not stop.is_set())

            settled, ocr_tickets, settle_err, d_blk2 = _settle_after_round(
                nav=nav,
                touch=nav.touch,
                model=model,
                has_next_button_fn=has_next_button,
                will_continue=will_continue,
                stop=stop,
            )
            if d_blk2:
                stats.danger_blocked = True

            if ocr_tickets is not None:
                earned_this_round = ocr_tickets
            elif settled:
                earned_this_round = provisional_tickets
            else:
                earned_this_round = 0
            stats.auto_tickets_earned += earned_this_round
            if settled or ocr_tickets is not None:
                logger.info(
                    "移动拼配厨房第 %d 局结算：料理 %d 轮，自动券 +%d（累计 %d 张，耗时 %.1fs）",
                    stats.games_played,
                    dishes,
                    earned_this_round,
                    stats.auto_tickets_earned,
                    float(round_info.get("duration_s", 0.0)),
                )
            else:
                logger.warning(
                    "移动拼配厨房第 %d 局未完成结算（超时未回到大厅且未识别到自动券奖励），自动券 +0（料理 %d 轮，累计 %d 张，耗时 %.1fs）",
                    stats.games_played,
                    dishes,
                    stats.auto_tickets_earned,
                    float(round_info.get("duration_s", 0.0)),
                )

            if settle_err:
                stats.stopped_reason = settle_err
                break
            if next_stop_msg:
                stats.stopped_reason = next_stop_msg
                break
            if not settled:
                stats.stopped_reason = "结算续局流程超时，已安全停止"
                break
    finally:
        set_cancel_checker(None)
        if prev_model_dir_env is None:
            os.environ.pop("COOKING_MODEL_DIR", None)
        else:
            os.environ["COOKING_MODEL_DIR"] = prev_model_dir_env
        safe_release_all(nav)
        release_android_cooking_models()

    stats.elapsed_s = time.monotonic() - started_at
    return stats.to_dict()
