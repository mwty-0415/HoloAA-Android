"""移动端小游戏 20:9 ↔ 16:9 视口适配器与通用安全触控/0 钻石守卫底座。

严格约束：
- 仅依赖 Python 标准库、`numpy`、`cv2` 与 `holodreams_auto` 移动端核心；
- 16:9 输入时保持 100% 数学恒等（零裁切、零缩放误差）；
- 所有 20:9/21:9 宽屏下居中视口与右锚视口的命中坐标均可无损逆映射回 `1280×720` 全图设计坐标；
- 所有 UI 点击/拖拽/按住统一使用 `finger=9`（兼容 Android 10 指与 PC 键鼠隔离），异常必释放触点。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import cv2
import numpy as np

from ..geometry import is_wide_aspect
from ..nav.daily import BTN_TOP_CLOSE
from ..nav.screens import Rect, _compact, center, find, in_roi, wide_point

logger = logging.getLogger(__name__)

DESIGN_W = 1280
DESIGN_H = 720
POINTER_FINGER = 9

HARD_DIAMOND_WORDS: tuple[str, ...] = (
    "红色钻石",
    "蓝色钻石",
    "用钻石",
    "使用钻石",
    "消耗钻石",
    "钻石",
    "diamond",
    "ダイヤ",
    "다이아",
    "充值",
)

SOFT_PURCHASE_WORDS: tuple[str, ...] = (
    "付费",
    "购买",
    "商店",
    "消费",
    "purchase",
    "buy",
    "shop",
)

EXPLICIT_LOADING_WORDS: tuple[str, ...] = (
    "nowloading",
    "loading",
    "数据加载中",
    "加载中",
    "读取中",
    "通信中",
    "connecting",
    "下载中",
    "waiting.",
)
LOADING_TIPS_WORDS: tuple[str, ...] = ("tips", "小提示", "小贴士", "tip:")
INTERACTIVE_UI_CUES: tuple[str, ...] = (
    "下一步",
    "玩下一个",
    "结束游戏",
    "游玩",
    "再次挑战",
    "我方的回合",
    "对手的回合",
    "悔棋",
    "押注并开始",
    "见好就收",
)
MODAL_CONFIRM_CUES: tuple[str, ...] = (
    "确定",
    "决定",
    "取消",
    "使用",
    "消耗",
    "恢复",
    "是否",
    "确认",
    "继续",
    "不足",
    "立即",
    "confirm",
    "cancel",
)
MODAL_ACTION_BUTTONS: frozenset[str] = frozenset(
    {"确定", "决定", "取消", "使用", "恢复", "购买", "确认", "前往购买", "立即购买", "confirm", "cancel"}
)
PASSIVE_SHOP_MENU_LABELS: frozenset[str] = frozenset({"商店", "乐曲商店", "道具商店", "兑换商店"})
CANCEL_BUTTON_WORDS: tuple[str, ...] = ("取消", "关闭", "不", "cancel", "close", "no", "戻る", "취소")
MODAL_ROI_16: Rect = (220, 130, 840, 460)


def crop_center_16_9(frame: np.ndarray) -> tuple[np.ndarray, int, int, int]:
    """对宽屏帧裁出居中 16:9 视口，返回 ``(slice_img, offset_x, slice_w, slice_h)``。

    16:9（或非宽屏）输入直接返回 ``(frame, 0, W, H)``，零拷贝恒等。
    """
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("输入画面为空")
    full_h, full_w = frame.shape[:2]
    if not is_wide_aspect(full_w, full_h):
        return frame, 0, int(full_w), int(full_h)
    ref_w = min(int(full_w), max(1, round(full_h * 16.0 / 9.0)))
    pad_x = max(0, (int(full_w) - ref_w) // 2)
    return frame[:, pad_x : pad_x + ref_w], pad_x, ref_w, int(full_h)


def crop_right_16_9(frame: np.ndarray) -> tuple[np.ndarray, int, int, int]:
    """对宽屏帧裁出右对齐 16:9 视口，专门捕获 Unity 右锚到屏幕最右缘的按钮/关闭钮。

    16:9（或非宽屏）输入直接返回 ``(frame, 0, W, H)``，零拷贝恒等。
    """
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("输入画面为空")
    full_h, full_w = frame.shape[:2]
    if not is_wide_aspect(full_w, full_h):
        return frame, 0, int(full_w), int(full_h)
    ref_w = min(int(full_w), max(1, round(full_h * 16.0 / 9.0)))
    offset_x = max(0, int(full_w) - ref_w)
    return frame[:, offset_x : offset_x + ref_w], offset_x, ref_w, int(full_h)


def slice_px_to_design(
    x_slice: float,
    y_slice: float,
    *,
    offset_x: int,
    slice_w: int,
    slice_h: int,
    full_w: int,
    full_h: int,
) -> tuple[int, int]:
    """将切片（或已缩放到标准分辨率如 1920×1080 / 1280×720 的切片）内坐标精确逆映射回全图 ``1280×720`` 设计坐标。"""
    fw = max(1, int(full_w))
    fh = max(1, int(full_h))
    sw = max(1, int(slice_w))
    sh = max(1, int(slice_h))
    if is_wide_aspect(fw, fh):
        raw_slice_w = min(fw, max(1, round(fh * 16.0 / 9.0)))
    else:
        raw_slice_w = fw
    px_full = float(offset_x) + float(x_slice) * (raw_slice_w / float(sw))
    py_full = float(y_slice) * (fh / float(sh))
    dx = max(0, min(DESIGN_W - 1, round(px_full * DESIGN_W / float(fw))))
    dy = max(0, min(DESIGN_H - 1, round(py_full * DESIGN_H / float(fh))))
    return dx, dy


def full_px_to_design(x_px: float, y_px: float, full_w: int, full_h: int) -> tuple[int, int]:
    """将原始帧像素坐标换算为 ``1280×720`` 设计坐标。"""
    fw = max(1, int(full_w))
    fh = max(1, int(full_h))
    dx = max(0, min(DESIGN_W - 1, round(float(x_px) * DESIGN_W / float(fw))))
    dy = max(0, min(DESIGN_H - 1, round(float(y_px) * DESIGN_H / float(fh))))
    return dx, dy


def match_template_height_scaled(
    frame: np.ndarray,
    tpl_gray: np.ndarray | None,
    *,
    ref_h: int = 1080,
    threshold: float = 0.78,
    roi_px: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, float] | None:
    """按 Unity 高度等比缩放（``scale = full_h / ref_h``）匹配灰度模板，返回全图 ``1280×720`` 设计坐标中心与置信度。"""
    if (
        not isinstance(frame, np.ndarray)
        or frame.size == 0
        or not isinstance(tpl_gray, np.ndarray)
        or tpl_gray.size == 0
    ):
        return None
    full_h, full_w = frame.shape[:2]
    if roi_px is not None:
        rx, ry, rw, rh = roi_px
        x0 = max(0, min(full_w - 1, int(rx)))
        y0 = max(0, min(full_h - 1, int(ry)))
        x1 = max(x0 + 1, min(full_w, int(rx + rw)))
        y1 = max(y0 + 1, min(full_h, int(ry + rh)))
        search = frame[y0:y1, x0:x1]
    else:
        x0, y0 = 0, 0
        search = frame
    if search.size == 0:
        return None

    gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY) if search.ndim == 3 else search
    scale = float(full_h) / float(max(1, int(ref_h)))
    tw = max(4, round(tpl_gray.shape[1] * scale))
    th = max(4, round(tpl_gray.shape[0] * scale))
    if tw > gray.shape[1] or th > gray.shape[0]:
        return None

    if tw == tpl_gray.shape[1] and th == tpl_gray.shape[0]:
        scaled_tpl = tpl_gray
    else:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        scaled_tpl = cv2.resize(tpl_gray, (tw, th), interpolation=interp)

    res = cv2.matchTemplate(gray, scaled_tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    score = float(max_val)
    if not np.isfinite(score) or score < float(threshold):
        return None
    cx_px = x0 + float(max_loc[0]) + tw * 0.5
    cy_px = y0 + float(max_loc[1]) + th * 0.5
    dx, dy = full_px_to_design(cx_px, cy_px, full_w, full_h)
    return dx, dy, score


def read_image_unicode(path: Any, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """跨平台（含 Windows 中文路径）安全读图。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def nav_size(nav: Any, frame: np.ndarray | None = None) -> tuple[int, int]:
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


def design_to_px(pt: tuple[int, int], sw: int, sh: int) -> tuple[int, int]:
    fw = max(1, int(sw))
    fh = max(1, int(sh))
    return (
        max(0, min(fw - 1, round(float(pt[0]) * fw / float(DESIGN_W)))),
        max(0, min(fh - 1, round(float(pt[1]) * fh / float(DESIGN_H)))),
    )


def sleep_cancelable(seconds: float, stop: threading.Event | None = None) -> bool:
    deadline = time.monotonic() + max(0.0, float(seconds))
    while time.monotonic() < deadline:
        if stop is not None and stop.is_set():
            return True
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    return stop is not None and stop.is_set()


def safe_pointer_tap(
    touch: Any,
    design_x: float,
    design_y: float,
    *,
    source_size: tuple[int, int],
    hold_s: float = 0.055,
) -> None:
    if touch is None:
        return
    px, py = design_to_px((round(design_x), round(design_y)), source_size[0], source_size[1])
    if hasattr(touch, "down") and hasattr(touch, "up"):
        touch.down(POINTER_FINGER, px, py)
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
        touch.tap(px, py)


def safe_pointer_drag(
    touch: Any,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    source_size: tuple[int, int],
    duration_s: float = 0.18,
    steps: int = 10,
) -> None:
    if touch is None:
        return
    px1, py1 = design_to_px((round(x1), round(y1)), source_size[0], source_size[1])
    px2, py2 = design_to_px((round(x2), round(y2)), source_size[0], source_size[1])
    if hasattr(touch, "down") and hasattr(touch, "move") and hasattr(touch, "up"):
        touch.down(POINTER_FINGER, px1, py1)
        try:
            if hasattr(touch, "flush"):
                touch.flush()
            n = max(2, int(steps))
            dt = max(0.01, duration_s / n)
            for i in range(1, n + 1):
                t = i / n
                cx = round(px1 + (px2 - px1) * t)
                cy = round(py1 + (py2 - py1) * t)
                touch.move(POINTER_FINGER, cx, cy)
                if hasattr(touch, "flush"):
                    touch.flush()
                time.sleep(dt)
        finally:
            touch.up(POINTER_FINGER)
            if hasattr(touch, "flush"):
                touch.flush()


def safe_release_all(nav: Any) -> None:
    touch = getattr(nav, "touch", None)
    if touch is not None:
        try:
            touch.release_all()
        except Exception:
            pass


def find_ci(items: list[Any], keyword: str, roi: Rect | None = None) -> Any | None:
    target = _compact(keyword).lower()
    if not target:
        return None
    for it in items:
        if roi is not None and not in_roi(it, roi):
            continue
        txt = _compact(getattr(it, "text", "")).lower()
        if target in txt:
            return it
    return None


def find_any_ci(items: list[Any], words: tuple[str, ...], roi: Rect | None = None) -> Any | None:
    for kw in words:
        hit = find_ci(items, kw, roi=roi)
        if hit is not None:
            return hit
    return None


def _has_modal_confirm_cue(items: list[Any]) -> bool:
    for it in items:
        txt = _compact(getattr(it, "text", "")).lower()
        if txt and any(cue in txt for cue in MODAL_CONFIRM_CUES):
            return True
    return False


def _has_modal_action_button(items: list[Any]) -> bool:
    for it in items:
        txt = _compact(getattr(it, "text", "")).lower()
        if txt and len(txt) <= 6 and txt in MODAL_ACTION_BUTTONS:
            return True
    return False


def is_loading_or_tips_screen(items: list[Any]) -> bool:
    if not items:
        return False
    has_hard_diamond = any(
        any(w.lower() in _compact(getattr(it, "text", "")).lower() for w in HARD_DIAMOND_WORDS)
        for it in items
    )
    has_confirm_btn = _has_modal_action_button(items)
    if has_hard_diamond and has_confirm_btn:
        return False
    for it in items:
        txt = _compact(getattr(it, "text", "")).lower()
        if not txt:
            continue
        if txt in ("ok", "ok!", "ok！", "挑战") or any(tok in txt for tok in INTERACTIVE_UI_CUES):
            return False
    if any(
        any(kw in _compact(getattr(it, "text", "")).lower() for kw in EXPLICIT_LOADING_WORDS)
        for it in items
    ):
        return True
    if (
        any(
            any(kw in _compact(getattr(it, "text", "")).lower() for kw in LOADING_TIPS_WORDS)
            for it in items
        )
        and not has_confirm_btn
    ):
        return True
    return False


def find_danger_match(items: list[Any], roi: Rect | None = None) -> tuple[str, str] | None:
    if not items:
        return None
    if roi is None and is_loading_or_tips_screen(items):
        return None

    for it in items:
        if roi is not None and not in_roi(it, roi):
            continue
        raw = str(getattr(it, "text", "") or "").strip()
        txt = _compact(raw).lower()
        if not txt:
            continue
        for w in HARD_DIAMOND_WORDS:
            if w.lower() in txt:
                return (w, raw)

    has_modal_cue = _has_modal_confirm_cue(items)
    for it in items:
        if roi is not None and not in_roi(it, roi):
            continue
        raw = str(getattr(it, "text", "") or "").strip()
        txt = _compact(raw).lower()
        if not txt:
            continue
        for w in SOFT_PURCHASE_WORDS:
            wl = w.lower()
            if wl not in txt:
                continue
            if wl == "商店":
                if in_roi(it, MODAL_ROI_16) and has_modal_cue:
                    return (w, raw)
                continue
            if txt in PASSIVE_SHOP_MENU_LABELS:
                continue
            if has_modal_cue or len(txt) >= 4:
                return (w, raw)
    return None


def has_danger_prompt(items: list[Any], roi: Rect | None = None) -> bool:
    return find_danger_match(items, roi=roi) is not None


def cancel_danger_prompt(nav: Any, items: list[Any], tag: str) -> None:
    match = find_danger_match(items)
    if match is not None:
        logger.warning("%s：检测到钻石/付费提示（命中=%r，原文=%r），严守 0 钻石红线并安全取消", tag, match[0], match[1])
    else:
        logger.warning("%s：检测到钻石/付费提示，严守 0 钻石红线并安全取消", tag)
    cancel_it = None
    for kw in CANCEL_BUTTON_WORDS:
        cancel_it = find(items, kw)
        if cancel_it is not None:
            break
    sw, sh = nav_size(nav)
    pt = center(cancel_it) if cancel_it is not None else wide_point(BTN_TOP_CLOSE, sw, sh, anchor="right")
    try:
        nav.tap(pt, f"{tag}·安全取消付费提示")
    except Exception:
        pass
