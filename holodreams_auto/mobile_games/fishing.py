"""自动钓鱼移动端纯 Python 1:1 真移植（零桌面依赖 / 支持 16:9 & 20:9 右锚复检）。

对照只读源：
- ``third_party/fishing/bot_vision.py``（竖直金色轨道 / 黄色玩家条 / 青蓝鱼 / 粉红 TAP 章 / 结算卡 / 奖励条 / 关闭 X / 底部钮）
- ``third_party/fishing/asset_vision.py``（``tap_letters.png`` 模板兜底）
- ``third_party/fishing/bot_control.py``（``ReelTracker`` / ``ReelControl`` / ``HoldRecovery`` / ``BiteGuard`` / ``CatchLedger`` / ``Navigation``）
- ``third_party/fishing/auto_fishing.py``（主闭环与触点安全释放）
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..geometry import is_wide_aspect
from ..minigames import _FISHING_READY_TOKENS, _enter_minigame_from_park, _navigate_via_map
from ..nav.navigator import GameNavigator
from ..nav.screens import Screen, _compact, classify, loading
from .viewport import (
    DESIGN_H,
    DESIGN_W,
    POINTER_FINGER,
    cancel_danger_prompt,
    crop_center_16_9,
    crop_right_16_9,
    design_to_px,
    full_px_to_design,
    has_danger_prompt,
    nav_size,
    read_image_unicode,
    safe_release_all,
    slice_px_to_design,
)

logger = logging.getLogger(__name__)

ASSET_DIR = Path(__file__).resolve().parent.parent / "assets" / "fishing"
TAP_TEMPLATE_PATH = ASSET_DIR / "tap_letters.png"


@dataclass
class Detection:
    tap: bool = False
    tap_pixels: int = 0
    player_center: tuple[float, float] | None = None
    player_box: tuple[int, int, int, int] | None = None
    fish_center: tuple[float, float] | None = None
    fish_box: tuple[int, int, int, int] | None = None
    track_present: bool = False
    track_box: tuple[int, int, int, int] | None = None
    action_button: tuple[float, float] | None = None
    scene: str = "unknown"
    confidence: float = 0.0
    catch_result: bool = False

    @property
    def minigame(self) -> bool:
        return self.track_present and self.player_center is not None and self.fish_center is not None


def components(mask: np.ndarray, offset: tuple[int, int] = (0, 0)) -> list[dict[str, Any]]:
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    return [
        dict(
            x=int(s[0] + offset[0]),
            y=int(s[1] + offset[1]),
            w=int(s[2]),
            h=int(s[3]),
            area=int(s[4]),
            cx=float(c[0] + offset[0]),
            cy=float(c[1] + offset[1]),
        )
        for s, c in zip(stats[1:], centers[1:])
    ]


def box(c: dict[str, Any]) -> tuple[int, int, int, int]:
    return c["x"], c["y"], c["w"], c["h"]


@lru_cache(maxsize=1)
def tap_templates() -> np.ndarray | tuple[()]:
    if not TAP_TEMPLATE_PATH.is_file():
        return ()
    template = read_image_unicode(TAP_TEMPLATE_PATH, cv2.IMREAD_GRAYSCALE)
    return template if template is not None else ()


def tap_art_prompt(hsv: np.ndarray, w: int, h: int) -> tuple[bool, float]:
    """1:1 复刻 ``third_party/fishing/asset_vision.py:tap_art_prompt``（TAP 模板 + 蓝边 + 下方感叹号）。"""
    template = tap_templates()
    if not isinstance(template, np.ndarray):
        return False, 0.0
    x0, x1, y0, y1 = int(0.34 * w), int(0.66 * w), int(0.28 * h), int(0.68 * h)
    roi = hsv[y0:y1, x0:x1]
    white = cv2.inRange(roi, np.array((0, 0, 175)), np.array((179, 85, 255)))
    yellow = cv2.inRange(roi, np.array((20, 35, 150)), np.array((40, 255, 255)))
    letters = cv2.bitwise_or(white, yellow)
    if cv2.countNonZero(letters) < 0.001 * w * h:
        return False, 0.0
    best: tuple[float, tuple[int, int, int, int] | None] = (0.0, None)
    for fraction in (0.13, 0.15, 0.17, 0.19, 0.21, 0.23, 0.25, 0.27, 0.29):
        tw = max(8, round(fraction * w))
        th = max(4, round(tw * template.shape[0] / template.shape[1]))
        if tw > letters.shape[1] or th > letters.shape[0]:
            continue
        resized = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
        scores = cv2.matchTemplate(letters, resized, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(scores)
        if np.isfinite(score) and score > best[0]:
            best = (float(score), (location[0] + x0, location[1] + y0, tw, th))
    score, position = best
    if score < 0.72 or position is None:
        return False, score
    tx, ty, tw, th = position
    border = hsv[
        max(0, ty - round(0.25 * th)) : min(h, ty + round(1.25 * th)),
        max(0, tx - round(0.06 * tw)) : min(w, tx + round(1.06 * tw)),
    ]
    blue = cv2.inRange(border, np.array((105, 80, 80)), np.array((132, 255, 255)))
    if cv2.countNonZero(blue) < 0.10 * tw * th:
        return False, score
    bx0, bx1 = max(0, round(tx + 0.32 * tw)), min(w, round(tx + 0.65 * tw))
    by0, by1 = min(h, ty + th), min(h, round(ty + 4 * th))
    badge = hsv[by0:by1, bx0:bx1]
    marks = components(cv2.inRange(badge, np.array((0, 0, 175)), np.array((179, 85, 255))))
    stems = [m for m in marks if 0.24 * th < m["h"] < 0.9 * th and 0.07 * th < m["w"] < 0.40 * th]
    dots = [m for m in marks if 0.08 * th < m["h"] < 0.40 * th and 0.08 * th < m["w"] < 0.40 * th]
    confirmed = any(
        0.20 * th < dot["cy"] - stem["cy"] < 1.1 * th and abs(dot["cx"] - stem["cx"]) < 0.18 * th
        for stem in stems
        for dot in dots
    )
    return confirmed, score


def close_buttons(cyan: np.ndarray, w: int, h: int, minimum_circularity: float = 0.68) -> list[tuple[float, float]]:
    contours, _ = cv2.findContours(cyan, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    found: list[tuple[float, float]] = []
    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        if not (0.55 * w < x < 0.99 * w and 0.015 * h < y < 0.55 * h and 0.022 * w < cw < 0.065 * w and 0.035 * h < ch < 0.12 * h and 0.8 < cw / ch < 1.25):
            continue
        perimeter = cv2.arcLength(contour, True)
        if 4 * np.pi * cv2.contourArea(contour) / max(perimeter**2, 1) < minimum_circularity:
            continue
        patch = cyan[y : y + ch, x : x + cw]
        inner_patch = patch[int(ch * 0.22) : int(ch * 0.78), int(cw * 0.22) : int(cw * 0.78)]
        marks = [
            c
            for c in components(inner_patch)
            if c["w"] > 0.24 * cw
            and c["h"] > 0.24 * ch
            and abs(c["cx"] - inner_patch.shape[1] / 2) < 0.12 * cw
            and abs(c["cy"] - inner_patch.shape[0] / 2) < 0.12 * ch
        ]
        if not marks:
            continue
        mark = max(marks, key=lambda c: c["area"])
        mx, my, mw, mh = box(mark)
        if not 0.75 < mw / mh < 1.3 or mark["area"] / (mw * mh) >= 0.90:
            continue
        yy, xx = np.indices((21, 21))
        diagonal = (abs(xx - yy) < 3) | (abs(xx + yy - 20) < 3)
        diagonal_a, diagonal_b = abs(xx - yy) < 3, abs(xx + yy - 20) < 3
        checks = (inner_patch, inner_patch[my : my + mh, mx : mx + mw])
        if any(
            min((inner := cv2.resize(candidate, (21, 21)) > 128)[diagonal_a].mean(), inner[diagonal_b].mean()) > 0.45
            and inner[diagonal].mean() > 0.60
            and inner[~diagonal].mean() < 0.58
            for candidate in checks
        ):
            found.append((x + cw / 2, y + ch / 2))
    return found


def bottom_action_button(cyan: np.ndarray, white: np.ndarray, w: int, h: int) -> tuple[float, float] | None:
    bx0, by0 = int(0.55 * w), int(0.82 * h)
    mask = cyan[by0 : int(0.985 * h), bx0 : int(0.98 * w)]
    buttons = [
        c
        for c in components(mask, (bx0, by0))
        if 0.10 * w < c["w"] < 0.32 * w
        and 0.038 * h < c["h"] < 0.135 * h
        and 2.4 < c["w"] / c["h"] < 6.5
        and c["area"] / (c["w"] * c["h"]) > 0.45
        and c["cx"] > 0.68 * w
    ]
    for button in sorted(buttons, key=lambda c: c["cx"], reverse=True):
        x, y, bw, bh = button["x"], button["y"], button["w"], button["h"]
        pad, edge = max(3, round(0.18 * bh)), max(1, round(0.06 * bh))
        left, right = x + round(0.18 * bw), x + round(0.82 * bw)
        top, bottom = y + round(0.30 * bh), y + round(0.70 * bh)
        borders = (
            white[max(0, y - pad) : y + edge, left:right],
            white[y + bh - edge : min(h, y + bh + pad), left:right],
            white[top:bottom, max(0, x - pad) : x + edge],
            white[top:bottom, x + bw - edge : min(w, x + bw + pad)],
        )
        if any(p.size == 0 for p in borders):
            continue
        coverage = [(p > 0).mean(axis=1 if i < 2 else 0).max() for i, p in enumerate(borders)]
        if min(coverage) < 0.65:
            continue
        inside = white[y + round(0.15 * bh) : y + round(0.85 * bh), left:right]
        glyphs = [c for c in components(inside) if c["h"] > 0.20 * bh and c["area"] > 0.004 * bw * bh]
        if len(glyphs) < 2 or not (0.02 < (inside > 0).mean() < 0.55):
            continue
        return x + bw / 2, y + bh / 2
    return None


def reward_strip(hsv: np.ndarray, w: int, h: int) -> bool:
    roi = hsv[int(0.23 * h) : int(0.75 * h)]
    reference = np.median(
        np.concatenate((roi[:, : max(1, int(0.08 * w))], roi[:, int(0.92 * w) :]), axis=1),
        axis=1,
    )
    diff = abs(roi.astype(np.float32) - reference[:, None, :])
    hue_diff = np.minimum(diff[:, :, 0], 180 - diff[:, :, 0])
    same = (hue_diff < 8) & (diff[:, :, 1] < 35) & (diff[:, :, 2] < 35)
    outer = np.median(
        np.concatenate(
            (hsv[: max(1, int(0.08 * h)), : max(1, int(0.08 * w))], hsv[int(0.92 * h) :, : max(1, int(0.08 * w))]),
            axis=0,
        ),
        axis=(0, 1),
    )
    neutral = (reference[:, 1] <= 25) & (reference[:, 2] < 190) & (abs(reference[:, 2] - outer[2]) > 30)
    rows = (same.mean(axis=1) > 0.84) & ((reference[:, 1] > 25) | neutral) & (reference[:, 2] > 55)
    runs = np.split(np.flatnonzero(rows), np.flatnonzero(np.diff(np.flatnonzero(rows)) > 1) + 1)
    return any(len(run) > 0.15 * h for run in runs)


def catch_result_card(hsv: np.ndarray, cream: np.ndarray, w: int, h: int) -> bool:
    _ = cream
    paper_mask = cv2.inRange(hsv, np.array((0, 0, 200)), np.array((180, 65, 255)))
    paper = (paper_mask[int(0.16 * h) : int(0.82 * h), int(0.56 * w) : int(0.94 * w)] > 0).mean()
    if paper < 0.48:
        return False
    x0, x1, y0, y1 = int(0.51 * w), int(0.73 * w), int(0.015 * h), int(0.16 * h)
    header = hsv[y0:y1, x0:x1]
    yellow = cv2.inRange(header, np.array((18, 45, 160)), np.array((42, 255, 255)))
    blue = cv2.inRange(header, np.array((105, 100, 140)), np.array((132, 255, 255)))
    letters = [
        c
        for c in components(yellow)
        if 0.008 * w < c["w"] < 0.075 * w and 0.016 * h < c["h"] < 0.15 * h and c["area"] > 0.00015 * w * h
    ]
    if len(letters) < 3 or cv2.countNonZero(blue) < 0.0008 * w * h:
        return False
    med_cy = np.median([m["cy"] for m in letters])
    aligned = [c for c in letters if abs(c["cy"] - med_cy) < 0.025 * h]
    if len(aligned) < 3:
        return False
    left = min(c["x"] for c in aligned)
    right = max(c["x"] + c["w"] for c in aligned)
    return 0.085 * w < right - left < 0.21 * w


def bite_prompt(hsv: np.ndarray, w: int, h: int) -> tuple[bool, int]:
    """1:1 复刻 ``bot_vision.py:bite_prompt``（粉红圆章 + 白色 `!` + 蓝边黄字 `TAP`）。"""
    x0, x1, y0, y1 = int(0.40 * w), int(0.60 * w), int(0.55 * h), int(0.88 * h)
    pink = cv2.inRange(hsv[y0:y1, x0:x1], np.array((140, 100, 150)), np.array((170, 255, 255)))
    badges = [
        c
        for c in components(pink, (x0, y0))
        if 0.025 * w < c["w"] < 0.085 * w
        and 0.045 * h < c["h"] < 0.16 * h
        and 0.75 < c["w"] / c["h"] < 1.3
        and c["area"] / (c["w"] * c["h"]) > 0.55
    ]
    for c in badges:
        bx, by, bw, bh = c["x"], c["y"], c["w"], c["h"]
        inner = hsv[by + int(0.12 * bh) : by + int(0.88 * bh), bx + int(0.25 * bw) : bx + int(0.75 * bw)]
        white = cv2.inRange(inner, np.array((0, 0, 210)), np.array((180, 65, 255)))
        marks = components(white)
        stems = [m for m in marks if 0.20 * bh < m["h"] < 0.60 * bh and 0.07 * bw < m["w"] < 0.30 * bw]
        dots = [m for m in marks if 0.08 * bh < m["h"] < 0.30 * bh and 0.08 * bw < m["w"] < 0.30 * bw]
        if not any(dot["cy"] > stem["cy"] and abs(dot["cx"] - stem["cx"]) < 0.10 * bw for stem in stems for dot in dots):
            continue
        tx0, tx1 = max(0, round(c["cx"] - 0.13 * w)), min(w, round(c["cx"] + 0.13 * w))
        ty0, ty1 = max(0, round(by - 2.8 * bh)), max(0, round(by - 0.25 * bh))
        text = hsv[ty0:ty1, tx0:tx1]
        if text.size == 0:
            continue
        yellow = cv2.inRange(text, np.array((20, 35, 195)), np.array((38, 255, 255)))
        blue = cv2.inRange(text, np.array((108, 130, 160)), np.array((127, 255, 255)))
        outlines, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        enclosed = np.zeros_like(blue)
        cv2.drawContours(enclosed, outlines, -1, 255, cv2.FILLED)
        light = cv2.inRange(text, np.array((0, 0, 210)), np.array((180, 65, 255)))
        letter_mask = cv2.bitwise_and(cv2.bitwise_or(yellow, light), enclosed)
        if cv2.countNonZero(blue) <= 0.12 * bw * bh:
            continue
        for mask in (yellow, letter_mask):
            letters = [
                m
                for m in components(mask)
                if 0.06 * bw < m["w"] < 1.2 * bw and 0.20 * bh < m["h"] < 1.15 * bh and m["area"] > 0.015 * bw * bh
            ]
            for line in letters:
                aligned = [m for m in letters if abs(m["cy"] - line["cy"]) < 0.025 * h]
                if len(aligned) < 3:
                    continue
                left = min(m["x"] for m in aligned)
                right = max(m["x"] + m["w"] for m in aligned)
                if 1.4 * bw < right - left < 3.2 * bw and abs((left + right) / 2 + tx0 - c["cx"]) < 0.50 * bw:
                    return True, int(cv2.countNonZero(pink))
    return False, int(cv2.countNonZero(pink))


def _analyze_core(frame: np.ndarray) -> Detection:
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    d = Detection()

    # 1. 右侧金色外框竖直收竿轨道（真实游戏核心）
    x0, x1, y0, y1 = int(0.60 * w), int(0.79 * w), int(0.02 * h), int(0.94 * h)
    roi = hsv[y0:y1, x0:x1]
    gold = cv2.inRange(roi, np.array((10, 70, 60)), np.array((24, 255, 255)))
    gold = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    tracks = [c for c in components(gold, (x0, y0)) if c["h"] > 0.55 * h and 0.035 * w < c["w"] < 0.14 * w and c["area"] > 0.005 * w * h]
    if tracks:
        track = max(tracks, key=lambda c: c["h"])
        d.track_present, d.track_box, d.scene = True, box(track), "reel"
        tx, ty, tw, th = d.track_box
        lx, rx = round(tx + 0.14 * tw), round(tx + 0.55 * tw)
        lane = hsv[ty : ty + th, lx:rx]
        yellow = cv2.inRange(lane, np.array((20, 20, 175)), np.array((37, 255, 255)))
        rows = np.flatnonzero((yellow > 0).mean(axis=1) > 0.18)
        if rows.size:
            groups = np.split(rows, np.flatnonzero(np.diff(rows) > 0.075 * h) + 1)
            valid = [g for g in groups if 0.022 * h < g[-1] - g[0] + 1 < 0.31 * h and len(g) > 0.008 * h]
            if valid:
                group = max(valid, key=len)
                top, bottom = int(group[0]), int(group[-1]) + 1
                d.player_box = (lx, ty + top, rx - lx, bottom - top)
                d.player_center = ((lx + rx) / 2, ty + (top + bottom) / 2)
        fx0, fx1 = max(0, tx), min(w, round(tx + 0.68 * tw))
        fishmask = cv2.inRange(hsv[ty : ty + th, fx0:fx1], np.array((84, 150, 165)), np.array((103, 255, 255)))
        fishmask = cv2.morphologyEx(fishmask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        fishes = [
            c
            for c in components(fishmask, (fx0, ty))
            if 0.018 * w < c["w"] < 0.075 * w and 0.018 * h < c["h"] < 0.09 * h and 0.75 < c["w"] / c["h"] < 2.4 and c["area"] > 0.00013 * w * h
        ]
        if not fishes:
            pale = cv2.inRange(hsv[ty : ty + th, fx0:fx1], np.array((84, 65, 165)), np.array((103, 255, 255)))
            pale = cv2.morphologyEx(pale, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            broad_rows = (pale > 0).sum(axis=1) > 0.40 * tw
            pale[~broad_rows] = 0
            fishes = [
                c
                for c in components(pale, (fx0, ty))
                if 0.38 * tw < c["w"] < 0.075 * w and 0.018 * h < c["h"] < 0.09 * h and 0.75 < c["w"] / c["h"] < 2.4 and c["area"] > 0.00013 * w * h
            ]
        if fishes:
            fish = max(fishes, key=lambda c: c["area"])
            d.fish_box = box(fish)
            d.fish_center = (fish["x"] + fish["w"] / 2, fish["y"] + fish["h"] / 2)
        d.confidence = 1.0 if d.minigame else 0.4
        return d

    # 2. 弹窗关闭 X（图鉴 / 物品详情）
    ui_masks = [cv2.inRange(hsv, np.array((lo, 70, 140)), np.array((hi, 255, 255))) for lo, hi in ((84, 135), (0, 20), (21, 44), (45, 83), (136, 179))]
    reward_visible = reward_strip(hsv, w, h)
    get_visible = False
    if reward_visible:
        for brightness in (238, 220, 205):
            get_mask = cv2.inRange(hsv[int(0.04 * h) : int(0.22 * h), int(0.40 * w) : int(0.61 * w)], np.array((0, 0, brightness)), np.array((180, 55, 255)))
            letters = [c for c in components(get_mask) if 0.015 * w < c["w"] < 0.05 * w and 0.04 * h < c["h"] < 0.10 * h and c["area"] > 0.0003 * w * h]
            if len(letters) >= 3 and max(c["cy"] for c in letters) - min(c["cy"] for c in letters) < 0.025 * h:
                get_visible = True
                break

    close_masks = []
    cx, cy = int(0.55 * w), int(0.015 * h)
    for lo, hi in ((79, 140), (0, 25), (16, 49), (40, 88), (131, 179)):
        mask = np.zeros((h, w), np.uint8)
        mask[cy : int(0.55 * h), cx : int(0.99 * w)] = cv2.inRange(hsv[cy : int(0.55 * h), cx : int(0.99 * w)], np.array((lo, 25, 55)), np.array((hi, 255, 255)))
        close_masks.append(mask)
    neutral_close = np.zeros((h, w), np.uint8)
    neutral_close[cy : int(0.55 * h), cx : int(0.99 * w)] = cv2.inRange(hsv[cy : int(0.55 * h), cx : int(0.99 * w)], np.array((0, 0, 35)), np.array((179, 24, 190)))
    closes = [pt for mask in close_masks for pt in close_buttons(mask, w, h)]
    closes.extend(close_buttons(neutral_close, w, h, minimum_circularity=0.50))
    cream = cv2.inRange(hsv, np.array((0, 0, 215)), np.array((180, 65, 255)))
    if closes:
        point = max(closes, key=lambda p: p[0])
        paper_left = (cream[int(0.16 * h) : int(0.84 * h), int(0.06 * w) : int(0.46 * w)] > 0).mean()
        paper_right = (cream[int(0.16 * h) : int(0.84 * h), int(0.56 * w) : int(0.94 * w)] > 0).mean()
        paper_right_header = (cream[int(0.18 * h) : int(0.24 * h), int(0.56 * w) : int(0.94 * w)] > 0).mean()
        if point[0] > 0.91 * w and paper_left > 0.55 and paper_right > 0.55 and paper_right_header > 0.65:
            d.scene, d.action_button, d.confidence = "encyclopedia", point, 0.95
            return d
        if 0.62 * w < point[0] < 0.87 * w and 0.08 * h < point[1] < 0.5 * h:
            paper_mid = (cream[int(0.30 * h) : int(0.76 * h), int(0.28 * w) : int(0.69 * w)] > 0).mean()
            paper_header = (cream[int(0.16 * h) : int(0.26 * h), int(0.28 * w) : int(0.69 * w)] > 0).mean()
            if paper_mid > 0.65 or paper_header > 0.75:
                d.scene, d.action_button, d.confidence = "item_detail", point, 0.95
                return d

    # 3. 底部操作按钮（带四白边与白字）
    button_white = cv2.inRange(hsv, np.array((0, 0, 200)), np.array((180, 65, 255)))
    themed_button = np.zeros((h, w), np.uint8)
    bx, by = int(0.55 * w), int(0.82 * h)
    themed_button[by : int(0.985 * h), bx : int(0.98 * w)] = cv2.inRange(hsv[by : int(0.985 * h), bx : int(0.98 * w)], np.array((0, 25, 55)), np.array((179, 255, 255)))
    pale_edge = cv2.inRange(hsv, np.array((0, 0, 140)), np.array((179, 65, 255)))
    themed_button[pale_edge > 0] = 0
    button = next((pt for mask in ui_masks if (pt := bottom_action_button(mask, button_white, w, h))), None)
    if button is None:
        button = bottom_action_button(themed_button, button_white, w, h)
    if button is None:
        neutral_button = np.zeros((h, w), np.uint8)
        neutral_button[by : int(0.985 * h), bx : int(0.98 * w)] = cv2.inRange(hsv[by : int(0.985 * h), bx : int(0.98 * w)], np.array((0, 0, 35)), np.array((179, 24, 190)))
        button = bottom_action_button(neutral_button, button_white, w, h)

    # 4. 钓获结算卡 + GET 奖励条
    d.catch_result = catch_result_card(hsv, cream, w, h)
    if d.catch_result:
        d.scene = "result_continue"
        d.action_button = button or (0.83 * w, 0.915 * h)
        d.confidence = 0.95 if button else 0.75
        return d
    if reward_visible and get_visible:
        if button:
            d.scene, d.action_button = "reward_continue", button
        else:
            d.scene, d.action_button = "reward", (0.50 * w, 0.87 * h)
        d.confidence = 0.95
        return d
    if button and not reward_visible:
        d.action_button = button
        d.scene = "action"
        d.confidence = 0.9
        return d

    # 5. 咬钩粉红 TAP 章 + 模板兜底
    d.tap, d.tap_pixels = bite_prompt(hsv, w, h)
    if not d.tap:
        d.tap, _ = tap_art_prompt(hsv, w, h)
    if d.tap:
        d.tap, d.scene, d.confidence = True, "tap", 0.95
    elif reward_visible:
        d.scene = "overlay_animation"
    return d


def analyze(frame: np.ndarray) -> Detection:
    """在 16:9 切片或全图执行 1:1 真视觉分析，返回输入帧原始像素坐标。"""
    h, w = frame.shape[:2]
    scale = min(1.0, 900.0 / float(max(1, w)))
    small = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame
    d = _analyze_core(small)
    if scale < 1.0:
        for name in ("player_center", "fish_center", "action_button"):
            value = getattr(d, name)
            if value:
                setattr(d, name, tuple(v / scale for v in value))
        for name in ("player_box", "fish_box", "track_box"):
            value = getattr(d, name)
            if value:
                setattr(d, name, tuple(round(v / scale) for v in value))
        d.tap_pixels = round(d.tap_pixels / (scale**2))
    return d


def _shift_detection(d: Detection, offset_x: int) -> Detection:
    if offset_x == 0:
        return d
    if d.player_center is not None:
        d.player_center = (d.player_center[0] + offset_x, d.player_center[1])
    if d.fish_center is not None:
        d.fish_center = (d.fish_center[0] + offset_x, d.fish_center[1])
    if d.action_button is not None:
        d.action_button = (d.action_button[0] + offset_x, d.action_button[1])
    if d.player_box is not None:
        d.player_box = (d.player_box[0] + offset_x, d.player_box[1], d.player_box[2], d.player_box[3])
    if d.fish_box is not None:
        d.fish_box = (d.fish_box[0] + offset_x, d.fish_box[1], d.fish_box[2], d.fish_box[3])
    if d.track_box is not None:
        d.track_box = (d.track_box[0] + offset_x, d.track_box[1], d.track_box[2], d.track_box[3])
    return d


def analyze_wide(frame: np.ndarray) -> Detection:
    """支持 16:9（数学恒等）与 20:9/21:9 宽屏（居中 16:9 核心检测 + 右锚 16:9 按钮/关闭钮复检）。

    返回坐标为**原始全图 ``frame`` 像素坐标**，点击时再换算为触点或 ``1280×720`` 设计坐标。
    """
    full_h, full_w = frame.shape[:2]
    if not is_wide_aspect(full_w, full_h):
        return analyze(frame)

    center_slice, pad_x, _cw, _ch = crop_center_16_9(frame)
    d = _shift_detection(analyze(center_slice), pad_x)
    if d.track_present or d.tap or d.catch_result:
        if d.catch_result and d.action_button is not None and d.confidence < 0.90:
            # 宽屏结算页右下继续按钮可能右锚，优先尝试右切片精定位
            right_slice, rx_off, _rw, _rh = crop_right_16_9(frame)
            dr = analyze(right_slice)
            if dr.action_button is not None:
                d.action_button = (dr.action_button[0] + rx_off, dr.action_button[1])
                d.confidence = max(d.confidence, dr.confidence)
        return d

    # 若居中切片未见轨道、咬钩与底部按钮，则在右对齐 16:9 切片复检右锚 UI / 轨道 / 咬钩
    if not d.track_present and d.action_button is None:
        right_slice, rx_off, _rw, _rh = crop_right_16_9(frame)
        dr = _shift_detection(analyze(right_slice), rx_off)
        if (
            dr.track_present
            or dr.tap
            or dr.action_button is not None
            or dr.scene in ("action", "encyclopedia", "item_detail", "result_continue", "reward_continue")
        ):
            return dr
    return d


# ---------------------------------------------------------------------------
# 1:1 移植六大控制组件（对照 third_party/fishing/bot_control.py）
# ---------------------------------------------------------------------------


@dataclass
class Tracking:
    player: float
    fish: float
    bar_height: float
    player_velocity: float
    fish_velocity: float
    predicted: bool = False


class ReelTracker:
    def __init__(self) -> None:
        self.last: Tracking | None = None
        self.time: float | None = None
        self.valid_time: float | None = None
        self.rejected: int = 0

    def reset(self) -> None:
        self.last = None
        self.time = None
        self.valid_time = None
        self.rejected = 0

    def update(self, d: Detection, now: float, height: float) -> Tracking | None:
        if not d.track_present:
            self.reset()
            return None
        dt = (now - self.time) if self.time is not None else 0.0
        if dt < 0 or dt > 0.25:
            self.reset()
            dt = 0.0
        if d.minigame and d.player_center is not None and d.fish_center is not None and d.player_box is not None:
            p, f = d.player_center[1], d.fish_center[1]
            bh = float(d.player_box[3])
            vp = vf = 0.0
            if self.last is not None and dt > 0:
                old = self.last
                if bh < old.bar_height * 0.78 and abs(p - f) < old.bar_height:
                    top = float(d.player_box[1])
                    candidates = (top + old.bar_height / 2, top + bh - old.bar_height / 2)
                    predicted = old.player + old.player_velocity * dt
                    p = min(candidates, key=lambda val: abs(val - predicted))
                    bh = old.bar_height
                if abs(p - old.player) > 2.5 * height * dt + 0.025 * height or abs(f - old.fish) > 2.2 * height * dt + 0.025 * height:
                    self.rejected += 1
                    if self.rejected < 3:
                        return self._coast(now, height)
                else:
                    alpha = 1.0 - math.exp(-dt / 0.065)
                    vp = old.player_velocity * (1.0 - alpha) + (p - old.player) / dt * alpha
                    vf = old.fish_velocity * (1.0 - alpha) + (f - old.fish) / dt * alpha
                    vp = max(-2.5 * height, min(2.5 * height, vp))
                    vf = max(-2.2 * height, min(2.2 * height, vf))
                    bh = old.bar_height * 0.85 + bh * 0.15
            self.last = Tracking(p, f, bh, vp, vf)
            self.time = self.valid_time = now
            self.rejected = 0
            return self.last
        return self._coast(now, height)

    def _coast(self, now: float, height: float) -> Tracking | None:
        if self.last is None or self.valid_time is None or self.time is None or (now - self.valid_time) > 0.14:
            return None
        dt = max(0.0, min(0.14, now - self.time))
        old = self.last
        return Tracking(
            max(0.0, min(height, old.player + old.player_velocity * dt)),
            max(0.0, min(height, old.fish + old.fish_velocity * dt)),
            old.bar_height,
            old.player_velocity,
            old.fish_velocity,
            True,
        )


class ReelControl:
    def __init__(self, lead: float = 0.20) -> None:
        self.lead = lead
        self.accumulator = 0.0
        self.duty = 0.5

    def reset(self) -> None:
        self.accumulator = 0.0

    def decide(self, t: Tracking, height: float, latency: float = 0.0) -> tuple[bool, str, float]:
        _ = latency
        fish_lead = min(0.08, self.lead * 0.65)
        error = t.player + t.player_velocity * self.lead - (t.fish + t.fish_velocity * fish_lead)
        band = max(3.0, t.bar_height * 0.22)
        if error > band:
            return True, "hold", error
        if error < -band:
            return False, "release", error
        duty = max(0.18, min(0.82, 0.50 + 0.28 * error / band - 0.12 * t.fish_velocity / max(1.0, height)))
        self.duty = duty
        self.accumulator += duty
        pressed = self.accumulator >= 1.0
        if pressed:
            self.accumulator -= 1.0
        return pressed, "pulse", error


class HoldRecovery:
    def __init__(self) -> None:
        self.since: float | None = None
        self.player: float | None = None

    def reset(self) -> None:
        self.since = None
        self.player = None

    def update(self, t: Tracking | None, mode: str, now: float, height: float) -> bool:
        if t is None or t.predicted or mode != "hold" or (t.player - t.fish) < 0.35 * t.bar_height:
            self.reset()
            return False
        if self.since is None or self.player is None or now < self.since:
            self.since, self.player = now, t.player
            return False
        if t.player < self.player - 0.015 * height:
            self.since, self.player = now, t.player
            return False
        if (now - self.since) >= 0.30:
            self.reset()
            return True
        return False


class BiteGuard:
    def __init__(self) -> None:
        self.since: float | None = None
        self.last: float | None = None
        self.absent: float | None = None
        self.clicked: bool = False

    def update(self, d: Detection, now: float) -> bool:
        if self.last is not None and (now < self.last or (now - self.last) > 0.15):
            self.since = None
        self.last = now
        if not d.tap:
            self.since = None
            if self.absent is None:
                self.absent = now
            if d.track_present or d.action_button or (now - self.absent) > 0.25:
                self.clicked = False
            return False
        self.absent = None
        if self.since is None:
            self.since = now
            return False
        if self.clicked or (now - self.since) < 0.035:
            return False
        self.clicked = True
        return True


class CatchLedger:
    def __init__(self) -> None:
        self.rounds = 0
        self.catches = 0
        self.streak = 0
        self.best_streak = 0
        self.failed = 0
        self.in_round = False
        self.result_seen = False

    def reel_started(self) -> bool:
        failed_previous = self.in_round and not self.result_seen
        if failed_previous:
            self.failed += 1
            self.streak = 0
        self.rounds += 1
        self.in_round = True
        self.result_seen = False
        return failed_previous

    def catch_seen(self) -> bool:
        if not self.in_round or self.result_seen:
            return False
        self.result_seen = True
        self.catches += 1
        self.streak += 1
        if self.streak > self.best_streak:
            self.best_streak = self.streak
        return True


class Navigation:
    def __init__(self) -> None:
        self.key: tuple[str, float, float] | None = None
        self.since = 0.0
        self.last_click = -100.0
        self.attempts = 0
        self.absent_since: float | None = None
        self.confirmed: str | None = None

    def update(self, d: Detection, now: float) -> tuple[float, float] | str | None:
        if not d.action_button:
            if self.absent_since is None:
                self.absent_since = now
            if self.key is not None and (now - self.absent_since) > 0.4:
                if self.attempts:
                    self.confirmed = self.key[0]
                self.key = None
                self.attempts = 0
            return None
        self.absent_since = None
        point = d.action_button
        key = (d.scene, point[0], point[1])
        changed = self.key is None or d.scene != self.key[0] or math.hypot(point[0] - self.key[1], point[1] - self.key[2]) > 20
        if changed:
            if self.key is not None and self.attempts:
                self.confirmed = self.key[0]
            self.key, self.since, self.attempts = key, now, 0
        if (now - self.since) < 0.22 or (now - self.last_click) < 0.85:
            return None
        if self.attempts >= 6:
            return "blocked"
        self.last_click = now
        self.attempts += 1
        return point


def _is_mobile_fishing_ready(frame: np.ndarray, items: list[Any], just_entered: bool = False) -> bool:
    if items and classify(items, frame) is not Screen.UNKNOWN:
        return False
    if items and loading(items):
        return False
    d = analyze_wide(frame) if isinstance(frame, np.ndarray) and frame.size > 0 else Detection()
    if d.track_present or d.tap or d.catch_result:
        return True
    txt = "".join(_compact(getattr(it, "text", "")).lower() for it in items) if items else ""
    if any(bad in txt for bad in ("high&low", "highlow", "押注并开始", "活动", "演出", "扭蛋", "任务", "成就")):
        return False
    if any(tok in txt for tok in _FISHING_READY_TOKENS):
        return True
    return just_entered and d.action_button is not None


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
    """移动端 1:1 自动钓鱼引擎（真实竖直轨道/鱼/玩家条/TAP 章 + 右锚复检 + 0 钻石拦截）。"""
    eff_target_catches = max(0, int(target_catches))
    eff_target_streak = max(0, int(target_streak))
    eff_max_s = max(0.0, float(max_seconds))
    eff_lead = max(0.0, min(0.8, float(lead)))
    frame_period = 1.0 / float(max(10, min(60, int(fps or 30))))

    if auto_nav and not nav.stop.is_set():
        _, init_items = nav.look(still_ok=True)
        if not (isinstance(nav._frame, np.ndarray) and _is_mobile_fishing_ready(nav._frame, init_items, False)):
            logger.info("移动钓鱼：通过地图自动前往冰天雪堡钓场...")
            _navigate_via_map(nav, "fishing", allow_zone_switch=False)
            if nav.stop.is_set():
                return {"catches": 0, "rounds": 0, "streak": 0, "best_streak": 0, "failed": 0, "elapsed_s": 0.0, "stopped": True, "danger_blocked": False}
            entered = _enter_minigame_from_park(nav, "fishing", _is_mobile_fishing_ready)
            if not entered:
                return {"catches": 0, "rounds": 0, "streak": 0, "best_streak": 0, "failed": 0, "elapsed_s": 0.0, "stopped": nav.stop.is_set(), "danger_blocked": False}

    tracker = ReelTracker()
    controller = ReelControl(lead=eff_lead)
    recovery = HoldRecovery()
    bite_guard = BiteGuard()
    ledger = CatchLedger()
    ui_nav = Navigation()

    t_start = time.monotonic()
    danger_blocked = False
    holding = False
    minigame_seen = False
    lost_since: float | None = None
    last_ocr_check = 0.0
    prev_scene = ""

    def _set_hold(want: bool, sw: int, sh: int, pt_px: tuple[int, int] | None = None) -> None:
        nonlocal holding
        touch = getattr(nav, "touch", None)
        if touch is None or want == holding:
            return
        if want:
            px, py = pt_px if pt_px is not None else (sw // 2, sh // 2)
            touch.down(POINTER_FINGER, max(0, min(sw - 1, px)), max(0, min(sh - 1, py)))
            touch.flush()
            holding = True
        else:
            touch.up(POINTER_FINGER)
            touch.flush()
            holding = False

    def _click_px(x_px: float, y_px: float, sw: int, sh: int, label: str) -> None:
        dx, dy = full_px_to_design(x_px, y_px, sw, sh)
        nav.tap((dx, dy), label)

    src = getattr(nav, "source", None)
    try:
        while not nav.stop.is_set():
            loop_started = time.perf_counter()
            now_mono = time.monotonic()
            if eff_max_s > 0.0 and (now_mono - t_start) >= eff_max_s:
                logger.info("移动钓鱼：已达最大时长 %.1fs，自动停止", eff_max_s)
                break

            # 高频抓帧（仅在非拉条期间周期性做 0 钻石 OCR 守卫，保证拉条零卡顿）
            if src is not None and hasattr(src, "grab"):
                cap_s = time.perf_counter()
                frame, _ = src.grab()
                cap_e = time.perf_counter()
                sample_t = (cap_s + cap_e) * 0.5
                nav._frame = frame
            else:
                _, items_fb = nav.look(still_ok=True)
                frame = getattr(nav, "_frame", None)
                sample_t = time.perf_counter()
                if has_danger_prompt(items_fb):
                    cancel_danger_prompt(nav, items_fb, "移动钓鱼")
                    danger_blocked = True
                    break

            if not isinstance(frame, np.ndarray) or frame.size == 0:
                nav.stop.wait(frame_period)
                continue

            fh, fw = frame.shape[:2]
            d = analyze_wide(frame)
            now = time.perf_counter()
            if d.scene != prev_scene:
                logger.info("移动钓鱼·场景切换：%s -> %s", prev_scene or "init", d.scene)
                prev_scene = d.scene

            # 非拉条状态每 1.2s 执行一次 OCR 0 钻石检查
            if not d.track_present and getattr(nav, "ocr", None) is not None and (now_mono - last_ocr_check) >= 1.2:
                last_ocr_check = now_mono
                try:
                    items = nav.ocr.read(frame)
                except Exception:
                    items = []
                if has_danger_prompt(items):
                    _set_hold(False, fw, fh)
                    cancel_danger_prompt(nav, items, "移动钓鱼")
                    danger_blocked = True
                    break

            if d.catch_result and ledger.catch_seen():
                logger.info("移动钓鱼：钓获确认 第 %d 条（连钓 %d）", ledger.catches, ledger.streak)
                if eff_target_streak > 0 and ledger.streak >= eff_target_streak:
                    break
                if eff_target_catches > 0 and ledger.catches >= eff_target_catches:
                    break

            bite = bite_guard.update(d, now)
            tracking = tracker.update(d, sample_t, float(fh))
            if (now - sample_t) > 0.15:
                tracking = None
                tracker.reset()
            action = ui_nav.update(d, now)

            if d.track_present:
                if not minigame_seen:
                    ledger.reel_started()
                    logger.info("移动钓鱼：开始收竿第 %d 轮", ledger.rounds)
                minigame_seen = True
                lost_since = None
                if tracking is not None:
                    pressed, mode, _err = controller.decide(tracking, float(fh))
                    rearm = recovery.update(tracking, mode, now, float(fh))
                    if rearm:
                        _set_hold(False, fw, fh)
                    else:
                        _set_hold(pressed, fw, fh)
                else:
                    _set_hold(False, fw, fh)
                    controller.reset()
                    recovery.reset()
            else:
                _set_hold(False, fw, fh)
                controller.reset()
                recovery.reset()
                if minigame_seen and lost_since is None:
                    lost_since = now
                if once and lost_since is not None and (now - lost_since) > 1.2:
                    logger.info("移动钓鱼：单次模式完成")
                    break
                if action == "blocked":
                    logger.warning("移动钓鱼：按钮 %s 连续重试 6 次未消退，安全停止", d.scene)
                    break
                if isinstance(action, tuple) and not once:
                    _click_px(action[0], action[1], fw, fh, f"移动钓鱼·{d.scene}")
                elif bite:
                    _click_px(fw * 0.5, fh * 0.5, fw, fh, "移动钓鱼·咬钩TAP")
                    minigame_seen = False
                    lost_since = None

            rem = frame_period - (time.perf_counter() - loop_started)
            if rem > 0:
                nav.stop.wait(rem)
    finally:
        if holding:
            try:
                sw, sh = nav_size(nav)
                _set_hold(False, sw, sh)
            except Exception:
                pass
        safe_release_all(nav)

    return {
        "catches": ledger.catches,
        "rounds": ledger.rounds,
        "streak": ledger.streak,
        "best_streak": ledger.best_streak,
        "failed": ledger.failed,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "stopped": bool(nav.stop.is_set()),
        "danger_blocked": danger_blocked,
    }


# ---------------------------------------------------------------------------
# 轻量旧接口兼容层（仅作向后兼容导出）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FishingBarState:
    active: bool
    cursor: float = 0.5
    zone_low: float = 0.35
    zone_high: float = 0.65

    @property
    def zone_center(self) -> float:
        return 0.5 * (self.zone_low + self.zone_high)


def detect_fishing_bar_state(frame: np.ndarray | None) -> FishingBarState:
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return FishingBarState(active=False)
    d = analyze_wide(frame)
    if not d.minigame or d.track_box is None or d.player_center is None or d.fish_center is None:
        return FishingBarState(active=False)
    _, ty, _, th = d.track_box
    th_f = float(max(1, th))
    p_rel = max(0.0, min(1.0, (d.player_center[1] - ty) / th_f))
    f_rel = max(0.0, min(1.0, (d.fish_center[1] - ty) / th_f))
    half_bar = (d.player_box[3] * 0.5 / th_f) if d.player_box else 0.1
    return FishingBarState(active=True, cursor=f_rel, zone_low=max(0.0, p_rel - half_bar), zone_high=min(1.0, p_rel + half_bar))


def decide_fishing_hold(bar: FishingBarState, *, prev_cursor: float | None = None, dt: float = 0.033, lead: float = 0.20) -> bool:
    if not bar.active:
        return False
    _ = prev_cursor, dt, lead
    return bar.cursor < bar.zone_center
