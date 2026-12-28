"""演奏期间确认游戏还停在演奏画面（PlayGuard）。"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..device.base import FrameSource
from ..geometry import is_wide_aspect
from .clock import now

logger = logging.getLogger(__name__)

TEMPLATE_PATH = Path("resource/image/play_pause.png")
PAUSE_POS = (1199, 31)
MARGIN = 8
INNER = 7
WIDE_PAUSE_LEFT_PAD = 120
WIDE_PAUSE_RIGHT_PAD = 12
MATCH_THRESHOLD = 0.85
DESIGN_W, DESIGN_H = 1280, 720
LIFE_BAR = (994, 56, 159, 6)
LIT_LEVEL = 150
LIFE_EMPTY = 0.02
LIFE_LOW = 0.4


class PlayInterrupted(RuntimeError):
    """演奏中途离开了演奏画面，已停止发送触控。"""


class LifeDepleted(RuntimeError):
    """演奏中生命值降到 0，已停止发送触控。"""


def load_template(path: Path = TEMPLATE_PATH) -> np.ndarray | None:
    target = Path(path)
    if target == TEMPLATE_PATH and not target.is_file():
        bundled = Path(__file__).resolve().parent.parent / "assets" / "play_pause.png"
        if bundled.is_file():
            target = bundled
    try:
        data = np.fromfile(target, np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def pause_visible(frame: np.ndarray, template: np.ndarray) -> bool:
    return pause_score(frame, template) >= MATCH_THRESHOLD


def pause_roi_rect(width: int, height: int, template: np.ndarray) -> tuple[int, int, int, int]:
    """返回指定分辨率下暂停键检测矩形 ``(x, y, w, h)``。

    - 16:9 及常规比例：按 ``(width / 1280, height / 720)`` 精确缩放（与历史逻辑恒等）；
    - 宽屏全面屏（``width / height > 16/9 + 0.025``）：按右锚点 + ``scale = height / 720`` 定位，
      并向左加宽模板搜索区以兼容正/反两种横屏挖孔安全区偏移。
    """
    th, tw = template.shape[:2]
    y0, y1 = max(PAUSE_POS[1] - MARGIN, 0), min(PAUSE_POS[1] + th + MARGIN, DESIGN_H)
    if is_wide_aspect(width, height):
        scale = height / DESIGN_H
        d_left = (DESIGN_W - PAUSE_POS[0]) + MARGIN + WIDE_PAUSE_LEFT_PAD
        d_right = max(0, (DESIGN_W - (PAUSE_POS[0] + tw)) - MARGIN - WIDE_PAUSE_RIGHT_PAD)
        rx0 = max(0, round(width - d_left * scale))
        rx1 = min(width, max(rx0 + 1, round(width - d_right * scale)))
        ry0 = max(0, round(y0 * scale))
        ry1 = min(height, max(ry0 + 1, round(y1 * scale)))
        return rx0, ry0, max(1, rx1 - rx0), max(1, ry1 - ry0)

    x0 = max(PAUSE_POS[0] - MARGIN, 0)
    x1 = min(PAUSE_POS[0] + tw + MARGIN, DESIGN_W)
    sx, sy = width / DESIGN_W, height / DESIGN_H
    rx0, ry0 = round(x0 * sx), round(y0 * sy)
    rx1, ry1 = round(x1 * sx), round(y1 * sy)
    return rx0, ry0, max(1, rx1 - rx0), max(1, ry1 - ry0)


def pause_match_roi(roi_bgr: np.ndarray, template: np.ndarray) -> tuple[float, float]:
    """对 ``pause_roi_rect`` 裁剪出的暂停键局部图像做模板匹配，返回 ``(score, x_shift_design)``。

    ``x_shift_design`` 为宽屏反横屏挖孔导致暂停键相对标准右锚点向左偏移的 720p 设计像素量（常规 16:9 恒为 0.0）。
    """
    if roi_bgr is None or roi_bgr.size == 0:
        return 0.0, 0.0
    th, tw = template.shape[:2]
    inner = template[INNER : th - INNER, INNER : tw - INNER]
    x0_std, y0 = max(PAUSE_POS[0] - MARGIN, 0), max(PAUSE_POS[1] - MARGIN, 0)
    x1_std, y1 = min(PAUSE_POS[0] + tw + MARGIN, DESIGN_W), min(PAUSE_POS[1] + th + MARGIN, DESIGN_H)
    std_w = x1_std - x0_std
    design_h = y1 - y0
    rh, rw = roi_bgr.shape[:2]
    if rh <= 0 or rw <= 0:
        return 0.0, 0.0

    roi_aspect = rw / float(rh)
    std_aspect = std_w / float(design_h)
    is_wide_roi = roi_aspect > std_aspect + 0.08
    if is_wide_roi:
        target_h = design_h
        target_w = max(tw, int(round(rw * design_h / float(rh))))
    else:
        target_w, target_h = std_w, design_h

    win = roi_bgr
    if win.shape[1::-1] != (target_w, target_h):
        win = cv2.resize(win, (target_w, target_h), interpolation=cv2.INTER_AREA)
    res = cv2.matchTemplate(win, inner, cv2.TM_CCOEFF_NORMED)
    _, best, _, loc = cv2.minMaxLoc(res)
    if float(inner.mean()) >= 180.0:
        ih, iw = inner.shape[:2]
        matched = win[loc[1] : loc[1] + ih, loc[0] : loc[0] + iw]
        if matched.size and (float(matched.mean()) < 90.0 or float(matched.std()) < 15.0):
            best = min(float(best), float(matched.mean()) / 255.0)

    shift_design = 0.0
    if is_wide_roi and float(best) >= MATCH_THRESHOLD:
        d_right = max(0, (DESIGN_W - (PAUSE_POS[0] + tw)) - MARGIN - WIDE_PAUSE_RIGHT_PAD)
        normal_inner_right_dist = DESIGN_W - (PAUSE_POS[0] + INNER)
        expected_loc_x = target_w - (normal_inner_right_dist - d_right)
        raw_shift = float(expected_loc_x - loc[0])
        if raw_shift >= 4.0:
            shift_design = min(float(WIDE_PAUSE_LEFT_PAD), raw_shift)
    return float(best), shift_design


def pause_score_roi(roi_bgr: np.ndarray, template: np.ndarray) -> float:
    """直接对 ``pause_roi_rect`` 裁剪出的暂停键局部图像打分，与 ``pause_score`` 数值等价。"""
    score, _ = pause_match_roi(roi_bgr, template)
    return score


def pause_visible_roi(roi_bgr: np.ndarray, template: np.ndarray) -> bool:
    return pause_score_roi(roi_bgr, template) >= MATCH_THRESHOLD


def pause_match(frame: np.ndarray, template: np.ndarray) -> tuple[float, float]:
    rx, ry, rw, rh = pause_roi_rect(frame.shape[1], frame.shape[0], template)
    return pause_match_roi(frame[ry : ry + rh, rx : rx + rw], template)


def pause_score(frame: np.ndarray, template: np.ndarray) -> float:
    score, _ = pause_match(frame, template)
    return score


def life_bar_roi_rect(width: int, height: int, *, x_shift_design: float = 0.0) -> tuple[int, int, int, int]:
    """返回指定分辨率下的血条采样矩形 ``(x, y, w, h)``（宽屏下右锚点 + ``scale = height / 720``）。"""
    x, y, w, h = LIFE_BAR
    if is_wide_aspect(width, height):
        scale = height / DESIGN_H
        shift = max(0.0, float(x_shift_design))
        rx0 = max(0, round(width - (DESIGN_W - x + shift) * scale))
        rx1 = min(width, max(rx0 + 1, round(width - (DESIGN_W - (x + w) + shift) * scale)))
        ry0 = max(0, round(y * scale))
        ry1 = min(height, max(ry0 + 1, round((y + h) * scale)))
        return rx0, ry0, max(1, rx1 - rx0), max(1, ry1 - ry0)
    sx, sy = width / DESIGN_W, height / DESIGN_H
    rx0, ry0 = round(x * sx), round(y * sy)
    rx1, ry1 = round((x + w) * sx), round((y + h) * sy)
    return rx0, ry0, max(1, rx1 - rx0), max(1, ry1 - ry0)


def life_fill(frame: np.ndarray, *, x_shift_design: float = 0.0) -> float:
    fh, fw = frame.shape[:2]
    rx, ry, rw, rh = life_bar_roi_rect(fw, fh, x_shift_design=x_shift_design)
    bar = frame[ry : ry + rh, rx : rx + rw]
    if bar.size == 0:
        return 0.0
    return float((bar.mean(axis=0).max(axis=1) > LIT_LEVEL).mean())


@dataclass
class Hidden:
    start: float
    end: float | None
    score: float
    frame: np.ndarray
    held: bool = True


class PlayGuard:
    MAX_HIDDEN = 5

    def __init__(
        self,
        source: FrameSource,
        template: np.ndarray,
        lost_s: float = 2.0,
        interval_s: float = 0.5,
        life_zero_s: float = 0.0,
        abort_s: float = 10.0,
        hold: bool = True,
    ):
        self.source = source
        self.template = template
        self.lost_s = lost_s
        self.abort_s = max(abort_s, lost_s)
        self.interval_s = interval_s
        self.life_zero_s = life_zero_s
        self.use_hold = hold
        self.abort = threading.Event()
        self.hold = threading.Event()
        self.hidden: list[Hidden] = []
        self.false_alarm = False
        self.armed = False
        self.lost = False
        self.life_zero = False
        self.zero_frame: np.ndarray | None = None
        self._done = threading.Event()
        self._thread: threading.Thread | None = None

    def visible(self, frame: np.ndarray) -> bool:
        return pause_visible(frame, self.template)

    def start(self, stop: threading.Event | None = None) -> threading.Event:
        self._thread = threading.Thread(target=self._loop, args=(stop,), name="play-guard", daemon=True)
        self._thread.start()
        return self.abort

    def stop(self) -> None:
        self._done.set()
        if self._thread is not None:
            self._thread.join()

    def _loop(self, stop: threading.Event | None) -> None:
        checking = True
        seen = now()
        first_lost = None
        away = False
        warned = False
        alive = False
        last_lit = 1.0
        empty_at = None
        while not self._done.wait(self.interval_s):
            if stop is not None and stop.is_set():
                self.abort.set()
                return
            if not checking:
                continue
            try:
                frame, _ = self.source.grab()
                score, shift_d = pause_match(frame, self.template)
                ok = score >= MATCH_THRESHOLD
                fill = life_fill(frame, x_shift_design=shift_d) if ok and self.life_zero_s > 0 else None
            except Exception as e:
                logger.warning("演奏画面检查失败，不再检查：%s", e)
                checking = False
                continue
            t = now()
            if ok:
                if away:
                    if self.hidden and self.hidden[-1].end is None:
                        self.hidden[-1].end = t
                    self.false_alarm = True
                    self.hold.clear()
                    away = False
                self.armed = True
                seen, first_lost = t, None
            elif not self.armed:
                if t - seen >= self.abort_s and not warned:
                    warned = True
            else:
                first_lost = first_lost or (score, frame)
                if t - seen >= self.abort_s:
                    self.lost = True
                    self.abort.set()
                    return
                if t - seen >= self.lost_s and not away:
                    away = True
                    held = self.use_hold and not self.false_alarm
                    if len(self.hidden) < self.MAX_HIDDEN:
                        self.hidden.append(Hidden(seen, None, *first_lost, held=held))
                    if held:
                        self.hold.set()
            if fill is not None and fill >= LIFE_EMPTY:
                alive, last_lit = True, fill
            empty = alive and fill is not None and fill < LIFE_EMPTY and last_lit < LIFE_LOW
            empty_at = (empty_at or t) if empty else None
            if empty_at is not None and t - empty_at >= self.life_zero_s:
                self.life_zero = True
                self.zero_frame = frame
                self.abort.set()
                return
