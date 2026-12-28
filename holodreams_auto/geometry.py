"""判定带与音游轨道的屏幕几何：谱面/轨道横向单位 → 屏幕像素（基准 1280x720，自动按分辨率缩放）。

《hololive Dreams》下落式音游界面（16:9 基准）：
- 判定线默认位于自顶向下约 79.0% 屏高处（``judge_y``）；
- 轨道在透视下自消失线（``horizon_y``）向判定线呈扇形展开；
- 横向既支持连续的 0~24 谱面单位（``x_at``），也支持离散的 N 轨道中心与边界计算（``lane_x`` / ``lane_bounds``）。
可在实机上使用 ``holodreams-auto screenshot --overlay`` 或 ``python tools/ui_inspector.py`` 核对并在 ``config.yaml`` 中覆盖。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

LANE_UNITS = 24
SUBLANES = 12
ASPECT_16_9 = 16.0 / 9.0
WIDE_ASPECT_THRESHOLD = ASPECT_16_9 + 0.025


def is_wide_aspect(width: int, height: int) -> bool:
    """判断画面是否为宽屏全面屏比例（width / height > 16/9 + 0.025，如 19.5:9 / 20:9 / 21:9）。"""
    return height > 0 and (width / height) > WIDE_ASPECT_THRESHOLD


@dataclass(frozen=True)
class Span:
    """横向覆盖区间，单位 0..24。"""

    left: float
    right: float

    @property
    def center(self) -> float:
        return (self.left + self.right) / 2

    @property
    def width(self) -> float:
        return self.right - self.left

    @classmethod
    def from_lane(cls, lane: int, width_lanes: int = 1) -> "Span":
        """由 0..5 的轨道编号构造区间（每轨 4 单位）。"""
        l0 = max(0, min(5, lane)) * 4.0
        l1 = min(24.0, l0 + max(1, width_lanes) * 4.0)
        return cls(l0, l1)

    @classmethod
    def from_sublane(cls, sublane: float, width_sublanes: float = 1.0) -> "Span":
        """由 0..11 的 12 小格编号（支持小数）构造区间（每小格 2 单位）。"""
        step = LANE_UNITS / SUBLANES
        l0 = max(0.0, min(float(SUBLANES), float(sublane))) * step
        l1 = max(l0, min(float(LANE_UNITS), (float(sublane) + max(0.0, float(width_sublanes))) * step))
        return cls(l0, l1)


@dataclass(frozen=True)
class GeometryParams:
    judge_y: float = 0.8056  # 判定线高度 / 屏高（自顶向下，1280x720 实测 y=580）
    lane_left: float = 0.0949  # 判定线处最左轨左沿 / 屏宽（1280x720 实测 x=121.5）
    lane_right: float = 0.9043  # 判定线处最右轨右沿 / 屏宽（1280x720 实测 x=1157.5）
    horizon_y: float = -0.0514  # 轨道透视消失线高度 / 屏高（1280x720 实测 y=-37）
    motion_horizon_y: float | None = None  # 音符运动消失线；None 表示与 horizon_y 相同
    touch_y_offset: float = 0.0  # 触控点相对判定线的纵向偏移 / 屏高（正值向下）
    lanes: int = 6  # 默认轨道数（6 轨，可在配置中改为 4/5/6/7）


class Geometry:
    def __init__(self, width: int, height: int, params: GeometryParams | None = None):
        self.width = width
        self.height = height
        self.params = params or GeometryParams()
        p = self.params
        self.judge_y = p.judge_y * height
        self.touch_y = (p.judge_y + p.touch_y_offset) * height
        self.horizon_y = p.horizon_y * height
        mh = p.horizon_y if p.motion_horizon_y is None else p.motion_horizon_y
        self.motion_horizon_y = mh * height

        if is_wide_aspect(width, height):
            self.is_wide = True
            self.ref_width = height * ASPECT_16_9
            self.pad_x = (width - self.ref_width) * 0.5
        else:
            self.is_wide = False
            self.ref_width = float(width)
            self.pad_x = 0.0

        self._left = self.pad_x + p.lane_left * self.ref_width
        self._total_w = (p.lane_right - p.lane_left) * self.ref_width
        self._unit = self._total_w / LANE_UNITS
        self.center_x = self.pad_x + (p.lane_left + p.lane_right) / 2 * self.ref_width
        self.lanes = max(1, int(p.lanes))

    def _scale(self, y: float) -> float:
        """高度 y 处的横向透视缩放（判定线处为 1，越往上越窄）。"""
        denom = self.judge_y - self.horizon_y
        if abs(denom) < 1e-6:
            return 1.0
        return (y - self.horizon_y) / denom

    def x_at(self, unit: float, y: float | None = None) -> float:
        """横向单位 ``unit``（0~24，可为小数）在高度 y 处的屏幕 x。"""
        x = self._left + unit * self._unit
        if y is None:
            return x
        return self.center_x + (x - self.center_x) * self._scale(y)

    def x_at_sublane(self, sublane_pos: float, y: float | None = None) -> float:
        """12 小格连续横坐标 ``sublane_pos``（0.0~12.0，如 ``lane + 0.5 * width``）在高度 y 处的屏幕 x。"""
        return self.x_at(float(sublane_pos) * (LANE_UNITS / SUBLANES), y)

    def sublane_x(self, sublane: float, width_sublanes: float = 1.0, y: float | None = None) -> float:
        """第 ``sublane``（0..11，宽 ``width_sublanes`` 小格）的中心在高度 y 处的屏幕 x。"""
        return self.x_at_sublane(float(sublane) + 0.5 * float(width_sublanes), y)

    def sublane_bounds(
        self,
        sublane: float,
        width_sublanes: float = 1.0,
        y: float | None = None,
        shrink: float = 0.0,
    ) -> tuple[int, int]:
        """第 ``sublane``（宽 ``width_sublanes`` 小格）在高度 y 处的像素范围 [x0, x1)。"""
        span = Span.from_sublane(sublane, width_sublanes)
        return self.row_range(span, self.judge_y if y is None else y, shrink=shrink)

    def lane_x(self, lane_index: int, lanes: int | None = None, y: float | None = None) -> float:
        """第 ``lane_index``（0 .. lanes-1）条轨道的中心在高度 y 处的屏幕 x。"""
        n = lanes or self.lanes
        unit = (lane_index + 0.5) * (LANE_UNITS / n)
        return self.x_at(unit, y)

    def lane_bounds(self, lane_index: int, lanes: int | None = None, y: float | None = None, shrink: float = 0.15) -> tuple[int, int]:
        """第 ``lane_index`` 条轨道在高度 y 处的像素范围 [x0, x1)。"""
        n = lanes or self.lanes
        step = LANE_UNITS / n
        span = Span(lane_index * step, (lane_index + 1) * step)
        return self.row_range(span, self.judge_y if y is None else y, shrink=shrink)

    def row_range(self, span: Span, y: float, shrink: float = 0.0) -> tuple[int, int]:
        """区间在高度 y 处覆盖的像素列范围 [x0, x1)；shrink 为两侧各收缩的比例。"""
        pad = span.width * shrink
        x0 = self.x_at(span.left + pad, y)
        x1 = self.x_at(span.right - pad, y)
        return int(round(x0)), max(int(round(x1)), int(round(x0)) + 1)

    def note_y(self, dt_s: float, tau_s: float) -> float:
        """距到达判定线还有 ``dt_s`` 秒的音符所在高度。"""
        return self.motion_horizon_y + (self.judge_y - self.motion_horizon_y) * math.exp(-dt_s / tau_s)

    @property
    def unit_px(self) -> float:
        """判定线处一个单位的像素宽度。"""
        return self._unit
