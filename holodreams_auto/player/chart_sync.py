"""看谱打歌视觉自动对拍与滚动锁相环（VisualSync）。

核心原理（定线亚帧插值 + 多点首拍锁定 + 温和 PLL）：
1. 复用 :class:`VisionPlayer` 完整前瞻带（``[y_mid .. y_bot]``）的逐帧 ``_LaneAnalysis`` 检测结果；
2. 追踪每条轨道下落音符的**底沿** ``bar_bot_y``（不受上方绿色长条丝带拖曳、不受顶部截断影响，
   单键与长条起手实测偏差 < 1ms），在固定参考横线 ``y_ref = y_mid + 0.55 * (y_bot - y_mid)`` 处
   对跨线前后两帧做**亚帧线性插值**求精确过线时刻 ``t_cross``；
3. 因为 ``y_ref`` 为全曲恒定高度，从 ``y_ref`` 到判定线 ``judge_y`` 的飞行时间 ``dt_ref`` 在恒定流速下严格为常数，
   彻底消除 3D 透视加速与单帧流速估算漂移带来的系统误差，且比撞线提前约 45ms 触发，
   允许在**第 1 颗音符撞线前**即完成亚毫秒级首拍预锁定；
4. 第 2~3 颗音符到来后做多点中位数确认与误锁自愈；演奏中用孤立无歧义单键做温和 PLL 微调（单次限幅 ``±1.5ms``）。
"""

from __future__ import annotations

import bisect
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .chart import Chart, NUM_PC_KEYS, keys_for_span
from .vision import _LaneAnalysis

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ObservedNote:
    """视觉模块在单条轨道上捕获到的一颗下落音符及其外推到达判定线时刻。"""

    t_arrive: float      # 外推到达 judge_y 的时间戳（与帧时间戳同基准，秒）
    t_cross: float       # 底沿 bar_bot_y 穿过固定参考线 y_ref 的亚帧插值时刻（秒）
    t_detect: float      # 完成该观测的帧时间戳（秒）
    lane: int            # PC 6 轨编号 0..5
    y_bot_obs: float     # 过线时或最接近 y_ref 时的 bar_bot_y
    samples: int         # 参与拟合的帧数
    interpolated: bool   # True 表示由跨 y_ref 两帧亚帧插值得到（最高精度）
    v_local: float       # 本轨迹局部斜率 (px/ms)，<=0 表示单帧
    score: float         # 峰值前景强度
    is_hold: bool = False
    is_flick: bool = False
    is_early: bool = False  # True 表示由负偏移开局高位哨兵线 y_early 产出（仅用于开局提前预锁）


@dataclass(frozen=True)
class SyncMatch:
    """一颗视觉观测音符与谱面起手音符的对拍匹配记录。"""

    t_obs: float
    t_chart: float
    t_pred: float
    lane: int
    err_ms: float        # (t_obs - t_pred) * 1000
    applied_adj_ms: float
    t0_after: float
    chart_kind: str
    phase: str           # "provisional" | "confirm" | "pll" | "eval"


@dataclass
class _LaneTrack:
    active: bool = False
    pts: list[tuple[float, float, float]] = field(default_factory=list)  # (t_frame, bar_bot_y, score)
    last_t: float = -1.0
    last_y: float = -1.0
    last_seen_t: float = -1.0
    static_since: float | None = None
    max_score: float = 0.0
    is_hold: bool = False
    is_flick: bool = False
    emitted: bool = False
    cooldown_until: float = -1.0


@dataclass
class SyncState:
    locked: bool = False
    confirmed: bool = False
    t0: float = 0.0
    lock_t0_initial: float = 0.0
    lock_time_s: float = 0.0
    confirm_time_s: float = 0.0
    v_px_ms: float = 0.0
    dt_ref_ms: float = 0.0
    pll_updates: int = 0
    total_observations: int = 0
    matched_count: int = 0
    false_locks_reset: int = 0
    lost_sync_recoveries: int = 0
    first_lock_lead_ms: float = 0.0


class VisualSync:
    """看谱打歌视觉首拍锁定 + 温和锁相环（PLL）同步器。"""

    def __init__(
        self,
        chart: Chart,
        *,
        judge_y: float,
        y_mid: float,
        y_bot: float,
        init_v_px_ms: float,
        y_ref_frac: float = 0.55,
        bar_half_px_720p: float = 11.5,
        height_px: int = 720,
        max_pll_step_ms: float = 1.5,
        pll_gain: float = 0.22,
        pll_outlier_ms: float = 25.0,
        pll_min_interval_s: float = 0.12,
        lock_tolerance_ms: float = 18.0,
        min_track_score: float = 120.0,
        provisional_lock: bool = True,
        warmup_s: float = 0.20,
        y_early: float | None = None,
        y_early_mid: float | None = None,
        y_early_bot: float | None = None,
        dt_early_s: float | None = None,
        v_early_px_ms: float | None = None,
    ) -> None:
        self.chart = chart
        self.judge_y = float(judge_y)
        self.y_mid = float(y_mid)
        self.y_bot = float(y_bot)
        self.y_ref = self.y_mid + max(0.25, min(0.80, float(y_ref_frac))) * (self.y_bot - self.y_mid)
        self.init_v_px_ms = max(0.2, float(init_v_px_ms))
        self.v_px_ms = self.init_v_px_ms
        # 音符底沿（bar_bot_y）领先音符中心约 bar_half_px，故从 y_ref 到判定线的常数飞行时间为：
        # dt_ref = (judge_y - (y_ref - bar_half_px)) / init_v_px_ms
        y_scale = max(0.25, float(height_px) / 720.0)
        self._y_scale = y_scale
        self._bar_half_px = float(bar_half_px_720p) * y_scale
        self.dt_ref_s = max(0.005, ((self.judge_y - (self.y_ref - self._bar_half_px)) / self.init_v_px_ms) / 1000.0)

        # 负偏移开局高位提前预锁参数（仅当 offset_ms < -15ms 时由 ChartPlayer 启用；默认 None 保持原 PC 行为 100% 不变）
        self.y_early: float | None = float(y_early) if y_early is not None else None
        self._y_early_mid: float | None = float(y_early_mid) if y_early_mid is not None else None
        self._y_early_bot: float | None = float(y_early_bot) if y_early_bot is not None else None
        self.dt_early_s: float | None = max(self.dt_ref_s, float(dt_early_s)) if dt_early_s is not None else None
        self._v_early_px_ms: float = (
            max(0.15, float(v_early_px_ms)) if v_early_px_ms is not None else self.init_v_px_ms
        )
        self._provisional_is_early: bool = False

        self.max_pll_step_s = max(0.0002, float(max_pll_step_ms) / 1000.0)
        self.pll_gain = max(0.02, min(0.6, float(pll_gain)))
        self.pll_outlier_s = max(0.010, float(pll_outlier_ms) / 1000.0)
        self.pll_min_interval_s = max(0.02, float(pll_min_interval_s))
        self.lock_tol_s = max(0.006, float(lock_tolerance_ms) / 1000.0)
        self.min_track_score = float(min_track_score)
        self.provisional_lock = bool(provisional_lock)
        self.warmup_s = max(0.0, float(warmup_s))
        self._armed_at: float | None = None
        self._provisional_is_fallback: bool = False
        self._suppress_provisional: bool = False

        # 预处理谱面起手音符列表（taps + flicks + hold_starts）
        raw_onsets = chart.onset_notes()
        self._onsets: list[tuple[float, tuple[int, ...], str]] = [
            (t_s, keys_for_span(float(l12), float(l12 + w12)), kind)
            for t_s, l12, w12, kind in raw_onsets
        ]

        # 按同拍聚簇前 36 个起手时间簇（覆盖约 12~15s 开局，用于首拍锁定与回退重锁）
        self._early_clusters: list[tuple[float, set[int], str]] = []
        for t_s, ks, kind in self._onsets:
            if self._early_clusters and abs(t_s - self._early_clusters[-1][0]) <= 0.012:
                self._early_clusters[-1][1].update(ks)
            else:
                if len(self._early_clusters) >= 36:
                    break
                self._early_clusters.append((t_s, set(ks), kind))

        # 为每条轨道构建起手与孤立锚点索引（前后 140ms 内无其它起手视为高纯度孤立锚点）
        self._lane_onsets: list[list[tuple[float, str, bool]]] = [[] for _ in range(NUM_PC_KEYS)]
        for t_s, ks, kind in self._onsets:
            for k in ks:
                self._lane_onsets[k].append((t_s, kind, False))
        for k in range(NUM_PC_KEYS):
            lst = self._lane_onsets[k]
            marked: list[tuple[float, str, bool]] = []
            for i, (t_s, kind, _) in enumerate(lst):
                prev_dt = (t_s - lst[i - 1][0]) if i > 0 else 9.9
                next_dt = (lst[i + 1][0] - t_s) if i + 1 < len(lst) else 9.9
                isolated = (prev_dt >= 0.14) and (next_dt >= 0.14)
                marked.append((t_s, kind, isolated))
            self._lane_onsets[k] = marked
        self._lane_onset_times: list[list[float]] = [[x[0] for x in lst] for lst in self._lane_onsets]

        self._has_speed_changes = any(abs(sp.multiplier - 1.0) > 1e-3 for sp in chart.speeds)
        self._min_speed_mul = min((sp.multiplier for sp in chart.speeds if sp.multiplier > 0.05), default=1.0)
        # 预处理所有 #NMS 变速跳变时刻与长条活跃区间（供变速区冻结 PLL 与过滤长条滑行假冲突）
        self._speed_jump_times: list[float] = []
        for idx_sp, sp in enumerate(chart.speeds):
            if idx_sp > 0 and abs(sp.multiplier - chart.speeds[idx_sp - 1].multiplier) > 0.05:
                self._speed_jump_times.append(sp.time_s)
            elif idx_sp == 0 and abs(sp.multiplier - 1.0) > 0.05 and sp.time_s > 0.0:
                self._speed_jump_times.append(sp.time_s)
        self._slide_intervals: list[tuple[float, float]] = [
            (s.start_time_s - 0.05, s.end_time_s + 0.15) for s in chart.slides
        ]

        self._tracks = [_LaneTrack() for _ in range(NUM_PC_KEYS)]
        self._early_tracks = [_LaneTrack() for _ in range(NUM_PC_KEYS)]
        self._early_obs: list[ObservedNote] = []
        self._confirm_t0s: list[float] = []
        self._confirm_cluster_ids: set[int] = set()
        self._confirm_note_times: list[float] = []
        self._pll_err_window: list[float] = []
        self._last_pll_t: float = -1e9
        self._v_samples: list[float] = []
        self._recent_confirmed_obs: list[tuple[ObservedNote, bool]] = []
        self._last_recovery_t: float = -1e9
        self._armed_to_first_obs_s: float | None = None
        self._opening_diag: list[dict[str, Any]] = []

        self.state = SyncState(v_px_ms=self.v_px_ms, dt_ref_ms=round(self.dt_ref_s * 1000.0, 2))
        self.observations: list[ObservedNote] = []
        self.matches: list[SyncMatch] = []

    def reset(self) -> None:
        self.v_px_ms = self.init_v_px_ms
        self._tracks = [_LaneTrack() for _ in range(NUM_PC_KEYS)]
        self._early_tracks = [_LaneTrack() for _ in range(NUM_PC_KEYS)]
        self._early_obs.clear()
        self._confirm_t0s.clear()
        self._confirm_cluster_ids.clear()
        self._confirm_note_times.clear()
        self._pll_err_window.clear()
        self._last_pll_t = -1e9
        self._v_samples.clear()
        self._recent_confirmed_obs.clear()
        self._last_recovery_t = -1e9
        self._armed_at = None
        self._armed_to_first_obs_s = None
        self._opening_diag.clear()
        self._provisional_is_fallback = False
        self._provisional_is_early = False
        self._suppress_provisional = False
        self.state = SyncState(v_px_ms=self.v_px_ms, dt_ref_ms=round(self.dt_ref_s * 1000.0, 2))
        self.observations.clear()
        self.matches.clear()

    def has_active_track(self) -> bool:
        """返回当前是否存在正在追踪中的下落音符轨迹。"""
        return any(tr.active for tr in self._tracks) or any(tr.active for tr in self._early_tracks)

    def _is_in_active_slide(self, chart_t: float, lane: int | None = None) -> bool:
        """判断指定谱面时刻是否落在任意活跃长条区间 [start-50ms, end+150ms] 内。

        - ``lane is None``：保持原时间区间语义；
        - 传入 ``lane`` 时：仅当活跃长条覆盖 ``>= 4`` 个键，或 ``lane`` 落在该长条在
          ``clamp(chart_t, start, end)`` 处覆盖键的 ``±1`` 邻轨范围内时才返回 ``True``，
          避免单轨/中路长条屏蔽边路真实单键冲突。
        """
        for (s0, s1), slide in zip(self._slide_intervals, self.chart.slides):
            if s0 <= chart_t <= s1:
                if lane is None:
                    return True
                t_clamped = max(slide.start_time_s, min(slide.end_time_s, chart_t))
                l12, r12 = slide.span_at_beat(self.chart.time_to_beat(t_clamped))
                ks = keys_for_span(l12, r12)
                if len(ks) >= 4 or any(abs(lane - k) <= 1 for k in ks):
                    return True
        return False

    def _is_in_speed_freeze_zone(self, chart_t: float) -> bool:
        """判断当前时刻是否处于非恒速区（|mul - 1.0| > 0.05）或距任意 #NMS 变速点 ±1.2s 内。"""
        if not self._has_speed_changes:
            return False
        if abs(self._speed_mul_at(chart_t) - 1.0) > 0.05:
            return True
        for jt in self._speed_jump_times:
            if abs(chart_t - jt) <= 1.2:
                return True
        return False

    def mark_armed(self, t_frame: float) -> None:
        """记录检测到暂停 HUD 进入演奏画面的时刻，开启短基线预热期（忽略开场横幅/闪光噪点）。"""
        self._armed_at = float(t_frame)
        for tr in (*self._tracks, *self._early_tracks):
            tr.active = False
            tr.pts.clear()
            tr.emitted = False
            tr.last_seen_t = -1.0
            tr.static_since = None

    def _speed_mul_at(self, chart_t: float) -> float:
        if not self._has_speed_changes:
            return 1.0
        mul = 1.0
        for sp in self.chart.speeds:
            if sp.time_s <= chart_t + 1e-6:
                mul = sp.multiplier
            else:
                break
        return mul

    def _update_velocity(self, v_sample: float) -> None:
        self._v_samples.append(v_sample)
        if len(self._v_samples) > 48:
            self._v_samples.pop(0)
        if len(self._v_samples) >= 4:
            med = float(np.median(self._v_samples))
            self.v_px_ms = 0.80 * self.v_px_ms + 0.20 * med
            self.state.v_px_ms = self.v_px_ms

    def _build_crossing_obs(
        self,
        lane: int,
        tr: _LaneTrack,
        t_detect: float,
        *,
        t_prev: float,
        y_prev: float,
        t_curr: float,
        y_curr: float,
    ) -> ObservedNote | None:
        """由跨过 y_ref 的连续两帧做亚帧线性插值，生成最高精度观测。"""
        if tr.max_score < self.min_track_score:
            return None
        dy = y_curr - y_prev
        dt = t_curr - t_prev
        if dy <= 1.0 or dt <= 1e-5 or dt > 0.040:
            return None
        v_local = dy / (dt * 1000.0)
        # 剔除非物理跳变（如闪光/相邻两颗音符拼帧）；低速变速曲（如六兆年 0.5x 开头）自动放宽速度下限
        min_v_ratio = max(0.15, min(1.0, self._min_speed_mul) * 0.45)
        if not (self.init_v_px_ms * min_v_ratio <= v_local <= self.init_v_px_ms * 2.2):
            return None
        if self.init_v_px_ms * 0.65 <= v_local <= self.init_v_px_ms * 1.45 and dy >= 6.0:
            # 已确认锁定且处于 #NMS 骤停/变速特效区时冻结速度自校准，防止特效拉歪 v_px_ms
            freeze_v = self.state.confirmed and self._is_in_speed_freeze_zone(
                t_prev + max(0.0, min(1.0, (self.y_ref - y_prev) / dy)) * dt + self.dt_ref_s - self.state.t0
            )
            if not freeze_v:
                self._update_velocity(v_local)
        frac = max(0.0, min(1.0, (self.y_ref - y_prev) / dy))
        t_cross = t_prev + frac * dt
        return ObservedNote(
            t_arrive=t_cross + self.dt_ref_s,
            t_cross=t_cross,
            t_detect=t_detect,
            lane=lane,
            y_bot_obs=self.y_ref,
            samples=len(tr.pts),
            interpolated=True,
            v_local=v_local,
            score=tr.max_score,
            is_hold=tr.is_hold,
            is_flick=tr.is_flick,
        )

    def _build_fallback_obs(self, lane: int, tr: _LaneTrack, t_detect: float) -> ObservedNote | None:
        """轨迹未跨 y_ref（如刚进底部或帧率骤降）时的保底外推。"""
        if len(tr.pts) < 2 or tr.max_score < self.min_track_score:
            return None
        # 找未底部截断且最接近 y_ref 的样本
        unclipped_bot = [p for p in tr.pts if p[1] < self.y_bot - 4.0]
        if not unclipped_bot:
            return None
        # 要求轨迹呈真实下落趋势
        if unclipped_bot[-1][1] - unclipped_bot[0][1] < 4.0:
            return None
        best = min(unclipped_bot, key=lambda p: abs(p[1] - self.y_ref))
        t_ref, y_val = best[0], best[1]
        if abs(y_val - self.y_ref) > 28.0:
            return None
        t_cross = t_ref + ((self.y_ref - y_val) / max(0.2, self.v_px_ms)) / 1000.0
        return ObservedNote(
            t_arrive=t_cross + self.dt_ref_s,
            t_cross=t_cross,
            t_detect=t_detect,
            lane=lane,
            y_bot_obs=y_val,
            samples=len(tr.pts),
            interpolated=False,
            v_local=0.0,
            score=tr.max_score,
            is_hold=tr.is_hold,
            is_flick=tr.is_flick,
        )

    def _build_early_crossing_obs(
        self,
        lane: int,
        tr: _LaneTrack,
        t_detect: float,
        *,
        t_prev: float,
        y_prev: float,
        t_curr: float,
        y_curr: float,
    ) -> ObservedNote | None:
        """由开局高位哨兵线 ``y_early`` 的连续两帧亚帧插值构造提前预锁观测（不修改主线 ``v_px_ms``）。"""
        if self.y_early is None or self.dt_early_s is None:
            return None
        if tr.max_score < max(self.min_track_score, 130.0):
            return None
        dy = y_curr - y_prev
        dt = t_curr - t_prev
        if dy <= 1.0 or dt <= 1e-5 or dt > 0.065:
            return None
        v_local = dy / (dt * 1000.0)
        min_v_ratio = max(0.15, min(1.0, self._min_speed_mul) * 0.45)
        if not (self._v_early_px_ms * min_v_ratio <= v_local <= self._v_early_px_ms * 2.2):
            return None
        frac = max(0.0, min(1.0, (self.y_early - y_prev) / dy))
        t_cross = t_prev + frac * dt
        return ObservedNote(
            t_arrive=t_cross + self.dt_early_s,
            t_cross=t_cross,
            t_detect=t_detect,
            lane=lane,
            y_bot_obs=self.y_early,
            samples=len(tr.pts),
            interpolated=True,
            v_local=v_local,
            score=tr.max_score,
            is_hold=tr.is_hold,
            is_flick=tr.is_flick,
            is_early=True,
        )

    def _build_early_fallback_obs(
        self,
        lane: int,
        tr: _LaneTrack,
        t_detect: float,
        *,
        t_curr: float,
        y_val: float,
    ) -> ObservedNote | None:
        """高位哨兵线多帧下落保底反推：首帧已略过 ``y_early`` 且已有 >=2 帧真实下落轨迹时，反推 ``t_cross`` 触发早期预锁。"""
        if self.y_early is None or self.dt_early_s is None:
            return None
        if len(tr.pts) < 2 or tr.max_score < max(self.min_track_score + 40.0, 175.0):
            return None
        dy_total = tr.pts[-1][1] - tr.pts[0][1]
        dt_total = tr.pts[-1][0] - tr.pts[0][0]
        if dy_total < 4.0 or dt_total <= 1e-4 or dt_total > 0.14:
            return None
        v_local = dy_total / (dt_total * 1000.0)
        min_v_ratio = max(0.15, min(1.0, self._min_speed_mul) * 0.45)
        if not (self._v_early_px_ms * min_v_ratio <= v_local <= self._v_early_px_ms * 2.2):
            return None
        t_cross = t_curr - ((y_val - self.y_early) / max(0.15, self._v_early_px_ms)) / 1000.0
        return ObservedNote(
            t_arrive=t_cross + self.dt_early_s,
            t_cross=t_cross,
            t_detect=t_detect,
            lane=lane,
            y_bot_obs=y_val,
            samples=len(tr.pts),
            interpolated=False,
            v_local=v_local,
            score=tr.max_score,
            is_hold=tr.is_hold,
            is_flick=tr.is_flick,
            is_early=True,
        )

    def feed_frame(
        self,
        t_frame: float,
        metrics: list[_LaneAnalysis],
        *,
        early_metrics: list[_LaneAnalysis] | None = None,
    ) -> list[ObservedNote]:
        """喂入一帧 ``VisionPlayer._analyze_crop_detailed`` 的 6 轨结果，更新锁定/PLL 状态并返回新观测。"""
        main_emitted: list[ObservedNote] = []
        # 刚进入演奏 HUD 的极短基线预热期（默认 200ms）：忽略开场横幅/高光闪烁噪点，防假预锁
        if self._armed_at is not None and (t_frame - self._armed_at) < self.warmup_s:
            for tr in (*self._tracks, *self._early_tracks):
                if tr.active:
                    tr.active = False
                    tr.pts.clear()
                    tr.emitted = False
                tr.last_seen_t = -1.0
                tr.static_since = None
            return main_emitted
        # 误锁定敏捷自愈保护（置于本帧观测之前，避免已过期的死锁拦截刚到达的真实第 1 颗音符）：
        # - 绝不因长条滑行期间的残影观测误杀首音符长条预锁（如 We are GAMERS）；
        # - 超时底线取 max(second_t + 0.25, first_t + 0.65)，给 240 BPM 等高速窄键开局留足物理确认窗
        #   （如 KINGWORLD 覆盖至 1.15s，完整囊括 1.000s 宽滑键双押），同时保证开场空轨提前 1~3s 误预锁仍能干净回退
        if self.state.locked and not self.state.confirmed and len(self._early_clusters) >= 2:
            first_t = self.state.t0 + self._early_clusters[0][0]
            second_t = self.state.t0 + self._early_clusters[1][0]
            timeout_t = max(second_t + 0.25, first_t + 0.65)
            # 稀疏开局宽容保护：
            # 1) 稀疏长条开局（如 m0342 We are GAMERS !!!!：第 0 簇长条 1.364s、第 1 簇孤立宽滑键 2.727s、第 2 簇密集流 4.773s）；
            # 2) 稀疏主线 Tap 开局（如 m0136 Color Rise Harmony [EASY]：第 0 簇 1.395s tap、第 1 簇 2.791s tap、第 2 簇 5.581s tap）：
            #    仅当来自真实主线插值观测（非高位早锁/非兜底锁）且 (c1-c0)>=1.0、(c2-c1)>=0.8、(c2-c0)<=5.0 且自锁定以来 0 冲突观测时，
            #    放宽超时至覆盖第 2 簇，避免第 1 簇单次漏检误杀已锁准的 t0
            if len(self._early_clusters) >= 3:
                c0_t = self._early_clusters[0][0]
                c1_t = self._early_clusters[1][0]
                c2_t = self._early_clusters[2][0]
                sparse_gap_ok = (c1_t - c0_t) >= 1.0 and (c2_t - c1_t) >= 0.8
                is_sparse_hold = self._early_clusters[0][2] in ("hold", "hold_start") and sparse_gap_ok
                is_sparse_tap = (
                    sparse_gap_ok
                    and (c2_t - c0_t) <= 5.0
                    and (not self._provisional_is_early)
                    and (not self._provisional_is_fallback)
                )
                if is_sparse_hold or is_sparse_tap:
                    has_conflict = False
                    for ob in self._early_obs:
                        if ob.t_detect < self.state.lock_time_s or ob.is_hold:
                            continue
                        ct_est = ob.t_arrive - self.state.t0
                        if self._is_in_active_slide(ct_est, lane=ob.lane):
                            continue
                        matched_any = any(
                            abs(ob.t_arrive - (self.state.t0 + c_t)) <= self.lock_tol_s
                            for c_t, _ks, _ck in self._early_clusters
                        )
                        if not matched_any:
                            has_conflict = True
                            break
                    if not has_conflict:
                        timeout_t = max(timeout_t, self.state.t0 + c2_t + 0.25)
            if t_frame > timeout_t and len(self._confirm_cluster_ids) < 2:
                has_recent_stream = bool(
                    self.observations and (t_frame - self.observations[-1].t_detect) <= 0.45
                )
                logger.warning(
                    "VisualSync 预锁定未获第 2 音符确认 (t0=%.4f, now=%.4f, recent_stream=%s)，自动回退重锁",
                    self.state.t0,
                    t_frame,
                    has_recent_stream,
                )
                self.state.locked = False
                self.state.false_locks_reset += 1
                self._provisional_is_fallback = False
                self._provisional_is_early = False
                for tr in self._early_tracks:
                    tr.active = False
                    tr.pts.clear()
                    tr.emitted = False
                    tr.last_seen_t = -1.0
                    tr.static_since = None
                if has_recent_stream:
                    # 曲目已开演（近 0.45s 内仍有真实下落音符），临时禁用单点 provisional_lock，
                    # 改由 _find_multi_cluster_lock() 双向一致性直锁，严禁把周期中间键误当第 1 颗锁慢
                    self._suppress_provisional = True
                self._confirm_t0s.clear()
                self._confirm_cluster_ids.clear()
                self._confirm_note_times.clear()
                # 保留最近 2.0s 内的清晰观测参与回退后的多簇重锁，清理更早的开场噪点
                self._early_obs = [ob for ob in self._early_obs if (t_frame - ob.t_detect) <= 2.0]
                mc = self._find_multi_cluster_lock()
                if mc is not None:
                    best_t0, best_cids, best_vals = mc
                    self._apply_confirmed_lock(best_t0, best_cids, best_vals, t_detect=t_frame)

        # 开局负偏移高位提前预锁（仅在尚未锁定且配置了 y_early 时运行，锁定后零开销）
        early_emitted: list[ObservedNote] = []
        if (
            self.y_early is not None
            and self.dt_early_s is not None
            and (not self.state.locked)
            and self.provisional_lock
            and (not self._suppress_provisional)
            and self.state.false_locks_reset == 0
        ):
            e_src = early_metrics if early_metrics is not None else metrics
            e_mid = self._y_early_mid if self._y_early_mid is not None else (self.y_early - 40.0)
            e_bot = self._y_early_bot if self._y_early_bot is not None else self.y_bot
            e_bot_clip_lim = e_bot - 3.5
            for lane in range(min(NUM_PC_KEYS, len(e_src))):
                m = e_src[lane]
                tr = self._early_tracks[lane]
                y_val = float(m.bar_bot_y) if m.bar_bot_y > e_mid else float(m.bar_center_y)
                has_bar = bool(
                    m.head_ok
                    and not m.is_beam
                    and m.head_score >= self.min_track_score
                    and y_val > e_mid + 2.0
                )
                if has_bar:
                    if m.static_head:
                        tr.static_since = tr.static_since if tr.static_since is not None else t_frame
                    else:
                        tr.static_since = None
                    if tr.static_since is not None and (t_frame - tr.static_since) >= 0.055:
                        if tr.active:
                            tr.active = False
                            tr.pts.clear()
                            tr.emitted = False
                        continue
                    score_val = float(m.head_score)
                    is_hold_val = bool(m.hold_rib_ok or m.is_green_head)
                    if not tr.active:
                        if (not m.static_head) and t_frame >= tr.cooldown_until and y_val < e_bot_clip_lim:
                            tr.active = True
                            tr.pts = [(t_frame, y_val, score_val)]
                            tr.last_t = t_frame
                            tr.last_y = y_val
                            tr.last_seen_t = t_frame
                            tr.max_score = score_val
                            tr.is_hold = is_hold_val
                            tr.is_flick = bool(m.is_flick)
                            tr.emitted = False
                    else:
                        dt_seen = t_frame - tr.last_seen_t
                        dy = y_val - tr.last_y
                        if 0.0 <= dt_seen <= 0.065 and dy >= -3.5:
                            is_dup_frame = bool(m.static_head) or (abs(dy) < 0.5 and (t_frame - tr.last_t) < 0.025)
                            if is_dup_frame:
                                tr.last_seen_t = t_frame
                                tr.max_score = max(tr.max_score, score_val)
                                tr.is_hold = tr.is_hold or is_hold_val
                                tr.is_flick = tr.is_flick or bool(m.is_flick)
                            else:
                                prev_t, prev_y = tr.last_t, tr.last_y
                                if dy >= 0.5 or not tr.pts:
                                    tr.pts.append((t_frame, y_val, score_val))
                                tr.last_t = t_frame
                                tr.last_y = max(tr.last_y, y_val)
                                tr.last_seen_t = t_frame
                                tr.max_score = max(tr.max_score, score_val)
                                tr.is_hold = tr.is_hold or is_hold_val
                                tr.is_flick = tr.is_flick or bool(m.is_flick)
                                if not tr.emitted and prev_y < self.y_early <= y_val and y_val < e_bot_clip_lim:
                                    obs_e = self._build_early_crossing_obs(
                                        lane,
                                        tr,
                                        t_frame,
                                        t_prev=prev_t,
                                        y_prev=prev_y,
                                        t_curr=t_frame,
                                        y_curr=y_val,
                                    )
                                    if obs_e is not None:
                                        tr.emitted = True
                                        early_emitted.append(obs_e)
                                if (
                                    not tr.emitted
                                    and len(tr.pts) >= 2
                                    and self.y_early <= y_val <= min(e_bot_clip_lim, self.y_early + 30.0 * self._y_scale)
                                ):
                                    obs_e = self._build_early_fallback_obs(
                                        lane,
                                        tr,
                                        t_frame,
                                        t_curr=t_frame,
                                        y_val=y_val,
                                    )
                                    if obs_e is not None:
                                        tr.emitted = True
                                        early_emitted.append(obs_e)
                        else:
                            if (not m.static_head) and y_val < e_bot_clip_lim:
                                tr.pts = [(t_frame, y_val, score_val)]
                                tr.last_t = t_frame
                                tr.last_y = y_val
                                tr.last_seen_t = t_frame
                                tr.max_score = score_val
                                tr.is_hold = is_hold_val
                                tr.is_flick = bool(m.is_flick)
                                tr.emitted = False
                            else:
                                tr.active = False
                                tr.pts.clear()
                                tr.emitted = False
                else:
                    tr.static_since = None
                    if tr.active:
                        emitted_any = tr.emitted
                        tr.active = False
                        tr.pts.clear()
                        tr.emitted = False
                        if emitted_any:
                            tr.cooldown_until = t_frame + 0.020

            if early_emitted:
                e_batch_lanes = frozenset(o.lane for o in early_emitted if not o.is_hold)
                for obs_e in early_emitted:
                    self._process_observation(obs_e, batch_lanes=e_batch_lanes)

        y_bot_clip_lim = self.y_bot - 3.5

        for lane in range(min(NUM_PC_KEYS, len(metrics))):
            m = metrics[lane]
            tr = self._tracks[lane]
            y_val = float(m.bar_bot_y) if m.bar_bot_y > self.y_mid else float(m.bar_center_y)
            has_bar = bool(
                m.head_ok
                and not m.is_beam
                and m.head_score >= self.min_track_score
                and y_val > self.y_mid + 2.0
            )

            if has_bar:
                if m.static_head:
                    tr.static_since = tr.static_since if tr.static_since is not None else t_frame
                else:
                    tr.static_since = None
                # 真静止 UI 守卫：连续静止 >= 55ms（确认为 No Life/静态横幅而非 120Hz/60Hz 渲染间隙重复帧），直接丢弃且不发 obs
                if tr.static_since is not None and (t_frame - tr.static_since) >= 0.055:
                    if tr.active:
                        tr.active = False
                        tr.pts.clear()
                        tr.emitted = False
                    continue

                score_val = float(m.head_score)
                is_hold_val = bool(m.hold_rib_ok or m.is_green_head)
                if not tr.active:
                    # 仅在非重复帧（not m.static_head）上新建轨迹，防静止 UI 或缓存重复帧起轨
                    if (not m.static_head) and t_frame >= tr.cooldown_until and y_val < y_bot_clip_lim:
                        tr.active = True
                        tr.pts = [(t_frame, y_val, score_val)]
                        tr.last_t = t_frame
                        tr.last_y = y_val
                        tr.last_seen_t = t_frame
                        tr.max_score = score_val
                        tr.is_hold = is_hold_val
                        tr.is_flick = bool(m.is_flick)
                        tr.emitted = False
                else:
                    dt_seen = t_frame - tr.last_seen_t
                    dy = y_val - tr.last_y
                    if 0.0 <= dt_seen <= 0.045 and dy >= -3.5:
                        # 高刷抓帧重复帧保活：仅刷新 last_seen_t 与峰值属性，绝不销毁轨迹、绝不污染 last_t / last_y
                        is_dup_frame = bool(m.static_head) or (abs(dy) < 0.5 and (t_frame - tr.last_t) < 0.025)
                        if is_dup_frame:
                            tr.last_seen_t = t_frame
                            tr.max_score = max(tr.max_score, score_val)
                            tr.is_hold = tr.is_hold or is_hold_val
                            tr.is_flick = tr.is_flick or bool(m.is_flick)
                        else:
                            prev_t, prev_y = tr.last_t, tr.last_y
                            if dy >= 0.5 or not tr.pts:
                                tr.pts.append((t_frame, y_val, score_val))
                            tr.last_t = t_frame
                            tr.last_y = max(tr.last_y, y_val)
                            tr.last_seen_t = t_frame
                            tr.max_score = max(tr.max_score, score_val)
                            tr.is_hold = tr.is_hold or is_hold_val
                            tr.is_flick = tr.is_flick or bool(m.is_flick)

                            # 核心触发：底沿刚跨过固定参考线 y_ref（且当前帧底沿未触底截断）
                            if not tr.emitted and prev_y < self.y_ref <= y_val and y_val < y_bot_clip_lim:
                                obs = self._build_crossing_obs(
                                    lane,
                                    tr,
                                    t_frame,
                                    t_prev=prev_t,
                                    y_prev=prev_y,
                                    t_curr=t_frame,
                                    y_curr=y_val,
                                )
                                if obs is not None:
                                    tr.emitted = True
                                    main_emitted.append(obs)
                    else:
                        # 上方出现新一颗音符（y 向上跳回）或超时间隔
                        if not tr.emitted:
                            obs = self._build_fallback_obs(lane, tr, tr.last_t)
                            if obs is not None:
                                main_emitted.append(obs)
                        if (not m.static_head) and y_val < y_bot_clip_lim:
                            tr.pts = [(t_frame, y_val, score_val)]
                            tr.last_t = t_frame
                            tr.last_y = y_val
                            tr.last_seen_t = t_frame
                            tr.max_score = score_val
                            tr.is_hold = is_hold_val
                            tr.is_flick = bool(m.is_flick)
                            tr.emitted = False
                        else:
                            tr.active = False
                            tr.pts.clear()
                            tr.emitted = False
            else:
                tr.static_since = None
                if tr.active:
                    emitted_any = tr.emitted
                    if not tr.emitted:
                        obs = self._build_fallback_obs(lane, tr, tr.last_t)
                        if obs is not None:
                            main_emitted.append(obs)
                            emitted_any = True
                    tr.active = False
                    tr.pts.clear()
                    tr.emitted = False
                    # 仅真正产出 obs 的轨迹才挂 20ms 冷却，未产出的短噪点/中断轨迹绝不吞后续新鲜帧
                    if emitted_any:
                        tr.cooldown_until = t_frame + 0.020

        if main_emitted:
            batch_lanes = frozenset(o.lane for o in main_emitted if not o.is_hold)
            for obs in main_emitted:
                self._process_observation(obs, batch_lanes=batch_lanes)

        return early_emitted + main_emitted

    def _process_observation(
        self,
        obs: ObservedNote,
        *,
        batch_lanes: frozenset[int] | set[int] | None = None,
    ) -> None:
        self.observations.append(obs)
        self.state.total_observations += 1
        if self._armed_to_first_obs_s is None and self._armed_at is not None:
            self._armed_to_first_obs_s = round(max(0.0, obs.t_detect - self._armed_at), 3)
        if len(self._opening_diag) < 8:
            rel_t = round(obs.t_detect - self._armed_at, 4) if self._armed_at is not None else round(obs.t_detect, 4)
            self._opening_diag.append(
                {
                    "dt_armed_s": rel_t,
                    "lane": int(obs.lane),
                    "score": round(float(obs.score), 1),
                    "interpolated": bool(obs.interpolated),
                    "y_bot_obs": round(float(obs.y_bot_obs), 1),
                }
            )
        if not self._early_clusters:
            return

        if not self.state.locked:
            self._try_initial_lock(obs, batch_lanes=batch_lanes)
        elif not self.state.confirmed:
            self._try_confirm_lock(obs)
        else:
            self._try_pll_update(obs)

    def _has_competing_early_phase(self, t0_cur: float) -> bool:
        """检查当前 _early_obs 在早期簇上是否存在与 t0_cur 相距 >1.5*tol 且同样吻合（打平/更优）的竞争相位。"""
        if len(self._early_obs) < 2:
            return False
        clusters = self._early_clusters[:12]
        if len(clusters) < 2:
            return False

        def _score_t0(t0_val: float) -> tuple[int, int, int]:
            matched = 0
            conflict = 0
            cids: set[int] = set()
            for ob in self._early_obs:
                best_cid = -1
                best_abs = float("inf")
                for cid, (ct, ckeys, _ck) in enumerate(clusters):
                    if ob.lane not in ckeys:
                        continue
                    err = abs(self._obs_arrive_at(ob, ct) - (t0_val + ct))
                    if err < best_abs:
                        best_abs = err
                        best_cid = cid
                if best_cid >= 0 and best_abs <= self.lock_tol_s:
                    matched += 1
                    cids.add(best_cid)
                elif not ob.is_hold and not self._is_in_active_slide(ob.t_arrive - t0_val, lane=ob.lane):
                    conflict += 1
            return (matched - 2 * conflict, len(cids), matched)

        cur_score = _score_t0(t0_cur)
        raw_t0s: list[float] = []
        for ob in self._early_obs:
            for _cid, (ct, ckeys, _ck) in enumerate(clusters):
                if ob.lane in ckeys:
                    t0_c = self._obs_arrive_at(ob, ct) - ct
                    if abs(t0_c - t0_cur) > self.lock_tol_s * 1.5:
                        raw_t0s.append(t0_c)
        if not raw_t0s:
            return False
        raw_t0s.sort()
        grp = [raw_t0s[0]]
        cand_t0s: list[float] = []
        for v in raw_t0s[1:]:
            if v - grp[0] <= self.lock_tol_s * 0.75:
                grp.append(v)
            else:
                cand_t0s.append(float(np.median(grp)))
                grp = [v]
        cand_t0s.append(float(np.median(grp)))
        for t0_c in cand_t0s:
            if abs(t0_c - t0_cur) > self.lock_tol_s * 1.5 and _score_t0(t0_c) >= cur_score:
                return True
        return False

    def _obs_arrive_at(self, obs: ObservedNote, chart_t: float) -> float:
        """按指定谱面时刻的 #NMS 流速倍率换算从参考线到判定线的真实到达时刻（兼容 0.5x 慢速开曲）。"""
        if not self._has_speed_changes:
            return obs.t_arrive
        mul = max(0.2, self._speed_mul_at(chart_t))
        if abs(mul - 1.0) <= 1e-3:
            return obs.t_arrive
        base_dt = self.dt_early_s if (obs.is_early and self.dt_early_s is not None) else self.dt_ref_s
        return obs.t_cross + base_dt / mul

    def _find_multi_cluster_lock(self) -> tuple[float, set[int], list[float]] | None:
        """对早期观测做全量双向一致性打分，寻找唯一高置信度 t0。

        - 禁止仅凭 2 个同轨周期点（如 KINGWORLD 16Hz 交互中的 clusters=[0,6]）永久锁偏；
        - 要求覆盖 >=2 条不同轨道或 >=3 个不同簇，且正匹配数严格大于冲突未解释数；
        - 若周期段存在多个不同相位打平，继续等待破缺音符后再确认，绝不盲锁错误相位。
        """
        if len(self._early_obs) < 2:
            return None
        if self.state.false_locks_reset > 0 or self._suppress_provisional:
            clusters = self._early_clusters
        else:
            clusters = self._early_clusters[:12]
        raw_t0s: list[float] = []
        for ob in self._early_obs:
            for _cid, (ct, ckeys, _ck) in enumerate(clusters):
                if ob.lane in ckeys:
                    raw_t0s.append(self._obs_arrive_at(ob, ct) - ct)
        if not raw_t0s:
            return None

        # 对候选 t0 按容差聚类去重
        raw_t0s.sort()
        cand_t0s: list[float] = []
        grp: list[float] = [raw_t0s[0]]
        for v in raw_t0s[1:]:
            if v - grp[0] <= self.lock_tol_s * 0.75:
                grp.append(v)
            else:
                cand_t0s.append(float(np.median(grp)))
                grp = [v]
        cand_t0s.append(float(np.median(grp)))

        scored: list[tuple[tuple[int, int, int, int], float, set[int], list[float]]] = []
        for t0_c in cand_t0s:
            matched_obs = 0
            conflict_obs = 0
            matched_cids: set[int] = set()
            matched_lanes: set[int] = set()
            matched_vals: list[float] = []
            for ob in self._early_obs:
                best_cid = -1
                best_abs = float("inf")
                best_val = 0.0
                for cid, (ct, ckeys, _ck) in enumerate(clusters):
                    if ob.lane not in ckeys:
                        continue
                    t_arr = self._obs_arrive_at(ob, ct)
                    err = abs(t_arr - (t0_c + ct))
                    if err < best_abs:
                        best_abs = err
                        best_cid = cid
                        best_val = t_arr - ct
                if best_cid >= 0 and best_abs <= self.lock_tol_s:
                    matched_obs += 1
                    matched_cids.add(best_cid)
                    matched_lanes.add(ob.lane)
                    matched_vals.append(best_val)
                elif not ob.is_hold and not self._is_in_active_slide(ob.t_arrive - t0_c, lane=ob.lane):
                    conflict_obs += 1

            # 基础门槛：至少 2 簇，且满足 (>=2 轨 或 >=3 簇)，且正匹配严格多于未解释冲突
            # （保留所有满足基础门槛的竞争候选进入下方打平检测，防周期段过滤掉竞争相位后误锁）
            if len(matched_cids) < 2:
                continue
            if len(matched_lanes) < 2 and len(matched_cids) < 3:
                continue
            if matched_obs <= conflict_obs:
                continue

            net = matched_obs - 2 * conflict_obs
            has_c0 = 1 if 0 in matched_cids else 0
            key = (net, len(matched_cids), len(matched_lanes), has_c0)
            scored.append((key, float(np.median(matched_vals)), matched_cids, matched_vals))

        if not scored:
            return None

        scored.sort(key=lambda x: x[0], reverse=True)
        top_key, top_t0, top_cids, top_vals = scored[0]
        # 周期段多相位打平检测：若有另一个相距 > 1.5 * lock_tol 的候选在 (net, len(cids), len(lanes)) 上打平，
        # 则继续等待破缺音符到达，严禁草率永久确认错误相位！
        top_core = top_key[:3]
        for other_key, other_t0, _, _ in scored[1:]:
            if abs(other_t0 - top_t0) > self.lock_tol_s * 1.5 and other_key[:3] == top_core:
                return None

        # 跳过首簇防误锁门槛：若唯一胜出候选不包含第 0 簇，禁止仅凭 2 点（如 1 噪声 + 1 首拍）永久锁死，
        # 要求至少 >=3 簇、>=3 观测且 >=2 条不同轨道
        if 0 not in top_cids:
            if len(top_cids) < 3 or len(top_vals) < 3 or top_key[2] < 2:
                return None

        return top_t0, top_cids, top_vals

    def _apply_confirmed_lock(
        self,
        best_t0: float,
        best_cids: set[int],
        best_vals: list[float],
        *,
        t_detect: float,
    ) -> None:
        first_ct = self._early_clusters[0][0]
        self.state.locked = True
        self.state.confirmed = True
        self.state.t0 = best_t0
        self.state.lock_t0_initial = best_t0
        self.state.lock_time_s = t_detect
        self.state.confirm_time_s = t_detect
        self.state.first_lock_lead_ms = round((best_t0 + first_ct - t_detect) * 1000.0, 2)
        self._provisional_is_fallback = False
        self._suppress_provisional = False
        self._confirm_t0s = list(best_vals)
        self._confirm_cluster_ids = set(best_cids)
        self._confirm_note_times = [
            self._early_clusters[cid][0]
            for cid in sorted(best_cids)
            if 0 <= cid < len(self._early_clusters)
        ]
        self.state.matched_count += len(best_vals)

    def _try_initial_lock(
        self,
        obs: ObservedNote,
        *,
        batch_lanes: frozenset[int] | set[int] | None = None,
    ) -> None:
        if not obs.is_early:
            self._early_obs.append(obs)
            if len(self._early_obs) > 24:
                self._early_obs.pop(0)

            # 1) 多点一致性直锁（>=2 个不同早期簇一致）
            mc = self._find_multi_cluster_lock()
            if mc is not None:
                best_t0, best_cids, best_vals = mc
                self._apply_confirmed_lock(best_t0, best_cids, best_vals, t_detect=obs.t_detect)
                return

        # 2) 首颗音符预锁定：优先使用跨 y_ref（或负偏移开局高位 y_early）亚帧插值样本；
        #    若第 1 颗因窄键/滑键/单帧遮挡未产出插值，也允许高置信度多帧下落保底样本安全预锁（随后由第 2 颗精校）；
        #    若曲目已开演状态下刚触发回退重锁（_suppress_provisional），则跳过单点预锁防把周期中间键误当第 1 颗锁慢，
        #    直到出现 >0.60s 静默空窗（说明此前仅是开场前闪光）或由上方 _find_multi_cluster_lock() 直接锁准真 t0
        if self._suppress_provisional and len(self.observations) >= 2:
            if (obs.t_detect - self.observations[-2].t_detect) > 0.60:
                self._suppress_provisional = False
        interp_ok = obs.interpolated and obs.score >= max(self.min_track_score, 130.0)
        fallback_ok = (
            (not obs.is_early)
            and (not obs.interpolated)
            and obs.samples >= 2
            and obs.score >= max(self.min_track_score + 40.0, 175.0)
        )
        early_fallback_ok = (
            obs.is_early
            and (not obs.interpolated)
            and obs.samples >= 2
            and obs.score >= max(self.min_track_score + 40.0, 175.0)
        )
        if obs.is_early and self.state.false_locks_reset > 0:
            return
        if self.provisional_lock and (not self._suppress_provisional) and (interp_ok or fallback_ok or early_fallback_ok):
            first_ct, first_keys, first_kind = self._early_clusters[0]
            if obs.is_early and batch_lanes and len(batch_lanes) > max(2, len(first_keys)):
                return
            if obs.lane in first_keys:
                # 宽键半边互斥校验：同帧或 ±15ms 内伴随到达的非长条观测若包含不属于 first_keys 的轨道（如 [3,4] 撞 [4,5]），
                # 明确与首拍键位冲突，禁止单点误预锁（始终保留当前 obs.lane 自身）
                co_lanes: set[int] = (set(batch_lanes) if batch_lanes else set()) | {obs.lane}
                for prev_ob in reversed(self.observations[:-1]):
                    if (obs.t_detect - prev_ob.t_detect) > 0.015:
                        break
                    if (not prev_ob.is_hold) and (prev_ob.is_early == obs.is_early):
                        co_lanes.add(prev_ob.lane)
                if not all(ln in first_keys for ln in co_lanes):
                    return
                t_arr = self._obs_arrive_at(obs, first_ct)
                t0_est = t_arr - first_ct
                self.state.locked = True
                self.state.confirmed = False
                self.state.t0 = t0_est
                self.state.lock_t0_initial = t0_est
                self.state.lock_time_s = obs.t_detect
                self.state.first_lock_lead_ms = round((t0_est + first_ct - obs.t_detect) * 1000.0, 2)
                self._provisional_is_fallback = not obs.interpolated
                self._provisional_is_early = bool(obs.is_early)
                self._confirm_t0s = [t0_est]
                self._confirm_cluster_ids = {0}
                self._confirm_note_times = [first_ct]
                self.state.matched_count += 1
                self.matches.append(
                    SyncMatch(
                        t_obs=t_arr,
                        t_chart=first_ct,
                        t_pred=t_arr,
                        lane=obs.lane,
                        err_ms=0.0,
                        applied_adj_ms=0.0,
                        t0_after=t0_est,
                        chart_kind=first_kind,
                        phase="early_provisional" if obs.is_early else "provisional",
                    )
                )

    def _try_confirm_lock(self, obs: ObservedNote) -> None:
        if obs.is_early:
            return
        confirm_tol = max(0.045, self.lock_tol_s * 1.5) if self._provisional_is_early else max(0.025, self.lock_tol_s * 1.5)
        best_cid = -1
        best_err = float("inf")
        best_ct = 0.0
        best_kind = ""
        best_t_arr = obs.t_arrive

        # 1) 优先匹配全部 _early_clusters（不再截断于 [:8]，避免 240 BPM 等高速曲 0.43s 即跑出前 8 簇而永久卡死）
        for cid, (ct, ckeys, ckind) in enumerate(self._early_clusters):
            if obs.lane not in ckeys:
                continue
            t_arr = self._obs_arrive_at(obs, ct)
            err = t_arr - (self.state.t0 + ct)
            if abs(err) < abs(best_err):
                best_err = err
                best_cid = cid
                best_ct = ct
                best_kind = ckind
                best_t_arr = t_arr

        matched = best_cid >= 0 and abs(best_err) <= confirm_tol
        matched_full_chart = False
        chart_t_est = obs.t_arrive - self.state.t0
        early_end_ct = self._early_clusters[-1][0] if self._early_clusters else 0.0

        # 2) 若观测时刻已越过早期簇末端，直接复用全谱轨道索引 _lane_onset_times 在 ±25ms 内确认（避开 #NMS 变速冻结区）
        if (not matched) and chart_t_est > (early_end_ct - confirm_tol):
            if not self._is_in_speed_freeze_zone(chart_t_est):
                lane_times = self._lane_onset_times[obs.lane]
                lane_entries = self._lane_onsets[obs.lane]
                if lane_times:
                    idx = bisect.bisect_left(lane_times, chart_t_est)
                    cand_i = -1
                    cand_err = float("inf")
                    cand_t_arr = obs.t_arrive
                    for ci in (idx - 1, idx, idx + 1):
                        if 0 <= ci < len(lane_times):
                            ct_c = lane_times[ci]
                            if self._is_in_speed_freeze_zone(ct_c):
                                continue
                            t_arr_c = self._obs_arrive_at(obs, ct_c)
                            err_c = t_arr_c - (self.state.t0 + ct_c)
                            if abs(err_c) < abs(cand_err):
                                cand_err = err_c
                                cand_i = ci
                                cand_t_arr = t_arr_c
                    if cand_i >= 0 and abs(cand_err) <= 0.025:
                        best_ct, best_kind, _ = lane_entries[cand_i]
                        best_err = cand_err
                        best_t_arr = cand_t_arr
                        matched = True
                        matched_full_chart = True

        second_gap = (
            (self._early_clusters[1][0] - self._early_clusters[0][0])
            if len(self._early_clusters) >= 2
            else 0.0
        )
        early_window_s = max(6.0, second_gap + 2.0)
        in_early_window = (obs.t_detect - self.state.lock_time_s) <= early_window_s and chart_t_est <= (early_end_ct + 4.0)

        if not matched:
            # 长条滑行自身产生的高光轨迹或 #NMS 非恒速冻结区观测绝不视为冲突，也不污染 _early_obs
            if obs.is_hold or self._is_in_active_slide(chart_t_est, lane=obs.lane) or self._is_in_speed_freeze_zone(chart_t_est):
                return
            # 仅在开局早期窗口内且尚未 confirmed 时允许通过 _find_multi_cluster_lock 抢占纠偏误预锁；
            # 超过开局窗口（曲中段）绝不再用 _early_clusters[:12] 抢占，统一交由 ±3.0s Lost-Sync Recovery
            if not in_early_window:
                if len(self._confirm_cluster_ids) >= 2:
                    self._recent_confirmed_obs.append((obs, False))
                    if len(self._recent_confirmed_obs) > 14:
                        self._recent_confirmed_obs.pop(0)
                    self._try_lost_sync_recovery(obs, chart_t_est)
                return
            self._early_obs.append(obs)
            if len(self._early_obs) > 24:
                self._early_obs.pop(0)
            # 若与预锁冲突的真实观测已形成全量双向高一致的新候选，立即抢占纠偏 t0（严禁向后跳跃 >8s）
            mc = self._find_multi_cluster_lock()
            if mc is not None:
                cand_t0, cand_cids, cand_vals = mc
                delta_t0 = cand_t0 - self.state.t0
                if abs(delta_t0) > self.lock_tol_s and abs(delta_t0) <= 8.0:
                    logger.warning(
                        "VisualSync 检测到强多点冲突簇，立即抢占纠正误预锁 t0: %.4f -> %.4f (clusters=%s)",
                        self.state.t0,
                        cand_t0,
                        sorted(cand_cids),
                    )
                    self.state.false_locks_reset += 1
                    self._apply_confirmed_lock(cand_t0, cand_cids, cand_vals, t_detect=obs.t_detect)
            return

        # 开局未确认阶段保留已匹配的非长条观测到 _early_obs，防止同轨等距误预锁后丢失破缺前的关键证据
        if in_early_window and not obs.is_hold and not self._is_in_active_slide(chart_t_est, lane=obs.lane):
            self._early_obs.append(obs)
            if len(self._early_obs) > 24:
                self._early_obs.pop(0)

        t0_sample = best_t_arr - best_ct
        # 插值样本权重高于高位预锁/保底外推；首颗音符穿过主参考线 y_ref 时直接平滑替换为高精度主线估值（不触发 preempt_jump）
        was_early = self._provisional_is_early
        if obs.interpolated:
            if self._provisional_is_fallback or self._provisional_is_early:
                self._confirm_t0s = [t0_sample]
                self._provisional_is_fallback = False
                self._provisional_is_early = False
            else:
                self._confirm_t0s.append(t0_sample)
        elif self._provisional_is_early:
            self._confirm_t0s = [t0_sample]
            self._provisional_is_early = False
            self._provisional_is_fallback = True
        elif len(self._confirm_t0s) < 3:
            self._confirm_t0s.append(t0_sample)

        # 记录独立拍位时间戳（12ms 聚簇粒度）并同步簇集合
        note_time_idx = next(
            (i for i, pt in enumerate(self._confirm_note_times) if abs(best_ct - pt) <= 0.012),
            -1,
        )
        if note_time_idx < 0:
            self._confirm_note_times.append(best_ct)
            note_time_idx = len(self._confirm_note_times) - 1
        if best_cid >= 0 and not matched_full_chart:
            self._confirm_cluster_ids.add(best_cid)
        else:
            self._confirm_cluster_ids.add(10000 + note_time_idx)

        old_t0 = self.state.t0
        new_t0 = float(np.median(self._confirm_t0s))
        self.state.t0 = new_t0
        if was_early:
            self.state.lock_t0_initial = new_t0
        self.state.matched_count += 1
        self.matches.append(
            SyncMatch(
                t_obs=best_t_arr,
                t_chart=best_ct,
                t_pred=old_t0 + best_ct,
                lane=obs.lane,
                err_ms=best_err * 1000.0,
                applied_adj_ms=(new_t0 - old_t0) * 1000.0,
                t0_after=new_t0,
                chart_kind=best_kind,
                phase="confirm",
            )
        )
        if (
            (len(self._confirm_note_times) >= 3 and len(self._confirm_t0s) >= 2)
            or (len(self._confirm_cluster_ids) >= 2 and len(self._confirm_t0s) >= 3)
        ):
            # 同轨等距周期开局防错锁：仅命中早期 <=2 个簇且存在等分竞争相位时暂缓 confirmed，待破缺音符确认或抢占纠偏
            phase_ambiguous = (
                (not matched_full_chart)
                and len(self._confirm_cluster_ids) <= 2
                and self._has_competing_early_phase(new_t0)
            )
            if not phase_ambiguous:
                self.state.confirmed = True
                self.state.confirm_time_s = obs.t_detect
                self.state.lock_t0_initial = new_t0

    def _try_lost_sync_recovery(self, obs: ObservedNote, chart_t_cur: float) -> None:
        """Lost-Sync Recovery 安全网：已确认后若连续 >=10 颗清晰观测几乎全失配，滑窗重搜 ±4.0s 唯一高一致性 t0。"""
        if (obs.t_detect - self._last_recovery_t) < 2.0:
            return
        win = self._recent_confirmed_obs[-12:]
        if len(win) < 10:
            return
        recent_hits = sum(1 for _, ok in win[-10:] if ok)
        if recent_hits >= 2:
            return

        obs_list = [ob for ob, _ in win]
        t_lo = max(0.0, chart_t_cur - 4.0)
        t_hi = chart_t_cur + 4.0
        raw_cands: list[float] = []
        for ob in obs_list:
            ltimes = self._lane_onset_times[ob.lane]
            i0 = bisect.bisect_left(ltimes, t_lo)
            i1 = bisect.bisect_right(ltimes, t_hi)
            for j in range(i0, i1):
                ct = ltimes[j]
                t0_c = ob.t_arrive - ct
                if abs(t0_c - self.state.t0) > self.lock_tol_s * 1.5 and abs(t0_c - self.state.t0) <= 4.0:
                    raw_cands.append(t0_c)
        if not raw_cands:
            return

        raw_cands.sort()
        cand_t0s: list[float] = []
        grp = [raw_cands[0]]
        for v in raw_cands[1:]:
            if v - grp[0] <= self.lock_tol_s * 0.75:
                grp.append(v)
            else:
                cand_t0s.append(float(np.median(grp)))
                grp = [v]
        cand_t0s.append(float(np.median(grp)))

        scored: list[tuple[int, int, float]] = []
        for t0_c in cand_t0s:
            hits = 0
            lanes_hit: set[int] = set()
            vals: list[float] = []
            for ob in obs_list:
                ltimes = self._lane_onset_times[ob.lane]
                ct_est = ob.t_arrive - t0_c
                idx = bisect.bisect_left(ltimes, ct_est)
                best_d = float("inf")
                best_ct = 0.0
                for ci in (idx - 1, idx, idx + 1):
                    if 0 <= ci < len(ltimes):
                        d = abs(ltimes[ci] - ct_est)
                        if d < best_d:
                            best_d = d
                            best_ct = ltimes[ci]
                if best_d <= self.lock_tol_s:
                    hits += 1
                    lanes_hit.add(ob.lane)
                    vals.append(ob.t_arrive - best_ct)
            if hits >= max(5, int(len(obs_list) * 0.65)) and len(lanes_hit) >= 2:
                scored.append((hits, len(lanes_hit), float(np.median(vals))))

        if not scored:
            return
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best_hits, best_lanes, best_t0 = scored[0]
        for other_hits, _, other_t0 in scored[1:]:
            if abs(other_t0 - best_t0) > self.lock_tol_s * 1.5 and (best_hits - other_hits) < 2:
                return

        old_t0 = self.state.t0
        self.state.t0 = best_t0
        if not self.state.confirmed:
            self.state.confirmed = True
            self.state.confirm_time_s = obs.t_detect
        self.state.lost_sync_recoveries += 1
        self._last_recovery_t = obs.t_detect
        self._recent_confirmed_obs.clear()
        self._pll_err_window.clear()
        logger.warning(
            "VisualSync Lost-Sync Recovery 触发：重搜纠偏 t0: %.4f -> %.4f (Δ=%+.1fms, hits=%d/%d, lanes=%d)",
            old_t0,
            best_t0,
            (best_t0 - old_t0) * 1000.0,
            best_hits,
            len(obs_list),
            best_lanes,
        )

    def _try_pll_update(self, obs: ObservedNote) -> None:
        lane_times = self._lane_onset_times[obs.lane]
        lane_entries = self._lane_onsets[obs.lane]
        if not lane_times:
            return

        chart_t_est = obs.t_arrive - self.state.t0
        in_freeze = self._is_in_speed_freeze_zone(chart_t_est)
        idx = bisect.bisect_left(lane_times, chart_t_est)
        best_i = -1
        best_abs = float("inf")
        for cand_i in (idx - 1, idx, idx + 1):
            if 0 <= cand_i < len(lane_times):
                d = abs(lane_times[cand_i] - chart_t_est)
                if d < best_abs:
                    best_abs = d
                    best_i = cand_i

        matched = best_i >= 0 and best_abs <= self.pll_outlier_s
        # 非变速/骤停区且非长条观测记入 Lost-Sync Recovery 滑窗
        if not in_freeze and not obs.is_hold and not self._is_in_active_slide(chart_t_est, lane=obs.lane):
            self._recent_confirmed_obs.append((obs, matched))
            if len(self._recent_confirmed_obs) > 14:
                self._recent_confirmed_obs.pop(0)
            if not matched:
                self._try_lost_sync_recovery(obs, chart_t_est)

        if not matched:
            return

        ct, ckind, is_isolated = lane_entries[best_i]
        t_pred = self.state.t0 + ct
        err_s = obs.t_arrive - t_pred
        self.state.matched_count += 1

        # 仅用「跨 y_ref 亚帧插值 + 孤立单键/无歧义锚点 + 非变速/骤停冻结区」驱动温和 PLL（单次限幅 ±1.5ms）
        adj_s = 0.0
        phase = "eval"
        if (
            obs.interpolated
            and is_isolated
            and not in_freeze
            and not self._is_in_speed_freeze_zone(ct)
            and (obs.t_detect - self._last_pll_t) >= self.pll_min_interval_s
        ):
            self._pll_err_window.append(err_s)
            if len(self._pll_err_window) > 5:
                self._pll_err_window.pop(0)
            med_err = float(np.median(self._pll_err_window))
            raw_adj = med_err * self.pll_gain
            adj_s = max(-self.max_pll_step_s, min(self.max_pll_step_s, raw_adj))
            if abs(adj_s) >= 0.00015:
                self.state.t0 += adj_s
                self.state.pll_updates += 1
                self._last_pll_t = obs.t_detect
                phase = "pll"

        self.matches.append(
            SyncMatch(
                t_obs=obs.t_arrive,
                t_chart=ct,
                t_pred=t_pred,
                lane=obs.lane,
                err_ms=err_s * 1000.0,
                applied_adj_ms=adj_s * 1000.0,
                t0_after=self.state.t0,
                chart_kind=ckind,
                phase=phase,
            )
        )

    def summary(self) -> dict[str, Any]:
        eval_matches = [m for m in self.matches if m.phase in ("pll", "eval")]
        errs = [abs(m.err_ms) for m in eval_matches]
        signed = [m.err_ms for m in eval_matches]
        if errs:
            arr_abs = np.asarray(errs, dtype=np.float64)
            arr_sgn = np.asarray(signed, dtype=np.float64)
            p50 = float(np.percentile(arr_abs, 50))
            p95 = float(np.percentile(arr_abs, 95))
            pmax = float(np.max(arr_abs))
            mean_sgn = float(np.mean(arr_sgn))
            med_sgn = float(np.median(arr_sgn))
            std_sgn = float(np.std(arr_sgn))
        else:
            p50 = p95 = pmax = mean_sgn = med_sgn = std_sgn = 0.0
        return {
            "locked": self.state.locked,
            "confirmed": self.state.confirmed,
            "t0_initial": round(self.state.lock_t0_initial, 5),
            "t0_final": round(self.state.t0, 5),
            "t0_drift_ms": round((self.state.t0 - self.state.lock_t0_initial) * 1000.0, 2),
            "lock_time_s": round(self.state.lock_time_s, 4),
            "confirm_time_s": round(self.state.confirm_time_s, 4),
            "first_lock_lead_ms": round(self.state.first_lock_lead_ms, 2),
            "armed_to_first_obs_s": (
                self._armed_to_first_obs_s if self._armed_to_first_obs_s is not None else -1.0
            ),
            "opening_obs_diag": list(self._opening_diag),
            "v_px_ms_final": round(self.v_px_ms, 4),
            "dt_ref_ms": round(self.dt_ref_s * 1000.0, 2),
            "dt_early_ms": round(self.dt_early_s * 1000.0, 2) if self.dt_early_s is not None else 0.0,
            "early_prelock": any(m.phase == "early_provisional" for m in self.matches),
            "total_observations": self.state.total_observations,
            "matched_eval_notes": len(errs),
            "pll_updates": self.state.pll_updates,
            "false_locks_reset": self.state.false_locks_reset,
            "lost_sync_recoveries": self.state.lost_sync_recoveries,
            "abs_err_p50_ms": round(p50, 2),
            "abs_err_p95_ms": round(p95, 2),
            "abs_err_max_ms": round(pmax, 2),
            "signed_mean_ms": round(mean_sgn, 2),
            "signed_median_ms": round(med_sgn, 2),
            "signed_std_ms": round(std_sgn, 2),
        }
