"""演奏一首歌：支持实时视觉检测 (:class:`VisionPlayer`) 与看谱自动对拍 (:class:`ChartPlayer`) 双模共存。"""

from __future__ import annotations

import contextlib
import inspect
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import Config
from ..device.base import FrameSource, TouchBackend
from ..geometry import Geometry
from ..humanize import Humanizer
from .chart import Chart, ChartError, _PLACEHOLDER_TITLES, load_chart, refresh_song_index, resolve_song
from .chart_player import ChartPlayer, ChartPlayStats
from .clock import raised_thread_priority
from .guard import TEMPLATE_PATH, load_template
from .vision import VisionPlayer, VisionStats

logger = logging.getLogger(__name__)


@dataclass
class ExecStats:
    sent: int = 0
    batches: int = 0
    missed: int = 0
    max_late_ms: float = 0.0
    mean_late_ms: float = 0.0


@dataclass
class PlayOutcome:
    stats: ExecStats
    offset_ms: float
    stalls: list[tuple[float, float]] = field(default_factory=list)
    vision_stats: VisionStats | None = None
    chart_stats: ChartPlayStats | None = None
    actual_method: str = "vision"


class PlaySession:
    # 运行中缺谱时自动刷新远端曲目索引的节流冷却（秒），避免无网或未收录曲每局反复联网
    INDEX_REFRESH_COOLDOWN_S: float = 600.0

    def __init__(
        self,
        config: Config,
        source: FrameSource,
        touch: TouchBackend,
        learned_offset_ms: float = 0.0,
        humanizer: Humanizer | None = None,
    ):
        self.cfg = config
        self.source = source
        self.touch = touch
        self.learned_offset_ms = learned_offset_ms
        self._last_index_refresh_ts: float = -1e9
        w, h = source.size
        self.geometry = Geometry(w, h, config.geometry)
        self.humanizer = humanizer if humanizer is not None else Humanizer(config.play.humanize)
        self.vision_player = VisionPlayer(
            self.geometry,
            config.play.vision,
            config.play.touch,
            touch,
            offset_ms=self.offset_ms,
            note_speed=config.game.note_speed,
        )
        guard = config.play.guard_lost_s > 0
        self.pause_template = load_template()
        self.guard_template = self.pause_template if guard else None
        if guard and self.guard_template is None:
            logger.debug("未提供 %s，演奏中不检查暂停按钮模板", TEMPLATE_PATH)
        self.last_fps: float | None = None

    @property
    def offset_ms(self) -> float:
        return self.cfg.play.offset_ms + self.learned_offset_ms

    @property
    def chart_offset_ms(self) -> float:
        """看谱模式专用偏移（默认 0.0ms 居中，与视觉 AutoTune 偏移相互隔离）。"""
        return float(getattr(self.cfg.play, "chart_offset_ms", 0.0))

    def _sync_resolution(self) -> None:
        """若运行中窗口或模拟器分辨率发生变化（如切换 1080p/2K 全屏），自动重建音游几何与视觉检测器。"""
        w, h = self.source.size
        if w > 0 and h > 0 and (w, h) != (self.geometry.width, self.geometry.height):
            logger.info(
                "音游会话自动适配新分辨率：%dx%d -> %dx%d",
                self.geometry.width,
                self.geometry.height,
                w,
                h,
            )
            self.geometry = Geometry(w, h, self.cfg.geometry)
            self.vision_player = VisionPlayer(
                self.geometry,
                self.cfg.play.vision,
                self.cfg.play.touch,
                self.touch,
                offset_ms=self.offset_ms,
                note_speed=self.cfg.game.note_speed,
            )

    def play_vision(
        self,
        stop: threading.Event | None = None,
        max_duration_s: float = 240.0,
        idle_timeout_s: float = 25.0,
    ) -> PlayOutcome:
        """使用实时视觉检测模式打歌。"""
        self._sync_resolution()
        self.vision_player.offset_ms = self.offset_ms
        with raised_thread_priority():
            vstats = self.vision_player.run(
                self.source,
                stop=stop,
                max_duration_s=max_duration_s,
                idle_timeout_s=idle_timeout_s,
                pause_template=self.guard_template,
                guard_lost_s=max(1.5, self.cfg.play.guard_lost_s),
            )
            self.last_fps = vstats.fps or None
            estats = ExecStats(sent=(vstats.taps + vstats.flicks) * 2, batches=vstats.frames)
            return PlayOutcome(
                stats=estats,
                offset_ms=self.offset_ms,
                vision_stats=vstats,
                actual_method="vision",
            )

    def play_chart(
        self,
        song_name: str | None,
        difficulty: str | None = None,
        stop: threading.Event | None = None,
        max_duration_s: float = 240.0,
        idle_timeout_s: float = 25.0,
        *,
        level: int | None = None,
        live_mode: str = "solo",
        check_life_zero: bool | None = None,
        preloaded_chart: Chart | None = None,
    ) -> PlayOutcome:
        """使用看谱自动对拍模式打歌；曲目未唯一命中、无谱或拉取/解析失败时自动无缝回退纯视觉。"""
        diff = str(difficulty or self.cfg.game.difficulty or "expert").strip().lower()
        cache_dir = str(getattr(self.cfg.play, "chart_cache_dir", "data/charts") or "data/charts")
        auto_dl = bool(getattr(self.cfg.play, "chart_auto_download", True))

        raw_name = str(song_name or "").strip()
        if preloaded_chart is not None:
            chart = preloaded_chart
            music_id = chart.music_id or raw_name or "unknown"
            matched_title = raw_name or music_id
            diff = str(chart.difficulty or diff).strip().lower()
        else:
            idx_file = Path(cache_dir) / "song_index.json"
            had_local_index = idx_file.exists()

            hit = resolve_song(
                raw_name,
                diff,
                level=level,
                cache_dir=cache_dir,
                auto_fetch=auto_dl,
            )
            if not had_local_index and auto_dl:
                # 首次本地无索引时 resolve_song 已尝试联网拉取最新索引，记录冷却时间戳避免重复刷新
                self._last_index_refresh_ts = time.monotonic()

            # 若本地已有旧索引但未命中（例如游戏新上架新曲），按节流冷却刷新一次远端索引再重搜
            if (
                hit is None
                and auto_dl
                and had_local_index
                and len(raw_name) >= 2
                and raw_name.lower() not in _PLACEHOLDER_TITLES
            ):
                now_m = time.monotonic()
                if now_m - self._last_index_refresh_ts >= self.INDEX_REFRESH_COOLDOWN_S:
                    self._last_index_refresh_ts = now_m
                    logger.info(
                        "🔄 [看谱模式] 本地索引未命中 %r [%s]，尝试刷新远端最新曲目索引并重新匹配...",
                        raw_name,
                        diff.upper(),
                    )
                    try:
                        refresh_song_index(cache_dir=cache_dir)
                    except (ChartError, OSError, ValueError) as exc:
                        logger.warning("⚠️ [看谱模式] 刷新远端曲目索引失败（%s），将回退实时视觉打歌", exc)
                    else:
                        hit = resolve_song(
                            raw_name,
                            diff,
                            level=level,
                            cache_dir=cache_dir,
                            auto_fetch=False,
                        )

            if hit is None:
                logger.warning(
                    "⚠️ [看谱降级→视觉] 曲目 %r [%s] 未在谱面索引中唯一高置信度命中，自动无缝回退实时视觉打歌",
                    song_name or "",
                    diff.upper(),
                )
                return self.play_vision(stop=stop, max_duration_s=max_duration_s, idle_timeout_s=idle_timeout_s)

            music_id, info = hit
            titles = info.get("titles") or {}
            matched_title = titles.get("chs") or titles.get("eng") or titles.get("jpn") or music_id
            try:
                chart = load_chart(
                    music_id,
                    diff,
                    cache_dir=cache_dir,
                    auto_fetch=auto_dl,
                )
            except (ChartError, OSError, ValueError) as exc:
                logger.warning(
                    "⚠️ [看谱降级→视觉] 加载谱面 %s（%s）[%s] 失败（%s），自动无缝回退实时视觉打歌",
                    music_id,
                    matched_title,
                    diff.upper(),
                    exc,
                )
                return self.play_vision(stop=stop, max_duration_s=max_duration_s, idle_timeout_s=idle_timeout_s)

        self._sync_resolution()
        chart_off = self.chart_offset_ms
        use_life_guard = (
            (str(live_mode or "solo").strip().lower() == "solo")
            if check_life_zero is None
            else bool(check_life_zero)
        )
        logger.info(
            "🎵 [看谱模式] 已匹配 %s（%s）[%s] %d notes，流速=%.1f，offset=%+.1fms（与视觉 AutoTune 隔离）",
            music_id,
            matched_title,
            diff.upper(),
            chart.computed_note_count,
            self.cfg.game.note_speed,
            chart_off,
        )
        cp_kwargs: dict[str, Any] = {
            "offset_ms": chart_off,
            "note_speed": self.cfg.game.note_speed,
        }
        try:
            cp_sig = inspect.signature(ChartPlayer)
            accepts_humanize = "humanize_enabled" in cp_sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in cp_sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_humanize = True
        if accepts_humanize:
            cp_kwargs.update(
                humanize_enabled=bool(getattr(self.cfg.play, "chart_humanize_enabled", False)),
                humanize_count=int(getattr(self.cfg.play, "chart_humanize_count", 8) or 0),
                humanize_min_ms=float(getattr(self.cfg.play, "chart_humanize_min_ms", 28.0)),
                humanize_max_ms=float(getattr(self.cfg.play, "chart_humanize_max_ms", 42.0)),
            )
        player = ChartPlayer(
            chart,
            self.geometry,
            self.cfg.play.vision,
            self.cfg.play.touch,
            self.touch,
            **cp_kwargs,
        )
        is_android_local = str(getattr(self.cfg.device, "backend", "")).strip().lower() == "android_local"
        priority_ctx = contextlib.nullcontext() if is_android_local else raised_thread_priority()
        run_kwargs: dict[str, Any] = {
            "stop": stop,
            "max_duration_s": max_duration_s,
            "idle_timeout_s": idle_timeout_s,
            "pause_template": self.guard_template,
            "guard_lost_s": (
                max(3.5, self.cfg.play.guard_lost_s) if is_android_local else max(1.5, self.cfg.play.guard_lost_s)
            ),
            "check_life_zero": use_life_guard,
        }
        if is_android_local:
            run_kwargs.update(
                raise_visual_priority=False,
                post_lock_yield_s=0.016,
                disable_gc=True,
            )
        with priority_ctx:
            cstats = player.run(
                self.source,
                **run_kwargs,
            )
            self.last_fps = cstats.fps or None
            estats = ExecStats(
                sent=cstats.actions_sent,
                batches=cstats.frames,
                missed=cstats.actions_skipped_late,
                max_late_ms=cstats.max_late_ms,
                mean_late_ms=cstats.mean_late_ms,
            )
            return PlayOutcome(
                stats=estats,
                offset_ms=chart_off,
                chart_stats=cstats,
                actual_method="chart",
            )

    def play(
        self,
        stop: threading.Event | None = None,
        *,
        song_name: str | None = None,
        difficulty: str | None = None,
        level: int | None = None,
        live_mode: str = "solo",
        check_life_zero: bool | None = None,
        preloaded_chart: Chart | None = None,
        max_duration_s: float = 240.0,
        idle_timeout_s: float = 25.0,
    ) -> PlayOutcome:
        """按配置执行打歌：``chart`` 模式优先看谱并自动回退纯视觉，否则使用实时视觉检测。"""
        pm = str(getattr(self.cfg.game, "play_method", "vision") or "vision").strip().lower()
        mode = str(getattr(self.cfg.play, "mode", "vision") or "vision").strip().lower()
        if pm == "chart" or mode == "chart":
            return self.play_chart(
                song_name=song_name,
                difficulty=difficulty or self.cfg.game.difficulty,
                stop=stop,
                max_duration_s=max_duration_s,
                idle_timeout_s=idle_timeout_s,
                level=level,
                live_mode=live_mode,
                check_life_zero=check_life_zero,
                preloaded_chart=preloaded_chart,
            )
        return self.play_vision(stop=stop, max_duration_s=max_duration_s, idle_timeout_s=idle_timeout_s)
