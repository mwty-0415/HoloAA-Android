"""全自动循环编排器 (:class:`Runner`)：选曲 → 开始演出 / 内置 AUTO → 实时视觉打歌 → 读取结算 → 自适应修正 offset。"""

from __future__ import annotations

import inspect
import logging
import re
import threading
import time
from typing import NamedTuple

from . import notify
from .config import AutoTuneParams, Config, parse_ap_s_difficulties, parse_song_list
from .humanize import Humanizer
from .nav.navigator import GameNavigator
from .player.guard import LifeDepleted, PlayInterrupted
from .player.session import PlayOutcome, PlaySession
from .records import PlayResult, RecordStore
from .result_reader import EventRewards, ResultCounts, timing_counts

logger = logging.getLogger(__name__)


class NavigationError(RuntimeError):
    pass


class ScreenFrozen(NavigationError):
    """停在认不出的画面上、画面一直不动。"""


class GameUpdateRequired(ScreenFrozen):
    """游戏需要版本更新。"""


class ServerMaintenance(NavigationError):
    """服务器正在维护中。"""


class DateChangeRelogin(NavigationError):
    """检测到凌晨 4 点跨日变更/退回标题画面并已完成自动重登，通知任务顶层无损续挂。"""


class LbExhausted(Exception):
    """Live Boost 已用完且配置为清完即停。"""


class SongLabel(NamedTuple):
    title: str
    difficulty: str | None = None
    level: int | None = None


class AutoTune:
    """根据每局结算的 FAST / SLOW 比例自动微调 ``offset_ms``。"""

    def __init__(self, params: AutoTuneParams, initial_ms: float = 0.0) -> None:
        self.p = params
        self.offset_ms = max(-params.clamp_ms, min(params.clamp_ms, initial_ms))

    def update(self, counts: ResultCounts) -> float:
        if not self.p.enabled:
            return self.offset_ms
        fast, slow = timing_counts(counts)
        if fast is None or slow is None:
            return self.offset_ms
        total = fast + slow
        if total < self.p.min_samples:
            return self.offset_ms
        ratio = (fast - slow) / total
        if abs(ratio) < self.p.deadband:
            return self.offset_ms
        # FAST 偏多说明点击偏早，应增大 offset_ms（延后点击）；SLOW 偏多则减小 offset_ms
        delta = max(-self.p.max_step_ms, min(self.p.max_step_ms, ratio * self.p.gain_ms))
        self.offset_ms = max(-self.p.clamp_ms, min(self.p.clamp_ms, self.offset_ms + delta))
        logger.info(
            "AutoTune：FAST=%d, SLOW=%d (%+.0f%%) -> 修正 %+.1fms，当前累计学习偏移 %+.1fms",
            fast,
            slow,
            ratio * 100,
            delta,
            self.offset_ms,
        )
        return self.offset_ms


class Runner:
    def __init__(
        self,
        cfg: Config,
        nav: GameNavigator,
        session: PlaySession,
        store: RecordStore,
        stop: threading.Event | None = None,
    ) -> None:
        self.cfg = cfg
        self.nav = nav
        self.session = session
        self.store = store
        self.stop = stop or threading.Event()
        self.autotune = AutoTune(cfg.play.autotune, session.learned_offset_ms)
        self.humanizer = Humanizer(cfg.play.humanize)
        self.notified: bool = False
        self.last_event_rewards: EventRewards | None = None
        self.last_ap_s_summary: str = ""
        self._song_cursor: int = 0
        self._pickup_override_logged: bool = False

    def _notify_safe(self, event: str, title: str, text: str) -> None:
        """按 cfg.notify.events 安全发送推送：捕获 NotifyError 避免影响任务结果，并标记避免 cli.py 重复发。"""
        ncfg = self.cfg.notify
        if not ncfg.channel.strip() or not ncfg.target.strip():
            return
        events = {e.strip().lower() for e in ncfg.events.split(",") if e.strip()}
        if event.strip().lower() not in events:
            return
        self.notified = True
        try:
            notify.send(ncfg, event, title, text)
        except notify.NotifyError as e:
            logger.warning("发送推送失败：%s", e)

    def _maybe_humanize_rest(self, live_elapsed_s: float) -> None:
        humanizer = getattr(self, "humanizer", None)
        if humanizer is None or self.stop.is_set():
            return
        rest_s = humanizer.after_play(live_elapsed_s)
        if rest_s > 0:
            logger.info("拟人化局间休息 %.1f 秒...", rest_s)
            self._sleep(rest_s)

    def _sleep(self, seconds: float) -> None:
        if self.stop.wait(seconds):
            raise NavigationError("已停止")

    def _next_song_choice(self) -> tuple[str | None, bool]:
        """按 ``loop.song_mode`` 与 ``loop.song_list / loop.song`` 解析下一局曲名（歌单自动轮询）及是否随机。"""
        loop = self.cfg.loop
        if loop.song_mode == "random":
            return None, True
        songs = parse_song_list(loop.song_list or loop.song)
        if songs:
            chosen = songs[self._song_cursor % len(songs)]
            self._song_cursor += 1
            return chosen, False
        return None, bool(loop.random_each)

    def _execute_live(
        self,
        *,
        song: str | None,
        difficulty: str,
        random_each: bool,
        live_mode: str,
        multi_pickup: bool | None = None,
        fallback_title: str | None = None,
    ) -> tuple[PlayOutcome | None, ResultCounts, str]:
        """从编队确认页（或自动选曲后）开始并完成单局演出，返回 ``(outcome, counts, title)``。"""
        loop = self.cfg.loop
        game = self.cfg.game
        use_pickup = loop.multi_pickup if multi_pickup is None else bool(multi_pickup)

        (title, diff, lv), used_cost = self.nav.start_live(
            song=song,
            difficulty=difficulty,
            random_each=random_each,
            boost_cost="auto" if game.lb_auto else game.lb_cost,
            auto_live=loop.auto_live,
            live_mode=live_mode,
            multi_pickup=use_pickup,
        )
        if (not title or title == "未知曲目") and fallback_title:
            title = fallback_title
        if (not title or title == "未知曲目") and song:
            title = song
        use_auto = loop.auto_live and getattr(self.nav, "last_auto_live", loop.auto_live)
        cost_desc = "保持游戏设置" if (not game.lb_auto and game.lb_cost is None) else str(used_cost)
        mode_desc = {
            "multi_grade": "共同演出(GRADE)",
            "multi_party": "共同演出(组排)",
        }.get(live_mode, "个人演出(SOLO)")
        logger.info(
            "开始演出[%s]：%s [%s%s] (消耗演出能量=%s, AUTO=%s)",
            mode_desc,
            title,
            diff.upper(),
            f" Lv.{lv}" if lv else "",
            cost_desc,
            use_auto,
        )

        outcome: PlayOutcome | None = None
        if use_auto:
            self.nav.wait_auto_live_finish()
        else:
            play_fn = self.session.play
            try:
                sig = inspect.signature(play_fn)
                has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                accepts_song = "song_name" in sig.parameters or has_varkw
                accepts_level = "level" in sig.parameters or has_varkw
                accepts_live_mode = "live_mode" in sig.parameters or has_varkw
            except (TypeError, ValueError):
                accepts_song = False
                accepts_level = False
                accepts_live_mode = False
            for attempt in range(loop.play_retries + 1):
                try:
                    play_kwargs: dict[str, object] = {"stop": self.stop}
                    if accepts_song:
                        play_kwargs["song_name"] = title
                        play_kwargs["difficulty"] = diff
                    if accepts_level:
                        play_kwargs["level"] = lv
                    if accepts_live_mode:
                        play_kwargs["live_mode"] = live_mode
                    outcome = play_fn(**play_kwargs)
                    break
                except LifeDepleted as e:
                    if attempt >= loop.play_retries:
                        logger.warning("演奏中途生命值耗尽（%s），等待进入结算或终止", e)
                        break
                    logger.warning("第 %d 次生命值耗尽（%s），暂停重试", attempt + 1, e)
                    self.nav.retry_live()
                except PlayInterrupted as e:
                    logger.warning("演奏中断：%s", e)
                    break

        counts = self.nav.read_result()
        logger.info("结算结果：%s", counts.summary())

        used_chart = outcome is not None and getattr(outcome, "actual_method", "vision") == "chart"
        if not use_auto:
            if used_chart:
                logger.info(
                    "看谱模式采用独立基准偏移 (%+.1fms)，跳过视觉 AutoTune 更新（视觉 learned_offset 保持 %+.1fms）",
                    getattr(outcome, "offset_ms", 0.0) if outcome is not None else 0.0,
                    self.session.learned_offset_ms,
                )
            else:
                new_off = self.autotune.update(counts)
                self.session.learned_offset_ms = new_off
                if self.store is not None:
                    self.store.learned_offset_ms = new_off

        self.nav.leave_result()
        ev = getattr(self.nav, "last_event_rewards", None)
        self.last_event_rewards = ev
        if ev is not None and ev.has_any:
            logger.info("活动奖励：%s", ev.summary())

        recorded_method = "auto_ticket" if use_auto else ("chart" if used_chart else "vision")
        recorded_offset = (
            getattr(outcome, "offset_ms", self.session.offset_ms)
            if outcome is not None
            else self.session.offset_ms
        )
        self.store.append(
            PlayResult(
                ts=time.time(),
                title=title,
                difficulty=diff,
                method=recorded_method,
                counts=counts,
                offset_ms=recorded_offset,
                learned_offset_ms=self.session.learned_offset_ms,
                max_late_ms=outcome.stats.max_late_ms if outcome else 0.0,
                sent=outcome.stats.sent if outcome else 0,
                live_mode=live_mode,
                event_pt_gained=ev.pt_gained if ev else None,
                event_pt_total=ev.pt_total if ev else None,
                event_badges_gained=ev.badges_gained if ev else None,
                event_badges_held=ev.badges_held if ev else None,
            )
        )
        return outcome, counts, title

    def run_once(self) -> tuple[PlayOutcome | None, ResultCounts]:
        """执行单局演出：选曲 → 开始 → 实时视觉打歌（或等内置 AUTO 结束）→ 读取结算与活动奖励并离开。"""
        loop = self.cfg.loop
        game = self.cfg.game
        song, random_each = self._next_song_choice()
        if (
            game.live_mode in ("multi_grade", "multi_party")
            and loop.multi_pickup
            and (song is not None or random_each)
            and not self._pickup_override_logged
        ):
            logger.info(
                "共同演出当前已开启「Pickup」开关，选曲时将优先点击 Pickup；"
                "如需在共同演出使用指定曲名或随机选曲，请关闭「共同演出 Pick」开关"
            )
            self._pickup_override_logged = True
        outcome, counts, _ = self._execute_live(
            song=song,
            difficulty=loop.difficulty,
            random_each=random_each,
            live_mode=game.live_mode,
            multi_pickup=loop.multi_pickup,
        )
        return outcome, counts

    def run_ap_s(self) -> int:
        """补 AP / S 专用循环：自动扫描选曲列表，识别未达成完美 (AP) 或 S 评级的曲目并进入补打。"""
        loop = self.cfg.loop
        game = self.cfg.game
        target_mode = (loop.ap_s_target or "both").lower()
        require_ap = target_mode in ("both", "ap")
        require_s = target_mode in ("both", "s")
        difficulties = parse_ap_s_difficulties(loop.ap_s_difficulties)
        max_retries = max(1, int(loop.ap_s_max_retries or 2))

        mode_label = {"both": "补 AP + S", "ap": "仅补 AP（完美）", "s": "仅补 S 评级"}.get(target_mode, target_mode)
        cost_label = "自动" if game.lb_auto else ("保持设置" if game.lb_cost is None else str(game.lb_cost))
        logger.info(
            "启动补 AP/S 任务：目标=%s，难度=%s，单曲最多尝试=%d次，单局能耗=%s，游戏内筛选加速=%s",
            mode_label,
            ",".join(d.upper() for d in difficulties),
            max_retries,
            cost_label,
            "开启" if loop.ap_s_use_filter else "关闭",
        )
        if require_ap and loop.auto_live:
            logger.warning("提示：游戏内置 AUTO 无法获得完美 (AP) 标记，补 AP 建议使用「看谱打歌」或「实时视觉自动打歌」")

        completed = 0
        ap_hits = 0
        errors = 0
        attempts: dict[tuple[str, str], int] = {}
        finished_diffs: set[str] = set()
        stats: dict[str, int] = {"skipped_satisfied": 0, "skipped_max_retries": 0}
        all_scanned = False

        self.nav.ensure_in_game()

        try:
            while loop.runs == 0 or completed < loop.runs:
                if self.stop.is_set():
                    break
                try:
                    target = self.nav.select_next_ap_s_song(
                        difficulties=difficulties,
                        require_ap=require_ap,
                        require_s=require_s,
                        attempts=attempts,
                        max_retries=max_retries,
                        use_filter=loop.ap_s_use_filter,
                        finished_diffs=finished_diffs,
                        stats=stats,
                    )
                    if target is None:
                        all_scanned = True
                        break

                    norm_title = re.sub(r"\s+", "", target.title).lower()
                    song_key = (norm_title, target.difficulty)
                    attempts[song_key] = attempts.get(song_key, 0) + 1

                    live_t0 = time.monotonic()
                    _, counts, played_title = self._execute_live(
                        song=None,
                        difficulty=target.difficulty,
                        random_each=False,
                        live_mode="solo",
                        fallback_title=target.title,
                    )
                    live_elapsed = time.monotonic() - live_t0
                    completed += 1
                    errors = 0
                    if counts.is_all_perfect:
                        ap_hits += 1
                    logger.info(
                        "补 AP/S 第 %d%s 局结束：《%s》[%s]（本局 AP=%s，得分=%s）",
                        completed,
                        f"/{loop.runs}" if loop.runs else "",
                        played_title,
                        target.difficulty.upper(),
                        "是" if counts.is_all_perfect else "否",
                        counts.score if counts.score is not None else "未知",
                    )
                    if not self.stop.is_set() and (loop.runs == 0 or completed < loop.runs):
                        self._maybe_humanize_rest(live_elapsed)
                except LbExhausted as e:
                    logger.info("演出能量耗尽（%s），停止补 AP/S", e)
                    break
                except ServerMaintenance:
                    raise
                except DateChangeRelogin as e:
                    if self.stop.is_set():
                        break
                    logger.info("补 AP/S 跨日自动重登完成，准备无缝续挂：%s", e)
                    self.nav._ap_s_filter_applied = False
                    self._sleep(1.5)
                    continue
                except NavigationError as e:
                    if self.stop.is_set():
                        break
                    errors += 1
                    logger.error("补 AP/S 导航/运行异常 (%d/%d)：%s", errors, loop.max_errors, e)
                    if loop.max_errors > 0 and errors >= loop.max_errors:
                        self._notify_safe("error", "HoloDreams-Auto 补 AP/S 异常停止", str(e))
                        raise
                    self._sleep(3.0)
        finally:
            if not self.stop.is_set() and getattr(self.nav, "_ap_s_filter_applied", False):
                self.nav.clear_song_clear_filter()

        done_reason = "全部目标难度曲目已扫描完毕" if all_scanned else (
            f"已达到最大局数上限 {loop.runs}" if loop.runs and completed >= loop.runs else "任务已结束"
        )
        summary = (
            f"{done_reason}：共补打 {completed} 局"
            f"（本轮打出 AP {ap_hits} 局，跳过已达标 {stats['skipped_satisfied']} 首，"
            f"达单曲上限跳过 {stats['skipped_max_retries']} 首）"
        )
        self.last_ap_s_summary = summary
        logger.info("补 AP/S 完成：%s", summary)
        if not self.stop.is_set():
            self._notify_safe("done", "HoloDreams-Auto 补 AP/S 完成", summary)
        return completed

    def run(self) -> int:
        """运行循环，返回成功完成的局数。"""
        loop = self.cfg.loop
        if loop.ap_s_target:
            return self.run_ap_s()
        completed = 0
        errors = 0

        self.nav.ensure_in_game()

        while loop.runs == 0 or completed < loop.runs:
            if self.stop.is_set():
                break
            try:
                live_t0 = time.monotonic()
                _, counts = self.run_once()
                live_elapsed = time.monotonic() - live_t0
                completed += 1
                errors = 0
                logger.info("已完成 %d%s 局演出", completed, f"/{loop.runs}" if loop.runs else "")
                ev = self.last_event_rewards
                reached: list[str] = []
                if loop.target_event_pt > 0 and ev is not None and ev.pt_total is not None and ev.pt_total >= loop.target_event_pt:
                    reached.append(f"累计活动Pt {ev.pt_total} >= 目标 {loop.target_event_pt}")
                if (
                    loop.target_event_badges > 0
                    and ev is not None
                    and ev.badges_held is not None
                    and ev.badges_held >= loop.target_event_badges
                ):
                    reached.append(f"持有活动徽章 {ev.badges_held} >= 目标 {loop.target_event_badges}")
                if reached:
                    reason = "，".join(reached)
                    logger.info("已达成活动目标（%s），停止打歌（共完成 %d 局）", reason, completed)
                    self._notify_safe("done", "HoloDreams-Auto 活动目标已达成", f"{reason}（共完成 {completed} 局）")
                    break
                if loop.target_score > 0:
                    if counts.score is not None and counts.score >= loop.target_score:
                        logger.info(
                            "已达成刷分目标：本局得分 %d >= 目标 %d，停止刷分（共完成 %d 局）",
                            counts.score,
                            loop.target_score,
                            completed,
                        )
                        self._notify_safe(
                            "done",
                            "HoloDreams-Auto 刷分目标已达成",
                            f"本局得分 {counts.score} >= 目标 {loop.target_score}（共完成 {completed} 局）",
                        )
                        break
                    logger.info(
                        "本局得分 %s < 刷分目标 %d，继续下一局",
                        counts.score if counts.score is not None else "未知",
                        loop.target_score,
                    )
                if loop.runs == 0 or completed < loop.runs:
                    self._maybe_humanize_rest(live_elapsed)
            except LbExhausted as e:
                if loop.clear_boost:
                    logger.info("演出能量已清空（%s），清体力任务完成", e)
                    self._notify_safe("done", "HoloDreams-Auto 清体力完成", f"共完成 {completed} 局演出")
                else:
                    logger.info("%s，停止运行", e)
                break
            except ServerMaintenance:
                raise
            except DateChangeRelogin as e:
                if self.stop.is_set():
                    break
                logger.info("跨日自动重登完成，准备无缝继续下一局：%s", e)
                self._sleep(1.5)
                continue
            except NavigationError as e:
                if self.stop.is_set():
                    break
                errors += 1
                logger.error("导航/运行异常 (%d/%d)：%s", errors, loop.max_errors, e)
                if loop.max_errors > 0 and errors >= loop.max_errors:
                    self._notify_safe("error", "HoloDreams-Auto 异常停止", str(e))
                    raise
                self._sleep(3.0)
        return completed
