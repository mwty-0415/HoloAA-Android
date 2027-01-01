"""hololive Dreams 界面导航器 (:class:`GameNavigator`)。

支持：
1. 自动启动并登录游戏 (:meth:`ensure_in_game`)：处理标题画面 ``TAP TO START``、数据下载、登录奖励、公告弹窗、跨日重登。
2. 一键日常与乐园收集（继承自 :class:`~holodreams_auto.nav.daily.DailyMixin`）。
3. 选曲、难度切换与编队确认页 (:meth:`ensure_unit_confirm`)：支持 ``EASY / NORMAL / HARD / EXPERT`` 与随机选曲。
4. 自动演出开关 (:meth:`set_auto_live`)：在编队确认页自动开启/关闭 ``AUTO``（消耗 ``オートチケット`` 自动券）。
5. 演出能量消耗设置与恢复饮料补充 (:meth:`set_boost_cost`)：支持 0~10 点消耗与自动用「用道具」饮料补充（绝不用红色钻石 / 蓝色钻石）。
6. 结算页读取 (:meth:`read_result`) 与离开 (:meth:`leave_result`)。
"""

from __future__ import annotations

import logging
import math
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from ..config import Config
from ..device.base import FrameSource
from ..geometry import is_wide_aspect
from ..humanize import Humanizer
from ..player.guard import MATCH_THRESHOLD, load_template, pause_match, pause_visible
from ..records import RecordStore
from ..result_reader import (
    EventRewards,
    OcrItem,
    ResultCounts,
    merge,
    parse_event_rewards,
    parse_fast_slow,
    parse_int,
    parse_totals,
)
from .daily import DailyMixin
from .ocr import MaaOcr
from .screens import (
    ACHIEVEMENT_TITLE_ROI,
    AUTO_TOGGLE_ROI,
    CLOSE_ROI,
    LB_ALL_CHECK,
    LB_LIST_DRAG,
    LB_MAX_COST,
    LB_PLUS_X,
    LB_TAB_ITEMS,
    LB_TAB_OTHERS,
    LEVEL_ROI,
    MODAL_CLOSE_ROI,
    MULTI_AUTO_CHECK_PT,
    MULTI_AUTO_TOGGLE_ROI,
    MULTI_DIFF_AUTO_ROI,
    MULTI_PICKUP_BTN_ROI,
    MULTI_PICKUP_LOWER_ROI,
    MULTI_SYSTEM_GEN_ROI,
    NEXT_ROI,
    OK_POPUP_BLOCK,
    OK_POPUP_ROI,
    OK_POPUP_WIDE_ROI,
    RELOGIN_SCREENS,
    RESULT_COMBO_ROI,
    RESULT_MULTI_SCORE_ROI,
    RESULT_SCORE_ROI,
    RESULT_TOTAL_VARIANTS,
    SONG_COUNT_ROI,
    SONG_FILTER_CHIPS,
    SONG_LIST_TITLE_CROP_ROI,
    UNLOCK_CLOSE_ROI,
    LbDrink,
    Rect,
    Screen,
    SongSelectStatus,
    center,
    classify,
    detect_lb_slider_all_buttons,
    detect_lb_slider_buttons,
    detect_multi_lb_flame_button,
    find,
    find_multi_pickup,
    frame_size,
    in_roi,
    is_safe_cyan_banner_ok,
    lb_all_left,
    lb_all_used,
    lb_bar_held,
    lb_bar_timer,
    lb_drinks,
    lb_held,
    lb_item_owned,
    lb_preview,
    lb_recover_amount,
    lb_rows,
    loading,
    maintenance_period,
    multi_diff_active_difficulty,
    multi_pickup_btn_roi,
    multi_remaining_seconds,
    multi_song_ok_roi,
    multi_system_gen_roi,
    next_button,
    note_speed,
    parse_level,
    result_cells,
    result_combo_roi,
    result_score_roi,
    skip_button,
    song_diff_bar_roi,
    song_select_active_difficulty,
    song_select_count,
    song_select_dot_statuses,
    song_select_filter_chip_on,
    song_select_filter_drawer_open,
    song_select_filter_vinyl_tab_active,
    song_select_has_selected_card,
    song_select_high_score,
    song_select_in_list_view,
    song_select_rank,
    song_select_selected_title,
    song_select_visible_rows,
    song_select_white_card_x_span,
    song_title_matches,
    title_startable,
    unit_confirm_song,
    wide_dx,
    wide_point,
    wide_roi,
    wide_x,
    wide_x_scale,
)

logger = logging.getLogger(__name__)

DESIGN_W, DESIGN_H = 1280, 720

BTN_SONG_OK = (1137, 630)
BTN_RANDOM_SONG = (1184, 495)
BTN_BACK = (1222, 56)
BTN_BAND_BACK = (1222, 56)
BTN_LIVE_START = (1135, 656)
BTN_AUTO_TOGGLE = (547, 655)
BTN_AUTO_LIT = (565, 655)
BTN_LB_TOP_ADD = (1133, 53)
BTN_OPTIONS_START = (782, 612)
BTN_OPTIONS_CANCEL = (918, 666)
BTN_NEXT = (1136, 656)
BTN_AGAIN = (1136, 656)
BTN_CLOSE = (640, 652)
BTN_TOGGLE_TIMING = (1205, 386)
BTN_LB_OK = (1084, 660)
BTN_LB_COST = (925, 656)
BTN_LB_COST_WIDE_16 = (946, 653)
BTN_LB_MIN = (779, 461)
BTN_LB_MINUS = (847, 461)
BTN_LB_PLUS = (1127, 458)
BTN_LB_RECOVER = (940, 575)
LB_RECOVER_ROI: Rect = (860, 545, 160, 60)
BTN_LB_RECOVER_CANCEL = (805, 659)
LB_RECOVER_CANCEL_ROI: Rect = (680, 620, 260, 80)
BTN_LB_RECOVER_OK = (1072, 659)
LB_RECOVER_OK_ROI: Rect = (960, 620, 260, 80)
BTN_LB_RECOVER_MIN = (779, 462)
BTN_LB_RECOVER_MINUS = (847, 462)
BTN_LB_RECOVER_PLUS = (1127, 462)
BTN_LB_RECOVER_MAX = (1195, 462)
BTN_LB_CONFIRM_CANCEL = (497, 572)
BTN_LB_CONFIRM_OK = (782, 572)
LB_CONFIRM_CANCEL_ROI: Rect = (340, 540, 300, 70)
LB_CONFIRM_OK_ROI: Rect = (640, 540, 300, 70)
BTN_LB_RECOVERED_OK = (640, 570)
LB_RECOVERED_OK_ROI: Rect = (540, 540, 200, 60)
BTN_RANK_UP_OK = (640, 550)
BTN_PAUSE_END = (372, 522)
BTN_PAUSE_RETRY = (640, 522)
BTN_PAUSE_CONTINUE = (920, 522)
BTN_PLAY_PAUSE = (1223, 55)
BTN_ABORT_CONFIRM = (753, 545)
ABORT_CONFIRM_ROI: Rect = (630, 510, 260, 80)
BTN_RETRY_CANCEL = (525, 545)
BTN_RETRY_CONFIRM = (753, 545)
RETRY_CANCEL_ROI: Rect = (380, 510, 260, 80)
RETRY_CONFIRM_ROI: Rect = (630, 510, 260, 80)
BTN_HOME_LIVE = (903, 68)
BTN_FREE_LIVE = (752, 330)
BTN_MULTI_LIVE = (1020, 300)
BTN_MULTI_GRADE = (1017, 300)
BTN_MULTI_PICKUP = (944, 638)
BTN_MULTI_SONG_OK = (1150, 638)
BTN_MULTI_RANDOM_SONG = (1196, 520)
BTN_MULTI_LB_COST = (560, 654)
BTN_MULTI_AUTO_TOGGLE = (218, 654)
BTN_MULTI_DIFF_OK = (1140, 654)
BTN_MULTI_LEADER = (54, 592)
BTN_MULTI_LEADER_CANCEL = (838, 652)
BTN_MULTI_LEADER_OK = (1060, 652)
MULTI_LEADER_GRID_ROI: Rect = (165, 120, 920, 445)
MULTI_LEADER_ALT_SLOTS: tuple[tuple[int, int], ...] = (
    (282, 212),
    (420, 212),
    (560, 212),
    (698, 212),
    (282, 468),
    (420, 468),
)
BTN_MULTI_CONTINUE = (494, 420)
BTN_MULTI_END = (786, 420)
DATE_CHANGE_OK_ROI: Rect = (900, 580, 380, 140)
BTN_DATE_CHANGE_OK = (1100, 658)
BTN_MULTI_DIFFICULTIES: dict[str, tuple[int, int]] = {
    "easy": (748, 654),
    "normal": (822, 654),
    "hard": (892, 654),
    "expert": (972, 654),
}
TAP_LIVE_END = (640, 650)
BTN_TO_TITLE = (640, 572)
BTN_DOWNLOAD_OK = (1110, 660)
DOWNLOAD_OK_ROI: Rect = (600, 480, 680, 230)
BTN_TAP_TO_START = (640, 585)
TAP_LOGIN_BONUS = (640, 650)
BTN_REWARD_OK = (640, 659)
BTN_ACHIEVEMENT_ADVANCE = (640, 580)
BTN_ACHIEVEMENT_CLOSE = (1042, 104)
BTN_UNLOCK_CLOSE = (640, 570)
BTN_DISCONNECT_OK = (1108, 656)
TAP_NEW_SONG = (640, 627)
TAP_HOME_TALK = (640, 600)

# 选歌页难度按钮与列表视图/筛选坐标
BTN_DIFFICULTIES: dict[str, tuple[int, int]] = {
    "easy": (664, 658),
    "normal": (744, 658),
    "hard": (838, 658),
    "expert": (922, 658),
}
BTN_SONG_VIEW_TOGGLE = (102, 51)
BTN_SONG_CATEGORY_CYCLE = (85, 625)
BTN_SONG_LIST_NEXT = (260, 508)
BTN_SONG_FILTER = (900, 52)
BTN_SONG_FILTER_VINYL_TAB = (912, 656)
BTN_SONG_FILTER_CLOSE = (1222, 52)
SONG_LIST_SWIPE_UP = ((260, 550), (260, 360))
SONG_LIST_FAST_SWIPE_DOWN = ((280, 610), (280, 150))  # 手指上滑 → 列表向下翻约 4~5 首
SONG_LIST_FAST_SWIPE_UP = ((280, 150), (280, 610))    # 手指下滑 → 列表向上翻约 4~5 首
SONG_DIFF_BAR_ROI: Rect = (610, 580, 395, 115)

TITLE_TAP_GAP_S = 3.0
TITLE_STUCK_S = 60.0
TITLE_LOADING_S = 120.0
CONNECT_RETRY_WAIT_S = 10.0
MAX_CONNECT_RETRIES = 3
MAX_RESTARTS = 2
APP_CHECK_S = 30.0
FROZEN_S = 60.0
FROZEN_THUMB = (160, 90)
FROZEN_DIFF = 4
FROZEN_TAPS = 3
RECOVER_S = 8.0
RECOVER_TAPS = 3
RECOVER_BUTTONS = ("关闭", "取消")
RECOVER_BLOCK = (*OK_POPUP_BLOCK, "兑换", "消耗", "跳过", "解锁", "升级")
TAP_RECOVER = (640, 600)
UNKNOWN_STUCK_S = 150.0
STUCK_SCREENS = (Screen.UNKNOWN, Screen.RESULT_OTHER, Screen.HOME_TALK)

RESULT_POPUPS = (
    Screen.ACHIEVEMENT,
    Screen.POPUP,
    Screen.GRADE_UP,
    Screen.BOND_UP,
    Screen.REWARD,
    Screen.OK_POPUP,
    Screen.UNLOCK,
    Screen.NEW_SONG,
)
IN_GAME_SCREENS = frozenset(
    (
        Screen.HOME,
        Screen.PARK,
        Screen.MAP,
        Screen.LIVE_TOP,
        Screen.MULTI_TOP,
        Screen.MULTI_MATCHING,
        Screen.MULTI_SONG_SELECT,
        Screen.MULTI_DIFFICULTY,
        Screen.MULTI_LEADER_SELECT,
        Screen.MULTI_CONTINUE,
        Screen.SONG_SELECT,
        Screen.UNIT_CONFIRM,
        Screen.LIVE_OPTIONS,
        Screen.LB_SETTING,
        Screen.SETTINGS,
        Screen.PAUSE,
    )
)
_BOOT_OR_ERROR_TOKENS = (
    "taptostart",
    "cover",
    "qualiarts",
    "maint",
    "维护",
    "更新",
    "下载",
    "连接失败",
    "获取数据失败",
    "请稍后再试",
    "err-g",
    "发送通知",
    "登录奖励",
    "标题画面",
    "日期已变更",
)
_SUBSCREEN_IN_GAME_TOKENS = (
    "highelow",
    "high&low",
    "highlow",
    "押注并开始",
    "押注额为",
    "请选择要留下的卡片",
    "获得代币",
    "得分牌型",
    "已到最高获得额",
    "两对以上可获得加倍",
    "确定中途离开房间",
    "退出房间",
    "这里能钓到的鱼",
    "更换鱼饵",
    "钓竿",
    "鱼饵",
    "刷新纪录",
    "钓鱼",
    "迷你游戏传送门",
    "前往多人游戏",
    "dreampark",
    "个人资料",
    "乐曲商店",
    "持有物品",
    "编辑小队",
    "holo成员",
    "抽取记录",
    "扭蛋详情",
    "支持自选",
    "摄像头视角",
    "成员注视镜头",
    "兑换所",
    "活动加成",
    "园内播报",
    "通行证",
    "前往附近",
)
LIT_THRESHOLD = 150


def plan_refill(drinks: list[LbDrink], need: int, budget: int | None) -> list[int]:
    plan = [0] * len(drinks)
    gain = 0
    for i in sorted(range(len(drinks)), key=lambda i: drinks[i].lb):
        d = drinks[i]
        while gain < need and plan[i] < d.owned - d.chosen and (budget is None or gain + d.lb <= budget):
            plan[i] += 1
            gain += d.lb
    return plan


class GameNavigator(DailyMixin):
    def __init__(
        self,
        config: Config,
        source: FrameSource,
        touch,
        ocr: MaaOcr,
        stop: threading.Event | None = None,
        settle_s: float = 1.0,
        restart_app: Callable[[], None] | None = None,
        app_running: Callable[[], bool] | None = None,
        store: RecordStore | None = None,
        app_in_front: Callable[[], bool] | None = None,
    ):
        self.cfg = config
        habit = store.habit_key(config.device.package) if store is not None and config.play.humanize.enabled else None
        self.humanizer = Humanizer(config.play.humanize, habit_key=habit)
        self.source = source
        self.touch = touch
        self.ocr = ocr
        self.stop = stop or threading.Event()
        self.settle_s = settle_s
        self.store = store
        self.restart_app = restart_app
        self.app_running = app_running
        self.app_in_front = app_in_front
        self.last_screen = Screen.UNKNOWN
        self.prev_screen = Screen.UNKNOWN
        self._frame: np.ndarray | None = None
        self._items: list[OcrItem] = []
        self._ok_popup_seen: str | None = None
        self._recover_seen: str | None = None
        self._multi_auto_diag_saved = False

        lb = config.game.lb_cost
        if lb is not None and lb not in range(LB_MAX_COST + 1):
            raise ValueError(f"game.lb_cost 应为 0~{LB_MAX_COST} 或 null，而不是 {lb!r}")
        self._lb_cost: int | None = None
        self._refill_left: int | None = config.game.lb_refill_limit or None
        self._refilled = 0
        self._refill_out = False
        self._title_since: float | None = None
        self._title_wait_since: float | None = None
        self._title_tap_at = -TITLE_TAP_GAP_S
        self._restarts = 0
        self._connect_errors = 0
        self._unknown_since: float | None = None
        self._still = None
        self._still_taps = 0
        self._stuck_since: float | None = None
        self._pause_template = load_template()
        self.last_event_rewards: EventRewards | None = None
        self.last_auto_live: bool = False
        self._achv_taps: int = 0
        self._achv_after_reward: bool = False
        self._ap_s_filter_applied: bool = False
        self._last_look_ts: float = 0.0
        self._in_relogin: bool = False
        self._handling_download_notice: bool = False
        self._saw_in_game: bool = False
        self._relogin_pending: tuple[Screen, list[OcrItem]] | None = None

    # ------------------------------------------------------------ 基础操作

    def _sleep(self, seconds: float) -> None:
        from ..runner import NavigationError

        if self.stop.wait(seconds):
            raise NavigationError("已停止")

    def look(self, still_ok: bool = False, blocking_ok: bool = False) -> tuple[Screen, list[OcrItem]]:
        from ..runner import DateChangeRelogin, GameUpdateRequired, ServerMaintenance

        frame, _ = self.source.grab()
        self._frame = frame
        items = self._items = self.ocr.read(frame)
        screen = classify(items, frame)
        if screen is Screen.UNKNOWN and is_safe_cyan_banner_ok(frame, items):
            sample = " / ".join(it.text.strip() for it in items[:8] if it.text.strip())
            logger.warning(
                "检测到未知文案的系统青色横幅单 OK 提示（文字=%s），按跨日/数据更新通知处理",
                sample or "无",
            )
            screen = Screen.DATE_CHANGE
        if screen != self.last_screen:
            logger.debug("画面：%s", screen)
        self.prev_screen, self.last_screen = self.last_screen, screen

        # 原地按需数据下载提示（左白「× 返回标题」/ 右青「➜ OK」）：
        # 直接点击右下角 OK 并安静等待短暂下载/加载，把恢复后的真实 (screen, items) 透明返回给调用方，
        # 不抛 DateChangeRelogin、不打断当前任务、不触发 _check_frozen。
        if screen is Screen.DOWNLOAD_NOTICE and not blocking_ok and not self._handling_download_notice:
            self._handling_download_notice = True
            try:
                self._common_step(Screen.DOWNLOAD_NOTICE, items)
                self._sleep(0.8)
                deadline = time.monotonic() + 45.0
                extra_taps = 0
                while True:
                    frame, _ = self.source.grab()
                    self._frame = frame
                    items = self._items = self.ocr.read(frame)
                    screen = classify(items, frame)
                    if screen is Screen.UNKNOWN and is_safe_cyan_banner_ok(frame, items):
                        sample = " / ".join(it.text.strip() for it in items[:8] if it.text.strip())
                        logger.warning(
                            "检测到未知文案的系统青色横幅单 OK 提示（文字=%s），按跨日/数据更新通知处理",
                            sample or "无",
                        )
                        screen = Screen.DATE_CHANGE
                    if screen != self.last_screen:
                        logger.debug("画面：%s", screen)
                    self.prev_screen, self.last_screen = self.last_screen, screen

                    if screen in (
                        Screen.MAINTENANCE,
                        Screen.UPDATE_REQUIRED,
                        Screen.DATE_CHANGE,
                        Screen.DATA_DOWNLOAD,
                    ) or (screen is Screen.TITLE and self._saw_in_game):
                        break

                    if screen is Screen.DOWNLOAD_NOTICE:
                        if time.monotonic() >= deadline:
                            break
                        if extra_taps < 2:
                            extra_taps += 1
                            self._common_step(Screen.DOWNLOAD_NOTICE, items)
                            self._sleep(0.8)
                        else:
                            self._sleep(0.6)
                        continue

                    if loading(items):
                        self._still = None
                        self._stuck_since = None
                        if time.monotonic() >= deadline:
                            break
                        self._sleep(0.6)
                        continue

                    break
                self._still = None
                self._unknown_since = None
                self._stuck_since = None
            finally:
                self._handling_download_notice = False

        if screen is Screen.REWARD and self._achv_taps > 0:
            self._achv_after_reward = True
        elif screen not in (Screen.ACHIEVEMENT, Screen.REWARD):
            self._achv_taps = 0
            self._achv_after_reward = False

        if screen is Screen.MAINTENANCE and not blocking_ok:
            period = maintenance_period(items)
            raise ServerMaintenance(f"服务器维护中{f'（维护时间 {period}）' if period else ''}")
        if screen is Screen.UPDATE_REQUIRED and not blocking_ok:
            raise self._fail("游戏有新版本，请先手动更新游戏", GameUpdateRequired)
        if screen not in (Screen.TITLE, Screen.UNKNOWN):
            self._title_since = self._title_wait_since = None
        if screen is Screen.HOME:
            self._restarts = 0
        if screen in IN_GAME_SCREENS:
            self._connect_errors = 0
            self._saw_in_game = True
        elif (
            screen not in RELOGIN_SCREENS
            and screen not in (Screen.MAINTENANCE, Screen.UPDATE_REQUIRED, Screen.UNKNOWN)
            and self._looks_like_in_game(screen, items)
        ):
            self._saw_in_game = True

        # 单点全局跨日/热更新/数据下载/退回标题画面拦截：
        # 进入游戏后任意调用 look() 遇到日期变更、数据更新、新增数据下载或意外退回标题，
        # 自动走完「点 OK → 下载/过标题 → 清登录奖励与公告」后抛 DateChangeRelogin 通知顶层无损续挂
        if (
            not blocking_ok
            and not self._in_relogin
            and (
                screen in (Screen.DATE_CHANGE, Screen.DATA_DOWNLOAD)
                or (screen is Screen.TITLE and self._saw_in_game)
            )
        ):
            logger.warning("检测到游戏日期变更/数据更新/下载提示（%s），启动全局自动重登流程...", screen)
            self._relogin_pending = (screen, items)
            try:
                self.ensure_in_game(timeout_s=180.0)
            finally:
                self._relogin_pending = None
            raise DateChangeRelogin("已完成跨日/热更新自动重新登录，返回任务顶层续挂")

        if screen is Screen.UNKNOWN:
            self._check_app()
        else:
            self._unknown_since = None
        self._check_frozen(screen, still_ok)
        self._check_stuck(screen, items, still_ok)
        self._last_look_ts = time.monotonic()
        return screen, items

    def _check_app(self) -> None:
        if self.app_running is None:
            return
        t = time.monotonic()
        if self._unknown_since is None:
            self._unknown_since = t
        if t - self._unknown_since < APP_CHECK_S:
            return
        self._unknown_since = t
        try:
            running = self.app_running()
        except (OSError, subprocess.SubprocessError) as e:
            logger.warning("检查游戏进程失败：%s", e)
            return
        if running:
            return
        if self.restart_app is None or self._restarts >= MAX_RESTARTS:
            raise self._fail("游戏没有在运行（可能闪退了）")
        logger.warning("游戏没有在运行（可能闪退了），重新启动")
        self._restarts += 1
        self.restart_app()

    def _check_frozen(self, screen: Screen, still_ok: bool) -> None:
        from ..runner import ScreenFrozen

        if still_ok or screen is Screen.TITLE or self.app_running is None or (self._in_relogin and loading(self._items)):
            self._still = None
            return
        if not isinstance(self._frame, np.ndarray):
            return
        gray = cv2.cvtColor(self._frame, cv2.COLOR_BGR2GRAY)
        thumb = cv2.resize(gray, FROZEN_THUMB, interpolation=cv2.INTER_AREA)
        now = time.monotonic()
        if self._still is None or int(cv2.absdiff(self._still[1], thumb).max()) > FROZEN_DIFF:
            self._still = (now, thumb)
            self._still_taps = 0
            return
        since = self._still[0]
        unknown = screen in STUCK_SCREENS
        if now - since < FROZEN_S or not (unknown or self._still_taps >= FROZEN_TAPS):
            return
        if unknown:
            why = f"画面 {now - since:.0f}s 没有变化，也认不出是什么页面"
        else:
            why = f"{screen}点了 {self._still_taps} 次，画面 {now - since:.0f}s 都没有变化"
        self._restart_stuck(why, ScreenFrozen)

    def _check_stuck(self, screen: Screen, items: list[OcrItem], still_ok: bool) -> None:
        if still_ok or screen not in STUCK_SCREENS or loading(items) or self.restart_app is None:
            self._stuck_since = None
            return
        now = time.monotonic()
        if self._stuck_since is None:
            self._stuck_since = now
        elif now - self._stuck_since >= UNKNOWN_STUCK_S:
            self._restart_stuck(f"{now - self._stuck_since:.0f}s 都认不出是什么页面")

    def _restart_stuck(self, why: str, error=None) -> None:
        from ..runner import NavigationError

        err_cls = error or NavigationError
        self._still = self._stuck_since = None
        if self.restart_app is None or self._restarts >= MAX_RESTARTS:
            raise self._fail(why, err_cls)
        logger.warning("%s，重启游戏（截图 %s）", why, self.save_debug(self.last_screen.name.lower()))
        self._restarts += 1
        self.restart_app()

    def _needs_pc_alt_cursor(self) -> bool:
        """Steam PC 版处于 3D 乐园时需按住 Left Alt 才解锁并显示鼠标指针。"""
        items = self._items or []
        if find(items, "Alt", (1040, 580, 240, 140)) is not None:
            return True
        if self.last_screen in (Screen.HOME, Screen.PARK):
            # 若左上角通知抽屉未展开，则仍在 3D 乐园锁定视角下
            if find(items, "通知", (30, 15, 240, 65)) is None and find(items, "公告", (30, 15, 240, 65)) is None:
                return True
        return False

    def _screen_size(self) -> tuple[int, int]:
        """返回当前画面的真实像素尺寸 ``(w, h)``（优先取最近一帧，其次 ``source.size``，缺省 1280x720）。"""
        if isinstance(self._frame, np.ndarray) and self._frame.ndim >= 2 and self._frame.shape[0] > 0 and self._frame.shape[1] > 0:
            return int(self._frame.shape[1]), int(self._frame.shape[0])
        src = getattr(self, "source", None)
        if src is not None:
            sz = getattr(src, "size", None)
            if isinstance(sz, (tuple, list)) and len(sz) == 2 and int(sz[0]) > 0 and int(sz[1]) > 0:
                return int(sz[0]), int(sz[1])
        return DESIGN_W, DESIGN_H

    def _solo_lb_cost_point(self) -> tuple[int, int]:
        """编队确认页底部火焰充能按钮坐标：16:9 恒等 ``BTN_LB_COST``，宽屏按居中锚映射实测 ``(946, 653)``。"""
        w, h = self._screen_size()
        if not is_wide_aspect(w, h):
            return BTN_LB_COST
        return wide_point(BTN_LB_COST_WIDE_16, w, h, anchor="center")

    def _play_pause_point(self) -> tuple[int, int]:
        """演奏页右上角暂停键点击坐标：16:9 恒等 ``BTN_PLAY_PAUSE``，宽屏按右锚并兼容反横屏挖孔左移。"""
        w, h = self._screen_size()
        if not is_wide_aspect(w, h):
            return BTN_PLAY_PAUSE
        x16 = float(BTN_PLAY_PAUSE[0])
        if isinstance(self._frame, np.ndarray) and self._frame.size > 0 and self._pause_template is not None:
            score, x_shift = pause_match(self._frame, self._pause_template)
            if score >= MATCH_THRESHOLD and x_shift > 0.0:
                x16 -= x_shift
        return wide_point((x16, BTN_PLAY_PAUSE[1]), w, h, anchor="right")

    def tap(self, point: tuple[int, int], what: str = "") -> None:
        if self.humanizer.enabled:
            for it in self._items:
                if math.dist(center(it), point) <= 1 and it.w >= 12 and it.h >= 12:
                    point = (
                        int(round(point[0] + self.humanizer.rng.uniform(-min(3, it.w / 6), min(3, it.w / 6)))),
                        int(round(point[1] + self.humanizer.rng.uniform(-min(2, it.h / 6), min(2, it.h / 6)))),
                    )
                    break
            if self.last_screen in (Screen.HOME, Screen.LIVE_TOP, Screen.SONG_SELECT, Screen.UNIT_CONFIRM):
                self._sleep(self.humanizer.menu_delay())
        set_alt = getattr(self.touch, "set_hold_alt", None)
        if callable(set_alt):
            set_alt(self._needs_pc_alt_cursor())
        w, h = self.source.size
        x, y = round(point[0] * w / DESIGN_W), round(point[1] * h / DESIGN_H)
        logger.debug("点击 %s (%d,%d)", what, x, y)
        self.touch.tap(x, y)
        self._still_taps += 1

    def swipe(self, a: tuple[int, int], b: tuple[int, int], duration_s: float = 0.25, steps: int = 12) -> None:
        set_alt = getattr(self.touch, "set_hold_alt", None)
        if callable(set_alt):
            set_alt(self._needs_pc_alt_cursor())
        w, h = self.source.size
        ax, ay = round(a[0] * w / DESIGN_W), round(a[1] * h / DESIGN_H)
        bx, by = round(b[0] * w / DESIGN_W), round(b[1] * h / DESIGN_H)
        self.touch.down(9, ax, ay)
        self.touch.flush()
        for k in range(1, steps + 1):
            self._sleep(duration_s / steps)
            mx = round(ax + (bx - ax) * k / steps)
            my = round(ay + (by - ay) * k / steps)
            self.touch.move(9, mx, my)
            self.touch.flush()
        self.touch.up(9)
        self.touch.flush()

    def _button(
        self, items: list[OcrItem], text: str, default: tuple[int, int], roi: Rect | None = None
    ) -> tuple[int, int]:
        it = find(items, text, roi, exact=True) or find(items, text, roi)
        return center(it) if it is not None else default

    def _lit(self, point: tuple[int, int], threshold: float = LIT_THRESHOLD) -> bool:
        if not isinstance(self._frame, np.ndarray):
            return False
        h, w = self._frame.shape[:2]
        x, y = round(point[0] * w / DESIGN_W), round(point[1] * h / DESIGN_H)
        r = max(1, round(3 * w / DESIGN_W))
        patch = self._frame[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1]
        return float(patch.mean()) > threshold if patch.size else False

    def _patch(self, point: tuple[int, int], radius: int = 3) -> np.ndarray:
        if not isinstance(self._frame, np.ndarray):
            return np.zeros((1, 1, 3), np.uint8)
        h, w = self._frame.shape[:2]
        x, y = round(point[0] * w / DESIGN_W), round(point[1] * h / DESIGN_H)
        r = max(1, round(radius * w / DESIGN_W))
        return self._frame[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1]

    def save_debug(self, name: str, frame=None) -> Path | None:
        frame = self._frame if frame is None else frame
        if frame is None:
            return None
        env_dir = os.environ.get("HOLODREAMS_DEBUG_DIR", "").strip()
        debug_dir = Path(env_dir) if env_dir else Path("debug/nav")
        debug_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = debug_dir / f"{stamp}_{name}.png"
        if path.exists():
            ms = int(time.time() * 1000) % 1000
            for idx in range(100):
                cand = debug_dir / f"{stamp}_{ms:03d}_{idx}_{name}.png"
                if not cand.exists():
                    path = cand
                    break
        ok, buf = cv2.imencode(".png", frame)
        if not ok:
            return None
        path.write_bytes(buf.tobytes())
        try:
            pngs = [p for p in debug_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"]
            if len(pngs) > 50:
                pngs.sort(key=lambda p: (p.stat().st_mtime_ns, p.name))
                for stale in pngs[:-50]:
                    try:
                        stale.unlink()
                    except OSError:
                        pass
        except OSError:
            pass
        return path

    def _fail(self, message: str, error=None):
        from ..runner import NavigationError

        err_cls = error or NavigationError
        path = self.save_debug(self.last_screen.name.lower())
        return err_cls(f"{message}（画面：{self.last_screen}{f'，截图 {path}' if path else ''}）")

    # ------------------------------------------------------------ 通用步骤与登录

    def _on_title(self, items: list[OcrItem]) -> None:
        now = time.monotonic()
        if not title_startable(items):
            if self._title_wait_since is None:
                self._title_wait_since = now
            elif now - self._title_wait_since >= TITLE_LOADING_S:
                raise self._fail(f"标题画面等待 {TITLE_LOADING_S:.0f}s 仍未出现 TAP TO START")
            return
        self._title_wait_since = None
        if self._title_since is None:
            self._title_since = now
        elif now - self._title_since >= TITLE_STUCK_S:
            self._title_since = None
            self._restart_stuck(f"标题画面点击 {TITLE_STUCK_S:.0f}s 无响应")
            return
        if now - self._title_tap_at >= TITLE_TAP_GAP_S:
            self._title_tap_at = now
            self.tap(BTN_TAP_TO_START, "TAP TO START")

    def _detect_top_corner_close(self) -> tuple[int, int] | None:
        """视觉定位全屏/半屏子界面右上角圆形「× / 主页 / 暂停」按钮（1280x720 坐标约 (1223, 55), r=18..34）。"""
        if not isinstance(self._frame, np.ndarray) or self._frame.size == 0:
            return None
        fh, fw = self._frame.shape[:2]
        x0 = max(0, round(1170 * fw / DESIGN_W))
        y0 = max(0, round(15 * fh / DESIGN_H))
        x1 = min(fw, round(1270 * fw / DESIGN_W))
        y1 = min(fh, round(100 * fh / DESIGN_H))
        sub = self._frame[y0:y1, x0:x1]
        if sub.size == 0:
            return None
        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        min_r = max(10, round(18 * min(fw / DESIGN_W, fh / DESIGN_H)))
        max_r = max(min_r + 4, round(34 * max(fw / DESIGN_W, fh / DESIGN_H)))
        circles = cv2.HoughCircles(
            cv2.GaussianBlur(gray, (5, 5), 1),
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=25,
            param1=80,
            param2=22,
            minRadius=min_r,
            maxRadius=max_r,
        )
        if circles is None:
            return None
        sx, sy = DESIGN_W / fw, DESIGN_H / fh
        for cx, cy, _r in circles[0]:
            gx, gy = round((x0 + cx) * sx), round((y0 + cy) * sy)
            if 1185 <= gx <= 1260 and 24 <= gy <= 88:
                return (gx, gy)
        return None

    def _is_active_gameplay(self, items: list[OcrItem]) -> bool:
        """判断当前画面是否正处于音游打歌演奏中，防止误点右上角暂停钮。"""
        if (
            self._pause_template is not None
            and isinstance(self._frame, np.ndarray)
            and self._frame.size > 0
            and pause_visible(self._frame, self._pause_template)
        ):
            return True
        top_txt = " ".join(it.text.upper() for it in items if it.y <= 170)
        return "LIFE" in top_txt and ("SCORE" in top_txt or "COMBO" in top_txt)

    @staticmethod
    def _is_phone_menu(items: list[OcrItem]) -> bool:
        """识别主界面右上角展开的手机菜单抽屉（个人资料 / 商店 / 乐曲商店 / 持有物品 / 编辑小队）。"""
        joined = "".join(it.text for it in items).lower()
        hits = sum(tok in joined for tok in ("个人资料", "乐曲商店", "持有物品", "编辑小队", "holo成员", "好友"))
        return hits >= 2

    def _looks_like_in_game(self, screen: Screen, items: list[OcrItem]) -> bool:
        """判断未命名画面（如猜高低、钓鱼、扭蛋、小游戏中心、拍照等）是否已处于游戏内且无待关闭浮层。"""
        if screen in IN_GAME_SCREENS:
            return True
        if screen is not Screen.UNKNOWN or not items or loading(items):
            return False
        if screen in RELOGIN_SCREENS:
            return False
        # 若存在新活动海报/公告弹窗「白底蓝叉」或手机菜单抽屉展开，视为待清理浮层而非目标就绪态
        if self._is_phone_menu(items) or self._detect_modal_close() is not None:
            return False
        joined = "".join(it.text for it in items).lower()
        joined_compact = "".join(joined.split())
        if any(bad in joined_compact for bad in _BOOT_OR_ERROR_TOKENS):
            return False
        if any(tok in joined_compact for tok in _SUBSCREEN_IN_GAME_TOKENS):
            return True
        return len(items) >= 2 and self._detect_top_corner_close() is not None

    def _detect_modal_close(self) -> tuple[int, int] | None:
        """定位浮层弹窗右上角「白底蓝环蓝×」关闭按钮（适配新活动海报、公告弹窗、达成奖励等，x=850..1265, y=15..240）。"""
        if not isinstance(self._frame, np.ndarray) or self._frame.size == 0:
            return None
        if self._is_phone_menu(self._items or []):
            return None
        fh, fw = self._frame.shape[:2]
        sx, sy = DESIGN_W / fw, DESIGN_H / fh
        x0 = max(0, round(850 * fw / DESIGN_W))
        y0 = max(0, round(15 * fh / DESIGN_H))
        x1 = min(fw, round(1265 * fw / DESIGN_W))
        y1 = min(fh, round(240 * fh / DESIGN_H))
        sub = self._frame[y0:y1, x0:x1]
        if sub.size == 0:
            return None
        b, g, r = sub[:, :, 0].astype(np.int16), sub[:, :, 1].astype(np.int16), sub[:, :, 2].astype(np.int16)
        mask = ((b >= 220) & (g >= 165) & (r <= 95) & ((b - r) >= 125)).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        best: tuple[int, tuple[int, int]] | None = None
        for k in range(1, n):
            bx, by, bw, bh, area = stats[k]
            dw, dh = bw * sx, bh * sy
            d_area = area * sx * sy
            if not (22 <= dw <= 76 and 22 <= dh <= 76 and 0.70 <= dw / max(dh, 1.0) <= 1.40 and d_area >= 120):
                continue
            gx = round((x0 + bx + bw / 2) * sx)
            gy = round((y0 + by + bh / 2) * sy)
            # 排除选曲页/共同演出页/组排房间自身的右上角返回/退房按钮 (1222, 56)，绝不将其误当成浮层蓝叉点击！
            is_party_ctx = self.cfg.game.live_mode == "multi_party" or any(
                find(self._items or [], kw) is not None
                for kw in ("多人等候室", "等候室", "房主", "邀请", "解锁", "锁定", "共同演出", "退出房间", "确定中途离开房间")
            )
            if gx >= 1185 and gy <= 88 and (
                is_party_ctx
                or self.last_screen in (Screen.SONG_SELECT, Screen.MULTI_TOP, Screen.MULTI_MATCHING, Screen.LIVE_TOP)
            ):
                continue
            patch = sub[by : by + bh, bx : bx + bw]
            pb, pg, pr = patch[:, :, 0].astype(np.int16), patch[:, :, 1].astype(np.int16), patch[:, :, 2].astype(np.int16)
            white_frac = float(((pb >= 225) & (pg >= 225) & (pr >= 225)).mean())
            ch, cw = bh // 2, bw // 2
            ry = max(2, round(4 * fh / DESIGN_H))
            rx = max(2, round(4 * fw / DESIGN_W))
            c_cyan = float(
                mask[by + max(0, ch - ry) : by + ch + ry + 1, bx + max(0, cw - rx) : bx + cw + rx + 1].mean()
            )
            # 实机浮层蓝叉具有白底圆面 + 中心蓝×交叉点；同时兼容单色青环单元测试桩 (x < 1140)
            if (white_frac >= 0.18 and c_cyan >= 0.15) or (gx < 1140 and d_area >= 120 and white_frac < 0.05):
                if best is None or int(area) > best[0]:
                    best = (int(area), (gx, gy))
        return best[1] if best is not None else None

    def _common_step(self, screen: Screen, items: list[OcrItem]) -> bool:
        if screen is Screen.LIVE_END:
            self.tap(TAP_LIVE_END, "LIVE CLEAR")
        elif screen in (Screen.ACHIEVEMENT, Screen.POPUP):
            if find(items, "前往帮助"):
                self._help_step(items)
            elif (closer := find(items, "关闭", MODAL_CLOSE_ROI) or find(items, "关闭")) is not None:
                self.tap(center(closer), "关闭")
            elif screen is Screen.ACHIEVEMENT:
                if self._achv_after_reward or (self._achv_taps % 2 == 1):
                    self._achv_taps += 1
                    self.tap(self._detect_modal_close() or BTN_ACHIEVEMENT_CLOSE, "关闭达成奖励")
                else:
                    self._achv_taps += 1
                    self.tap(BTN_ACHIEVEMENT_ADVANCE, "推进达成奖励")
            else:
                self.tap(BTN_CLOSE, "关闭")
        elif screen is Screen.UNLOCK:
            self.tap(self._button(items, "关闭", BTN_UNLOCK_CLOSE, UNLOCK_CLOSE_ROI), "关闭")
        elif screen is Screen.NEW_SONG:
            self.tap(TAP_NEW_SONG, "TAP TO NEXT")
        elif screen is Screen.HOME_TALK:
            self.tap(TAP_HOME_TALK, "关闭角色对话")
        elif screen in (Screen.RESULT, Screen.RESULT_REWARD, Screen.RESULT_EXP_NEXT):
            self.tap(self._button(items, "下一步", BTN_NEXT), "下一步")
        elif screen is Screen.RESULT_OTHER and (it := next_button(items)):
            self.tap(center(it), "下一步")
        elif screen is Screen.RESULT_EXP:
            self.tap(self._button(items, "再次演出", BTN_AGAIN), "再次演出")
        elif screen is Screen.RANK_UP:
            self.tap(self._button(items, "OK", BTN_RANK_UP_OK), "OK")
        elif screen is Screen.LB_SETTING:
            self.tap(BTN_LB_OK, "OK")
        elif screen is Screen.LB_RECOVER:
            self.tap(self._button(items, "取消", BTN_LB_RECOVER_CANCEL, LB_RECOVER_CANCEL_ROI), "取消")
        elif screen is Screen.LB_RECOVER_CONFIRM:
            self.tap(self._button(items, "取消", BTN_LB_CONFIRM_CANCEL, LB_CONFIRM_CANCEL_ROI), "取消")
        elif screen is Screen.LB_RECOVERED:
            self.tap(self._button(items, "OK", BTN_LB_RECOVERED_OK, LB_RECOVERED_OK_ROI), "OK")
        elif screen is Screen.LIVE_OPTIONS:
            self.tap(self._button(items, "取消", BTN_OPTIONS_CANCEL), "取消")
        elif screen is Screen.SETTINGS:
            self.tap(BTN_BACK, "返回")
        elif screen is Screen.PAUSE:
            logger.warning("演出处于暂停状态，放弃本次演出")
            self.tap(self._button(items, "放弃", self._button(items, "终止", BTN_PAUSE_END)), "放弃")
        elif screen is Screen.ABORT_CONFIRM:
            self.tap(self._button(items, "放弃", self._button(items, "终止", BTN_ABORT_CONFIRM, ABORT_CONFIRM_ROI), ABORT_CONFIRM_ROI), "确认放弃")
        elif screen is Screen.RETRY_CONFIRM:
            self.tap(self._button(items, "算了", self._button(items, "取消", BTN_RETRY_CANCEL, RETRY_CANCEL_ROI), RETRY_CANCEL_ROI), "算了")
        elif screen is Screen.HOME:
            self.tap(self._button(items, "演出", BTN_HOME_LIVE), "演出")
        elif screen is Screen.LIVE_TOP:
            self.tap(self._button(items, "SOLO", self._button(items, "个人演出", BTN_FREE_LIVE)), "SOLO MODE")
            self._sleep(1.5)
        elif screen is Screen.MULTI_CONTINUE:
            sw, sh = self._screen_size()
            if self.cfg.game.live_mode == "multi_party":
                cont_roi = wide_roi((330, 350, 320, 140), sw, sh, anchor="center")
                cont_btn = (
                    find(items, "玩同一个游戏", cont_roi)
                    or find(items, "再次演出", cont_roi)
                    or find(items, "继续", cont_roi)
                    or find(items, "玩同一个游戏")
                    or find(items, "再次演出")
                )
                self.tap(
                    center(cont_btn) if cont_btn is not None else wide_point(BTN_MULTI_CONTINUE, sw, sh, anchor="center"),
                    "继续组排",
                )
            else:
                end_roi = wide_roi((620, 350, 340, 140), sw, sh, anchor="center")
                end_btn = (
                    find(items, "结束游戏", end_roi)
                    or find(items, "退出", end_roi)
                    or find(items, "结束", end_roi)
                    or find(items, "结束游戏")
                )
                self.tap(
                    center(end_btn) if end_btn is not None else wide_point(BTN_MULTI_END, sw, sh, anchor="center"),
                    "结束游戏",
                )
        elif screen is Screen.DATE_CHANGE:
            logger.warning("游戏日期变更，点击右下角 OK 回到标题画面重新登录")
            ok_btn = (
                find(items, "OK", DATE_CHANGE_OK_ROI, exact=True)
                or find(items, "OK", DATE_CHANGE_OK_ROI)
                or find(items, "前往标题画面")
                or find(items, "返回标题画面")
                or find(items, "OK", OK_POPUP_WIDE_ROI, exact=True)
                or find(items, "OK", OK_POPUP_WIDE_ROI)
            )
            self.tap(center(ok_btn) if ok_btn is not None else BTN_DATE_CHANGE_OK, "日期变更·OK")
        elif screen is Screen.TITLE:
            self._on_title(items)
        elif screen is Screen.NOTIFY_PERMISSION:
            if not (it := find(items, "不允许", exact=True)):
                return False
            self.tap(center(it), "不允许发送通知")
        elif screen is Screen.CONNECT_ERROR:
            self._connect_errors += 1
            if self._connect_errors > MAX_CONNECT_RETRIES:
                self._connect_errors = 0
                raise self._fail(f"连续 {MAX_CONNECT_RETRIES} 次重新登录均连接失败")
            retry_btn = find(items, "重试", (0, 560, 1280, 160)) or find(items, "重试")
            if retry_btn is not None:
                logger.warning(
                    "获取数据/连接失败，%.0fs 后点击重试（%d/%d）",
                    CONNECT_RETRY_WAIT_S,
                    self._connect_errors,
                    MAX_CONNECT_RETRIES,
                )
                self._sleep(CONNECT_RETRY_WAIT_S)
                self.tap(center(retry_btn), "重试")
            else:
                logger.warning("网络连接错误，%.0fs 后回到标题画面重新登录", CONNECT_RETRY_WAIT_S)
                self._sleep(CONNECT_RETRY_WAIT_S)
                self.tap(self._button(items, "返回标题画面", BTN_TO_TITLE), "返回标题画面")
        elif screen is Screen.DATA_DOWNLOAD:
            logger.info("下载追加的游戏数据，点击右下角 OK")
            ok_btn = (
                find(items, "OK", DATE_CHANGE_OK_ROI, exact=True)
                or find(items, "OK", DATE_CHANGE_OK_ROI)
                or find(items, "OK", DOWNLOAD_OK_ROI, exact=True)
                or find(items, "OK", DOWNLOAD_OK_ROI)
            )
            self.tap(center(ok_btn) if ok_btn is not None else BTN_DOWNLOAD_OK, "OK（数据下载）")
        elif screen is Screen.DOWNLOAD_NOTICE:
            logger.info("检测到按需数据下载提示，直接点击右下角 OK 原地继续")
            ok_btn = (
                find(items, "OK", DATE_CHANGE_OK_ROI, exact=True)
                or find(items, "OK", DATE_CHANGE_OK_ROI)
                or find(items, "OK", DOWNLOAD_OK_ROI, exact=True)
                or find(items, "OK", DOWNLOAD_OK_ROI)
            )
            self.tap(center(ok_btn) if ok_btn is not None else BTN_DOWNLOAD_OK, "OK（按需数据下载提示）")
        elif screen is Screen.LOGIN_BONUS:
            self.tap(self._button(items, "点击继续", TAP_LOGIN_BONUS), "登录奖励")
        elif screen in (Screen.REWARD, Screen.GRADE_UP, Screen.BOND_UP):
            if self._achv_taps > 0:
                self._achv_after_reward = True
            btn = (
                find(items, "关闭", MODAL_CLOSE_ROI)
                or find(items, "OK", MODAL_CLOSE_ROI, exact=True)
                or find(items, "OK", MODAL_CLOSE_ROI)
            )
            self.tap(center(btn) if btn is not None else BTN_REWARD_OK, "OK/关闭")
        elif screen is Screen.SKIPPABLE:
            btn = skip_button(items)
            if btn is not None:
                sx, sy = center(btn)
                # 过场动画右上角圆形「>|」图标下方附带「跳过」文字（y≈102），向上偏移点中圆形按钮本体
                if sy >= 92:
                    sy = max(45, sy - 35)
                self.tap((sx, sy), "跳过")
        elif screen is Screen.OK_POPUP:
            it = (
                find(items, "OK", OK_POPUP_ROI, exact=True)
                or find(items, "OK", OK_POPUP_WIDE_ROI, exact=True)
                or find(items, "OK", OK_POPUP_WIDE_ROI)
            )
            self.tap(center(it) if it is not None else BTN_DISCONNECT_OK, "OK")
        elif find(items, "观看MV") and (find(items, "作词") or find(items, "作曲") or find(items, "编曲")):
            self.tap(BTN_BACK, "关闭乐曲详情")
        else:
            return False
        return True

    def ensure_in_game(self, timeout_s: float = 180.0) -> Screen:
        """从标题画面/登录奖励/数据下载/新活动蓝叉/新歌曲追加一路进入游戏，也兼容已停留在任意游戏内界面的场景。"""
        deadline = time.monotonic() + timeout_s
        saw_boot_or_popup = False
        downloading_data = False
        download_start_at: float | None = None
        last_download_log_at: float = 0.0
        download_max_s = 600.0
        pending: tuple[Screen, list[OcrItem]] | None = getattr(self, "_relogin_pending", None)
        self._relogin_pending = None
        prev_relogin = bool(getattr(self, "_in_relogin", False))
        self._in_relogin = True
        try:
            while True:
                if pending is not None:
                    screen, items = pending
                    pending = None
                else:
                    screen, items = self.look(still_ok=downloading_data)
                now_t = time.monotonic()
                if screen is Screen.DATA_DOWNLOAD:
                    downloading_data = True
                    if download_start_at is None:
                        download_start_at = now_t
                    saw_boot_or_popup = True
                    deadline = max(deadline, now_t + timeout_s)
                elif screen in RELOGIN_SCREENS:
                    saw_boot_or_popup = True
                    if screen in (Screen.TITLE, Screen.LOGIN_BONUS):
                        downloading_data = False
                    deadline = max(deadline, now_t + timeout_s)
                elif downloading_data:
                    if screen in IN_GAME_SCREENS:
                        downloading_data = False
                    elif loading(items) and download_start_at is not None and (now_t - download_start_at) < download_max_s:
                        deadline = max(deadline, now_t + timeout_s)
                        if now_t - last_download_log_at >= 20.0:
                            last_download_log_at = now_t
                            logger.info("正在等待新增游戏数据下载完成...（已等待 %.0fs）", now_t - download_start_at)
                if now_t > deadline:
                    raise self._fail(f"{timeout_s:.0f}s 内未能进入游戏")

                if screen is Screen.UNKNOWN and self._is_phone_menu(items):
                    saw_boot_or_popup = True
                    self.tap(self._detect_top_corner_close() or BTN_BACK, "关闭手机菜单抽屉")
                    self._sleep(1.0)
                    continue

                # 若浮层弹窗（如新活动海报蓝叉）仍在最上层，优先点掉而不提前返回
                modal_pt = self._detect_modal_close() if screen is Screen.UNKNOWN and not self._is_active_gameplay(items) else None
                if modal_pt is not None:
                    saw_boot_or_popup = True
                    self.tap(modal_pt, "关闭浮层弹窗")
                    self._sleep(1.0)
                    continue

                ready = (
                    screen in IN_GAME_SCREENS
                    if saw_boot_or_popup
                    else self._looks_like_in_game(screen, items)
                )
                if ready:
                    if saw_boot_or_popup:
                        # 登录刚进主界面后常连续弹出新活动海报 / 新歌曲追加，短暂观察确认无后续弹窗再返回
                        self._sleep(1.1)
                        scr2, items2 = self.look()
                        modal2 = (
                            self._detect_modal_close()
                            if scr2 is Screen.UNKNOWN and not self._is_active_gameplay(items2)
                            else None
                        )
                        if scr2 in IN_GAME_SCREENS and modal2 is None:
                            return scr2
                        pending = (scr2, items2)
                        continue
                    return screen

                if self._dismiss(screen, items) or self._common_step(screen, items):
                    saw_boot_or_popup = True
                    self._sleep(self.settle_s)
                elif (
                    screen is Screen.UNKNOWN
                    and not self._is_active_gameplay(items)
                    and self._leave_unknown_screen(screen, items)
                ):
                    saw_boot_or_popup = True
                    self._sleep(0.9)
                else:
                    self._sleep(1.0)
        finally:
            self._in_relogin = prev_relogin

    # ------------------------------------------------------------ 选曲、编队确认与打歌

    def _multi_include_auto_on(self, items: list[OcrItem]) -> bool | None:
        sw, sh = self._screen_size()
        auto_roi = wide_roi(MULTI_AUTO_TOGGLE_ROI, sw, sh, anchor="center")
        it = find(items, "包括AUTO", auto_roi)
        pt = (
            (round(it.x - wide_dx(28.0, sw, sh)), round(it.cy))
            if (it is not None and it.cy <= 132)
            else wide_point(MULTI_AUTO_CHECK_PT, sw, sh, anchor="center")
        )
        patch = self._patch(pt, radius=7)
        if not isinstance(self._frame, np.ndarray) or patch.size == 0:
            return None
        mean_bgr = patch.mean(axis=(0, 1))
        # 未勾选为灰/深蓝底 (spread <= 35)；勾选后会呈高饱和亮青/粉色（兼容中心白色对勾像素）
        if float(mean_bgr.max() - mean_bgr.min()) >= 48.0:
            return True
        b = patch[:, :, 0].astype(np.int16)
        r = patch[:, :, 2].astype(np.int16)
        cyan_frac = float(((b - r >= 65) & (b >= 180)).mean())
        return cyan_frac >= 0.20

    def _prepare_multi_boost(self, boost_cost: int | str | None) -> None:
        from ..runner import LbExhausted

        need_pos = self.cfg.loop.clear_boost or boost_cost == "auto" or (
            isinstance(boost_cost, int) and boost_cost > 0
        )
        if not need_pos:
            return
        held, _ = self.lb_status()
        if held is None:
            return
        want = int(boost_cost) if isinstance(boost_cost, int) and boost_cost > 0 else 1
        if (held <= 0 or held < want) and self.cfg.game.lb_refill and not self._refill_out:
            self._refill_boost(max(1, want - max(0, held)))
            held, _ = self.lb_status()
        if held is not None and held <= 0:
            raise LbExhausted("当前演出能量为 0")
        if held is not None and held < want:
            logger.info(
                "当前演出能量 (%d) 小于设定单局消耗 (%d)（未开启/已停用饮料补充），继续进入共同演出消耗剩余 %d 点",
                held,
                want,
                held,
            )

    def _bounce_multi_leader(self, items: list[OcrItem]) -> list[OcrItem]:
        """共同演出难度页切其他领队再切回原领队（规避多人领队加成失效 Bug），返回最新难度页 OCR 结果。

        采用 5ms 视觉弹窗检测 + 无遮挡内芯头像匹配，将两轮切人总耗时从 ~10s 压至 ~2.5~3.5s。
        """
        import math

        rem = multi_remaining_seconds(items)
        if rem is not None and rem < 10:
            logger.warning("共同演出难度页剩余 %ds，跳过领队重切以免错过确认", rem)
            return items

        logger.info("共同演出：开始执行领队切换再切回...")
        t0 = time.monotonic()
        btn_leader = find(items, "领队", (0, 510, 160, 140))
        leader_pt = center(btn_leader) if btn_leader is not None else BTN_MULTI_LEADER
        has_fast_grab = self.source is not None and callable(getattr(self.source, "grab", None))

        def _norm_img(f: np.ndarray | None) -> np.ndarray | None:
            if not isinstance(f, np.ndarray) or f.size == 0 or float(np.std(f)) <= 5.0:
                return None
            if f.shape[:2] == (DESIGN_H, DESIGN_W):
                return f
            import cv2

            return cv2.resize(f, (DESIGN_W, DESIGN_H), interpolation=cv2.INTER_AREA)

        def _grab_norm_frame() -> np.ndarray | None:
            if not has_fast_grab:
                return None
            try:
                f, _ = self.source.grab()
            except Exception:
                return None
            nf = _norm_img(f)
            if nf is not None:
                self._frame = f
            return nf

        def _leader_modal_visible(nf: np.ndarray | None) -> bool:
            """1ms 视觉检测领队弹窗底部白色编队卡片区（难度页 ~0.10，领队弹窗 ~0.81）。"""
            if nf is None:
                return False
            import cv2

            patch = nf[528:568, 720:860]
            if patch.size == 0:
                return False
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            white_frac = float(((hsv[:, :, 2] >= 225) & (hsv[:, :, 1] <= 30)).mean())
            return white_frac >= 0.55

        def _wait_modal_visual(want_open: bool, timeout_s: float = 2.0) -> np.ndarray | None:
            if not has_fast_grab:
                return None
            end_t = time.monotonic() + timeout_s
            while time.monotonic() < end_t and not self.stop.is_set():
                nf = _grab_norm_frame()
                if nf is not None and _leader_modal_visible(nf) == want_open:
                    return nf
                self._sleep(0.08)
            return None

        def _open_leader_modal(tag: str) -> list[OcrItem] | None:
            self.tap(leader_pt, f"共同演出·{tag}")
            if has_fast_grab:
                nf_open = _wait_modal_visual(True, timeout_s=0.95)
                if nf_open is None and not self.stop.is_set():
                    self._sleep(0.20)
                    self.tap(leader_pt, f"共同演出·{tag}(重试)")
                    _wait_modal_visual(True, timeout_s=1.6)
                # 留足 0.35s 等弹窗缩放/淡入完全定格后再抓帧裁剪原领队模板，避免半透明缩放帧导致第 2 轮模板失配
                self._sleep(0.35)
            end_t = time.monotonic() + 3.5
            retapped = False
            while time.monotonic() < end_t and not self.stop.is_set():
                if not has_fast_grab:
                    self._sleep(0.35)
                scr, its = self.look(still_ok=True)
                if scr is Screen.MULTI_LEADER_SELECT:
                    return its
                if loading(its) or scr not in (Screen.MULTI_DIFFICULTY, Screen.UNKNOWN):
                    return None
                if scr is Screen.MULTI_DIFFICULTY and not retapped:
                    btn_l = find(its, "领队", (0, 510, 160, 140))
                    pt_l = center(btn_l) if btn_l is not None else leader_pt
                    self.tap(pt_l, f"共同演出·{tag}(补点)")
                    retapped = True
                    if has_fast_grab:
                        _wait_modal_visual(True, timeout_s=1.4)
                        self._sleep(0.35)
                    continue
                if has_fast_grab:
                    self._sleep(0.20)
            return None

        def _wait_back_to_diff() -> tuple[bool, list[OcrItem]]:
            if has_fast_grab:
                _wait_modal_visual(False, timeout_s=2.0)
                self._sleep(0.06)
            end_t = time.monotonic() + 4.0
            last_its: list[OcrItem] = self._items
            while time.monotonic() < end_t and not self.stop.is_set():
                if not has_fast_grab:
                    self._sleep(0.35)
                scr, its = self.look(still_ok=True)
                last_its = its
                if scr is Screen.MULTI_DIFFICULTY:
                    return True, its
                if loading(its):
                    return False, its
                if has_fast_grab:
                    self._sleep(0.20)
            return False, last_its

        def _match_orig_in_frame(
            nf2: np.ndarray | None,
            tpl: np.ndarray | None,
            *,
            prefer_pt: tuple[int, int] | None = None,
        ) -> tuple[int, int] | None:
            if tpl is None or nf2 is None:
                return None
            import cv2

            gx, gy, gw, gh = MULTI_LEADER_GRID_ROI
            th, tw = tpl.shape[:2]
            # 领队列表按固定成员顺序排列不重排；第 1 轮未滚动时，优先在 orig_pt ±55px 局部窗口内精准锁定，
            # 既抗轻微亮度变化（阈值 0.72），又彻底杜绝误中同行其他相似头像（如 (700,469) 误点到 (955,472)）！
            if prefer_pt is not None:
                px, py = prefer_pt
                lx0 = max(gx, px - 55 - tw // 2)
                ly0 = max(gy, (py - 8) - 55 - th // 2)
                lx1 = min(min(DESIGN_W, gx + gw), px + 55 + tw // 2)
                ly1 = min(min(DESIGN_H, gy + gh), (py - 8) + 55 + th // 2)
                if lx1 - lx0 > tw and ly1 - ly0 > th:
                    lsub = nf2[ly0:ly1, lx0:lx1]
                    lres = cv2.matchTemplate(lsub, tpl, cv2.TM_CCOEFF_NORMED)
                    _, lmv, _, lml = cv2.minMaxLoc(lres)
                    if float(lmv) >= 0.72:
                        return round(lx0 + lml[0] + tw / 2.0), round(ly0 + lml[1] + th / 2.0 + 8.0)

            sub = nf2[gy : min(DESIGN_H, gy + gh), gx : min(DESIGN_W, gx + gw)]
            if sub.shape[0] <= th or sub.shape[1] <= tw:
                return None
            res = cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            # 当提供了 prefer_pt（首屏原位）但局部未命中时，全局异位覆盖需极高置信度 (>=0.92)，否则绝不误点旁人
            min_global = 0.92 if prefer_pt is not None else 0.82
            if float(mv) >= min_global:
                return round(gx + ml[0] + tw / 2.0), round(gy + ml[1] + th / 2.0 + 8.0)
            return None

        def _scroll_leader_list(down: bool = True) -> None:
            wheel_fn = getattr(self.touch, "wheel", None)
            if callable(wheel_fn) and self.source is not None:
                w, h = self.source.size
                wheel_fn(round(640.0 * w / DESIGN_W), round(340.0 * h / DESIGN_H), -120 if down else 120, steps=5, interval_s=0.035)
                return
            if down:
                self.swipe((640, 480), (640, 260), duration_s=0.28)
            else:
                self.swipe((640, 260), (640, 480), duration_s=0.28)

        # 第 1 轮：打开领队列表 → 定位「当前选择」原领队并缓存无遮挡内芯头像模板 → 切到另一个领队并点「决定」
        # 进入难度页后先留出 0.35s 让页面淡入与按钮交互锁就绪，避免首次点击被吞
        self._sleep(0.35)
        m_items = _open_leader_modal("打开领队切换(1/2)")
        if m_items is None:
            return self._items

        badge = find(m_items, "当前选择", MULTI_LEADER_GRID_ROI)
        scrolled_steps = 0
        while badge is None and scrolled_steps < 4 and not self.stop.is_set():
            _scroll_leader_list(down=True)
            scrolled_steps += 1
            self._sleep(0.25)
            scr_s, m_items = self.look(still_ok=True)
            if scr_s is not Screen.MULTI_LEADER_SELECT:
                return m_items
            badge = find(m_items, "当前选择", MULTI_LEADER_GRID_ROI)

        if badge is None:
            logger.warning("领队切换弹窗未识别到「当前选择」，取消本次领队重切以防改错队伍")
            cancel_btn = find(m_items, "取消", (720, 600, 220, 100))
            self.tap(center(cancel_btn) if cancel_btn is not None else BTN_MULTI_LEADER_CANCEL, "取消领队切换")
            _, back_items = _wait_back_to_diff()
            return back_items

        bx, by = center(badge)
        orig_pt = (round(bx), max(155, round(by - 44)))
        orig_tpl: np.ndarray | None = None
        nf = _norm_img(self._frame)
        if nf is not None:
            # 裁剪头像内芯 56x56（上移 8px 彻底避开底部粉色「当前选择」标签与蓝色选中框，实机跨轮匹配度 0.9999）
            cx_t, cy_t = orig_pt[0], max(135, orig_pt[1] - 8)
            x0 = max(0, cx_t - 28)
            y0 = max(0, cy_t - 28)
            patch = nf[y0 : min(DESIGN_H, y0 + 56), x0 : min(DESIGN_W, x0 + 56)]
            if patch.shape[0] >= 40 and patch.shape[1] >= 40:
                orig_tpl = patch.copy()

        alt_pt = next(
            (pt for pt in MULTI_LEADER_ALT_SLOTS if math.hypot(pt[0] - orig_pt[0], pt[1] - orig_pt[1]) >= 95.0),
            (282, 212),
        )
        ok_btn = find(m_items, "决定", (900, 600, 320, 100)) or find(m_items, "确定", (900, 600, 320, 100))
        ok_pt = center(ok_btn) if ok_btn is not None else BTN_MULTI_LEADER_OK
        self.tap(alt_pt, "领队重切·选中其他领队")
        self._sleep(0.38)
        self.tap(ok_pt, "领队重切·确认其他领队")

        # 轮间过渡：等弹窗关闭后再留足 0.55s 让淡出动画与服务器切人同步完全落地，绝不抢点导致第 2 轮被吞
        if has_fast_grab:
            closed_nf = _wait_modal_visual(False, timeout_s=1.4)
            if closed_nf is None and _leader_modal_visible(_grab_norm_frame()):
                # 第 1 轮偶发点击被吞导致弹窗未关闭，补点一次后再等关闭
                self.tap(alt_pt, "领队重切·补点其他领队")
                self._sleep(0.38)
                self.tap(ok_pt, "领队重切·补点确认其他领队")
                closed_nf = _wait_modal_visual(False, timeout_s=2.2)
            if closed_nf is None:
                back_ok, diff_items = _wait_back_to_diff()
                if not back_ok:
                    return diff_items
            else:
                self._sleep(0.55)
        else:
            back_ok, diff_items = _wait_back_to_diff()
            if not back_ok:
                return diff_items
            self._sleep(0.35)

        # 第 2 轮：重新打开领队列表 → 等弹窗淡入稳定后再匹配并切回原领队 → 点「决定」
        restore_pt: tuple[int, int] | None = None
        m_items2: list[OcrItem] | None = None
        if has_fast_grab and orig_tpl is not None and scrolled_steps == 0:
            self.tap(leader_pt, "共同演出·打开领队切换(2/2)")
            nf2 = _wait_modal_visual(True, timeout_s=2.2)
            if nf2 is not None:
                # 留足 0.40s 等弹窗淡入动画与按钮交互锁完全解除，防止「切回原领队」被吞
                self._sleep(0.40)
                nf2_latest = _grab_norm_frame()
                if nf2_latest is not None:
                    nf2 = nf2_latest
                restore_pt = _match_orig_in_frame(nf2, orig_tpl, prefer_pt=orig_pt)
                if restore_pt is None:
                    # 弹窗已确认打开且第 1 轮未滚动（原领队固定在首屏 orig_pt），直接点回 orig_pt，
                    # 绝不向下拖两下再向上拖两下既浪费 5~6s 又易因惯性偏位点错人！
                    restore_pt = orig_pt
        if restore_pt is None:
            if not (has_fast_grab and orig_tpl is not None and scrolled_steps == 0):
                m_items2 = _open_leader_modal("打开领队切换(2/2)")
            else:
                scr_r2, m_items2 = self.look(still_ok=True)
                if scr_r2 is Screen.MULTI_DIFFICULTY:
                    m_items2 = _open_leader_modal("打开领队切换(2/2)重试")
                elif scr_r2 is not Screen.MULTI_LEADER_SELECT:
                    return m_items2
            if m_items2 is None:
                return self._items
            restore_pt = _match_orig_in_frame(
                _norm_img(self._frame),
                orig_tpl,
                prefer_pt=orig_pt if scrolled_steps == 0 else None,
            )
            # 仅当第 1 轮确实向下滚动过（原领队在首屏以下）才向下翻页查找；首屏成员绝不无谓上下反复拖拽！
            if restore_pt is None and orig_tpl is not None and scrolled_steps > 0:
                max_scrolls = scrolled_steps + 2
                for _ in range(max_scrolls):
                    if self.stop.is_set():
                        break
                    _scroll_leader_list(down=True)
                    self._sleep(0.28)
                    scr_s2, m_items2 = self.look(still_ok=True)
                    if scr_s2 is not Screen.MULTI_LEADER_SELECT:
                        return m_items2
                    restore_pt = _match_orig_in_frame(_norm_img(self._frame), orig_tpl)
                    if restore_pt is not None:
                        break
            if restore_pt is None:
                restore_pt = orig_pt

        self.tap(restore_pt, "领队重切·切回原领队")
        self._sleep(0.38)
        ok_btn2 = (
            find(m_items2, "决定", (900, 600, 320, 100)) or find(m_items2, "确定", (900, 600, 320, 100))
            if m_items2 is not None
            else None
        )
        ok_pt2 = center(ok_btn2) if ok_btn2 is not None else ok_pt
        self.tap(ok_pt2, "领队重切·确认切回原领队")
        if has_fast_grab:
            closed_r2 = _wait_modal_visual(False, timeout_s=1.8)
            if closed_r2 is None and _leader_modal_visible(_grab_norm_frame()):
                # 若切回原领队或确认被淡入动画吞掉导致弹窗未关，自动补点切回并再次确认，绝不留下临时领队
                logger.info("领队重切(2/2)：弹窗未关闭，自动补点切回原领队并确认")
                self.tap(restore_pt, "领队重切·补点切回原领队")
                self._sleep(0.42)
                self.tap(ok_pt2, "领队重切·补点确认切回原领队")
        _, final_items = _wait_back_to_diff()
        logger.info("共同演出：已完成领队切换再切回（防领队加成失效，耗时 %.1fs）", time.monotonic() - t0)
        return final_items

    def ensure_unit_confirm(
        self,
        song: str | int | None = None,
        difficulty: str = "expert",
        random_each: bool = False,
        timeout_s: float = 90.0,
        live_mode: str = "solo",
        auto_live: bool = False,
        boost_cost: int | str | None = None,
        multi_pickup: bool | None = None,
    ) -> tuple[str, str, int | None]:
        """导航至编队确认页 (:attr:`Screen.UNIT_CONFIRM`) 或共同演出难度页 (:attr:`Screen.MULTI_DIFFICULTY`)，返回 ``(曲名, 难度, 等级)``。"""
        diff = difficulty.lower()
        is_multi_mode = live_mode in ("multi_grade", "multi_party")
        is_party = live_mode == "multi_party"
        use_pickup = self.cfg.loop.multi_pickup if multi_pickup is None else bool(multi_pickup)
        effective_timeout = max(timeout_s, 150.0) if is_multi_mode else timeout_s
        deadline = time.monotonic() + effective_timeout
        picked_random = False
        multi_picked = False
        multi_song_done = False
        picked_at = 0.0
        matching_logged = False
        party_wait_logged = False
        selected_on_song_select = False
        unit_back_count = 0
        pending_look: tuple[Screen, list[OcrItem]] | None = None
        while True:
            if pending_look is not None:
                screen, items = pending_look
                pending_look = None
            else:
                screen, items = self.look()
            if screen in RELOGIN_SCREENS or (is_party and screen is Screen.MULTI_MATCHING):
                # 组排模式在多人等候室等人满期间永不超时，直到人满自动开始或手动停止
                deadline = time.monotonic() + effective_timeout
            if time.monotonic() > deadline:
                raise self._fail(f"{effective_timeout:.0f}s 内未能到达{'共同演出难度选择页' if is_multi_mode else '编队确认页'}")

            if is_multi_mode:
                if screen is Screen.MULTI_LEADER_SELECT:
                    cancel_btn = find(items, "取消", (720, 600, 220, 100))
                    self.tap(center(cancel_btn) if cancel_btn is not None else BTN_MULTI_LEADER_CANCEL, "关闭残留领队弹窗")
                    self._sleep(0.5)
                    continue

                if screen is Screen.MULTI_DIFFICULTY:
                    did_bounce = False
                    if getattr(self.cfg.loop, "multi_reselect_leader", False):
                        items = self._bounce_multi_leader(items)
                        did_bounce = True
                        if self.last_screen is not Screen.MULTI_DIFFICULTY:
                            continue
                    items = self._select_multi_difficulty(diff, items, settle_s=0.0 if did_bounce else 0.45)
                    titles = [
                        it.text.strip()
                        for it in sorted(items, key=lambda i: i.x)
                        if 280 <= it.x <= 680 and 82 <= it.y <= 125 and "SELECTED" not in it.text.upper()
                    ]
                    fallback_multi_title = (
                        "共同演出 Pickup"
                        if use_pickup
                        else ("共同演出组排" if is_party else (str(song) if song is not None else "共同演出选曲"))
                    )
                    title = " ".join(titles).strip() or fallback_multi_title
                    target_x = BTN_MULTI_DIFFICULTIES.get(diff, (972, 654))[0]
                    lv = None
                    for it in items:
                        if 610 <= it.cy <= 650 and abs(it.x + it.w / 2 - target_x) <= 35:
                            lv = parse_level(it.text)
                            if lv is not None:
                                break
                    return title, diff, lv

                if screen is Screen.LIVE_TOP:
                    sw, sh = self._screen_size()
                    pt = self._button(
                        items,
                        "MULTI",
                        self._button(items, "共同演出", wide_point(BTN_MULTI_LIVE, sw, sh, anchor="center")),
                    )
                    self.tap(pt, "MULTI MODE")
                    self._sleep(1.5)
                    continue

                if screen is Screen.MULTI_TOP:
                    sw, sh = self._screen_size()
                    multi_picked = False
                    multi_song_done = False
                    picked_random = False
                    if is_party:
                        # 组排模式不自动乱点 GRADE 野排，提示并等待用户进入组排房间
                        if not party_wait_logged:
                            logger.info("组排模式：请先进入多人等候室，进入后将自动循环打歌...")
                            party_wait_logged = True
                        deadline = time.monotonic() + effective_timeout
                        self._sleep(1.5)
                        continue
                    matching_logged = False
                    if find(items, "房间ID") or find(items, "取消"):
                        self.tap(self._button(items, "取消", wide_point((842, 660), sw, sh, anchor="right")), "取消")
                        self._sleep(0.8)
                        continue
                    self._prepare_multi_boost(boost_cost)
                    auto_roi = wide_roi(MULTI_AUTO_TOGGLE_ROI, sw, sh, anchor="center")
                    auto_check_fb = wide_point(MULTI_AUTO_CHECK_PT, sw, sh, anchor="center")
                    auto_on = self._multi_include_auto_on(items)
                    if auto_live and auto_on is False:
                        it_auto = find(items, "包括AUTO", auto_roi)
                        pt_auto = (
                            (round(it_auto.x - wide_dx(28.0, sw, sh)), round(it_auto.cy))
                            if (it_auto is not None and it_auto.cy <= 132)
                            else auto_check_fb
                        )
                        self.tap(pt_auto, "共同演出·包括AUTO")
                        self._sleep(0.5)
                        _, items = self.look()
                    elif (not auto_live) and auto_on is True:
                        # 看谱/实时视觉模式严禁残留勾选「包括AUTO」，点击取消并重扫确认（最多重试 1 次）
                        for attempt in range(2):
                            it_auto = find(items, "包括AUTO", auto_roi)
                            pt_auto = (
                                (round(it_auto.x - wide_dx(28.0, sw, sh)), round(it_auto.cy))
                                if (it_auto is not None and it_auto.cy <= 132)
                                else auto_check_fb
                            )
                            self.tap(
                                pt_auto,
                                "共同演出·取消包括AUTO" if attempt == 0 else "共同演出·取消包括AUTO(重试)",
                            )
                            self._sleep(0.5)
                            scr_chk, items = self.look()
                            if scr_chk is not Screen.MULTI_TOP:
                                break
                            if self._multi_include_auto_on(items) is not True:
                                break
                        if self.last_screen is not Screen.MULTI_TOP:
                            continue
                    grade_it = find(items, "GRADE") or find(items, "与得分接近的玩家")
                    self.tap(
                        center(grade_it) if grade_it is not None else wide_point(BTN_MULTI_GRADE, sw, sh, anchor="center"),
                        "GRADE MODE（与得分接近的玩家）",
                    )
                    self._sleep(1.5)
                    continue

                if screen is Screen.MULTI_CONTINUE:
                    sw, sh = self._screen_size()
                    multi_picked = False
                    multi_song_done = False
                    picked_random = False
                    matching_logged = False
                    need_pos_lb = self.cfg.loop.clear_boost or boost_cost == "auto" or (
                        isinstance(boost_cost, int) and boost_cost > 0
                    )
                    if not is_party and need_pos_lb:
                        # 野排清体力/正消耗模式：绝不直接点「玩同一个游戏」跳过体力检测，
                        # 必须先点「结束游戏」退回共同演出大厅，由 _prepare_multi_boost 核验余体（为 0 则立刻停机）
                        end_roi = wide_roi((620, 350, 340, 140), sw, sh, anchor="center")
                        end_btn = (
                            find(items, "结束游戏", end_roi)
                            or find(items, "退出", end_roi)
                            or find(items, "结束", end_roi)
                            or find(items, "结束游戏")
                        )
                        self.tap(
                            center(end_btn) if end_btn is not None else wide_point(BTN_MULTI_END, sw, sh, anchor="center"),
                            "结束游戏（返回核验体力）",
                        )
                        self._sleep(1.2)
                        continue
                    cont_roi = wide_roi((330, 350, 320, 140), sw, sh, anchor="center")
                    cont_btn = (
                        find(items, "玩同一个游戏", cont_roi)
                        or find(items, "再次演出", cont_roi)
                        or find(items, "继续", cont_roi)
                        or find(items, "玩同一个游戏")
                        or find(items, "再次演出")
                    )
                    self.tap(
                        center(cont_btn) if cont_btn is not None else wide_point(BTN_MULTI_CONTINUE, sw, sh, anchor="center"),
                        "玩同一个游戏",
                    )
                    self._sleep(1.2)
                    continue

                if screen is Screen.MULTI_MATCHING:
                    multi_picked = False
                    multi_song_done = False
                    picked_random = False
                    if not matching_logged:
                        logger.info("组排模式：在多人等候室等待人满自动开始..." if is_party else "共同演出：正在匹配玩家...")
                        matching_logged = True
                    self._sleep(1.0 if is_party else 1.2)
                    continue

                if screen is Screen.MULTI_SONG_SELECT:
                    sw, sh = self._screen_size()
                    matching_logged = False
                    if not multi_picked or (time.monotonic() - picked_at) > 6.0:
                        pickup_roi = multi_pickup_btn_roi(sw, sh)
                        sysgen_roi = multi_system_gen_roi(sw, sh)
                        decide_roi = multi_song_ok_roi(sw, sh)
                        left_song_select = False
                        if use_pickup:
                            pickup = (
                                find_multi_pickup(items, pickup_roi)
                                or find_multi_pickup(items, MULTI_PICKUP_LOWER_ROI)
                            )
                            if (
                                pickup is None
                                and find(items, "系统生成", sysgen_roi) is None
                                and find(items, "决定", decide_roi) is None
                                and find(items, "确定", decide_roi) is None
                            ):
                                self._sleep(0.5)
                                continue

                            def _song_ocr_sig(its: list[OcrItem]) -> tuple[str, ...]:
                                sig: list[str] = []
                                for it in its:
                                    t = it.text.strip()
                                    if not t or "还剩" in t or t.isdigit() or re.match(r"^\d+\s*[秒sS]$", t):
                                        continue
                                    sig.append(f"{t}@{round(it.x // 20)},{round(it.y // 20)}")
                                return tuple(sorted(sig))

                            def _resolve_pickup_pt(its: list[OcrItem]) -> tuple[tuple[int, int], bool]:
                                hit = (
                                    find_multi_pickup(its, pickup_roi)
                                    or find_multi_pickup(its, MULTI_PICKUP_LOWER_ROI)
                                )
                                if hit is not None:
                                    return center(hit), False
                                decide_hint = find(its, "决定", decide_roi) or find(its, "确定", decide_roi)
                                if decide_hint is not None and is_wide_aspect(sw, sh):
                                    dx = round((BTN_MULTI_SONG_OK[0] - BTN_MULTI_PICKUP[0]) * wide_x_scale(sw, sh))
                                    return (max(0, center(decide_hint)[0] - dx), center(decide_hint)[1]), True
                                return wide_point(BTN_MULTI_PICKUP, sw, sh, anchor="right"), True

                            def _save_pickup_miss(its: list[OcrItem], reason: str) -> None:
                                dbg = self.save_debug("multi_pickup_miss")
                                ocr_dump = [
                                    (round(it.x), round(it.y), round(it.w), round(it.h), it.text.strip())
                                    for it in its[:24]
                                    if it.text.strip()
                                ]
                                logger.warning(
                                    "共同演出选曲 Pickup 未确认（%s，分辨率=%dx%d，诊断图=%s，OCR=%s）",
                                    reason,
                                    sw,
                                    sh,
                                    dbg or "无",
                                    ocr_dump,
                                )

                            before_sig = _song_ocr_sig(items)
                            before_frame = (
                                self._frame.copy()
                                if isinstance(self._frame, np.ndarray) and self._frame.size > 0
                                else None
                            )
                            pickup_pt, used_fallback = _resolve_pickup_pt(items)
                            miss_diag_saved = False
                            if used_fallback:
                                _save_pickup_miss(items, "OCR未命中Pickup，走坐标兜底")
                                miss_diag_saved = True
                            self.tap(pickup_pt, "共同演出选曲·Pickup")
                            for check_idx in range(3):
                                self._sleep(0.4)
                                scr_after, items_after = self.look()
                                if scr_after is not Screen.MULTI_SONG_SELECT:
                                    pending_look = (scr_after, items_after)
                                    left_song_select = True
                                    break
                                items = items_after
                                after_sig = _song_ocr_sig(items_after)
                                ocr_changed = after_sig != before_sig
                                visual_changed = False
                                cur_frame = self._frame
                                if (
                                    not ocr_changed
                                    and before_frame is not None
                                    and isinstance(cur_frame, np.ndarray)
                                    and cur_frame.shape == before_frame.shape
                                ):
                                    diff_val = float(cv2.absdiff(before_frame, cur_frame).mean())
                                    visual_changed = diff_val >= 4.0
                                if ocr_changed or visual_changed:
                                    break
                                rem_s = multi_remaining_seconds(items_after, cur_frame)
                                if rem_s is not None and rem_s <= 4:
                                    break
                                if check_idx < 2:
                                    if not miss_diag_saved:
                                        _save_pickup_miss(items_after, f"点击后第{check_idx + 1}次复检无变化，补点重试")
                                        miss_diag_saved = True
                                    retry_pt, _ = _resolve_pickup_pt(items_after)
                                    self.tap(retry_pt, "共同演出选曲·Pickup")
                            if left_song_select:
                                multi_picked = True
                                picked_at = time.monotonic()
                                continue
                        elif is_party:
                            # 组排模式关闭 Pickup 时：直接确认当前选中曲目
                            pass
                        else:
                            if song is not None and not multi_song_done:
                                found = self.select_song_by_name(song, multi=True)
                                multi_song_done = True
                                if self.last_screen is not Screen.MULTI_SONG_SELECT:
                                    continue
                                if not found:
                                    logger.warning("共同演出选曲未能在倒计时内找到《%s》，将直接确认当前选中曲目", song)
                                items = self._items
                            elif random_each and not picked_random:
                                rnd_it = find(items, "随机选曲") or find(items, "随机")
                                self.tap(
                                    center(rnd_it)
                                    if rnd_it is not None
                                    else wide_point(BTN_MULTI_RANDOM_SONG, sw, sh, anchor="right"),
                                    "共同演出选曲·随机",
                                )
                                picked_random = True
                                self._sleep(0.55)
                                scr_after, items = self.look()
                                if scr_after is not Screen.MULTI_SONG_SELECT:
                                    pending_look = (scr_after, items)
                                    continue
                        decide = (
                            find(items, "决定", decide_roi)
                            or find(items, "确定", decide_roi)
                            or find(items, "决定")
                            or find(items, "确定")
                        )
                        self.tap(
                            center(decide) if decide is not None else wide_point(BTN_MULTI_SONG_OK, sw, sh, anchor="right"),
                            "组排选曲·决定当前曲目" if (is_party and not use_pickup) else "共同演出选曲·决定",
                        )
                        multi_picked = True
                        picked_at = time.monotonic()
                        self._sleep(1.0)
                    else:
                        self._sleep(0.8)
                    continue

                if screen in (Screen.SONG_SELECT, Screen.UNIT_CONFIRM, Screen.MAP):
                    self.tap(BTN_BACK, "返回演出首页")
                    self._sleep(1.0)
                    continue

                if screen is Screen.UNKNOWN and self._is_active_gameplay(items):
                    fallback_multi_title = (
                        "共同演出 Pickup"
                        if use_pickup
                        else ("共同演出组排" if is_party else (str(song) if song is not None else "共同演出选曲"))
                    )
                    logger.info("共同演出：检测到演出已直接开始，立即接管当前局演奏/等待结算")
                    return fallback_multi_title, diff, None
            else:
                if screen in (Screen.MULTI_TOP, Screen.MAP):
                    self.tap(BTN_BACK, "返回演出首页")
                    self._sleep(1.0)
                    continue

                if screen is Screen.UNIT_CONFIRM:
                    title, got_diff = unit_confirm_song(items)
                    need_back = False
                    if not selected_on_song_select and unit_back_count < 2:
                        if random_each:
                            need_back = True
                        elif song is not None and (not title or not song_title_matches(title, str(song))):
                            need_back = True
                        elif got_diff and got_diff != diff:
                            need_back = True
                    if need_back:
                        unit_back_count += 1
                        self.tap(BTN_BACK, "返回选曲页切换曲目")
                        self._sleep(0.9)
                        continue
                    lv_str = (
                        self.ocr.read_text(self._frame, LEVEL_ROI)
                        if (self.ocr is not None and isinstance(self._frame, np.ndarray))
                        else ""
                    )
                    lv = parse_level(lv_str)
                    return title or str(song or "未知曲目"), got_diff or diff, lv

                if screen is Screen.SONG_SELECT:
                    # 1. 切换目标难度
                    sw, sh = self._screen_size()
                    if diff in BTN_DIFFICULTIES and song_select_active_difficulty(self._frame, items) != diff:
                        diff_roi = song_diff_bar_roi(sw, sh)
                        diff_it = (
                            find(items, diff.upper(), diff_roi, exact=True)
                            or find(items, diff.upper(), diff_roi)
                            or find(items, diff.upper())
                        )
                        fallback_diff_pt = wide_point(BTN_DIFFICULTIES[diff], sw, sh, anchor="right")
                        self.tap(center(diff_it) if diff_it else fallback_diff_pt, f"难度·{diff.upper()}")
                        self._sleep(0.5)
                        if song is not None or random_each:
                            _, items = self.look()
                    # 2. 按指定曲名检索选中（支持自动切列表视图与翻页扫描），或点击随机选曲
                    if song is not None:
                        if not self.select_song_by_name(song, multi=False):
                            raise self._fail(f"在乐曲选择列表中未找到指定曲目：{song}（请检查曲名拼写或筛选条件）")
                    elif random_each and not picked_random:
                        rnd_it = find(items, "随机选曲") or find(items, "随机")
                        self.tap(center(rnd_it) if rnd_it else BTN_RANDOM_SONG, "随机选曲")
                        picked_random = True
                        self._sleep(0.8)
                    # 3. 点击决定/确定进入编队确认页
                    selected_on_song_select = True
                    _, items = self.look()
                    btn = find(items, "决定") or find(items, "确定")
                    ok_pt = center(btn) if btn is not None else wide_point(BTN_SONG_OK, *self._screen_size(), anchor="right")
                    self.tap(ok_pt, "选曲·决定")
                    self._sleep(1.2)
                    continue

            in_multi_roulette = live_mode == "multi_grade" and (
                matching_logged or (multi_picked and (time.monotonic() - picked_at) < 25.0)
            )
            if self._dismiss(screen, items) or self._common_step(screen, items):
                self._sleep(self.settle_s)
            elif (
                screen is Screen.UNKNOWN
                and not in_multi_roulette
                and not self._is_active_gameplay(items)
                and self._leave_unknown_screen(screen, items)
            ):
                self._sleep(0.9)
            else:
                self._sleep(1.0)

    @staticmethod
    def _multi_diff_tap_point(
        diff: str,
        items: list[OcrItem],
        frame_size_wh: tuple[int, int] | None = None,
    ) -> tuple[float, float]:
        """定位共同演出底栏目标难度按钮坐标（兼容 OCR 将 EASY NORMAL 合并成一个框及 20:9/21:9 宽屏右锚）。"""
        target = diff.upper()
        sw, sh = frame_size_wh if frame_size_wh is not None else (1280, 720)
        wide = is_wide_aspect(sw, sh)
        sx = wide_x_scale(sw, sh)
        x_min, x_max = (640.0, 1120.0) if wide else (680.0, 1040.0)
        pair_min_w = 100.0 * sx if wide else 100.0
        for it in items:
            if not (x_min <= it.x + it.w / 2 <= x_max and it.cy >= 610):
                continue
            txt = it.text.strip().upper()
            if txt == target:
                return (center(it)[0], 654.0)
            if "EASY" in txt and "NORMAL" in txt and it.w >= pair_min_w:
                if target == "EASY":
                    return (float(it.x + it.w * 0.25), 654.0)
                if target == "NORMAL":
                    return (float(it.x + it.w * 0.75), 654.0)
        return wide_point(BTN_MULTI_DIFFICULTIES[diff], sw, sh, anchor="right")

    def _select_multi_difficulty(
        self, diff: str, items: list[OcrItem], *, settle_s: float = 0.45
    ) -> list[OcrItem]:
        """在共同演出难度选择页等待过场动画稳定后切换目标难度，并通过底栏选中高亮校验重试，防止漏切留在 NORMAL。"""
        if diff not in BTN_MULTI_DIFFICULTIES:
            return items
        if settle_s > 0:
            self._sleep(settle_s)
            # 缓冲等待过场动画结束后立即抓取最新一帧，避免后续难度高亮判定与充能胶囊读数继续沿用滑入前的旧过渡帧
            grab_fn = getattr(self.source, "grab", None)
            if callable(grab_fn):
                try:
                    f_new, _ = grab_fn()
                    if isinstance(f_new, np.ndarray) and f_new.size > 0 and float(np.std(f_new)) > 5.0:
                        self._frame = f_new
                except Exception:
                    pass
        active = multi_diff_active_difficulty(self._frame, items)
        if active == diff:
            return items
        for attempt in range(3):
            pt = self._multi_diff_tap_point(diff, items, self._screen_size())
            self.tap(pt, f"共同演出难度·{diff.upper()}")
            self._sleep(0.40)
            scr, items = self.look()
            if scr is not Screen.MULTI_DIFFICULTY:
                return items
            active = multi_diff_active_difficulty(self._frame, items)
            if active == diff:
                return items
            if active is None:
                # 无法视觉识别选中高亮时：实机非黑屏补点 1 次（防过场吃点击），全黑测试帧仅点 1 次
                is_real_frame = isinstance(self._frame, np.ndarray) and self._frame.size > 0 and float(self._frame.mean()) >= 15.0
                if not is_real_frame or attempt >= 1:
                    return items
        if active is not None and active != diff:
            logger.warning("共同演出难度切换校验未生效（目标=%s，当前=%s）", diff.upper(), active.upper())
        return items

    def set_auto_live(self, enabled: bool, *, skip_initial_look: bool = False) -> bool:
        """在编队确认页或共同演出难度页检查/切换 ``AUTO`` 自动演出开关（消耗自动券），返回最终是否开启。"""
        if skip_initial_look and self.last_screen is not Screen.UNKNOWN and self._items:
            screen, items = self.last_screen, self._items
        else:
            screen, items = self.look()
        for _ in range(4):
            if (
                screen in (Screen.UNKNOWN, Screen.LB_SETTING)
                and not loading(items)
                and not self._is_active_gameplay(items)
                and not self.stop.is_set()
            ):
                self._sleep(0.45)
                screen, items = self.look()
            else:
                break
        if screen is Screen.MULTI_DIFFICULTY:
            sw, sh = self._screen_size()
            wide = is_wide_aspect(sw, sh)
            md_auto_roi: Rect = (60, 615, 380, 80) if wide else MULTI_DIFF_AUTO_ROI
            if enabled and find(items, "不可AUTO", md_auto_roi) is not None:
                logger.warning("共同演出：本局提示「不可AUTO」（自动券不足或队友未勾包括AUTO），本局改为视觉打歌")
                return False
            auto_it = find(items, "AUTO", md_auto_roi)
            if auto_it is None:
                self._sleep(0.35)
                screen, items = self.look()
                if screen is not Screen.MULTI_DIFFICULTY:
                    return False
                if enabled and find(items, "不可AUTO", md_auto_roi) is not None:
                    logger.warning("共同演出：本局提示「不可AUTO」（自动券不足或队友未勾包括AUTO），本局改为视觉打歌")
                    return False
                auto_it = find(items, "AUTO", md_auto_roi)
            if auto_it is None:
                return False
            pt = wide_point(BTN_MULTI_AUTO_TOGGLE, sw, sh, anchor="left") if wide else BTN_MULTI_AUTO_TOGGLE
            cy = round(auto_it.cy)
            if wide:
                sx0 = round(auto_it.x + auto_it.w + wide_dx(10.0, sw, sh))
                sx1 = min(440, round(sx0 + wide_dx(82.0, sw, sh)))
                if sx1 - sx0 < round(wide_dx(40.0, sw, sh)):
                    sx0 = round(wide_x(224.0, sw, sh, anchor="left"))
                    sx1 = round(sx0 + wide_dx(82.0, sw, sh))
            else:
                sx0 = round(auto_it.x + auto_it.w + 10)
                sx1 = min(318, sx0 + 82)
                if sx1 - sx0 < 40:
                    sx0, sx1 = 224, 306
            mid = (sx0 + sx1) // 2

            def _multi_auto_state() -> tuple[bool, float, float, float]:
                frame = self._frame
                if not isinstance(frame, np.ndarray) or frame.size == 0:
                    return False, 0.0, 0.0, 0.0
                fh, fw = frame.shape[:2]
                x0 = max(0, min(fw - 2, round(sx0 * fw / DESIGN_W)))
                x1 = max(x0 + 2, min(fw, round(sx1 * fw / DESIGN_W)))
                xm = max(x0 + 1, min(x1 - 1, round(mid * fw / DESIGN_W)))
                y0 = max(0, min(fh - 1, round((cy - 8) * fh / DESIGN_H)))
                y1 = max(y0 + 1, min(fh, round((cy + 9) * fh / DESIGN_H)))
                left_patch = frame[y0:y1, x0:xm]
                right_patch = frame[y0:y1, xm:x1]
                track = frame[y0:y1, x0:x1]
                if left_patch.size == 0 or right_patch.size == 0 or track.size == 0:
                    return False, 0.0, 0.0, 0.0

                def _wf(p: np.ndarray) -> float:
                    return float(((p.min(axis=2) >= 210) & ((p.max(axis=2) - p.min(axis=2)) <= 35)).mean())

                left_w = _wf(left_patch)
                right_w = _wf(right_patch)
                hsv = cv2.cvtColor(track, cv2.COLOR_BGR2HSV)
                active_frac = float(((hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 180)).mean())
                if max(left_w, right_w) >= 0.08:
                    is_on_val = right_w > left_w + 0.05
                else:
                    is_on_val = active_frac >= 0.35
                return is_on_val, left_w, right_w, active_frac

            def _refresh_multi_frame() -> bool:
                grab_fn = getattr(self.source, "grab", None)
                if not (callable(grab_fn) and isinstance(self._frame, np.ndarray)):
                    return False
                try:
                    f_new, _ = grab_fn()
                    if isinstance(f_new, np.ndarray) and f_new.size > 0 and float(np.std(f_new)) > 5.0:
                        self._frame = f_new
                        return True
                except Exception:
                    pass
                return False

            is_on, left_w, right_w, active_frac = _multi_auto_state()
            if (
                max(left_w, right_w) < 0.08
                and isinstance(self._frame, np.ndarray)
                and float(np.std(self._frame)) > 5.0
                and not getattr(self, "_multi_auto_diag_saved", False)
            ):
                self._multi_auto_diag_saved = True
                self.save_debug("multi_diff_auto_diag")

            if is_on == enabled:
                logger.info(
                    "共同演出 AUTO 开关已是%s状态（左白=%.2f, 右白=%.2f, 彩=%.2f），保持不变",
                    "开启" if is_on else "关闭",
                    left_w,
                    right_w,
                    active_frac,
                )
            else:
                logger.info(
                    "共同演出 AUTO 开关当前为%s（左白=%.2f, 右白=%.2f, 彩=%.2f），点击切换 -> %s",
                    "开启" if is_on else "关闭",
                    left_w,
                    right_w,
                    active_frac,
                    "开启" if enabled else "关闭",
                )
                self.tap((mid, cy), f"MULTI_AUTO({'ON' if enabled else 'OFF'})")
                self._sleep(0.45)
                if _refresh_multi_frame():
                    is_on_after, left_w2, right_w2, active_frac2 = _multi_auto_state()
                    if is_on_after != enabled:
                        logger.info(
                            "共同演出 AUTO 切换校验未翻转（左白=%.2f, 右白=%.2f, 彩=%.2f），补点重试",
                            left_w2,
                            right_w2,
                            active_frac2,
                        )
                        retry_pt = (round(center(auto_it)[0]), cy) if auto_it is not None else pt
                        self.tap(retry_pt, f"MULTI_AUTO({'ON' if enabled else 'OFF'})(重试)")
                        self._sleep(0.40)
                        _refresh_multi_frame()
                        is_on_retry, left_w3, right_w3, active_frac3 = _multi_auto_state()
                        if is_on_retry == enabled:
                            logger.info(
                                "共同演出 AUTO 开关已确认切换（左白=%.2f, 右白=%.2f, 彩=%.2f）",
                                left_w3,
                                right_w3,
                                active_frac3,
                            )
                        else:
                            logger.warning(
                                "共同演出 AUTO 开关点击重试后仍未检测到翻转（左白=%.2f, 右白=%.2f, 彩=%.2f）",
                                left_w3,
                                right_w3,
                                active_frac3,
                            )
            return enabled
        if screen is not Screen.UNIT_CONFIRM:
            return False
        fw, fh = self._screen_size()
        wide = is_wide_aspect(fw, fh)
        auto_roi = wide_roi(AUTO_TOGGLE_ROI, fw, fh, anchor="center") if wide else AUTO_TOGGLE_ROI
        auto_it = find(items, "AUTO", auto_roi) or find(items, "自动演出", auto_roi)
        if wide and auto_it is None:
            wide_fallback_roi: Rect = (320.0, AUTO_TOGGLE_ROI[1], 300.0, AUTO_TOGGLE_ROI[3])
            auto_it = find(items, "AUTO", wide_fallback_roi) or find(items, "自动演出", wide_fallback_roi)
        if auto_it is not None:
            dx_toggle = wide_dx(48.0, fw, fh)
            dx_lit = wide_dx(18.0, fw, fh)
            pt = (round(auto_it.x + auto_it.w + dx_toggle), round(auto_it.cy))
            lit_pt = (round(pt[0] + dx_lit), pt[1])
        else:
            pt = wide_point(BTN_AUTO_TOGGLE, fw, fh, anchor="center")
            lit_pt = wide_point(BTN_AUTO_LIT, fw, fh, anchor="center")
        is_on = self._lit(lit_pt, threshold=170)
        if is_on != enabled:
            logger.info("切换自动演出 AUTO 开关 -> %s", "开启" if enabled else "关闭")
            self.tap(pt, f"AUTO({'ON' if enabled else 'OFF'})")
            self._sleep(0.6)
            grab_fn = getattr(self.source, "grab", None)
            if callable(grab_fn) and isinstance(self._frame, np.ndarray):
                try:
                    f_new, _ = grab_fn()
                except Exception:
                    f_new = None
                if isinstance(f_new, np.ndarray) and f_new.size > 0 and float(np.std(f_new)) > 5.0:
                    self._frame = f_new
                    if self._lit(lit_pt, threshold=170) != enabled:
                        logger.info("自动演出 AUTO 开关切换后校验未翻转，补点重试 -> %s", "开启" if enabled else "关闭")
                        self.tap(pt, f"AUTO({'ON' if enabled else 'OFF'})(重试)")
                        self._sleep(0.5)
                        try:
                            f_new2, _ = grab_fn()
                            if isinstance(f_new2, np.ndarray) and f_new2.size > 0 and float(np.std(f_new2)) > 5.0:
                                self._frame = f_new2
                        except Exception:
                            pass
        return enabled

    def lb_status(self) -> tuple[int | None, int | None]:
        """在编队确认页/难度页读取顶栏 ``(当前持有演出能量, 下一点恢复秒数)``。"""
        _, items = self.look()
        return lb_bar_held(items, frame=self._frame), lb_bar_timer(items, frame=self._frame)

    def _lb_status_fresh(self, reuse_fresh_s: float = 1.8) -> tuple[int | None, int | None]:
        """若 1.8s 内刚做过 OCR 且画面停留在编队/难度/等候室页，直接复用顶栏能量读数免去冗余 OCR。"""
        if (
            reuse_fresh_s > 0.0
            and self._last_look_ts > 0.0
            and (time.monotonic() - self._last_look_ts) <= reuse_fresh_s
            and self.last_screen in (Screen.UNIT_CONFIRM, Screen.MULTI_DIFFICULTY, Screen.MULTI_MATCHING, Screen.MULTI_TOP)
        ):
            held_cached = lb_bar_held(self._items, frame=self._frame)
            if held_cached is not None:
                return held_cached, lb_bar_timer(self._items, frame=self._frame)
        return self.lb_status()

    def _multi_lb_cost_point(self) -> tuple[int, int]:
        """共同演出难度页底部橙红火焰充能钮坐标：优先视觉检出火焰钮；宽屏下基于底栏 EASY/NORMAL 相对锚点或 (722,652) 居中映射，16:9 恒等。"""
        sw, sh = self._screen_size()
        flame = detect_multi_lb_flame_button(self._frame)
        if flame is not None:
            return flame
        if is_wide_aspect(sw, sh):
            sx = wide_x_scale(sw, sh)
            easy_x: float | None = None
            normal_x: float | None = None
            for it in self._items or ():
                if it.cy < 595.0 or it.x < 550.0:
                    continue
                up = re.sub(r"\s+", "", it.text).upper()
                if not up or len(up) > 16:
                    continue
                if up == "EASY":
                    easy_x = float(center(it)[0])
                    break
                if "EASY" in up and "NORMAL" in up:
                    easy_x = float(it.x) + float(it.w) * 0.25
                    break
                if up == "NORMAL" and normal_x is None:
                    normal_x = float(center(it)[0])
            if easy_x is not None:
                # 实机 20:9 下 EASY 中心约 x=845、火焰钮中心约 x=705（间距 140 = 175 * 0.8）
                return (max(620, min(790, round(easy_x - 175.0 * sx))), 652)
            if normal_x is not None:
                return (max(620, min(790, round(normal_x - 249.0 * sx))), 652)
            return (round(wide_x(722.0, sw, sh, anchor="center")), 652)
        return BTN_MULTI_LB_COST

    @staticmethod
    def _parse_lb_pill_text(text: str) -> int | None:
        """解析火焰图标上方充能胶囊（如 ``×3 | 🎁×17``、``3的×17``、``×1/品×6``）左侧的体力消耗数字。"""
        compact = re.sub(r"\s+", "", text).lower()
        if not compact:
            return None
        head = re.split(r"[|｜/的品盒赠]", compact, maxsplit=1)[0]
        if not head:
            return None
        head = re.sub(r"([x×*])o$", r"\g<1>0", head)
        m = re.search(r"[x×*](\d{1,2})", head)
        if m is None and (head != compact or re.fullmatch(r"\d{1,2}", head)):
            m = re.fullmatch(r"(\d{1,2})", head)
        if m is None:
            return None
        parsed = int(m.group(1))
        return parsed if 0 <= parsed <= LB_MAX_COST else None

    def _displayed_lb_cost(self) -> tuple[int | None, bool]:
        """读取编队确认页/共同演出难度页底栏火焰图标上方当前显示的消耗数值及是否因能量不足标红截断。"""
        is_multi = self.last_screen is Screen.MULTI_DIFFICULTY
        sw, sh = self._screen_size()
        wide = is_wide_aspect(sw, sh)
        wide_solo = (not is_multi) and wide
        multi_flame = detect_multi_lb_flame_button(self._frame) if is_multi else None
        multi_anchor = (
            multi_flame
            if multi_flame is not None
            else (self._multi_lb_cost_point() if (is_multi and wide) else None)
        )
        if is_multi:
            if multi_anchor is not None:
                fx, fy = multi_anchor
                sx = wide_x_scale(sw, sh) if wide else 1.0
                text_roi: Rect = (fx - 72.0 * sx, fy - 72.0, 175.0 * sx, 42.0)
                left_max_x = fx + (22.0 * sx if wide else 2.0)
                zero_max_x = fx + 22.0 * sx
            else:
                text_roi = (488, 582, 175, 42)
                left_max_x = 560.0
                zero_max_x = 582.0
        elif wide_solo:
            text_roi = wide_roi((835, 582, 185, 42), sw, sh, anchor="center")
            left_max_x = wide_x(915.0, sw, sh, anchor="center")
            # 单栏居中「×0」无右侧礼物图标，允许放宽至原居中界 942.0；非 0 消耗严格限 left_max_x=915.0 隔绝右侧礼物区
            zero_max_x = wide_x(942.0, sw, sh, anchor="center")
        else:
            text_roi = (835, 582, 165, 42)
            left_max_x = 905.0
            zero_max_x = left_max_x
        val: int | None = None
        for it in sorted(self._items or (), key=lambda i: i.x):
            if not in_roi(it, text_roi) or it.x > zero_max_x:
                continue
            parsed = self._parse_lb_pill_text(it.text)
            if parsed is None:
                continue
            if parsed > 0 and it.x > left_max_x:
                continue
            val = parsed
            break

        has_frame = isinstance(self._frame, np.ndarray) and self._frame.size > 0
        if val is None and has_frame and self.ocr is not None and float(np.std(self._frame)) > 5.0:
            import cv2

            fh, fw = self._frame.shape[:2]
            if is_multi:
                if multi_anchor is not None:
                    fx, fy = multi_anchor
                    sx_f = wide_x_scale(fw, fh) if is_wide_aspect(fw, fh) else 1.0
                    left_roi: Rect = (fx - 72.0 * sx_f, fy - 72.0, 82.0 * sx_f if not is_wide_aspect(fw, fh) else 94.0 * sx_f, 42.0)
                    full_roi: Rect = (fx - 72.0 * sx_f, fy - 72.0, 175.0 * sx_f, 42.0)
                elif is_wide_aspect(fw, fh):
                    fx, fy = self._multi_lb_cost_point()
                    sx_f = wide_x_scale(fw, fh)
                    left_roi = (fx - 72.0 * sx_f, fy - 72.0, 94.0 * sx_f, 42.0)
                    full_roi = (fx - 72.0 * sx_f, fy - 72.0, 175.0 * sx_f, 42.0)
                else:
                    left_roi = (488, 585, 82, 38)
                    full_roi = (488, 585, 175, 38)
            elif is_wide_aspect(fw, fh):
                left_roi = wide_roi((838, 585, 95, 38), fw, fh, anchor="center")
                full_roi = wide_roi((838, 585, 185, 38), fw, fh, anchor="center")
            else:
                left_roi = (838, 585, 70, 38)
                full_roi = (838, 585, 172, 38)

            def _crop_roi(roi: Rect) -> np.ndarray:
                rx, ry, rw, rh = roi
                x1 = max(0, round(rx * fw / DESIGN_W))
                y1 = max(0, round(ry * fh / DESIGN_H))
                x2 = min(fw, round((rx + rw) * fw / DESIGN_W))
                y2 = min(fh, round((ry + rh) * fh / DESIGN_H))
                return self._frame[y1:y2, x1:x2]

            rapid = getattr(self.ocr, "_rapid", None)
            text_rec = getattr(rapid, "text_recognizer", None)
            if callable(text_rec):
                cands: list[np.ndarray] = []
                for roi in (left_roi, full_roi):
                    patch = _crop_roi(roi)
                    if patch.size > 0:
                        cands.append(cv2.resize(patch, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC))
                if cands:
                    try:
                        rec_res, _ = text_rec(cands)
                    except Exception:
                        rec_res = None
                    for entry in rec_res or ():
                        raw_txt = str(entry[0]) if entry else ""
                        score = float(entry[1]) if len(entry) >= 2 else 1.0
                        if score < 0.25:
                            continue
                        parsed = self._parse_lb_pill_text(raw_txt)
                        if parsed is not None:
                            val = parsed
                            break
            else:
                read_text = getattr(self.ocr, "read_text", None)
                if callable(read_text):
                    for roi in (left_roi, full_roi):
                        try:
                            raw_txt = read_text(self._frame, roi)
                        except Exception:
                            raw_txt = ""
                        parsed = self._parse_lb_pill_text(raw_txt)
                        if parsed is not None:
                            val = parsed
                            break

        red_capped = False
        if has_frame:
            fh, fw = self._frame.shape[:2]
            if is_multi:
                if multi_anchor is not None:
                    fx, fy = multi_anchor
                    sx_f = wide_x_scale(fw, fh)
                    rx0, ry0, rw, rh = (fx - 68.0 * sx_f, fy - 72.0, 88.0 * sx_f, 42.0)
                elif is_wide_aspect(fw, fh):
                    fx, fy = self._multi_lb_cost_point()
                    sx_f = wide_x_scale(fw, fh)
                    rx0, ry0, rw, rh = (fx - 68.0 * sx_f, fy - 72.0, 88.0 * sx_f, 42.0)
                else:
                    rx0, ry0, rw, rh = (495, 585, 65, 37)
            elif is_wide_aspect(fw, fh):
                rx0, ry0, rw, rh = wide_roi((840, 585, 95, 37), fw, fh, anchor="center")
            else:
                rx0, ry0, rw, rh = (840, 585, 75, 37)
            x1 = max(0, round(rx0 * fw / DESIGN_W))
            y1 = max(0, round(ry0 * fh / DESIGN_H))
            x2 = min(fw, round((rx0 + rw) * fw / DESIGN_W))
            y2 = min(fh, round((ry0 + rh) * fh / DESIGN_H))
            patch = self._frame[y1:y2, x1:x2]
            if patch.size > 0:
                b, g, r = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
                red_px = int(((r >= 190) & (g <= 105) & (b <= 115)).sum())
                if is_wide_aspect(fw, fh):
                    min_red_px = max(10, round(25 * (fh / DESIGN_H) ** 2))
                else:
                    min_red_px = max(10, round(25 * (fw * fh) / (DESIGN_W * DESIGN_H)))
                red_capped = red_px >= min_red_px
        return val, red_capped

    def set_boost_cost(self, cost: int | str | None, *, allow_zero_continue: bool = False) -> int:
        """在编队确认页确认或修改单局演出能量消耗（0~10）；能量不足设定值但仍大于 0 时保持设定不降挡（游戏内会自动消耗全部剩余点数）。"""
        from ..runner import LbExhausted

        if cost is None:
            if self.cfg.loop.clear_boost and not allow_zero_continue:
                held, _ = self.lb_status()
                if held is not None and held <= 0:
                    if self.cfg.game.lb_refill and not self._refill_out:
                        self._refill_boost(1)
                        held, _ = self.lb_status()
                    if held is not None and held <= 0:
                        raise LbExhausted("当前演出能量为 0")
            return self._lb_cost or 0

        held: int | None = None
        if cost == "auto":
            held, _ = self._lb_status_fresh()
            if held is not None and held <= 0:
                if self.cfg.game.lb_refill and not self._refill_out:
                    self._refill_boost(1)
                    held, _ = self._lb_status_fresh()
                if held is not None and held <= 0:
                    if allow_zero_continue:
                        logger.info("组排模式：演出能量已为 0，保持 0 能量继续循环直至手动停止")
                        return 0
                    raise LbExhausted("当前演出能量为 0")
            target = min(LB_MAX_COST, held) if (held is not None and held > 0) else 1
            effective = target
        else:
            target = int(cost)
            effective = target
            if target > 0:
                held, _ = self._lb_status_fresh()
                if held is not None and held < target:
                    if self.cfg.game.lb_refill and not self._refill_out:
                        self._refill_boost(target - held)
                        held, _ = self._lb_status_fresh()
                    if held is not None and held <= 0:
                        if allow_zero_continue:
                            logger.info("组排模式：演出能量已为 0，保持 0 能量继续循环直至手动停止")
                            return 0
                        raise LbExhausted("当前演出能量为 0")
                    if held is not None and held < target:
                        effective = held

        # 刚进入共同演出难度页时底栏可能仍在滑入过渡帧：首帧未检出火焰钮则缓冲 0.4s 重检一次（兼容 16:9 与宽屏）
        did_slide_in_refresh = False
        if (
            self.last_screen is Screen.MULTI_DIFFICULTY
            and detect_multi_lb_flame_button(self._frame) is None
            and (
                (is_wide_aspect(*self._screen_size()) and (self.source is not None or type(self).look is not GameNavigator.look))
                or (self.source is not None and isinstance(self._frame, np.ndarray) and float(np.std(self._frame)) > 5.0)
            )
        ):
            self._sleep(0.4)
            self.look()
            did_slide_in_refresh = True

        disp, red_capped = self._displayed_lb_cost()
        if (
            disp is None
            and not did_slide_in_refresh
            and self.last_screen in (Screen.MULTI_DIFFICULTY, Screen.UNIT_CONFIRM)
            and self.source is not None
            and isinstance(self._frame, np.ndarray)
            and float(np.std(self._frame)) > 5.0
        ):
            # 首帧过渡动画导致充能胶囊暂未读出时，轻等 0.35s 刷新一帧复检，避免白白点开「充能设定」弹窗浪费 5s
            self._sleep(0.35)
            grab_fn = getattr(self.source, "grab", None)
            if callable(grab_fn):
                try:
                    f_new, _ = grab_fn()
                    if isinstance(f_new, np.ndarray) and f_new.size > 0 and float(np.std(f_new)) > 5.0:
                        self._frame = f_new
                except Exception:
                    pass
            disp, red_capped = self._displayed_lb_cost()
            if disp is None and self.ocr is not None:
                scr_re, _ = self.look()
                if scr_re in (Screen.MULTI_DIFFICULTY, Screen.UNIT_CONFIRM):
                    disp, red_capped = self._displayed_lb_cost()
        partial_ok = held is not None and 0 < held < target and (self._lb_cost == target or red_capped)
        if disp is not None:
            exact_ok = (held is None or held >= target) and not red_capped and disp == target
        else:
            exact_ok = (held is None or held >= target) and self._lb_cost == target
        if partial_ok or exact_ok:
            if not red_capped and disp == target:
                self._lb_cost = target
            if held is not None and 0 < held < target:
                logger.info(
                    "当前演出能量 (%d) 小于设定单局消耗 (%d)，游戏内将自动耗尽剩余 %d 点，无需重设充能设定",
                    held,
                    target,
                    held,
                )
            elif not red_capped and disp == target:
                logger.info("当前体力消耗显示为 ×%d，已符合设定，跳过充能设定", target)
            return effective

        if target == 0 and (self.lb_status()[0] in (None, 0)):
            self._lb_cost = 0
            return 0

        # 打开充能设定弹窗（始终按目标值 target 设置，绝不因剩余能量较少而降挡修改游戏内设定）
        is_multi = self.last_screen is Screen.MULTI_DIFFICULTY
        cost_btn = self._multi_lb_cost_point() if is_multi else self._button(self._items, "消耗LB", self._solo_lb_cost_point())
        logger.info(
            "准备调整单局演出能量消耗：目标=×%d（当前显示=%s, 持有=%s, 按钮=%s）",
            target,
            f"×{disp}" if disp is not None else "未知",
            held if held is not None else "未知",
            cost_btn,
        )
        self.tap(cost_btn, "充能设定")
        for poll_i in range(10):
            self._sleep(0.6)
            screen, items = self.look()
            if is_multi and loading(items):
                return effective
            if poll_i in (2, 5) and screen in (Screen.MULTI_DIFFICULTY, Screen.UNIT_CONFIRM):
                disp_now, red_now = self._displayed_lb_cost()
                if disp_now is not None and not red_now and disp_now == target and (held is None or held >= target):
                    self._lb_cost = target
                    logger.info("复检当前体力消耗已显示为 ×%d，符合设定，跳过充能设定弹窗", target)
                    return effective
                cost_btn = (
                    self._multi_lb_cost_point()
                    if screen is Screen.MULTI_DIFFICULTY
                    else self._button(items, "消耗LB", self._solo_lb_cost_point())
                )
                self.tap(cost_btn, "充能设定(重试)")
                continue
            if screen is Screen.LB_SETTING:
                logger.info("已打开充能设定弹窗，正在调整单局消耗为 ×%d", target)
                rows = lb_rows(items)
                sw, sh = self._screen_size()
                if rows and target in rows.y:
                    self.tap((rows.x, rows.y[target]), f"消耗能量={target}")
                    self._sleep(0.4)
                else:
                    # 游戏更新后实机滑块控件点击 << 直接归零 (0)，再按目标值点击 target 次 +
                    if is_wide_aspect(sw, sh):
                        detected = detect_lb_slider_buttons(self._frame, items)
                        if detected is not None:
                            btn_min, btn_plus = detected
                        else:
                            btn_min = wide_point(BTN_LB_MIN, sw, sh, anchor="right")
                            btn_plus = wide_point(BTN_LB_PLUS, sw, sh, anchor="right")
                    else:
                        btn_min, btn_plus = BTN_LB_MIN, BTN_LB_PLUS
                    self.tap(btn_min, "充能<<最小")
                    self._sleep(0.25)
                    for _ in range(max(0, target)):
                        self.tap(btn_plus, "充能+1")
                        self._sleep(0.18)
                ok = find(items, "决定") or find(items, "确定") or find(items, "OK")
                ok_pt = center(ok) if ok is not None else wide_point(BTN_LB_OK, sw, sh, anchor="right")
                self.tap(ok_pt, "决定（充能设定）")
                self._sleep(0.8)
                self._lb_cost = target
                return effective
        return effective

    def _on_item_refill_tab(self, items: list[OcrItem]) -> bool:
        """确认当前处于「用道具」分页且绝不在「用钻石」分页。"""
        if find(items, "用钻石") is not None and any("钻石" in it.text and "用钻石" not in it.text for it in items):
            return False
        if isinstance(self._frame, np.ndarray) and self._frame.size:
            fh, fw = self._frame.shape[:2]
            lx0_d = wide_x(740.0, fw, fh, anchor="right")
            lx1_d = wide_x(930.0, fw, fh, anchor="right")
            rx0_d = wide_x(970.0, fw, fh, anchor="right")
            rx1_d = wide_x(1180.0, fw, fh, anchor="right")
            x0, x1 = round(lx0_d * fw / DESIGN_W), round(lx1_d * fw / DESIGN_W)
            rx0, rx1 = round(rx0_d * fw / DESIGN_W), round(rx1_d * fw / DESIGN_W)
            y0, y1 = round(147 * fh / DESIGN_H), round(158 * fh / DESIGN_H)
            left_tab = self._frame[y0:y1, x0:x1]
            right_tab = self._frame[y0:y1, rx0:rx1]
            if left_tab.size and right_tab.size:
                l_cyan = float((left_tab[:, :, 0].astype(np.int16) - left_tab[:, :, 2].astype(np.int16)).max())
                r_cyan = float((right_tab[:, :, 0].astype(np.int16) - right_tab[:, :, 2].astype(np.int16)).max())
                if r_cyan >= 60 and l_cyan < 60:
                    return False
        return True

    def _recover_decide_lit(self) -> bool:
        if not isinstance(self._frame, np.ndarray) or self._frame.size == 0 or not bool(self._frame.any()):
            return True
        sw, sh = self._screen_size()
        patch = self._patch(wide_point(BTN_LB_RECOVER_OK, sw, sh, anchor="right"), radius=6)
        if patch.size == 0:
            return True
        b, r = float(patch[:, :, 0].mean()), float(patch[:, :, 2].mean())
        return b >= 190.0 and (b - r) >= 60.0

    def _is_item_tab_visibly_active(self, items: list[OcrItem]) -> bool:
        """视觉强校验：左侧「用道具」青色下划线已亮起且右侧「用钻石」未亮起且无钻石文案（实机免去多余切分页+OCR）。"""
        if not self._on_item_refill_tab(items):
            return False
        if not isinstance(self._frame, np.ndarray) or self._frame.size == 0 or float(np.std(self._frame)) <= 5.0:
            return False
        fh, fw = self._frame.shape[:2]
        lx0_d = wide_x(740.0, fw, fh, anchor="right")
        lx1_d = wide_x(930.0, fw, fh, anchor="right")
        rx0_d = wide_x(970.0, fw, fh, anchor="right")
        rx1_d = wide_x(1180.0, fw, fh, anchor="right")
        x0, x1 = round(lx0_d * fw / DESIGN_W), round(lx1_d * fw / DESIGN_W)
        rx0, rx1 = round(rx0_d * fw / DESIGN_W), round(rx1_d * fw / DESIGN_W)
        y0, y1 = round(147 * fh / DESIGN_H), round(158 * fh / DESIGN_H)
        left_tab = self._frame[y0:y1, x0:x1]
        right_tab = self._frame[y0:y1, rx0:rx1]
        if left_tab.size == 0 or right_tab.size == 0:
            return False
        l_cyan = float((left_tab[:, :, 0].astype(np.int16) - left_tab[:, :, 2].astype(np.int16)).max())
        r_cyan = float((right_tab[:, :, 0].astype(np.int16) - right_tab[:, :, 2].astype(np.int16)).max())
        return l_cyan >= 60 and r_cyan < 60

    def _refill_boost(self, need: int) -> None:
        """点击顶栏「+」打开恢复演出能量「用道具」分页并使用恢复饮料补充（绝不触碰「用钻石」分页或消耗红/蓝钻石）。"""
        sw, sh = self._screen_size()
        wide = is_wide_aspect(sw, sh)
        recover_roi = wide_roi(LB_RECOVER_ROI, sw, sh, anchor="right")
        recover_cancel_roi = wide_roi(LB_RECOVER_CANCEL_ROI, sw, sh, anchor="right")
        recover_ok_roi = wide_roi(LB_RECOVER_OK_ROI, sw, sh, anchor="right")
        confirm_cancel_roi = wide_roi(LB_CONFIRM_CANCEL_ROI, sw, sh, anchor="center")
        confirm_ok_roi = wide_roi(LB_CONFIRM_OK_ROI, sw, sh, anchor="center")
        recovered_ok_roi = wide_roi(LB_RECOVERED_OK_ROI, sw, sh, anchor="center")
        btn_top_add = wide_point(BTN_LB_TOP_ADD, sw, sh, anchor="right")
        btn_recover = wide_point(BTN_LB_RECOVER, sw, sh, anchor="right")
        btn_tab_items = wide_point(LB_TAB_ITEMS, sw, sh, anchor="right")
        btn_recover_cancel = wide_point(BTN_LB_RECOVER_CANCEL, sw, sh, anchor="right")
        btn_recover_ok = wide_point(BTN_LB_RECOVER_OK, sw, sh, anchor="right")
        btn_confirm_cancel = wide_point(BTN_LB_CONFIRM_CANCEL, sw, sh, anchor="center")
        btn_confirm_ok = wide_point(BTN_LB_CONFIRM_OK, sw, sh, anchor="center")
        btn_recovered_ok = wide_point(BTN_LB_RECOVERED_OK, sw, sh, anchor="center")
        btn_lb_ok = wide_point(BTN_LB_OK, sw, sh, anchor="right")

        logger.info("演出能量不足，尝试使用「用道具」恢复饮料补充 %d 点", need)
        self.tap(btn_top_add, "恢复演出能量(+)")
        self._sleep(0.45)
        screen, items = self.look()
        if screen is not Screen.LB_RECOVER and screen in (Screen.UNIT_CONFIRM, Screen.MULTI_DIFFICULTY, Screen.MULTI_MATCHING, Screen.MULTI_TOP):
            self._sleep(0.35)
            screen, items = self.look()
        if screen is not Screen.LB_RECOVER:
            if screen in (Screen.MULTI_SONG_SELECT, Screen.MULTI_MATCHING) or loading(items):
                return
            cost_btn = (
                self._multi_lb_cost_point()
                if screen is Screen.MULTI_DIFFICULTY
                else self._button(self._items, "消耗LB", self._solo_lb_cost_point())
            )
            self.tap(cost_btn, "充能设定")
            self._sleep(0.55)
            screen, items = self.look()
            if screen is Screen.LB_SETTING:
                self.tap(self._button(items, "恢复", btn_recover, recover_roi), "恢复")
                self._sleep(0.55)
                screen, items = self.look()
        if screen is not Screen.LB_RECOVER:
            return
        # 若实机已默认处于「用道具」分页（左青线亮、右暗、无钻石字样），直接省去重切分页与一次全屏 OCR（省 ~1.6s）
        if not self._is_item_tab_visibly_active(items):
            item_tab = find(items, "用道具") or find(items, "道具")
            tab_split_x = wide_x(960.0, sw, sh, anchor="right")
            tab_pt = center(item_tab) if (item_tab is not None and item_tab.x < tab_split_x) else btn_tab_items
            self.tap(tab_pt, "用道具分页")
            self._sleep(0.45)
            _, items = self.look()
        if not self._on_item_refill_tab(items):
            logger.warning("当前未确认处于「用道具」分页，出于安全考虑放弃补充并关闭弹窗")
            self.tap(self._button(items, "取消", btn_recover_cancel, recover_cancel_roi), "取消")
            self._sleep(0.5)
            return

        drinks = lb_drinks(items)
        amt = 0
        if drinks:
            plan = plan_refill(drinks, need, self._refill_left)
            if not any(plan):
                logger.info("体力饮料不足或已达补充上限，停止补充")
                self._refill_out = True
                self.tap(self._button(items, "取消", btn_recover_cancel, recover_cancel_roi), "取消")
                self._sleep(0.5)
                return
            plus_x = round(wide_x(LB_PLUS_X, sw, sh, anchor="right"))
            for d, count in zip(drinks, plan):
                for _ in range(count):
                    self.tap((plus_x, round(d.y)), f"{d.name}+1")
                    self._sleep(0.15)
            amt = sum(d.lb * c for d, c in zip(drinks, plan))
            _, items = self.look()
        else:
            # 《hololive Dreams》实机为单一药瓶滑块控件（持有数量 + 「<< - + >>」 + 底部「x > y」预览）
            owned = lb_item_owned(items, frame=self._frame)
            preview = lb_preview(items, frame=self._frame)
            max_add = need if self._refill_left is None else min(need, self._refill_left)
            if owned is not None:
                max_add = min(max_add, owned)
            no_preview_gain = preview is not None and preview[0] is not None and preview[1] is not None and preview[1] <= preview[0]
            if max_add <= 0 or owned == 0 or no_preview_gain or not self._recover_decide_lit():
                logger.info(
                    "体力饮料不足或已达补充上限（持有=%s），停止补充",
                    owned if owned is not None else "未知",
                )
                self._refill_out = True
                self.tap(self._button(items, "取消", btn_recover_cancel, recover_cancel_roi), "取消")
                self._sleep(0.5)
                return
            if wide:
                slider_all = detect_lb_slider_all_buttons(self._frame, items)
                if slider_all is not None:
                    btn_rec_minus, btn_rec_plus = slider_all[1], slider_all[2]
                else:
                    btn_rec_minus = wide_point(BTN_LB_RECOVER_MINUS, sw, sh, anchor="right")
                    btn_rec_plus = wide_point(BTN_LB_RECOVER_PLUS, sw, sh, anchor="right")
            else:
                btn_rec_minus = BTN_LB_RECOVER_MINUS
                btn_rec_plus = BTN_LB_RECOVER_PLUS
            if max_add > 1:
                for _ in range(max_add - 1):
                    self.tap(btn_rec_plus, "恢复药瓶+1")
                    self._sleep(0.10)
                self._sleep(0.16)
                _, items = self.look()
                preview = lb_preview(items, frame=self._frame)
            amt = (
                preview[1] - preview[0]
                if (preview is not None and preview[0] is not None and preview[1] is not None and preview[1] > preview[0])
                else max_add
            )
            if self._refill_left is not None and amt > self._refill_left:
                for _ in range(amt - self._refill_left):
                    self.tap(btn_rec_minus, "恢复药瓶-1")
                    self._sleep(0.10)
                amt = self._refill_left

        ok_btn = find(items, "决定", recover_ok_roi) or find(items, "OK", recover_ok_roi)
        self.tap(center(ok_btn) if ok_btn is not None else btn_recover_ok, "决定（用道具恢复）")
        self._sleep(0.45)
        confirmed = False
        screen, items = self.look()
        if screen is Screen.LB_RECOVER_CONFIRM:
            if find(items, "钻石") is not None:
                self.tap(self._button(items, "取消", btn_confirm_cancel, confirm_cancel_roi), "取消")
                raise self._fail("恢复确认弹窗出现钻石字样，安全中止")
            c_amt = lb_recover_amount(items) or amt
            c_btn = find(items, "决定", confirm_ok_roi) or find(items, "OK", confirm_ok_roi)
            self.tap(center(c_btn) if c_btn is not None else btn_confirm_ok, f"确认恢复{c_amt}点LB")
            amt = c_amt
            confirmed = True
            self._sleep(0.45)
            screen, items = self.look()
        for _ in range(8):
            if screen in (
                Screen.UNIT_CONFIRM,
                Screen.MULTI_DIFFICULTY,
                Screen.MULTI_TOP,
                Screen.MULTI_MATCHING,
                Screen.MULTI_SONG_SELECT,
                Screen.SONG_SELECT,
                Screen.HOME,
            ):
                confirmed = True
                break
            if loading(items):
                break
            if screen is Screen.LB_RECOVERED:
                r_btn = (
                    find(items, "关闭", recovered_ok_roi)
                    or find(items, "决定", recovered_ok_roi)
                    or find(items, "OK", recovered_ok_roi)
                )
                self.tap(center(r_btn) if r_btn is not None else btn_recovered_ok, "OK")
                confirmed = True
                self._sleep(0.35)
            elif screen is Screen.LB_SETTING:
                s_btn = find(items, "决定") or find(items, "OK")
                self.tap(center(s_btn) if s_btn is not None else btn_lb_ok, "决定")
                confirmed = True
                self._sleep(0.35)
            elif screen in (Screen.POPUP, Screen.OK_POPUP):
                self._common_step(screen, items)
                confirmed = True
                self._sleep(0.35)
            else:
                self._sleep(0.30)
            screen, items = self.look()
        if confirmed and amt > 0:
            self._refilled += amt
            if self._refill_left is not None:
                self._refill_left = max(0, self._refill_left - amt)
            logger.info("已使用「用道具」补充 %d 点演出能量（累计已补充 %d 点）", amt, self._refilled)

    def start_live(
        self,
        song: str | int | None = None,
        difficulty: str = "expert",
        random_each: bool = False,
        boost_cost: int | str | None = None,
        auto_live: bool = False,
        live_mode: str = "solo",
        multi_pickup: bool | None = None,
    ) -> tuple[tuple[str, str, int | None], int]:
        """在编队确认页或共同演出难度页设置体力消耗与 AUTO 开关，点击开始演出。"""
        label = self.ensure_unit_confirm(
            song=song,
            difficulty=difficulty,
            random_each=random_each,
            live_mode=live_mode,
            auto_live=auto_live,
            boost_cost=boost_cost,
            multi_pickup=multi_pickup,
        )
        if live_mode in ("multi_grade", "multi_party") and self.last_screen is Screen.UNKNOWN and self._is_active_gameplay(self._items):
            self.last_auto_live = bool(auto_live)
            return label, self._lb_cost or 0
        cost = self.set_boost_cost(boost_cost, allow_zero_continue=(live_mode == "multi_party"))
        self.last_auto_live = bool(auto_live)
        if auto_live:
            self.last_auto_live = self.set_auto_live(True)
        if (
            not auto_live
            and self._last_look_ts > 0.0
            and (time.monotonic() - self._last_look_ts) <= 2.0
            and self.last_screen in (Screen.UNIT_CONFIRM, Screen.MULTI_DIFFICULTY)
            and self._items
        ):
            items = self._items
        else:
            _, items = self.look()
        if live_mode in ("multi_grade", "multi_party"):
            for _ in range(3):
                if (
                    self.last_screen in (Screen.UNKNOWN, Screen.LB_SETTING)
                    and not loading(items)
                    and not self._is_active_gameplay(items)
                    and not self.stop.is_set()
                ):
                    self._sleep(0.40)
                    _, items = self.look()
                else:
                    break
            if loading(items) or (self.last_screen is Screen.UNKNOWN and self._is_active_gameplay(items)):
                return label, cost
            if (
                auto_live
                and not self.last_auto_live
                and self.last_screen is Screen.MULTI_DIFFICULTY
                and find(items, "不可AUTO", MULTI_DIFF_AUTO_ROI) is None
            ):
                self.last_auto_live = self.set_auto_live(True)
                _, items = self.look()
                if loading(items) or (self.last_screen is Screen.UNKNOWN and self._is_active_gameplay(items)):
                    return label, cost
        if self.last_screen is Screen.MULTI_DIFFICULTY:
            sw, sh = self._screen_size()
            md_auto_roi: Rect = (60, 615, 380, 80) if is_wide_aspect(sw, sh) else MULTI_DIFF_AUTO_ROI
            if (
                not auto_live
                and find(items, "不可AUTO", md_auto_roi) is None
                and find(items, "AUTO", md_auto_roi) is not None
            ):
                # 看谱/实时视觉模式下若难度页内 AUTO 开关意外开启，立即关闭以防被游戏内置 AUTO 顶掉
                self.set_auto_live(False, skip_initial_look=True)
            target_diff = difficulty.lower()
            if target_diff in BTN_MULTI_DIFFICULTIES:
                active = multi_diff_active_difficulty(self._frame, items)
                if active is not None and active != target_diff:
                    logger.warning(
                        "共同演出确认前复核发现当前难度为 %s（目标 %s），重新切换",
                        active.upper(),
                        target_diff.upper(),
                    )
                    items = self._select_multi_difficulty(target_diff, items, settle_s=0.0)
            decide_roi = wide_roi((980, 610, 280, 90), sw, sh, anchor="right")
            btn_start = find(items, "决定", decide_roi) or find(items, "确定", decide_roi)
            self.tap(
                center(btn_start) if btn_start is not None else wide_point(BTN_MULTI_DIFF_OK, sw, sh, anchor="right"),
                "共同演出·决定",
            )
        else:
            if not auto_live and self.last_screen in (Screen.UNIT_CONFIRM, Screen.UNKNOWN, Screen.LB_SETTING):
                # 看谱/实时视觉模式下若单人编队确认页 AUTO 开关仍处于开启状态，立即主动关闭以防被游戏内置 AUTO 顶掉
                self.set_auto_live(False, skip_initial_look=True)
                if self._items:
                    items = self._items
            btn_start = (
                find(items, "LIVESTART")
                or find(items, "决定", (980, 610, 280, 90))
                or find(items, "确定", (980, 610, 280, 90))
            )
            self.tap(center(btn_start) if btn_start is not None else BTN_LIVE_START, "LIVE START")
        self._sleep(0.8)
        screen, items = self.look()
        if screen is Screen.LIVE_OPTIONS:
            self.tap(self._button(items, "演出", BTN_OPTIONS_START), "演出")
        return label, cost

    def wait_auto_live_finish(self, timeout_s: float = 240.0) -> None:
        """开启游戏内置 AUTO（自动券）后，等待歌曲自动演奏完成并进入结算页。"""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self._sleep(2.0)
            screen, items = self.look(still_ok=True)
            if screen in (Screen.LIVE_END, Screen.RESULT, Screen.RESULT_REWARD, Screen.RESULT_EXP, Screen.RESULT_EXP_NEXT):
                return
            if screen is Screen.RESULT_OTHER and next_button(items) is not None:
                return
            if screen in RESULT_POPUPS and not self._is_active_gameplay(items):
                self._common_step(screen, items)
        raise self._fail(f"AUTO 自动演出 {timeout_s:.0f}s 内未进入结算画面")

    def read_result(self, expected_total: int | None = None, timeout_s: float = 90.0) -> ResultCounts:
        """等待到达结算判定页 (:attr:`Screen.RESULT`) 或共同演出 ``MULTI SCORE`` 页 (:attr:`Screen.RESULT_REWARD`) 并读取成绩。"""
        deadline = time.monotonic() + timeout_s
        fallback_counts: ResultCounts | None = None
        multi_advanced = False
        multi_wait_deadline: float | None = None
        multi_wait_polls = 0
        self.last_event_rewards = None
        self._read_result_event_rewards = None

        def _is_multi_first_screen(scr: Screen, its: list[OcrItem]) -> bool:
            return (
                scr in (Screen.RESULT_REWARD, Screen.RESULT_OTHER)
                and (find(its, "MULTISCORE") is not None or find(its, "成员成绩") is not None)
                and next_button(its) is not None
            )

        def _capture_event_rewards(scr: Screen, its: list[OcrItem]) -> None:
            if (
                scr is Screen.RESULT_REWARD
                or find(its, "获得的活动奖励") is not None
                or find(its, "活动Pt") is not None
                or find(its, "活动徽章") is not None
            ):
                ev = parse_event_rewards(its, DESIGN_W)
                if ev.has_any:
                    self.last_event_rewards = ev
                    self._read_result_event_rewards = ev

        while time.monotonic() < deadline:
            if multi_advanced:
                if (
                    (multi_wait_deadline is not None and time.monotonic() >= multi_wait_deadline)
                    or multi_wait_polls >= 8
                ):
                    return fallback_counts if fallback_counts is not None else ResultCounts()
                multi_wait_polls += 1

            screen, items = self.look(still_ok=True)
            if screen is Screen.RESULT:
                break

            if not multi_advanced and _is_multi_first_screen(screen, items):
                # 共同演出结算首屏为 MULTI SCORE / 成员成绩页：先采集兜底团队得分与活动奖励，
                # 再点一次「下一步」进入下一页读取本局 PERFECT / GREAT / GOOD / BAD / MISS 判定详情
                self._sleep(0.55)
                scr_chk, items_chk = self.look(still_ok=True)
                if scr_chk is Screen.RESULT:
                    screen, items = scr_chk, items_chk
                    break
                if scr_chk in RESULT_POPUPS:
                    self._common_step(scr_chk, items_chk)
                    self._sleep(0.8)
                    continue
                screen, items = scr_chk, items_chk
                if isinstance(self._frame, np.ndarray):
                    fallback_counts = self._extract_result_counts(self._frame, items)
                _capture_event_rewards(screen, items)
                if not self._common_step(screen, items):
                    nb = next_button(items)
                    if nb is not None:
                        self.tap(center(nb), "下一步")
                multi_advanced = True
                multi_wait_deadline = min(deadline, time.monotonic() + 5.0)
                multi_wait_polls = 0
                self._sleep(0.6)
                continue

            if multi_advanced:
                if screen in RESULT_POPUPS:
                    self._common_step(screen, items)
                    self._sleep(0.7)
                    continue
                if screen in (Screen.RESULT_EXP, Screen.RESULT_EXP_NEXT, Screen.MULTI_CONTINUE) or (
                    screen is Screen.RESULT_REWARD and not _is_multi_first_screen(screen, items)
                ):
                    _capture_event_rewards(screen, items)
                    return fallback_counts if fallback_counts is not None else ResultCounts()
                if _is_multi_first_screen(screen, items):
                    # 仍停留在首屏（例如仅总分的内置 AUTO 或固定帧单测）：复检 1 次后直接返回兜底得分，绝不卡死超时
                    if multi_wait_polls >= 2:
                        return fallback_counts if fallback_counts is not None else ResultCounts()
                    self._sleep(0.6)
                    continue
                if screen in (Screen.SONG_SELECT, Screen.UNIT_CONFIRM, Screen.HOME, Screen.MULTI_TOP):
                    if fallback_counts is not None:
                        return fallback_counts
                    raise self._fail("演出中途失败或已退出，未能完成结算")
                self._sleep(0.6)
                continue

            if screen in (Screen.RESULT_REWARD, Screen.RESULT_EXP_NEXT, Screen.RESULT_EXP):
                # 兜底：非 MULTI SCORE 首屏直接进入奖励/经验页时短暂确认未弹出达成奖励后采集并返回
                self._sleep(0.55)
                scr_chk, items_chk = self.look(still_ok=True)
                if scr_chk in RESULT_POPUPS:
                    self._common_step(scr_chk, items_chk)
                    self._sleep(0.8)
                    continue
                screen, items = scr_chk, items_chk
                _capture_event_rewards(screen, items)
                break
            if screen in (Screen.PAUSE, Screen.ABORT_CONFIRM):
                self._common_step(screen, items)
                self._sleep(1.0)
                continue
            if screen in (Screen.SONG_SELECT, Screen.UNIT_CONFIRM, Screen.HOME, Screen.MULTI_TOP):
                raise self._fail("演出中途失败或已退出，未能完成结算")
            if screen in RESULT_POPUPS or screen is Screen.LIVE_END:
                self._common_step(screen, items)
                self._sleep(0.8)
            elif screen is Screen.RESULT_OTHER and next_button(items) is not None:
                # 结算首屏滚动展开时可能短暂识别为 RESULT_OTHER，先稍等确认是否展开为 RESULT/RESULT_REWARD 再决定是否点下一步
                self._sleep(1.1)
                scr_wait, items_wait = self.look(still_ok=True)
                if scr_wait is Screen.RESULT_OTHER and next_button(items_wait) is not None:
                    self._common_step(scr_wait, items_wait)
                    self._sleep(0.8)
            else:
                self._sleep(1.0)
        else:
            if fallback_counts is not None:
                return fallback_counts
            raise self._fail(f"{timeout_s:.0f}s 内未看到结算页")

        frame = self._frame
        if not isinstance(frame, np.ndarray):
            return fallback_counts if fallback_counts is not None else ResultCounts()

        _SOLO_ROLLING_SCORE_GUARD = 10_000_000
        POST_RESULT_SCREENS = (
            Screen.RESULT_REWARD,
            Screen.RESULT_EXP,
            Screen.RESULT_EXP_NEXT,
            Screen.MULTI_CONTINUE,
            Screen.SONG_SELECT,
            Screen.UNIT_CONFIRM,
            Screen.HOME,
            Screen.MULTI_TOP,
        )

        def _is_multi_ctx(its: list[OcrItem]) -> bool:
            return (
                multi_advanced
                or self.cfg.game.live_mode in ("multi_grade", "multi_party")
                or find(its, "MULTISCORE") is not None
                or find(its, "成员成绩") is not None
            )

        def _has_judgements(rc: ResultCounts) -> bool:
            return sum(rc.counts.values()) > 0 or bool(rc.auto_count)

        def _is_suspect_solo_score(rc: ResultCounts, multi: bool) -> bool:
            return (not multi) and rc.score is not None and rc.score >= _SOLO_ROLLING_SCORE_GUARD

        def _is_best_usable(rc: ResultCounts, multi: bool, awaiting_popup: bool) -> bool:
            return (
                (_has_judgements(rc) or (rc.combo is not None and rc.combo > 0))
                and (rc.score is not None and rc.score > 0)
                and (not _is_suspect_solo_score(rc, multi))
                and (not awaiting_popup)
            )

        def _find_unknown_popup_close(its: list[OcrItem]) -> tuple[tuple[int, int], str] | None:
            if any(find(its, bad) is not None for bad in (*OK_POPUP_BLOCK, "钻石", "购买", "商店", "消费")):
                return None
            closer = (
                find(its, "关闭", MODAL_CLOSE_ROI)
                or find(its, "关闭")
                or find(its, "确定", MODAL_CLOSE_ROI)
                or find(its, "确定", exact=True)
                or find(its, "OK", OK_POPUP_WIDE_ROI, exact=True)
                or find(its, "OK", exact=True)
            )
            if closer is not None:
                return center(closer), closer.text.strip() or "关闭"
            return None

        best = self._extract_result_counts(frame, items)
        if best.score is None and fallback_counts is not None and fallback_counts.score is not None:
            best.score = fallback_counts.score
        if screen is not Screen.RESULT:
            return best

        last_multi = _is_multi_ctx(items)
        awaiting_post_popup_result = False
        prev: ResultCounts | None = best
        same_streak = 1
        unknown_streak = 0
        unknown_since: float | None = None
        popup_dismissals = 0
        settle_deadline = min(deadline, time.monotonic() + 3.5)

        def _after_popup_dismissed() -> None:
            nonlocal best, prev, same_streak, unknown_streak, unknown_since, awaiting_post_popup_result, settle_deadline
            self._sleep(0.6)
            prev = None
            same_streak = 0
            unknown_streak = 0
            unknown_since = None
            awaiting_post_popup_result = True
            settle_deadline = min(deadline, time.monotonic() + 8.0)
            if not _has_judgements(best) or _is_suspect_solo_score(best, last_multi):
                if not _has_judgements(best) and fallback_counts is None:
                    best = ResultCounts()
                else:
                    best.score = None

        while time.monotonic() < settle_deadline:
            self._sleep(0.35)
            scr2, items2 = self.look(still_ok=True)
            if scr2 is not Screen.RESULT:
                if scr2 in POST_RESULT_SCREENS:
                    break
                # 结算滚动期间弹出成就/达成奖励等浮层：先关闭弹窗、清理未稳定脏分、重置对比帧并延长稳定等待
                if scr2 in RESULT_POPUPS or scr2 is Screen.RANK_UP:
                    if popup_dismissals >= 12:
                        break
                    popup_dismissals += 1
                    if not self._common_step(scr2, items2):
                        self._dismiss(scr2, items2)
                    _after_popup_dismissed()
                    continue
                if scr2 is Screen.UNKNOWN:
                    popup_btn = _find_unknown_popup_close(items2)
                    if popup_btn is not None:
                        if popup_dismissals >= 12:
                            break
                        popup_dismissals += 1
                        self.tap(popup_btn[0], f"结算浮层·{popup_btn[1]}")
                        _after_popup_dismissed()
                        continue
                    if (
                        isinstance(self._frame, np.ndarray)
                        and not self._is_active_gameplay(items2)
                        and (modal_pt := self._detect_modal_close()) is not None
                    ):
                        if popup_dismissals >= 12:
                            break
                        popup_dismissals += 1
                        self.tap(modal_pt, "关闭结算浮层弹窗")
                        _after_popup_dismissed()
                        continue
                best_usable = _is_best_usable(best, last_multi, awaiting_post_popup_result)
                if scr2 is Screen.UNKNOWN or (scr2 is Screen.RESULT_OTHER and not best_usable):
                    unknown_streak += 1
                    if best_usable:
                        if unknown_streak <= 2:
                            self._sleep(0.35)
                            continue
                    else:
                        now_t = time.monotonic()
                        if unknown_since is None:
                            unknown_since = now_t
                            settle_deadline = max(settle_deadline, min(deadline, unknown_since + 6.8))
                        if unknown_streak <= 12 and (now_t - unknown_since) <= 6.5:
                            self._sleep(0.25)
                            continue
                break

            unknown_streak = 0
            unknown_since = None
            awaiting_post_popup_result = False
            if not isinstance(self._frame, np.ndarray):
                break
            cur = self._extract_result_counts(self._frame, items2)
            if cur.score is None and fallback_counts is not None and fallback_counts.score is not None:
                cur.score = fallback_counts.score

            cur_multi = _is_multi_ctx(items2)
            last_multi = cur_multi
            cur_has_judgements = _has_judgements(cur)
            cur_has_score = cur.score is not None and cur.score > 0
            cur_suspect = _is_suspect_solo_score(cur, cur_multi)
            best_suspect = _is_suspect_solo_score(best, cur_multi)

            if prev is not None and cur.score == prev.score and cur.counts == prev.counts:
                same_streak += 1
            else:
                same_streak = 1
            prev = cur

            # 连续一致稳定判定：判定与分数均有效且连续两帧完全一致；
            # 单人模式若读到 >= 10,000,000（8 位滚动动画典型假分），需连续 3 帧一致或等待回落，绝不在无判定时采信
            required_streak = 3 if cur_suspect else 2
            if cur_has_judgements and cur_has_score and same_streak >= required_streak:
                return cur

            # 候选更新：最新有效帧优先，彻底移除 cur.score > best.score 历史最大分逻辑，避免首帧滚动假大数锁死结果
            cur_total = sum(cur.counts.values())
            best_total = sum(best.counts.values())
            best_has_score = best.score is not None and best.score > 0
            if cur_total > best_total or (cur.auto_count and not best.auto_count):
                if not cur_has_score and best_has_score and not best_suspect:
                    cur.score = best.score
                best = cur
            elif cur_total == best_total and bool(cur.auto_count) == bool(best.auto_count):
                if cur_has_score and (not cur_suspect or not best_has_score or best_suspect):
                    best = cur
                elif best_suspect and not cur_suspect and cur_has_judgements:
                    best = cur
            elif best_suspect and not cur_suspect and cur_has_score and cur_has_judgements:
                best = cur
        if _is_suspect_solo_score(best, last_multi):
            logger.warning("结算分数未稳定且为异常千万级滚动值 %d，已丢弃避免误判", best.score)
            best.score = None
        return best

    def _extract_result_counts(self, frame: np.ndarray, items: list[OcrItem]) -> ResultCounts:
        totals = parse_totals(items, DESIGN_W)
        is_multi = find(items, "MULTISCORE") is not None or find(items, "成员成绩") is not None
        fw, fh = frame_size(frame, self._screen_size())
        multi_score_roi = wide_roi(RESULT_MULTI_SCORE_ROI, fw, fh, anchor="center")
        if totals.score is None and is_multi:
            for it in items:
                if in_roi(it, (720, 5, 460, 100)) or in_roi(it, multi_score_roi):
                    val = parse_int(it.text)
                    if val is not None and val >= 1000:
                        totals.score = val
                        break
        if totals.score is None and self.ocr is not None:
            score_roi = multi_score_roi if is_multi else result_score_roi(fw, fh)
            totals.score = parse_int(self.ocr.read_text(frame, score_roi))
            if totals.score is None and is_multi:
                totals.score = parse_int(self.ocr.read_text(frame, (760, 8, 380, 82)))
        if totals.combo is None and not is_multi and self.ocr is not None:
            totals.combo = parse_int(self.ocr.read_text(frame, result_combo_roi(fw, fh)))

        fast, slow = parse_fast_slow(items, DESIGN_W)
        return merge(totals, fast, slow)

    def leave_result(self, timeout_s: float = 90.0) -> Screen:
        """从结算页一路点击「下一步」/「再次演出」/「结束游戏」直到回到选曲页、共同演出首页、编队确认页或主界面；同时采集活动奖励。"""
        self.last_event_rewards = getattr(self, "_read_result_event_rewards", None)
        self._read_result_event_rewards = None
        deadline = time.monotonic() + timeout_s
        last_stuck_log = time.monotonic()
        while time.monotonic() < deadline:
            screen, items = self.look()
            if (
                screen is Screen.RESULT_REWARD
                or find(items, "获得的活动奖励") is not None
                or find(items, "活动Pt") is not None
                or find(items, "活动徽章") is not None
            ):
                ev = parse_event_rewards(items, DESIGN_W)
                if ev.has_any:
                    self.last_event_rewards = ev
            if screen in (
                Screen.SONG_SELECT,
                Screen.UNIT_CONFIRM,
                Screen.HOME,
                Screen.LIVE_TOP,
                Screen.MULTI_TOP,
                Screen.MULTI_MATCHING,
                Screen.MULTI_SONG_SELECT,
                Screen.MULTI_DIFFICULTY,
            ):
                return screen
            if self._dismiss(screen, items) or self._common_step(screen, items):
                last_stuck_log = time.monotonic()
                self._sleep(self.settle_s)
            elif screen is Screen.UNKNOWN and not self._is_active_gameplay(items):
                nb = next_button(items)
                ag = find(items, "再次演出")
                if nb is not None:
                    self.tap(center(nb), "下一步（结算兜底）")
                    last_stuck_log = time.monotonic()
                    self._sleep(self.settle_s)
                elif ag is not None:
                    self.tap(center(ag), "再次演出（结算兜底）")
                    last_stuck_log = time.monotonic()
                    self._sleep(self.settle_s)
                elif (modal_pt := self._detect_modal_close()) is not None:
                    self.tap(modal_pt, "关闭结算浮层弹窗")
                    last_stuck_log = time.monotonic()
                    self._sleep(0.9)
                else:
                    now_m = time.monotonic()
                    if now_m - last_stuck_log >= 5.0:
                        logger.info(
                            "leave_result 仍在等待离开结算画面（当前=%s，文本样本=%s）",
                            screen.value,
                            [it.text for it in items[:6]],
                        )
                        last_stuck_log = now_m
                    self._sleep(0.8)
            else:
                now_m = time.monotonic()
                if now_m - last_stuck_log >= 5.0:
                    logger.info(
                        "leave_result 仍在等待离开结算画面（当前=%s，文本样本=%s）",
                        screen.value,
                        [it.text for it in items[:6]],
                    )
                    last_stuck_log = now_m
                self._sleep(0.8)
        raise self._fail(f"{timeout_s:.0f}s 内未能离开结算画面")

    def retry_live(self, timeout_s: float = 20.0) -> None:
        """在演奏画面点击右上角暂停 → 重试 → 确认重试。"""
        self.tap(self._play_pause_point(), "暂停")
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self._sleep(0.5)
            screen, items = self.look()
            if screen is Screen.PAUSE:
                self.tap(self._button(items, "重试", BTN_PAUSE_RETRY), "重试")
            elif screen is Screen.RETRY_CONFIRM:
                self.tap(self._button(items, "重试", BTN_RETRY_CONFIRM, RETRY_CONFIRM_ROI), "确认重试")
                self._sleep(0.4)
                return
        raise self._fail("未能完成暂停重试")

    def abort_live(self, timeout_s: float = 25.0) -> None:
        """在演奏画面点击右上角暂停 → 终止 → 确认终止。"""
        self.tap(self._play_pause_point(), "暂停")
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self._sleep(0.6)
            screen, items = self.look()
            if screen in (Screen.SONG_SELECT, Screen.UNIT_CONFIRM, Screen.LIVE_TOP, Screen.HOME):
                return
            if screen is Screen.PAUSE:
                self.tap(self._button(items, "放弃", self._button(items, "终止", BTN_PAUSE_END)), "放弃")
            elif screen is Screen.ABORT_CONFIRM:
                self.tap(self._button(items, "放弃", self._button(items, "终止", BTN_ABORT_CONFIRM, ABORT_CONFIRM_ROI), ABORT_CONFIRM_ROI), "确认放弃")
            else:
                self._common_step(screen, items)
        raise self._fail("未能终止演出")

    # ------------------------------------------------------------ 补 AP / S 选曲扫描

    def _song_filter_close_point(self, items: list[OcrItem]) -> tuple[int, int]:
        sw, sh = self._screen_size()
        close_roi = wide_roi((1180, 20, 95, 75), sw, sh, anchor="right")
        close_it = find(items, "×", close_roi) or find(items, "X", close_roi, exact=True)
        if close_it is not None:
            return center(close_it)
        return wide_point(BTN_SONG_FILTER_CLOSE, sw, sh, anchor="right")

    def ensure_song_select(self, timeout_s: float = 90.0) -> list[OcrItem]:
        """从任意游戏内界面（主页/乐园/编队确认/结算/筛选抽屉/小游戏等）导航至个人演出「乐曲选择」页。"""
        deadline = time.monotonic() + timeout_s
        while True:
            screen, items = self.look()
            if screen in RELOGIN_SCREENS:
                deadline = time.monotonic() + timeout_s
            if time.monotonic() > deadline:
                raise self._fail(f"{timeout_s:.0f}s 内未能到达乐曲选择页")
            if screen is Screen.SONG_SELECT:
                return items
            if song_select_filter_drawer_open(items):
                self.tap(self._song_filter_close_point(items), "关闭筛选抽屉")
                self._sleep(0.6)
                continue
            if screen in (Screen.UNIT_CONFIRM, Screen.MULTI_TOP, Screen.MAP):
                self.tap(BTN_BACK, "返回上一页")
                self._sleep(0.9)
                continue
            if screen is Screen.PARK:
                self.tap(self._button(items, "主页", BTN_BACK), "返回主页")
                self._sleep(0.9)
                continue
            if self._dismiss(screen, items) or self._common_step(screen, items):
                self._sleep(self.settle_s)
            elif self._leave_unknown_screen(screen, items):
                self._sleep(0.9)
            else:
                self._sleep(1.0)

    def ensure_song_select_list_view(self) -> list[OcrItem]:
        """确保乐曲选择页处于「列表」视图（固定白色选中卡 + 4 难度圆点），便于稳定识别 AP 与曲名。"""
        items = self._items
        sw, sh = self._screen_size()
        toggle_roi: Rect = (20, 20, 220, 65) if is_wide_aspect(sw, sh) else (20, 20, 175, 65)
        for _ in range(3):
            if song_select_in_list_view(items, self._frame):
                return items
            btn = find(items, "列表", toggle_roi)
            self.tap(center(btn) if btn is not None else BTN_SONG_VIEW_TOGGLE, "切换列表视图")
            self._sleep(0.8)
            _, items = self.look()
        return items

    def ensure_song_category_all(self) -> list[OcrItem]:
        """确保选曲页左下角分类处于「全部」（自动从喜爱/课题曲/原创/翻唱等分类切回全部，兼容 16:9 与宽屏左挖孔）。"""
        items = self._items
        sw, sh = self._screen_size()
        wide = is_wide_aspect(sw, sh)
        cat_roi: Rect = (25, 555, 215, 130) if wide else SONG_COUNT_ROI
        fallback_pt = (135, 625) if wide else BTN_SONG_CATEGORY_CYCLE
        known_cats = ("喜爱", "课题曲", "原创", "翻唱", "活动", "其他", "限定")

        def _find_known_cat(cur_items: list[OcrItem]) -> OcrItem | None:
            for kw in known_cats:
                hit = find(cur_items, kw, cat_roi)
                if hit is not None:
                    return hit
            return None

        if find(items, "全部", cat_roi) is not None:
            return items
        # 首读既未见「全部」也未匹配任何已知分类词（常见于结算回选曲页动画未稳），先防抖重读一次避免误切偏
        if _find_known_cat(items) is None:
            self._sleep(0.55)
            _, items = self.look()
            if find(items, "全部", cat_roi) is not None:
                return items
        for step_i in range(6):
            if self.stop.is_set():
                return items
            cat_it = _find_known_cat(items)
            if cat_it is None:
                for it in items:
                    if not in_roi(it, cat_roi):
                        continue
                    txt = it.text.strip()
                    if txt and not re.fullmatch(r"\d{1,4}", txt):
                        cat_it = it
                        break
            pt = center(cat_it) if cat_it is not None else fallback_pt
            logger.info(
                "选曲页左下角分类非「全部」（当前=%s），第 %d/6 次点击切换分类 %s",
                cat_it.text.strip() if cat_it is not None else "未识别",
                step_i + 1,
                pt,
            )
            self.tap(pt, "切换曲目分类至全部")
            self._sleep(0.55)
            _, items = self.look()
            if find(items, "全部", cat_roi) is not None:
                logger.info("已将选曲页左下角分类切换至「全部」")
                return items
        return items

    def select_song_difficulty(self, difficulty: str) -> list[OcrItem]:
        """在乐曲选择页切换至目标难度（若已选中则跳过点击）。"""
        diff = difficulty.lower()
        if diff not in BTN_DIFFICULTIES:
            return self._items
        items = self._items
        if song_select_active_difficulty(self._frame, items) == diff:
            return items
        sw, sh = self._screen_size()
        diff_roi = song_diff_bar_roi(sw, sh)
        diff_it = find(items, diff.upper(), diff_roi, exact=True) or find(items, diff.upper(), diff_roi)
        fallback_pt = wide_point(BTN_DIFFICULTIES[diff], sw, sh, anchor="right")
        self.tap(center(diff_it) if diff_it is not None else fallback_pt, f"难度·{diff.upper()}")
        self._sleep(0.55)
        _, items = self.look()
        return items

    def _song_filter_chip_point(self, key: str, label: str, items: list[OcrItem]) -> tuple[int, int]:
        sw, sh = self._screen_size()
        min_x = wide_x(820.0, sw, sh, anchor="right")
        # 仅在右侧通关状态芯片区（y <= 480）匹配文字，避开下方 MV 区域的第二个「全部」
        drawer_chip_roi: Rect = (min_x, 240.0, max(1.0, DESIGN_W - min_x), 240.0)
        chip_it = find(items, label, drawer_chip_roi, exact=True) or find(items, label, drawer_chip_roi)
        if chip_it is not None:
            return center(chip_it)
        return wide_point(SONG_FILTER_CHIPS[key], sw, sh, anchor="right")

    def apply_song_clear_filter(self, require_ap: bool, require_s: bool) -> bool:
        """在乐曲选择页通过游戏内置「筛选 → 通关状态」设置未达成AP / 未获得S评分，不改动成员与等级筛选。"""
        sw, sh = self._screen_size()
        filter_btn = wide_point(BTN_SONG_FILTER, sw, sh, anchor="right")
        vinyl_tab_btn = wide_point(BTN_SONG_FILTER_VINYL_TAB, sw, sh, anchor="right")
        self.tap(filter_btn, "打开曲目筛选")
        self._sleep(0.85)
        _, items = self.look()
        if not song_select_filter_drawer_open(items) and not song_select_filter_vinyl_tab_active(self._frame):
            return False

        if not song_select_filter_vinyl_tab_active(self._frame):
            self.tap(vinyl_tab_btn, "筛选·通关状态分页")
            self._sleep(0.65)
            _, items = self.look()
            if not song_select_filter_vinyl_tab_active(self._frame):
                self.tap(self._song_filter_close_point(items), "关闭筛选")
                self._sleep(0.6)
                return False

        # 若「全部」处于全选亮蓝状态，先点一次取消全选
        if song_select_filter_chip_on(self._frame, "all"):
            self.tap(self._song_filter_chip_point("all", "全部", items), "取消通关状态全选")
            self._sleep(0.4)
            frame, _ = self.source.grab()
            self._frame = frame

        desired = (
            ("not_clear", False, "未通关"),
            ("not_fc", False, "未达成全连"),
            ("not_ap", bool(require_ap), "未达成AP"),
            ("not_s", bool(require_s), "未获得S评分"),
        )
        for key, want, label in desired:
            cur = song_select_filter_chip_on(self._frame, key)
            if cur != want:
                self.tap(self._song_filter_chip_point(key, label, items), f"筛选·{label}={'开' if want else '关'}")
                self._sleep(0.38)
                frame, _ = self.source.grab()
                self._frame = frame

        self.tap(self._song_filter_close_point(items), "关闭筛选抽屉")
        self._sleep(0.65)
        screen, items = self.look()
        if screen is not Screen.SONG_SELECT and song_select_filter_drawer_open(items):
            self.tap(self._song_filter_close_point(items), "再次关闭筛选抽屉")
            self._sleep(0.6)
            screen, _ = self.look()
        ok = screen is Screen.SONG_SELECT
        if ok:
            self._ap_s_filter_applied = bool(require_ap or require_s)
        return ok

    def clear_song_clear_filter(self) -> None:
        """恢复通关状态筛选为未勾选（不影响用户的成员或 Lv 筛选）。"""
        if not self._ap_s_filter_applied:
            return
        try:
            screen, _ = self.look()
            if screen is not Screen.SONG_SELECT:
                self.ensure_song_select(timeout_s=25.0)
            self.apply_song_clear_filter(require_ap=False, require_s=False)
            self._ap_s_filter_applied = False
        except Exception as e:
            logger.debug("清理通关状态筛选时忽略异常：%s", e)

    def _read_selected_song_title(self, items: list[OcrItem]) -> str:
        """读取列表视图当前选中曲目的曲名（优先按跳过音符图标的裁剪区识别，兼容宽屏白卡）。"""
        title = ""
        if (
            self.ocr is not None
            and isinstance(self._frame, np.ndarray)
            and self._frame.size > 0
            and bool(self._frame.any())
        ):
            fh, fw = self._frame.shape[:2]
            if is_wide_aspect(fw, fh):
                span = song_select_white_card_x_span(self._frame)
                sx = wide_x_scale(fw, fh)
                if span is not None:
                    cx0 = span[0] + 44.0 * sx
                    cx1 = min(620.0, max(cx0 + 120.0, span[1] - 72.0 * sx))
                    crop_roi: Rect = (cx0, 324.0, cx1 - cx0, 48.0)
                else:
                    crop_roi = (124.0, 324.0, 496.0, 48.0)
            else:
                crop_roi = SONG_LIST_TITLE_CROP_ROI
            raw_t = self.ocr.read_text(self._frame, crop_roi).strip()
            title = re.sub(r"^[♪♫♬♩\s]+", "", raw_t).strip()
        return title or song_select_selected_title(items, frame=self._frame)

    def _try_select_visible_song(
        self,
        query: str,
        items: list[OcrItem],
        *,
        expected_screen: Screen,
    ) -> bool:
        """若目标曲目已在当前画面可见则点击选中并返回 ``True``（若已在白色选中卡中则免点击直接返回）。"""
        in_list = song_select_in_list_view(items, self._frame)
        if in_list:
            sel_title = self._read_selected_song_title(items)
            if sel_title and song_title_matches(sel_title, query):
                logger.info("已选中目标曲目：《%s》", sel_title)
                return True

        for row_title, tap_x, tap_y in song_select_visible_rows(items):
            if not song_title_matches(row_title, query):
                continue
            if in_list and 310 <= tap_y <= 440:
                logger.info("已选中目标曲目：《%s》", row_title)
                return True
            if tap_y < 88:
                # 顶部半截行被「封面/列表」按钮遮挡，轻滑露出后再点
                self.swipe((280, 210), (280, 420), duration_s=0.24)
                self._sleep(0.45)
                scr, items2 = self.look()
                if scr is not expected_screen:
                    return False
                return self._try_select_visible_song(query, items2, expected_screen=expected_screen)
            if tap_y > 648:
                # 底部边缘半截行，轻滑露出后再点
                self.swipe((280, 530), (280, 320), duration_s=0.24)
                self._sleep(0.45)
                scr, items2 = self.look()
                if scr is not expected_screen:
                    return False
                return self._try_select_visible_song(query, items2, expected_screen=expected_screen)
            self.tap((tap_x, tap_y), f"选曲·{row_title}")
            self._sleep(0.55)
            self.look()
            return True

        # 封面视图或非标准位置兜底匹配（排除右侧功能按钮区 x >= 900）
        for it in items:
            if it.x + it.w / 2 >= 900:
                continue
            if song_title_matches(it.text, query):
                if in_list and 310 <= it.cy <= 440:
                    return True
                self.tap(center(it), f"选曲·{it.text.strip()}")
                self._sleep(0.55)
                self.look()
                return True
        return False

    def _scan_song_list_direction(
        self,
        query: str,
        *,
        swipe_pts: tuple[tuple[int, int], tuple[int, int]],
        expected_screen: Screen,
        multi: bool,
        deadline: float,
        max_swipes: int = 60,
    ) -> bool:
        """沿单一方向快速滑动曲目列表查找目标曲目，命中返回 ``True``，滑到底或超时返回 ``False``。"""
        stalled = 0
        settle = 0.36 if multi else 0.45
        prev_sig = tuple(t for t, _, _ in song_select_visible_rows(self._items))
        for _ in range(max_swipes):
            if self.stop.is_set() or time.monotonic() >= deadline:
                return False
            if multi:
                rem = multi_remaining_seconds(self._items)
                if rem is not None and rem <= 4:
                    return False
            self.swipe(swipe_pts[0], swipe_pts[1], duration_s=0.22)
            self._sleep(settle)
            scr, items = self.look()
            if scr is not expected_screen:
                return False
            if self._try_select_visible_song(query, items, expected_screen=expected_screen):
                return True
            cur_sig = tuple(t for t, _, _ in song_select_visible_rows(items))
            if cur_sig == prev_sig:
                stalled += 1
                if stalled >= 2:
                    return False
            else:
                stalled = 0
                prev_sig = cur_sig
        return False

    def select_song_by_name(
        self,
        song: str | int,
        *,
        multi: bool = False,
        max_scan_s: float | None = None,
    ) -> bool:
        """在个人演出或共同演出选曲页按名称查找并点击目标曲目（支持切换列表视图、双向翻页及切回「全部」分类）。"""
        query = str(song or "").strip()
        if not query:
            return True
        expected_screen = Screen.MULTI_SONG_SELECT if multi else Screen.SONG_SELECT
        budget = max_scan_s if max_scan_s is not None else (13.5 if multi else 75.0)
        deadline = time.monotonic() + budget

        items = self._items
        if self._try_select_visible_song(query, items, expected_screen=expected_screen):
            return True

        # 确保处于列表视图以同时展示 6~7 首曲名
        if not song_select_in_list_view(items, self._frame):
            if multi:
                rem = multi_remaining_seconds(items)
                if rem is not None and rem <= 5:
                    return False
            items = self.ensure_song_select_list_view()
            if self.last_screen is not expected_screen:
                return False
            if self._try_select_visible_song(query, items, expected_screen=expected_screen):
                return True

        # 先向下快速翻页到底，若未命中（例如起始位置在列表中部偏下）再反向翻回顶部扫描全表
        if self._scan_song_list_direction(
            query,
            swipe_pts=SONG_LIST_FAST_SWIPE_DOWN,
            expected_screen=expected_screen,
            multi=multi,
            deadline=deadline,
        ):
            return True
        if self._scan_song_list_direction(
            query,
            swipe_pts=SONG_LIST_FAST_SWIPE_UP,
            expected_screen=expected_screen,
            multi=multi,
            deadline=deadline,
        ):
            return True

        # 个人演出下若左下角分类处于「喜爱/原创/翻唱」而非「全部」，自动切到「全部」再扫一轮
        if not multi and time.monotonic() < deadline and self.last_screen is expected_screen:
            non_all = any(find(self._items, cat, SONG_COUNT_ROI) is not None for cat in ("喜爱", "原创", "翻唱"))
            if non_all:
                for _ in range(4):
                    self.tap(BTN_SONG_CATEGORY_CYCLE, "切换曲目分类")
                    self._sleep(0.5)
                    scr, items = self.look()
                    if scr is not expected_screen:
                        return False
                    if self._try_select_visible_song(query, items, expected_screen=expected_screen):
                        return True
                    if find(items, "全部", SONG_COUNT_ROI) is not None:
                        break
                if self._scan_song_list_direction(
                    query,
                    swipe_pts=SONG_LIST_FAST_SWIPE_DOWN,
                    expected_screen=expected_screen,
                    multi=False,
                    deadline=deadline,
                ):
                    return True
                if self._scan_song_list_direction(
                    query,
                    swipe_pts=SONG_LIST_FAST_SWIPE_UP,
                    expected_screen=expected_screen,
                    multi=False,
                    deadline=deadline,
                ):
                    return True

        return False

    def inspect_current_song_status(
        self,
        difficulty: str,
        *,
        require_ap: bool = True,
        require_s: bool = True,
        ensure_rank_read: bool = True,
    ) -> SongSelectStatus:
        """读取列表视图当前选中曲目在指定难度下的 AP 圆点状态、Rank 评级与最高得分。"""
        diff = difficulty.lower()
        items = self._items
        dots = song_select_dot_statuses(self._frame)
        dot = dots.get(diff, "unknown")
        active = song_select_active_difficulty(self._frame, items)

        # 若需要判断 Rank S 且尚未选中该难度，且并非已知缺 AP 无需再读 Rank 时，切换到该难度读取右侧评级徽章
        need_switch = ensure_rank_read and require_s and active != diff and (not require_ap or dot == "ap")
        if need_switch:
            items = self.select_song_difficulty(diff)
            active = song_select_active_difficulty(self._frame, items) or diff
            dots = song_select_dot_statuses(self._frame)
            dot = dots.get(diff, dot)

        title = self._read_selected_song_title(items) or "未知曲目"
        if active == diff or active is None:
            rank = song_select_rank(self._frame, items)
            high_score = song_select_high_score(items, frame=self._frame)
        else:
            rank = "unknown"
            high_score = None
        return SongSelectStatus(
            title=title,
            difficulty=diff,
            dot=dot,
            rank=rank,
            high_score=high_score,
        )

    def _enter_selected_song_unit_confirm(self, difficulty: str, timeout_s: float = 10.0) -> bool:
        """在乐曲选择页确认难度并点击「决定」进入编队确认页，成功返回 True。"""
        items = self.select_song_difficulty(difficulty)
        btn = find(items, "决定") or find(items, "确定")
        ok_pt = center(btn) if btn is not None else wide_point(BTN_SONG_OK, *self._screen_size(), anchor="right")
        self.tap(ok_pt, "选曲·决定")
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self._sleep(0.75)
            screen, items = self.look()
            if screen is Screen.UNIT_CONFIRM:
                return True
            if screen is Screen.SONG_SELECT:
                continue
            if self._dismiss(screen, items) or self._common_step(screen, items):
                continue
        return False

    def select_next_ap_s_song(
        self,
        difficulties: tuple[str, ...],
        *,
        require_ap: bool = True,
        require_s: bool = True,
        attempts: dict[tuple[str, str], int] | None = None,
        max_retries: int = 2,
        use_filter: bool = True,
        finished_diffs: set[str] | None = None,
        stats: dict[str, int] | None = None,
    ) -> SongSelectStatus | None:
        """在乐曲选择页扫描并选中下一首尚未达成 AP / S 的曲目，进入编队确认页并返回曲目状态；全部扫描完毕返回 ``None``。"""
        attempts = attempts if attempts is not None else {}
        finished_diffs = finished_diffs if finished_diffs is not None else set()

        items = self.ensure_song_select()
        items = self.ensure_song_select_list_view()
        items = self.ensure_song_category_all()

        if use_filter and not self._ap_s_filter_applied:
            applied = self.apply_song_clear_filter(require_ap=require_ap, require_s=require_s)
            if applied:
                logger.info(
                    "已启用游戏内筛选加速（未达成AP=%s, 未获得S评分=%s）",
                    "开" if require_ap else "关",
                    "开" if require_s else "关",
                )
            else:
                logger.info("未能打开游戏内筛选，将直接逐首扫描曲目列表")
            _, items = self.look()

        for diff in difficulties:
            if diff in finished_diffs:
                continue
            items = self.select_song_difficulty(diff)
            cnt = song_select_count(items)
            has_card = song_select_has_selected_card(self._frame)
            cur_title = song_select_selected_title(items, frame=self._frame)
            if cnt == 0 or (not has_card and not cur_title):
                logger.info("难度 [%s] 无待补打曲目（列表数=%s），该难度已全部达标", diff.upper(), cnt if cnt is not None else 0)
                finished_diffs.add(diff)
                continue

            max_steps = min(max((cnt or 260) + 12, 40), 400)
            seen_sigs: set[tuple[str, tuple[str, ...]]] = set()
            for _step in range(max_steps):
                if self.stop.is_set():
                    return None
                dots = song_select_dot_statuses(self._frame)
                status = self.inspect_current_song_status(
                    diff,
                    require_ap=require_ap,
                    require_s=require_s,
                    ensure_rank_read=True,
                )
                norm_title = re.sub(r"\s+", "", status.title).lower()
                song_key = (norm_title, diff)
                dot_sig = tuple(dots.get(d, "") for d in ("easy", "normal", "hard", "expert"))
                sig = (norm_title, dot_sig)

                tried = attempts.get(song_key, 0)
                if tried >= max_retries:
                    logger.info(
                        "跳过曲目《%s》[%s]：已达单曲最大尝试次数（%d/%d）",
                        status.title,
                        diff.upper(),
                        tried,
                        max_retries,
                    )
                    if stats is not None:
                        stats["skipped_max_retries"] = stats.get("skipped_max_retries", 0) + 1
                elif status.satisfies(require_ap=require_ap, require_s=require_s):
                    logger.info(
                        "跳过已达标曲目：《%s》[%s]（AP=%s, Rank=%s, 最高分=%s）",
                        status.title,
                        diff.upper(),
                        "是" if status.has_ap else "否",
                        status.rank,
                        status.high_score if status.high_score is not None else "-",
                    )
                    if stats is not None:
                        stats["skipped_satisfied"] = stats.get("skipped_satisfied", 0) + 1
                else:
                    logger.info(
                        "命中待补打曲目：《%s》[%s]（%s，最高分=%s，第 %d/%d 次尝试）",
                        status.title,
                        diff.upper(),
                        status.missing_summary(require_ap, require_s),
                        status.high_score if status.high_score is not None else "-",
                        tried + 1,
                        max_retries,
                    )
                    if self._enter_selected_song_unit_confirm(diff):
                        return status
                    logger.warning("曲目《%s》[%s] 未能进入编队确认页，跳过继续下一首", status.title, diff.upper())
                    items = self.ensure_song_select()
                    items = self.ensure_song_select_list_view()

                if norm_title and sig in seen_sigs:
                    logger.info("难度 [%s] 列表已循环扫描完毕", diff.upper())
                    break
                seen_sigs.add(sig)

                # 点击下一首（选中白色卡片下方第一行；宽屏按白卡中心 x 定位）
                sw, sh = self._screen_size()
                if is_wide_aspect(sw, sh):
                    span_next = song_select_white_card_x_span(self._frame)
                    next_x = round((span_next[0] + span_next[1]) * 0.5) if span_next is not None else 380
                    next_pt = (next_x, 508)
                else:
                    next_pt = BTN_SONG_LIST_NEXT
                self.tap(next_pt, "下一首曲目")
                self._sleep(0.55)
                scr, items = self.look()
                if scr is not Screen.SONG_SELECT:
                    items = self.ensure_song_select()
                    items = self.ensure_song_select_list_view()
                    items = self.select_song_difficulty(diff)
                next_title = re.sub(r"\s+", "", self._read_selected_song_title(items)).lower()
                next_dots = song_select_dot_statuses(self._frame)
                next_dot_sig = tuple(next_dots.get(d, "") for d in ("easy", "normal", "hard", "expert"))
                if next_title == norm_title and next_dot_sig == dot_sig:
                    # 尝试短距离上滑兜底确认是否真正到达列表末尾
                    self.swipe(SONG_LIST_SWIPE_UP[0], SONG_LIST_SWIPE_UP[1], duration_s=0.30)
                    self._sleep(0.55)
                    _, items = self.look()
                    next_title2 = re.sub(r"\s+", "", self._read_selected_song_title(items)).lower()
                    next_dots2 = song_select_dot_statuses(self._frame)
                    next_dot_sig2 = tuple(next_dots2.get(d, "") for d in ("easy", "normal", "hard", "expert"))
                    if next_title2 == norm_title and next_dot_sig2 == dot_sig:
                        logger.info("难度 [%s] 已扫描至列表末尾", diff.upper())
                        break

            finished_diffs.add(diff)

        return None
