"""hololive Dreams 日常一键领取：乐园通知/Holowork/转盘/成员礼物、任务、任务通行证、活动任务、商店免费礼包、礼物（Gift）。

安全铁律：
- 商店免费礼包 (:meth:`DailyMixin._daily_shop`)：仅点击价格明确为「免费」的商品，购买前后核对红色钻石余额未减少，确认框需明确显示「免费」且无钻石消耗。
- 未知确认框一律不点「确定」「决定」或「OK」。
"""

from __future__ import annotations

import logging
import math
import re
import time
from difflib import SequenceMatcher
from typing import Any, Callable

import cv2
import numpy as np

from ..result_reader import OcrItem
from .screens import (
    RELOGIN_SCREENS,
    TITLE_ROI,
    Rect,
    Screen,
    center,
    find,
    frame_size,
    in_roi,
    is_wide_aspect,
    loading,
    wide_point,
    wide_roi,
    wide_x,
    wide_x_scale,
)

logger = logging.getLogger(__name__)


class _ClassOrInstanceMethod:
    """允许方法同时支持类调用 ``DailyMixin.fn(...)``（16:9 兼容）与实例调用 ``self.fn(...)``（20:9 自适应）。"""

    def __init__(self, fn: Callable[..., Any]) -> None:
        self._fn = fn

    def __get__(self, instance: Any, owner: Any = None) -> Callable[..., Any]:
        target = instance if instance is not None else owner
        return lambda *args, **kwargs: self._fn(target, *args, **kwargs)

# 日常项目顺序：先领乐园通知/扭蛋明猩/任务/通行证/活动任务/商店免费礼包，最后领礼物（防止溢出奖励滞留礼物收件箱）
DAILY_JOBS = {
    "park": "乐园通知与礼物",
    "capsule": "扭蛋明猩抽奖（每日3次）",
    "missions": "任务",
    "pass": "任务通行证",
    "event": "活动任务",
    "shop": "商店每周免费礼包",
    "gifts": "礼物",
}

# 主界面入口坐标（1280x720 设计尺寸，支持 OCR 文字定位优先 + 默认坐标回退）
HOME_ENTRIES = {
    "活动": (748, 68),
    "任务": (979, 68),
    "任务通行证": (979, 68),
    "成就": (1054, 68),
    "礼物": (82, 315),    # 需先打开右上角 ≡ 菜单 (1216, 65)
    "商店": (810, 290),   # 需先打开右上角 ≡ 菜单 (1216, 65)
}
BTN_HOME_MENU = (1216, 65)
MENU_PAGES = {"礼物": (82, 315), "商店": (810, 290)}
BTN_SHOP_PACKS_TAB = (144, 230)
BTN_TOP_CLOSE = (1222, 56)

# 主题乐园 通知（左上角小喇叭）与 3D 走近领礼 / 大转盘参数（1280x720）
BTN_HOME_NOTIFY = (265, 50)
NOTIFY_TITLE_ROI: Rect = (30, 15, 240, 65)
NOTIFY_LIST_ROI: Rect = (20, 95, 420, 560)
NOTIFY_DISMISS_PT = (900, 360)

BTN_PARK_STICK = (245, 555)
PARK_PILL_ROI: Rect = (820, 380, 420, 130)
PARK_NPC_ROI: Rect = (360, 190, 790, 200)
BTN_PARK_DIALOG = (640, 625)
BTN_PARK_SCRATCH = (640, 600)
BTN_MAP_CARD_CLOSE = (1192, 134)

# 活动一览 / Event Hub / 任务 Event 与 Holowork 按钮参数（1280x720）
EVENT_GO_ROI: Rect = (860, 520, 400, 190)
EVENT_HUB_TASK_ROI: Rect = (1060, 180, 220, 420)
EVENT_TOP_TAB_ROI: Rect = (320, 90, 920, 95)
EVENT_CH_ALL_ROI: Rect = (380, 135, 220, 145)
EVENT_CLAIM_ROI: Rect = (920, 560, 340, 140)
HOLOWORK_BOTTOM_BTN_ROI: Rect = (940, 610, 330, 105)
HOLOWORK_RECOMMEND_ROI: Rect = (640, 580, 320, 120)
EVENT_SWIPE = ((1000, 380), (280, 380))
BTN_EVENT_MISSION = (1216, 410)
BTN_EVENT_GO = (1115, 645)
BTN_EVENT_CLAIM = (1110, 638)
EVENT_CLAIM_LIT_DX = -75
EVENT_GO_RE = re.compile(r"^[→>›»/\-✓✔\s]*[gG][oO0][!>→›»\s]*$")
EVENT_GO_LABELS = ("前往", "进入", "参加", "查看详情", "活动页面", "挑战", "Enter", "Details")
EVENT_TOP_TABS = (
    "每日",
    "自由",
    "免费",
    "フリー",
    "자유",
    "普通",
    "通常",
    "限定",
    "活动",
    "累计",
    "挑战",
    "个人",
    "全员",
    "协作",
    "团队",
)
EVENT_HUB_SIGNALS = (
    "兑换所",
    "交换所",
    "排名",
    "活动加成",
    "活动Pt",
    "活动徽章",
    "活动故事",
    "点数奖励",
    "报酬",
    "奖励",
    "玩法",
    "正在举办",
)

POPUP_PAGES = ("任务", "礼物", "通行证任务")
FULL_PAGES = ("任务通行证", "成就", "交换所", "商店")

BTN_PAGE_CLOSE = (1222, 56)
PAGE_CLOSE_ROI: Rect = (380, 610, 260, 80)
BTN_HOME = (1222, 56)
BTN_BACK = (1222, 56)

CLAIM_BUTTONS = {
    "任务": (1051, 635),
    "通行证任务": (1051, 635),
    "成就": (1097, 635),
    "礼物": (1095, 635),
    "任务通行证": (1051, 635),
}
CLAIM_SEARCH = 80
CLAIM_LIT_DX = -75
CLAIM_QUIET_S = 2.5

MISSION_TABS = (("每日", (180, 255)), ("每周", (180, 336)), ("季度", (180, 425)), ("常规", (133, 206)))
PASS_MISSION_TABS = (("每日", (180, 255)), ("每周", (180, 336)), ("季度", (180, 425)))
TAB_ROI: Rect = (30, 90, 260, 420)

BTN_PASS_MISSIONS = (396, 158)
PASS_MISSIONS_ROI: Rect = (320, 125, 160, 70)
PASS_TAB_PASS = (160, 158)
PASS_LIST_ROI: Rect = (0, 80, 300, 640)
PASS_SELECTED_LEFT = 72
PASS_BANNER_DY = -55
_PASS_DATE = re.compile(r"\d{2,4}[/-]\d{1,2}(?:[/-]\d{1,2})?|20\d{2}$")

SHOP_GRID_ROI: Rect = (220, 90, 1040, 620)
FREE_BUY_DX = 35
FREE_BUY_DY = 60
SHOP_FREE_MAX = 5
GEM_ROI: Rect = (850, 5, 340, 65)
_GEMS = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)")
PURCHASE_TITLE_ROI: Rect = (400, 0, 480, 75)
PURCHASE_WAIT_S = 8.0
PURCHASE_RETAP_S = 5.0
BOTTOM_ROI: Rect = (0, 600, 1280, 120)

REWARD_TITLES = ("获得奖励", "领取奖励", "获得通行证")
REWARD_OK_ROI: Rect = (0, 450, 1280, 270)
TITLE_BAR_ROI: Rect = (400, 80, 480, 80)
BTN_GIFT_CANCEL = (496, 570)

HELP_ROI: Rect = (1050, 100, 220, 60)
BTN_HELP_CLOSE = (497, 650)
BTN_HELP_NEXT = (780, 652)
HELP_LIT_DX = -55

AGE_CHECK_ROI: Rect = (440, 10, 400, 60)
BTN_AGE_CANCEL = (497, 659)

HOME_BUTTON_SCREENS = frozenset(
    (
        Screen.PARK,
        Screen.LIVE_TOP,
        Screen.MULTI_TOP,
        Screen.MULTI_SONG_SELECT,
        Screen.MULTI_DIFFICULTY,
        Screen.SONG_SELECT,
        Screen.UNIT_CONFIRM,
        Screen.SETTINGS,
    )
)

KNOWN_POPUPS = frozenset(
    (
        Screen.REWARD,
        Screen.GRADE_UP,
        Screen.BOND_UP,
        Screen.POPUP,
        Screen.ACHIEVEMENT,
        Screen.UNLOCK,
        Screen.NEW_SONG,
        Screen.OK_POPUP,
        Screen.SKIPPABLE,
        Screen.LOGIN_BONUS,
        Screen.DOWNLOAD_NOTICE,
    )
)


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


_TITLE_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("任务通行证", ("任务通行证",)),
    ("成就", ("成就", "完成任务吧")),
    ("礼物", ("礼物", "礼物盒", "GIFT")),
    ("商店", ("商店", "SHOP", "物美又价廉")),
)


def page_title(items: list[OcrItem]) -> str | None:
    for title in (*POPUP_PAGES, *FULL_PAGES):
        if find(items, title, TITLE_ROI, exact=True):
            return title
    for title, aliases in _TITLE_ALIASES:
        for it in items:
            if not in_roi(it, TITLE_ROI):
                continue
            cleaned = re.sub(r"[。！？!?()\s]+", "", it.text).upper()
            if any(cleaned.startswith(a) or a in cleaned for a in aliases):
                return title
    return None


def has_confirm(items: list[OcrItem]) -> bool:
    return any(find(items, text, exact=True) for text in ("OK", "确定"))


def reward_ok(items: list[OcrItem]) -> OcrItem | None:
    if not any(find(items, text) for text in REWARD_TITLES):
        return None
    if any(find(items, text, exact=True) for text in ("取消", "确定")) or find(items, "购买"):
        return None
    return find(items, "OK", REWARD_OK_ROI, exact=True)


def reward_close(items: list[OcrItem], frame: np.ndarray | None = None) -> OcrItem | None:
    fw, fh = frame_size(frame)
    title_roi = wide_roi(TITLE_BAR_ROI, fw, fh, anchor="center")
    get_roi = wide_roi((440, 10, 400, 150), fw, fh, anchor="center")
    if find(items, "获得奖励", title_roi, exact=True) is None and find(items, "GET", get_roi) is None:
        return None
    if any(find(items, text, exact=True) for text in ("取消", "确定", "OK", "购买")):
        return None
    return find(items, "关闭", REWARD_OK_ROI, exact=True)


def gift_confirm(items: list[OcrItem], frame: np.ndarray | None = None) -> OcrItem | None:
    fw, fh = frame_size(frame)
    title_roi = wide_roi(TITLE_BAR_ROI, fw, fh, anchor="center")
    if find(items, "领取礼物", title_roi, exact=True) is None or find(items, "一键领取礼物") is None:
        return None
    return find(items, "OK", REWARD_OK_ROI, exact=True)


def purchase_ok(items: list[OcrItem], frame: np.ndarray | None = None) -> OcrItem | None:
    fw, fh = frame_size(frame)
    p_roi = wide_roi(PURCHASE_TITLE_ROI, fw, fh, anchor="center")
    if find(items, "购买完成", p_roi, exact=True) is None:
        return None
    if any(find(items, text, exact=True) for text in ("取消", "确定", "购买")):
        return None
    return find(items, "OK", REWARD_OK_ROI, exact=True)


def _free_pack_buy_button(items: list[OcrItem]) -> OcrItem | None:
    """识别「每周刷新！免费礼包」等 0 钻石免费礼包的购买确认按钮（含币种/价格区/扣钻三重兜底）。"""
    cancel = find(items, "取消", BOTTOM_ROI, exact=True) or find(items, "算了", BOTTOM_ROI, exact=True)
    buy = find(items, "购买", BOTTOM_ROI, exact=True)
    if cancel is None or buy is None or cancel.x >= buy.x:
        return None
    price_roi: Rect = (700, 480, 380, 140)
    if find(items, "免费", price_roi, exact=True) is None:
        return None
    price_txt = " ".join(_compact(it.text) for it in items if in_roi(it, price_roi))
    joined = " ".join(_compact(it.text) for it in items)
    if "钻石" in price_txt or any(
        bad in joined for bad in ("付费", "每日1次限定", "¥", "￥", "$", "USD", "JPY", "KRW", "HK$", "NT$")
    ):
        return None
    for it in items:
        if in_roi(it, (180, 480, 520, 140)):
            for a, b in re.findall(r"(\d+)\s*[>→-]+\s*(\d+)", _compact(it.text)):
                if int(b) < int(a):
                    return None
    return buy


def _is_sold_out_card(items: list[OcrItem], fx: int, fy: int) -> bool:
    for it in items:
        up = re.sub(r"[^A-Z0-9\u4e00-\u9fff]", "", it.text.upper())
        if "SOLDOUT" in up or "LDOUT" in up or "还剩0次" in up or "已售罄" in up or "售罄" in up:
            sx, sy = center(it)
            if abs(sx - fx) <= 150 and 0 < fy - sy <= 220:
                return True
    return False


def free_buys(items: list[OcrItem], frame: np.ndarray | None = None) -> list[tuple[int, int]]:
    fw, fh = frame_size(frame)
    grid_roi: Rect = (280, 90, 960, 620) if is_wide_aspect(fw, fh) else SHOP_GRID_ROI
    buys = [center(it) for it in items if in_roi(it, grid_roi) and _compact(it.text) in ("购买", "领取")]
    found = []
    for it in items:
        if not in_roi(it, grid_roi) or _compact(it.text) != "免费":
            continue
        fx, fy = center(it)
        if _is_sold_out_card(items, fx, fy):
            continue
        if buys:
            found += [(bx, by) for bx, by in buys if abs(bx - fx) <= FREE_BUY_DX and abs(fy - by) <= FREE_BUY_DY][:1]
        else:
            found.append((fx, fy))
    return sorted(found, key=lambda p: (p[1], p[0]))


def gem_balance(items: list[OcrItem], frame: np.ndarray | None = None) -> int | None:
    fw, fh = frame_size(frame)
    g_roi = wide_roi(GEM_ROI, fw, fh, anchor="right")
    for it in items:
        text = _compact(it.text)
        if in_roi(it, g_roi) and _GEMS.fullmatch(text):
            return int(text.replace(",", ""))
    return None


# 导出语义别名供测试与外部调用
shop_free_buys = free_buys


def home_icon(items: list[OcrItem], frame: np.ndarray | None = None) -> bool:
    fw, fh = frame_size(frame)
    h_pt = wide_point(BTN_HOME, fw, fh, anchor="right")
    return any(len(it.text.strip()) == 1 and math.dist(center(it), h_pt) <= 14 for it in items)


def pass_banners(items: list[OcrItem], frame: np.ndarray | None = None) -> list[tuple[str, tuple[int, int], bool]]:
    fw, fh = frame_size(frame)
    list_roi: Rect = (0, 80, 390, 640) if is_wide_aspect(fw, fh) else PASS_LIST_ROI
    banners = []
    for it in items:
        m = _PASS_DATE.match(_compact(it.text))
        if m and in_roi(it, list_roi):
            x, y = center(it)
            banners.append((m.group(), (x, y + PASS_BANNER_DY), it.x >= PASS_SELECTED_LEFT))
    return sorted(banners, key=lambda b: b[1][1])


class DailyMixin:
    """hololive Dreams 日常奖励与乐园收集。"""

    def _daily_screen_size(self) -> tuple[int, int]:
        fn = getattr(self, "_screen_size", None)
        if callable(fn):
            try:
                sw, sh = fn()
                if sw > 0 and sh > 0:
                    return int(sw), int(sh)
            except Exception:
                pass
        frm = getattr(self, "_frame", None)
        if isinstance(frm, np.ndarray) and frm.ndim >= 2 and frm.shape[0] > 0 and frm.shape[1] > 0:
            return int(frm.shape[1]), int(frm.shape[0])
        src = getattr(self, "source", None)
        sz = getattr(src, "size", None)
        if sz and len(sz) == 2 and sz[0] > 0 and sz[1] > 0:
            return int(sz[0]), int(sz[1])
        return (1280, 720)

    def _is_wide(self) -> bool:
        sw, sh = self._daily_screen_size()
        return is_wide_aspect(sw, sh)

    def _wp(self, pt: tuple[float, float], anchor: str = "center") -> tuple[int, int]:
        sw, sh = self._daily_screen_size()
        return wide_point(pt, sw, sh, anchor=anchor)

    def _wr(self, roi: Rect, anchor: str = "center") -> Rect:
        sw, sh = self._daily_screen_size()
        return wide_roi(roi, sw, sh, anchor=anchor)

    def run_daily(self, jobs) -> list[str]:
        """按 :data:`DAILY_JOBS` 顺序依次执行日常项目，返回失败项目列表，结束时停在主界面。"""
        from ..runner import DateChangeRelogin, NavigationError, ServerMaintenance

        unknown = set(jobs) - set(DAILY_JOBS)
        if unknown:
            raise ValueError(f"未知的日常项目：{', '.join(sorted(unknown))}")
        failed = []
        for job, name in DAILY_JOBS.items():
            if job not in jobs:
                continue
            retried_date_change = False
            while True:
                self.go_home()
                try:
                    getattr(self, f"_daily_{job}")()
                    break
                except ServerMaintenance:
                    raise
                except DateChangeRelogin as e:
                    if self.stop.is_set():
                        raise
                    if retried_date_change:
                        logger.warning("%s：跨日自动重登重试后再次遇到日期变更，跳过本项：%s", name, e)
                        break
                    retried_date_change = True
                    logger.info("%s：跨日自动重登完成，重新执行本项日常（限重试 1 次）", name)
                    continue
                except NavigationError as e:
                    if self.stop.is_set():
                        raise
                    logger.error("%s：%s", name, e)
                    failed.append(name)
                    break
        self.go_home()
        return failed

    def run_park(self) -> None:
        """单独执行乐园与主界面成员每日礼物/设施收益收集。"""
        self.go_home()
        self._daily_park()
        self.go_home()

    # ------------------------------------------------------------ 各日常项目

    def _daily_park(self) -> None:
        """打开主界面左上角「通知」抽屉，依次处理 Holowork 领取与推荐派遣、成员礼物与恰玛红心大转盘。"""
        logger.info("乐园收集：检查左上角「通知」可领取项目")
        if self._open_notify() is None:
            logger.warning("乐园收集：没能打开「通知」抽屉，跳过")
            return
        tried: set[str] = set()
        roulette_retried = False
        claimed = 0
        for _ in range(9):
            items = self._items if self._is_notify_open(self._items) else self._open_notify()
            if items is None:
                break
            nxt = self._next_park_notice(items, tried)
            if nxt is None:
                break
            kind, it, raw_key = nxt
            tried.add(raw_key)
            logger.info("乐园通知：处理「%s」", raw_key)
            self.tap(center(it), f"通知·{kind}")
            if kind == "holowork":
                if self._run_holowork():
                    claimed += 1
            else:
                is_home = self._is_holo_home_notice(raw_key)
                if self._claim_park_scene(
                    kind,
                    is_holo_home=is_home,
                    allow_roulette_zone_fix=(kind == "roulette" and not roulette_retried),
                ):
                    claimed += 1
                elif kind == "roulette" and getattr(self, "_roulette_needs_retry", False) and not roulette_retried:
                    roulette_retried = True
                    self._roulette_needs_retry = False
                    tried.discard(raw_key)
                    logger.info("乐园通知：电玩巨蛋城已切回赌场区，重新打开通知再领一次「%s」（限重试 1 次）", raw_key)
            self._open_notify()
        # 若仍停留在通知抽屉展开状态，点右侧空白收起
        if self._is_notify_open(self._items):
            self.tap(NOTIFY_DISMISS_PT, "收起通知")
            self._sleep(0.5)
        logger.info("乐园收集：完成（共处理 %d 项）", claimed)

    def _daily_capsule(self) -> None:
        """前往电玩巨蛋城游戏区域「扭蛋明猩」使用游戏币完成每日 3 次道具扭蛋抽奖，抽完后自动调回赌场区域。"""
        from ..minigames import run_arcade_capsule_gacha

        account = getattr(self.cfg.device, "package", "") or "default"
        if self.store is not None and self.store.is_daily_capsule_done(account):
            logger.info("扭蛋明猩抽奖：今日 3 次已抽完，跳过")
            return
        draws, done_today = run_arcade_capsule_gacha(self, max_draws=3, restore_casino=True)
        if self.store is not None and done_today:
            self.store.mark_daily_capsule_done(account)
        logger.info(
            "扭蛋明猩抽奖：本次完成 %d 次游戏币抽奖%s",
            draws,
            "（今日 3 次已满，已调回赌场区域）" if done_today else "（已调回赌场区域）",
        )

    @staticmethod
    def _is_holo_home_notice(raw_key: str) -> bool:
        """判断乐园通知项是否指向 holo之家（兼容中/英/日文）。"""
        low_key = raw_key.lower()
        return (
            "holo之家" in raw_key
            or "holohome" in low_key
            or "holohouse" in low_key
            or "ホロホーム" in raw_key
            or "ホロハウス" in raw_key
        )

    @staticmethod
    def _is_notify_open(items: list[OcrItem]) -> bool:
        return find(items, "通知", NOTIFY_TITLE_ROI) is not None or find(items, "公告", NOTIFY_TITLE_ROI) is not None

    def _poll_until(
        self,
        finder: Callable[[list[OcrItem]], Any],
        *,
        timeout_s: float = 2.6,
        interval_s: float = 0.35,
        max_polls: int = 6,
    ) -> Any:
        """先检当前帧目标按钮（出现即早停），未出现时短暂轮询最多 ``timeout_s`` / ``max_polls`` 轮。"""
        hit = finder(self._items or [])
        if hit:
            return hit
        if not callable(getattr(self, "look", None)):
            return None
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        for _ in range(max(1, int(max_polls))):
            if getattr(self, "stop", None) is not None and self.stop.is_set():
                return None
            if time.monotonic() >= deadline:
                break
            self._sleep(interval_s)
            screen, items = self.look()
            hit = finder(items)
            if hit:
                return hit
            if self._dismiss(screen, items):
                continue
        return None

    def _open_notify(self) -> list[OcrItem] | None:
        if self._is_notify_open(self._items):
            return self._items
        for _ in range(3):
            self.go_home()
            self.tap(BTN_HOME_NOTIFY, "通知")
            found = self._poll_until(
                lambda its: its if self._is_notify_open(its) else None,
                timeout_s=2.4,
                interval_s=0.35,
                max_polls=5,
            )
            if found is not None:
                return found
        return None

    @staticmethod
    def _is_holowork_notice_text(compact_text: str) -> bool:
        low = compact_text.lower().replace("0", "o").replace("1", "l")
        if not ("holowork" in low or ("holo" in low and "work" in low)):
            return False
        return (
            "完成" in compact_text
            or "可以执行" in compact_text
            or "可执行" in compact_text
            or "可以执" in compact_text
            or "可执" in compact_text
            or "执行" in compact_text
            or "complete" in low
            or "finish" in low
            or "available" in low
            or "ready" in low
        )

    @staticmethod
    def _next_park_notice(items: list[OcrItem], tried: set[str]) -> tuple[str, OcrItem, str] | None:
        roi_items = [it for it in sorted(items, key=lambda i: i.y) if in_roi(it, NOTIFY_LIST_ROI)]
        for idx, it in enumerate(roi_items):
            key = _compact(it.text)
            if not key or key in tried:
                continue
            low = key.lower()
            if DailyMixin._is_holowork_notice_text(key):
                return "holowork", it, key
            # 兼容「有Holowork / 可以执行。」跨行拆框或轻度字符误识
            if idx + 1 < len(roi_items):
                nxt_it = roi_items[idx + 1]
                if abs(nxt_it.y - it.y) <= 42:
                    merged_key = _compact(it.text + nxt_it.text)
                    if merged_key and merged_key not in tried and DailyMixin._is_holowork_notice_text(merged_key):
                        return "holowork", it, merged_key
            if "大转盘" in key or "恰玛" in key or "roulette" in low or "haachama" in low or "chama" in low:
                return "roulette", it, key
            if "领取礼物" in key or ("gift" in low and "holowork" not in low) or "present" in low:
                return "gift", it, key
        return None

    def _wait_park_load(self, want_holowork: bool = False, timeout_s: float = 22.0) -> bool:
        self._sleep(3.0)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            screen, items = self.look()
            if want_holowork and find(items, "holowork", TITLE_ROI) is not None:
                self._sleep(0.8)
                self.look()
                return True
            if not want_holowork and screen is Screen.HOME:
                self._sleep(0.8)
                self.look()
                return True
            self._dismiss(screen, items)
            self._sleep(0.5)
        return False

    def _debug_snapshot(self, tag: str) -> str:
        """保存当前异常/跳过页面的高清截图并汇总识别文本，便于事后精确核对。"""
        save_fn = getattr(self, "save_debug", None)
        path_txt = ""
        if callable(save_fn):
            try:
                p = save_fn(tag)
                if p:
                    path_txt = f"截图 {p}"
            except Exception:
                pass
        sample = "、".join(_compact(it.text) for it in (self._items or [])[:12] if _compact(it.text))
        bits = [b for b in (path_txt, f"文字={sample}" if sample else "") if b]
        return f"（{'；'.join(bits)}）" if bits else ""

    def _run_holowork(self) -> bool:
        """进入 Holowork 看板：先全部领取已完成项，再通过「统一设置 → 推荐设置 → 决定」重新派遣。"""
        if not self._wait_park_load(want_holowork=True):
            logger.warning("Holowork：没能打开面板，尝试返回主界面%s", self._debug_snapshot("holowork_open_fail"))
            self.go_home()
            return False
        claimed = self._claim_holowork_rewards()
        dispatched = self._dispatch_holowork()
        if not claimed and not dispatched:
            logger.info("Holowork：没有可领取或可统一设置的日程%s", self._debug_snapshot("holowork_idle"))
        self.tap(self._wp(BTN_TOP_CLOSE, "right"), "关闭Holowork")
        self._sleep(1.2)
        self.go_home()
        return claimed or dispatched

    @_ClassOrInstanceMethod
    def _holowork_claim_btn(owner_or_self: Any, items: list[OcrItem]) -> OcrItem | None:
        """定位 Holowork 结算确认列表右下角「领取 / Claim」按钮（严格排除看板卡片上的单项「领取」按钮 y≈570）。"""
        hw_btn_roi = (
            owner_or_self._wr(HOLOWORK_BOTTOM_BTN_ROI, "right")
            if not isinstance(owner_or_self, type) and hasattr(owner_or_self, "_wr")
            else HOLOWORK_BOTTOM_BTN_ROI
        )
        # 若画面中存在「一键领取(全部领取)」「统一设置」或卡片上的「选择holo成员」，说明仍在看板首页而非结算确认列表
        if (
            find(items, "一键领取", hw_btn_roi) is not None
            or find(items, "统一设置", hw_btn_roi) is not None
            or find(items, "选择holo") is not None
            or find(items, "holomems") is not None
        ):
            return None
        confirm = find(items, "领取", hw_btn_roi, exact=True)
        if confirm is None:
            return None
        if find(items, "获得奖励") or find(items, "奖励") or find(items, "holowork", TITLE_ROI):
            return confirm
        return None

    def _claim_holowork_rewards(self) -> bool:
        confirmed = False
        hw_btn_roi = self._wr(HOLOWORK_BOTTOM_BTN_ROI, "right")
        ev_claim_roi = self._wr(EVENT_CLAIM_ROI, "right")
        # 优先检查看板右下角浮层大按钮「全部领取 / Claim All」（归一化为「一键领取」），绝不误点上方卡片内的单项「领取」
        btn = find(self._items, "一键领取", hw_btn_roi) or find(self._items, "一键领取", ev_claim_roi)
        if btn is not None:
            self.tap(center(btn), "Holowork·全部领取")
            # 等待结算确认列表出现右下角「领取 / Claim」按钮
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                self._sleep(0.8)
                _, items = self.look()
                confirm = self._holowork_claim_btn(items)
                if confirm is not None:
                    self.tap(center(confirm), "Holowork·确认领取")
                    confirmed = True
                    break
        else:
            direct = self._holowork_claim_btn(self._items)
            if direct is not None:
                self.tap(center(direct), "Holowork·确认领取")
                confirmed = True
        if confirmed:
            settle_end = time.monotonic() + 15.0
            while time.monotonic() < settle_end:
                self._sleep(0.8)
                screen, items = self.look()
                if self._dismiss(screen, items):
                    continue
                closer = find(items, "关闭", BOTTOM_ROI, exact=True) or find(items, "OK", BOTTOM_ROI, exact=True)
                if closer is not None and not find(items, "取消", exact=True):
                    self.tap(center(closer), closer.text.strip())
                    continue
                if (
                    find(items, "holowork", TITLE_ROI) is not None
                    and not find(items, "获得奖励")
                    and find(items, "领取", ev_claim_roi, exact=True) is None
                ):
                    break
            self._sleep(0.8)
            self.look()
        return confirmed

    def _dispatch_holowork(self) -> bool:
        """若有空闲日程（统一设置亮起），点入并通过「推荐设置 → 决定」自动派遣。"""
        ev_claim_roi = self._wr(EVENT_CLAIM_ROI, "right")
        hw_btn_roi = self._wr(HOLOWORK_BOTTOM_BTN_ROI, "right")
        hw_rec_roi = self._wr(HOLOWORK_RECOMMEND_ROI, "right")
        bottom_bar_roi: Rect = (480, 560, 760, 150)

        def _find_setup(its: list[OcrItem]) -> OcrItem | None:
            return find(its, "统一设置", hw_btn_roi) or find(its, "统一设置", ev_claim_roi)

        def _find_rec(its: list[OcrItem]) -> OcrItem | None:
            return find(its, "推荐设置", hw_rec_roi) or find(its, "推荐设置", bottom_bar_roi)

        def _find_dec(its: list[OcrItem]) -> OcrItem | None:
            return (
                find(its, "决定", hw_btn_roi)
                or find(its, "决定", ev_claim_roi)
                or find(its, "确定", hw_btn_roi)
                or find(its, "确定", ev_claim_roi)
            )

        # 领奖返回看板后短暂轮询等待「统一设置」出现并亮起（连续见到暗态即早停，避免无空闲日程空等）
        setup_btn = _find_setup(self._items)
        dim_seen = 0
        if setup_btn is None or not self._cyan_btn_lit(setup_btn):
            if setup_btn is not None:
                dim_seen = 1
            deadline = time.monotonic() + 2.5
            for _ in range(5):
                if time.monotonic() >= deadline:
                    break
                if dim_seen >= 2:
                    break
                self._sleep(0.45)
                _, items = self.look()
                cand = _find_setup(items)
                if cand is not None and self._cyan_btn_lit(cand):
                    setup_btn = cand
                    break
                if cand is not None:
                    dim_seen += 1
                    setup_btn = cand
        if setup_btn is None or not self._cyan_btn_lit(setup_btn):
            return False

        self.tap(center(setup_btn), "Holowork·统一设置")
        rec_btn = None
        deadline = time.monotonic() + 6.0
        for _ in range(12):
            if time.monotonic() >= deadline:
                break
            self._sleep(0.5)
            _, items = self.look()
            rec_btn = _find_rec(items)
            if rec_btn is not None:
                break
        if rec_btn is None:
            logger.warning("Holowork：点击统一设置后未出现「推荐设置」，跳过%s", self._debug_snapshot("holowork_no_rec"))
            return False

        self.tap(center(rec_btn), "Holowork·推荐设置")
        dec_btn = None
        deadline = time.monotonic() + 6.0
        for _ in range(12):
            if time.monotonic() >= deadline:
                break
            self._sleep(0.45)
            _, items = self.look()
            cand = _find_dec(items)
            if cand is not None and self._cyan_btn_lit(cand):
                dec_btn = cand
                break
        if dec_btn is None:
            logger.info("Holowork：推荐设置后无可派遣编队（决定未亮起），返回看板")
            self.tap(self._wp(BTN_TOP_CLOSE, "right"), "返回Holowork看板")
            self._sleep(1.0)
            self.look()
            return False

        self.tap(center(dec_btn), "Holowork·决定")
        deadline = time.monotonic() + 8.0
        for _ in range(14):
            if time.monotonic() >= deadline:
                break
            self._sleep(0.55)
            screen, items = self.look()
            if self._dismiss(screen, items):
                continue
            # 严禁用窄 ROI 判“推荐设置消失”：必须全图确认无「推荐设置」
            if find(items, "推荐设置") is not None:
                continue
            full_low = "".join(_compact(it.text).lower() for it in items)
            if "workingstart" in full_low:
                logger.info("Holowork：检测到 WORKING START，已通过「推荐设置」重新派遣")
                return True
            if find(items, "holowork", TITLE_ROI) is not None:
                setup_after = _find_setup(items)
                has_active = any(tok in full_low for tok in ("活动中", "进行中", "派遣中", "working"))
                if has_active or setup_after is None or not self._cyan_btn_lit(setup_after):
                    logger.info("Holowork：已通过「推荐设置」重新派遣")
                    return True
        logger.warning(
            "Holowork：点击「决定」后未能确认派遣生效（仍停留在设置页或统一设置未变暗）%s",
            self._debug_snapshot("holowork_dispatch_unconfirmed"),
        )
        return False

    def _walk_step(self, dx: int, dy: int, hold_s: float = 0.4, *, settle_s: float = 0.45) -> None:
        hold_keys = getattr(self.touch, "hold_keys", None)
        if callable(hold_keys):
            vks: list[int] = []
            if dy < -10:
                vks.append(ord("W"))
            elif dy > 10:
                vks.append(ord("S"))
            if dx < -10:
                vks.append(ord("A"))
            elif dx > 10:
                vks.append(ord("D"))
            if not vks:
                vks.append(ord("W"))
            hold_keys(vks, hold_s)
            self._sleep(max(0.0, float(settle_s)))
            return
        w, h = self.source.size
        sx, sy = w / 1280.0, h / 720.0
        stick_pt = (255, 555) if is_wide_aspect(w, h) else BTN_PARK_STICK
        x0, y0 = round(stick_pt[0] * sx), round(stick_pt[1] * sy)
        x1, y1 = round((stick_pt[0] + dx) * sx), round((stick_pt[1] + dy) * sy)
        try:
            self.touch.down(0, x0, y0)
            self.touch.flush()
            self._sleep(0.05)
            self.touch.move(0, x1, y1)
            self.touch.flush()
            self._sleep(hold_s)
        finally:
            self.touch.up(0)
            self.touch.flush()
        self._sleep(max(0.0, float(settle_s)))

    def _try_switch_arcade_to_casino(self, *, skip_navigate: bool) -> bool:
        """尝试将电玩巨蛋城切换回赌场区；仅在实际完成区域切换时返回 True（原本就在赌场区返回 False 防重复重试）。"""
        from ..minigames import toggle_arcade_play_area

        sw_info: dict[str, Any] = {}
        try:
            ok = toggle_arcade_play_area(
                self,
                target_zone="casino",
                skip_navigate=skip_navigate,
                out_info=sw_info,
            )
        except TypeError:
            ok = toggle_arcade_play_area(self, target_zone="casino", skip_navigate=skip_navigate)
        if not ok:
            return False
        if sw_info.get("already_ok"):
            return False
        return True

    def _claim_park_scene(
        self,
        kind: str,
        *,
        is_holo_home: bool = False,
        allow_roulette_zone_fix: bool = True,
    ) -> bool:
        self._roulette_needs_retry = False
        if not self._wait_park_load(want_holowork=False):
            logger.warning("乐园传送：超时未回到主界面")
            return False
        want_word = "刮奖券" if kind == "roulette" else "礼物"
        lever_words = ("切换操纵杆", "更改游玩区域", "游玩区域", "switchlever", "lever", "レバー", "레버")

        park_pill_roi: Rect = (740, 360, 520, 160) if self._is_wide() else PARK_PILL_ROI

        def _find_want_pill(items: list[OcrItem]) -> OcrItem | None:
            return next(
                (it for it in items if in_roi(it, park_pill_roi) and want_word in _compact(it.text)),
                None,
            )

        def _find_lever_pill(items: list[OcrItem]) -> OcrItem | None:
            for it in items:
                if not in_roi(it, park_pill_roi):
                    continue
                low = _compact(it.text).lower()
                if any(kw in low for kw in lever_words):
                    return it
            return None

        def _short_walk_forward() -> None:
            try:
                self._walk_step(0, -75, 0.35, settle_s=0.25)
            except TypeError:
                self._walk_step(0, -75, 0.35)

        pill: OcrItem | None = None
        if is_holo_home and kind == "gift":
            from .park_mover import walk_holo_home_to_gift

            pill = walk_holo_home_to_gift(self, _find_want_pill)
        elif kind == "gift":
            # 先原地检测目标按钮，再每次短步 0.35s 后立即检测，出现即早停点击（绝不死板走完 4 步）
            pill = _find_want_pill(self._items or [])
            if pill is None:
                _, items = self.look()
                pill = _find_want_pill(items)
            for _ in range(5):
                if pill is not None:
                    break
                _short_walk_forward()
                _, items = self.look()
                pill = _find_want_pill(items)
            if pill is None:
                from .park_mover import walk_holo_home_to_gift

                logger.info("乐园通知：短步直走未见「礼物」按钮，启用视觉伺服寻路兜底")
                pill = walk_holo_home_to_gift(self, _find_want_pill, max_cycles=14)
        else:
            # 恰玛红心大转盘：先原地检按钮，再每次短步 0.35s 立即复检，出现即早停点击
            saw_lever = False
            cur_items = self._items or []
            pill = _find_want_pill(cur_items)
            if pill is None:
                _, cur_items = self.look()
                pill = _find_want_pill(cur_items)
            if pill is None and allow_roulette_zone_fix and _find_lever_pill(cur_items) is not None:
                saw_lever = True
            if pill is None and not saw_lever:
                for _ in range(6):
                    _short_walk_forward()
                    _, items = self.look()
                    pill = _find_want_pill(items)
                    if pill is not None:
                        break
                    if allow_roulette_zone_fix and _find_lever_pill(items) is not None:
                        saw_lever = True
                        break
            if pill is None and allow_roulette_zone_fix:
                if saw_lever:
                    logger.info("乐园通知(大转盘)：检测到「切换操纵杆」，当前电玩城疑似处于游戏区，原地切换回赌场区...")
                    if self._try_switch_arcade_to_casino(skip_navigate=True):
                        self._roulette_needs_retry = True
                        return False
                else:
                    logger.info("乐园通知(大转盘)：直走短步未出现「刮奖券」，尝试经地图将电玩城切换回赌场区...")
                    if self._try_switch_arcade_to_casino(skip_navigate=False):
                        self._roulette_needs_retry = True
                        return False
        if pill is None:
            logger.info("乐园通知：走近后未出现「%s」交互按钮，跳过%s", want_word, self._debug_snapshot(f"park_{kind}_no_pill"))
            return False
        self.tap(center(pill), f"乐园·{want_word}")
        return self._settle_park_interact()

    def _settle_park_interact(self, timeout_s: float = 15.0) -> bool:
        deadline = time.monotonic() + timeout_s
        calm = 0
        acted = False
        while time.monotonic() < deadline:
            self._sleep(0.85)
            screen, items = self.look()
            if self._dismiss(screen, items):
                acted = True
                calm = 0
                continue
            closer = find(items, "关闭", REWARD_OK_ROI, exact=True)
            if closer is not None and not find(items, "取消", exact=True):
                self.tap(center(closer), "关闭奖励")
                acted = True
                calm = 0
                continue
            if find(items, "点击刮开"):
                self.tap(BTN_PARK_SCRATCH, "刮开奖券")
                acted = True
                calm = 0
                continue
            # 3D 对话期间顶部 HUD 仍在，仅底部中央对话区 (x=280..1020, y=550..695) 会出现角色名牌与台词
            dlg = any(in_roi(it, (280, 550, 740, 145)) for it in items)
            if dlg and not has_confirm(items):
                self.tap(BTN_PARK_DIALOG, "推进对话")
                acted = True
                calm = 0
                continue
            if screen is Screen.HOME and not dlg:
                calm += 1
                if calm >= (1 if acted else 2):
                    return True
                continue
            calm = 0
        return acted

    def _pass_missions_roi_and_pt(self) -> tuple[Rect, tuple[int, int]]:
        if self._is_wide():
            return self._wr((320, 125, 220, 70), "center"), (481, 160)
        return PASS_MISSIONS_ROI, BTN_PASS_MISSIONS

    def _daily_missions(self) -> None:
        """实机主界面顶栏为「任务」（打开任务通行证→任务分页）与「成就」，逐一尝试领取。"""
        if self._open_page("任务通行证"):
            pm_roi, pm_pt = self._pass_missions_roi_and_pt()
            tab_it = self._poll_until(
                lambda its: find(its, "任务", pm_roi, exact=True) or find(its, "任务", pm_roi),
                timeout_s=2.2,
                interval_s=0.35,
                max_polls=4,
            )
            self.tap(center(tab_it) if tab_it is not None else pm_pt, "任务通行证·任务")
            self._sleep(0.7)
            self.look()
            self._claim("任务通行证", "任务·一键领取", max_rounds=4)
            self._leave_page("任务通行证")
        self.go_home()
        ach_entry = self._poll_until(
            lambda its: find(its, "成就"),
            timeout_s=2.4,
            interval_s=0.35,
            max_polls=5,
        )
        if ach_entry is not None:
            if self._open_page("成就"):
                self._claim("成就", max_rounds=4)
                self._leave_page("成就")

    def _daily_pass(self) -> None:
        if not self._open_page("任务通行证"):
            return
        count = len(pass_banners(self._items, frame=self._frame))
        pm_roi, pm_pt = self._pass_missions_roi_and_pt()
        pass_tab_roi = self._wr((110, 130, 160, 60), "center") if self._is_wide() else (110, 130, 120, 60)
        pass_tab_pt = self._wp(PASS_TAB_PASS, "center")
        for i in range(max(count, 1)):
            label = "任务通行证" if count <= 1 else f"任务通行证（{i + 1}/{count}）"
            if count > 1:
                self._select_pass(i, count, label)
            pass_it = self._poll_until(
                lambda its: find(its, "通行证", pass_tab_roi, exact=True) or find(its, "通行证", pass_tab_roi),
                timeout_s=2.0,
                interval_s=0.35,
                max_polls=4,
            )
            self.tap(center(pass_it) if pass_it is not None else pass_tab_pt, "通行证分页")
            self._sleep(0.7)
            self.look()
            self._claim("任务通行证", label, max_rounds=4)
            tab_it = self._poll_until(
                lambda its: find(its, "任务", pm_roi, exact=True) or find(its, "任务", pm_roi),
                timeout_s=2.0,
                interval_s=0.35,
                max_polls=4,
            )
            self.tap(center(tab_it) if tab_it is not None else pm_pt, "通行证·任务分页")
            self._sleep(0.7)
            self.look()
            self._claim("任务通行证", label.replace("任务通行证", "通行证任务"), max_rounds=4)

    def _select_pass(self, index: int, count: int, label: str) -> None:
        banners = pass_banners(self._items, frame=self._frame)
        if len(banners) != count:
            return
        date, point, selected = banners[index]
        if not selected:
            self.tap(point, label)
            for _ in range(10):
                self._sleep(0.5)
                screen, items = self.look()
                if self._dismiss(screen, items) or page_title(items) != "任务通行证":
                    continue
                banners = pass_banners(items, frame=self._frame)
                if len(banners) == count and banners[index][2]:
                    break
            self._sleep(0.8)
            self.look()
        logger.info("%s：%s 截止", label, date)

    def _daily_event(self) -> None:
        """进入「活动 → 活动一览 → Event Hub / 任务 Event」，兼容章节、积分、直达任务等多种活动格式并领取奖励。"""
        ev_entry = self._poll_until(
            lambda its: find(its, "活动"),
            timeout_s=2.6,
            interval_s=0.35,
            max_polls=6,
        )
        if ev_entry is None:
            logger.info("活动任务：主界面未显示活动入口，跳过")
            return
        self.tap(center(ev_entry), "活动")
        if not self._wait_event_screen(
            lambda its: self._is_event_top(its) or self._is_event_hub(its) or self._is_event_missions(its),
            "活动一览",
        ):
            logger.warning("活动任务：没能打开活动页面，跳过%s", self._debug_snapshot("event_top_fail"))
            return
        # 若点击「活动」直达活动主页或活动任务页，直接领取并退出
        if self._is_event_missions(self._items):
            self._claim_event_missions(return_to_hub=False)
            self._leave_event_to(lambda _its: False, "关闭活动任务")
            self.go_home()
            return
        if self._is_event_hub(self._items):
            self._claim_event_hub()
            self._leave_event_to(lambda _its: False, "关闭活动主页")
            self.go_home()
            return

        seen_cards: set[str] = set()
        seen_patches: list[np.ndarray] = []
        pre_swipe_patch: np.ndarray | None = None
        for card_idx in range(6):
            _, items = self.look()
            if self._is_event_missions(items):
                self._claim_event_missions(return_to_hub=False)
                self._leave_event_to(self._is_event_top, "返回活动一览")
                continue
            if self._is_event_hub(items):
                self._claim_event_hub()
                self._leave_event_to(self._is_event_top, "返回活动一览")
                continue
            if not self._is_event_top(items):
                break
            marker = self._event_card_marker(items)
            cur_patch = self._event_card_patch(self._frame)
            is_dup_marker = bool(marker) and self._event_card_already_seen(marker, seen_cards)
            is_dup_frame = cur_patch is not None and (
                (pre_swipe_patch is not None and self._event_card_patch_similar(cur_patch, pre_swipe_patch))
                or any(self._event_card_patch_similar(cur_patch, prev) for prev in seen_patches)
            )
            if is_dup_marker or is_dup_frame:
                logger.info("活动任务：已滑到最后一张活动卡片（%s），结束排查", marker or f"第{card_idx}张")
                break
            if marker:
                seen_cards.add(marker)
            if cur_patch is not None:
                seen_patches.append(cur_patch)
            returned_from_subpage = False
            if find(items, "活动已结束"):
                logger.info("活动任务：活动卡片已结束（%s），跳过", marker or f"第{card_idx + 1}张")
            elif (go_pt := self._find_event_go_btn(items)) is not None:
                self.tap(go_pt, "进入活动(GO)")
                if self._wait_event_screen(
                    lambda its: self._is_event_hub(its) or self._is_event_missions(its),
                    "活动主页",
                ):
                    if self._is_event_missions(self._items):
                        self._claim_event_missions(return_to_hub=False)
                    else:
                        self._claim_event_hub()
                    self._leave_event_to(self._is_event_top, "返回活动一览")
                    returned_from_subpage = True
                else:
                    sample = "、".join(_compact(i.text) for i in self._items[:8] if _compact(i.text))
                    logger.warning(
                        "活动任务：进入活动后未识别到活动主页或任务页（识别文字=%s）%s",
                        sample or "无",
                        self._debug_snapshot("event_enter_fail"),
                    )
                    if not self._is_event_top(self._items):
                        self._leave_event_to(self._is_event_top, "返回活动一览")
                        returned_from_subpage = True
            else:
                sample = "、".join(_compact(i.text) for i in items[:8] if _compact(i.text))
                logger.info(
                    "活动任务：活动一览第 %d 张卡片未找到 GO 入口（识别文字=%s）%s",
                    card_idx + 1,
                    sample or "无",
                    self._debug_snapshot("event_card_no_go"),
                )
            if returned_from_subpage:
                self._sleep(0.4)
                _, _ = self.look()
            pre_swipe_patch = self._event_card_patch(self._frame)
            self.swipe(*EVENT_SWIPE, duration_s=0.35)
            self._sleep(1.0)
        self._leave_event_to(lambda _its: False, "关闭活动一览")
        self.go_home()

    def _claim_event_hub(self) -> bool:
        _, items = self.look()
        if self._is_event_missions(items):
            return self._claim_event_missions(return_to_hub=False)
        claimed = False
        # 部分活动主页本身可能直接带有「全部领取 / 一键领取」按钮
        ev_claim_roi = self._wr(EVENT_CLAIM_ROI, "right")
        if find(items, "一键领取", ev_claim_roi) is not None:
            claimed |= self._claim_event_current("活动主页·奖励", quiet_log=True)
            _, items = self.look()
        btn = self._find_event_hub_task_btn(items, frame=self._frame)
        self.tap(center(btn) if btn is not None else self._wp(BTN_EVENT_MISSION, "right"), "活动·任务")
        if not self._wait_event_screen(self._is_event_missions, "任务 Event"):
            logger.warning("活动任务：没能打开任务 Event 页面%s", self._debug_snapshot("event_missions_fail"))
            return claimed
        return self._claim_event_missions(return_to_hub=True) or claimed

    def _claim_event_missions(self, *, return_to_hub: bool = True) -> bool:
        claimed = False
        top_tab_roi = self._wr(EVENT_TOP_TAB_ROI, "center")
        ch_all_roi = self._wr(EVENT_CH_ALL_ROI, "center")
        # 1) 若进门默认落在某个待领分页/章节（如 Chapter1 且尚未切到 ALL），先直接领当前页
        claimed |= self._claim_event_current("活动任务·当前页", quiet_log=True)

        # 2) 若存在 ALL 分页且尚未展开顶部的「每日」「自由」分页，先切到 ALL（章节活动格式）
        _, items = self.look()
        has_top_tabs = any(find(items, t, top_tab_roi) is not None for t in ("每日", "自由", "免费", "フリー", "자유"))
        if not has_top_tabs and (all_tab := find(items, "ALL", ch_all_roi, exact=True)) is not None:
            self.tap(center(all_tab), "活动任务·ALL")
            self._sleep(0.8)
            _, items = self.look()
            has_top_tabs = any(
                find(items, t, top_tab_roi) is not None for t in ("每日", "自由", "免费", "フリー", "자유")
            )

        # 3) 依次切换顶部各命名分页（每日 / 自由 / 普通 / 限定 / 累计 / 挑战等，适配普通活动、章节活动与特殊活动）
        tapped_top_xs: list[int] = []
        if has_top_tabs or any(find(items, t, top_tab_roi) is not None for t in EVENT_TOP_TABS):
            for tab in EVENT_TOP_TABS:
                _, cur = self.look()
                it = find(cur, tab, top_tab_roi)
                if it is None:
                    continue
                cx = round(center(it)[0])
                if any(abs(cx - prev) < 40 for prev in tapped_top_xs):
                    continue
                tapped_top_xs.append(cx)
                self.tap(center(it), f"活动任务·{tab}")
                self._sleep(0.8)
                self.look()
                claimed |= self._claim_event_current(f"活动任务·{tab}")
        else:
            claimed |= self._claim_event_current("活动任务")

        # 4) 兜底扫描顶部未知名称分页上仍带粉红「!」小红点的标签（绝不误碰下方的 ALL/章节条）
        tried_top_badges: set[int] = set()
        for _ in range(5):
            _, cur = self.look()
            anchor = find(cur, "ALL", ch_all_roi, exact=True)
            top_h = max(0, min(95, round(anchor.y - 25) - 85)) if anchor is not None else 95
            if top_h < 25:
                break
            badges = self._pink_badges(self._wr((320, 85, 920, top_h), "center"))
            target = next(
                (
                    (bx, by)
                    for bx, by in badges
                    if round(bx / 120) not in tried_top_badges
                    and not any(-20 <= bx - prev <= 210 for prev in tapped_top_xs)
                ),
                None,
            )
            if target is None:
                break
            bx, by = target
            tried_top_badges.add(round(bx / 120))
            self.tap((bx - round(65 * wide_x_scale(*self._daily_screen_size())), by + 18), "活动任务·红点分页")
            self._sleep(0.8)
            self.look()
            claimed |= self._claim_event_current("活动任务·红点分页")

        # 5) 扫一遍右侧 1..5 章节/子分页条上仍带粉红「!」小红点的页签并逐一领取
        tried_chapters: set[int] = set()
        for _ in range(6):
            _, cur = self.look()
            anchor = find(cur, "ALL", ch_all_roi, exact=True)
            if anchor is not None:
                ry, rh = round(anchor.y - 25), 55
            else:
                # 无 ALL 锚点时仅扫描顶栏下方次级标签区，避免重复点顶栏「每日/自由」
                ry, rh = 180, 75
            badges = self._pink_badges(self._wr((550, ry, 690, rh), "center"))
            target = next(((bx, by) for bx, by in badges if round(bx / 120) not in tried_chapters), None)
            if target is None:
                break
            bx, by = target
            tried_chapters.add(round(bx / 120))
            self.tap((bx - round(55 * wide_x_scale(*self._daily_screen_size())), by + 18), "活动任务·红点章节")
            self._sleep(0.8)
            self.look()
            claimed |= self._claim_event_current("活动任务·红点章节")

        # 6) 兼容左侧竖排分页格式（若左侧列表存在粉红「!」小红点则逐一点击领取）
        tried_left: set[int] = set()
        for _ in range(5):
            _, _cur = self.look()
            left_badges = self._pink_badges((40, 120, 290, 480))
            target = next(((bx, by) for bx, by in left_badges if round(by / 60) not in tried_left), None)
            if target is None:
                break
            bx, by = target
            tried_left.add(round(by / 60))
            self.tap((max(80, bx - round(55 * wide_x_scale(*self._daily_screen_size()))), by + 18), "活动任务·左侧分页")
            self._sleep(0.8)
            self.look()
            claimed |= self._claim_event_current("活动任务·左侧分页")

        if not claimed:
            logger.info("活动任务：当前没有可领取的任务奖励")
        if return_to_hub:
            self._leave_event_to(self._is_event_hub, "关闭任务 Event")
        return claimed

    def _pink_badges(self, roi: Rect) -> list[tuple[int, int]]:
        """识别页签/按钮右上角的粉红「!」小红点，返回 1280x720 设计坐标列表。"""
        if not isinstance(self._frame, np.ndarray):
            return []
        fh, fw = self._frame.shape[:2]
        x0 = max(0, round(roi[0] * fw / 1280.0))
        y0 = max(0, round(roi[1] * fh / 720.0))
        x1 = min(fw, round((roi[0] + roi[2]) * fw / 1280.0))
        y1 = min(fh, round((roi[1] + roi[3]) * fh / 720.0))
        sub = self._frame[y0:y1, x0:x1]
        if sub.size == 0:
            return []
        b, g, r = sub[:, :, 0].astype(np.int16), sub[:, :, 1].astype(np.int16), sub[:, :, 2].astype(np.int16)
        mask = ((r >= 220) & (b >= 160) & (g <= 170) & (r - g >= 55) & (b - g >= 25)).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        n, _, stats, centroids = cv2.connectedComponentsWithStats(closed)
        out: list[tuple[int, int]] = []
        sx, sy = 1280.0 / fw, 720.0 / fh
        min_a, max_a = round(80 / (sx * sy)), round(1600 / (sx * sy))
        for k in range(1, n):
            _, _, w, h, area = stats[k]
            dw, dh = w * sx, h * sy
            if min_a <= area <= max_a and 10 <= dw <= 42 and 10 <= dh <= 42 and 0.6 <= dw / max(dh, 1e-3) <= 1.6:
                out.append((round((x0 + centroids[k][0]) * sx), round((y0 + centroids[k][1]) * sy)))
        return sorted(out)

    def _cyan_btn_lit(self, btn: OcrItem) -> bool:
        """判断青色主按钮是否亮起（按 wide_x_scale 缩放水平探针，严格区分实机禁用暗青 V≈215 与亮青 V≈255）。"""
        pt = center(btn)
        dx = round(EVENT_CLAIM_LIT_DX * wide_x_scale(*self._daily_screen_size()))
        for probe in ((pt[0], pt[1] - 22), (pt[0] + dx, pt[1])):
            patch = self._patch(probe)
            if not patch.size:
                continue
            b_mean = float(patch[:, :, 0].mean())
            r_mean = float(patch[:, :, 2].mean())
            v_mean = float(patch.max(axis=2).mean())
            if self._lit(probe) and (b_mean - r_mean) >= 40.0 and v_mean >= 232.0 and float(patch.mean()) >= 150.0:
                return True
        return False

    def _claim_event_current(self, label: str, *, quiet_log: bool = False, max_rounds: int = 4) -> bool:
        claimed_any = False
        ev_claim_roi = self._wr(EVENT_CLAIM_ROI, "right")
        for round_idx in range(max(1, max_rounds)):
            if round_idx > 0:
                self._sleep(0.4)
            _, items = self.look()
            btn = find(items, "一键领取", ev_claim_roi, exact=True) or find(items, "一键领取", ev_claim_roi)
            if btn is None:
                if round_idx == 0 and not quiet_log:
                    logger.info("%s：当前没有可领取的任务奖励", label)
                break
            if not self._cyan_btn_lit(btn):
                if round_idx == 0 and not quiet_log:
                    logger.info("%s：全部领取未亮起，跳过", label)
                break
            self.tap(center(btn), f"{label}·全部领取")
            popups = self._settle_event_claim(label)
            claimed_any = True
            if round_idx == 0:
                logger.info("%s：已领取%s", label, f"（{popups} 个弹窗）" if popups else "")
            else:
                logger.info(
                    "%s：新完成任务再次领取（第 %d 轮%s）",
                    label,
                    round_idx + 1,
                    f"，{popups} 个弹窗" if popups else "",
                )
            if popups == 0:
                break
        return claimed_any

    def _settle_event_claim(self, label: str, timeout_s: float = 20.0) -> int:
        deadline = time.monotonic() + timeout_s
        quiet_since = None
        popups = 0
        while time.monotonic() < deadline:
            self._sleep(0.8)
            screen, items = self.look()
            if self._dismiss(screen, items):
                popups += 1
                quiet_since = None
                continue
            closer = find(items, "关闭", BOTTOM_ROI, exact=True)
            if closer is not None and not find(items, "取消", exact=True):
                self.tap(center(closer), "关闭")
                popups += 1
                quiet_since = None
                continue
            if has_confirm(items):
                raise self._fail(f"{label} 领取后出现未知确认框（安全中止）")
            if self._is_event_missions(items):
                now = time.monotonic()
                if quiet_since is None:
                    quiet_since = now
                elif now - quiet_since >= 1.8:
                    return popups
                continue
            quiet_since = None
        return popups

    def _wait_event_screen(self, pred, name: str, timeout_s: float = 12.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self._sleep(0.8)
            screen, items = self.look()
            if pred(items):
                self._sleep(0.4)
                self.look()
                return True
            self._dismiss(screen, items)
        return False

    def _leave_event_to(self, pred, what: str, timeout_s: float = 10.0) -> None:
        close_pt = self._wp(BTN_TOP_CLOSE, "right")
        self.tap(close_pt, what)
        last_tap = time.monotonic()
        deadline = last_tap + timeout_s
        while time.monotonic() < deadline:
            self._sleep(0.7)
            screen, items = self.look()
            if screen is Screen.HOME or pred(items):
                return
            if self._dismiss(screen, items):
                last_tap = time.monotonic()
                continue
            now = time.monotonic()
            if now - last_tap >= 3.0:
                self.tap(close_pt, what)
                last_tap = now

    def _cyan_point_lit(self, point: tuple[int, int]) -> bool:
        """判断指定设计坐标处是否为亮起青色按钮，并排除纯色测试背景。"""
        patch = self._patch(point)
        if not patch.size or not self._lit(point):
            return False
        b, g, r = float(patch[:, :, 0].mean()), float(patch[:, :, 1].mean()), float(patch[:, :, 2].mean())
        if b - r < 45 or b < 170 or g < 130:
            return False
        ref = self._patch((point[0], max(40, point[1] - 90)))
        if ref.size and abs(float(ref[:, :, 0].mean()) - b) < 8 and abs(float(ref[:, :, 2].mean()) - r) < 8:
            return False
        return True

    def _find_event_go_btn(self, items: list[OcrItem]) -> tuple[int, int] | None:
        """在活动一览卡片上寻找进入按钮（兼容 GO / G0 / →GO / 前往 / 进入 及视觉青钮兜底）。"""
        go_roi = self._wr(EVENT_GO_ROI, "right")
        go_pt = self._wp(BTN_EVENT_GO, "right")
        for roi in (go_roi, (200, 480, 1060, 230)):
            for it in items:
                if in_roi(it, roi) and EVENT_GO_RE.fullmatch(it.text.strip()):
                    return center(it)
        for label in EVENT_GO_LABELS:
            btn = find(items, label, go_roi, exact=True) or find(items, label, go_roi)
            if btn is not None:
                return center(btn)
        # 艺术字 GO 在缩放分辨率下偶尔 OCR 漏检：结合粉红「!」红点或青色胶囊按钮兜底定位
        if not find(items, "活动已结束"):
            badges = self._pink_badges(self._wr((940, 550, 310, 150), "right"))
            if badges:
                bx, by = badges[-1]
                return (max(960, bx - 70), min(680, by + 22))
            if self._cyan_point_lit(go_pt):
                return go_pt
        return None

    @staticmethod
    def _find_event_hub_task_btn(items: list[OcrItem], frame: np.ndarray | None = None) -> OcrItem | None:
        """在任意活动主页布局中定位「任务 / 活动任务」按钮（右栏优先，全页正文次之，避开顶栏 HUD）。"""
        fw, fh = frame_size(frame)
        hub_task_roi = wide_roi(EVENT_HUB_TASK_ROI, fw, fh, anchor="right")
        for roi in (hub_task_roi, (20, 110, 1240, 590)):
            for label in ("活动任务", "任务"):
                it = find(items, label, roi, exact=True)
                if it is not None:
                    return it
        for it in items:
            if not in_roi(it, hub_task_roi):
                continue
            compact = _compact(it.text)
            if "任务" in compact and "通行证" not in compact:
                return it
        for it in items:
            if not in_roi(it, (20, 110, 1240, 590)):
                continue
            compact = _compact(it.text)
            if "活动任务" in compact and "通行证" not in compact:
                return it
        return None

    @_ClassOrInstanceMethod
    def _is_event_top(owner_or_self: Any, items: list[OcrItem]) -> bool:
        if owner_or_self._is_event_missions(items):
            return False
        go_roi = (
            owner_or_self._wr(EVENT_GO_ROI, "right")
            if not isinstance(owner_or_self, type) and hasattr(owner_or_self, "_wr")
            else EVENT_GO_ROI
        )
        has_exchange = find(items, "兑换所") is not None or find(items, "交换所") is not None
        has_go = any(in_roi(it, go_roi) and EVENT_GO_RE.fullmatch(it.text.strip()) for it in items)
        return (
            find(items, "还可以玩得更尽兴") is not None
            or find(items, "活动一览", TITLE_ROI) is not None
            or (
                find(items, "活动", TITLE_ROI) is not None
                and not has_exchange
                and find(items, "排名") is None
                and find(items, "任务", (40, 5, 220, 80)) is None
                and owner_or_self._find_event_hub_task_btn(items) is None
            )
            or (has_go and not has_exchange and find(items, "排名") is None)
        )

    @classmethod
    def _is_event_hub(cls, items: list[OcrItem]) -> bool:
        if cls._is_event_missions(items):
            return False
        if find(items, "还可以玩得更尽兴") is not None or find(items, "活动一览", TITLE_ROI) is not None:
            return False
        # 排除主界面顶栏 HUD（主界面顶栏同时存在 活动/游戏/演出/任务/成就/扭蛋）
        if sum(find(items, t, (650, 0, 630, 120)) is not None for t in ("活动", "游戏", "演出", "任务", "成就", "扭蛋")) >= 3:
            return False
        has_exchange = find(items, "兑换所") is not None or find(items, "交换所") is not None
        has_ranking = find(items, "排名") is not None
        if has_exchange and has_ranking:
            return True
        has_signal = any(find(items, s) is not None for s in EVENT_HUB_SIGNALS)
        if cls._find_event_hub_task_btn(items) is not None and has_signal:
            return True
        return find(items, "活动加成") is not None and (
            has_exchange or has_ranking or find(items, "玩法") is not None or find(items, "正在举办") is not None
        )

    @_ClassOrInstanceMethod
    def _is_event_missions(owner_or_self: Any, items: list[OcrItem]) -> bool:
        if not isinstance(owner_or_self, type) and hasattr(owner_or_self, "_wr"):
            ch_all_roi = owner_or_self._wr(EVENT_CH_ALL_ROI, "center")
            top_tab_roi = owner_or_self._wr(EVENT_TOP_TAB_ROI, "center")
        else:
            ch_all_roi = EVENT_CH_ALL_ROI
            top_tab_roi = EVENT_TOP_TAB_ROI
        return find(items, "任务", (40, 5, 220, 80)) is not None and (
            find(items, "Event", (40, 5, 260, 100)) is not None
            or find(items, "活动", (40, 5, 260, 100)) is not None
            or find(items, "ALL", ch_all_roi, exact=True) is not None
            or any(find(items, t, top_tab_roi) is not None for t in ("每日", "自由", "免费", "フリー", "자유"))
        )

    @staticmethod
    def _event_card_marker(items: list[OcrItem]) -> str:
        deadline_tok = ""
        body_toks: list[str] = []
        skip_toks = {"活动一览", "还可以玩得更尽兴", "活动", "event", "go", "g0"}
        for it in items:
            c = _compact(it.text)
            if not c:
                continue
            low = c.lower()
            if low.startswith(("剩余", "还剩", "remaining", "left")):
                continue
            if not deadline_tok and (
                "截止" in c or "结束" in c or "until" in low or "period" in low or "ends" in low
            ):
                deadline_tok = c
                continue
            if in_roi(it, (150, 140, 980, 500)) and low not in skip_toks and not EVENT_GO_RE.fullmatch(it.text.strip()):
                if len(c) >= 2 and c not in body_toks:
                    body_toks.append(c)
        parts = ([deadline_tok] if deadline_tok else []) + body_toks[:4]
        return "|".join(parts)

    @staticmethod
    def _event_card_patch(frame: np.ndarray | None) -> np.ndarray | None:
        """提取「活动一览」当前居中活动横幅的纹理缩略图，用于滑到末卡后去重。"""
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            return None
        img = cv2.resize(frame, (1280, 720)) if frame.shape[:2] != (720, 1280) else frame
        patch = cv2.resize(img[155:580, 160:1100], (160, 72), interpolation=cv2.INTER_AREA).astype(np.float32)
        if float(np.std(patch)) < 5.0:
            return None
        return patch

    @staticmethod
    def _event_card_patch_similar(p1: np.ndarray, p2: np.ndarray) -> bool:
        tmpl = p1[6:66, 14:146]
        res = cv2.matchTemplate(p2, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        mx, my = int(max_loc[0]), int(max_loc[1])
        local_mad = float(np.mean(np.abs(p2[my : my + 60, mx : mx + 132] - tmpl)))
        return bool(max_val >= 0.96 or (max_val >= 0.92 and local_mad <= 16.0))

    @staticmethod
    def _event_card_already_seen(marker: str, seen_cards: set[str]) -> bool:
        if not marker:
            return False
        if marker in seen_cards:
            return True

        def _split(m: str) -> tuple[str, str]:
            parts = m.split("|")
            first_low = parts[0].lower()
            if parts and any(k in first_low for k in ("截止", "结束", "until", "period", "ends")):
                return parts[0], "".join(parts[1:])
            return "", "".join(parts)

        dead, body = _split(marker)
        for prev in seen_cards:
            p_dead, p_body = _split(prev)
            if body and p_body:
                body_sim = SequenceMatcher(None, body, p_body).ratio()
                if (dead == p_dead or not dead or not p_dead) and body_sim >= 0.72:
                    return True
                if dead and p_dead and SequenceMatcher(None, dead, p_dead).ratio() >= 0.85 and body_sim >= 0.80:
                    return True
        return False

    def _daily_shop(self) -> None:
        """打开商店（经由右上角菜单→商店）并切换到「超值套装」，领取每周免费礼包（周一 03:00 刷新）且严格核对红色钻石不变。"""
        account = getattr(self.cfg.device, "package", "") or "default"
        if self.store is not None and self.store.is_weekly_shop_done(account):
            logger.info("商店每周免费礼包：本周期（周一 03:00 刷新）已领过，跳过")
            return
        if not self._open_page("商店"):
            return
        wide = self._is_wide()
        packs_roi: Rect = (30, 90, 280, 460) if wide else (0, 0, 1280, 720)
        tab = self._poll_until(
            lambda its: find(its, "超值套装", packs_roi) or find(its, "礼包", packs_roi) or find(its, "超值套装"),
            timeout_s=2.4,
            interval_s=0.35,
            max_polls=5,
        )
        packs_fb = (186, 235) if wide else BTN_SHOP_PACKS_TAB
        self.tap(center(tab) if tab is not None else packs_fb, "商店·超值套装")
        self._sleep(0.8)
        self.look()
        bought = self._claim_free_shop()
        if self.store is not None and page_title(self._items) == "商店" and not free_buys(self._items, frame=self._frame):
            self.store.mark_weekly_shop_done(account)
        logger.info(
            "商店每周免费礼包：%s",
            f"领了 {bought} 件免费商品" if bought else "本周当前没有可领的免费商品（周一 03:00 刷新）",
        )

    def _daily_gifts(self) -> None:
        if self._open_page("礼物"):
            self._claim("礼物")

    # ------------------------------------------------------------ 页面打开与返回

    def _open_page(self, title: str) -> bool:
        raw_default = HOME_ENTRIES.get(title)
        if raw_default is None:
            return False
        wide = self._is_wide()
        if page_title(self._items or []) == title:
            return True
        # 实机中「礼物」「商店」收在右上角 ≡ 菜单里，图标中心位于文字标签上方约 30~40px
        if title in MENU_PAGES and find(self._items, title) is None:
            self.tap(self._wp(BTN_HOME_MENU, "right"), "菜单")
            if title == "礼物":
                it = self._poll_until(
                    lambda its: (
                        find(its, "礼物", (20, 220, 260, 220), exact=True)
                        or find(its, "礼物", (20, 220, 260, 220))
                        or find(its, "礼物", exact=True)
                    ),
                    timeout_s=2.4,
                    interval_s=0.35,
                    max_polls=5,
                )
                if it is not None:
                    point = (round(center(it)[0]), max(40, round(it.y) - 30))
                else:
                    point = (120, 338) if wide else MENU_PAGES[title]
            else:
                it = self._poll_until(
                    lambda its: find(its, title, exact=True) or find(its, title),
                    timeout_s=2.4,
                    interval_s=0.35,
                    max_polls=5,
                )
                if it is not None:
                    point = (round(center(it)[0]), max(40, round(it.y) - 40))
                else:
                    point = self._wp(MENU_PAGES[title], "right")
            self.tap(point, title)
            return self._wait_page(title, timeout_s=18.0, retap=point)
        entry_it = self._poll_until(
            lambda its: find(its, title, exact=True) or find(its, title),
            timeout_s=2.2,
            interval_s=0.35,
            max_polls=4,
        )
        default_pt = self._wp(raw_default, "right")
        point = center(entry_it) if entry_it is not None else default_pt
        self.tap(point, title)
        return self._wait_page(title, retap=point)

    def _wait_any_page(
        self, titles: tuple[str, ...], timeout_s: float = 12.0, retap: tuple[int, int] | None = None
    ) -> bool:
        start = tapped = time.monotonic()
        retapped = False
        while time.monotonic() - start < timeout_s:
            self._sleep(0.8)
            screen, items = self.look()
            got = page_title(items)
            if got in titles:
                self._sleep(0.8)
                self.look()
                return True
            if self._dismiss(screen, items):
                continue
            if screen is Screen.HOME and retap is not None and time.monotonic() - tapped > 4.0 and not retapped:
                self.tap(retap, titles[0])
                tapped = time.monotonic()
                retapped = True
        logger.warning("没能打开「%s」，跳过", "/".join(titles))
        return False

    def _wait_page(self, title: str, timeout_s: float = 12.0, retap: tuple[int, int] | None = None) -> bool:
        start = tapped = time.monotonic()
        retapped = False
        while time.monotonic() - start < timeout_s:
            self._sleep(0.8)
            screen, items = self.look()
            got = page_title(items)
            if got == title:
                self._sleep(0.8)
                self.look()
                return True
            if find(items, "年龄确认", self._wr(AGE_CHECK_ROI, "center"), exact=True):
                self.tap(self._button(items, "取消", self._wp(BTN_AGE_CANCEL, "center"), BOTTOM_ROI), "取消")
                logger.warning("打开「%s」时弹出年龄确认：请先在游戏内手动确认一次，本次跳过", title)
                self._sleep(1.0)
                return False
            if retap is None:
                self._dismiss(screen, items)
                continue
            if got is not None:
                logger.warning("点「%s」打开的是「%s」，跳过", title, got)
                return False
            if screen is Screen.HOME_TALK:
                logger.warning("点「%s」弹出了角色对话（主界面可能没有该入口），跳过", title)
                self._common_step(screen, items)
                self._sleep(1.0)
                return False
            if self._dismiss(screen, items):
                continue
            if screen is Screen.HOME and time.monotonic() - tapped > 4:
                if retapped:
                    break
                self.tap(retap, title)
                tapped = time.monotonic()
                retapped = True
        if retap is not None:
            logger.warning("没能打开「%s」，跳过", title)
        return False

    def _leave_page(self, title: str) -> None:
        if title in POPUP_PAGES and (closer := find(self._items, "关闭", self._wr(PAGE_CLOSE_ROI, "center"))):
            self.tap(center(closer), "关闭")
        else:
            self.tap(self._wp(BTN_TOP_CLOSE, "right"), "关闭")
        for _ in range(10):
            self._sleep(0.5)
            _, items = self.look()
            if page_title(items) != title:
                return

    def _leave_unknown_screen(self, screen: Screen, items: list[OcrItem]) -> bool:
        """安全退出未在通用枚举内的各类浮层弹窗与游戏子界面（新活动蓝叉、菜单抽屉、猜高低、钓鱼、小游戏门户、扭蛋、日常子页等）。"""
        if loading(items):
            return False
        is_playing = getattr(self, "_is_active_gameplay", None)
        if callable(is_playing) and is_playing(items):
            return False
        top_close_pt = self._wp(BTN_TOP_CLOSE, "right")
        # 组排模式严格保护：置顶于 MULTI_CONTINUE 之前，绝不误点「结束游戏」或右上角退房；若意外弹出退房确认则点「取消」留在房内
        if getattr(self.cfg.game, "live_mode", "") == "multi_party":
            if any(find(items, k) is not None for k in ("退出房间", "离开房间", "解散房间")):
                cancel_b = find(items, "取消", (120, 400, 1040, 280)) or find(items, "算了", (120, 400, 1040, 280))
                if cancel_b is not None:
                    self.tap(center(cancel_b), "取消退出组排房间")
                    return True
            if screen in (Screen.MULTI_CONTINUE, Screen.UNKNOWN):
                return False
        if screen is Screen.MULTI_CONTINUE:
            self.tap(center(b) if (b := find(items, "结束游戏")) else top_close_pt, "结束共同演出")
            return True
        if screen in (Screen.LIVE_OPTIONS, Screen.LB_RECOVER, Screen.LB_RECOVER_CONFIRM, Screen.RETRY_CONFIRM, Screen.PAUSE, Screen.ABORT_CONFIRM):
            return False

        # 0. 若停留在日常任务/商店/礼物/通行证/活动/Holowork 等子页面，直接按对应返回钮退出
        if gift_confirm(items, frame=self._frame) is not None:
            self.tap(self._button(items, "取消", self._wp(BTN_GIFT_CANCEL, "center")), "取消")
            return True
        title = page_title(items)
        if title is not None:
            self._leave_page(title)
            return True
        if find(items, "holowork", TITLE_ROI) and (hw_claim := self._holowork_claim_btn(items)) is not None:
            self.tap(center(hw_claim), "Holowork·确认领取")
            return True
        if (
            find(items, "holowork", TITLE_ROI)
            or self._is_event_top(items)
            or self._is_event_hub(items)
            or self._is_event_missions(items)
        ):
            self.tap(top_close_pt, "返回")
            return True

        # 1. 猜高低中途离开房间的二次确认弹窗（仅在主动退出时点击退出）
        if (find(items, "确定中途离开房间") or find(items, "失去已经押注")) and (leave_btn := find(items, "退出房间")):
            self.tap(center(leave_btn), "退出猜高低房间")
            return True

        # 2. 优先关闭手机菜单抽屉或顶层模态浮层「白底蓝环蓝×」（如新活动海报、公告弹窗、达成奖励）
        is_phone = getattr(self, "_is_phone_menu", None)
        if callable(is_phone) and is_phone(items):
            detect_top = getattr(self, "_detect_top_corner_close", None)
            top_pt = detect_top() if callable(detect_top) else None
            self.tap(top_pt or top_close_pt, "关闭手机菜单抽屉")
            return True
        detect_modal = getattr(self, "_detect_modal_close", None)
        modal_pt = detect_modal() if callable(detect_modal) else None
        if modal_pt is not None:
            self.tap(modal_pt, "关闭浮层弹窗")
            return True

        # 3. 钓鱼 GET!「算了/取消」及通用弹窗底部安全取消/关闭钮（绝不点击购买/抽取/继续）
        for kw in ("算了", "取消", "关闭"):
            btn = find(items, kw, (120, 440, 1080, 270), exact=True) or find(items, kw, (120, 440, 1080, 270))
            if btn is not None and center(btn)[1] >= 440:
                self.tap(center(btn), f"关闭弹窗({kw})")
                return True

        # 4. 通用右上角圆形「× / 主页」关闭钮（适配手机菜单抽屉、猜高低、钓鱼准备页、小游戏、扭蛋、拍照等）
        detect_top = getattr(self, "_detect_top_corner_close", None)
        top_pt = detect_top() if callable(detect_top) else None
        if top_pt is not None:
            self.tap(top_pt, "关闭当前子界面")
            return True

        # 4.5 猜高低（High&Low）牌桌页专用退出：优先视觉检出右上角紫色圆形白 ×，未检出回退 wide_point((1102, 48), "right")
        joined = "".join(_compact(it.text).lower() for it in items)
        hl_table_tokens = (
            "high&low",
            "highelow",
            "highglow",
            "押注并开始游戏",
            "两对以上可获得加倍机会",
        )
        if any(tok in joined for tok in hl_table_tokens):
            from ..mobile_games.high_low import HL_TABLE_CLOSE_XY, detect_high_low_close_button

            hl_close = detect_high_low_close_button(getattr(self, "_frame", None)) or self._wp(HL_TABLE_CLOSE_XY, "right")
            self.tap(hl_close, "关闭猜高低牌桌")
            return True

        # 5. 已知全屏子界面/手机菜单兜底右上角关闭 + 左上角「返回」按钮
        known_close_tokens = (
            "这里能钓到的鱼", "迷你游戏传送门", "个人资料",
            "乐曲商店", "抽取记录", "摄像头视角", "保有物品", "持有物品", "holo成员", "编辑小队",
        )
        if any(tok in joined for tok in known_close_tokens):
            self.tap(top_close_pt, "返回主界面")
            return True
        if back_btn := (find(items, "返回", (0, 0, 220, 95)) or find(items, "←", (0, 0, 120, 95))):
            self.tap(center(back_btn), "返回")
            return True
        return False

    def go_home(self, timeout_s: float = 60.0) -> None:
        """回到主界面：关闭弹窗与日常子页面，或点击右上角关闭/主页按钮。"""
        deadline = time.monotonic() + timeout_s
        last_unknown_warn = time.monotonic()
        prev_relogin = bool(getattr(self, "_in_relogin", False))
        self._in_relogin = True
        try:
            while True:
                screen, items = self.look()
                if screen is Screen.HOME:
                    return
                if screen in RELOGIN_SCREENS:
                    deadline = time.monotonic() + timeout_s
                if time.monotonic() > deadline:
                    raise self._fail(f"{timeout_s:.0f}s 内没能回到主界面")
                if screen is Screen.UNKNOWN and time.monotonic() - last_unknown_warn >= 6.0:
                    last_unknown_warn = time.monotonic()
                    sample = "、".join(_compact(i.text) for i in items[:6] if _compact(i.text))
                    logger.info("正在返回主界面（当前画面=%s，识别文字=%s）", screen, sample or "无")
                if self._dismiss(screen, items):
                    continue
                if gift_confirm(items, frame=self._frame) is not None:
                    self.tap(self._button(items, "取消", self._wp(BTN_GIFT_CANCEL, "center")), "取消")
                    self._sleep(1.0)
                    continue
                title = page_title(items)
                top_close_pt = self._wp(BTN_TOP_CLOSE, "right")
                if title is not None:
                    self._leave_page(title)
                elif screen is Screen.MAP or find(items, "MAP", (60, 0, 160, 70), exact=True):
                    pt = (
                        self._wp(BTN_MAP_CARD_CLOSE, "right")
                        if (
                            find(items, "前往附近")
                            or find(items, "目的地")
                            or find(items, "移动", self._wr((840, 470, 360, 120), "right"))
                        )
                        else top_close_pt
                    )
                    self.tap(pt, "关闭地图")
                    self._sleep(1.0)
                elif find(items, "holowork", TITLE_ROI) and (hw_claim := self._holowork_claim_btn(items)) is not None:
                    # Holowork 结算确认页右上角无返回按钮，必须先点右下角「领取 / Claim」才能退回看板
                    self.tap(center(hw_claim), "Holowork·确认领取")
                    self._sleep(1.2)
                elif find(items, "holowork", TITLE_ROI) or self._is_event_top(items) or self._is_event_hub(items) or self._is_event_missions(items):
                    self.tap(top_close_pt, "返回")
                    self._sleep(1.2)
                elif find(items, "持有物品") and find(items, "公告"):
                    self.tap(top_close_pt, "关闭菜单")
                    self._sleep(1.2)
                elif screen in HOME_BUTTON_SCREENS or (screen is Screen.UNKNOWN and home_icon(items, frame=self._frame)):
                    self.tap(self._wp(BTN_HOME, "right"), "关闭/返回")
                    self._sleep(1.5)
                elif screen is not Screen.UNKNOWN and self._common_step(screen, items):
                    self._sleep(self.settle_s)
                elif self._leave_unknown_screen(screen, items):
                    self._sleep(1.1)
                else:
                    self._sleep(1.0)
        finally:
            self._in_relogin = prev_relogin

    def _dismiss(self, screen: Screen, items: list[OcrItem]) -> bool:
        ok = reward_ok(items) or reward_close(items, frame=self._frame)
        if find(items, "前往帮助", self._wr(HELP_ROI, "right")):
            self._help_step(items)
        elif ok is not None:
            if hasattr(self, "_achv_taps") and self._achv_taps > 0:
                self._achv_after_reward = True
            self.tap(center(ok), ok.text.strip())
        elif screen in KNOWN_POPUPS or screen in RELOGIN_SCREENS:
            self._common_step(screen, items)
        else:
            return False
        self._sleep(1.0)
        return True

    def _help_step(self, items: list[OcrItem]) -> None:
        close = self._button(items, "关闭", self._wp(BTN_HELP_CLOSE, "center"), BOTTOM_ROI)
        if find(items, "下一步", BOTTOM_ROI, exact=True) and not self._lit((close[0] + HELP_LIT_DX, close[1])):
            self.tap(self._button(items, "下一步", self._wp(BTN_HELP_NEXT, "center"), BOTTOM_ROI), "说明·下一步")
        else:
            self.tap(close, "关闭说明")

    # ------------------------------------------------------------ 通用领取

    def _claim_tabs(self, title: str, tabs, label: str | None = None) -> None:
        label = label or title
        tab_roi: Rect = (30, 90, 360, 460) if self._is_wide() else TAB_ROI
        for tab, default in tabs:
            self.tap(self._button(self._items, tab, default, tab_roi), f"{label}·{tab}")
            self._sleep(1.0)
            _, items = self.look()
            if page_title(items) != title:
                continue
            self._claim(title, f"{label}·{tab}", max_rounds=4)

    def _claim(self, title: str, label: str | None = None, always_lit: bool = False, max_rounds: int = 1) -> bool:
        raw_default = CLAIM_BUTTONS.get(title, (790, 654))
        default = self._wp(raw_default, "right") if title in CLAIM_BUTTONS else raw_default
        return self._claim_button(title, "一键领取", default, label or title, always_lit, max_rounds=max_rounds)

    def _claim_button(
        self,
        title: str,
        text: str,
        default: tuple[int, int],
        label: str,
        always_lit: bool = False,
        lit_dx: int = CLAIM_LIT_DX,
        max_rounds: int = 1,
    ) -> bool:
        x, y = default
        s = CLAIM_SEARCH
        claimed_any = False
        for round_idx in range(max(1, max_rounds)):
            if round_idx > 0:
                if not callable(getattr(self, "look", None)):
                    break
                self._sleep(0.4)
                _, items_now = self.look()
                if page_title(items_now) != title:
                    break
            it = find(self._items, text, (x - s, y - s, 2 * s, 2 * s), exact=True) or find(self._items, text)
            point = center(it) if it is not None else (x, y)
            probe_pt = (point[0], point[1] - 22) if it is not None else (point[0] + lit_dx, point[1])
            if round_idx > 0:
                if it is None or not isinstance(self._frame, np.ndarray) or not self._lit(probe_pt):
                    break
            elif not always_lit and isinstance(self._frame, np.ndarray) and not self._lit(probe_pt):
                logger.info("%s：没有可领取的奖励", label)
                return False
            self.tap(point, text)
            popups = self._settle_claim(title)
            if popups is None:
                if not claimed_any:
                    logger.info("%s：没有可领取的奖励", label)
                break
            claimed_any = True
            if round_idx == 0:
                logger.info("%s：已领取%s", label, f"（{popups} 个弹窗）" if popups else "")
            else:
                logger.info(
                    "%s：新完成任务再次领取（第 %d 轮%s）",
                    label,
                    round_idx + 1,
                    f"，{popups} 个弹窗" if popups else "",
                )
            if popups == 0:
                break
        return claimed_any

    def _settle_claim(self, title: str, timeout_s: float = 45.0) -> int | None:
        deadline = time.monotonic() + timeout_s
        quiet_since = None
        popups = 0
        while time.monotonic() < deadline:
            self._sleep(0.8)
            screen, items = self.look()
            confirm = gift_confirm(items, frame=self._frame) if title == "礼物" else None
            if confirm is not None:
                self.tap(center(confirm), "OK（一键领取礼物）")
                self._sleep(1.0)
                quiet_since = None
                continue
            if self._dismiss(screen, items):
                popups += 1
                quiet_since = None
                continue
            if find(items, "没有可领取"):
                return None if not popups else popups
            if page_title(items) == title and not has_confirm(items):
                now = time.monotonic()
                if quiet_since is None:
                    quiet_since = now
                elif now - quiet_since >= CLAIM_QUIET_S:
                    return popups
                continue
            quiet_since = None
            if screen is Screen.HOME or screen in RELOGIN_SCREENS:
                return popups
            closer = find(items, "关闭", BOTTOM_ROI, exact=True) or find(items, "取消", BOTTOM_ROI, exact=True)
            if closer is not None:
                self.tap(center(closer), closer.text.strip())
                self._sleep(1.0)
                popups += 1
            elif has_confirm(items):
                raise self._fail("领取奖励后出现认不出的确认弹窗（安全中止，未点击）")
        raise self._fail(f"领取奖励后 {timeout_s:.0f}s 没有回到{title}页")

    def _claim_free_shop(self) -> int:
        bought = 0
        for _ in range(SHOP_FREE_MAX):
            _, items = self.look()
            if page_title(items) != "商店" or has_confirm(items):
                break
            buys = free_buys(items, frame=self._frame)
            if not buys:
                break
            gems_before = gem_balance(items, frame=self._frame)
            self.tap(buys[0], "购买（免费礼包）")
            self._settle_purchase()
            bought += 1
            _, items_after = self.look()
            gems_after = gem_balance(items_after, frame=self._frame)
            if gems_before is not None and gems_after is not None and gems_after < gems_before:
                raise self._fail(f"商店领取后红色钻石减少（{gems_before} → {gems_after}），立即中止")
        return bought

    def _settle_purchase(self, timeout_s: float = 15.0) -> None:
        start = time.monotonic()
        tapped_at = None
        confirmed_buy = False
        settled_reward = False
        quiet_since = None
        while time.monotonic() - start < timeout_s:
            self._sleep(0.8)
            screen, items = self.look()
            ok = purchase_ok(items, frame=self._frame) or reward_ok(items)
            if ok is not None:
                settled_reward = True
                quiet_since = None
                if tapped_at is None or time.monotonic() - tapped_at > PURCHASE_RETAP_S:
                    self.tap(center(ok), "OK（购买完成）")
                    tapped_at = time.monotonic()
                continue
            if self._dismiss(screen, items):
                settled_reward = True
                quiet_since = None
                tapped_at = time.monotonic()
                continue
            if page_title(items) == "商店" and not has_confirm(items):
                if settled_reward:
                    return
                if confirmed_buy:
                    now = time.monotonic()
                    quiet_since = quiet_since or now
                    if now - quiet_since >= 2.4:
                        return
                    continue
                if tapped_at is not None or time.monotonic() - start > 3.0:
                    return
                continue
            quiet_since = None
            free_buy = _free_pack_buy_button(items)
            if free_buy is not None and not confirmed_buy:
                logger.info("商店免费礼包：核对 0 钻石确认框，点击购买")
                self.tap(center(free_buy), "购买（免费礼包确认）")
                confirmed_buy = True
                tapped_at = time.monotonic()
                continue
            cancel = find(items, "取消", exact=True)
            if cancel is not None:
                self.tap(center(cancel), "取消")
                self._sleep(1.0)
                raise self._fail("商店点击后弹出未知确认框（已点取消，未购买）")
            if has_confirm(items):
                raise self._fail("商店点击后弹出未知确认框（未点击）")
        raise self._fail("商店免费礼包领取超时")
