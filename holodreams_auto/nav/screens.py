"""按 OCR 结果判断 hololive Dreams 当前画面（坐标均为 1280x720 设计尺寸）。"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
try:
    from enum import StrEnum
except ImportError:
    from enum import Enum

    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)
from statistics import median

import cv2
import numpy as np

from ..geometry import ASPECT_16_9, is_wide_aspect
from ..result_reader import OcrItem, _norm, classify_label, find_labels

Rect = tuple[float, float, float, float]  # x, y, w, h

DESIGN_W = 1280.0
DESIGN_H = 720.0
SONG_DIFF_BAR_ROI: Rect = (610, 580, 395, 115)


def frame_size(frame: np.ndarray | None, fallback: tuple[int, int] = (1280, 720)) -> tuple[int, int]:
    """返回画面像素尺寸 ``(w, h)``；若无有效帧则返回 ``fallback``。"""
    if isinstance(frame, np.ndarray) and frame.ndim >= 2 and frame.shape[0] > 0 and frame.shape[1] > 0:
        return int(frame.shape[1]), int(frame.shape[0])
    return int(fallback[0]), int(fallback[1])


def wide_x_scale(width: int, height: int) -> float:
    """宽屏拉伸设计坐标系中水平位移的缩放比 ``ref_w / w``；非宽屏恒为 ``1.0``。"""
    if not is_wide_aspect(width, height) or width <= 0:
        return 1.0
    return (float(height) * ASPECT_16_9) / float(width)


def wide_dx(dx16: float, width: int, height: int) -> float:
    """将 16:9 设计水平相对偏移 ``dx16`` 换算为当前拉伸设计水平偏移；非宽屏恒等返回。"""
    if not is_wide_aspect(width, height):
        return float(dx16)
    return float(dx16) * wide_x_scale(width, height)


def wide_x(x16: float, width: int, height: int, *, anchor: str = "center") -> float:
    """将 16:9 设计横坐标 ``x16``（0..1280）按 ``center`` / ``right`` / ``left`` 锚点换算为当前拉伸设计横坐标。

    非宽屏（``not is_wide_aspect(width, height)``）时恒等返回 ``float(x16)``。
    """
    if not is_wide_aspect(width, height) or width <= 0 or height <= 0:
        return float(x16)
    w = float(width)
    h = float(height)
    scale = h / DESIGN_H
    ref_w = h * ASPECT_16_9
    if anchor == "center":
        pad_x = (w - ref_w) * 0.5
        return (pad_x + float(x16) * scale) * (DESIGN_W / w)
    if anchor == "right":
        return (w - (DESIGN_W - float(x16)) * scale) * (DESIGN_W / w)
    if anchor == "left":
        return (float(x16) * scale) * (DESIGN_W / w)
    raise ValueError(f"未知宽屏锚点类型: {anchor!r}")


def wide_point(
    pt16: tuple[float, float],
    width: int,
    height: int,
    *,
    anchor: str = "center",
) -> tuple[int, int]:
    """将 16:9 设计点 ``(x16, y16)`` 按锚点换算为当前拉伸设计整数坐标；非宽屏精确保持原值。"""
    if not is_wide_aspect(width, height):
        return (round(pt16[0]), round(pt16[1]))
    return (round(wide_x(pt16[0], width, height, anchor=anchor)), round(pt16[1]))


def wide_roi(
    roi16: Rect,
    width: int,
    height: int,
    *,
    anchor: str = "center",
) -> Rect:
    """将 16:9 设计矩形 ``(x, y, w, h)`` 按锚点换算为当前拉伸设计矩形；非宽屏恒等返回。"""
    if not is_wide_aspect(width, height):
        return roi16
    x16, y16, w16, h16 = roi16
    x0 = wide_x(x16, width, height, anchor=anchor)
    w_s = float(w16) * wide_x_scale(width, height)
    return (x0, float(y16), w_s, float(h16))


def song_diff_bar_roi(width: int, height: int) -> Rect:
    """选曲页右下角难度栏 OCR 检索区域：16:9 恒等返回 ``SONG_DIFF_BAR_ROI``，宽屏右扩/右锚覆盖至 x>=1100。"""
    if not is_wide_aspect(width, height):
        return SONG_DIFF_BAR_ROI
    x0 = max(610.0, wide_x(SONG_DIFF_BAR_ROI[0], width, height, anchor="right") - 50.0)
    x1 = min(1110.0, max(1100.0, wide_x(SONG_DIFF_BAR_ROI[0] + SONG_DIFF_BAR_ROI[2], width, height, anchor="right") + 30.0))
    return (x0, float(SONG_DIFF_BAR_ROI[1]), max(1.0, x1 - x0), float(SONG_DIFF_BAR_ROI[3]))


def result_score_roi(width: int, height: int) -> Rect:
    """结算主成绩页兜底 SCORE ROI：16:9 恒等返回 ``RESULT_SCORE_ROI``，宽屏左沿居中映射并覆盖至右沿防截断。"""
    if not is_wide_aspect(width, height):
        return RESULT_SCORE_ROI
    x0 = wide_x(890.0, width, height, anchor="center")
    orig_x1 = float(RESULT_SCORE_ROI[0] + RESULT_SCORE_ROI[2])
    x1 = max(orig_x1, wide_x(orig_x1, width, height, anchor="right"))
    return (x0, float(RESULT_SCORE_ROI[1]), max(1.0, x1 - x0), float(RESULT_SCORE_ROI[3]))


def result_combo_roi(width: int, height: int) -> Rect:
    """结算主成绩页兜底 MAX COMBO ROI：16:9 恒等返回 ``RESULT_COMBO_ROI``，宽屏按居中锚映射。"""
    return wide_roi(RESULT_COMBO_ROI, width, height, anchor="center")


def detect_lb_slider_all_buttons(
    frame: np.ndarray | None,
    items: list[OcrItem] | None = None,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]] | None:
    """在充能设定/道具回体右侧抽屉中视觉定位同排 4 个青色圆按钮 ``(<<, -, +, >>)``。"""
    if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 3:
        return None
    fh, fw = frame.shape[:2]
    if fh < 60 or fw < 100:
        return None

    x0_d = max(620.0, wide_x(670.0, fw, fh, anchor="right") - 60.0)
    x1_d = 1275.0
    y0_d, y1_d = 340.0, 530.0
    if items:
        energy_roi: Rect = (x0_d - 40.0, 140.0, 1280.0 - (x0_d - 40.0), 300.0)
        energy_it = find(items, "演出能量", energy_roi)
        if energy_it is not None:
            y0_d = max(260.0, float(energy_it.y + energy_it.h) + 8.0)
            y1_d = min(540.0, y0_d + 220.0)

    px0 = max(0, min(fw - 1, round(x0_d * fw / DESIGN_W)))
    px1 = max(px0 + 1, min(fw, round(x1_d * fw / DESIGN_W)))
    py0 = max(0, min(fh - 1, round(y0_d * fh / DESIGN_H)))
    py1 = max(py0 + 1, min(fh, round(y1_d * fh / DESIGN_H)))
    sub = frame[py0:py1, px0:px1]
    if sub.size == 0:
        return None

    mask = ((sub[:, :, 0] > 190) & (sub[:, :, 1] > 140) & (sub[:, :, 2] < 100)).astype(np.uint8)
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 4:
        return None

    scale = fh / DESIGN_H
    area_scale = scale * scale
    cands: list[tuple[float, float, float]] = []
    for i in range(1, num_labels):
        bw = float(stats[i, cv2.CC_STAT_WIDTH])
        bh = float(stats[i, cv2.CC_STAT_HEIGHT])
        area = float(stats[i, cv2.CC_STAT_AREA])
        if bw <= 0.0 or bh <= 0.0:
            continue
        bw_720 = bw / scale
        bh_720 = bh / scale
        area_720 = area / area_scale
        if not (20.0 <= bw_720 <= 85.0 and 20.0 <= bh_720 <= 85.0):
            continue
        if min(bw, bh) / max(bw, bh) < 0.65:
            continue
        if not (280.0 <= area_720 <= 5200.0):
            continue
        cx_d = (px0 + float(centroids[i, 0])) * (DESIGN_W / fw)
        cy_d = (py0 + float(centroids[i, 1])) * (DESIGN_H / fh)
        cands.append((cx_d, cy_d, area_720))

    if len(cands) < 4:
        return None

    # 按 y 分行聚簇，找出同排 4 个圆按钮
    cands.sort(key=lambda c: c[1])
    rows: list[list[tuple[float, float, float]]] = []
    for c in cands:
        placed = False
        for grp in rows:
            avg_y = sum(g[1] for g in grp) / len(grp)
            if abs(c[1] - avg_y) <= 18.0:
                grp.append(c)
                placed = True
                break
        if not placed:
            rows.append([c])

    sx = wide_x_scale(fw, fh)
    for grp in rows:
        if len(grp) < 4:
            continue
        picked = sorted(grp, key=lambda g: g[2], reverse=True)[:4] if len(grp) > 4 else list(grp)
        picked.sort(key=lambda g: g[0])
        if (picked[3][0] - picked[0][0]) < 150.0 * sx:
            continue
        if any((picked[k + 1][0] - picked[k][0]) < 15.0 * sx for k in range(3)):
            continue
        return (
            (round(picked[0][0]), round(picked[0][1])),
            (round(picked[1][0]), round(picked[1][1])),
            (round(picked[2][0]), round(picked[2][1])),
            (round(picked[3][0]), round(picked[3][1])),
        )
    return None


def detect_lb_slider_buttons(
    frame: np.ndarray | None,
    items: list[OcrItem] | None = None,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """在充能设定右侧抽屉中视觉定位「演出能量」下方同排 4 个青色圆按钮，返回 ``(btn_min(<<), btn_plus(+))``。

    仅当清晰检出同排 4 个符合颜色（``B>190, G>140, R<100``）与圆形连通域面积条件的按钮时返回，
    否则返回 ``None`` 交由调用方回退到锚点坐标；绝不触碰抽屉顶部钻石区或底部恢复/决定按钮。
    """
    all_btns = detect_lb_slider_all_buttons(frame, items)
    if all_btns is None:
        return None
    return all_btns[0], all_btns[2]


def detect_multi_lb_flame_button(frame: np.ndarray | None) -> tuple[int, int] | None:
    """在共同演出难度页底栏（y∈[615..695], x∈[280..920]）视觉定位橙红火焰圆形充能按钮，返回 1280×720 归一化中心 ``(fx, fy)``。"""
    if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 3:
        return None
    fh, fw = frame.shape[:2]
    if fh < 60 or fw < 100:
        return None
    px0 = max(0, min(fw - 1, round(280.0 * fw / DESIGN_W)))
    px1 = max(px0 + 1, min(fw, round(920.0 * fw / DESIGN_W)))
    py0 = max(0, min(fh - 1, round(615.0 * fh / DESIGN_H)))
    py1 = max(py0 + 1, min(fh, round(695.0 * fh / DESIGN_H)))
    sub = frame[py0:py1, px0:px1]
    if sub.size == 0:
        return None
    b = sub[:, :, 0]
    g = sub[:, :, 1]
    r = sub[:, :, 2]
    mask = ((r >= 200) & (g >= 65) & (g <= 175) & (b <= 85)).astype(np.uint8)
    if int(mask.sum()) < 40:
        return None
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return None
    scale = fh / DESIGN_H
    area_scale = scale * scale
    best: tuple[float, int, int] | None = None
    for i in range(1, num_labels):
        bw = float(stats[i, cv2.CC_STAT_WIDTH])
        bh = float(stats[i, cv2.CC_STAT_HEIGHT])
        area = float(stats[i, cv2.CC_STAT_AREA])
        if bw <= 0.0 or bh <= 0.0:
            continue
        bw_720 = bw / scale
        bh_720 = bh / scale
        area_720 = area / area_scale
        if not (16.0 <= bw_720 <= 90.0 and 16.0 <= bh_720 <= 90.0):
            continue
        if min(bw, bh) / max(bw, bh) < 0.60:
            continue
        if not (180.0 <= area_720 <= 5600.0):
            continue
        cx_d = (px0 + float(centroids[i, 0])) * (DESIGN_W / fw)
        cy_d = (py0 + float(centroids[i, 1])) * (DESIGN_H / fh)
        if best is None or area_720 > best[0]:
            best = (area_720, round(cx_d), round(cy_d))
    return (best[1], best[2]) if best is not None else None


class Screen(StrEnum):
    UNKNOWN = "未知"
    HOME = "主界面"
    PARK = "乐园"
    MAP = "地图"
    LIVE_TOP = "演出首页"
    MULTI_TOP = "共同演出"
    MULTI_MATCHING = "共同演出匹配中"
    MULTI_SONG_SELECT = "共同演出选曲"
    MULTI_DIFFICULTY = "共同演出选择难度"
    MULTI_LEADER_SELECT = "共同演出切换领队"
    MULTI_CONTINUE = "共同演出继续确认"
    SONG_SELECT = "乐曲选择"
    UNIT_CONFIRM = "编队确认"
    LIVE_OPTIONS = "演出前选项设置"
    LB_SETTING = "充能设定"
    LB_RECOVER = "恢复演出能量"
    LB_RECOVER_CONFIRM = "恢复演出能量确认"
    LB_RECOVERED = "演出能量已恢复"
    SETTINGS = "设置"
    PAUSE = "暂停"
    ABORT_CONFIRM = "终止确认"
    RETRY_CONFIRM = "重试确认"
    LIVE_END = "LIVE CLEAR"
    ACHIEVEMENT = "达成奖励列表"
    RESULT = "结算"
    RESULT_REWARD = "结算-奖励"
    RESULT_EXP = "结算-羁绊"
    RESULT_EXP_NEXT = "结算-羁绊（下一步）"
    RESULT_OTHER = "结算-过渡"
    RANK_UP = "玩家等级提升"
    GRADE_UP = "评级提升"
    BOND_UP = "羁绊/等级提升"
    POPUP = "弹窗"
    UNLOCK = "解锁提示"
    NEW_SONG = "追加乐曲"
    DATE_CHANGE = "日期变更"
    TITLE = "标题画面"
    LOGIN_BONUS = "登录奖励"
    REWARD = "获得奖励"
    OK_POPUP = "只有 OK 的弹窗"
    SKIPPABLE = "可跳过的演出"
    HOME_TALK = "主界面角色对话"
    NOTIFY_PERMISSION = "通知权限"
    CONNECT_ERROR = "连接失败"
    MAINTENANCE = "维护中"
    DATA_DOWNLOAD = "数据下载"
    DOWNLOAD_NOTICE = "数据下载提示"
    UPDATE_REQUIRED = "需要更新游戏"


RELOGIN_SCREENS = frozenset(
    (Screen.DATE_CHANGE, Screen.TITLE, Screen.LOGIN_BONUS, Screen.CONNECT_ERROR, Screen.DATA_DOWNLOAD)
)

# 画面左上角标题（英文双行标题如 Live Together 中心 y 约 68~82，略放宽高度）
TITLE_ROI: Rect = (65, 6, 400, 84)
_TITLES = {
    "编队确认": Screen.UNIT_CONFIRM,
    "乐曲选择": Screen.SONG_SELECT,
    "演出首页": Screen.LIVE_TOP,
    "LivePortal": Screen.LIVE_TOP,
    "开始演出吧": Screen.LIVE_TOP,
    "共同演出": Screen.MULTI_TOP,
    "设置": Screen.SETTINGS,
    "乐园": Screen.PARK,
}

TOP_BAR_ROI: Rect = (400, 0, 880, 65)
SONG_OK_ROI: Rect = (1020, 620, 240, 70)

_DIALOGS = {
    "服务器正在维护": Screen.MAINTENANCE,
    "需要进行版本更新": Screen.UPDATE_REQUIRED,
    "检测到新版本": Screen.UPDATE_REQUIRED,
    "下载追加的游戏数据": Screen.DATA_DOWNLOAD,
    "开始下载新增数据": Screen.DATA_DOWNLOAD,
    "下载新增数据": Screen.DATA_DOWNLOAD,
    "推荐您使用WiFi下载": Screen.DATA_DOWNLOAD,
    "发送通知": Screen.NOTIFY_PERMISSION,
    "发生网络连接错误": Screen.CONNECT_ERROR,
    "获取数据失败": Screen.CONNECT_ERROR,
    "请稍后再试": Screen.CONNECT_ERROR,
    "ERR-G": Screen.CONNECT_ERROR,
    "下载数据可能需要一些时间": Screen.DOWNLOAD_NOTICE,
    "可能需要一些时间": Screen.DOWNLOAD_NOTICE,
    "良好的网络环境": Screen.DOWNLOAD_NOTICE,
    "网络环境中进行": Screen.DOWNLOAD_NOTICE,
    "ダウンロードには時間がかかる": Screen.DOWNLOAD_NOTICE,
    "通信環境の良好な": Screen.DOWNLOAD_NOTICE,
    "通信環境の良い": Screen.DOWNLOAD_NOTICE,
    "良好な通信環境": Screen.DOWNLOAD_NOTICE,
    "downloadmaytakesometime": Screen.DOWNLOAD_NOTICE,
    "goodnetworkenvironment": Screen.DOWNLOAD_NOTICE,
    "stablenetwork": Screen.DOWNLOAD_NOTICE,
    "日期已变更": Screen.DATE_CHANGE,
    "日期变更": Screen.DATE_CHANGE,
    "日付が変更": Screen.DATE_CHANGE,
    "datehaschanged": Screen.DATE_CHANGE,
    "datechanged": Screen.DATE_CHANGE,
    "数据已更新": Screen.DATE_CHANGE,
    "游戏数据已更新": Screen.DATE_CHANGE,
    "数据更新": Screen.DATE_CHANGE,
    "有新的数据": Screen.DATE_CHANGE,
    "已有新数据": Screen.DATE_CHANGE,
    "新数据": Screen.DATE_CHANGE,
    "前往标题画面": Screen.DATE_CHANGE,
    "返回标题画面": Screen.DATE_CHANGE,
    "回到标题画面": Screen.DATE_CHANGE,
    "データが更新": Screen.DATE_CHANGE,
    "新しいデータ": Screen.DATE_CHANGE,
    "タイトルに戻": Screen.DATE_CHANGE,
    "タイトルへ戻": Screen.DATE_CHANGE,
    "datahasbeenupdated": Screen.DATE_CHANGE,
    "dataupdated": Screen.DATE_CHANGE,
    "newdata": Screen.DATE_CHANGE,
    "演出前选项设置": Screen.LIVE_OPTIONS,
    "达成奖励列表": Screen.ACHIEVEMENT,
    "确定要恢复吗": Screen.LB_RECOVER_CONFIRM,
    "已恢复L": Screen.LB_RECOVERED,
    "恢复L": Screen.LB_RECOVER,
    "充能设定": Screen.LB_SETTING,
    "消耗设置": Screen.LB_SETTING,
    "要终止演出": Screen.ABORT_CONFIRM,
    "要放弃演出": Screen.ABORT_CONFIRM,
    "要放弃并结束演出": Screen.ABORT_CONFIRM,
    "要重试并从头开始": Screen.RETRY_CONFIRM,
    "是否从头开始演出": Screen.RETRY_CONFIRM,
    "演出已暂停": Screen.PAUSE,
    "生命值已耗尽": Screen.PAUSE,
    "NoLife": Screen.PAUSE,
}

_LOADING_DIALOGS = frozenset(
    (
        Screen.MAINTENANCE,
        Screen.UPDATE_REQUIRED,
        Screen.DATA_DOWNLOAD,
        Screen.DOWNLOAD_NOTICE,
        Screen.NOTIFY_PERMISSION,
        Screen.CONNECT_ERROR,
        Screen.DATE_CHANGE,
    )
)

_LIVE_END = re.compile(r"^L.?VE")
LIVE_END_ROI: Rect = (250, 60, 780, 170)
RANK_UP_ROI: Rect = (440, 220, 400, 120)
BOND_UP_ROI: Rect = (440, 90, 400, 100)
OK_POPUP_ROI: Rect = (340, 450, 600, 250)
OK_POPUP_WIDE_ROI: Rect = (300, 450, 960, 265)
# 绝对禁止在未识别弹窗点击 OK 的危险词（含付费、红色/蓝色钻石、扭蛋、每日1次限定等）
OK_POPUP_BLOCK = ("取消", "确定", "决定", "购买", "钻石", "恢复", "使用", "扭蛋", "下载", "付费", "每日1次限定")
CLOSE_ROI: Rect = (480, 600, 320, 90)
MODAL_CLOSE_ROI: Rect = (340, 450, 600, 260)
ACHIEVEMENT_TITLE_ROI: Rect = (440, 60, 400, 110)
BOTTOM_LEFT_ROI: Rect = (340, 600, 300, 90)
UNLOCK_TITLES = ("乐曲解锁", "故事解锁", "主页解锁")
UNLOCK_TITLE_ROI: Rect = (280, 30, 720, 190)
UNLOCK_CLOSE_ROI: Rect = (340, 470, 600, 230)
NEW_SONG_ROI: Rect = (200, 15, 880, 340)
DISCONNECT_TEXTS = ("连接终止", "连接中断", "房间已解散", "通信终止")
REWARD_ROI: Rect = (400, 10, 480, 195)
NEXT_ROI: Rect = (960, 620, 290, 70)

# 主界面右上角与底部入口文字（真实游戏位于右上角 680..1200, y=20..105；兼顾测试底部 ROI）
HOME_ENTRIES = ("活动", "游戏", "演出", "任务", "成就", "扭蛋", "商店", "编队", "成员", "乐园")
HOME_ENTRIES_ROI: Rect = (680, 20, 520, 95)
HOME_ENTRIES_BOTTOM_ROI: Rect = (300, 600, 960, 110)

TITLE_LOGO_ROI: Rect = (980, 30, 260, 70)
TAP_TO_START_ROI: Rect = (440, 520, 680, 120)
TITLE_START_ROI: Rect = (320, 480, 640, 200)
_TITLE_START_TOKENS: tuple[str, ...] = (
    "TAPTOSTART",
    "TOUCHTOSTART",
    "CLICKTOSTART",
    "PRESSTOSTART",
    "点击开始",
    "点击画面",
    "画面をクリック",
    "タップしてスタート",
)
SKIP_ROI: Rect = (1120, 15, 140, 50)
SKIP_CORNER_ROI: Rect = (1040, 0, 240, 145)
SKIP_TEXTS = ("跳过", "SKIP")

HOME_TALK_NAME_ROI: Rect = (260, 470, 200, 65)
HOME_TALK_NAME_MAX = 10
HOME_TALK_LINE_ROI: Rect = (320, 520, 640, 140)
HOME_TALK_LINE_LEFT = (320, 410)
HOME_TALK_TOP = 465
LOADING_TEXTS = ("LOADING", "NOWLOADING", "下载", "加载中", "数据加载中", "WAITING", "%")

# 编队确认页曲名、难度、AUTO 开关（兼容实机顶部标题行与旧布局底部区域；右界 705 覆盖长曲名且避开 x>=880 的 Rank/体力）
SONG_TITLE_ROI: Rect = (45, 22, 660, 32)
LEGACY_SONG_TITLE_ROI: Rect = (80, 575, 450, 50)
DIFFICULTY_ROI: Rect = (45, 22, 660, 32)
LEGACY_DIFFICULTY_ROI: Rect = (80, 640, 180, 45)
LEVEL_ROI: Rect = (215, 22, 110, 32)
AUTO_TOGGLE_ROI: Rect = (420, 630, 160, 55)
DIFFICULTIES = ("easy", "normal", "hard", "expert")

# hololive Dreams 最大单局消耗 10 点 Live Boost
LB_MAX_COST = 10
LB_ROW_STEP = 56
LB_ROW_X = (415, 460)
LB_ROWS_Y = (110, 306)
LB_RADIO_DX = -123
LB_ALL_CHECK = (317, 439)
LB_LIST_DRAG = ((640, 150), (640, 290))
LB_HELD_ROI: Rect = (540, 535, 220, 50)
LB_ALL_LEFT_ROI: Rect = (300, 380, 160, 40)
LB_BAR_ROI: Rect = (1000, 25, 175, 48)
LB_TIMER_ROI: Rect = (1010, 5, 140, 38)

LB_TAB_ITEMS = (833, 128)
LB_TABS_ROI: Rect = (740, 95, 420, 65)
LB_TAB_OTHERS = ((72, 217), (72, 285))
LB_PLUS_X = 910
LB_DRINK_NAME = re.compile(r"(小型|미니)?(L[A-Z]{1,3}BOOST饮料|부스트'?드링크)")
LB_DRINK_NAME_X = 600
LB_DRINK_COUNT_X = (720, 860)
LB_ITEM_COUNT_ROI: Rect = (740, 310, 180, 58)
LB_PREVIEW_ROI: Rect = (600, 540, 520, 70)
LB_PREVIEW_ARROW_X = 770


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _digits(text: str) -> str:
    return re.sub(r"[|Il!iT\]\[]", "1", _compact(text)).replace("O", "0").replace("o", "0")


def in_roi(item: OcrItem, roi: Rect) -> bool:
    x, y, w, h = roi
    cx, cy = item.x + item.w / 2, item.cy
    return x <= cx <= x + w and y <= cy <= y + h


def find(items: list[OcrItem], text: str, roi: Rect | None = None, exact: bool = False) -> OcrItem | None:
    for it in items:
        t = _compact(it.text)
        if (t == text if exact else text in t) and (roi is None or in_roi(it, roi)):
            return it
    return None


def center(item: OcrItem) -> tuple[int, int]:
    return round(item.x + item.w / 2), round(item.cy)


def skip_button(items: list[OcrItem], roi: Rect = SKIP_CORNER_ROI) -> OcrItem | None:
    return next((it for text in SKIP_TEXTS if (it := find(items, text, roi))), None)


def next_button(items: list[OcrItem]) -> OcrItem | None:
    return (
        find(items, "下一步", NEXT_ROI, exact=True)
        or find(items, "继续", NEXT_ROI, exact=True)
        or find(items, "下一步", NEXT_ROI)
        or find(items, "继续", NEXT_ROI)
    )


def _is_multi_waiting_room(items: list[OcrItem]) -> bool:
    """判断是否为共同演出「多人等候室 / 等待房主」（空位卡片显示 'Waiting.'，不应被误判为 Loading 或 UNKNOWN）。"""
    # 严格排除共同演出首页 MULTI_TOP（首页右侧栏也有「邀请」图标且左上角标题为「共同演出」）
    if any(
        find(items, k) is not None
        for k in ("创建房间", "加入房间", "私密模式", "与得分接近的玩家", "与其他玩家")
    ) or (find(items, "FREE") is not None and find(items, "GRADE") is not None):
        return False
    if any(find(items, k) is not None for k in ("多人等候室", "等候室", "等待房主", "请等待房主", "房主准备", "等待房间")):
        return True
    if find(items, "邀请", (360, 540, 560, 160)) is not None and any(
        find(items, k) is not None for k in ("解锁", "锁定", "开始", "准备")
    ):
        return True
    return any("WAITING" in _compact(it.text).upper() for it in items) and any(
        find(items, k) is not None for k in ("邀请", "解锁", "锁定", "共同演出", "匹配中", "房主")
    )


def loading(items: list[OcrItem]) -> bool:
    if _is_multi_waiting_room(items):
        return any(text in _compact(it.text).upper() for it in items for text in ("LOADING", "NOWLOADING", "下载", "加载中", "数据加载中"))
    return any(text in _compact(it.text).upper() for it in items for text in LOADING_TEXTS)


def _has_title_start(items: list[OcrItem]) -> bool:
    for it in items:
        if not (in_roi(it, TAP_TO_START_ROI) or in_roi(it, TITLE_START_ROI)):
            continue
        up = _compact(it.text).upper()
        if any(tok in up for tok in _TITLE_START_TOKENS):
            return True
    return False


def looks_like_date_change_banner(frame: np.ndarray | None) -> bool:
    """纯 OpenCV 低开销（<0.2ms）视觉快筛：检测凌晨 4 点「日期已变更。」中央青色横幅 + 右下角 OK 按钮。

    采用比例坐标，原生兼容任意 16:9 分辨率，供高速视觉挂机（猜高低 / 40fps 自动钓鱼）节流抽检。
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
        return False
    h, w = frame.shape[:2]
    if h < 120 or w < 160:
        return False
    step = max(1, min(h, w) // 180)
    small = frame[::step, ::step]
    sh, sw = small.shape[:2]
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    cyan = (hsv[:, :, 0] >= 84) & (hsv[:, :, 0] <= 104) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 180)

    # 1. 顶部遮罩区应整体偏暗/非青色（防纯青/纯蓝过场屏误报）
    top_slice = cyan[int(sh * 0.05) : int(sh * 0.25), :]
    if top_slice.size == 0 or float(top_slice.mean()) >= 0.25:
        return False

    # 2. 中屏青色横幅区 y∈[0.40, 0.65], x∈[0.08, 0.92]（避开正中白字框 y∈[0.48, 0.57], x∈[0.36, 0.64]）
    my0, my1 = int(sh * 0.40), int(sh * 0.65)
    mx0, mx1 = int(sw * 0.08), int(sw * 0.92)
    mid = cyan[my0:my1, mx0:mx1]
    if mid.size == 0:
        return False
    valid_mid = np.ones(mid.shape, dtype=bool)
    ty0, ty1 = max(0, int(sh * 0.48) - my0), min(mid.shape[0], int(sh * 0.57) - my0)
    tx0, tx1 = max(0, int(sw * 0.36) - mx0), min(mid.shape[1], int(sw * 0.64) - mx0)
    if ty1 > ty0 and tx1 > tx0:
        valid_mid[ty0:ty1, tx0:tx1] = False
    if float(mid[valid_mid].mean()) < 0.72:
        return False

    # 3. 右下角青色 OK 按钮区 y∈[0.88, 0.96], x∈[0.79, 0.94]
    ok_slice = cyan[int(sh * 0.88) : int(sh * 0.96), int(sw * 0.79) : int(sw * 0.94)]
    if ok_slice.size == 0:
        return False
    return float(ok_slice.mean()) >= 0.35


_CYAN_BANNER_OK_ROI: Rect = (900, 580, 380, 140)
_CYAN_BANNER_BLOCK: tuple[str, ...] = (
    *OK_POPUP_BLOCK,
    "算了",
    "消耗",
    "代币",
    "商店",
    "维护",
    "版本更新",
    "新版本",
    "商店更新",
    # 业务拒绝 / 上限 / 余额 / 玩法状态提示（绝不劫持为跨日/热更新系统通知）
    "无法",
    "不能",
    "不足",
    "不够",
    "上限",
    "已满",
    "抽卡",
    "抽选",
    "次数",
    "今天",
    "今日",
    "结束",
    "游戏币",
    "硬币",
    "房间",
    "冷却",
    "cannot",
    "limit",
    "nomore",
    "insufficient",
    "足りません",
    "終了",
)
_CYAN_BANNER_SYSTEM_HINTS: tuple[str, ...] = (
    # 中文
    "日期",
    "更新",
    "数据",
    "资料",
    "资源",
    "标题",
    "重启",
    "重登",
    "登录",
    "刷新",
    "变更",
    "版本",
    # 日文（"更新" 与中文共享）
    "日付",
    "データ",
    "タイトル",
    "再起動",
    "ログイン",
    # 英文
    "date",
    "update",
    "data",
    "title",
    "restart",
    "relogin",
    "reload",
    "refresh",
)


def is_safe_cyan_banner_ok(frame: np.ndarray | None, items: list[OcrItem]) -> bool:
    """安全兜底判定：识别未知译文的同款系统青色波浪单 OK 横幅（严守 0 钻石、业务弹窗免劫持与正向系统语义门控）。"""
    if not looks_like_date_change_banner(frame):
        return False
    if classify(items) is not Screen.UNKNOWN:
        return False
    ok_item = find(items, "OK", _CYAN_BANNER_OK_ROI)
    if ok_item is None:
        return False
    full_txt = "".join(_compact(it.text) for it in items).lower()
    if any(bad.lower() in full_txt for bad in _CYAN_BANNER_BLOCK):
        return False
    body_txt = "".join(_compact(it.text) for it in items if it is not ok_item).lower()
    if not any(hint in body_txt for hint in _CYAN_BANNER_SYSTEM_HINTS):
        return False
    return True


def classify(items: list[OcrItem], frame: np.ndarray | None = None) -> Screen:
    is_waiting_room = _is_multi_waiting_room(items)
    loading_keys = ("LOADING", "数据加载中") if is_waiting_room else ("LOADING", "数据加载中", "WAITING.")
    now_loading = any(
        k in _compact(it.text).upper() for it in items for k in loading_keys
    )
    for text, screen in _DIALOGS.items():
        if now_loading and screen not in _LOADING_DIALOGS:
            continue
        roi = TITLE_ROI if screen is Screen.LB_RECOVER else None
        if find(items, text, roi):
            return screen
        if text.isascii() and any(
            text.lower() in _compact(it.text).lower() and (roi is None or in_roi(it, roi))
            for it in items
        ):
            return screen
    if now_loading:
        return Screen.UNKNOWN

    if (find(items, "用道具") and (find(items, "用钻石") or find(items, "转换"))) or (
        find(items, "道具", (740, 95, 520, 65), exact=True) and find(items, "观看广告", (740, 95, 520, 65), exact=True)
    ):
        return Screen.LB_RECOVER
    if (find(items, "默认组合") or find(items, "音符速度") or find(items, "特效设置")) and find(items, "取消"):
        return Screen.LIVE_OPTIONS

    for it in items:
        if it.h >= 45 and in_roi(it, LIVE_END_ROI) and _LIVE_END.match(_norm(it.text)):
            return Screen.LIVE_END

    if (
        find(items, "达成奖励", ACHIEVEMENT_TITLE_ROI)
        and any(find(items, k) for k in ("游玩次数", "最大连击", "全连", "最高得分"))
        and not find(items, "决定")
    ):
        return Screen.ACHIEVEMENT
    if find(items, "ANKUP", RANK_UP_ROI) or find(items, "玩家等级", RANK_UP_ROI):
        return Screen.RANK_UP
    modal_close = find(items, "关闭", MODAL_CLOSE_ROI, exact=True)
    modal_ok = find(items, "OK", MODAL_CLOSE_ROI, exact=True)
    safe_modal = (
        not any(find(items, bad, exact=True) for bad in ("取消", "确定", "购买", "决定"))
        and next_button(items) is None
    )
    if safe_modal and find(items, "GET", REWARD_ROI) and (modal_close or modal_ok):
        return Screen.REWARD
    if find(items, "关闭", CLOSE_ROI, exact=True):
        return Screen.POPUP
    if find(items, "关闭", UNLOCK_CLOSE_ROI, exact=True) and any(
        find(items, title, UNLOCK_TITLE_ROI) for title in UNLOCK_TITLES
    ):
        return Screen.UNLOCK
    if any(find(items, kw, NEW_SONG_ROI) is not None for kw in ("追加乐曲", "乐曲追加", "新曲追加", "新乐曲", "已追加乐曲")) or (
        (it := find(items, "追加", NEW_SONG_ROI)) and "乐曲" in it.text
    ):
        return Screen.NEW_SONG
    if any(find(items, kw) is not None for kw in DISCONNECT_TEXTS) and not any(
        find(items, text) for text in OK_POPUP_BLOCK
    ):
        return Screen.OK_POPUP
    if safe_modal and (modal_ok or modal_close):
        if find(items, "奖励", REWARD_ROI):
            return Screen.REWARD
        if modal_ok and find(items, "GRADE", REWARD_ROI):
            return Screen.GRADE_UP
        if modal_ok and find(items, "ANKUP", BOND_UP_ROI):
            return Screen.BOND_UP
    if find(items, "CRIWARE", TITLE_LOGO_ROI) or _has_title_start(items):
        return Screen.TITLE
    if (
        find(items, "SKIP", SKIP_ROI, exact=True)
        or (find(items, "LOGIN") and find(items, "BONUS"))
        or (find(items, "点击继续") and not any(find(items, bad) for bad in OK_POPUP_BLOCK))
    ):
        return Screen.LOGIN_BONUS
    if (
        find(items, "结算", TITLE_ROI)
        or find(items, "游戏结果", TITLE_ROI)
        or find(items, "MULTISCORE", TITLE_ROI)
        or find(items, "MULTISCORE")
        or find(items, "获得的活动奖励")
        or any(_compact(it.text).lower() in ("result", "multiscore") and in_roi(it, TITLE_ROI) for it in items)
        or (
            next_button(items) is not None
            and any(
                find(items, k) is not None
                for k in (
                    "成员成绩",
                    "成员EXP",
                    "分数奖励",
                    "活动Pt",
                    "活动徽章",
                    "获得EXP",
                    "乐曲长度加成",
                    "课程Pt",
                    "梦幻Rank",
                )
            )
        )
    ):
        if find(items, "再次演出"):
            return Screen.RESULT_EXP
        if any(classify_label(it.text) in ("perfect", "auto") for it in items):
            return Screen.RESULT
        if (
            find(items, "分数奖励")
            or find(items, "获得的活动奖励")
            or find(items, "活动Pt")
            or find(items, "活动徽章")
            or find(items, "玩家等级")
            or find(items, "课程Pt")
            or find(items, "梦幻Rank")
        ):
            return Screen.RESULT_REWARD
        if (
            find(items, "成员EXP")
            or find(items, "获得EXP")
            or find(items, "乐曲长度加成")
            or (next_button(items) and (find(items, "详情") or find(items, "绊EXP")))
        ):
            return Screen.RESULT_EXP_NEXT
        return Screen.RESULT_OTHER
    if find(items, "要继续玩吗") and any(
        find(items, k) is not None for k in ("玩同一个游戏", "再次演出", "继续", "结束", "退出", "终止")
    ):
        return Screen.MULTI_CONTINUE
    if (
        is_waiting_room
        or any(find(items, k) for k in ("正在寻找", "寻找成员", "正在匹配", "匹配中", "多人房间准备中", "有成员加入后", "等待房主", "等待其他玩家"))
    ):
        return Screen.MULTI_MATCHING
    if (
        find(items, "将自动应用所选领队的首个队伍") is not None
        or (find(items, "所选领队") is not None and find(items, "小队总分") is not None)
        or (
            find(items, "评定范围") is not None
            and find(items, "小队总分") is not None
            and (find(items, "决定") is not None or find(items, "取消") is not None)
        )
    ):
        return Screen.MULTI_LEADER_SELECT
    has_home_hud = sum(find(items, text, HOME_ENTRIES_ROI) is not None for text in HOME_ENTRIES) >= 2
    for text, screen in _TITLES.items():
        if find(items, text, TITLE_ROI):
            if screen is Screen.PARK and has_home_hud:
                return Screen.HOME
            if screen is Screen.MULTI_TOP and (
                find(items, "还剩") is not None
                or find(items, "选择中") is not None
                or find(items, "正在选择") is not None
                or find(items, "SELECTED") is not None
            ):
                continue
            return screen
    # 实机「演出首页 / 共同演出 / 乐曲选择 / 编队确认」特征识别
    if (find(items, "SOLO") and find(items, "MULTI")) or find(items, "个人演出"):
        return Screen.LIVE_TOP
    if (
        (find(items, "与得分接近的玩家") and (find(items, "GRADE") or find(items, "私密模式")))
        or (find(items, "GRADE") and (find(items, "PRIVATE") or find(items, "创建房间") or find(items, "加入房间")))
        or (
            find(items, "共同演出", (60, 0, 420, 125))
            and find(items, "还剩") is None
            and find(items, "选择中") is None
            and find(items, "正在选择") is None
            and find(items, "SELECTED") is None
        )
    ):
        return Screen.MULTI_TOP
    is_solo_unit = (
        find(items, "推荐编队") is not None
        or find(items, "小队总分") is not None
        or (
            find(items, "服装技能") is not None
            and any(find(items, k) is not None for k in ("决定", "确定", "AUTO", "LIVESTART"))
        )
    )
    if (
        find(items, "正在选择难度")
        or find(items, "不可AUTO")
        or (find(items, "SELECTEDMUSIC") and (find(items, "决定") or find(items, "确定")))
        or (
            not is_solo_unit
            and find(items, "还剩")
            and find(items, "AUTO")
            and (find(items, "决定") or find(items, "确定"))
            and (find(items, "EASY") or find(items, "NORMAL") or find(items, "HARD") or find(items, "EXPERT"))
        )
    ):
        return Screen.MULTI_DIFFICULTY
    fw_cls, fh_cls = frame_size(frame)
    multi_pickup_roi = multi_pickup_btn_roi(fw_cls, fh_cls)
    multi_sysgen_roi = multi_system_gen_roi(fw_cls, fh_cls)
    multi_ok_roi = multi_song_ok_roi(fw_cls, fh_cls)
    has_selected_banner = any("SELECTED" in _compact(it.text).upper() for it in items)
    if (
        not has_selected_banner
        and find(items, "正在选择难度") is None
        and (
            find_multi_pickup(items, multi_pickup_roi) is not None
            or find(items, "系统生成", multi_sysgen_roi) is not None
        )
        and (
            find(items, "决定", multi_ok_roi) is not None
            or find(items, "确定", multi_ok_roi) is not None
            or find(items, "还剩") is not None
        )
    ):
        return Screen.MULTI_SONG_SELECT
    if (
        find(items, "EASY")
        and find(items, "NORMAL")
        and find(items, "HARD")
        and (find(items, "决定") or find(items, "确定"))
    ) or (
        find(items, "评定值") and find(items, "随机") and find(items, "搜索")
    ):
        return Screen.SONG_SELECT
    if (
        (find(items, "LIVESTART") and (find(items, "消耗LB") or find(items, "AUTO")))
        or is_solo_unit
        or (find(items, "AUTO") and find(items, "决定") and not (find(items, "EASY") and find(items, "NORMAL")))
    ):
        return Screen.UNIT_CONFIRM
    if find(items, "MAP", (60, 0, 180, 65), exact=True) or (
        find(items, "大厅") is not None and find(items, "游玩区域") is not None
    ):
        return Screen.MAP
    in_event_page = (
        find(items, "兑换所") is not None
        or find(items, "交换所") is not None
        or find(items, "活动加成") is not None
        or find(items, "Event", TITLE_ROI) is not None
        or find(items, "活动", TITLE_ROI) is not None
    )
    if has_home_hud or (
        not in_event_page and sum(find(items, text, HOME_ENTRIES_BOTTOM_ROI) is not None for text in HOME_ENTRIES) >= 2
    ):
        return Screen.HOME
    if (
        not any(find(items, bad, exact=True) for bad in ("取消", "确定", "购买", "决定"))
        and not find(items, "一键领取")
        and next_button(items) is None
        and any(find(items, t, REWARD_ROI) for t in ("GET", "获得奖励", "获取奖励", "获取的奖励", "领取奖励"))
    ):
        return Screen.REWARD
    if skip_button(items):
        return Screen.SKIPPABLE
    if find(items, "OK", OK_POPUP_ROI, exact=True) and not any(find(items, text) for text in OK_POPUP_BLOCK):
        return Screen.OK_POPUP
    if home_talk(items):
        return Screen.HOME_TALK
    return Screen.UNKNOWN


def home_talk(items: list[OcrItem]) -> bool:
    if any(it.cy < HOME_TALK_TOP for it in items):
        return False
    name = any(in_roi(it, HOME_TALK_NAME_ROI) and len(_compact(it.text)) <= HOME_TALK_NAME_MAX for it in items)
    left, right = HOME_TALK_LINE_LEFT
    return name and any(in_roi(it, HOME_TALK_LINE_ROI) and left <= it.x <= right for it in items)


_MAINT_TIME = re.compile(r"(\d{4}/\d{1,2}/\d{1,2})\D*?(\d{1,2}:\d{2})")


def maintenance_period(items: list[OcrItem]) -> str | None:
    for it in items:
        times = _MAINT_TIME.findall(_compact(it.text))
        if times:
            return " ~ ".join(f"{d} {t}" for d, t in times)
    return None


def title_startable(items: list[OcrItem]) -> bool:
    return _has_title_start(items) or any(in_roi(it, TAP_TO_START_ROI) for it in items) or len(items) >= 1


def parse_level(text: str) -> int | None:
    t = re.sub(r"[|Il!iT]", "1", _compact(text))
    return int(t) if re.fullmatch(r"\d{1,2}", t) and 1 <= int(t) <= 40 else None


def parse_difficulty(text: str) -> str | None:
    t = _norm(text)
    for d in DIFFICULTIES:
        if d.upper()[:3] in t:
            return d
    return None


_PURE_DIFF_TOKEN_RE = re.compile(
    r"^\s*(?:(EXPERT|HARD|NORMAL|EASY)|(EXP|HAR|NOR|EAS))\s*\d{0,2}\s*$",
    re.IGNORECASE,
)
_TRAILING_DIFF_TOKEN_RE = re.compile(
    r"(?:\s+|(?<=[^A-Za-z]))(EXPERT|HARD|NORMAL|EASY)\s*\d{0,2}\s*$",
    re.IGNORECASE,
)
_CAMEL_TRAILING_DIFF_TOKEN_RE = re.compile(
    r"(?<=[a-z])(EXPERT|HARD|NORMAL|EASY)\s*\d{0,2}\s*$",
)


def _strip_difficulty_suffix(text: str) -> tuple[str, str | None]:
    """拆分编队确认页顶部可能与曲名连为一框的难度/等级徽标（如 ``Floriography EXPERT24``），避免误伤含子串的曲名。"""
    s = text.strip()
    m_pure = _PURE_DIFF_TOKEN_RE.match(s)
    if m_pure:
        tok = (m_pure.group(1) or m_pure.group(2) or "").upper()
        for d in DIFFICULTIES:
            if d.upper().startswith(tok[:3]):
                return "", d
        return "", None
    m_trail = _TRAILING_DIFF_TOKEN_RE.search(s) or _CAMEL_TRAILING_DIFF_TOKEN_RE.search(s)
    if m_trail:
        return s[: m_trail.start()].strip(), m_trail.group(1).lower()
    return s, None


def unit_confirm_song(items: list[OcrItem]) -> tuple[str, str | None]:
    _noise = ("还剩", "合计加成", "活动获得加成", "有MV", "AUTO", "自动演出", "普通", "服装技能")
    parts: list[tuple[OcrItem, str]] = []
    explicit_diff: str | None = None
    for it in items:
        in_top = in_roi(it, SONG_TITLE_ROI)
        in_leg = in_roi(it, LEGACY_SONG_TITLE_ROI)
        if not (in_top or in_leg):
            continue
        if "/" in it.text or any(k in it.text for k in _noise):
            continue
        cleaned, tok_diff = _strip_difficulty_suffix(it.text)
        if tok_diff is not None and (in_roi(it, DIFFICULTY_ROI) or in_roi(it, LEGACY_DIFFICULTY_ROI)):
            explicit_diff = tok_diff
        if not cleaned or parse_level(cleaned) is not None or re.fullmatch(r"[\d\s]+", cleaned):
            continue
        parts.append((it, cleaned))
    # 实机顶部曲名只保留左半区（x < 620）以免混入右上角 Rank/体力
    top_parts = [p for p in parts if in_roi(p[0], SONG_TITLE_ROI) and p[0].x < 620]
    chosen = sorted(top_parts or parts, key=lambda p: p[0].x)
    title = " ".join(txt for _, txt in chosen)
    title = re.sub(r"^(?:[0Oo][xX×]\d+\s*)+", "", title).strip()
    diff = explicit_diff
    if diff is None:
        for it in items:
            if in_roi(it, DIFFICULTY_ROI) or in_roi(it, LEGACY_DIFFICULTY_ROI):
                _, tok_d = _strip_difficulty_suffix(it.text)
                if tok_d is not None:
                    diff = tok_d
    if diff is None:
        for it in sorted(items, key=lambda i: i.x):
            if in_roi(it, DIFFICULTY_ROI) or in_roi(it, LEGACY_DIFFICULTY_ROI):
                diff = parse_difficulty(it.text) or diff
    return title, diff


# 保持别名兼容
band_confirm_song = unit_confirm_song


def note_speed(items: list[OcrItem]) -> float | None:
    label = find(items, "节奏图示速度")
    if label is None:
        return None
    for it in items:
        if 0 < it.cy - label.cy < 90 and re.fullmatch(r"\d+\.\d{1,2}", it.text.strip()):
            return float(it.text)
    return None


@dataclass(frozen=True)
class LbRows:
    x: int
    y: dict[int, int]


def lb_rows(items: list[OcrItem]) -> LbRows | None:
    digits = []
    for it in items:
        t, cx = _digits(it.text), it.x + it.w / 2
        if (
            re.fullmatch(r"\d{1,2}", t)
            and int(t) <= LB_MAX_COST
            and LB_ROW_X[0] <= cx <= LB_ROW_X[1]
            and LB_ROWS_Y[0] - 15 <= it.cy <= LB_ROWS_Y[1] + 15
        ):
            digits.append((int(t), cx, it.cy))
    if not digits:
        return None
    base = median(cy + LB_ROW_STEP * v for v, _, cy in digits)
    near = [cx for v, cx, cy in digits if abs(cy + LB_ROW_STEP * v - base) <= 12]
    x = median(near or [cx for _, cx, _ in digits])
    rows = {v: round(base - LB_ROW_STEP * v) for v in range(LB_MAX_COST + 1)}
    return LbRows(round(x) + LB_RADIO_DX, {v: y for v, y in rows.items() if LB_ROWS_Y[0] <= y <= LB_ROWS_Y[1]})


def lb_all_used(items: list[OcrItem]) -> bool:
    return find(items, "已用完") is not None


def lb_all_left(items: list[OcrItem]) -> int | None:
    for it in items:
        m = re.search(r"今日剩[余餘](\d+)次|本日あと(\d+)回", _digits(it.text))
        if m and in_roi(it, LB_ALL_LEFT_ROI):
            return int(m.group(1) or m.group(2))
    return None


def lb_held(items: list[OcrItem]) -> int | None:
    for it in items:
        m = re.fullmatch(r"(\d+)/\d+|(\d{1,2})1(99|10)", _compact(it.text))
        if m and in_roi(it, LB_HELD_ROI):
            return int(m.group(1) or m.group(2))
    return None


def lb_bar_held(items: list[OcrItem], frame: np.ndarray | None = None) -> int | None:
    fw, fh = frame_size(frame)
    roi = wide_roi(LB_BAR_ROI, fw, fh, anchor="right")
    for it in items:
        if not in_roi(it, roi):
            continue
        m = re.search(r"(\d{1,3})/\d{1,3}", _digits(it.text))
        if m:
            return int(m.group(1))
    return None


def lb_bar_timer(items: list[OcrItem], frame: np.ndarray | None = None) -> int | None:
    fw, fh = frame_size(frame)
    roi = wide_roi(LB_TIMER_ROI, fw, fh, anchor="right")
    for it in items:
        if not in_roi(it, roi):
            continue
        t = _digits(it.text)
        m = re.search(r"(\d{1,2})[:：;](\d{2})$", t)
        if m and int(m.group(2)) < 60:
            return int(m.group(1)) * 60 + int(m.group(2))
        m_min = re.search(r"(\d{1,3})\s*分", t)
        if m_min:
            return int(m_min.group(1)) * 60
    return None


def same_title(a: str | None, b: str | None) -> bool:
    a, b = _compact(a or ""), _compact(b or "")
    n = min(len(a), len(b))
    if n < 2:
        return bool(a) and a == b
    if SequenceMatcher(None, a[:n], b[:n]).ratio() >= 0.6:
        return True
    return SequenceMatcher(None, a, b, autojunk=False).find_longest_match().size >= min(n, 4)


@dataclass(frozen=True)
class LbDrink:
    name: str
    lb: int
    chosen: int
    owned: int
    y: float


def _join_rows(items: list[OcrItem], gap: float = 20) -> list[OcrItem]:
    out: list[OcrItem] = []
    for it in sorted(items, key=lambda i: i.x):
        prev = next((o for o in out if abs(o.cy - it.cy) < 8 and -gap <= it.x - (o.x + o.w) <= gap), None)
        if prev is None:
            out.append(it)
            continue
        y, bottom = min(prev.y, it.y), max(prev.y + prev.h, it.y + it.h)
        out[out.index(prev)] = OcrItem(prev.x, y, it.x + it.w - prev.x, bottom - y, prev.text + it.text)
    return out


def lb_drinks(items: list[OcrItem]) -> list[LbDrink]:
    drinks = []
    for it in _join_rows([i for i in items if i.x + i.w / 2 <= LB_DRINK_NAME_X]):
        m = LB_DRINK_NAME.fullmatch(_compact(it.text).upper())
        if not m:
            continue
        for c in items:
            n = re.fullmatch(r"(\d+)/(\d+)", _digits(c.text))
            lo, hi = LB_DRINK_COUNT_X
            if n and lo <= c.x + c.w / 2 <= hi and 25 < c.cy - it.cy < 90:
                drinks.append(LbDrink(it.text.strip(), 1 if m.group(1) else 10, int(n[1]), int(n[2]), c.cy))
                break
    return sorted(drinks, key=lambda d: d.y)


def lb_item_owned(items: list[OcrItem], frame: np.ndarray | None = None) -> int | None:
    """读取《hololive Dreams》「用道具」弹窗左侧恢复药瓶的当前持有数量（如 ``409`` 或 ``409/1``；兼容 16:9 与宽屏右锚）。"""
    fw, fh = frame_size(frame)
    roi = wide_roi(LB_ITEM_COUNT_ROI, fw, fh, anchor="right")
    for it in items:
        if not in_roi(it, roi):
            continue
        t = _digits(it.text)
        m = re.fullmatch(r"(\d+)\s*/\s*\d+|(\d{1,5})", t)
        if m:
            return int(m.group(1) or m.group(2))
    return None


def lb_preview(items: list[OcrItem], frame: np.ndarray | None = None) -> tuple[int | None, int | None] | None:
    fw, fh = frame_size(frame)
    roi = wide_roi(LB_PREVIEW_ROI, fw, fh, anchor="right")
    arrow_x = wide_x(LB_PREVIEW_ARROW_X, fw, fh, anchor="right")
    margin = wide_dx(30.0, fw, fh)
    before = after = None
    for it in items:
        if not in_roi(it, roi):
            continue
        t = _digits(it.text)
        m = re.search(r"(\d{1,3})\s*[>→]+\s*(\d{1,3})", t)
        if m:
            return int(m.group(1)), int(m.group(2))
        if re.fullmatch(r"\d{1,3}", t):
            n = int(t)
            cx = it.x + it.w / 2
            if cx < arrow_x - margin:
                before = n
            elif cx > arrow_x + margin:
                after = n
    if before is None and after is None:
        return None
    return before, after


def lb_recover_amount(items: list[OcrItem]) -> int | None:
    for it in items:
        m = re.search(r"恢复(\d+)点", _compact(it.text))
        if m:
            return int(m.group(1))
    return None


RESULT_ROW_Y = {"perfect": 268, "great": 308, "good": 348, "bad": 388, "miss": 428}
RESULT_COL_TOTAL = (820, 130)
RESULT_COL_FAST = (950, 120)
RESULT_COL_SLOW = (1070, 120)
RESULT_CELL_H = 34
RESULT_SCORE_ROI: Rect = (915, 112, 315, 58)
RESULT_MULTI_SCORE_ROI: Rect = (780, 155, 360, 70)
RESULT_COMBO_ROI: Rect = (935, 295, 250, 95)
MULTI_AUTO_CHECK_PT = (952, 123)
MULTI_AUTO_TOGGLE_ROI: Rect = (900, 95, 220, 60)
MULTI_DIFF_AUTO_ROI: Rect = (130, 620, 180, 65)
MULTI_PICKUP_BTN_ROI: Rect = (760, 540, 320, 165)
MULTI_SYSTEM_GEN_ROI: Rect = (580, 540, 320, 165)
MULTI_SONG_OK_ROI: Rect = (1000, 570, 280, 140)
MULTI_PICKUP_LOWER_ROI: Rect = (0, 480, DESIGN_W, DESIGN_H - 480)
_MULTI_PICKUP_EXACT_TOKENS: tuple[str, ...] = (
    "pickup",
    "p1ckup",
    "plckup",
    "ピックアップ",
    "픽업",
)
_MULTI_PICKUP_SUBSTR_TOKENS: tuple[str, ...] = (
    *_MULTI_PICKUP_EXACT_TOKENS,
    "picku",
    "ickup",
    "ピックアッ",
)


def multi_pickup_btn_roi(width: int, height: int) -> Rect:
    """共同演出选曲页底部 Pickup 按钮 ROI：16:9 恒等返回 ``MULTI_PICKUP_BTN_ROI``，宽屏右锚并兼顾居中偏移。"""
    if not is_wide_aspect(width, height):
        return MULTI_PICKUP_BTN_ROI
    x16, y16, w16, h16 = MULTI_PICKUP_BTN_ROI
    x0_r = wide_x(x16, width, height, anchor="right")
    x0_c = wide_x(x16, width, height, anchor="center")
    x1_r = wide_x(x16 + w16, width, height, anchor="right")
    x0 = min(x0_r, x0_c)
    return (x0, float(y16), max(1.0, x1_r - x0), float(h16))


def multi_system_gen_roi(width: int, height: int) -> Rect:
    """共同演出选曲页底部「系统生成」按钮 ROI：16:9 恒等返回 ``MULTI_SYSTEM_GEN_ROI``，宽屏覆盖居中至右锚范围。"""
    if not is_wide_aspect(width, height):
        return MULTI_SYSTEM_GEN_ROI
    r_c = wide_roi(MULTI_SYSTEM_GEN_ROI, width, height, anchor="center")
    r_r = wide_roi(MULTI_SYSTEM_GEN_ROI, width, height, anchor="right")
    x0 = min(r_c[0], r_r[0])
    x1 = max(r_c[0] + r_c[2], r_r[0] + r_r[2])
    return (x0, float(MULTI_SYSTEM_GEN_ROI[1]), max(1.0, x1 - x0), float(MULTI_SYSTEM_GEN_ROI[3]))


def multi_song_ok_roi(width: int, height: int) -> Rect:
    """共同演出选曲页底部「决定/确定」按钮 ROI：16:9 恒等返回 ``MULTI_SONG_OK_ROI``，宽屏右锚兼容挖孔左偏。"""
    if not is_wide_aspect(width, height):
        return MULTI_SONG_OK_ROI
    x0 = max(920.0, wide_x(MULTI_SONG_OK_ROI[0], width, height, anchor="right") - 60.0)
    return (x0, float(MULTI_SONG_OK_ROI[1]), max(1.0, float(DESIGN_W) - x0), float(MULTI_SONG_OK_ROI[3]))


def find_multi_pickup(items: list[OcrItem], roi: Rect | None = None) -> OcrItem | None:
    """大小写无关且容错 OCR 变体与多语言（Pickup / p1ckup / ピックアップ / 픽업）匹配共同演出 Pickup 按钮。"""
    substr_hit: OcrItem | None = None
    for it in items:
        if roi is not None and not in_roi(it, roi):
            continue
        compact = _compact(it.text).lower()
        if not compact or len(compact) > 16:
            continue
        cleaned = re.sub(r"[^0-9a-z\u3040-\u30ff\uac00-\ud7af]+", "", compact)
        if not cleaned:
            continue
        if cleaned in _MULTI_PICKUP_EXACT_TOKENS:
            return it
        if substr_hit is None and any(tok in cleaned for tok in _MULTI_PICKUP_SUBSTR_TOKENS):
            substr_hit = it
    return substr_hit
RESULT_TOTAL_VARIANTS: tuple[tuple[float, float, float, float], ...] = ((0, 0, 0, 0), (0, -3, 0, 6), (20, 0, -20, 0))


def result_cells(
    items: list[OcrItem], timing: bool, variant: tuple[float, float, float, float] = (0, 0, 0, 0)
) -> dict[str, list[Rect]]:
    labels = find_labels(items)
    cols = (RESULT_COL_FAST, RESULT_COL_SLOW) if timing else (RESULT_COL_TOTAL,)
    dx, dy, dw, dh = variant
    cells = {}
    for j, y in RESULT_ROW_Y.items():
        if j in labels and abs(labels[j].cy - y) < RESULT_CELL_H / 2:
            y = labels[j].cy
        cells[j] = [(x + dx, y - RESULT_CELL_H / 2 + dy, w + dw, RESULT_CELL_H + dh) for x, w in cols]
    return cells


# ------------------------------------------------------------ 选曲页 AP / S 评级视觉与 OCR 识别

_SONG_DESIGN_W, _SONG_DESIGN_H = 1280.0, 720.0
SONG_VIEW_TOGGLE_ROI: Rect = (20, 20, 175, 65)
SONG_LIST_TITLE_ROI: Rect = (80, 322, 475, 50)
SONG_LIST_TITLE_CROP_ROI: Rect = (124, 324, 430, 48)
SONG_HIGH_SCORE_ROI: Rect = (685, 445, 200, 44)
SONG_COUNT_ROI: Rect = (35, 560, 125, 115)
SONG_RANK_ROI: Rect = (696, 332, 88, 96)
SONG_LIST_DOT_CENTERS: dict[str, tuple[float, float]] = {
    "easy": (108.3, 429.7),
    "normal": (134.7, 429.7),
    "hard": (161.5, 429.8),
    "expert": (188.4, 429.8),
}
SONG_DIFF_PILL_CENTERS: dict[str, tuple[float, float]] = {
    "easy": (676.0, 616.0),
    "normal": (762.0, 616.0),
    "hard": (852.0, 616.0),
    "expert": (941.0, 616.0),
}
MULTI_DIFF_PILL_CENTERS: dict[str, tuple[float, float]] = {
    "easy": (748.0, 640.0),
    "normal": (822.0, 640.0),
    "hard": (892.0, 640.0),
    "expert": (972.0, 640.0),
}
SONG_FILTER_CHIPS: dict[str, tuple[int, int]] = {
    "all": (912, 305),
    "not_clear": (912, 372),
    "not_fc": (1106, 372),
    "not_ap": (912, 439),
    "not_s": (1106, 439),
}


@dataclass(frozen=True)
class SongSelectStatus:
    """乐曲选择页单曲当前难度的 AP 与 Rank 识别结果。"""

    title: str
    difficulty: str
    dot: str  # "ap" | "fc" | "clear" | "none" | "unknown"
    rank: str  # "S" | "A" | "B" | "C" | "none" | "unknown"
    high_score: int | None = None

    @property
    def has_ap(self) -> bool:
        return self.dot == "ap"

    @property
    def has_s(self) -> bool:
        return self.rank == "S"

    def satisfies(self, require_ap: bool = True, require_s: bool = True) -> bool:
        if require_ap and not self.has_ap:
            return False
        if require_s and not self.has_s:
            return False
        return True

    def missing_summary(self, require_ap: bool = True, require_s: bool = True) -> str:
        missing: list[str] = []
        if require_ap and not self.has_ap:
            dot_cn = {"fc": "仅FC", "clear": "仅通关", "none": "未通关"}.get(self.dot, self.dot)
            missing.append(f"缺AP({dot_cn})")
        if require_s and not self.has_s:
            rank_cn = "无评级" if self.rank in ("none", "unknown", "") else f"当前{self.rank}"
            missing.append(f"缺S({rank_cn})")
        return "、".join(missing) if missing else "已达标"


def _crop_design(frame: np.ndarray, roi: Rect) -> np.ndarray:
    fh, fw = frame.shape[:2]
    rx, ry, rw, rh = roi
    x0 = max(0, min(fw, round(rx * fw / _SONG_DESIGN_W)))
    y0 = max(0, min(fh, round(ry * fh / _SONG_DESIGN_H)))
    x1 = max(x0, min(fw, round((rx + rw) * fw / _SONG_DESIGN_W)))
    y1 = max(y0, min(fh, round((ry + rh) * fh / _SONG_DESIGN_H)))
    return frame[y0:y1, x0:x1]


def song_select_white_card_x_span(frame: np.ndarray | None) -> tuple[float, float] | None:
    """扫描乐曲选择列表视图选中白色大卡片（y=395..408、左侧 0..900px 等高区间）的水平跨度，返回 1280 设计坐标系下的 ``(x0, x1)``。"""
    if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 3:
        return None
    fh, fw = frame.shape[:2]
    y0 = max(0, min(fh - 1, round(395.0 * fh / _SONG_DESIGN_H)))
    y1 = max(y0 + 1, min(fh, round(408.0 * fh / _SONG_DESIGN_H)))
    x_lim = min(fw, max(1, round(900.0 * fh / _SONG_DESIGN_H)))
    strip = frame[y0:y1, 0:x_lim]
    if strip.size == 0:
        return None
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    col_white = ((hsv[:, :, 1] <= 18) & (hsv[:, :, 2] >= 235)).mean(axis=0) > 0.70
    best_l, best_r = -1, -1
    cur_l = -1
    n = int(col_white.shape[0])
    for x in range(n):
        if col_white[x]:
            if cur_l < 0:
                cur_l = x
        elif cur_l >= 0:
            if (x - cur_l) > (best_r - best_l):
                best_l, best_r = cur_l, x
            cur_l = -1
    if cur_l >= 0 and (n - cur_l) > (best_r - best_l):
        best_l, best_r = cur_l, n
    min_px = max(60, round(150.0 * fh / _SONG_DESIGN_H))
    if best_l < 0 or (best_r - best_l) < min_px:
        return None
    return (best_l * _SONG_DESIGN_W / float(fw), best_r * _SONG_DESIGN_W / float(fw))


def song_select_has_selected_card(frame: np.ndarray | None) -> bool:
    """检查乐曲选择列表视图中间固定位置的白色选中曲目卡片是否存在。"""
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return False
    fh, fw = frame.shape[:2]
    if is_wide_aspect(fw, fh):
        if song_select_white_card_x_span(frame) is not None:
            return True
    bar = _crop_design(frame, (95, 412, 115, 32))
    body = _crop_design(frame, (110, 325, 340, 70))
    if bar.size == 0 or body.size == 0:
        return False
    return float(bar.mean()) >= 205.0 and float(body.mean()) >= 210.0


def song_select_in_list_view(items: list[OcrItem], frame: np.ndarray | None = None) -> bool:
    """判断乐曲选择页当前是否处于「列表」视图（左上角按钮显示「封面」或中间存在白色选中卡）。"""
    wide = isinstance(frame, np.ndarray) and frame.size > 0 and is_wide_aspect(frame.shape[1], frame.shape[0])
    toggle_roi: Rect = (20, 20, 220, 65) if (wide or frame is None) else SONG_VIEW_TOGGLE_ROI
    if find(items, "封面", toggle_roi) is not None:
        return True
    if find(items, "列表", toggle_roi) is not None:
        return False
    return song_select_has_selected_card(frame)


def song_select_selected_title(items: list[OcrItem], frame: np.ndarray | None = None) -> str:
    """读取列表视图当前选中曲目卡片中的曲名（兼容 16:9 与 20:9/21:9 宽屏，自动过滤白卡左端误识音符图标）。"""
    wide = isinstance(frame, np.ndarray) and frame.size > 0 and is_wide_aspect(frame.shape[1], frame.shape[0])
    span = song_select_white_card_x_span(frame) if wide else None
    sx = wide_x_scale(frame.shape[1], frame.shape[0]) if wide else 1.0
    if wide:
        if span is not None:
            x0 = max(80.0, span[0])
            x1 = min(620.0, max(x0 + 120.0, span[1] - 72.0 * sx))
            title_roi: Rect = (x0, 322.0, x1 - x0, 50.0)
        else:
            title_roi = (80.0, 322.0, 540.0, 50.0)
    else:
        title_roi = SONG_LIST_TITLE_ROI

    parts = [
        it
        for it in sorted(items, key=lambda i: (round(i.cy / 16), i.x))
        if in_roi(it, title_roi)
    ]
    cleaned_tokens: list[str] = []
    icon_x_lim = (span[0] + 40.0 * sx) if span is not None else (255.0 if wide else 130.0)
    for idx_p, it in enumerate(parts):
        txt = it.text.strip()
        if not txt:
            continue
        # 白卡最左端音符图标常被 OCR 误识为孤立的 "F" / "♪" / "♫" / "♬"
        if idx_p == 0 and it.x <= icon_x_lim and txt in ("F", "f", "♪", "♫", "♬", "♩"):
            continue
        cleaned_tokens.append(txt)
    raw = " ".join(cleaned_tokens)
    raw = re.sub(r"^[♪♫♬♩\s]+", "", raw).strip()
    if re.match(r"^[Ff]\s+\S", raw) and parts and parts[0].x <= icon_x_lim:
        raw = re.sub(r"^[Ff]\s+", "", raw).strip()
    return raw


SONG_LIST_ROW_ROI: Rect = (55, 10, 530, 705)
MULTI_TIMER_ROI: Rect = (1165, 15, 110, 85)

_SONG_IGNORE_EXACT = frozenset(
    {
        "封面",
        "ccover",
        "c封面",
        "列表",
        "clist",
        "c列表",
        "搜索",
        "默认",
        "筛选",
        "排序",
        "决定",
        "确定",
        "随机",
        "随机选曲",
        "喜爱",
        "全部",
        "原创",
        "翻唱",
        "mv",
        "演出影像",
        "pickup",
        "系统生成",
        "最高得分",
        "评定值",
        "达成奖励",
        "谱面信息",
        "排名",
        "一览",
        "有加成",
        "还剩",
        "easy",
        "normal",
        "hard",
        "expert",
        "create",
        "ok",
    }
)
_SONG_CLEAN_RE = re.compile(r"[\s♪♫♬!！?？.。・·,，;；:：'\"`’“”\-—_~～/／&＆+＋()（）\[\]【】《》「」『』♡☆★]+")
_SONG_DOT_NOISE_RE = re.compile(r"^[0oO〇○●\s]+$")
_SONG_OCR_CONFUSABLE_TRANS = str.maketrans(
    {
        "ω": "w",
        "ϖ": "w",
        "ώ": "w",
        "α": "a",
        "β": "b",
        "ε": "e",
        "η": "n",
        "ι": "i",
        "κ": "k",
        "μ": "u",
        "ν": "v",
        "ο": "o",
        "ρ": "p",
        "τ": "t",
        "υ": "u",
        "χ": "x",
        "\u02bc": "",
        "\u02bb": "",
        "\u02b9": "",
    }
)


def normalize_song_query(text: str) -> str:
    """归一化曲名用于跨语言模糊/子串匹配（全半角/希腊形近字归一、去空白与标点、转小写、繁日汉字转简）。"""
    from .lang import to_simplified

    raw = re.sub(r"^[♪♫♬\s]+", "", str(text or "")).strip().replace("\u03d6", "w")
    simp = unicodedata.normalize("NFKC", to_simplified(raw)).lower().translate(_SONG_OCR_CONFUSABLE_TRANS)
    cleaned = _SONG_CLEAN_RE.sub("", simp)
    return cleaned or _compact(simp)


def song_title_matches(candidate: str, query: str) -> bool:
    """判断 OCR 候选文本是否匹配目标曲名（兼容大小写、空格、标点及 localize 转换差异）。"""
    from .lang import localize

    cand_raw = str(candidate or "").strip()
    q_raw = str(query or "").strip()
    if not cand_raw or not q_raw:
        return False
    if _SONG_DOT_NOISE_RE.fullmatch(cand_raw):
        return _compact(cand_raw).lower() == _compact(q_raw).lower()
    cand_compact = _compact(cand_raw).lower()
    if cand_compact in _SONG_IGNORE_EXACT:
        return False
    cand_norm = normalize_song_query(cand_raw)
    cand_loc_norm = normalize_song_query(localize(cand_raw))
    q_forms = {q for q in (normalize_song_query(q_raw), normalize_song_query(localize(q_raw))) if q}
    if not cand_norm or not q_forms:
        return False
    if cand_norm.isdigit() and len(cand_norm) <= 3:
        return any(cand_norm == q and q.isdigit() for q in q_forms)
    for q in q_forms:
        if q == cand_norm or q == cand_loc_norm:
            return True
        if len(q) >= 2 and (q in cand_norm or q in cand_loc_norm):
            return True
        if len(cand_norm) >= 4 and len(q) >= 6 and cand_norm in q:
            return True
    return False


def song_select_visible_rows(items: list[OcrItem]) -> list[tuple[str, int, int]]:
    """提取选曲页（个人/共同演出通用）左侧曲目列表当前可见的曲名行 ``[(曲名, 安全点击X, 点击Y), ...]``。"""
    candidates: list[OcrItem] = []
    for it in items:
        if not in_roi(it, SONG_LIST_ROW_ROI):
            continue
        # 排除左侧曲目等级列（x < 75）、白色选中卡内的歌手名/MV标签行（366 < cy < 448）、左下角分类圆球（x < 155 且 cy > 555）
        cx = it.x + it.w / 2
        if cx < 75:
            continue
        if 366 < it.cy < 448:
            continue
        if cx < 155 and it.cy > 555:
            continue
        if cx < 175 and it.cy < 76:
            continue
        txt = re.sub(r"^[♪♫♬\s]+", "", it.text.strip()).strip()
        if not txt or _SONG_DOT_NOISE_RE.fullmatch(txt):
            continue
        if _compact(txt).lower() in _SONG_IGNORE_EXACT:
            continue
        if _compact(txt).isdigit() and len(_compact(txt)) <= 2:
            continue
        candidates.append(it)

    candidates.sort(key=lambda i: (i.cy, i.x))
    groups: list[list[OcrItem]] = []
    for it in candidates:
        if groups and abs(it.cy - groups[-1][-1].cy) <= 14:
            groups[-1].append(it)
        else:
            groups.append([it])

    rows: list[tuple[str, int, int]] = []
    for grp in groups:
        grp.sort(key=lambda i: i.x)
        title = re.sub(r"^[♪♫♬\s]+", "", " ".join(i.text.strip() for i in grp)).strip()
        if not title or _compact(title).lower() in _SONG_IGNORE_EXACT:
            continue
        raw_x = sum(i.x + i.w / 2 for i in grp) / len(grp)
        tap_x = max(220, min(460, round(raw_x)))
        tap_y = round(sum(i.cy for i in grp) / len(grp))
        rows.append((title, tap_x, tap_y))
    return rows


def multi_remaining_seconds(items: list[OcrItem], frame: np.ndarray | None = None) -> int | None:
    """读取共同演出选曲/难度页右上角倒计时剩余秒数（如 19 / 4；兼容 16:9 与宽屏右锚）。"""
    fw, fh = frame_size(frame)
    roi = wide_roi(MULTI_TIMER_ROI, fw, fh, anchor="right")
    for it in items:
        if not in_roi(it, roi):
            continue
        t = _digits(it.text)
        m = re.fullmatch(r"(\d{1,2})", t)
        if m:
            return int(m.group(1))
    return None


def song_select_high_score(items: list[OcrItem], frame: np.ndarray | None = None) -> int | None:
    """读取乐曲选择页右侧「最高得分」数字（未游玩时为 0 / 00000000；兼容 16:9 与 20:9/21:9 宽屏右锚）。"""
    wide = isinstance(frame, np.ndarray) and frame.size > 0 and is_wide_aspect(frame.shape[1], frame.shape[0])
    if wide:
        assert frame is not None
        fh, fw = frame.shape[:2]
        roi = wide_roi(SONG_HIGH_SCORE_ROI, fw, fh, anchor="right")
        for it in items:
            if not in_roi(it, roi):
                continue
            t = _digits(it.text)
            m = re.search(r"\d{5,9}", t)
            if m:
                return int(m.group(0))
    else:
        for it in items:
            if not in_roi(it, SONG_HIGH_SCORE_ROI):
                continue
            t = _digits(it.text)
            m = re.search(r"\d{5,9}", t)
            if m:
                return int(m.group(0))

    # 兜底：未传 frame 或宽屏微偏时，向右放宽至 x=980 并支持「最高得分」标签正下方匹配
    fallback_roi: Rect = (685, 445, 295, 44)
    for it in items:
        if not in_roi(it, fallback_roi):
            continue
        t = _digits(it.text)
        m = re.search(r"\d{5,9}", t)
        if m:
            return int(m.group(0))
    hs_lbl = find(items, "最高得分", (640, 395, 380, 65))
    if hs_lbl is not None:
        for it in items:
            if abs(it.x - hs_lbl.x) <= 90.0 and 0.0 <= (it.y - hs_lbl.y) <= 58.0:
                t = _digits(it.text)
                m = re.search(r"\d{5,9}", t)
                if m:
                    return int(m.group(0))
    return None


def song_select_count(items: list[OcrItem]) -> int | None:
    """读取乐曲选择页左下角圆形徽章中的当前曲目总数（如 237 / 27 / 0）。"""
    cands: list[int] = []
    for it in items:
        if not in_roi(it, SONG_COUNT_ROI):
            continue
        t = _digits(it.text)
        m = re.search(r"(\d{1,4})", t)
        if m:
            cands.append(int(m.group(1)))
    return cands[-1] if cands else None


def song_select_active_difficulty(
    frame: np.ndarray | None,
    items: list[OcrItem] | None = None,
) -> str | None:
    """根据右下角难度栏白色选中椭圆高亮判断当前选中的难度。

    - 16:9 画面：保持原始 ``SONG_DIFF_PILL_CENTERS`` 与 ``61x38`` 采样框 100% 数学恒等；
    - 宽屏全面屏（19.5:9 / 20:9 / 21:9）：优先依据 ``items`` 中 OCR 识别到的难度文字中心上方圆底亮白检测，
      无 ``items`` 或个别漏字时按右锚点映射难度圆心并按比例缩窄采样宽度。
    """
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    fh, fw = frame.shape[:2]
    wide = is_wide_aspect(fw, fh)
    sx = wide_x_scale(fw, fh)
    centers: dict[str, tuple[float, float]] = {
        d: (wide_x(cx, fw, fh, anchor="right"), cy) for d, (cx, cy) in SONG_DIFF_PILL_CENTERS.items()
    }
    if wide and items:
        diff_roi = song_diff_bar_roi(fw, fh)
        for it in items:
            if not in_roi(it, diff_roi):
                continue
            txt = it.text.strip().upper()
            cy_pill = 616.0 if abs(it.cy - 658.0) <= 18.0 else max(596.0, float(it.cy) - 42.0)
            if txt in ("EASY", "NORMAL", "HARD", "EXPERT"):
                centers[txt.lower()] = (float(it.x + it.w * 0.5), cy_pill)
            elif "EASY" in txt and "NORMAL" in txt and it.w >= 80.0 * sx:
                centers["easy"] = (float(it.x + it.w * 0.25), cy_pill)
                centers["normal"] = (float(it.x + it.w * 0.75), cy_pill)
    half_w = 30.0 * sx if wide else 30.0
    patch_w = 61.0 * sx if wide else 61.0
    best_diff: str | None = None
    best_frac = 0.0
    for diff, (cx, cy) in centers.items():
        patch = _crop_design(frame, (cx - half_w, cy - 14.0, patch_w, 38.0))
        if patch.size == 0:
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        white_frac = float(((hsv[:, :, 1] <= 20) & (hsv[:, :, 2] >= 245)).mean())
        if white_frac > best_frac:
            best_frac = white_frac
            best_diff = diff
    return best_diff if best_frac >= 0.45 else None


def multi_diff_active_difficulty(
    frame: np.ndarray | None,
    items: list[OcrItem] | None = None,
) -> str | None:
    """根据共同演出难度选择页底栏白色选中高亮椭圆判断当前已选中的难度（兼容 16:9 与 20:9/21:9 宽屏右锚）。"""
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    fh, fw = frame.shape[:2]
    wide = is_wide_aspect(fw, fh)
    sx = wide_x_scale(fw, fh)
    centers: dict[str, tuple[float, float]] = {
        d: (wide_x(cx, fw, fh, anchor="right"), cy) for d, (cx, cy) in MULTI_DIFF_PILL_CENTERS.items()
    }
    x_min, x_max = (640.0, 1120.0) if wide else (680.0, 1040.0)
    pair_min_w = 100.0 * sx if wide else 100.0
    if items:
        for it in items:
            if not (x_min <= it.x + it.w / 2 <= x_max and it.cy >= 610):
                continue
            txt = it.text.strip().upper()
            if txt in ("EASY", "NORMAL", "HARD", "EXPERT"):
                centers[txt.lower()] = (float(it.x + it.w / 2), 640.0)
            elif "EASY" in txt and "NORMAL" in txt and it.w >= pair_min_w:
                centers["easy"] = (float(it.x + it.w * 0.25), 640.0)
                centers["normal"] = (float(it.x + it.w * 0.75), 640.0)
    half_w = 28.0 * sx if wide else 28.0
    patch_w = 57.0 * sx if wide else 57.0
    scores: list[tuple[float, str]] = []
    for diff, (cx, cy) in centers.items():
        patch = _crop_design(frame, (cx - half_w, cy - 16.0, patch_w, 36.0))
        if patch.size == 0:
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        white_frac = float(((hsv[:, :, 1] <= 28) & (hsv[:, :, 2] >= 238)).mean())
        scores.append((white_frac, diff))
    if not scores:
        return None
    scores.sort(reverse=True)
    best_frac, best_diff = scores[0]
    second_frac = scores[1][0] if len(scores) > 1 else 0.0
    return best_diff if (best_frac >= 0.40 and best_frac - second_frac >= 0.12) else None


def song_select_dot_status(frame: np.ndarray | None, difficulty: str) -> str:
    """识别列表视图选中卡片底栏指定难度的完成圆点状态：``ap`` / ``fc`` / ``clear`` / ``none`` / ``unknown``。"""
    diff = difficulty.lower()
    if not isinstance(frame, np.ndarray) or frame.size == 0 or diff not in SONG_LIST_DOT_CENTERS:
        return "unknown"
    fh, fw = frame.shape[:2]
    if is_wide_aspect(fw, fh):
        sx = wide_x_scale(fw, fh)
        idx = DIFFICULTIES.index(diff)
        span = song_select_white_card_x_span(frame)
        if span is not None:
            cx = span[0] + (29.75 + idx * 26.67) * sx
            cy = 430.5
        else:
            cx16, cy = SONG_LIST_DOT_CENTERS[diff]
            cx = wide_x(cx16, fw, fh, anchor="center")
        pw = 15.0 * sx
        patch = _crop_design(frame, (cx - pw * 0.5, cy - 7.0, pw, 15.0))
    else:
        cx, cy = SONG_LIST_DOT_CENTERS[diff]
        patch = _crop_design(frame, (cx - 7, cy - 7, 15, 15))
    if patch.size == 0:
        return "unknown"
    canon = cv2.resize(patch, (15, 15), interpolation=cv2.INTER_AREA)
    phsv = cv2.cvtColor(canon, cv2.COLOR_BGR2HSV)
    yy, xx = np.ogrid[-7:8, -7:8]
    cm = (xx * xx + yy * yy) <= 36
    h = phsv[:, :, 0][cm]
    s = phsv[:, :, 1][cm]
    sat_mask = s >= 60
    sat_frac = float(sat_mask.mean())
    if sat_frac < 0.35:
        return "none"
    h_sat = h[sat_mask]
    if h_sat.size <= 5:
        return "none"
    bins = np.bincount(h_sat // 15, minlength=12)
    active_bins = int((bins >= max(3, int(h_sat.size * 0.08))).sum())
    rad = h_sat.astype(np.float32) * (2.0 * np.pi / 180.0)
    circ_disp = 1.0 - float(np.hypot(np.cos(rad).mean(), np.sin(rad).mean()))
    cyan_blue = float(((h_sat >= 75) & (h_sat <= 135)).mean())
    pink_purp = float(((h_sat >= 135) | (h_sat <= 12)).mean())
    yellow = float(((h_sat >= 18) & (h_sat <= 40)).mean())
    if active_bins >= 3 and circ_disp >= 0.12 and cyan_blue >= 0.35:
        return "ap"
    if pink_purp >= 0.55 and circ_disp < 0.15:
        return "fc"
    if yellow >= 0.55 and circ_disp < 0.15:
        return "clear"
    return "unknown"


def song_select_dot_statuses(frame: np.ndarray | None) -> dict[str, str]:
    """同时识别列表视图选中卡片上 4 个难度的完成圆点状态。"""
    return {d: song_select_dot_status(frame, d) for d in DIFFICULTIES}


def song_select_rank(frame: np.ndarray | None, items: list[OcrItem] | None = None) -> str:
    """识别乐曲选择页右侧当前难度的得分评级徽章：``S``（含 S/S+/S+N）/ ``A`` / ``B`` / ``C`` / ``none``。"""
    if items is not None:
        hs = song_select_high_score(items, frame=frame)
        if hs == 0:
            return "none"
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return "unknown"
    fh, fw = frame.shape[:2]
    rank_roi = wide_roi(SONG_RANK_ROI, fw, fh, anchor="right")
    roi = _crop_design(frame, rank_roi)
    if roi.size == 0:
        return "unknown"
    canon = cv2.resize(roi, (88, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(canon, cv2.COLOR_BGR2HSV)

    def _frac(arr: np.ndarray, h_lo: int, h_hi: int, s_min: int = 70, v_min: int = 150) -> float:
        h, s, v = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        if h_lo <= h_hi:
            m = (h >= h_lo) & (h <= h_hi) & (s >= s_min) & (v >= v_min)
        else:
            m = ((h >= h_lo) | (h <= h_hi)) & (s >= s_min) & (v >= v_min)
        return float(m.mean())

    top = hsv[4:30, 8:78]
    mid = hsv[34:62, 8:78]
    bot = hsv[64:92, 8:78]

    top_yel = _frac(top, 18, 38)
    mid_pink = _frac(mid, 130, 175)
    bot_cyan = _frac(bot, 85, 132)
    white_frac = float(((hsv[:, :, 1] <= 35) & (hsv[:, :, 2] >= 235)).mean())

    if top_yel >= 0.15 and mid_pink >= 0.20 and bot_cyan >= 0.45 and white_frac >= 0.15:
        return "S"

    all_pink = _frac(hsv, 145, 178)
    all_yel = _frac(hsv, 15, 35)
    all_green = _frac(hsv, 45, 85)
    if all_pink >= 0.45 and top_yel < 0.08 and bot_cyan < 0.08 and white_frac >= 0.12:
        return "A"
    if all_yel >= 0.45 and mid_pink < 0.08 and bot_cyan < 0.08 and white_frac >= 0.12:
        return "B"
    if all_green >= 0.45 and top_yel < 0.08 and mid_pink < 0.08 and white_frac >= 0.12:
        return "C"
    return "none"


def song_select_rank_is_s(frame: np.ndarray | None, items: list[OcrItem] | None = None) -> bool:
    return song_select_rank(frame, items) == "S"


def song_select_filter_drawer_open(items: list[OcrItem]) -> bool:
    """判断乐曲选择页右侧「筛选」抽屉是否正处于打开状态（兼容 16:9 与宽屏右锚位置）。"""
    return (
        (find(items, "筛选", (800, 40, 460, 85)) is not None and find(items, "通关状态") is not None)
        or (find(items, "未达成AP") is not None and find(items, "未获得S评分") is not None)
        or (find(items, "选择全部") is not None and find(items, "重置") is not None)
    )


def song_select_filter_vinyl_tab_active(frame: np.ndarray | None) -> bool:
    """判断筛选抽屉底部左侧「乐曲/通关状态」分页（黑胶图标）是否处于激活状态。"""
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return False
    fh, fw = frame.shape[:2]
    lbar = _crop_design(frame, wide_roi((830, 618, 160, 6), fw, fh, anchor="right"))
    rbar = _crop_design(frame, wide_roi((1050, 618, 160, 6), fw, fh, anchor="right"))
    if lbar.size == 0 or rbar.size == 0:
        return False
    l_diff = float(lbar[:, :, 0].mean() - lbar[:, :, 2].mean())
    r_diff = float(rbar[:, :, 0].mean() - rbar[:, :, 2].mean())
    return l_diff >= 60.0 and l_diff > r_diff + 30.0


def song_select_filter_chip_on(frame: np.ndarray | None, chip_key: str) -> bool:
    """读取筛选抽屉「通关状态」中指定芯片（all/not_clear/not_fc/not_ap/not_s）是否亮蓝选中。"""
    if (
        not isinstance(frame, np.ndarray)
        or frame.size == 0
        or chip_key not in SONG_FILTER_CHIPS
        or not song_select_filter_vinyl_tab_active(frame)
    ):
        return False
    fh, fw = frame.shape[:2]
    cx, cy = SONG_FILTER_CHIPS[chip_key]
    patch = _crop_design(frame, wide_roi((cx - 62, cy - 8, 16, 17), fw, fh, anchor="right"))
    if patch.size == 0:
        return False
    return float(patch[:, :, 0].mean() - patch[:, :, 2].mean()) >= 60.0
