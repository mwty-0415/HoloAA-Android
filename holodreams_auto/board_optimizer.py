"""Holo 成员面板自动调整器（解析 holodori.best 面板规划截图 / JSON 方案，并在游戏内自动执行分支重置与路径解锁）。

安全铁律：
- 仅消耗游戏内 Holo 金币与普通培养材料/面板点数，任何环节检测到「红色钻石 / 蓝色钻石 / 钻石 / Diamond」一律立即取消并中止。
- 支持 ``dry_run=True`` 干跑模式：仅逐格移动镜头、点击打开右侧详情卡核对状态并取消，不消耗任何金币或材料。
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlparse

import cv2
import numpy as np
import requests

from .config import Config
from .context import SetupError, open_device, open_ocr
from .geometry import is_wide_aspect
from .nav.daily import BTN_HOME_MENU, BTN_TOP_CLOSE
from .nav.navigator import GameNavigator
from .nav.screens import (
    DESIGN_H,
    DESIGN_W,
    TITLE_ROI,
    Rect,
    Screen,
    _compact,
    center,
    find,
    in_roi,
    loading,
    wide_point,
    wide_roi,
    wide_x,
    wide_x_scale,
)
from .runner import DateChangeRelogin

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

# 1280x720 设计坐标（由 MuMu 实机 Holo 成员面板精确标定）
BOARD_CELL_PX = 136.0
BOARD_ORIGIN_DEFAULT = (640.0, 360.0)
BOARD_SAFE_TAP_X = (200.0, 1060.0)
BOARD_SAFE_TAP_Y = (150.0, 530.0)

BTN_BOARD_RESET_ALL = (316, 635)
BTN_BOARD_AVATAR_SWITCH = (1180, 620)
BTN_BOARD_CARD_CANCEL = (850, 629)
BTN_BOARD_CARD_ACTION = (1093, 629)
BTN_BOARD_MODAL_CLOSE = (1043, 102)
BTN_BOARD_MODAL_RESET_OK = (640, 579)
BTN_BOARD_MODAL_UNLOCK_OK = (954, 593)
BTN_BOARD_SWITCHER_OK = (954, 593)
BTN_BOARD_SWITCHER_FILTER = (640, 126)

BOARD_CARD_BTN_ROI: Rect = (760, 595, 440, 60)
BOARD_MODAL_TITLE_ROI: Rect = (360, 100, 560, 120)
BOARD_MEMBER_NAME_ROI: Rect = (720, 608, 400, 44)
BOARD_POINTS_PILL_ROI: Rect = (815, 30, 152, 52)
BOARD_POINTS_DIGIT_ROI: Rect = (868, 37, 82, 36)
BOARD_UNLOCKED_DIGIT_ROI: Rect = (1038, 650, 64, 48)
BOARD_SWITCHER_GRID_ROI: Rect = (220, 165, 760, 385)
BOARD_SWITCHER_FILTER_PILL_ROI: Rect = (440, 100, 400, 52)
BOARD_SWITCHER_FILTER_MENU_ROI: Rect = (480, 165, 320, 365)

# 新版 holomem 成员总览页与成员详情页坐标/ROI（1280x720，实机 1474×829 → 1280×720 MaaOcr 实测标定）
BOARD_HOLOMEM_TABS_ROI: Rect = (150, 150, 220, 410)
BOARD_HOLOMEM_GRID_ROI: Rect = (420, 145, 740, 520)
BOARD_PROFILE_NAME_ROI: Rect = (90, 40, 360, 52)
BTN_BOARD_PROFILE_ENTER_BOARD = (170, 369)

_HOLOMEM_BRANCH_TABS: dict[str, tuple[int, int]] = {
    "全部": (262, 188),
    "hololive": (260, 268),
    "hololive ID": (260, 349),
    "hololive EN": (261, 430),
    "DEV_IS": (261, 509),
}

# 连结卡选择抽屉坐标与 ROI（1280x720，MuMu 实机标定）
BOARD_CONNECT_GRID_ROI: Rect = (710, 260, 505, 315)
BOARD_CONNECT_PREVIEW_ROI: Rect = (705, 52, 140, 130)
BOARD_CONNECT_FILTER_LIST_ROI: Rect = (815, 150, 410, 470)
BOARD_CONNECT_FILTER_MENU_ROI: Rect = (820, 110, 395, 420)
BTN_BOARD_CONNECT_FILTER = (938, 224)
BTN_BOARD_CONNECT_FILTER_BRANCH = (1020, 76)
BTN_BOARD_CONNECT_FILTER_RESET = (880, 650)
BTN_BOARD_CONNECT_FILTER_CLOSE = (1224, 58)
BTN_BOARD_CONNECT_UNEQUIP = (764, 315)
BTN_BOARD_CONNECT_CANCEL = (845, 622)
BTN_BOARD_CONNECT_OK = (1078, 622)

_CONNECT_CARD_ALLOWED_HOSTS = frozenset({"cdn.holodori.dev", "api.holodori.best"})

# 成员切换器顶部分支筛选下拉菜单的 5 个选项精确坐标（1280x720，优先 OCR 精确匹配，坐标作兜底）
_SWITCHER_BRANCH_OPTIONS: dict[str, tuple[int, int]] = {
    "全部": (636, 197),
    "hololive": (636, 272),
    "hololive ID": (636, 347),
    "hololive EN": (636, 421),
    "DEV_IS": (636, 496),
}

_BOARD_DANGER_WORDS = ("红色钻石", "蓝色钻石", "钻石", "diamond", "ダイヤ", "다이아", "付费", "购买")


def _board_canvas_width(width: int, height: int) -> int:
    """等高 H=720 无畸变画布宽度：非宽屏恒为 1280；宽屏按真实纵横比等比计算（20:9→1600, 21:9→1680）。"""
    if width <= 0 or height <= 0 or not is_wide_aspect(width, height):
        return 1280
    return max(1, round(float(width) * DESIGN_H / float(height)))


def _board_canvas_frame(frame: np.ndarray) -> tuple[np.ndarray, float]:
    """将任意分辨率画面 (W, H) 按高度等比归一化到无畸变 H=720 画布，返回 ``(img_720, scale)``。

    - 非宽屏（``not is_wide_aspect(W, H)``）：恒为 ``1280x720``，100% 数学恒等；
    - 宽屏（19.5:9 / 20:9 / 21:9）：保持 1:1 原比例（1560x720 / 1600x720 / 1680x720），
      ``scale = H / 720.0`` 为画布坐标到物理像素的真实缩放比。
    """
    fh, fw = frame.shape[:2]
    if fh <= 0 or fw <= 0:
        return frame, 1.0
    scale = float(fh) / DESIGN_H
    w720 = _board_canvas_width(fw, fh)
    if (fh, fw) == (720, w720):
        return frame, scale
    return cv2.resize(frame, (w720, 720), interpolation=cv2.INTER_AREA), scale


def _board_canvas_to_px(cx_720: float, cy_720: float, width: int, height: int) -> tuple[int, int]:
    """无畸变等高画布坐标 ``(cx_720, cy_720)`` → 物理像素坐标 ``(px, py)``。"""
    if width <= 0 or height <= 0:
        return (round(cx_720), round(cy_720))
    if not is_wide_aspect(width, height):
        return (round(float(cx_720) * float(width) / DESIGN_W), round(float(cy_720) * float(height) / DESIGN_H))
    scale = float(height) / DESIGN_H
    return (round(float(cx_720) * scale), round(float(cy_720) * scale))


def _board_px_to_canvas(px: float, py: float, width: int, height: int) -> tuple[float, float]:
    """物理像素坐标 ``(px, py)`` → 无畸变等高画布坐标 ``(cx_720, cy_720)``。"""
    if width <= 0 or height <= 0:
        return (float(px), float(py))
    if not is_wide_aspect(width, height):
        return (float(px) * DESIGN_W / float(width), float(py) * DESIGN_H / float(height))
    scale = float(height) / DESIGN_H
    return (float(px) / scale, float(py) / scale)


def _board_canvas_to_design(cx_720: float, cy_720: float, width: int, height: int) -> tuple[float, float]:
    """无畸变等高画布坐标 ``(cx_720, cy_720)`` → 拉伸 1280x720 设计坐标 ``(x_d, y_d)``。"""
    if width <= 0 or height <= 0 or not is_wide_aspect(width, height):
        return (float(cx_720), float(cy_720))
    scale = float(height) / DESIGN_H
    px = float(cx_720) * scale
    return (px * (DESIGN_W / float(width)), float(cy_720))


def _board_design_to_canvas(x_d: float, y_d: float, width: int, height: int) -> tuple[float, float]:
    """拉伸 1280x720 设计坐标 ``(x_d, y_d)`` → 无畸变等高画布坐标 ``(cx_720, cy_720)``。"""
    if width <= 0 or height <= 0 or not is_wide_aspect(width, height):
        return (float(x_d), float(y_d))
    scale = float(height) / DESIGN_H
    px = float(x_d) * (float(width) / DESIGN_W)
    return (px / scale, float(y_d))


def _board_default_origin(width: int, height: int) -> tuple[float, float]:
    """归中默认原点：16:9 恒为 ``(640.0, 360.0)``，宽屏为 ``(W_720 / 2, 360.0)``。"""
    if not is_wide_aspect(width, height):
        return BOARD_ORIGIN_DEFAULT
    return (float(_board_canvas_width(width, height)) * 0.5, BOARD_ORIGIN_DEFAULT[1])


def _board_safe_tap_x(width: int, height: int) -> tuple[float, float]:
    """等高画布上的安全可点 X 区间：16:9 恒为 ``(200, 1060)``，宽屏右界随 ``W_720`` 同步扩展。"""
    if not is_wide_aspect(width, height):
        return BOARD_SAFE_TAP_X
    pad = float(_board_canvas_width(width, height) - 1280)
    return (BOARD_SAFE_TAP_X[0], BOARD_SAFE_TAP_X[1] + pad)


def _board_canvas_roi(
    roi16: Rect,
    width: int,
    height: int,
    *,
    anchor: str = "center",
    pad_x: float = 0.0,
) -> tuple[int, int, int, int]:
    """将 16:9 设计矩形（或画布原坐标 ``anchor='canvas'``）映射为无畸变 ``W_720 x 720`` 画布裁剪框。"""
    x16, y16, w16, h16 = roi16
    if anchor == "canvas" or not is_wide_aspect(width, height):
        w_lim = _board_canvas_width(width, height) if anchor == "canvas" else 1280
        rx = max(0, int(round(x16)))
        ry = max(0, int(round(y16)))
        rw = max(1, min(w_lim - rx, int(round(w16))))
        rh = max(1, min(720 - ry, int(round(h16))))
        return (rx, ry, rw, rh)
    w720 = _board_canvas_width(width, height)
    pad = float(w720 - 1280)
    if anchor == "right":
        x0 = float(x16) + pad - float(pad_x)
        x1 = float(x16) + float(w16) + pad + float(pad_x)
    elif anchor == "center":
        x0 = float(x16) + pad * 0.5 - float(pad_x)
        x1 = float(x16) + float(w16) + pad * 0.5 + float(pad_x)
    elif anchor == "left":
        x0 = float(x16)
        x1 = float(x16) + float(w16) + float(pad_x)
    else:
        raise ValueError(f"未知宽屏画布锚点类型: {anchor!r}")
    rx = max(0, int(math.floor(x0)))
    rx1 = min(w720, int(math.ceil(x1)))
    ry = max(0, int(round(y16)))
    ry1 = min(720, int(round(y16 + h16)))
    return (rx, ry, max(1, rx1 - rx), max(1, ry1 - ry))


def _board_ui_point(pt16: tuple[float, float], width: int, height: int, *, anchor: str = "center") -> tuple[int, int]:
    """将 16:9 UI 按钮点按三锚点换算为拉伸设计坐标（16:9 恒等不变）。"""
    return wide_point(pt16, width, height, anchor=anchor)


def _board_ui_roi(
    roi16: Rect,
    width: int,
    height: int,
    *,
    anchor: str = "center",
    pad_x: float | None = None,
) -> Rect:
    """将 16:9 OCR ROI 按三锚点换算为拉伸设计矩形：
    - 非宽屏：100% 恒等返回 ``roi16``；
    - ``right``：右锚精确映射（20:9 实测误差 1~2.5px）；
    - ``center``：居中映射并左右放宽 ±45px 兼容单侧挖孔 SafeArea 偏移；
    - ``left``：左锚映射并向右放宽约 +70px（按水平比例换算）覆盖左侧挖孔缩进。
    """
    if not is_wide_aspect(width, height):
        return roi16
    x0, y0, rw, rh = wide_roi(roi16, width, height, anchor=anchor)
    if anchor == "center":
        tol = 45.0 if pad_x is None else float(pad_x)
        nx0 = max(0.0, x0 - tol)
        nx1 = min(DESIGN_W, x0 + rw + tol)
        return (nx0, y0, max(1.0, nx1 - nx0), rh)
    if anchor == "left":
        cutout = 70.0 if pad_x is None else float(pad_x)
        extra = cutout * wide_x_scale(width, height)
        nx1 = min(DESIGN_W, x0 + rw + extra)
        return (x0, y0, max(1.0, nx1 - x0), rh)
    if anchor == "right":
        if pad_x:
            tol = float(pad_x) * wide_x_scale(width, height)
            nx0 = max(0.0, x0 - tol)
            nx1 = min(DESIGN_W, x0 + rw + tol)
            return (nx0, y0, max(1.0, nx1 - nx0), rh)
        return (x0, y0, rw, rh)
    raise ValueError(f"未知宽屏 UI 锚点类型: {anchor!r}")


def _board_reset_all_point(items: list[Any], width: int, height: int) -> tuple[int, int]:
    """左下工具栏全盘重置按钮：优先 OCR 命中「重置」，未命中时回退左锚兜底坐标。"""
    roi = _board_ui_roi((220, 595, 220, 85), width, height, anchor="left")
    btn = find(items, "重置", roi, exact=True) or find(items, "重置", roi)
    return center(btn) if btn is not None else _board_ui_point(BTN_BOARD_RESET_ALL, width, height, anchor="left")

# 常见 Holomem 中/英/日名称别名映射（用于截图水印/文件名与游戏内成员切换器模糊匹配）
HOLOMEM_ALIASES: dict[str, tuple[str, ...]] = {
    "Tokino Sora": ("空", "时乃空", "sora", "ときのそら"),
    "Robocosan": ("萝卜子", "roboco", "ロボ子"),
    "AZKi": ("azki", "azk1", "azkl"),
    "Sakura Miko": ("巫女", "樱巫女", "miko", "さくらみこ"),
    "Hoshimachi Suisei": ("彗星", "星街", "星街彗星", "星街慧星", "星街星", "suisei", "星街すいせい"),
    "Aki Rosenthal": ("亚绮", "亚绮·罗森塔尔", "亚绮罗森塔尔", "罗森塔尔", "aki", "rosenthal", "アキ"),
    "Akai Haato": ("心", "赤井心", "haato", "haachama", "赤井はあと"),
    "Shirakami Fubuki": ("吹雪", "白上吹雪", "fubuki", "白上フブキ"),
    "Natsuiro Matsuri": ("祭", "夏色祭", "matsuri", "夏色まつり"),
    "Nakiri Ayame": ("绫目", "凌目", "缕目", "百鬼绫目", "百鬼凌目", "百鬼缕目", "百鬼目", "ayame", "百鬼あやめ"),
    "Yuzuki Choco": ("巧可", "愈月巧可", "癒月巧可", "瘾月巧可", "choco", "癒月ちょこ"),
    "Oozora Subaru": ("昴", "大空昴", "大空昂", "subaru", "大空スバル"),
    "Ookami Mio": ("澪", "大神", "大神澪", "大神零", "大神冷", "mio", "大神ミオ"),
    "Nekomata Okayu": ("粥", "小粥", "猫又小粥", "okayu", "猫又おかゆ"),
    "Inugami Korone": ("沁音", "戌神沁音", "成神沁音", "戊神沁音", "korone", "戌神ころね"),
    "Usada Pekora": ("佩克拉", "兔田佩克拉", "pekora", "兎田ぺこら"),
    "Shiranui Flare": ("芙蕾雅", "芙雷雅", "不知火芙蕾雅", "flare", "不知火フレア"),
    "Shirogane Noel": ("诺艾尔", "白银诺艾尔", "noel", "白銀ノエル"),
    "Houshou Marine": ("玛琳", "宝钟玛琳", "marine", "宝鐘マリン"),
    "Amane Kanata": ("彼方", "天音彼方", "kanata", "天音かなた"),
    "Tsunomaki Watame": ("绵芽", "角卷绵芽", "watame", "角巻わため"),
    "Tokoyami Towa": ("永远", "常暗永远", "towa", "常闇トワ"),
    "Himemori Luna": ("璐娜", "露娜", "姬森璐娜", "姬森露娜", "luna", "姫森ルーナ"),
    "Yukihana Lamy": ("菈米", "拉米", "雪花菈米", "雪花拉米", "雪花米", "lamy", "雪花ラミィ"),
    "Momosuzu Nene": ("音音", "桃铃音音", "nene", "桃鈴ねね"),
    "Shishiro Botan": ("狮白", "牡丹", "狮白牡丹", "botan", "獅白ぼたん"),
    "Omaru Polka": ("波尔卡", "尾丸波尔卡", "polka", "尾丸ポルカ"),
    "La+ Darknesss": ("拉普拉斯", "laplus", "la+", "ラプラス"),
    "Takane Lui": ("琉依", "露依", "鹰岭琉依", "鹰岭露依", "lui", "鷹嶺ルイ"),
    "Hakui Koyori": ("小夜璃", "小寄", "博衣小夜璃", "博衣小寄", "koyori", "博衣こより"),
    "Sakamata Chloe": ("克洛伊", "沙花叉克洛伊", "chloe", "沙花叉クロヱ"),
    "Kazama Iroha": ("伊吕波", "风真伊吕波", "iroha", "風真いろは"),
    "Ayunda Risu": ("莉丝", "阿芸达", "risu", "リス"),
    "Moona Hoshinova": ("穆娜", "星乃羽", "moona", "ムーナ"),
    "Airani Iofifteen": ("伊欧菲", "艾拉妮", "iofi", "lofi", "iofifteen", "lofifteen", "airani", "airani lofifteen", "イオフィ"),
    "Kureiji Ollie": ("奥莉", "克蕾西", "ollie", "オリー"),
    "Anya Melfissa": ("安雅", "梅尔菲莎", "anya", "アーニャ"),
    "Pavolia Reine": ("蕾内", "帕沃莉亚", "reine", "レイネ"),
    "Vestia Zeta": ("泽塔", "维斯蒂亚", "zeta", "ゼータ"),
    "Kaela Kovalskia": ("卡埃拉", "科瓦尔斯基亚", "kaela", "kaeta", "kovalskia", "カエラ"),
    "Kobo Kanaeru": ("科博", "可波", "卡娜埃露", "kobo", "こぼ"),
    "Mori Calliope": ("calliope", "calli", "森美声", "カリオペ"),
    "Takanashi Kiara": ("kiara", "小鸟游琪亚拉", "キアラ"),
    "Ninomae Ina'nis": ("ina'nis", "inanis", "ina", "伊那尔栖", "一伊那尔栖", "一伊那尓栖", "イナニス"),
    "IRyS": ("irys", "iry5", "lrys", "アイリス"),
    "Ouro Kronii": ("kronii", "クロニー"),
    "Hakos Baelz": ("baelz", "bae", "ベールズ"),
    "Shiori Novella": ("shiori", "シオリ"),
    "Koseki Bijou": ("bijou", "biboo", "ビジュー"),
    "Nerissa Ravencroft": ("nerissa", "ネリッサ"),
    "Fuwawa Abyssgard": ("fuwawa", "フワワ"),
    "Mococo Abyssgard": ("mococo", "モココ"),
    "Elizabeth Rose Bloodflame": ("elizabeth", "erb", "エリザベス"),
    "Gigi Murin": ("gigi", "ジジ"),
    "Cecilia Immergreen": ("cecilia", "セシリア"),
    "Raora Panthera": ("raora", "ラオーラ"),
    "Hiodoshi Ao": ("青", "火威青", "ao"),
    "Otonose Kanade": ("奏", "音乃濑奏", "音乃瀬奏", "kanade"),
    "Ichijou Ririka": ("莉莉华", "一条莉莉华", "ririka"),
    "Juufuutei Raden": ("螺钿", "螺细", "螺铀", "儒乌风亭螺钿", "儒乌风亭螺细", "raden"),
    "Todoroki Hajime": ("番长", "轰一", "hajime"),
    "Isaki Riona": ("riona", "响咲", "响咲莉央娜", "莉央娜"),
    "Koganei Niko": ("niko", "虎金妃", "虎金妃笑虎", "笑虎"),
    "Mizumiya Su": ("su", "水宫", "水宫枢"),
    "Rindo Chihaya": ("chihaya", "轮堂", "轮堂千速", "千速"),
    "Kikirara Vivi": ("vivi", "绮绮罗罗", "绮绮罗罗薇薇", "薇薇"),
}


# 成员所属分支映射（用于成员切换弹窗顶部的「全部 / hololive / hololive ID / hololive EN / DEV_IS」一键筛选提速）
_HOLOMEM_ID_SET: frozenset[str] = frozenset({
    "Ayunda Risu", "Moona Hoshinova", "Airani Iofifteen",
    "Kureiji Ollie", "Anya Melfissa", "Pavolia Reine",
    "Vestia Zeta", "Kaela Kovalskia", "Kobo Kanaeru",
})
_HOLOMEM_EN_SET: frozenset[str] = frozenset({
    "Mori Calliope", "Takanashi Kiara", "Ninomae Ina'nis",
    "IRyS", "Ouro Kronii", "Hakos Baelz",
    "Shiori Novella", "Koseki Bijou", "Nerissa Ravencroft", "Fuwawa Abyssgard", "Mococo Abyssgard",
    "Elizabeth Rose Bloodflame", "Gigi Murin", "Cecilia Immergreen", "Raora Panthera",
})
_HOLOMEM_DEVIS_SET: frozenset[str] = frozenset({
    "Hiodoshi Ao", "Otonose Kanade", "Ichijou Ririka", "Juufuutei Raden", "Todoroki Hajime",
    "Isaki Riona", "Koganei Niko", "Mizumiya Su", "Rindo Chihaya", "Kikirara Vivi",
})


def member_branch(member_name: str) -> str | None:
    """返回成员所属筛选分支（``hololive`` / ``hololive ID`` / ``hololive EN`` / ``DEV_IS``），未知返回 None。"""
    canon = canonical_member_name(member_name)
    if canon in _HOLOMEM_ID_SET:
        return "hololive ID"
    if canon in _HOLOMEM_EN_SET:
        return "hololive EN"
    if canon in _HOLOMEM_DEVIS_SET:
        return "DEV_IS"
    if canon in HOLOMEM_ALIASES:
        return "hololive"
    return None


# RapidOCR 在 holomem 成员总览页偶发漏检单字/生僻字简称（空、巫女、彗星、心、祭、绫目、昴、澪、奏、螺钿、番长），
# 利用同排 5 列固定列距（139px，列中心 512/650/790/928/1066）按期生分组提供多候选锚点兜底，并在详情页与面板双校验
_SWITCHER_COL_STEP_PX = 139
_SWITCHER_NEIGHBOR_ANCHORS: dict[str, tuple[tuple[str, int], ...]] = {
    "Tokino Sora": (("Robocosan", -1), ("AZKi", -2)),
    "Sakura Miko": (("AZKi", +1), ("Robocosan", +2)),
    "Hoshimachi Suisei": (("Sakura Miko", +1), ("AZKi", +2), ("Robocosan", +3)),
    "Akai Haato": (("Shirakami Fubuki", -1), ("Aki Rosenthal", +1)),
    "Natsuiro Matsuri": (("Shirakami Fubuki", +1), ("Aki Rosenthal", +3)),
    "Nakiri Ayame": (("Yuzuki Choco", -1),),
    "Oozora Subaru": (("Yuzuki Choco", +1),),
    "Ookami Mio": (("Nekomata Okayu", -1), ("Inugami Korone", -2)),
    "Otonose Kanade": (("Ichijou Ririka", -1),),
    "Juufuutei Raden": (("Ichijou Ririka", +1),),
    "Todoroki Hajime": (("Ichijou Ririka", +2),),
}

# 连结卡筛选抽屉为固定 2 列布局（col0 x≈900, col1 x≈1096, 水平间距 196px, 垂直行距 66px）；
# RapidOCR 在抽屉中会漏检单字/生僻字胶囊（空、心、祭、昴、澪、菈米、奏、螺钿、一），用同组相邻成员确定性锚点精准点中！
_CONNECT_FILTER_NEIGHBOR_ANCHORS: dict[str, tuple[str, int, int]] = {
    "Tokino Sora": ("Robocosan", -196, 0),
    "Akai Haato": ("Aki Rosenthal", +196, 0),
    "Natsuiro Matsuri": ("Aki Rosenthal", +196, +66),
    "Oozora Subaru": ("Yuzuki Choco", -196, +66),
    "Ookami Mio": ("Nekomata Okayu", +196, -66),
    "Yukihana Lamy": ("Momosuzu Nene", -196, 0),
    "Otonose Kanade": ("Ichijou Ririka", -196, 0),
    "Juufuutei Raden": ("Ichijou Ririka", -196, +66),
    "Todoroki Hajime": ("Ichijou Ririka", 0, +66),
}


def _norm_member_key(name: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7a3]+", "", name.lower())


_CANON_MEMBER_KEYS: dict[str, str] = {m: _norm_member_key(m) for m in HOLOMEM_ALIASES}
_CJK_NON_CHAR_RE = re.compile(r"[^\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7a3]+")


def _extract_cjk(text: str) -> str:
    return _CJK_NON_CHAR_RE.sub("", text)


_CANON_CJK_KEYS: dict[str, tuple[str, ...]] = {
    m: tuple(dict.fromkeys(ck for a in aliases if len(ck := _extract_cjk(a)) >= 3))
    for m, aliases in HOLOMEM_ALIASES.items()
}


def _fuzzy_match_ascii(ot_ascii: str, canon: str) -> bool:
    """英文/ASCII 模糊容错（唯一长子串或高相似度且大幅领先其余成员），严防跨成员误判。"""
    if canon not in HOLOMEM_ALIASES or len(ot_ascii) < 5:
        return False
    canon_key = _CANON_MEMBER_KEYS.get(canon, "")
    if not canon_key or not canon_key.isascii():
        return False
    # A. 唯一长子串匹配（占全名 >= 50% 或长度 >= 8，且不命中任何其它成员）
    if ot_ascii in canon_key and (len(ot_ascii) * 2 >= len(canon_key) or len(ot_ascii) >= 8):
        if not any(
            other != canon and ot_ascii in other_key
            for other, other_key in _CANON_MEMBER_KEYS.items()
        ):
            return True
    # B. 高相似度匹配（容忍单字误识/缺空格，要求相似度 >= 0.78 且领先所有其它成员 >= 0.15）
    target_sim = SequenceMatcher(None, ot_ascii, canon_key).ratio()
    if target_sim >= 0.78:
        best_other = max(
            (
                SequenceMatcher(None, ot_ascii, other_key).ratio()
                for other, other_key in _CANON_MEMBER_KEYS.items()
                if other != canon
            ),
            default=0.0,
        )
        if target_sim - best_other >= 0.15:
            return True
    return False


def _fuzzy_match_cjk(ot_cjk: str, canon: str) -> bool:
    """中日韩字符通用唯一模糊容错（容忍生僻字形近误识/单字漏识，同时要求唯一领先其余所有成员）。"""
    if len(ot_cjk) < 3:
        return False
    target_keys = _CANON_CJK_KEYS.get(canon)
    if not target_keys:
        return False
    target_sim = max(SequenceMatcher(None, ot_cjk, ck).ratio() for ck in target_keys)
    min_sim = 0.66 if len(ot_cjk) == 3 else 0.72
    if target_sim < min_sim:
        return False
    best_other = max(
        (
            SequenceMatcher(None, ot_cjk, ck).ratio()
            for other, other_keys in _CANON_CJK_KEYS.items()
            if other != canon
            for ck in other_keys
        ),
        default=0.0,
    )
    margin = 0.25 if target_sim < 0.72 else 0.18
    return (target_sim - best_other) >= margin


def _ascii_tokens(name: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", name.lower()) if t}


def canonical_member_name(raw: str) -> str:
    """将任意中/英/日别名或短名规范化为标准成员名；无法匹配时原样返回去首尾空白的文本。"""
    cleaned = raw.strip()
    if not cleaned:
        return ""
    key = _norm_member_key(cleaned)
    if not key:
        return cleaned
    # 1. 全表精确匹配标准全名（防止如 inugami+korone 跨词包含 miko 被前排成员截胡）
    for canonical in HOLOMEM_ALIASES:
        if key == _norm_member_key(canonical):
            return canonical
    # 2. 全表精确匹配别名
    for canonical, aliases in HOLOMEM_ALIASES.items():
        for a in aliases:
            ak = _norm_member_key(a)
            if ak and key == ak:
                return canonical
    # 3. 兜底匹配：英文/ASCII 严格按词边界匹配，中日韩字符才允许长度 >= 3 的子串匹配
    tokens = _ascii_tokens(cleaned)
    for canonical, aliases in HOLOMEM_ALIASES.items():
        for a in aliases:
            ak = _norm_member_key(a)
            if not ak:
                continue
            if ak.isascii():
                if len(ak) >= 3 and ak in tokens:
                    return canonical
            elif (len(ak) >= 3 and ak in key) or (len(key) >= 3 and key in ak):
                return canonical
    return cleaned


def member_name_matches(ocr_text: str, target_member: str) -> bool:
    """判断游戏内 OCR 识别到的成员名是否与目标成员一致。"""
    ot = _norm_member_key(ocr_text)
    if not ot:
        return False
    canon = canonical_member_name(target_member)
    ocr_canon = canonical_member_name(ocr_text)
    if ocr_canon in HOLOMEM_ALIASES and canon in HOLOMEM_ALIASES:
        return ocr_canon == canon
    cands = [_norm_member_key(canon), _norm_member_key(target_member)]
    cands.extend(_norm_member_key(a) for a in HOLOMEM_ALIASES.get(canon, ()))
    # 英文名末段（如 Ninomae Ina'nis -> inanis）
    parts = [p for p in re.split(r"\s+", canon) if len(p) >= 2]
    if parts:
        cands.append(_norm_member_key(parts[-1]))
    ot_tokens = _ascii_tokens(ocr_text)
    for cand in cands:
        if not cand:
            continue
        if ot == cand:
            return True
        if cand.isascii():
            if len(cand) >= 3 and cand in ot_tokens:
                return True
        elif len(cand) >= 3 and (cand in ot or ot in cand) and len(ot) >= 2:
            return True
    # 中英文双通道拆分 + 唯一模糊容错（面板右下角/详情页可能出现中文生僻字误识、长英文截断，
    # 或头像弧形英文残片与中文名混拼导致整串 isascii()=False；任一通道唯一命中且另一通道无跨成员冲突才放行）
    ot_ascii = re.sub(r"[^0-9a-z]+", "", ocr_text.lower())
    ot_cjk = _extract_cjk(ocr_text)
    ascii_hit = _fuzzy_match_ascii(ot_ascii, canon)
    cjk_hit = _fuzzy_match_cjk(ot_cjk, canon)
    if ascii_hit or cjk_hit:
        if ascii_hit and not cjk_hit and len(ot_cjk) >= 3:
            if any(other != canon and _fuzzy_match_cjk(ot_cjk, other) for other in _CANON_CJK_KEYS):
                return False
        if cjk_hit and not ascii_hit and len(ot_ascii) >= 5:
            if any(other != canon and _fuzzy_match_ascii(ot_ascii, other) for other in HOLOMEM_ALIASES):
                return False
        return True
    return False


# holodori.best / 游戏资源包 5 位角色 ID → 标准成员名映射（用于连结卡归属成员筛选）
HOLOMEM_CHAR_ID: dict[str, str] = {
    "00001": "Tokino Sora",
    "00002": "Robocosan",
    "00004": "Aki Rosenthal",
    "00005": "Akai Haato",
    "00006": "Shirakami Fubuki",
    "00007": "Natsuiro Matsuri",
    "00010": "Nakiri Ayame",
    "00011": "Yuzuki Choco",
    "00012": "Oozora Subaru",
    "00013": "AZKi",
    "00014": "Ookami Mio",
    "00015": "Sakura Miko",
    "00016": "Nekomata Okayu",
    "00017": "Inugami Korone",
    "00018": "Hoshimachi Suisei",
    "00019": "Usada Pekora",
    "00021": "Shiranui Flare",
    "00022": "Shirogane Noel",
    "00023": "Houshou Marine",
    "00026": "Tsunomaki Watame",
    "00027": "Tokoyami Towa",
    "00028": "Himemori Luna",
    "00030": "Yukihana Lamy",
    "00031": "Momosuzu Nene",
    "00032": "Shishiro Botan",
    "00034": "Omaru Polka",
    "00035": "La+ Darknesss",
    "00036": "Takane Lui",
    "00037": "Hakui Koyori",
    "00039": "Kazama Iroha",
    "03001": "Ayunda Risu",
    "03002": "Moona Hoshinova",
    "03003": "Airani Iofifteen",
    "03004": "Kureiji Ollie",
    "03005": "Anya Melfissa",
    "03006": "Pavolia Reine",
    "03007": "Vestia Zeta",
    "03008": "Kaela Kovalskia",
    "03009": "Kobo Kanaeru",
    "04001": "Mori Calliope",
    "04002": "Takanashi Kiara",
    "04003": "Ninomae Ina'nis",
    "04007": "IRyS",
    "04010": "Ouro Kronii",
    "04012": "Hakos Baelz",
    "04013": "Shiori Novella",
    "04014": "Koseki Bijou",
    "04015": "Nerissa Ravencroft",
    "04016": "Fuwawa Abyssgard",
    "04017": "Mococo Abyssgard",
    "06002": "Otonose Kanade",
    "06003": "Ichijou Ririka",
    "06004": "Juufuutei Raden",
    "06005": "Todoroki Hajime",
}

_WIN_RESERVED_NAMES: frozenset[str] = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
)
_THUMB_MAX_BYTES = 5 * 1024 * 1024


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """使用同目录临时文件 + os.replace() 原子落盘，避免中途崩溃或中文路径写坏文件。"""
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _strict_int(val: Any, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        raise ValueError(f"{field_name} 必须为整数，收到 {type(val).__name__}")
    if isinstance(val, float) and not math.isfinite(val):
        raise ValueError(f"{field_name} 非有限数值")
    try:
        return int(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} 无法解析为整数：{val!r}") from exc


def _parse_coord_pairs(raw: Any, field_name: str) -> list[tuple[int, int]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"{field_name} 必须为坐标列表")
    out: list[tuple[int, int]] = []
    for idx, p in enumerate(raw):
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError(f"{field_name}[{idx}] 必须为二元坐标 [col, row]")
        out.append((_strict_int(p[0], f"{field_name}[{idx}][0]"), _strict_int(p[1], f"{field_name}[{idx}][1]")))
    return out


def _sanitize_thumb_id(card_id: str) -> str:
    safe_id = re.sub(r"[^0-9A-Za-z_-]+", "_", (card_id or "").strip()).strip("_-")[:80]
    if not safe_id:
        return ""
    if safe_id.upper() in _WIN_RESERVED_NAMES:
        safe_id = f"card_{safe_id}"
    return safe_id


_CARD_THUMB_ID_RE = re.compile(r"img_card_thumb_((\d{5})-(\d+)-[a-z]+-\d+-\d+)", re.IGNORECASE)
_CARD_ID_FULL_RE = re.compile(r"(\d{5})-(\d+)-[a-z]+-\d+-\d+", re.IGNORECASE)


def _extract_card_id_parts(card_id: str, card_url: str) -> tuple[str, str, int]:
    """从 card_id 或 card_url 提取 (card_id, char_id, rarity)，同时支持 5★ (-uniq-) 与 4★/3★ (-cmmn-)。"""
    cid = (card_id or "").strip()
    m = _CARD_ID_FULL_RE.fullmatch(cid)
    if m:
        return cid, m.group(1), int(m.group(2))
    mu = _CARD_THUMB_ID_RE.search(card_url or "")
    if mu:
        return mu.group(1), mu.group(2), int(mu.group(3))
    m_pre = re.match(r"(\d{5})-", cid)
    return cid, (m_pre.group(1) if m_pre else ""), 0


def _connect_card_name_matches(ocr_items: list[Any], target_name: str, roi: Rect = (700, 40, 575, 180)) -> bool:
    """用顶部预览区 OCR 文字核对当前选中连结卡标题是否匹配目标卡名（用于觉醒/开花换图后的稳健兜底）。"""
    import unicodedata
    from difflib import SequenceMatcher

    def _norm(s: str) -> str:
        s = unicodedata.normalize("NFKC", str(s or "")).lower()
        return re.sub(r"[\s!！?？♪♡♥★☆・·~～—\-_.,，。:：;；/\\()（）\[\]【】「」『』'\"`]+", "", s)

    want = _norm(target_name)
    if len(want) < 2:
        return False
    texts = [_norm(it.text) for it in ocr_items if in_roi(it, roi) and _norm(it.text)]
    if not texts:
        return False
    joined = "".join(texts)
    if want in joined:
        return True
    for t in texts:
        if len(t) >= 2 and (want in t or (len(t) >= 4 and t in want)):
            return True
        if len(t) >= 3 and SequenceMatcher(None, want, t).ratio() >= 0.72:
            return True
    # 长标题可能被 OCR 折行拆成两段，整体滑动窗口比对
    if len(joined) >= len(want):
        best_r = max(
            SequenceMatcher(None, want, joined[i : i + len(want)]).ratio()
            for i in range(0, len(joined) - len(want) + 1)
        )
        if best_r >= 0.72:
            return True
    return False


@dataclass
class ConnectCardSlot:
    """单个连结槽位（(0,0)、(-7,0)、(7,0)、(0,-7)）计划装备的连结卡信息。"""

    col: int
    row: int
    card_id: str = ""
    card_name: str = ""
    owner_member: str = ""
    char_id: str = ""
    rarity: int = 0
    bloom: int = 0
    card_url: str = ""

    def resolved_owner(self) -> str:
        if self.owner_member:
            return canonical_member_name(self.owner_member)
        cid = self.char_id
        if not cid:
            _, cid, _ = _extract_card_id_parts(self.card_id, self.card_url)
        return HOLOMEM_CHAR_ID.get(cid, "")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"slot": [int(self.col), int(self.row)]}
        if self.card_id:
            d["card_id"] = self.card_id
        if self.card_name:
            d["card_name"] = self.card_name
        owner = self.resolved_owner()
        if owner:
            d["owner_member"] = owner
        if self.char_id:
            d["char_id"] = self.char_id
        if self.rarity:
            d["rarity"] = int(self.rarity)
        if self.bloom:
            d["bloom"] = int(self.bloom)
        if self.card_url:
            d["card_url"] = self.card_url
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConnectCardSlot:
        if not isinstance(data, dict):
            raise ValueError("connect_card 条目必须为对象")
        slot = data.get("slot")
        if slot is not None:
            if not isinstance(slot, (list, tuple)) or len(slot) != 2:
                raise ValueError("connect_card.slot 必须为二元坐标 [col, row]")
            col = _strict_int(slot[0], "connect_card.slot[0]")
            row = _strict_int(slot[1], "connect_card.slot[1]")
        else:
            col = _strict_int(data.get("col", 0), "connect_card.col")
            row = _strict_int(data.get("row", 0), "connect_card.row")
        cid = str(data.get("char_id", "") or "").strip()
        card_id = str(data.get("card_id", "") or "").strip()
        card_url = str(data.get("card_url", "") or "").strip()
        ext_id, ext_char, ext_rar = _extract_card_id_parts(card_id, card_url)
        if not card_id and ext_id:
            card_id = ext_id
        if not cid and ext_char:
            cid = ext_char
        owner = str(data.get("owner_member", "") or "").strip() or HOLOMEM_CHAR_ID.get(cid, "")
        rarity = _strict_int(data.get("rarity", 0) if data.get("rarity") is not None else 0, "connect_card.rarity")
        if not rarity and ext_rar:
            rarity = ext_rar
        bloom = _strict_int(data.get("bloom", 0) if data.get("bloom") is not None else 0, "connect_card.bloom")
        return cls(
            col=col,
            row=row,
            card_id=card_id,
            card_name=str(data.get("card_name", "") or "").strip(),
            owner_member=owner,
            char_id=cid,
            rarity=rarity,
            bloom=bloom,
            card_url=card_url,
        )


def _java_bytes_to_pybytes(raw: Any) -> bytes:
    """将 Chaquopy Java byte[]（有符号 -128..127）或标准字节缓冲无损转为 Python bytes。"""
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw)
    if isinstance(raw, memoryview):
        return raw.tobytes()
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.int8:
            return raw.view(np.uint8).tobytes()
        return raw.astype(np.uint8, copy=False).tobytes()
    try:
        return np.frombuffer(raw, dtype=np.uint8).tobytes()
    except (TypeError, ValueError):
        pass
    try:
        arr = np.asarray(raw)
        if arr.dtype == np.int8:
            return arr.view(np.uint8).tobytes()
    except Exception:
        pass
    return bytes(int(b) & 0xFF for b in raw)


def _decode_image_bytes_with_png(payload: bytes) -> tuple[np.ndarray | None, bytes | None]:
    if not payload:
        return None, None
    img = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if isinstance(img, np.ndarray) and img.size > 0:
        return img, None
    try:
        from android.graphics import Bitmap, BitmapFactory  # type: ignore[import-not-found]
        from java.io import ByteArrayOutputStream  # type: ignore[import-not-found]

        bmp = BitmapFactory.decodeByteArray(payload, 0, len(payload))
        if bmp is None:
            return None, None
        try:
            baos = ByteArrayOutputStream()
            ok = bmp.compress(Bitmap.CompressFormat.PNG, 100, baos)
            if not ok:
                return None, None
            png_bytes = _java_bytes_to_pybytes(baos.toByteArray())
        finally:
            try:
                bmp.recycle()
            except Exception:
                pass
        if not png_bytes:
            return None, None
        img2 = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if isinstance(img2, np.ndarray) and img2.size > 0:
            return img2, png_bytes
    except Exception as exc:
        logger.debug("Android BitmapFactory 回退解码缩略图失败：%s", exc)
    return None, None


def _decode_image_bytes_bgr(payload: bytes) -> np.ndarray | None:
    """将图片字节解码为 BGR 图像；cv2.imdecode 失败时回退 Android BitmapFactory（兼容 Chaquopy 无 libwebp）。"""
    img, _ = _decode_image_bytes_with_png(payload)
    return img


def fetch_connect_card_thumb(
    slot: ConnectCardSlot,
    *,
    cache_dir: str | Path = "data/card_thumbs",
    timeout_s: float = 8.0,
) -> np.ndarray | None:
    """加载或缓存连结卡官方缩略图（禁重定向防 SSRF、限 5MB、校验缓存路径并用 imdecode/BitmapFactory + 原子落盘）。"""
    ext_id, _, _ = _extract_card_id_parts(slot.card_id or "", slot.card_url or "")
    safe_id = _sanitize_thumb_id(slot.card_id or ext_id or "")
    cdir = Path(cache_dir).resolve()
    cache_file: Path | None = None
    if safe_id:
        cand_file = (cdir / f"{safe_id}.png").resolve()
        if cand_file.is_relative_to(cdir):
            cache_file = cand_file
        else:
            logger.warning("拒绝非法连结卡缓存路径：%s", cand_file)
            return None
    if cache_file is not None and cache_file.exists():
        try:
            raw_cached = cache_file.read_bytes()
            if raw_cached:
                img = _decode_image_bytes_bgr(raw_cached)
                if isinstance(img, np.ndarray) and img.size > 0:
                    return img
        except OSError as exc:
            logger.debug("读取连结卡本地缓存失败 (%s)：%s", cache_file, exc)
    url = (slot.card_url or "").strip()
    if not url and safe_id and _CARD_ID_FULL_RE.fullmatch(safe_id):
        url = f"https://cdn.holodori.dev/assets/assetbundles/img_card_thumb_{safe_id}/img_card_thumb_{safe_id}.webp"
    if not url:
        return None
    parsed = urlparse(url)
    if parsed.scheme != "https" or (parsed.hostname or "").lower() not in _CONNECT_CARD_ALLOWED_HOSTS:
        logger.warning("拒绝下载非官方连结卡缩略图地址：%s", url)
        return None
    try:
        with requests.get(url, timeout=timeout_s, allow_redirects=False, stream=True) as resp:
            if resp.status_code != 200:
                logger.warning("下载连结卡缩略图返回非 200 状态码 (%s, HTTP %s)", slot.card_id or url, resp.status_code)
                return None
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > _THUMB_MAX_BYTES:
                    logger.warning("连结卡缩略图超过体积上限 (%d 字节)，已放弃下载：%s", _THUMB_MAX_BYTES, url)
                    return None
                chunks.append(chunk)
            payload = b"".join(chunks)
        if not payload:
            logger.warning("下载连结卡缩略图返回空内容 (%s)", slot.card_id or url)
            return None
        img, png_bytes = _decode_image_bytes_with_png(payload)
        if not isinstance(img, np.ndarray) or img.size == 0:
            logger.warning("解码连结卡缩略图失败 (%s, bytes=%d)：cv2/BitmapFactory 均返回空", slot.card_id or url, len(payload))
            return None
        if cache_file is not None:
            try:
                if png_bytes:
                    _atomic_write_bytes(cache_file, png_bytes)
                else:
                    ok_enc, enc_buf = cv2.imencode(".png", img)
                    if ok_enc:
                        _atomic_write_bytes(cache_file, enc_buf.tobytes())
            except Exception as cache_exc:
                logger.debug("写入连结卡缩略图缓存失败 (%s)：%s", cache_file, cache_exc)
        return img
    except Exception as exc:
        logger.warning("下载或解码连结卡缩略图失败 (%s)：%s", slot.card_id or url, exc)
        return None


def match_connect_card_in_frame(
    frame: np.ndarray,
    card_img: np.ndarray,
    roi: Rect = BOARD_CONNECT_GRID_ROI,
    *,
    card_px_candidates: tuple[int, ...] = (84, 80, 88),
    roi_anchor: str = "right",
) -> tuple[float, int, int] | None:
    """在无畸变等高画布的连结卡选择网格或顶部预览框中做去遮挡中心裁剪模板匹配，返回 (score, cx, cy)。

    - 16:9 下画布恒为 1280x720，返回值与行为 100% 恒等；
    - 宽屏下在无畸变 ``W_720 x 720`` 画布上按 ``roi_anchor``（默认右锚）1:1 原比例匹配，
      避免缩略图横向压扁；当 ``roi_anchor != 'canvas'`` 时将命中中心换算回拉伸设计坐标供 ``nav.tap`` 与 OCR 对齐。
    """
    if frame is None or card_img is None or frame.size == 0 or card_img.size == 0:
        return None
    fh, fw = frame.shape[:2]
    img, _ = _board_canvas_frame(frame)
    ih, iw = img.shape[:2]
    rx, ry, rw, rh = _board_canvas_roi(roi, fw, fh, anchor=roi_anchor)
    sub = img[ry : min(ih, ry + rh), rx : min(iw, rx + rw)]
    if sub.size == 0:
        return None
    ch, cw = card_img.shape[:2]
    # 裁剪内芯区域（避开右上角“已装备于某成员”小头像与底部稀有度色带），实机可稳达 score >= 0.94
    tpl_raw = card_img[int(ch * 0.16) : int(ch * 0.82), int(cw * 0.10) : int(cw * 0.78)]
    if tpl_raw.size == 0:
        return None
    best: tuple[float, float, float] | None = None
    for cpx in card_px_candidates:
        tw = max(16, int(round(cpx * 0.68)))
        th = max(16, int(round(cpx * 0.66)))
        if tw >= sub.shape[1] or th >= sub.shape[0]:
            continue
        tpl = cv2.resize(tpl_raw, (tw, th), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        # 还原到整张卡面中心（内芯左偏 0.06*cpx，竖直居中 0.49*cpx）
        cx_c = rx + ml[0] + tw / 2.0 + cpx * 0.06
        cy_c = ry + ml[1] + th / 2.0 + cpx * 0.01
        if best is None or float(mv) > best[0]:
            best = (float(mv), cx_c, cy_c)
    if best is None:
        return None
    score, cx_c, cy_c = best
    if roi_anchor == "canvas" or not is_wide_aspect(fw, fh):
        return (score, round(cx_c), round(cy_c))
    dx, dy = _board_canvas_to_design(cx_c, cy_c, fw, fh)
    return (score, round(dx), round(dy))


@dataclass
class MemberBoardPlan:
    """单个 Holo 成员的面板重置、解锁与连结卡计划（网格坐标以中心起点为 (0, 0)，向右 col+、向下 row+）。"""

    member: str
    reset_nodes: list[tuple[int, int]] = field(default_factory=list)
    unlock_nodes: list[tuple[int, int]] = field(default_factory=list)
    target_unlocked: list[tuple[int, int]] = field(default_factory=list)
    arm_colors: dict[str, str] = field(default_factory=dict)
    points_spent: int | None = None
    points_total: int | None = None
    points_remaining: int | None = None
    connect_cards: list[ConnectCardSlot] = field(default_factory=list)
    source_image: str = ""
    grid_origin: tuple[float, float] | None = None
    grid_step: float = 0.0
    outer_sockets_known: bool = False
    materials_needed: dict[str, int] = field(default_factory=dict)
    materials_refunded: dict[str, int] = field(default_factory=dict)

    def expected_points_remaining(self) -> int | None:
        if self.points_remaining is not None:
            return int(self.points_remaining)
        if self.points_total is not None and self.points_spent is not None:
            return int(self.points_total) - int(self.points_spent)
        return None

    def expected_unlocked_count_range(self) -> tuple[int, int] | None:
        """根据 target_unlocked 推算游戏内右下角「解锁数」的合法闭区间 (min_u, max_u)。

        游戏内计数规则：
        - 中心原点 ``(0, 0)`` 绝不计入解锁数（即使放了连结卡也不计）；
        - 普通属性格每解锁 1 格计 +1；
        - 外圈 3 个连结槽 ``(-7, 0) / (7, 0) / (0, -7)`` 仅在**已解锁（空着或放了连结卡）**时计 +1，
          未解锁（锁住）不计入；且游戏内连结槽无法直接点「前往重置」，仅在内侧父格被重置时才会间接重置。
        """
        if not self.target_unlocked:
            return None
        raw_target = {(int(c), int(r)) for c, r in self.target_unlocked if (int(c), int(r)) != (0, 0)}
        pts = {p for p in raw_target if p not in _CONNECT_SLOT_CELLS}
        stat_n = len(pts)
        unlock_set = {(int(c), int(r)) for c, r in self.unlock_nodes if (int(c), int(r)) != (0, 0)}
        reset_set = {(int(c), int(r)) for c, r in self.reset_nodes if (int(c), int(r)) != (0, 0)}
        card_sockets = {
            (int(cc.col), int(cc.row))
            for cc in self.connect_cards
            if cc.col is not None and cc.row is not None and cc.card_id != "__REMOVE__"
        }
        # 严格按四臂真实树形连通子树判断各外圈连结槽是否被外侧节点必经桥接或原盘面外侧存在重置格，
        # 避免上红臂横向延伸格（如 (-7,-6)/(-7,-8)/(-8,-8)/(7,-8)）跨臂误算成左/右连结槽已解锁！
        def _in_left_outer(c: int, r: int) -> bool:
            return abs(r) <= 3 and (c <= -8 or (c == -7 and r != 0) or (c in (-6, -5) and abs(r) == 3))

        def _in_right_outer(c: int, r: int) -> bool:
            return abs(r) <= 3 and (c >= 8 or (c == 7 and r != 0) or (c in (5, 6) and abs(r) == 3))

        def _in_top_outer(c: int, r: int) -> bool:
            return r <= -8 or (r == -7 and c != 0) or (r == -6 and abs(c) >= 4)

        outer_specs = (
            (
                (-7, 0),
                (-6, 0),
                any(_in_left_outer(c, r) for c, r in pts),
                any(_in_left_outer(c, r) for c, r in reset_set),
            ),
            (
                (7, 0),
                (6, 0),
                any(_in_right_outer(c, r) for c, r in pts),
                any(_in_right_outer(c, r) for c, r in reset_set),
            ),
            (
                (0, -7),
                (0, -6),
                any(_in_top_outer(c, r) for c, r in pts),
                any(_in_top_outer(c, r) for c, r in reset_set),
            ),
        )
        min_outer = 0
        max_outer = 0
        for sock, inward, bridged, outer_reset in outer_specs:
            explicit_unlocked = sock in raw_target or sock in unlock_set or sock in card_sockets
            inward_kept = inward in pts and inward not in reset_set
            if explicit_unlocked or bridged or (inward_kept and outer_reset):
                min_outer += 1
                max_outer += 1
            elif inward not in pts or (sock in reset_set and not inward_kept):
                continue
            elif not self.outer_sockets_known or (sock in reset_set and inward_kept):
                # 兼容旧版未记录「外圈空连结槽是否解锁」或将清空连结卡误写入 reset_nodes 的 JSON：
                # 若内侧父格保留（未间接重置外圈槽），绝不能因为旧 JSON 里 sock in reset_set 就错判成 +0
                max_outer += 1
        return stat_n + min_outer, stat_n + max_outer

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "member": self.member,
            "reset_nodes": [[int(c), int(r)] for c, r in self.reset_nodes],
            "unlock_nodes": [[int(c), int(r)] for c, r in self.unlock_nodes],
        }
        if self.target_unlocked:
            d["target_unlocked"] = [[int(c), int(r)] for c, r in self.target_unlocked]
        if self.arm_colors:
            d["arm_colors"] = dict(self.arm_colors)
        if self.points_spent is not None:
            d["points_spent"] = int(self.points_spent)
        if self.points_total is not None:
            d["points_total"] = int(self.points_total)
        rem = self.expected_points_remaining()
        if rem is not None:
            d["points_remaining"] = int(rem)
        if self.connect_cards:
            d["connect_cards"] = [cc.to_dict() for cc in self.connect_cards]
        if self.source_image:
            d["source_image"] = self.source_image
        if self.grid_origin is not None and self.grid_step > 0:
            d["grid_origin"] = [round(self.grid_origin[0], 2), round(self.grid_origin[1], 2)]
            d["grid_step"] = round(self.grid_step, 3)
        if self.outer_sockets_known:
            d["outer_sockets_known"] = True
        if self.materials_needed:
            mat_need = {
                str(k): int(v)
                for k, v in self.materials_needed.items()
                if str(k) in _BOARD_MAT_VALID_KEYS and not isinstance(v, bool) and int(v) >= 0
            }
            if mat_need:
                d["materials_needed"] = mat_need
        if self.materials_refunded:
            mat_ref = {
                str(k): int(v)
                for k, v in self.materials_refunded.items()
                if str(k) in _BOARD_MAT_VALID_KEYS and not isinstance(v, bool) and int(v) >= 0
            }
            if mat_ref:
                d["materials_refunded"] = mat_ref
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemberBoardPlan:
        if not isinstance(data, dict):
            raise ValueError("成员面板条目必须为对象")
        origin = data.get("grid_origin")
        grid_origin: tuple[float, float] | None = None
        if origin is not None:
            if not isinstance(origin, (list, tuple)) or len(origin) != 2:
                raise ValueError("grid_origin 必须为二元数值列表")
            ox, oy = float(origin[0]), float(origin[1])
            if not (math.isfinite(ox) and math.isfinite(oy)):
                raise ValueError("grid_origin 包含非有限数值")
            grid_origin = (ox, oy)
        raw_ac = data.get("arm_colors")
        if raw_ac is not None and not isinstance(raw_ac, dict):
            raise ValueError("arm_colors 必须为字典")
        arm_colors = {str(k): str(v) for k, v in raw_ac.items()} if isinstance(raw_ac, dict) else {}
        p_spent = _strict_int(data["points_spent"], "points_spent") if data.get("points_spent") is not None else None
        p_total = _strict_int(data["points_total"], "points_total") if data.get("points_total") is not None else None
        p_rem = _strict_int(data["points_remaining"], "points_remaining") if data.get("points_remaining") is not None else None
        if p_rem is None and p_total is not None and p_spent is not None:
            p_rem = p_total - p_spent
        raw_cc = data.get("connect_cards")
        if raw_cc is not None and not isinstance(raw_cc, list):
            raise ValueError("connect_cards 必须为列表")
        connect_cards = [ConnectCardSlot.from_dict(item) for item in (raw_cc or [])]
        raw_step = data.get("grid_step", 0.0)
        if isinstance(raw_step, bool):
            raise ValueError("grid_step 不能为布尔值")
        grid_step = float(raw_step or 0.0)
        if not math.isfinite(grid_step):
            raise ValueError("grid_step 非有限数值")

        def _parse_member_mats(raw_m: Any, field_name: str) -> dict[str, int]:
            if raw_m is None:
                return {}
            if not isinstance(raw_m, dict):
                raise ValueError(f"{field_name} 必须为字典")
            out_m: dict[str, int] = {}
            for mk, mv in raw_m.items():
                mks = str(mk or "").strip()
                if mks not in _BOARD_MAT_VALID_KEYS or mv is None or isinstance(mv, bool):
                    continue
                if isinstance(mv, int):
                    iv = mv
                elif isinstance(mv, float):
                    if not (math.isfinite(mv) and mv.is_integer()):
                        continue
                    iv = int(mv)
                elif isinstance(mv, str):
                    ms = mv.replace(",", "").strip()
                    if not ms or not re.fullmatch(r"-?\d+", ms):
                        continue
                    iv = int(ms)
                else:
                    continue
                if iv < 0:
                    continue
                out_m[mks] = iv
            return out_m

        materials_needed = _parse_member_mats(data.get("materials_needed"), "materials_needed")
        materials_refunded = _parse_member_mats(data.get("materials_refunded"), "materials_refunded")
        return cls(
            member=str(data.get("member", "") or "").strip(),
            reset_nodes=_parse_coord_pairs(data.get("reset_nodes", []), "reset_nodes"),
            unlock_nodes=_parse_coord_pairs(data.get("unlock_nodes", []), "unlock_nodes"),
            target_unlocked=_parse_coord_pairs(data.get("target_unlocked", []), "target_unlocked"),
            arm_colors=arm_colors,
            points_spent=p_spent,
            points_total=p_total,
            points_remaining=p_rem,
            connect_cards=connect_cards,
            source_image=str(data.get("source_image", "") or ""),
            grid_origin=grid_origin,
            grid_step=grid_step,
            outer_sockets_known=bool(data.get("outer_sockets_known", False)),
            materials_needed=materials_needed,
            materials_refunded=materials_refunded,
        )


# 9 种面板养成方块/核心材料（顺序与游戏内「持有物品 → 养成」页完全一致，便于逐个核对）
BOARD_MATERIAL_SPECS: tuple[tuple[str, str, str], ...] = (
    ("red_cube", "skill-tree-leader-1", "红方块"),
    ("red_core", "skill-tree-leader-2", "红核心"),
    ("red_star", "skill-tree-leader-3", "红星方块"),
    ("blue_cube", "skill-tree-card-1", "蓝方块"),
    ("blue_core", "skill-tree-card-2", "蓝核心"),
    ("yellow_cube", "skill-tree-content-1", "黄方块"),
    ("yellow_core", "skill-tree-content-2", "黄核心"),
    ("green_cube", "skill-tree-allmember-1", "绿方块"),
    ("green_core", "skill-tree-allmember-2", "绿核心"),
)
_BOARD_MAT_SLUG_TO_KEY: dict[str, str] = {slug: key for key, slug, _ in BOARD_MATERIAL_SPECS}
_BOARD_MAT_VALID_KEYS: frozenset[str] = frozenset(key for key, _, _ in BOARD_MATERIAL_SPECS)


def normalize_board_materials(raw: Any) -> dict[str, Any]:
    """规范化 holodori.best 提取的 9 种方块材料（初始/消耗/退还），并自动计算预计调整后剩余数量。"""
    if not isinstance(raw, dict):
        return {}

    def _parse_bucket(src: Any) -> dict[str, int]:
        out: dict[str, int] = {}
        if not isinstance(src, dict):
            return out
        for k, v in src.items():
            ks = str(k or "").strip()
            canon_k = ks if ks in _BOARD_MAT_VALID_KEYS else _BOARD_MAT_SLUG_TO_KEY.get(ks, "")
            if not canon_k or v is None or isinstance(v, bool):
                continue
            try:
                if isinstance(v, str):
                    v_clean = v.replace(",", "").strip()
                    if not v_clean:
                        continue
                    iv = int(float(v_clean))
                else:
                    iv = int(v)
            except (TypeError, ValueError):
                continue
            out[canon_k] = iv
        return out

    initial = _parse_bucket(raw.get("initial"))
    needed = _parse_bucket(raw.get("needed") if raw.get("needed") is not None else raw.get("bought"))
    refunded = _parse_bucket(raw.get("refunded"))
    if not initial and not needed and not refunded:
        return {}

    net: dict[str, int] = {}
    remaining: dict[str, int] = {}
    for key, _, _ in BOARD_MATERIAL_SPECS:
        nd = needed.get(key, 0)
        rf = refunded.get(key, 0)
        if key in needed or key in refunded or key in initial:
            net[key] = rf - nd
        if key in initial:
            remaining[key] = initial[key] + rf - nd

    res: dict[str, Any] = {}
    if initial:
        res["initial"] = initial
    if needed:
        res["needed"] = needed
    if refunded:
        res["refunded"] = refunded
    if net:
        res["net"] = net
    if remaining:
        res["remaining"] = remaining
    return res


def format_board_materials_lines(materials: Any) -> list[str]:
    """按游戏「持有物品 → 养成」顺序格式化 9 种方块预计剩余数量（或净消耗），供 GUI 与日志核对。"""
    norm = normalize_board_materials(materials)
    if not norm:
        return []
    initial: dict[str, int] = norm.get("initial") or {}
    needed: dict[str, int] = norm.get("needed") or {}
    refunded: dict[str, int] = norm.get("refunded") or {}
    remaining: dict[str, int] = norm.get("remaining") or {}
    lines: list[str] = []
    if initial:
        lines.append("【预计调整后剩余方块（顺序对照游戏「持有物品 → 养成」）】")
        for key, _, label in BOARD_MATERIAL_SPECS:
            if key not in initial and key not in needed and key not in refunded:
                continue
            ini = initial.get(key, 0)
            rf = refunded.get(key, 0)
            nd = needed.get(key, 0)
            rem = remaining.get(key, ini + rf - nd)
            warn = " ⚠️不足" if rem < 0 else ""
            lines.append(
                f"  {label:<4s}：初始 {ini:>6,d} + 退还 {rf:>5,d} - 消耗 {nd:>5,d} = 预计剩余 {rem:>6,d}{warn}"
            )
    else:
        lines.append("【本次方案方块消耗/退还统计（网页勾选了无限材料，未读取初始库存）】")
        for key, _, label in BOARD_MATERIAL_SPECS:
            nd = needed.get(key, 0)
            rf = refunded.get(key, 0)
            if nd == 0 and rf == 0:
                continue
            lines.append(f"  {label:<4s}：退还 +{rf:,d} / 消耗 -{nd:,d}（净变化 {rf - nd:+,d}）")
        lines.append("  提示：在网页取消勾选「假定方块和核心方块数量无限」并填入库存，即可自动算出调整后预计剩余。")
    return lines


@dataclass
class BoardPlan:
    """多成员面板优化计划集合（可序列化为明文 JSON 复用）。"""

    members: list[MemberBoardPlan] = field(default_factory=list)
    version: int = 1
    materials: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"version": self.version, "members": [m.to_dict() for m in self.members]}
        norm_mats = normalize_board_materials(self.materials)
        if norm_mats:
            d["materials"] = norm_mats
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BoardPlan:
        if not isinstance(data, dict):
            raise ValueError("面板 JSON 顶层必须为对象")
        raw_members = data.get("members")
        if raw_members is None and ("reset_nodes" in data or "unlock_nodes" in data or "target_unlocked" in data):
            raw_members = [data]
        if raw_members is None:
            raw_members = []
        if not isinstance(raw_members, list):
            raise ValueError("members 字段必须为列表")
        members = [MemberBoardPlan.from_dict(m) for m in raw_members]
        version = _strict_int(data.get("version", 1), "version")
        materials = normalize_board_materials(data.get("materials"))
        return cls(members=members, version=version, materials=materials)


def load_board_plan_json(path: str | Path) -> BoardPlan:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return BoardPlan.from_dict(data)
    except SetupError:
        raise
    except Exception as exc:
        raise SetupError(f"面板 JSON 文件格式无效（{path}）：{exc}") from exc


def load_board_plan_json_text(text: str) -> BoardPlan:
    """从剪贴板或文本解析多成员面板 JSON 方案（兼容直接拖选 Chrome/Edge 控制台输出时夹带的前缀与 VMxx:1 噪点）。"""
    cleaned = text.lstrip("\ufeff").strip()
    if not cleaned:
        raise SetupError("剪贴板内容为空，请先在 holodori.best 网页执行一键提取脚本。")
    data: Any = None
    last_err: Exception | None = None
    # 依次尝试：1) 原文直接解析；2) 剥离控制台前缀、[holodreams-auto] 标签及 Chrome 拖选夹带的 VM123:1 后提取首个 JSON 对象
    candidates = [cleaned]
    scrubbed = re.sub(r"\s*VM\d+:\d+\s*", " ", cleaned)
    if scrubbed != cleaned:
        candidates.append(scrubbed)
    for cand in candidates:
        try:
            data = json.loads(cand)
            break
        except Exception as e:
            last_err = e
        # 兼容从控制台拖选整行（如 "[holodreams-auto] 面板JSON: {\"version\":2,...}"）或外层引号包裹
        idx = cand.find('{"version"')
        if idx < 0:
            idx = cand.find('{"members"')
        if idx < 0:
            idx = cand.find("{")
        if idx >= 0:
            try:
                data, _ = json.JSONDecoder().raw_decode(cand, idx)
                break
            except Exception as e:
                last_err = e
    if data is None:
        raise SetupError(f"剪贴板内容不是有效的面板 JSON：{last_err}") from last_err
    try:
        plan = BoardPlan.from_dict(data)
    except Exception as exc:
        raise SetupError(f"面板 JSON 字段格式无效：{exc}") from exc
    if not plan.members:
        raise SetupError("JSON 中未包含任何成员面板数据。")
    return plan


def save_board_plan_json(plan: BoardPlan, path: str | Path) -> Path:
    out = Path(path)
    _atomic_write_text(out, json.dumps(plan.to_dict(), ensure_ascii=False, indent=2))
    return out


# 在 holodori.best/tools/optimizer 或 holodori.best/game-data?tab=shares(导入 .hdbest 后) 的浏览器控制台一键提取全部成员精确坐标、剩余点数、连结卡配置与 9 种方块材料预计剩余数量
HOLODORI_BROWSER_EXTRACTOR_JS = r"""(async()=>{const _copy=typeof copy==='function'?copy:null;const wait=ms=>new Promise(r=>setTimeout(r,ms));const bpTab=[...document.querySelectorAll('button,[role="tab"]')].find(el=>/^(面板规划|Board plan)$/i.test((el.textContent||'').trim()));if(bpTab){bpTab.click();await wait(120);}let boards=[...document.querySelectorAll('details.bo-board')];if(!boards.length){for(const det of document.querySelectorAll('details')){if(/面板规划|Board plan/i.test(det.querySelector('summary')?.textContent||'')){det.open=true;await wait(120);}}boards=[...document.querySelectorAll('details.bo-board')];}if(!boards.length){alert('未找到面板规划！请先在 holodori.best 展开优化结果中的「面板规划 / Board plan」后再运行。');return;}const openedAnc=[];for(let p=boards[0].parentElement;p;p=p.parentElement){if(p.tagName==='DETAILS'&&!p.open){p.open=true;openedAnc.push(p);}}if(openedAnc.length)await wait(150);const matMap={'skill-tree-leader-1':'red_cube','skill-tree-leader-2':'red_core','skill-tree-leader-3':'red_star','skill-tree-card-1':'blue_cube','skill-tree-card-2':'blue_core','skill-tree-content-1':'yellow_cube','skill-tree-content-2':'yellow_core','skill-tree-allmember-1':'green_cube','skill-tree-allmember-2':'green_core'};const pNum=s=>{const m=String(s||'').replace(/,/g,'').match(/-?\d+/);return m?parseInt(m[0],10):null;};const slugKey=el=>{const src=el?.querySelector('img')?.getAttribute('src')||'';const m=src.match(/img_item_thumb_(skill-tree-[a-z]+-\d)/i);return m?(matMap[m[1].toLowerCase()]||''):'';};const mInit={},mNeed={},mRef={};for(const lab of document.querySelectorAll('.boardopt-mats-grid .boardopt-mat')){const k=slugKey(lab);const inp=lab.querySelector('input.num-input-field,input');const v=inp?pNum(inp.value||inp.getAttribute('aria-valuenow')):null;if(k&&v!==null)mInit[k]=v;}const planEl=boards[0].closest('details.bo-plan')||document.querySelector('details.bo-plan')||document;for(const grp of planEl.querySelectorAll('.bo-totals .bo-chip-group')){const lbl=(grp.querySelector('.bo-chip-label')?.textContent||'').trim();const isRef=/退还|refund/i.test(lbl);const isNeed=/所需材料|materials?\s*needed/i.test(lbl);for(const chip of grp.querySelectorAll('.bo-chip')){const k=slugKey(chip);if(!k)continue;const v=pNum(chip.textContent);if(v===null)continue;if(isRef||(!isNeed&&chip.classList.contains('dim')))mRef[k]=(mRef[k]||0)+v;else mNeed[k]=(mNeed[k]||0)+v;}}const mRem={};for(const k of Object.values(matMap)){if(k in mInit)mRem[k]=mInit[k]+(mRef[k]||0)-(mNeed[k]||0);}const hasMats=Object.keys(mInit).length||Object.keys(mNeed).length||Object.keys(mRef).length;const matsObj=hasMats?{materials:{...(Object.keys(mInit).length?{initial:mInit}:{}),...(Object.keys(mNeed).length?{needed:mNeed}:{}),...(Object.keys(mRef).length?{refunded:mRef}:{}),...(Object.keys(mRem).length?{remaining:mRem}:{})}}:{};const charMap={};for(const bd of boards){const nm=bd.querySelector('summary .bo-board-name')?.textContent?.trim()||'';const ic=bd.querySelector('summary .bo-board-icon')?.getAttribute('src')||'';const cm=ic.match(/img_chr_icon_mini_(\d+)/);if(cm&&nm)charMap[cm[1]]=nm;}const members=[];let totR=0,totU=0,totC=0,totIndR=0;for(const d of boards){const wasOpen=d.open;d.open=true;d.scrollIntoView({block:'center'});let vp=d.querySelector('.board-viewport');for(let t=0;t<50;t++){vp=d.querySelector('.board-viewport');if(vp&&vp.getBoundingClientRect().width>=20&&d.querySelectorAll('.board-layer .board-node').length>0)break;if(t===20&&d.querySelectorAll('.board-layer .board-node').length===0){d.open=false;await wait(60);d.open=true;}await wait(80);}vp=d.querySelector('.board-viewport');if(vp&&vp.getBoundingClientRect().width>=20){const rc=vp.getBoundingClientRect();let prevCnt=-1,sameCnt=0;for(let k=0;k<18;k++){const nc=d.querySelectorAll('.board-layer .board-node').length;if(nc>=156)break;if(nc>=150){sameCnt=(nc===prevCnt)?sameCnt+1:0;if(sameCnt>=3)break;}else sameCnt=0;prevCnt=nc;vp.dispatchEvent(new WheelEvent('wheel',{bubbles:true,cancelable:true,deltaY:2000,clientX:rc.left+rc.width/2,clientY:rc.top+rc.height/2}));await wait(70);}}totIndR+=[...d.querySelectorAll('.bo-list-reset li')].filter(li=>/connect\s*slot|连结/i.test(li.textContent||'')).length;const name=d.querySelector('summary .bo-board-name')?.textContent?.trim()||'';const ptsTxt=d.querySelector('summary .bo-board-pts')?.textContent||'';const pm=ptsTxt.match(/(\d+)\s*\/\s*(\d+)/);const ptsObj=pm?{points_spent:+pm[1],points_total:+pm[2],points_remaining:+pm[2]-+pm[1]}:{};const resets=[],unlocks=[],targetUnlocked=[],connectCards=[],armColors={};for(const b of d.querySelectorAll('.board-layer .board-node')){const c=Math.round((parseFloat(b.style.left)-874)/76),r=Math.round((parseFloat(b.style.top)-1178)/76);if(!Number.isFinite(c)||!Number.isFinite(r))continue;const isSock=!!b.querySelector('img[src*="socket"]')||(c===0&&r===0);if(isSock){const sc=b.querySelector('.board-socket-card');if(sc){const cimg=sc.querySelector('img');const csrc=cimg?.getAttribute('src')||'';const cname=cimg?.getAttribute('alt')?.trim()||'';const idm=csrc.match(/img_card_thumb_((\d{5})-(\d+)-[a-z]+-\d+-\d+)/i);const cardId=idm?idm[1]:'';const charId=idm?idm[2]:'';const rarity=idm?+idm[3]:(+(b.querySelector('img.board-socket-rarity')?.getAttribute('src')?.match(/rarity-(\d+)/)?.[1]||0));const bloom=+(b.querySelector('svg.board-socket-bloom')?.getAttribute('aria-label')||0)||0;connectCards.push({slot:[c,r],card_id:cardId,card_name:cname,char_id:charId,owner_member:charMap[charId]||'',rarity,bloom,card_url:csrc});}if(!(c===0&&r===0)){const isG=b.classList.contains('bo-hl-green'),isLk=!!b.querySelector('img[src*="socket-lock"]');if(isG){unlocks.push([c,r]);targetUnlocked.push([c,r]);}else if(sc||!isLk){targetUnlocked.push([c,r]);}}continue;}const art=b.querySelector('img.board-node-art[src*="node-"]')?.getAttribute('src')||'';const cm=art.match(/node-(red|blue|yellow|green)/i);if(cm){const col=cm[1].toLowerCase();if(c===-1&&r===0)armColors.left=col;else if(c===1&&r===0)armColors.right=col;else if(c===0&&r===-1)armColors.top=col;else if(c===0&&r===1)armColors.bottom=col;}if(b.classList.contains('bo-hl-green')){unlocks.push([c,r]);targetUnlocked.push([c,r]);}else if(b.classList.contains('bo-hl-red')){resets.push([c,r]);}else{if(art&&!/-(dim|off)\./i.test(art)&&!b.querySelector('.board-node-gray'))targetUnlocked.push([c,r]);}}d.open=wasOpen;if(resets.length||unlocks.length||targetUnlocked.length||connectCards.length||pm){members.push({member:name,reset_nodes:resets,unlock_nodes:unlocks,target_unlocked:targetUnlocked,outer_sockets_known:true,...ptsObj,...(connectCards.length?{connect_cards:connectCards}:{}),...(Object.keys(armColors).length?{arm_colors:armColors}:{})});totR+=resets.length;totU+=unlocks.length;totC+=connectCards.length;}}const out=JSON.stringify({version:5,members,...matsObj});window.__HOLO_BOARD_JSON=out;let copied=false;if(members.length){try{if(_copy){_copy(out);copied=true;}}catch(_){}if(!copied){try{await navigator.clipboard.writeText(out);copied=true;}catch(_){}}if(!copied){try{const ta=document.createElement('textarea');ta.value=out;document.body.appendChild(ta);ta.select();copied=document.execCommand('copy');ta.remove();}catch(_){}}}console.log(out);const resetTxt=totIndR>0?`重置 ${totR} (+${totIndR}间接连结槽)`:`重置 ${totR}`;const remTxt=Object.keys(mRem).length?`<div style="font-size:12px;color:#cbd5e1;margin-top:4px;">预计剩余方块：🔴 ${mRem.red_cube??'-'}/${mRem.red_core??'-'}/${mRem.red_star??'-'} ｜ 🔵 ${mRem.blue_cube??'-'}/${mRem.blue_core??'-'} ｜ 🟡 ${mRem.yellow_cube??'-'}/${mRem.yellow_core??'-'} ｜ 🟢 ${mRem.green_cube??'-'}/${mRem.green_core??'-'}</div>`:'';const old=document.getElementById('holodreams-copy-bar');if(old)old.remove();const box=document.createElement('div');box.id='holodreams-copy-bar';box.style.cssText='position:fixed;top:16px;right:16px;z-index:999999;background:#1e293b;color:#fff;padding:12px 16px;border-radius:10px;box-shadow:0 8px 24px rgba(0,0,0,.35);font:14px/1.5 system-ui,sans-serif;max-width:760px;';box.innerHTML=members.length?`<div style="display:flex;align-items:center;gap:10px;"><span>${copied?'✅ 已自动复制':'📋 已提取'} [v5.3] ${members.length} 人（${resetTxt} / 解锁 ${totU} / 连结卡 ${totC}）</span><button id="hd-copy-btn" style="background:#38bdf8;color:#0f172a;border:none;border-radius:6px;padding:6px 12px;font-weight:700;cursor:pointer;">一键复制 JSON</button><button id="hd-close-btn" style="background:transparent;color:#94a3b8;border:none;font-size:18px;cursor:pointer;">×</button></div>${remTxt}`:`<div style="display:flex;align-items:center;gap:10px;"><span style="color:#fca5a5;">⚠️ [v5.3] 未读到格子，请先在左侧滚动并展开「面板规划」再重新运行脚本</span><button id="hd-close-btn" style="background:transparent;color:#94a3b8;border:none;font-size:18px;cursor:pointer;">×</button></div>`;document.body.appendChild(box);const cbtn=box.querySelector('#hd-copy-btn');if(cbtn)cbtn.onclick=async()=>{let ok=false;try{await navigator.clipboard.writeText(out);ok=true;}catch(_){}if(!ok){const ta=document.createElement('textarea');ta.value=out;document.body.appendChild(ta);ta.select();ok=document.execCommand('copy');ta.remove();}cbtn.textContent=ok?'✔ 已复制，去工具粘贴':'复制失败请点控制台右键Copy';cbtn.style.background=ok?'#4ade80':'#f87171';};box.querySelector('#hd-close-btn').onclick=()=>box.remove();})();"""


# ------------------------------------------------------------ 动作压缩（最少点击次数）


def _quadrant_id(c: int, r: int) -> int:
    """按 4 个象限主干区分区域，优先使用上红/下绿臂判定，避免红臂外翼 (-9,-8)/(7,-6) 被误判到左右臂。"""
    if _is_top_red_cell(c, r):
        return 4
    if _is_bottom_green_cell(c, r):
        return 3
    if c > 0:
        return 1
    if c < 0:
        return 2
    return 0


_OUTER_SOCKET_INWARD: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (
    ((7, 0), (6, 0)),
    ((-7, 0), (-6, 0)),
    ((0, -7), (0, -6)),
)


def _effective_kept_with_outer_sockets(
    nodes: set[tuple[int, int]],
    kept_nodes: list[tuple[int, int]] | set[tuple[int, int]] | None,
) -> set[tuple[int, int]]:
    """计算真实已激活的保留集合：仅 (0,0) 永久存在；外圈连结槽仅在已连通保留区且槽位本身不在 nodes 中时才视为已激活。"""
    base_kept: set[tuple[int, int]] = ({(0, 0)} | {(int(c), int(r)) for c, r in (kept_nodes or ())}) - nodes
    for sock, inward in _OUTER_SOCKET_INWARD:
        if sock in nodes:
            continue
        if kept_nodes is not None:
            # 若内侧相邻格 (6,0)/(-6,0)/(0,-6) 或该连结槽任一外侧紧邻格已在保留集中，说明该外圈槽必然已解锁
            if inward in base_kept or any(
                (sock[0] + dx, sock[1] + dy) in base_kept for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            ):
                base_kept.add(sock)
        else:
            # 未提供 kept_nodes 的兼容模式：仅当内侧相邻格不在待处理集合中时，才假设外圈槽可能已解锁
            if inward not in nodes:
                base_kept.add(sock)
    return base_kept


def compute_reset_roots(
    reset_nodes: list[tuple[int, int]],
    *,
    kept_nodes: list[tuple[int, int]] | set[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    """计算需要点击「前往重置」的最少根节点列表。

    游戏内「前往重置」会一次性重置当前节点及其向外延伸的全部子节点；
    连结槽 ``(0,0)/(-7,0)/(7,0)/(0,-7)`` 无法直接点击「前往重置」，因此防御性过滤，
    仅选择真实属性格作为重置根，确保紧邻连结槽外侧的属性格不会被整臂漏重置。
    """
    nodes = {(int(c), int(r)) for c, r in reset_nodes if (int(c), int(r)) not in _CONNECT_SLOT_CELLS}
    if not nodes:
        return []

    # 内侧父格在待重置集合中时，其对应的外圈连结槽会被间接重置（作为连通桥接，不视作保留主轴格）
    indirectly_reset_sockets: set[tuple[int, int]] = {
        sock for sock, inward in _OUTER_SOCKET_INWARD if inward in nodes
    }

    roots_set: set[tuple[int, int]] = set()
    # 1. 直接挂在保留中心 / 已连通的外圈连结槽 / 已知保留节点上的独立分支入口
    kept_anchors: set[tuple[int, int]] = _effective_kept_with_outer_sockets(nodes, kept_nodes)
    for hx, hy in kept_anchors:
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (hx + dx, hy + dy)
            if nb in nodes:
                roots_set.add(nb)

    # 2. 直接挂在保留主轴（c==0 或 r==0）上的更近侧入口分支（如 (-2,±1)、(±1,2)、(0,6)）
    for cx, cy in nodes:
        d0 = abs(cx) + abs(cy)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            qx, qy = cx + dx, cy + dy
            if (
                (qx == 0 or qy == 0)
                and (abs(qx) + abs(qy) < d0)
                and (qx, qy) not in nodes
                and (qx, qy) not in indirectly_reset_sockets
            ):
                roots_set.add((cx, cy))
                break

    # 3. 其余未包含任何已知入口根的孤立 4-连通重置块（经间接重置的外圈连结槽可桥接），取离原点最近格
    walkable = nodes | indirectly_reset_sockets
    visited: set[tuple[int, int]] = set()
    for start in sorted(nodes, key=lambda p: (abs(p[0]) + abs(p[1]), abs(p[1]), abs(p[0]))):
        if start in visited:
            continue
        comp: list[tuple[int, int]] = []
        q: deque[tuple[int, int]] = deque([start])
        visited.add(start)
        while q:
            cx, cy = q.popleft()
            if (cx, cy) in nodes:
                comp.append((cx, cy))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (cx + dx, cy + dy)
                if nb in walkable and nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        if comp and not any(p in roots_set for p in comp):
            root = min(comp, key=lambda p: (abs(p[0]) + abs(p[1]), abs(p[1]), abs(p[0])))
            roots_set.add(root)

    roots = sorted(roots_set, key=lambda p: (abs(p[0]) + abs(p[1]), p[1], p[0]))
    return roots


# 标准 156 格 Holo 成员面板网格骨架（GUI 交互画布展示用，渲染时会自动并入各成员实际坐标）
STANDARD_BOARD_CELLS: frozenset[tuple[int, int]] = frozenset(
    {(0, 0)}
    | {(c, 0) for c in range(-6, 7)}
    | {(0, r) for r in range(-6, 10)}
    | {(-2, -1), (-2, 1), (2, -1), (2, 1), (-1, -2), (1, -2), (-1, 2), (1, 2)}
    | {
        (s * c, r)
        for s in (-1, 1)
        for c, r in (
            (7, 0), (7, -1), (7, -2), (7, -3), (6, -3), (5, -3), (8, -3), (9, -3),
            (7, 1), (7, 2), (7, 3), (6, 3), (5, 3), (8, 3), (9, 3),
            (8, 0), (8, -1), (8, 1), (9, 0), (10, 0), (10, -1), (10, -2), (10, 1), (10, 2),
        )
    }
    | {
        (0, -7), (-1, -7), (-2, -7), (1, -7), (2, -7),
        (0, -8), (0, -9), (0, -10), (0, -11), (0, -12), (0, -13), (0, -14),
        (-1, -12), (1, -12), (-1, -13), (1, -13), (-2, -13), (2, -13), (-1, -14), (1, -14),
    }
    | {(s * c, -8) for s in (-1, 1) for c in range(1, 10)}
    | {
        (s * c, r)
        for s in (-1, 1)
        for c, r in (
            (4, -7), (4, -6), (5, -6), (6, -6), (7, -6),
            (4, -9), (4, -10), (5, -10), (6, -10), (7, -10),
        )
    }
    | {
        (-1, 6), (1, 6),
        (-3, 7), (-2, 7), (-1, 7), (1, 7), (2, 7), (3, 7),
        (-1, 8), (1, 8), (-1, 9), (1, 9), (-1, 10), (1, 10),
    }
)


def get_board_node_state(plan: MemberBoardPlan, cell: tuple[int, int]) -> str:
    """查询单个网格坐标在方案中的状态：``'origin' | 'unlock' | 'reset' | 'kept' | 'locked'``。"""
    pt = (int(cell[0]), int(cell[1]))
    if pt == (0, 0):
        return "origin"
    if pt in plan.unlock_nodes:
        return "unlock"
    if pt in plan.reset_nodes:
        return "reset"
    if pt in plan.target_unlocked:
        return "kept"
    return "locked"


def set_board_node_state(plan: MemberBoardPlan, cell: tuple[int, int], state: str) -> str:
    """修改单个网格坐标在 ``MemberBoardPlan`` 中的状态并保持三个列表一致，返回最终状态。

    ``state`` 支持 ``'locked' | 'unlock' | 'kept' | 'reset' | 'cycle'``。
    """
    pt = (int(cell[0]), int(cell[1]))
    if pt == (0, 0):
        return "origin"
    cur = get_board_node_state(plan, pt)
    if state == "cycle":
        order = ("locked", "unlock", "kept", "reset")
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "unlock"
    else:
        nxt = state
    if nxt not in ("locked", "unlock", "kept", "reset"):
        return cur

    resets = set(plan.reset_nodes)
    unlocks = set(plan.unlock_nodes)
    has_target = bool(plan.target_unlocked)
    targets = set(plan.target_unlocked)

    resets.discard(pt)
    unlocks.discard(pt)
    targets.discard(pt)

    if nxt == "unlock":
        unlocks.add(pt)
        if has_target:
            targets.add(pt)
    elif nxt == "reset":
        resets.add(pt)
    elif nxt == "kept":
        targets.add(pt)

    plan.reset_nodes = sorted(resets)
    plan.unlock_nodes = sorted(unlocks)
    plan.target_unlocked = sorted(targets)
    return nxt


# 所有成员面板完全一致的空白空洞坐标（无节点存在，绝不会成为最短路径旁路）
_KNOWN_EMPTY_BOARD_CELLS: frozenset[tuple[int, int]] = frozenset(
    {
        (s * c, r)
        for s in (-1, 1)
        for c, r in (
            (1, 1), (1, -1), (2, 2), (2, -2),
            (4, 3), (4, -3),
            (8, 2), (8, -2), (9, 1), (9, -1), (9, 2), (9, -2), (10, 3), (10, -3),
        )
    }
    | {(s * c, r) for s in (-1, 1) for c in range(3, 7) for r in (-2, -1, 1, 2)}
    | {(s, r) for s in (-1, 1) for r in (-6, -5, -4, -3, 3, 4, 5)}
)


def _shortest_path_nodes(
    valid_cells: set[tuple[int, int]],
    unlocked: set[tuple[int, int]],
    target: tuple[int, int],
) -> tuple[int | None, set[tuple[int, int]], set[tuple[int, int]]]:
    """在真实面板图 ``valid_cells`` 上计算从当前已解锁集合 ``unlocked`` 到 ``target`` 的全部最短路径。

    返回 ``(dist, all_path_nodes, must_path_nodes)``（不含 ``unlocked`` 中已有节点）：
    - ``all_path_nodes``：任一最短路径经过的所有未解锁格（若全属于目标解锁集，则绝不会误开计划外格子）；
    - ``must_path_nodes``：所有最短路径必经的未解锁格（当 ``all_path_nodes == must_path_nodes`` 时，
      无论游戏内部平局打破规则如何，点一次 ``target`` 解锁的格子集合 100% 唯一确定，绝不漏格）。
    """
    if target in unlocked:
        return 0, set(), set()
    dist: dict[tuple[int, int], int] = {u: 0 for u in unlocked if u in valid_cells}
    ways_from: dict[tuple[int, int], int] = {u: 1 for u in dist}
    q: deque[tuple[int, int]] = deque(dist.keys())
    while q:
        u = q.popleft()
        du = dist[u]
        if target in dist and du >= dist[target]:
            continue
        ux, uy = u
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            v = (ux + dx, uy + dy)
            if v not in valid_cells:
                continue
            if v not in dist:
                dist[v] = du + 1
                ways_from[v] = ways_from[u]
                q.append(v)
            elif dist[v] == du + 1:
                ways_from[v] += ways_from[u]
    if target not in dist:
        return None, set(), set()

    ways_to: dict[tuple[int, int], int] = {target: 1}
    rq: deque[tuple[int, int]] = deque([target])
    all_nodes: set[tuple[int, int]] = {target}
    while rq:
        v = rq.popleft()
        dv = dist[v]
        if dv == 0:
            continue
        vx, vy = v
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            u = (vx + dx, vy + dy)
            if u in dist and dist[u] == dv - 1:
                if u not in ways_to:
                    ways_to[u] = 0
                    if dist[u] > 0:
                        all_nodes.add(u)
                    rq.append(u)
                ways_to[u] += ways_to[v]
    total = ways_from[target]
    must_nodes = {v for v in all_nodes if ways_from[v] * ways_to[v] == total}
    return dist[target], all_nodes, must_nodes


def compute_unlock_targets(
    unlock_nodes: list[tuple[int, int]],
    *,
    fast_path: bool = True,
    kept_nodes: list[tuple[int, int]] | set[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    """计算解锁点击目标序列。

    - ``fast_path=True``：利用游戏内「点击分支末端自动沿最短路径批量解锁（确认 → 决定）」特性，
      基于完整 156 格真实面板图 ``STANDARD_BOARD_CELLS``（全四臂空洞统一识别，红/绿/蓝/黄面板逻辑完全一致）：
      1) 提供 ``kept_nodes`` 时，按连通块逐臂就近做精确顺序最短路径模拟——仅选择「全部最短路径均落在目标解锁集内
         且解锁集合 100% 唯一确定（无平局绕路风险）」的最长路径末端（如红区 ``(0,-14)`` 一键连开 6 格主干、
         ``(-7,-10)`` 一键连开 ``(-6,-10)→(-7,-10)``），确保 100% 不漏格、不误开、不因重排破坏前序路径依赖；
      2) 未提供 ``kept_nodes`` 时，沿完整面板图 BFS 压缩所有无外部旁路的纯链状枝干。
    - ``fast_path=False``：按距中心 (0, 0) 由近到远逐格解锁。
    """
    nodes = {(int(c), int(r)) for c, r in unlock_nodes if (int(c), int(r)) != (0, 0)}
    if not nodes:
        return []
    if not fast_path:
        return sorted(nodes, key=lambda p: (abs(p[0]) + abs(p[1]), p[1], p[0]))

    kept: set[tuple[int, int]] = _effective_kept_with_outer_sockets(nodes, kept_nodes)
    valid_cells: set[tuple[int, int]] = set(STANDARD_BOARD_CELLS) | nodes | kept

    # 精确模式（提供 target_unlocked / kept_nodes）：按连通块分臂就近执行唯一最短路径顺序规划
    if kept_nodes is not None:
        comps: list[set[tuple[int, int]]] = []
        seen: set[tuple[int, int]] = set()
        for start in sorted(nodes, key=lambda p: (abs(p[0]) + abs(p[1]), p[1], p[0])):
            if start in seen:
                continue
            comp: set[tuple[int, int]] = set()
            cq: deque[tuple[int, int]] = deque([start])
            seen.add(start)
            while cq:
                u = cq.popleft()
                comp.add(u)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    v = (u[0] + dx, u[1] + dy)
                    if v in nodes and v not in seen:
                        seen.add(v)
                        cq.append(v)
            comps.append(comp)

        unlocked: set[tuple[int, int]] = set(kept)
        targets: list[tuple[int, int]] = []
        cur: tuple[int, int] = (0, 0)
        cur_arm: int | None = None
        rem_comps = list(comps)

        while rem_comps:
            def _comp_cost(cset: set[tuple[int, int]]) -> tuple[float, int, int, int]:
                best_p = min(cset, key=lambda p: (math.hypot(p[0] - cur[0], p[1] - cur[1]), abs(p[0]) + abs(p[1]), p[1], p[0]))
                arm = _board_arm_group(best_p)
                arm_pen = 0.0 if (cur_arm is None or arm == cur_arm) else 10.0
                return (
                    math.hypot(best_p[0] - cur[0], best_p[1] - cur[1]) + arm_pen,
                    abs(best_p[0]) + abs(best_p[1]),
                    best_p[1],
                    best_p[0],
                )

            comp = min(rem_comps, key=_comp_cost)
            rem_comps.remove(comp)
            comp_rem = set(comp)

            while comp_rem:
                best_t: tuple[int, int] | None = None
                best_key: tuple[int, float, int, int, int] | None = None
                best_gain_set: set[tuple[int, int]] | None = None

                for t in sorted(comp_rem):
                    d, all_n, must_n = _shortest_path_nodes(valid_cells, unlocked, t)
                    if d is None or not all_n.issubset(nodes):
                        continue
                    # 仅选解锁集合 100% 唯一确定的路径，彻底杜绝 2×2/3×3 平局绕路导致漏开中间格
                    if all_n != must_n:
                        continue
                    gain = len(must_n & comp_rem)
                    if gain <= 0:
                        continue
                    travel = math.hypot(t[0] - cur[0], t[1] - cur[1])
                    # 最大化单次批量解锁格数；格数相同时优先选距当前镜头最近格（连点零拖拽）
                    key = (gain, -travel, -(abs(t[0]) + abs(t[1])), -t[1], -t[0])
                    if best_key is None or key > best_key:
                        best_key = key
                        best_t = t
                        best_gain_set = must_n

                if best_t is None:
                    # 兜底：若该连通块与 kept 断开（如手动删改残留），选距原点最近格逐格推进
                    best_t = min(comp_rem, key=lambda p: (abs(p[0]) + abs(p[1]), p[1], p[0]))
                    best_gain_set = {best_t}

                targets.append(best_t)
                unlocked |= best_gain_set
                comp_rem -= best_gain_set
                cur = best_t
                cur_arm = _board_arm_group(best_t)

        return targets

    # 兼容模式（未提供 kept_nodes）：用完整面板图 STANDARD_BOARD_CELLS 替代不完整的黑名单
    dist: dict[tuple[int, int], int] = {}
    q: deque[tuple[int, int]] = deque()
    visited: set[tuple[int, int]] = set()
    for start in sorted(nodes, key=lambda p: (abs(p[0]) + abs(p[1]), p[1], p[0])):
        if start in visited:
            continue
        comp_l: list[tuple[int, int]] = []
        cq_l: deque[tuple[int, int]] = deque([start])
        visited.add(start)
        while cq_l:
            u = cq_l.popleft()
            comp_l.append(u)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v = (u[0] + dx, u[1] + dy)
                if v in nodes and v not in visited:
                    visited.add(v)
                    cq_l.append(v)
        entries: list[tuple[int, int]] = []
        for p in comp_l:
            c, r = p
            d0 = abs(c) + abs(r)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (c + dx, r + dy)
                if nb in kept:
                    entries.append(p)
                    break
                if (
                    nb not in nodes
                    and nb in valid_cells
                    and (nb[0] == 0 or nb[1] == 0)
                    and (abs(nb[0]) + abs(nb[1]) < d0)
                ):
                    entries.append(p)
                    break
        if not entries:
            min_d = min(abs(c) + abs(r) for c, r in comp_l)
            entries = [p for p in comp_l if abs(p[0]) + abs(p[1]) == min_d]
        for p in entries:
            dist[p] = 1
            q.append(p)

    while q:
        u = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            v = (u[0] + dx, u[1] + dy)
            if v in nodes and v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)

    in_deg: dict[tuple[int, int], int] = {p: 0 for p in nodes}
    out_map: dict[tuple[int, int], list[tuple[int, int]]] = {p: [] for p in nodes}
    has_external_shortcut: dict[tuple[int, int], bool] = {}
    for p in nodes:
        c, r = p
        d0 = abs(c) + abs(r)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (c + dx, r + dy)
            if nb in nodes and dist[nb] > dist[p]:
                out_map[p].append(nb)
                in_deg[nb] += 1
        ext = False
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (c + dx, r + dy)
            if nb in nodes or nb not in valid_cells:
                continue
            if abs(nb[0]) + abs(nb[1]) < d0:
                ext = True
                break
        has_external_shortcut[p] = ext

    targets_compat: list[tuple[int, int]] = []
    for p in sorted(nodes, key=lambda q: (dist[q], abs(q[0]) + abs(q[1]), q[1], q[0])):
        outs = out_map[p]
        if not outs:
            targets_compat.append(p)
        elif all(in_deg[nb] >= 2 or has_external_shortcut[nb] for nb in outs):
            targets_compat.append(p)
    if not targets_compat:
        return sorted(nodes, key=lambda p: (abs(p[0]) + abs(p[1]), p[1], p[0]))
    return targets_compat


def _board_arm_group(cell: tuple[int, int]) -> int:
    """将面板坐标按 4 条主臂分组，用于就近排序减少跨象限往返拖拽。"""
    c, r = cell
    if _is_top_red_cell(c, r):
        return 0
    if _is_bottom_green_cell(c, r):
        return 1
    return 2 if c < 0 else 3


def compute_target_outer_frontier(
    target_unlocked: list[tuple[int, int]] | set[tuple[int, int]],
    *,
    excluded: list[tuple[int, int]] | set[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    """计算目标保留集合 ``target_unlocked`` 的树外 4-邻接边界格集合 ``F``（仅含真实属性格，用于点开验真清多开）。"""
    t_set: set[tuple[int, int]] = {
        (int(c), int(r)) for c, r in target_unlocked if (int(c), int(r)) in STANDARD_BOARD_CELLS
    } | {(0, 0)}
    seeds: set[tuple[int, int]] = set(t_set)
    for sock, inward in _OUTER_SOCKET_INWARD:
        if sock in t_set or inward in t_set:
            seeds.add(sock)
    excl: set[tuple[int, int]] = {(int(c), int(r)) for c, r in (excluded or ())}
    frontier_set: set[tuple[int, int]] = set()
    for cx, cy in seeds:
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (cx + dx, cy + dy)
            if (
                nb in STANDARD_BOARD_CELLS
                and nb not in _CONNECT_SLOT_CELLS
                and nb not in t_set
                and nb not in excl
            ):
                frontier_set.add(nb)
    return order_board_targets_nearest(sorted(frontier_set), preserve_prereq_order=False)


def order_board_targets_nearest(
    targets: list[tuple[int, int]],
    *,
    start: tuple[int, int] = (0, 0),
    preserve_prereq_order: bool = False,
) -> list[tuple[int, int]]:
    """按象限聚类 + 贪心最近邻重排点击顺序，让相邻目标原地连点、彻底减少来回跨屏拖拽。

    当 ``preserve_prereq_order=True`` 时（用于解锁序列），若同臂内存在更靠近原点的 4-邻接前置目标，
    保证前置目标先于外侧邻格执行，兼顾 2×2 闭环路径安全。
    """
    remaining = list(dict.fromkeys((int(c), int(r)) for c, r in targets))
    if len(remaining) <= 1:
        return remaining
    ordered: list[tuple[int, int]] = []
    cur = start
    cur_arm: int | None = None
    while remaining:
        rem_set = set(remaining)
        eligible = remaining
        if preserve_prereq_order:
            filtered = [
                p
                for p in remaining
                if not any(
                    (p[0] + dx, p[1] + dy) in rem_set
                    and (abs(p[0] + dx) + abs(p[1] + dy) < abs(p[0]) + abs(p[1]))
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                )
            ]
            if filtered:
                eligible = filtered

        def _cost(p: tuple[int, int]) -> tuple[float, int, int, int]:
            arm = _board_arm_group(p)
            arm_penalty = 0.0 if (cur_arm is None or arm == cur_arm) else 10.0
            dist = math.hypot(p[0] - cur[0], p[1] - cur[1])
            return (dist + arm_penalty, abs(p[0]) + abs(p[1]), p[1], p[0])

        nxt = min(eligible, key=_cost)
        ordered.append(nxt)
        remaining.remove(nxt)
        cur = nxt
        cur_arm = _board_arm_group(nxt)
    return ordered


# ------------------------------------------------------------ holodori.best 截图解析


# 所有 Holo 成员面板中心 (0,0) 周围 90° 完全对称的 21 格核心十字（上下左右各延伸 5 格，无论四象限如何镜像/互换/旋转均完全不变）
_INVARIANT_CROSS_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (0, -1), (0, -2), (0, -3), (0, -4), (0, -5),
    (0, 1), (0, 2), (0, 3), (0, 4), (0, 5),
    (-1, 0), (-2, 0), (-3, 0), (-4, 0), (-5, 0),
    (1, 0), (2, 0), (3, 0), (4, 0), (5, 0),
)


def _board_color_masks(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """提取 holodori.best 面板截图中的「绿色解锁环」与「红色重置×」二值掩膜。

    内置局部背景差分过滤：无论成员主题横幅是红色/橙色/粉色（如樱巫女、Kiara）还是绿色（如 Fauna、Subaru），
    平坦的彩色背景彩带都会被自动扣除，只保留前景高对比度的绿色解锁圈与红色重置×。
    """
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gmask = cv2.inRange(hsv, (48, 52, 62), (96, 255, 255))
    rmask = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 62, 68), (14, 255, 255)),
        cv2.inRange(hsv, (165, 62, 68), (180, 255, 255)),
    )
    # 扣除成员主题彩带背景色：采样画面左右留白处的逐行背景色与中央彩带主色，
    # 无论成员彩带是红/粉/橙（樱巫女、Kiara 等）还是绿（Fauna、Subaru 等），彩带本身及其波浪边界均被精确剔除
    lx0, lx1 = max(2, int(w * 0.02)), max(12, int(w * 0.09))
    rx0, rx1 = min(w - 12, int(w * 0.91)), min(w - 2, int(w * 0.98))
    margins = np.concatenate([img[:, lx0:lx1, :], img[:, rx0:rx1, :]], axis=1)
    row_bg = np.median(margins, axis=1).astype(np.int16)  # (h, 3)
    band_bg = np.median(margins[int(h * 0.40) : int(h * 0.60), :, :].reshape(-1, 3), axis=0).astype(np.int16)
    img16 = img.astype(np.int16)
    d_row = np.max(np.abs(img16 - row_bg[:, None, :]), axis=2)
    d_band = np.max(np.abs(img16 - band_bg[None, None, :]), axis=2)
    fg_mask = (np.minimum(d_row, d_band) >= 18).astype(np.uint8) * 255
    gmask = cv2.bitwise_and(gmask, fg_mask)
    rmask = cv2.bitwise_and(rmask, fg_mask)

    # 屏蔽左上角 Board controls、左下角操作提示、右下角 +/-/全屏按钮
    mt, mb = max(24, round(h * 0.08)), max(24, round(h * 0.08))
    ml, mr = max(60, round(w * 0.11)), max(35, round(w * 0.06))
    for m in (gmask, rmask):
        m[:mt, :] = 0
        m[h - mb :, :] = 0
        m[:, :ml] = 0
        m[:, w - mr :] = 0
    return gmask, rmask


def _estimate_grid_origin_and_step(img: np.ndarray, gmask: np.ndarray, rmask: np.ndarray) -> tuple[float, float, float]:
    """全自动标定 holodori.best 面板截图的中心起点 (ox, oy) 与网格步距 step（支持任意分辨率与缩放）。"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 节点圆形边缘能量图：用 |gx| + min(|gx|, |gy|) 天然抑制背景横条彩带的水平边界干扰，同时突出圆形节点
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    edge = gx + np.minimum(gx, gy)
    # 轻微叠加红/绿环能量（权重不宜过高，防止高饱和度三叉戟支路压过真实中心十字）
    color_boost = ((gmask > 0) | (rmask > 0)).astype(np.float32) * 45.0
    energy = np.clip(edge + color_boost, 0.0, 255.0)
    # 屏蔽四角 UI
    mt, mb = max(24, round(h * 0.08)), max(24, round(h * 0.08))
    ml, mr = max(60, round(w * 0.11)), max(35, round(w * 0.06))
    energy[:mt, :] = 0.0
    energy[h - mb :, :] = 0.0
    energy[:, :ml] = 0.0
    energy[:, w - mr :] = 0.0

    # 用高斯模糊汇聚每个圆形节点的中心能量；粗估脊线使用略大 sigma 将圆形左右边缘汇聚为单一圆心峰
    sigma = max(1.8, h * 0.0045)
    node_map = cv2.GaussianBlur(energy, (0, 0), sigmaX=sigma, sigmaY=sigma)
    sigma_spine = max(4.5, h * 0.009)
    geom_map = cv2.GaussianBlur(np.clip(edge, 0.0, 255.0), (0, 0), sigmaX=sigma_spine, sigmaY=sigma_spine)

    # 1. 粗估中心垂直脊线 ox（使用纯几何边缘图，避免单侧彩色环拉偏中心脊线）
    x_lo, x_hi = int(w * 0.32), int(w * 0.68)
    col_profile = geom_map[mt : h - mb, x_lo:x_hi].sum(axis=0)
    cx_coarse = float(x_lo + int(np.argmax(col_profile)))

    # 2. 在水平中央彩带 y ∈ [0.44h, 0.72h] 粗估水平主轴 oy（避开上方 y≈0.36h 处的三叉戟横杆）
    y_lo, y_hi = int(h * 0.44), int(h * 0.72)
    row_band_l = max(ml, int(cx_coarse - w * 0.16))
    row_band_r = min(w - mr, int(cx_coarse + w * 0.16))
    row_profile = node_map[y_lo:y_hi, row_band_l:row_band_r].sum(axis=1)
    peak_ys: list[float] = []
    for dy in range(2, len(row_profile) - 2):
        v = row_profile[dy]
        if v >= row_profile[dy - 1] and v >= row_profile[dy + 1] and v >= row_profile[dy - 2] and v >= row_profile[dy + 2]:
            peak_ys.append((float(v), float(y_lo + dy)))
    peak_ys.sort(reverse=True)
    cand_oys = [py for _, py in peak_ys[:8]] or [float(y_lo + int(np.argmax(row_profile)))]

    # 3. 联合搜索 (step, ox, oy)，最大化 90° 对称核心十字模板（纯几何对齐，不偏袒特定方向）
    offs = np.array(_INVARIANT_CROSS_OFFSETS, dtype=np.float32)
    half_offs = np.array(
        [
            (0.5, 0), (-0.5, 0), (1.5, 0), (-1.5, 0), (2.5, 0), (-2.5, 0),
            (0, 0.5), (0, -0.5), (0, 1.5), (0, -1.5), (0, 2.5), (0, -2.5),
        ],
        dtype=np.float32,
    )
    step_nom = h * (14.27 / 576.0)
    step_cands = np.linspace(step_nom * 0.72, step_nom * 1.45, 55)
    comb_cr = ((gmask > 0) | (rmask > 0)).astype(np.float32)

    best_score = -1.0
    best_params = (cx_coarse, cand_oys[0], step_nom)
    for oy_c in cand_oys:
        for step in step_cands:
            xs = np.round(cx_coarse + offs[:, 0] * step).astype(int)
            ys = np.round(oy_c + offs[:, 1] * step).astype(int)
            if xs.min() < ml or xs.max() >= w - mr or ys.min() < mt or ys.max() >= h - mb:
                continue
            cross_vals = node_map[ys, xs]
            if float(np.percentile(cross_vals, 25)) < float(node_map.max()) * 0.08:
                continue
            # 额外惩罚：1) 中心十字对角 4 格恒为空白；2) 节点半步间隙能量应低于节点中心（锁定真实步距不飘移）
            diag_x = np.round(cx_coarse + np.array([-1, 1, -1, 1]) * step).astype(int)
            diag_y = np.round(oy_c + np.array([-1, -1, 1, 1]) * step).astype(int)
            diag_pen = float(node_map[diag_y, diag_x].mean()) * 1.6
            hxs = np.round(cx_coarse + half_offs[:, 0] * step).astype(int)
            hys = np.round(oy_c + half_offs[:, 1] * step).astype(int)
            half_pen = float(node_map[hys, hxs].mean()) * 0.85
            score = float(cross_vals.mean()) - diag_pen - half_pen
            if score > best_score:
                best_score = score
                best_params = (cx_coarse, oy_c, float(step))

    # 4. 亚像素精调 (ox, oy, step)，以全图绿色/红色圆环精确居中为目标
    ox0, oy0, st0 = best_params
    r_est = max(4, int(round(st0 * 0.46)))
    yy, xx = np.ogrid[-r_est : r_est + 1, -r_est : r_est + 1]
    dist = np.sqrt(xx * xx + yy * yy)
    ring = ((dist >= st0 * 0.24) & (dist <= st0 * 0.48)).astype(np.float32)
    ring_map = cv2.filter2D(comb_cr, -1, ring)
    ring_hit_min = max(6.0, float(ring.sum()) * 0.22)

    cc, rr = np.meshgrid(np.arange(-10, 11), np.arange(-15, 10))
    fine_best = (-1.0, ox0, oy0, st0)
    for st in np.linspace(st0 - 0.6, st0 + 0.6, 25):
        for dx in np.linspace(-3.0, 3.0, 13):
            ox = ox0 + dx
            gxs = np.round(ox + cc * st).astype(int)
            if gxs.min() < 0 or gxs.max() >= w:
                continue
            for dy in np.linspace(-3.0, 3.0, 13):
                oy = oy0 + dy
                gys = np.round(oy + rr * st).astype(int)
                if gys.min() < 0 or gys.max() >= h:
                    continue
                vals = ring_map[gys, gxs].ravel()
                # 只累加真正命中绿/红圆环的格点（避免稀疏面板上靠缩小 step 蹭到邻格边缘虚增得分）
                hit_vals = vals[vals >= ring_hit_min]
                cxs = np.round(ox + offs[:, 0] * st).astype(int)
                cys = np.round(oy + offs[:, 1] * st).astype(int)
                hxs = np.round(ox + half_offs[:, 0] * st).astype(int)
                hys = np.round(oy + half_offs[:, 1] * st).astype(int)
                sc = float(hit_vals.sum()) + (float(node_map[cys, cxs].mean()) - float(node_map[hys, hxs].mean()) * 0.6) * 6.0
                if sc > fine_best[0]:
                    fine_best = (sc, float(ox), float(oy), float(st))
    _, ox_f, oy_f, st_f = fine_best
    return ox_f, oy_f, st_f


def _guess_member_from_screenshot(img: np.ndarray, source_path: str = "", ocr: Any = None) -> str:
    """优先从文件名猜测成员名；其次尝试识别截图中间横向大水印文字。"""
    if source_path:
        stem = Path(source_path).stem
        canon = canonical_member_name(stem)
        if canon in HOLOMEM_ALIASES:
            return canon
        # 逐词尝试匹配文件名片段
        for tok in re.split(r"[\s_\-—–·,]+", stem):
            if len(tok) >= 2:
                c2 = canonical_member_name(tok)
                if c2 in HOLOMEM_ALIASES:
                    return c2
    if ocr is not None:
        try:
            h, w = img.shape[:2]
            band = img[int(h * 0.34) : int(h * 0.68), :]
            gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
            # 增强水印大字对比度
            clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(gray)
            enh = cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)
            items = ocr.read(enh)
            joined = " ".join(it.text.strip() for it in sorted(items, key=lambda i: i.x))
            canon = canonical_member_name(joined)
            if canon in HOLOMEM_ALIASES:
                return canon
            for it in items:
                c2 = canonical_member_name(it.text)
                if c2 in HOLOMEM_ALIASES:
                    return c2
        except Exception:
            pass
    return ""


def parse_holodori_board_screenshot(
    image: str | Path | np.ndarray,
    *,
    member: str = "",
    ocr: Any = None,
) -> MemberBoardPlan:
    """从 holodori.best 展开后的单个成员面板截图解析出完整的重置/解锁网格坐标。"""
    source_path = ""
    if isinstance(image, (str, Path)):
        source_path = str(image)
        buf = np.fromfile(source_path, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise SetupError(f"无法读取截图文件：{source_path}")
    else:
        img = image

    h, w = img.shape[:2]
    gmask, rmask = _board_color_masks(img)
    ox, oy, step = _estimate_grid_origin_and_step(img, gmask, rmask)

    r_out = max(4, int(round(step * 0.48)))
    yy, xx = np.ogrid[-r_out : r_out + 1, -r_out : r_out + 1]
    dist = np.sqrt(xx * xx + yy * yy)
    ring = ((dist >= step * 0.24) & (dist <= step * 0.48)).astype(np.float32)
    disk = (dist <= step * 0.46).astype(np.float32)
    gs = cv2.filter2D((gmask > 0).astype(np.float32), -1, ring)
    rs = cv2.filter2D((rmask > 0).astype(np.float32), -1, disk)

    # 阈值随网格面积自动缩放，保证 720p / 1080p / 1440p 一致准确
    min_ring_px = max(6.0, float(ring.sum()) * 0.14)
    min_disk_px = max(6.0, float(disk.sum()) * 0.10)

    unlock_nodes: list[tuple[int, int]] = []
    reset_nodes: list[tuple[int, int]] = []
    max_col = int(min(15, max(10, w / max(step, 1.0) / 2)))
    max_row_up = int(min(18, max(14, oy / max(step, 1.0))))
    max_row_dn = int(min(14, max(10, (h - oy) / max(step, 1.0))))

    for r in range(-max_row_up, max_row_dn + 1):
        for c in range(-max_col, max_col + 1):
            if c == 0 and r == 0:
                continue
            px, py = int(round(ox + c * step)), int(round(oy + r * step))
            if px - r_out < 0 or px + r_out >= w or py - r_out < 0 or py + r_out >= h:
                continue
            gv, rv = float(gs[py, px]), float(rs[py, px])
            if gv < min_ring_px and rv < min_disk_px:
                continue
            pg = gmask[py - r_out : py + r_out + 1, px - r_out : px + r_out + 1]
            pr = rmask[py - r_out : py + r_out + 1, px - r_out : px + r_out + 1]
            quads = (
                (slice(0, r_out), slice(0, r_out)),
                (slice(0, r_out), slice(r_out, None)),
                (slice(r_out, None), slice(0, r_out)),
                (slice(r_out, None), slice(r_out, None)),
            )
            gq = sum(int((pg[sl] > 0).any()) for sl in quads)
            rq = sum(int((pr[sl] > 0).any()) for sl in quads)
            if rv >= min_disk_px and rq >= 3 and rv >= gv * 0.7:
                reset_nodes.append((c, r))
            elif gv >= min_ring_px and gq >= 3 and gv > rv:
                unlock_nodes.append((c, r))

    resolved_member = canonical_member_name(member) if member.strip() else _guess_member_from_screenshot(img, source_path, ocr=ocr)
    return MemberBoardPlan(
        member=resolved_member,
        reset_nodes=reset_nodes,
        unlock_nodes=unlock_nodes,
        source_image=source_path,
        grid_origin=(ox, oy),
        grid_step=step,
    )


def render_board_plan_preview(
    image: str | Path | np.ndarray,
    plan: MemberBoardPlan,
    *,
    fast_path: bool = True,
) -> np.ndarray:
    """在原始截图上叠加识别出的原点、重置(红×)、解锁(绿圈)及压缩后的实际点击目标，供用户可视化核对。"""
    if isinstance(image, (str, Path)):
        buf = np.fromfile(str(image), dtype=np.uint8)
        vis = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if vis is None:
            raise SetupError(f"无法读取截图文件：{image}")
    else:
        vis = image.copy()

    if plan.grid_origin is None or plan.grid_step <= 0:
        return vis
    ox, oy = plan.grid_origin
    step = plan.grid_step
    rad = max(4, int(round(step * 0.44)))

    # 原点 (0, 0) 青色十字
    cx0, cy0 = int(round(ox)), int(round(oy))
    cv2.drawMarker(vis, (cx0, cy0), (255, 220, 0), cv2.MARKER_CROSS, rad * 3, 2)

    reset_roots = set(compute_reset_roots(plan.reset_nodes, kept_nodes=plan.target_unlocked or None))
    unlock_targets = set(compute_unlock_targets(plan.unlock_nodes, fast_path=fast_path, kept_nodes=plan.target_unlocked or None))

    for c, r in plan.reset_nodes:
        px, py = int(round(ox + c * step)), int(round(oy + r * step))
        thick = 2 if (c, r) in reset_roots else 1
        cv2.circle(vis, (px, py), rad, (40, 40, 240), thick)
        if (c, r) in reset_roots:
            cv2.circle(vis, (px, py), rad + 3, (0, 140, 255), 2)

    for c, r in plan.unlock_nodes:
        px, py = int(round(ox + c * step)), int(round(oy + r * step))
        thick = 2 if (c, r) in unlock_targets else 1
        cv2.circle(vis, (px, py), rad, (40, 210, 60), thick)
        if (c, r) in unlock_targets:
            cv2.circle(vis, (px, py), rad + 3, (255, 255, 0), 2)

    title = f"{plan.member or 'Unknown'} | Reset: {len(plan.reset_nodes)} ({len(reset_roots)} clicks) | Unlock: {len(plan.unlock_nodes)} ({len(unlock_targets)} clicks)"
    cv2.rectangle(vis, (8, 6), (min(vis.shape[1] - 8, 12 + len(title) * 9), 34), (25, 25, 35), -1)
    cv2.putText(vis, title, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


# ------------------------------------------------------------ 游戏内自动执行器


_CONNECT_SLOT_CELLS: frozenset[tuple[int, int]] = frozenset({(0, 0), (0, -7), (7, 0), (-7, 0)})


def _is_top_red_cell(col: int, row: int) -> bool:
    """判断网格坐标 (col, row) 是否属于上方红色领队区域（领队效果仅存在于该区域）。"""
    return row <= -4 or (row <= -1 and abs(col) <= abs(row))


def _is_bottom_green_cell(col: int, row: int) -> bool:
    """判断网格坐标 (col, row) 是否属于下方绿色全体区域（全体效果位于该区域）。"""
    return row >= 4 or (row >= 1 and abs(col) <= abs(row))


def _card_quadrant_mismatch(
    col: int,
    row: int,
    items: list[Any],
    *,
    frame_size: tuple[int, int] | None = None,
) -> str:
    """核对点开的节点详情卡顶部效果标签是否与目标格 (col, row) 所在象限冲突；一致返回空串，冲突返回原因。"""
    badge_roi: Rect = (720, 120, 380, 110)
    if frame_size is not None:
        badge_roi = _board_ui_roi(badge_roi, frame_size[0], frame_size[1], anchor="right")
    is_leader_card = find(items, "领队效果", badge_roi) is not None
    is_all_card = find(items, "全体效果", badge_roi) is not None
    is_member_card = find(items, "成员效果", badge_roi) is not None or find(items, "乐曲加成", badge_roi) is not None
    if _is_top_red_cell(col, row):
        if is_all_card or is_member_card:
            return "目标为上方领队格，但点到了非领队卡（全体/成员/乐曲）"
    elif _is_bottom_green_cell(col, row):
        if is_leader_card or is_member_card:
            return "目标为下方全体格，但点到了领队/成员卡"
    else:
        if is_leader_card:
            return "目标在左右蓝黄区，但误点到了「领队效果」格"
        if is_all_card:
            return "目标在左右蓝黄区，但误点到了「全体效果」格"
    return ""


def classify_board_cell(frame: np.ndarray, cx: int, cy: int) -> str:
    """在等高 H=720 无畸变洁净面板帧上，纯视觉判定画布坐标 (cx, cy) 处节点的状态：'unlocked' | 'locked' | 'empty'。

    实测区分度极大（红/蓝/绿/黄节点在浅色及高饱和彩带背景上均成立）：
    - 空白背景：edge_mean ≈ 1~4 (< 18)
    - 未解锁格：节点主体为灰白底 + 外缘细彩边（r≈35~40），仅采内环 r∈[22,34] 可完全避开外缘彩边与高饱和彩带渗色：
      hi_sat(S>=120) ≈ 0.00~0.21，p50_S ≈ 15~65，p75_S ≈ 40~95
    - 已解锁格：节点主体为高饱和纯色实心圆，内环 r∈[22,34]：
      hi_sat(S>=120) ≈ 0.56~0.76，p50_S ≈ 136~195，p75_S ≈ 185~205
    """
    img, _ = _board_canvas_frame(frame)
    h, w = img.shape[:2]
    r = 45
    if cx - r < 0 or cx + r >= w or cy - r < 0 or cy + r >= h:
        return "empty"
    patch_bgr = img[cy - r : cy + r + 1, cx - r : cx + r + 1]
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    dist2 = xx * xx + yy * yy
    edge_mean = float((gx + np.minimum(gx, gy))[dist2 <= 44 * 44].mean())
    if edge_mean < 18.0:
        return "empty"
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    # 仅采节点纯内部环 r∈[22,34]，剔除 r∈[35,40] 的未解锁外圈彩边与高饱和彩带渗色；
    # 实测所有未解锁格（含 IRyS 彩带）hi120<=0.11、p75<=49，而远臂大图标已解锁格 hi120>=0.28、p75>=157
    s_ring = hsv[:, :, 1][(dist2 >= 22 * 22) & (dist2 <= 34 * 34)]
    hi_sat_frac = float((s_ring >= 120).mean())
    p75_s = float(np.percentile(s_ring, 75))
    if hi_sat_frac >= 0.22 and p75_s >= 120.0:
        return "unlocked"
    return "locked"


def _board_node_feature(frame: np.ndarray) -> np.ndarray:
    """提取对静态波浪背景与节点解锁变色均免疫的纯结构前景节点特征图（无畸变 W_720 x 720）。

    不使用颜色饱和度：真实解锁/重置会让一整条路径的格子在暗灰与高亮彩色间切换，
    纯几何边缘特征在变色前后保持高度一致，且对水平彩带边界完全免疫。
    """
    img, _ = _board_canvas_frame(frame)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ax = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    ay = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    return np.clip(ax + np.minimum(ax, ay), 0.0, 255.0).astype(np.float32)


def _build_topology_valid_mask(w4: int = 320) -> np.ndarray:
    valid = np.zeros((180, w4), dtype=bool)
    if w4 == 320:
        valid[28:136, 18:298] = True
        valid[:32, :100] = False
        valid[:30, 195:] = False
        valid[:62, 282:] = False
        valid[126:, :135] = False
        valid[126:, 225:] = False
        return valid
    valid[28:136, 18 : max(19, w4 - 22)] = True
    valid[:32, : min(w4, 118)] = False
    valid[:30, max(0, w4 - 125) :] = False
    valid[:62, max(0, w4 - 38) :] = False
    valid[126:, : min(w4, 155)] = False
    valid[126:, max(0, w4 - 95) :] = False
    return valid


def _build_topology_kernel_and_mask() -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[-12:13, -12:13]
    rr = np.hypot(xx, yy)
    ring_k = ((rr >= 4.0) & (rr <= 11.5)).astype(np.float32)
    ring_k /= float(ring_k.sum())
    return ring_k, _build_topology_valid_mask(320)


_TOPOLOGY_RING_KERNEL, _TOPOLOGY_VALID_MASK = _build_topology_kernel_and_mask()


def localize_board_origin_by_topology(
    frame: np.ndarray | None,
    est_ox: float,
    est_oy: float,
    *,
    max_cell_radius: int = 2,
) -> tuple[float, float, float, float, int] | None:
    """利用固定 156 格面板地图 ``STANDARD_BOARD_CELLS`` 几何拓扑在 4× 下采样无畸变图上锁定真实原点 ``(origin_x, origin_y)``。

    返回 ``(best_ox, best_oy, best_score, margin, n_occ)``；输入为无效或纯色帧时返回 ``None``。
    """
    if not isinstance(frame, np.ndarray) or frame.size == 0 or float(np.std(frame)) <= 5.0:
        return None
    img, _ = _board_canvas_frame(frame)
    iw = img.shape[1]
    w4 = max(1, round(iw / 4.0))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.minimum(np.hypot(gx, gy), 180.0) / 180.0
    mag4 = cv2.resize(mag, (w4, 180), interpolation=cv2.INTER_AREA)
    resp = cv2.filter2D(mag4, cv2.CV_32F, _TOPOLOGY_RING_KERNEL, borderType=cv2.BORDER_REPLICATE)

    valid = _TOPOLOGY_VALID_MASK if w4 == 320 else _build_topology_valid_mask(w4)
    step4 = 34
    masked_resp = np.where(valid, resp, 0.0)

    # 阶段 1：34×34 相位折叠锁定亚格子相位
    phase_map = np.zeros((step4, step4), dtype=np.float32)
    for y0 in range(0, 180, step4):
        y1 = min(180, y0 + step4)
        ph_h = y1 - y0
        for x0 in range(0, w4, step4):
            x1 = min(w4, x0 + step4)
            ph_w = x1 - x0
            phase_map[:ph_h, :ph_w] += masked_resp[y0:y1, x0:x1]
    py0, px0 = divmod(int(np.argmax(phase_map)), step4)

    # 阶段 2：在估计原点周围 ±max_cell_radius 格内做整数拓扑评分
    est_ox4 = est_ox / 4.0
    est_oy4 = est_oy / 4.0
    base_ox4 = px0 + int(round((est_ox4 - px0) / step4)) * step4
    base_oy4 = py0 + int(round((est_oy4 - py0) / step4)) * step4

    valid_pts: list[tuple[int, int, float]] = [
        (gx_i, gy_i, float(resp[gy_i, gx_i]))
        for gy_i in range(py0, 180, step4)
        for gx_i in range(px0, w4, step4)
        if valid[gy_i, gx_i]
    ]
    if not valid_pts:
        return None

    best_total = -1e9
    second_total = -1e9
    best_raw = -1e9
    best_ox4 = base_ox4
    best_oy4 = base_oy4
    best_n_occ = 0

    for ir in range(-max_cell_radius, max_cell_radius + 1):
        cand_oy4 = base_oy4 + ir * step4
        for ic in range(-max_cell_radius, max_cell_radius + 1):
            cand_ox4 = base_ox4 + ic * step4
            occ_sum = 0.0
            n_occ = 0
            emp_sum = 0.0
            n_emp = 0
            for gx_i, gy_i, rv in valid_pts:
                c = (gx_i - cand_ox4) // step4
                r = (gy_i - cand_oy4) // step4
                if (c, r) in STANDARD_BOARD_CELLS:
                    occ_sum += rv
                    n_occ += 1
                else:
                    emp_sum += rv
                    n_emp += 1
            if n_occ == 0:
                continue
            occ_mean = occ_sum / n_occ
            emp_mean = (emp_sum / n_emp) if n_emp > 0 else 0.0
            raw_score = (occ_mean - 1.15 * emp_mean) * min(1.0, n_occ / 4.0)
            dist_cells = math.hypot((cand_ox4 - est_ox4) / step4, (cand_oy4 - est_oy4) / step4)
            total_score = raw_score - 0.004 * dist_cells
            if total_score > best_total:
                second_total = best_total
                best_total = total_score
                best_raw = raw_score
                best_ox4 = cand_ox4
                best_oy4 = cand_oy4
                best_n_occ = n_occ
            elif total_score > second_total:
                second_total = total_score

    if best_n_occ == 0:
        return None
    margin = (best_total - second_total) if second_total > -1e8 else best_total

    # 阶段 3：冠军周围 dx4, dy4 ∈ {-1, 0, 1}（1× 下 ±4px）精细微调
    ref_ox4 = best_ox4
    ref_oy4 = best_oy4
    ref_raw = best_raw
    ref_n_occ = best_n_occ
    for dy4 in (-1, 0, 1):
        for dx4 in (-1, 0, 1):
            if dx4 == 0 and dy4 == 0:
                continue
            cand_ox4 = best_ox4 + dx4
            cand_oy4 = best_oy4 + dy4
            px_f = cand_ox4 % step4
            py_f = cand_oy4 % step4
            occ_sum = 0.0
            n_occ = 0
            emp_sum = 0.0
            n_emp = 0
            for gy_i in range(py_f, 180, step4):
                r = (gy_i - cand_oy4) // step4
                for gx_i in range(px_f, w4, step4):
                    if not valid[gy_i, gx_i]:
                        continue
                    c = (gx_i - cand_ox4) // step4
                    rv = float(resp[gy_i, gx_i])
                    if (c, r) in STANDARD_BOARD_CELLS:
                        occ_sum += rv
                        n_occ += 1
                    else:
                        emp_sum += rv
                        n_emp += 1
            if n_occ == 0:
                continue
            occ_mean = occ_sum / n_occ
            emp_mean = (emp_sum / n_emp) if n_emp > 0 else 0.0
            raw_s = (occ_mean - 1.15 * emp_mean) * min(1.0, n_occ / 4.0)
            if raw_s > ref_raw:
                ref_raw = raw_s
                ref_ox4 = cand_ox4
                ref_oy4 = cand_oy4
                ref_n_occ = n_occ

    return float(ref_ox4 * 4.0), float(ref_oy4 * 4.0), float(ref_raw), float(margin), int(ref_n_occ)


def _measure_board_shift(
    before_frame: np.ndarray | None,
    after_frame: np.ndarray | None,
    *,
    expected: tuple[float, float] | None = None,
    tol: float = 95.0,
) -> tuple[float, float] | None:
    """用前景节点特征模板匹配测量前后两帧无遮挡面板的精确位移 (dx, dy)（无畸变 W_720 x 720 画布坐标）。

    采用上/中/下/左/右多紧凑锚块（170px 高），使垂直大位移（±320px）与水平大位移（±720px+）均完全落在搜索区内；
    当提供 ``expected`` 预期位移时，优先在 ``expected ± tol`` 内匹配以彻底杜绝周期性网格（136px）混叠，
    撞边界夹紧导致未达预期位移时再自动回退至 ``[0, expected]`` 区间精确测量真实停位。
    """
    if (
        not isinstance(before_frame, np.ndarray)
        or not isinstance(after_frame, np.ndarray)
        or before_frame.size == 0
        or after_frame.size == 0
    ):
        return None
    fb = _board_node_feature(before_frame)
    fa = _board_node_feature(after_frame)
    if fb.shape != fa.shape:
        return None
    cw = fb.shape[1]
    pad = max(0, cw - 1280)
    half_pad = pad // 2
    bx0, by0, bx1, by1 = 20, 95, cw - 100, 595
    # 若前后两帧在面板主体区域几乎完全静止（撞墙或卡片未打开），直接返回 (0, 0)，杜绝周期格误匹配
    if float(np.mean(np.abs(fb[by0:by1, bx0:bx1] - fa[by0:by1, bx0:bx1]))) < 2.8:
        return 0.0, 0.0
    patches = (
        (480 + half_pad, 105, 280, 170),               # 上中：向下拖 (dy > 0) 最大可测 +320px
        (480 + half_pad, 410, 280, 170),               # 下中：向上拖 (dy < 0) 最大可测 -315px
        (480 + half_pad, 260, 280, 170),               # 正中：中小位移双方向覆盖
        (160, 210, 280, 180),                          # 左侧：向右拖 (dx > 0) 最大可测 +740px+
        (780 + pad, 210, 280, 180),                    # 右侧：向左拖 (dx < 0) 最大可测 -760px-
        (760 + pad, 105, 280, 170),                    # 右上翼补锚：向下拖 (dy > 0) 覆盖 (7,-1)/(8,-1) 达 +320px
        (160, 105, 280, 170),                          # 左上翼补锚：向下拖 (dy > 0) 覆盖 (-7,-1)/(-8,-1) 达 +320px
        (320 + half_pad // 2, 120, 280, 170),          # 左上中补锚
        (180, 405, 280, 170),                          # 左下翼补锚：向上拖 (dy < 0) 覆盖 (-7,1)/(-8,1) 达 -310px
        (680 + half_pad + pad // 4, 405, 280, 170),    # 右下中补锚
        (780 + pad, 405, 280, 170),                    # 右下翼补锚：向上拖 (dy < 0) 覆盖 (7,1)/(8,1) 达 -310px
    )

    def _search_in_ranges(
        dx_lo: float,
        dx_hi: float,
        dy_lo: float,
        dy_hi: float,
        *,
        require_point: tuple[float, float] | None = None,
    ) -> tuple[float, float, float] | None:
        best: tuple[float, float, float] | None = None
        for px0, py0, pw, ph in patches:
            if require_point is not None:
                rx, ry = require_point
                # 仅允许真正能覆盖预期位移（±30px 容差）的锚块参与 expected 匹配，避免被边界截断的块产生假峰
                if px0 + rx < bx0 - 30.0 or px0 + rx + pw > bx1 + 30.0:
                    continue
                if py0 + ry < by0 - 30.0 or py0 + ry + ph > by1 + 30.0:
                    continue
            sx0 = max(bx0, int(math.floor(px0 + dx_lo)))
            sy0 = max(by0, int(math.floor(py0 + dy_lo)))
            sx1 = min(bx1, int(math.ceil(px0 + dx_hi)) + pw)
            sy1 = min(by1, int(math.ceil(py0 + dy_hi)) + ph)
            if sx1 - sx0 < pw or sy1 - sy0 < ph:
                continue
            tmpl = fb[py0 : py0 + ph, px0 : px0 + pw]
            if float(np.std(tmpl)) < 8.0:
                continue
            res = cv2.matchTemplate(fa[sy0:sy1, sx0:sx1], tmpl, cv2.TM_CCOEFF_NORMED)
            _, maxv, _, maxl = cv2.minMaxLoc(res)
            if best is None or maxv > best[0]:
                best = (float(maxv), float(maxl[0] + sx0 - px0), float(maxl[1] + sy0 - py0))
        return best

    if expected is not None:
        ex_dx, ex_dy = expected
        # 1. 同时评估预期位移 ±tol 与原地附近 ±35px：
        #    在地图顶墙 (row=-14)/底墙 (row=9)/侧墙 (col=±10) 时镜头撞墙未动，hit0 会以 0.95+ 完胜
        #    expected 区内的 1 格 (136px) 周期假峰（0.65~0.75），彻底杜绝顶/底/侧墙 1 格周期漂移！
        hit = _search_in_ranges(
            ex_dx - tol, ex_dx + tol, ex_dy - tol, ex_dy + tol, require_point=(ex_dx, ex_dy)
        )
        if hit is None:
            hit = _search_in_ranges(ex_dx - tol, ex_dx + tol, ex_dy - tol, ex_dy + tol)
        hit0 = _search_in_ranges(-35.0, 35.0, -35.0, 35.0)
        if hit0 is not None and hit0[0] >= 0.78 and (hit is None or hit0[0] > hit[0] + 0.08):
            return hit0[1], hit0[2]
        # 2. 若预期区匹配分偏低 (<0.82) 且预期跨度较大，说明可能撞边界半途夹紧，对比 [0, expected] 真实停位
        if hit is not None and hit[0] >= 0.82:
            return hit[1], hit[2]
        pad2 = min(55.0, max(35.0, float(tol)))
        hit2 = _search_in_ranges(
            min(0.0, ex_dx) - pad2,
            max(0.0, ex_dx) + pad2,
            min(0.0, ex_dy) - pad2,
            max(0.0, ex_dy) + pad2,
        )
        if hit2 is not None and hit2[0] >= 0.72 and (hit is None or hit2[0] > hit[0] + 0.08):
            return hit2[1], hit2[2]
        if hit is not None and hit[0] >= 0.65:
            return hit[1], hit[2]
        if hit0 is not None and hit0[0] >= 0.72:
            return hit0[1], hit0[2]
        if hit2 is not None and hit2[0] >= 0.64:
            return hit2[1], hit2[2]
        return None

    max_dx = 760.0 + float(pad)
    hit = _search_in_ranges(-max_dx, max_dx, -340.0, 340.0)
    if hit is None or hit[0] < 0.58:
        return None
    return hit[1], hit[2]


class BoardExecutor:
    """在游戏内「Holo 成员面板」自动执行多成员面板重置与解锁计划。"""

    def __init__(
        self,
        nav: GameNavigator,
        *,
        fast_path: bool = True,
        dry_run: bool = False,
        equip_connect_cards: bool = True,
        skip_if_matched: bool = False,
    ) -> None:
        self.nav = nav
        self.fast_path = fast_path
        self.dry_run = dry_run
        self.equip_connect_cards = equip_connect_cards
        self.skip_if_matched = skip_if_matched
        self.origin_x, self.origin_y = self._default_origin()
        self._camera_synced = False
        self._active_member = ""
        self._pre_card_frame: np.ndarray | None = None
        self._pre_card_cell: tuple[int, int] | None = None
        self._origin_template: np.ndarray | None = None
        self._zoomed_tap_active: bool = False
        self._view_zoomed: bool = False
        self._in_reconcile: bool = False
        self._last_zoomed_cell: tuple[int, int] | None = None
        self._connect_filter_dirty: bool = False
        self._skip_nodes_members: set[str] = set()
        self._skip_nodes_info: dict[str, dict[str, Any]] = {}
        self._insufficient_material_members: set[str] = set()
        self._current_unlock_member: str = ""
        self._reconcile_stop_plan: MemberBoardPlan | None = None
        self._reconcile_early_matched: dict[str, Any] | None = None
        self._last_reset_executed_cells: list[tuple[int, int]] = []
        self._last_reset_had_failure: bool = False
        self._last_reset_node_outcome: str = ""
        self._pan_center_view: bool = False

    def _screen_size(self) -> tuple[int, int]:
        """返回当前画面的真实像素尺寸 ``(w, h)``（优先取最近一帧，其次 ``source.size``，缺省 1280x720）。"""
        frm = getattr(self.nav, "_frame", None)
        if isinstance(frm, np.ndarray) and frm.ndim >= 2 and frm.shape[0] > 0 and frm.shape[1] > 0:
            return int(frm.shape[1]), int(frm.shape[0])
        src = getattr(self.nav, "source", None)
        if src is not None:
            sz = getattr(src, "size", None)
            if isinstance(sz, (tuple, list)) and len(sz) == 2 and int(sz[0]) > 0 and int(sz[1]) > 0:
                return int(sz[0]), int(sz[1])
        return (1280, 720)

    def _canvas_width(self) -> int:
        return _board_canvas_width(*self._screen_size())

    def _default_origin(self) -> tuple[float, float]:
        return _board_default_origin(*self._screen_size())

    def _safe_tap_x(self) -> tuple[float, float]:
        return _board_safe_tap_x(*self._screen_size())

    def _reset_origin_to_default(self) -> None:
        self.origin_x, self.origin_y = self._default_origin()

    def _reset_view_state_after_relogin(self) -> None:
        """跨日/热更新自动重登回主界面后清空所有与当前面板/成员绑定的运行态，防止带着脏状态盲点。"""
        self._reset_origin_to_default()
        self._camera_synced = False
        self._active_member = ""
        self._pre_card_frame = None
        self._pre_card_cell = None
        self._origin_template = None
        self._zoomed_tap_active = False
        self._view_zoomed = False
        self._last_zoomed_cell = None
        self._connect_filter_dirty = False
        self._current_unlock_member = ""
        self._pan_center_view = False

    def _run_with_relogin_retry(
        self,
        label: str,
        fn: Callable[[], _T],
        *,
        max_retries: int = 2,
    ) -> _T:
        """捕获跨日/热更新自动重登异常 ``DateChangeRelogin``，复位面板状态并幂等重试当前成员单元。"""
        retries = 0
        while True:
            try:
                return fn()
            except DateChangeRelogin:
                if self.nav.stop.is_set() or retries >= max_retries:
                    raise
                retries += 1
                self._reset_view_state_after_relogin()
                logger.info(
                    "自动调面板：检测到跨日/热更新自动重登，重置面板视角并重试「%s」（第 %d/%d 次）...",
                    label,
                    retries,
                    max_retries,
                )

    def _ui_point(self, pt16: tuple[float, float], *, anchor: str = "center") -> tuple[int, int]:
        return _board_ui_point(pt16, *self._screen_size(), anchor=anchor)

    def _ui_roi(self, roi16: Rect, *, anchor: str = "center", pad_x: float | None = None) -> Rect:
        return _board_ui_roi(roi16, *self._screen_size(), anchor=anchor, pad_x=pad_x)

    def _canvas_to_px(self, cx_720: float, cy_720: float) -> tuple[int, int]:
        return _board_canvas_to_px(cx_720, cy_720, *self._screen_size())

    def _canvas_to_design_point(self, cx_720: float, cy_720: float) -> tuple[int, int]:
        dx, dy = _board_canvas_to_design(cx_720, cy_720, *self._screen_size())
        return (round(dx), round(dy))

    def _tap_canvas(self, pt_canvas: tuple[float, float], what: str = "") -> None:
        """点击无畸变等高画布坐标：16:9 直接透传，宽屏换算为精确对应的设计坐标发送给 ``nav.tap``。"""
        self.nav.tap(self._canvas_to_design_point(pt_canvas[0], pt_canvas[1]), what)

    def _reset_all_button_point(self, items: list[Any]) -> tuple[int, int]:
        return _board_reset_all_point(items, *self._screen_size())

    def _supports_multitouch_pinch(self) -> bool:
        """仅在真多指触控后端（MuMuTouch / MinitouchTouch / AndroidScrcpyTouch）启用双指捏合，排除 PC 键盘与单指 ADB。"""
        cfg = getattr(self.nav, "cfg", None)
        dev = getattr(cfg, "device", None)
        if str(getattr(dev, "backend", "") or "").lower() == "pc":
            return False
        touch = getattr(self.nav, "touch", None)
        if touch is None:
            return False
        mro_names = {cls.__name__ for cls in type(touch).__mro__}
        if "Win32Touch" in mro_names or "AdbTouch" in mro_names:
            return False
        mod = getattr(type(touch), "__module__", "") or ""
        if mod.startswith("holodreams_auto.device.") and not (
            mro_names & {"MuMuTouch", "MinitouchTouch", "AndroidScrcpyTouch", "AndroidLocalTouch"}
        ):
            return False
        return all(callable(getattr(touch, fn, None)) for fn in ("down", "move", "up", "flush"))

    def _grab_frame_only(self) -> np.ndarray | None:
        """只抓取一帧图像（不跑 RapidOCR），用于拖拽位移测算与稳态等待大幅提速。"""
        grab_fn = getattr(self.nav.source, "grab", None)
        if callable(grab_fn):
            try:
                frame, _ = grab_fn()
                if isinstance(frame, np.ndarray) and frame.size > 0:
                    self.nav._frame = frame
                    return frame
            except Exception:
                pass
        self.nav.look(still_ok=True)
        return self.nav._frame if isinstance(self.nav._frame, np.ndarray) else None

    def _capture_origin_template(self) -> None:
        """在 (0,0) 精确归中于 (W_720/2, 360) 时缓存中心 88x88 头像模板，供双指缩小快速定位使用。"""
        self._view_zoomed = False
        frame = self.nav._frame
        if not isinstance(frame, np.ndarray) or frame.size == 0 or float(np.std(frame)) <= 5.0:
            return
        img, _ = _board_canvas_frame(frame)
        ox_c = round(img.shape[1] * 0.5)
        oy_c = 360
        if ox_c - 44 < 0 or ox_c + 44 > img.shape[1] or oy_c - 44 < 0 or oy_c + 44 > img.shape[0]:
            return
        self._origin_template = img[oy_c - 44 : oy_c + 44, ox_c - 44 : ox_c + 44].copy()

    @staticmethod
    def _pick_empty_pinch_pt(img: np.ndarray | None, cands: tuple[tuple[int, int], ...]) -> tuple[int, int]:
        """在 UI 以外的候选点中挑一处无节点平滑背景点，避免双指捏合落到节点按钮上被 Unity 吞掉第二指。"""
        if img is not None and img.ndim >= 2 and img.shape[0] == 720 and img.shape[1] >= 720:
            ih, iw = img.shape[:2]
            for x, y in cands:
                if classify_board_cell(img, x, y) == "empty":
                    patch = img[max(0, y - 18) : min(ih, y + 18), max(0, x - 18) : min(iw, x + 18)]
                    if patch.size > 0 and float(np.std(patch)) < 22.0:
                        return x, y
        return cands[0]

    @staticmethod
    def _is_safe_zoom_tap(tx: float, ty: float, *, canvas_w: int = 1280) -> bool:
        """检查缩小态目标落点是否完全避开顶栏、底栏与右下角成员头像区域（坐标为等高画布）。"""
        pad = max(0.0, float(canvas_w - 1280))
        if not (85.0 <= tx <= 1190.0 + pad and 105.0 <= ty <= 545.0):
            return False
        if tx < 500.0 + (70.0 if pad > 0.0 else 0.0) and ty > 540.0:
            return False
        if tx > 1015.0 + pad and ty > 515.0:
            return False
        return True

    def _match_origin_zoomed(
        self,
        img: np.ndarray,
        scales: tuple[float, ...] = (0.26, 0.30, 0.34, 0.38, 0.42, 0.48, 0.54, 0.62, 0.72),
    ) -> tuple[float, float, float, float] | None:
        """0.5x 灰度粗搜 + 全分辨率彩色精细搜索中心头像（总耗时 ~30ms，杜绝 1.0x 节点误匹配），返回 (score, scale, ox, oy)。"""
        if self._origin_template is None:
            return None
        use_color = img.ndim == 3 and self._origin_template.ndim == 3 and img.shape[2] == self._origin_template.shape[2]
        img_g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        tpl_g = cv2.cvtColor(self._origin_template, cv2.COLOR_BGR2GRAY) if self._origin_template.ndim == 3 else self._origin_template
        ih, iw = img_g.shape[:2]
        img_half = cv2.resize(img_g, (max(1, iw // 2), max(1, ih // 2)), interpolation=cv2.INTER_AREA)
        best_coarse: tuple[float, float] | None = None
        for sc in scales:
            tw = max(8, int(round(tpl_g.shape[1] * sc * 0.5)))
            th = max(8, int(round(tpl_g.shape[0] * sc * 0.5)))
            if tw >= img_half.shape[1] or th >= img_half.shape[0]:
                continue
            t = cv2.resize(tpl_g, (tw, th), interpolation=cv2.INTER_AREA)
            res = cv2.matchTemplate(img_half, t, cv2.TM_CCOEFF_NORMED)
            _, mv, _, _ = cv2.minMaxLoc(res)
            if best_coarse is None or mv > best_coarse[0]:
                best_coarse = (float(mv), sc)
        if best_coarse is None:
            return None
        sc0 = best_coarse[1]
        fine_scales = sorted({round(sc0 + d * 0.01, 2) for d in range(-3, 4) if 0.25 <= sc0 + d * 0.01 <= 0.78})
        src_fine = img if use_color else img_g
        tpl_fine = self._origin_template if use_color else tpl_g
        best: tuple[float, float, float, float] | None = None
        for sc in fine_scales:
            tw = max(14, int(round(tpl_fine.shape[1] * sc)))
            th = max(14, int(round(tpl_fine.shape[0] * sc)))
            if tw >= src_fine.shape[1] or th >= src_fine.shape[0]:
                continue
            t = cv2.resize(tpl_fine, (tw, th), interpolation=cv2.INTER_AREA)
            res = cv2.matchTemplate(src_fine, t, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            if best is None or mv > best[0]:
                best = (float(mv), sc, float(ml[0] + tw / 2.0), float(ml[1] + th / 2.0))
        return best

    def _pinch_zoom_locate_cell(self, col: int, row: int) -> tuple[int, int] | None:
        """动态避开节点与 UI 做 1~3 次缩小（移动端双指捏合 / PC 端 Ctrl+滚轮）+ 中心头像多尺度匹配，一步直点远距目标。"""
        ctrl_wheel_fn = getattr(getattr(self.nav, "touch", None), "ctrl_wheel", None)
        use_ctrl_wheel = callable(ctrl_wheel_fn)
        use_multitouch = False if use_ctrl_wheel else self._supports_multitouch_pinch()
        if not use_ctrl_wheel and not use_multitouch:
            return None
        if self._origin_template is None or not callable(getattr(self.nav.source, "grab", None)):
            return None
        if not (-10 <= col <= 10 and -8 <= row <= 4) or (col == 0 and row == 0):
            return None
        self._dismiss_node_card()
        w, h = self._screen_size()
        w720 = _board_canvas_width(w, h)
        pad = max(0, w720 - 1280)
        half_pad = pad // 2
        left_cands = ((200, 175), (170, 220), (240, 165), (210, 470), (300, 175), (160, 430), (350, 470))
        right_cands = tuple(
            (x + pad, y) for x, y in ((1080, 450), (1040, 175), (1100, 260), (980, 465), (960, 175), (1100, 420), (880, 470))
        )
        wheel_cands = tuple(
            (x + half_pad, y) for x, y in ((640, 320), (480, 260), (800, 260), (640, 440), (360, 220), (920, 440))
        )
        cur_frame = self._grab_frame_only()
        pinched = False
        best: tuple[float, float, float, float] | None = None
        last_img: np.ndarray | None = None

        for p_idx in range(3):
            if self.nav.stop.is_set():
                if pinched:
                    self._camera_synced = False
                return None
            cur_img = (
                _board_canvas_frame(cur_frame)[0]
                if isinstance(cur_frame, np.ndarray) and cur_frame.size > 0
                else None
            )
            if use_ctrl_wheel:
                wx, wy = self._pick_empty_pinch_pt(cur_img, wheel_cands)
                wheel_steps = 6 if p_idx == 0 else 3
                pwx, pwy = _board_canvas_to_px(wx, wy, w, h)
                ctrl_wheel_fn(pwx, pwy, -120, steps=wheel_steps, interval_s=0.035)
                pinched = True
                self._view_zoomed = True
            else:
                lx, ly = self._pick_empty_pinch_pt(cur_img, left_cands)
                rx, ry = self._pick_empty_pinch_pt(cur_img, right_cands)
                mx, my = (lx + rx) / 2.0, (ly + ry) / 2.0
                down0 = down1 = False
                try:
                    plx, ply = _board_canvas_to_px(lx, ly, w, h)
                    prx, pry = _board_canvas_to_px(rx, ry, w, h)
                    self.nav.touch.down(0, plx, ply)
                    down0 = True
                    self.nav.touch.down(1, prx, pry)
                    down1 = True
                    self.nav.touch.flush()
                    pinched = True
                    self._view_zoomed = True
                    steps = 11
                    for k in range(1, steps + 1):
                        if self.nav.stop.is_set():
                            break
                        self.nav._sleep(0.016)
                        frac = 0.80 * k / steps
                        x0, y0 = _board_canvas_to_px(lx + (mx - lx) * frac, ly + (my - ly) * frac, w, h)
                        x1, y1 = _board_canvas_to_px(rx + (mx - rx) * frac, ry + (my - ry) * frac, w, h)
                        self.nav.touch.move(0, x0, y0)
                        self.nav.touch.move(1, x1, y1)
                        self.nav.touch.flush()
                    self.nav._sleep(0.04)
                finally:
                    if down0:
                        try:
                            self.nav.touch.up(0)
                        except Exception:
                            pass
                    if down1:
                        try:
                            self.nav.touch.up(1)
                        except Exception:
                            pass
                    if down0 or down1:
                        try:
                            self.nav.touch.flush()
                        except Exception:
                            pass
            if self.nav.stop.is_set():
                self._camera_synced = False
                return None
            self.nav._sleep(0.22)
            cur_frame = self._grab_frame_only()
            if cur_frame is None or float(np.std(cur_frame)) <= 5.0:
                self._camera_synced = False
                return None
            last_img, _ = _board_canvas_frame(cur_frame)
            best = self._match_origin_zoomed(last_img)
            if best is not None and best[0] >= 0.85 and best[1] <= 0.72:
                score, sc, ox_z, oy_z = best
                cell_px = BOARD_CELL_PX * sc
                tx = ox_z + col * cell_px
                ty = oy_z + row * cell_px
                if self._is_safe_zoom_tap(tx, ty, canvas_w=last_img.shape[1]):
                    logger.debug(
                        "双指缩小直点 (%d,%d)（第 %d 次捏合）：scale=%.2f (%.1fpx/格, score=%.3f) → (%.0f,%.0f)",
                        col,
                        row,
                        p_idx + 1,
                        sc,
                        cell_px,
                        score,
                        tx,
                        ty,
                    )
                    return round(tx), round(ty)
                # 已缩到近最小倍率（<=0.35）无需继续捏合，跳出后尝试缩小态 1 次平移居中
                if sc <= 0.35:
                    break

        # 若已成功缩小（score>=0.85, scale<=0.72）但因起点偏边导致目标略出屏，缩小态轻拖 1 下再复检即可直点
        if best is not None and best[0] >= 0.85 and best[1] <= 0.72 and last_img is not None and not self.nav.stop.is_set():
            score, sc, ox_z, oy_z = best
            cell_px = BOARD_CELL_PX * sc
            tx = ox_z + col * cell_px
            ty = oy_z + row * cell_px
            def_ox = float(last_img.shape[1]) * 0.5
            dx = max(-420.0, min(420.0, def_ox - tx))
            dy = max(-280.0, min(280.0, 320.0 - ty))
            if math.hypot(dx, dy) >= 60.0:
                pan_cands = tuple((x + half_pad, y) for x, y in ((640, 260), (420, 260), (860, 260), (640, 440)))
                ax, ay = self._pick_empty_pinch_pt(last_img, pan_cands)
                bx = max(140.0, min(float(last_img.shape[1] - 140), ax + dx))
                by = max(140.0, min(520.0, ay + dy))
                down9 = False
                try:
                    pax, pay = _board_canvas_to_px(ax, ay, w, h)
                    self.nav.touch.down(9, pax, pay)
                    down9 = True
                    self.nav.touch.flush()
                    for k in range(1, 11):
                        if self.nav.stop.is_set():
                            break
                        self.nav._sleep(0.016)
                        pmx, pmy = _board_canvas_to_px(ax + (bx - ax) * k / 10.0, ay + (by - ay) * k / 10.0, w, h)
                        self.nav.touch.move(9, pmx, pmy)
                        self.nav.touch.flush()
                    self.nav._sleep(0.06)
                finally:
                    if down9:
                        try:
                            self.nav.touch.up(9)
                            self.nav.touch.flush()
                        except Exception:
                            pass
                if self.nav.stop.is_set():
                    self._camera_synced = False
                    return None
                self.nav._sleep(0.26)
                pan_frame = self._grab_frame_only()
                if pan_frame is not None and float(np.std(pan_frame)) > 5.0:
                    pan_img, _ = _board_canvas_frame(pan_frame)
                    best2 = self._match_origin_zoomed(pan_img, scales=(round(max(0.25, sc - 0.02), 2), sc, round(min(0.75, sc + 0.02), 2)))
                    if best2 is not None and best2[0] >= 0.85:
                        s2, sc2, ox2, oy2 = best2
                        cp2 = BOARD_CELL_PX * sc2
                        tx2 = ox2 + col * cp2
                        ty2 = oy2 + row * cp2
                        if self._is_safe_zoom_tap(tx2, ty2, canvas_w=pan_img.shape[1]):
                            logger.debug(
                                "双指缩小+单次轻拖直点 (%d,%d)：scale=%.2f (%.1fpx/格, score=%.3f) → (%.0f,%.0f)",
                                col,
                                row,
                                sc2,
                                cp2,
                                s2,
                                tx2,
                                ty2,
                            )
                            return round(tx2), round(ty2)

        # 关键安全护栏：已发出捏合手势后若仍未能安全定位，画面可能处于缩放态，必须标失步以触发 1.0x 归中！
        if pinched:
            self._camera_synced = False
        logger.debug(
            "双指缩小定位中心失败（score=%.3f, scale=%.2f），回退至 1.0x 常规平移",
            best[0] if best else 0.0,
            best[1] if best else 0.0,
        )
        return None

    def _is_on_board(self, items: list[Any]) -> bool:
        title_roi = self._ui_roi(TITLE_ROI, anchor="left")
        return (
            find(items, "Holo成员面板", title_roi) is not None
            or find(items, "成员面板", title_roi) is not None
            or (find(items, "面板效果") is not None and find(items, "解锁数") is not None)
        )

    def _is_on_holomem_list(self, items: list[Any]) -> bool:
        if self._is_on_board(items):
            return False
        hm_title_roi = self._ui_roi((60, 10, 320, 100), anchor="left")
        if (
            find(items, "holomem", hm_title_roi) is not None
            or find(items, "重要的伙伴们", hm_title_roi) is not None
        ):
            return True
        tabs_roi = self._ui_roi(BOARD_HOLOMEM_TABS_ROI, anchor="center")
        return find(items, "全部", tabs_roi) is not None and (
            find(items, "hololiveID", tabs_roi) is not None
            or find(items, "hololiveEN", tabs_roi) is not None
            or find(items, "DEV_IS", tabs_roi) is not None
        )

    def _is_on_member_profile(self, items: list[Any]) -> bool:
        if self._is_on_board(items):
            return False
        return find(items, "Holo成员面板") is not None or find(items, "成员面板") is not None

    @staticmethod
    def _has_danger_diamond(items: list[Any]) -> bool:
        joined = "".join(_compact(it.text).lower() for it in items)
        return any(bad in joined for bad in _BOARD_DANGER_WORDS)

    def _current_board_member(self, items: list[Any]) -> str:
        name_roi = self._ui_roi(BOARD_MEMBER_NAME_ROI, anchor="right")
        cands = [it for it in items if in_roi(it, name_roi)]
        cands.sort(key=lambda it: it.x)
        return " ".join(it.text.strip() for it in cands).strip()

    def _current_profile_member(self, items: list[Any]) -> str:
        prof_roi = self._ui_roi(BOARD_PROFILE_NAME_ROI, anchor="left")
        cands = [it for it in items if in_roi(it, prof_roi)]
        cands.sort(key=lambda it: it.x)
        return " ".join(it.text.strip() for it in cands).strip()

    def _read_member_name_crop(self, roi: Rect, *, roi_anchor: str = "right") -> str:
        """对成员名 ROI 做无畸变画布裁剪 + 2.5× 放大留白局部补读，解决生僻字/弧形白字全帧误识或漏字。"""
        frame = getattr(self.nav, "_frame", None)
        ocr = getattr(self.nav, "ocr", None)
        if (
            not isinstance(frame, np.ndarray)
            or frame.size == 0
            or float(np.std(frame)) <= 5.0
            or ocr is None
            or not callable(getattr(ocr, "read", None))
        ):
            return ""
        try:
            fh, fw = frame.shape[:2]
            img, _ = _board_canvas_frame(frame)
            ih, iw = img.shape[:2]
            rx, ry, rw, rh = _board_canvas_roi(roi, fw, fh, anchor=roi_anchor)
            crop = img[max(0, ry) : min(ih, ry + rh), max(0, rx) : min(iw, rx + rw)]
            if crop.size == 0:
                return ""
            big = cv2.resize(crop, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
            padded = cv2.copyMakeBorder(big, 16, 16, 20, 20, cv2.BORDER_REPLICATE)
            crop_items = list(ocr.read(padded) or [])
            if not crop_items:
                return ""
            crop_items.sort(key=lambda it: it.x)
            return " ".join(it.text.strip() for it in crop_items if getattr(it, "text", "").strip()).strip()
        except Exception:
            return ""

    def _snap_origin_by_topology(
        self,
        frame: np.ndarray | None = None,
        *,
        max_cell_radius: int = 2,
    ) -> bool:
        """基于固定 156 格拓扑视觉锁心校准当前 (origin_x, origin_y)，消灭拖拽/关卡累计漂移与跨格错位。"""
        f = frame if frame is not None else getattr(self.nav, "_frame", None)
        res = localize_board_origin_by_topology(f, self.origin_x, self.origin_y, max_cell_radius=max_cell_radius)
        if res is None:
            return False
        ox, oy, score, margin, n_occ = res
        dx = abs(ox - self.origin_x)
        dy = abs(oy - self.origin_y)
        if dx <= 60.0 and dy <= 60.0:
            if score >= 0.16 and n_occ >= 3:
                self.origin_x = ox
                self.origin_y = oy
                return True
            return False
        if score >= 0.18 and margin >= 0.04 and n_occ >= 4:
            logger.info(
                "🧭 [拓扑定位自愈] 视觉对齐修正原点 (%.0f,%.0f) → (%.0f,%.0f)（score=%.3f, margin=%.3f, n=%d）",
                self.origin_x,
                self.origin_y,
                ox,
                oy,
                score,
                margin,
                n_occ,
            )
            self.origin_x = ox
            self.origin_y = oy
            return True
        return False

    def _sync_origin_after_card(self, *, expect_state: str | None = None) -> None:
        """在节点详情卡关闭、恢复无遮挡面板后，用前后洁净帧精确同步原点偏移，并做边界与视觉自检防 1 格周期漂移。"""
        if self._pre_card_frame is None and self._pre_card_cell is None:
            return
        pre_frame = self._pre_card_frame
        pre_cell = self._pre_card_cell
        self._pre_card_frame = None
        self._pre_card_cell = None
        expected: tuple[float, float] | None = None
        def_ox, def_oy = self._default_origin()
        if pre_cell is not None:
            # 节点卡关闭后游戏将该格居中至 (W_720/2, 360) 附近（撞顶/底/侧墙时夹紧在 [0, expected] 之间）
            expected = (
                def_ox - (self.origin_x + pre_cell[0] * BOARD_CELL_PX),
                def_oy - (self.origin_y + pre_cell[1] * BOARD_CELL_PX),
            )
        # 收紧容差至 58px (< 136/2)，兼顾 (580~665) 真实居中与贴墙夹紧，彻底杜绝 ±136px (1 格) 周期假峰
        shift = _measure_board_shift(pre_frame, self.nav._frame, expected=expected, tol=58.0)
        valid_shift = False
        if shift is not None:
            valid_shift = True
            if expected is not None:
                ex_dx, ex_dy = expected
                dx_lo, dx_hi = min(0.0, ex_dx) - 64.0, max(0.0, ex_dx) + 64.0
                dy_lo, dy_hi = min(0.0, ex_dy) - 64.0, max(0.0, ex_dy) + 64.0
                if not (dx_lo <= shift[0] <= dx_hi and dy_lo <= shift[1] <= dy_hi):
                    logger.warning(
                        "卡片关闭后位移越界（measured=(%.0f,%.0f), expected=(%.0f,%.0f)），疑为 1 格周期假峰，标记相机失步",
                        shift[0],
                        shift[1],
                        ex_dx,
                        ex_dy,
                    )
                    valid_shift = False
        if valid_shift and shift is not None:
            new_ox = self.origin_x + shift[0]
            new_oy = self.origin_y + shift[1]
            # 0.3ms 视觉自检：仅拦截落点为「空白无节点区」的真实偏位；
            # 不再比对 locked/unlocked 饱和度（刚解锁 0.7s 时节点中心仍有白色闪光特效，HSV 饱和度低会被误判成 locked 引发大量误报和多余归中）
            cur_f = self.nav._frame
            if (
                pre_cell is not None
                and pre_cell not in _CONNECT_SLOT_CELLS
                and isinstance(cur_f, np.ndarray)
                and cur_f.size > 0
                and float(np.std(cur_f)) > 5.0
            ):
                px = round(new_ox + pre_cell[0] * BOARD_CELL_PX)
                py = round(new_oy + pre_cell[1] * BOARD_CELL_PX)
                pad_c = max(0, self._canvas_width() - 1280)
                tl_x = 390 + (70 if pad_c > 0 else 0)
                if 75 <= px <= 1195 + pad_c and 125 <= py <= 535 and not (px > 1135 + pad_c and py < 225) and not (px < tl_x and py < 120):
                    cls_now = classify_board_cell(cur_f, px, py)
                    if cls_now == "empty":
                        # 若恰逢强白光爆闪瞬间导致边缘对比度暂降，等 0.45s 复查一帧再决定是否标失步
                        self.nav._sleep(0.45)
                        recheck_f = self._grab_frame_only()
                        if isinstance(recheck_f, np.ndarray) and recheck_f.size > 0 and float(np.std(recheck_f)) > 5.0:
                            cls_now = classify_board_cell(recheck_f, px, py)
                    if cls_now == "empty":
                        logger.warning(
                            "卡片关闭后视觉自检异常（格 %s 落点 (%d,%d) 为空白无节点区），标记相机失步防下一格偏位",
                            pre_cell,
                            px,
                            py,
                        )
                        valid_shift = False
            if valid_shift:
                self.origin_x = new_ox
                self.origin_y = new_oy
                self._snap_origin_by_topology(max_cell_radius=2)
                return
        if pre_cell is not None:
            # 模板匹配失效或自检未通过时，先尝试高置信拓扑视觉锁心自愈；仅自愈失败时才标记相机失步触发归中
            est_ox = def_ox - pre_cell[0] * BOARD_CELL_PX
            est_oy = def_oy - pre_cell[1] * BOARD_CELL_PX
            topo = localize_board_origin_by_topology(self.nav._frame, est_ox, est_oy, max_cell_radius=2)
            if topo is not None and topo[2] >= 0.20 and topo[3] >= 0.045 and topo[4] >= 4:
                logger.info(
                    "🧭 [拓扑定位自愈] 卡片关闭后视觉锁心成功 (%.0f,%.0f) → (%.0f,%.0f)（score=%.3f, margin=%.3f, n=%d）",
                    est_ox,
                    est_oy,
                    topo[0],
                    topo[1],
                    topo[2],
                    topo[3],
                    topo[4],
                )
                self.origin_x = topo[0]
                self.origin_y = topo[1]
                self._camera_synced = True
                return
            self.origin_x = est_ox
            self.origin_y = est_oy
            self._camera_synced = False

    def _dismiss_node_card(self, *, expect_state: str | None = None) -> None:
        """若右侧节点详情卡或意外弹窗处于展开状态则安全关闭，等待相机滑行完全静止后同步面板原点。"""
        _, items = self.nav.look(still_ok=True)
        # 若意外弹出全盘重置/解锁确认弹窗，第一时间点弹窗右上角 × 安全关闭，绝不误点确认
        if (
            find(items, "是否重置Holo成员面板") is not None
            or find(items, "是否重置当前选中的格子") is not None
            or find(items, "是否消耗道具进行解锁") is not None
        ):
            self.nav.tap(self._ui_point(BTN_BOARD_MODAL_CLOSE, anchor="center"), "安全关闭意外弹窗")
            self.nav._sleep(0.9)
            _, items = self.nav.look(still_ok=True)
        elif find(items, "是否更换连结") is not None or find(items, "当前正在连结") is not None:
            rep_cancel_roi = self._ui_roi((340, 440, 300, 190), anchor="center")
            cancel_rep = find(items, "算了", rep_cancel_roi) or find(items, "取消", rep_cancel_roi)
            self.nav.tap(
                center(cancel_rep) if cancel_rep is not None else self._ui_point((525, 555), anchor="center"),
                "安全关闭更换连结弹窗",
            )
            self.nav._sleep(0.85)
            _, items = self.nav.look(still_ok=True)
        card_btn_roi = self._ui_roi(BOARD_CARD_BTN_ROI, anchor="right")
        cancel = find(items, "算了", card_btn_roi) or find(items, "取消", card_btn_roi)
        if cancel is not None:
            self._view_zoomed = False
            self.nav.tap(center(cancel), "面板·关闭节点卡")
            # 等待相机回弹静止（优先用轻量帧差检测，无需多等与多跑 OCR）
            self.nav._sleep(0.75)
            prev_f = self._grab_frame_only()
            if prev_f is not None and float(np.std(prev_f)) > 5.0:
                for _ in range(4):
                    self.nav._sleep(0.16)
                    cur_f = self._grab_frame_only()
                    if cur_f is not None and float(np.mean(np.abs(cur_f.astype(np.float32) - prev_f.astype(np.float32)))) < 1.6:
                        break
                    prev_f = cur_f
            else:
                self.nav._sleep(0.45)
                self._grab_frame_only()
        if self._last_zoomed_cell is not None:
            zc, zr = self._last_zoomed_cell
            self._last_zoomed_cell = None
            self._view_zoomed = False
            self._pre_card_frame = None
            self._pre_card_cell = None
            # 缩小直点后游戏自动恢复 1.0x 并以该格为中心；仅最外圈极端边界（|col|>=9 或 row<=-8/row>=6）可能撞墙，
            # |col|<=8 且 -7<=row<=5（如 Nene (-7,-1)/(-8,0)/(-7,1)、Fuwawa (7,1)/(8,0)/(7,-1)）直接保持同步就近点击下一格！
            if abs(zc) <= 8 and -7 <= zr <= 5:
                def_ox, def_oy = self._default_origin()
                self.origin_x = def_ox - zc * BOARD_CELL_PX
                self.origin_y = def_oy - zr * BOARD_CELL_PX
                self._camera_synced = True
            else:
                self._camera_synced = False
            return
        self._sync_origin_after_card(expect_state=expect_state)

    def _ensure_ready_for_member(self, member_name: str = "") -> None:
        prev = getattr(self, "_pending_target_member", "")
        self._pending_target_member = member_name or ""
        try:
            self.ensure_on_board()
        finally:
            self._pending_target_member = prev

    def ensure_on_board(self) -> None:
        """确保当前画面已进入「Holo 成员面板」（携带目标成员时到达 holomem 总览页直接停步，免绕道首位成员面板）。"""
        target_member = str(getattr(self, "_pending_target_member", "") or "").strip()
        screen, items = self.nav.look(still_ok=True)
        if (
            find(items, "是否重置Holo成员面板") is not None
            or find(items, "是否重置当前选中的格子") is not None
            or find(items, "是否消耗道具进行解锁") is not None
        ):
            self.nav.tap(self._ui_point(BTN_BOARD_MODAL_CLOSE, anchor="center"), "安全关闭面板弹窗")
            self.nav._sleep(0.9)
            screen, items = self.nav.look(still_ok=True)
        if self._is_on_board(items):
            self._dismiss_node_card()
            return
        # 若已在成员详情页，直接点「Holo成员面板」（若已知目标成员且当前明确为其他成员，直接返回交由 recenter_member_board 退回 holomem）
        board_btn = find(items, "Holo成员面板") or find(items, "成员面板")
        if board_btn is not None:
            if target_member:
                prof_cur = self._current_profile_member(items)
                if prof_cur and not member_name_matches(prof_cur, target_member):
                    return
            self.nav.tap(center(board_btn), "进入Holo成员面板")
            self.nav._sleep(1.2)
            if self._wait_board_ready(timeout_s=10.0):
                self._reset_origin_to_default()
                self._camera_synced = True
                self._view_zoomed = False
                self._capture_origin_template()
                return
        # 若当前已在 holomem 成员总览页：已知目标成员时直接停留在总览页由 recenter_member_board 选人；否则点首位成员进面板（严禁点 × 退回主界面！）
        if self._is_on_holomem_list(items):
            if target_member:
                return
            self.nav.tap(self._ui_point((512, 260), anchor="center"), "打开首位成员详情")
            self.nav._sleep(1.6)
            for _ in range(5):
                _, items = self.nav.look(still_ok=True)
                if self._is_on_board(items):
                    self._reset_origin_to_default()
                    self._camera_synced = True
                    self._view_zoomed = False
                    self._capture_origin_template()
                    return
                btn = find(items, "Holo成员面板") or find(items, "成员面板")
                if btn is not None:
                    self.nav.tap(center(btn), "打开Holo成员面板")
                    self.nav._sleep(1.2)
                    if self._wait_board_ready(timeout_s=10.0):
                        self._reset_origin_to_default()
                        self._camera_synced = True
                        self._view_zoomed = False
                        self._capture_origin_template()
                        return
                self.nav._sleep(0.8)
            raise SetupError("未能从 holomem 成员总览页进入「Holo 成员面板」，请检查游戏界面后重试")
        # 若手机菜单已展开（可见「holo成员」及菜单项），直接点击进入
        _menu_open = (
            find(items, "持有物品") is not None
            or find(items, "编辑小队") is not None
            or find(items, "道具") is not None
            or find(items, "个人资料") is None
        )
        menu_hm = (find(items, "holo成员") or find(items, "holomem")) if _menu_open else None
        if screen is not Screen.HOME and menu_hm is None:
            if screen is not Screen.UNKNOWN:
                self.nav.go_home(timeout_s=45.0)
            else:
                for _ in range(3):
                    self.nav.tap(self._ui_point(BTN_TOP_CLOSE, anchor="right"), "关闭子页面返回")
                    self.nav._sleep(2.6)
                    screen, items = self.nav.look(still_ok=True)
                    if (
                        screen is Screen.HOME
                        or self._is_on_board(items)
                        or self._is_on_holomem_list(items)
                        or self._is_on_member_profile(items)
                    ):
                        break
                    if (find(items, "holo成员") or find(items, "holomem")) is not None and (
                        find(items, "持有物品") is not None or find(items, "编辑小队") is not None or find(items, "道具") is not None
                    ):
                        break
                if self._is_on_board(items):
                    self._dismiss_node_card()
                    return
                if self._is_on_holomem_list(items) or self._is_on_member_profile(items):
                    self.ensure_on_board()
                    return
                if screen is not Screen.HOME and not (
                    (find(items, "holo成员") or find(items, "holomem")) is not None
                    and (find(items, "持有物品") is not None or find(items, "编辑小队") is not None or find(items, "道具") is not None)
                ):
                    self.nav.ensure_in_game(timeout_s=90.0)
                    self.nav.go_home(timeout_s=60.0)
        # 1. 若手机菜单尚未展开，点击右上角手机菜单 → 等待展开并点击「holo成员」
        _, items = self.nav.look(still_ok=True)
        hm = (
            (find(items, "holo成员") or find(items, "holomem"))
            if (find(items, "持有物品") is not None or find(items, "编辑小队") is not None or find(items, "道具") is not None)
            else None
        )
        if hm is None:
            self.nav.tap(self._ui_point(BTN_HOME_MENU, anchor="right"), "打开菜单")
            for _ in range(4):
                self.nav._sleep(0.9)
                _, items = self.nav.look(still_ok=True)
                hm = find(items, "holo成员") or find(items, "holomem")
                if hm is not None:
                    break
        if hm is None:
            raise SetupError("未在菜单中找到「holo成员」入口")
        self.nav.tap((round(center(hm)[0]), max(40, round(hm.y) - 25)), "进入holo成员")
        on_holomem = False
        deadline_hm = time.monotonic() + 5.5
        for _ in range(13):
            if self.nav.stop.is_set():
                break
            self.nav._sleep(0.45)
            _, items = self.nav.look(still_ok=True)
            if self._is_on_holomem_list(items):
                on_holomem = True
                break
            if time.monotonic() >= deadline_hm:
                break
        if target_member and on_holomem:
            return
        # 2. 进入列表中第一个成员详情页 → 点击「Holo成员面板」
        self.nav.tap(self._ui_point((512, 250), anchor="center"), "打开首位成员详情")
        self.nav._sleep(1.8)
        for _ in range(5):
            _, items = self.nav.look(still_ok=True)
            if self._is_on_board(items):
                self._reset_origin_to_default()
                self._camera_synced = True
                self._capture_origin_template()
                return
            btn = find(items, "Holo成员面板") or find(items, "成员面板")
            if btn is not None:
                self.nav.tap(center(btn), "打开Holo成员面板")
                self.nav._sleep(1.2)
                if self._wait_board_ready(timeout_s=10.0):
                    self._reset_origin_to_default()
                    self._camera_synced = True
                    self._capture_origin_template()
                    return
            self.nav._sleep(0.8)
        raise SetupError("未能进入「Holo 成员面板」，请检查游戏界面后重试")

    def _wait_board_ready(self, timeout_s: float = 8.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not self.nav.stop.is_set():
            _, items = self.nav.look(still_ok=True)
            if self._is_on_board(items):
                # 面板入场缩放动画：先等 0.95s，再用纯抓帧帧差检测静止（比固定死等 1.85s 更快且在卡顿机上更稳）
                self.nav._sleep(0.95)
                prev_f = self._grab_frame_only()
                if prev_f is not None and float(np.std(prev_f)) > 5.0:
                    for _ in range(6):
                        if self.nav.stop.is_set():
                            break
                        self.nav._sleep(0.16)
                        cur_f = self._grab_frame_only()
                        if cur_f is not None and float(np.mean(np.abs(cur_f.astype(np.float32) - prev_f.astype(np.float32)))) < 1.8:
                            break
                        prev_f = cur_f
                else:
                    self.nav._sleep(0.75)
                self.nav.look(still_ok=True)
                return True
            self.nav._sleep(0.45)
        return False

    def _exit_and_reenter_board(self) -> None:
        """退出「Holo 成员面板」至成员详情页后重进，强制游戏将 (0, 0) 精确归中至 (W_720/2, 360)。"""
        self.nav.tap(self._ui_point(BTN_TOP_CLOSE, anchor="right"), "退出面板以归中")
        self.nav._sleep(0.75)
        reentered = False
        used_fallback = False
        retried_close = False
        start_t = time.monotonic()
        deadline = start_t + 7.5
        while time.monotonic() < deadline and not self.nav.stop.is_set():
            _, p_items = self.nav.look(still_ok=True)
            if self._is_on_board(p_items):
                if not retried_close and time.monotonic() - start_t >= 2.2:
                    retried_close = True
                    self.nav.tap(self._ui_point(BTN_TOP_CLOSE, anchor="right"), "退出面板以归中·补点")
                    self.nav._sleep(0.85)
                else:
                    self.nav._sleep(0.45)
                continue
            btn = find(p_items, "Holo成员面板") or find(p_items, "成员面板")
            if btn is not None:
                self.nav.tap(center(btn), "重进面板归中")
                self.nav._sleep(0.70)
                reentered = self._wait_board_ready(timeout_s=10.0)
                break
            self.nav._sleep(0.45)
        if not reentered:
            _, check_items = self.nav.look(still_ok=True)
            if not self._is_on_board(check_items):
                used_fallback = True
                self.ensure_on_board()
                reentered = self._wait_board_ready(timeout_s=10.0)
        is_real_frame = isinstance(self.nav._frame, np.ndarray) and self.nav._frame.size > 0 and float(np.std(self.nav._frame)) > 5.0
        if not reentered and is_real_frame:
            logger.warning("退出重进归中未能离开面板，相机坐标仍视为失步！")
            self._camera_synced = False
            return
        self._reset_origin_to_default()
        self._camera_synced = True
        self._view_zoomed = False
        self._capture_origin_template()
        # 归中后强制复核当前面板成员与 _active_member 一致（避免兜底回首位成员后误改别人面板）
        if self._active_member:
            cur = ""
            matched = False
            for attempt in range(3):
                _, v_items = self.nav.look(still_ok=True)
                cand_cur = self._current_board_member(v_items)
                if cand_cur:
                    cur = cand_cur
                    if member_name_matches(cand_cur, self._active_member):
                        matched = True
                        break
                crop_cur = self._read_member_name_crop(BOARD_MEMBER_NAME_ROI, roi_anchor="right")
                if crop_cur:
                    if member_name_matches(crop_cur, self._active_member):
                        cur = crop_cur
                        matched = True
                        break
                    if not cur:
                        cur = crop_cur
                if attempt < 2:
                    self.nav._sleep(0.4)
            if (cur and not matched) or (used_fallback and not cur):
                logger.warning("归中后成员漂移为「%s」，自动重新切回「%s」", cur or "未识别", self._active_member)
                self.recenter_member_board(self._active_member, force=True)

    def _scroll_switcher(self, start_y: int, end_y: int, *, force_drag: bool = False) -> None:
        """成员切换弹窗内慢速无惯性滑动约 1 行（PC 端优先用鼠标滚轮，若无位移自动回退纯 SendInput 左键拖拽）。"""
        w, h = self._screen_size()
        x_d = wide_x(650.0, w, h, anchor="center")
        wheel_fn = getattr(getattr(self.nav, "touch", None), "wheel", None)
        if callable(wheel_fn) and not force_drag:
            wx = round(x_d * w / DESIGN_W)
            wy = round(360.0 * h / DESIGN_H)
            delta = -120 if end_y < start_y else 120
            notches = max(3, min(8, round(abs(end_y - start_y) / 40.0)))
            wheel_fn(wx, wy, delta, steps=notches, interval_s=0.035)
            return
        ax = round(x_d * w / DESIGN_W)
        ay = round(start_y * h / DESIGN_H)
        by = round(end_y * h / DESIGN_H)
        steps = 14
        down9 = False
        try:
            self.nav.touch.down(9, ax, ay)
            down9 = True
            self.nav.touch.flush()
            for k in range(1, steps + 1):
                if self.nav.stop.is_set():
                    break
                self.nav._sleep(0.025)
                my = round(ay + (by - ay) * k / steps)
                self.nav.touch.move(9, ax, my)
                self.nav.touch.flush()
            self.nav._sleep(0.14)
        finally:
            if down9:
                try:
                    self.nav.touch.up(9)
                    self.nav.touch.flush()
                except Exception:
                    pass

    def _holomem_grid_crop(self, f: np.ndarray | None) -> np.ndarray | None:
        if f is None or not isinstance(f, np.ndarray) or f.size == 0 or float(np.std(f)) <= 5.0:
            return None
        fh, fw = f.shape[:2]
        img, _ = _board_canvas_frame(f)
        gx, gy, gw, gh = _board_canvas_roi(BOARD_HOLOMEM_GRID_ROI, fw, fh, anchor="center")
        crop = img[gy : gy + gh, gx : gx + gw]
        return crop if crop.size > 0 else None

    def _wait_holomem_grid_settled(self, timeout_s: float = 1.0) -> None:
        """等待 holomem 成员网格滑动完全刹停（连续 2 次均差 < 1.2 或超时），防止惯性未停时 OCR 坐标过时。"""
        if not callable(getattr(self.nav.source, "grab", None)):
            return
        c0 = self._holomem_grid_crop(self._grab_frame_only())
        if c0 is None:
            return
        self.nav._sleep(0.22)
        prev_crop = self._holomem_grid_crop(self._grab_frame_only())
        if prev_crop is None:
            return
        budget = max(0.2, float(timeout_s))
        deadline = time.monotonic() + budget
        max_checks = max(3, int(math.ceil(budget / 0.12)) + 2)
        still_cnt = 0
        for _ in range(max_checks):
            if self.nav.stop.is_set() or time.monotonic() >= deadline:
                break
            self.nav._sleep(0.12)
            cur_crop = self._holomem_grid_crop(self._grab_frame_only())
            if cur_crop is None or cur_crop.shape != prev_crop.shape:
                break
            mad = float(np.abs(cur_crop.astype(np.float32) - prev_crop.astype(np.float32)).mean())
            prev_crop = cur_crop
            if mad < 1.2:
                still_cnt += 1
                if still_cnt >= 2:
                    break
            else:
                still_cnt = 0

    def _scroll_holomem_grid(
        self,
        start_y: int = 540,
        end_y: int = 260,
        *,
        force_drag: bool = False,
        use_wheel: bool = False,
    ) -> None:
        """在 holomem 右侧 5 列网格中心执行平滑慢拖（避开左侧分支栏），无拖拽能力或 use_wheel=True 时回退 wheel。"""
        w, h = self._screen_size()
        x_d = wide_x(790.0, w, h, anchor="center")
        touch = getattr(self.nav, "touch", None)
        wheel_fn = getattr(touch, "wheel", None) if touch is not None else None
        has_drag = (
            touch is not None
            and callable(getattr(touch, "down", None))
            and callable(getattr(touch, "move", None))
            and callable(getattr(touch, "up", None))
        )
        if (use_wheel or not has_drag) and callable(wheel_fn) and not force_drag:
            wx = round(x_d * w / DESIGN_W)
            wy = round(380.0 * h / DESIGN_H)
            delta = -120 if end_y < start_y else 120
            notches = max(3, min(8, round(abs(end_y - start_y) / 40.0)))
            wheel_fn(wx, wy, delta, steps=notches, interval_s=0.035)
            self._wait_holomem_grid_settled(timeout_s=1.0)
            return
        if not has_drag:
            return
        ax = round(x_d * w / DESIGN_W)
        ay = round(start_y * h / DESIGN_H)
        by = round(end_y * h / DESIGN_H)
        steps = 14
        down9 = False
        try:
            self.nav.touch.down(9, ax, ay)
            down9 = True
            self.nav.touch.flush()
            for k in range(1, steps + 1):
                if self.nav.stop.is_set():
                    break
                self.nav._sleep(0.024)
                my = round(ay + (by - ay) * k / steps)
                self.nav.touch.move(9, ax, my)
                self.nav.touch.flush()
            self.nav._sleep(0.16)
        finally:
            if down9:
                try:
                    self.nav.touch.up(9)
                    self.nav.touch.flush()
                except Exception:
                    pass
        self._wait_holomem_grid_settled(timeout_s=1.0)

    def recenter_member_board(self, member_name: str, *, force: bool = False, recenter: bool = True) -> None:
        """通过「面板 → 成员详情页 → holomem 成员总览页」一键分支切人并进入目标面板（进面板天然归中 (640,360)）。"""
        if member_name:
            if canonical_member_name(member_name) != canonical_member_name(self._active_member):
                self._origin_template = None
            self._active_member = member_name
        self._dismiss_node_card()
        _, items = self.nav.look(still_ok=True)
        if self._is_on_board(items):
            cur_name = self._current_board_member(items)
            if member_name and member_name_matches(cur_name, member_name):
                if not recenter:
                    return
                def_ox, def_oy = self._default_origin()
                if (
                    not force
                    and self._camera_synced
                    and not self._view_zoomed
                    and math.hypot(self.origin_x - def_ox, self.origin_y - def_oy) <= 12.0
                ):
                    return
                self._exit_and_reenter_board()
                return

        if not member_name:
            self._reset_origin_to_default()
            self._camera_synced = True
            return

        # 1. 安全退至 holomem 成员总览页（带超时目标页轮询，兼容 1.5~2.2s 过场淡出空白帧，一旦进入 holomem 立即停手绝不多点 × 退回主界面）
        if self._is_on_board(items):
            self.nav.tap(self._ui_point(BTN_TOP_CLOSE, anchor="right"), "退出面板以切换成员")
            retried_close = False
            start_t = time.monotonic()
            deadline = start_t + 5.5
            board_stay_rounds = 0
            for _ in range(13):
                if self.nav.stop.is_set():
                    break
                self.nav._sleep(0.45)
                _, items = self.nav.look(still_ok=True)
                if self._is_on_member_profile(items) or self._is_on_holomem_list(items):
                    break
                if self._is_on_board(items):
                    board_stay_rounds += 1
                    if not retried_close and (board_stay_rounds > 3 or time.monotonic() - start_t >= 2.0):
                        retried_close = True
                        self.nav.tap(self._ui_point(BTN_TOP_CLOSE, anchor="right"), "退出面板以切换成员·补点")
                if time.monotonic() >= deadline:
                    break

        if not self._is_on_holomem_list(items) and self._is_on_member_profile(items):
            # 若恰好已在目标成员详情页，直接进入其面板（免回总览页）
            prof_cur = self._current_profile_member(items)
            if not (prof_cur and member_name_matches(prof_cur, member_name)):
                crop_cur = self._read_member_name_crop(BOARD_PROFILE_NAME_ROI, roi_anchor="left")
                if crop_cur and member_name_matches(crop_cur, member_name):
                    prof_cur = crop_cur
            if prof_cur and member_name_matches(prof_cur, member_name):
                board_btn0 = find(items, "Holo成员面板") or find(items, "成员面板")
                self.nav.tap(
                    center(board_btn0)
                    if board_btn0 is not None
                    else self._ui_point(BTN_BOARD_PROFILE_ENTER_BOARD, anchor="left"),
                    f"进入成员面板·{member_name}",
                )
                self.nav._sleep(0.9)
                self._wait_board_ready(timeout_s=10.0)
                landed0 = ""
                matched0 = False
                landed_items0: list[Any] = []
                for attempt in range(3):
                    _, landed_items0 = self.nav.look(still_ok=True)
                    cand_name0 = self._current_board_member(landed_items0)
                    if cand_name0:
                        landed0 = cand_name0
                        if member_name_matches(cand_name0, member_name):
                            matched0 = True
                            break
                    crop_name0 = self._read_member_name_crop(BOARD_MEMBER_NAME_ROI, roi_anchor="right")
                    if crop_name0:
                        if member_name_matches(crop_name0, member_name):
                            landed0 = crop_name0
                            matched0 = True
                            break
                        if not landed0:
                            landed0 = crop_name0
                    if attempt < 2:
                        self.nav._sleep(0.5)
                if not matched0:
                    if not landed0 and self._is_on_board(landed_items0):
                        logger.warning(
                            "面板右下角未识别到成员名，但前序详情页已核验为目标成员「%s」，放行继续",
                            member_name,
                        )
                    else:
                        raise SetupError(f"切换成员校验失败：期望「{member_name}」，当前面板实际为「{landed0 or '未识别'}」")
                self._reset_origin_to_default()
                self._camera_synced = True
                self._view_zoomed = False
                self._capture_origin_template()
                return
            self.nav.tap(self._ui_point(BTN_TOP_CLOSE, anchor="right"), "返回holomem成员总览")
            retried_close2 = False
            start_t2 = time.monotonic()
            deadline2 = start_t2 + 5.5
            profile_stay_rounds = 0
            for _ in range(13):
                if self.nav.stop.is_set():
                    break
                self.nav._sleep(0.45)
                _, items = self.nav.look(still_ok=True)
                if self._is_on_holomem_list(items):
                    break
                if self._is_on_member_profile(items):
                    profile_stay_rounds += 1
                    if not retried_close2 and (profile_stay_rounds > 3 or time.monotonic() - start_t2 >= 2.0):
                        retried_close2 = True
                        self.nav.tap(self._ui_point(BTN_TOP_CLOSE, anchor="right"), "返回holomem成员总览·补点")
                if time.monotonic() >= deadline2:
                    break

        if not self._is_on_holomem_list(items):
            raise SetupError(f"未能退至 holomem 成员总览页（目标成员：{member_name}），已停止返回以防误退回主界面")

        canon_target = canonical_member_name(member_name)
        anchor_candidates = _SWITCHER_NEIGHBOR_ANCHORS.get(canon_target, ())

        def _grid_roi() -> Rect:
            return self._ui_roi(BOARD_HOLOMEM_GRID_ROI, anchor="center")

        def _find_target_in_items(items_now: list[Any]) -> tuple[Any, int] | None:
            gr = _grid_roi()
            for it in items_now:
                if in_roi(it, gr) and member_name_matches(it.text, member_name):
                    return it, 0
            for anchor_member, delta_col in anchor_candidates:
                for it in items_now:
                    if in_roi(it, gr) and member_name_matches(it.text, anchor_member):
                        return it, delta_col
            return None

        def _visible_sig(items_now: list[Any]) -> tuple[str, ...]:
            gr = _grid_roi()
            return tuple(
                sorted(it.text.strip() for it in items_now if in_roi(it, gr) and it.text.strip())
            )

        def _select_holomem_branch(branch_label: str, cur_items: list[Any]) -> list[Any]:
            """点击 holomem 左侧常驻分支标签（hololive 严格精确匹配，防误点 hololive ID / EN）。"""
            branch_aliases: dict[str, tuple[str, ...]] = {
                "全部": ("全部", "all"),
                "hololive": ("hololive",),
                "hololive ID": ("hololive ID", "hololive Indonesia", "hololiveID"),
                "hololive EN": ("hololive EN", "hololive English", "hololiveEN"),
                "DEV_IS": ("DEV_IS", "hololive DEV_IS", "DEVIS"),
            }
            want_aliases = branch_aliases.get(branch_label, (branch_label,))
            tabs_roi = self._ui_roi(BOARD_HOLOMEM_TABS_ROI, anchor="center")
            tab_items = [it for it in cur_items if in_roi(it, tabs_roi)]
            opt_it = None
            for alias in want_aliases:
                ac = _compact(alias).lower()
                for it in tab_items:
                    if _compact(it.text).lower() == ac:
                        opt_it = it
                        break
                if opt_it is not None:
                    break
            if opt_it is None and branch_label != "hololive":
                for alias in want_aliases:
                    ac = _compact(alias).lower()
                    for it in tab_items:
                        if ac in _compact(it.text).lower():
                            opt_it = it
                            break
                    if opt_it is not None:
                        break
            tap_pt = (
                center(opt_it)
                if opt_it is not None
                else self._ui_point(_HOLOMEM_BRANCH_TABS.get(branch_label, (262, 188)), anchor="center")
            )
            self.nav.tap(tap_pt, f"holomem分支·{branch_label}")
            self.nav._sleep(0.6)
            self._wait_holomem_grid_settled(timeout_s=0.8)
            _, after_items = self.nav.look(still_ok=True)
            return after_items

        def _try_pick_visible(items_now: list[Any]) -> bool:
            hit = _find_target_in_items(items_now)
            if hit is None:
                return False
            target_it, delta_col = hit
            # 边缘防遮挡：上沿 y<265 向下轻拖露头像，下沿 y>630 向上轻拖露完整行
            if target_it.y < 265:
                self._scroll_holomem_grid(280, 430)
                self.nav._sleep(0.5)
                _, items_adj = self.nav.look(still_ok=True)
                hit2 = _find_target_in_items(items_adj)
                if hit2 is not None:
                    target_it, delta_col = hit2
            elif target_it.y > 630:
                self._scroll_holomem_grid(520, 370)
                self.nav._sleep(0.5)
                _, items_adj = self.nav.look(still_ok=True)
                hit2 = _find_target_in_items(items_adj)
                if hit2 is not None:
                    target_it, delta_col = hit2
            sw, sh = self._screen_size()
            col_step = _SWITCHER_COL_STEP_PX * wide_x_scale(sw, sh)
            if is_wide_aspect(sw, sh):
                min_x = max(0, round(wide_x(440.0, sw, sh, anchor="center") - 45.0))
                max_x = min(1280, round(wide_x(1130.0, sw, sh, anchor="center") + 45.0))
            else:
                min_x, max_x = 440, 1130
            tap_x = max(min_x, min(max_x, round(center(target_it)[0] + delta_col * col_step)))
            tap_y = max(195, round(target_it.y) - 70)
            self.nav.tap((tap_x, tap_y), f"选中成员·{member_name}")
            prof_items: list[Any] = []
            non_loading_checks = 0
            for _ in range(16):
                self.nav._sleep(0.65)
                _, prof_items = self.nav.look(still_ok=True)
                if self._has_danger_diamond(prof_items):
                    raise SetupError(f"切换成员时检测到钻石字样（目标成员：{member_name}），已安全中止")
                if self._is_on_member_profile(prof_items) or self._is_on_board(prof_items):
                    break
                if loading(prof_items):
                    continue
                non_loading_checks += 1
                if non_loading_checks >= 10:
                    break
            prof_verified = False
            if self._is_on_member_profile(prof_items):
                prof_name = self._current_profile_member(prof_items)
                tried_prof_crop = False
                if not prof_name:
                    prof_name = self._read_member_name_crop(BOARD_PROFILE_NAME_ROI, roi_anchor="left")
                    tried_prof_crop = True
                if prof_name and not member_name_matches(prof_name, member_name):
                    crop_prof = (
                        ""
                        if tried_prof_crop
                        else self._read_member_name_crop(BOARD_PROFILE_NAME_ROI, roi_anchor="left")
                    )
                    if crop_prof and member_name_matches(crop_prof, member_name):
                        prof_name = crop_prof
                    else:
                        self.nav._sleep(0.35)
                        _, prof_items2 = self.nav.look(still_ok=True)
                        if self._is_on_member_profile(prof_items2):
                            prof_items = prof_items2
                        prof_name2 = self._current_profile_member(prof_items2)
                        if prof_name2 and member_name_matches(prof_name2, member_name):
                            prof_name = prof_name2
                        else:
                            crop_prof2 = self._read_member_name_crop(BOARD_PROFILE_NAME_ROI, roi_anchor="left")
                            if crop_prof2 and member_name_matches(crop_prof2, member_name):
                                prof_name = crop_prof2
                            else:
                                prof_name = prof_name2 or crop_prof2
                if prof_name and not member_name_matches(prof_name, member_name):
                    self.nav.tap(self._ui_point(BTN_TOP_CLOSE, anchor="right"), "误进他人详情返回holomem")
                    self.nav._sleep(0.8)
                    raise SetupError(
                        f"切换成员校验失败：期望「{member_name}」，成员详情页实际为「{prof_name}」"
                    )
                prof_verified = bool(prof_name and member_name_matches(prof_name, member_name))
                board_btn = find(prof_items, "Holo成员面板") or find(prof_items, "成员面板")
                self.nav.tap(
                    center(board_btn)
                    if board_btn is not None
                    else self._ui_point(BTN_BOARD_PROFILE_ENTER_BOARD, anchor="left"),
                    f"进入成员面板·{member_name}",
                )
                self.nav._sleep(0.9)
                self._wait_board_ready(timeout_s=10.0)
            elif not self._is_on_board(prof_items):
                raise SetupError(f"点击成员头像后未能进入成员详情页（目标成员：{member_name}）")
            landed = ""
            matched = False
            landed_items: list[Any] = []
            for attempt in range(3):
                _, landed_items = self.nav.look(still_ok=True)
                cand_name = self._current_board_member(landed_items)
                if cand_name:
                    landed = cand_name
                    if member_name_matches(cand_name, member_name):
                        matched = True
                        break
                crop_name = self._read_member_name_crop(BOARD_MEMBER_NAME_ROI, roi_anchor="right")
                if crop_name:
                    if member_name_matches(crop_name, member_name):
                        landed = crop_name
                        matched = True
                        break
                    if not landed:
                        landed = crop_name
                if attempt < 2:
                    self.nav._sleep(0.5)
            if not matched:
                if not landed and prof_verified and self._is_on_board(landed_items):
                    logger.warning(
                        "面板右下角未识别到成员名，但前序详情页已核验为目标成员「%s」，放行继续",
                        member_name,
                    )
                else:
                    raise SetupError(f"切换成员校验失败：期望「{member_name}」，当前面板实际为「{landed or '未识别'}」")
            # 从成员详情页进入「Holo成员面板」时游戏天然将 (0,0) 精确归中至 (W_720/2, 360)，免去额外 _exit_and_reenter_board()
            self._reset_origin_to_default()
            self._camera_synced = True
            self._view_zoomed = False
            self._capture_origin_template()
            return True

        def _scan_scroll(items_start: list[Any], directions: tuple[tuple[int, int], ...], max_steps: int) -> tuple[bool, list[Any]]:
            cur_items = items_start
            has_wheel = callable(getattr(getattr(self.nav, "touch", None), "wheel", None))
            for start_y, end_y in directions:
                if self.nav.stop.is_set():
                    return False, cur_items
                prev_sig = _visible_sig(cur_items)
                same_count = 0
                use_wheel = False
                for _ in range(max_steps):
                    if self.nav.stop.is_set():
                        return False, cur_items
                    self._scroll_holomem_grid(start_y, end_y, use_wheel=use_wheel)
                    self.nav._sleep(0.45)
                    _, cur_items = self.nav.look(still_ok=True)
                    if _try_pick_visible(cur_items):
                        return True, cur_items
                    sig = _visible_sig(cur_items)
                    if sig == prev_sig:
                        same_count += 1
                        if same_count == 1 and has_wheel and not use_wheel:
                            use_wheel = True
                            continue
                        if same_count >= 2:
                            break
                    else:
                        same_count = 0
                        prev_sig = sig
            return False, cur_items

        # 2. 左侧一键选分支 → 5 列网格直查与单向向下扫 → 兜底切「全部」完整扫描
        found = False
        target_branch = member_branch(member_name)
        if target_branch is not None:
            items = _select_holomem_branch(target_branch, items)
            if _try_pick_visible(items):
                found = True
            else:
                found, items = _scan_scroll(items, ((540, 260),), max_steps=14)
        else:
            if _try_pick_visible(items):
                found = True

        if not found and not self.nav.stop.is_set():
            items = _select_holomem_branch("全部", items)
            if _try_pick_visible(items):
                found = True
            else:
                found, items = _scan_scroll(items, ((540, 260), (260, 540)), max_steps=20)

        if not found:
            raise SetupError(f"在 holomem 成员总览页未找到成员：{member_name}")

    def _drag_board(self, dx: float, dy: float) -> tuple[float, float]:
        """在面板空白区域慢速平滑拖拽，并通过前后帧模板匹配实测真实位移（自动消除惯性与死区误差）。"""
        self._dismiss_node_card()
        before = self.nav._frame.copy() if isinstance(self.nav._frame, np.ndarray) else None
        w, h = self._screen_size()
        w720 = _board_canvas_width(w, h)
        cx0 = float(w720) * 0.5
        # 选择安全拖拽起止点，始终远离顶部栏、底栏与中心 (W_720/2, 360) 按钮节点
        sx = cx0 - max(-200.0, min(200.0, dx * 0.5))
        sy = 340.0 - max(-130.0, min(130.0, dy * 0.5))
        if math.hypot(sx - cx0, sy - 360.0) < 75.0:
            sy = 235.0 if dy >= 0 else 445.0
        ex = max(140.0, min(float(w720 - 140), sx + dx))
        ey = max(120.0, min(560.0, sy + dy))
        ax, ay = _board_canvas_to_px(sx, sy, w, h)
        bx, by = _board_canvas_to_px(ex, ey, w, h)
        steps = 14
        down9 = False
        try:
            self.nav.touch.down(9, ax, ay)
            down9 = True
            self.nav.touch.flush()
            for k in range(1, steps + 1):
                if self.nav.stop.is_set():
                    break
                self.nav._sleep(0.018)
                mx = round(ax + (bx - ax) * k / steps)
                my = round(ay + (by - ay) * k / steps)
                self.nav.touch.move(9, mx, my)
                self.nav.touch.flush()
            # 终点停顿 0.12s 消除 Unity 惯性滑动，随后仅截帧做模板匹配（免去每次拖拽 ~0.5s 的无意义 OCR）
            self.nav._sleep(0.12)
        finally:
            if down9:
                try:
                    self.nav.touch.up(9)
                    self.nav.touch.flush()
                except Exception:
                    pass
        self.nav._sleep(0.32)
        self._grab_frame_only()
        eff_dx = math.copysign(max(0.0, abs(ex - sx) - 14.0), ex - sx)
        eff_dy = math.copysign(max(0.0, abs(ey - sy) - 14.0), ey - sy)
        measured = _measure_board_shift(before, self.nav._frame, expected=(eff_dx, eff_dy), tol=95.0)
        if measured is not None:
            self.origin_x += measured[0]
            self.origin_y += measured[1]
            self._snap_origin_by_topology(max_cell_radius=1)
            return measured
        # 模板匹配失效（如跨空白区或画面仍在过渡）绝不盲加估算位移，直接标记失步触发归中
        logger.warning("面板拖拽实测位移失败（expected=(%.0f,%.0f)），标记相机失步", eff_dx, eff_dy)
        self._camera_synced = False
        return 0.0, 0.0

    def _pan_to_cell_direct(self, col: int, row: int) -> tuple[int, int] | None:
        """从当前已同步相机位置沿主轴拖拽至目标格 (col, row)，无法安全落位返回 None（返回无畸变画布坐标）。"""
        prefer_y_first = row <= -4 or row >= 4
        center_view = bool(getattr(self, "_pan_center_view", False))
        w720 = self._canvas_width()
        pad = float(w720 - 1280)
        half_pad = pad * 0.5
        safe_x_lo, safe_x_hi = self._safe_tap_x()
        aim_x = (620.0 if center_view else 560.0) + half_pad
        aim_y = 330.0 if center_view else 340.0
        stalled_cnt = 0
        for _ in range(16):
            tx = self.origin_x + col * BOARD_CELL_PX
            ty = self.origin_y + row * BOARD_CELL_PX
            if center_view:
                if (525.0 + half_pad) <= tx <= (715.0 + half_pad) and 262.0 <= ty <= 398.0:
                    return round(tx), round(ty)
            elif safe_x_lo <= tx <= safe_x_hi and BOARD_SAFE_TAP_Y[0] <= ty <= BOARD_SAFE_TAP_Y[1]:
                return round(tx), round(ty)
            # 目标需要向画面中心移动
            need_dx = aim_x - tx
            need_dy = aim_y - ty
            # 若同时需要长距离水平与垂直平移，按目标象限主干优先（上红/下绿先沿 col=0 竖走，左右翼先沿 row=0 横走），绝不斜穿空白区
            if abs(need_dx) > 260.0 and abs(need_dy) > 260.0:
                if prefer_y_first:
                    step_dx = 0.0
                    step_dy = max(-205.0, min(205.0, need_dy))
                else:
                    step_dx = max(-340.0, min(340.0, need_dx))
                    step_dy = 0.0
            else:
                step_dx = max(-340.0, min(340.0, need_dx))
                step_dy = max(-205.0, min(205.0, need_dy))
            # 补上 ~14px 拖动死区
            if abs(step_dx) > 10:
                step_dx += math.copysign(14.0, step_dx)
            if abs(step_dy) > 10:
                step_dy += math.copysign(14.0, step_dy)
            mdx, mdy = self._drag_board(step_dx, step_dy)
            if not self._camera_synced:
                break
            if math.hypot(mdx, mdy) < 8.0:
                stalled_cnt += 1
                if stalled_cnt >= 2:
                    break
                # 偶发卡片/弹窗刚关闭未完全可交互导致首拖被吞时，短暂等待后补拖一次
                self.nav._sleep(0.45)
                continue
            stalled_cnt = 0
        raw_tx = self.origin_x + col * BOARD_CELL_PX
        raw_ty = self.origin_y + row * BOARD_CELL_PX
        x_lim_hi = 1160.0 + pad
        # 若目标格仍偏出安全可点区 > 22px（超过节点半径一半）或相机已失步，绝不强行夹紧去盲点相邻格！
        if (
            not self._camera_synced
            or raw_tx < 80.0 - 22.0
            or raw_tx > x_lim_hi + 22.0
            or raw_ty < 95.0 - 22.0
            or raw_ty > 545.0 + 22.0
        ):
            logger.warning(
                "面板平移 (%d,%d)：目标未能落入安全可点区（raw=(%.0f,%.0f), synced=%s），放弃盲点",
                col,
                row,
                raw_tx,
                raw_ty,
                self._camera_synced,
            )
            return None
        tx = max(80.0, min(x_lim_hi, raw_tx))
        # 严格限制 y <= 545，绝不误触底部工具栏（面板效果/系统生成/全盘重置/预设组合 y>=595）及右下角切人头像
        ty = max(95.0, min(545.0, raw_ty))
        return round(tx), round(ty)

    def _pan_to_cell(self, col: int, row: int) -> tuple[int, int] | None:
        """沿节点密集主干公路平移面板相机使目标格 (col, row) 落入安全可点区域内，返回无畸变画布坐标；无法安全落位返回 None。"""
        if not self._camera_synced or self._view_zoomed:
            self._exit_and_reenter_board()
            if not self._camera_synced:
                return None

        def _pan_waypoint(wc: int, wr: int) -> tuple[int, int] | None:
            prev_cv = bool(getattr(self, "_pan_center_view", False))
            self._pan_center_view = True
            try:
                return self._pan_to_cell_direct(wc, wr)
            finally:
                self._pan_center_view = prev_cv

        # 跨象限/跨主干远距跳转：
        # 1) 距离 >950px 且回原点更近（如从 (0,-6) 跳到 (-7,2)）；
        # 2) 从左右翼直接切往上下主干远端（如 (-10,0) → (-6,-8)）或反向，中间隔着大片无节点空白沙漠，
        #    直接退出重进归中到 (0,0) 再沿节点密集主干平移，既快又绝不拖入空白失步！
        # 3) 红臂左翼 ↔ 红臂右翼跨中空互跳：优先经由 row=-8 公路与 (0,-8) 枢纽（绝不沿 row=-6/-10 横穿空白区）！
        # 注意：若当前已在原点附近（<=260px），绝不再白做一次“退出重进回到原地”！
        def_ox, def_oy = self._default_origin()
        origin_dist = math.hypot(self.origin_x - def_ox, self.origin_y - def_oy)
        cur_c = (def_ox - self.origin_x) / BOARD_CELL_PX
        cur_r = (def_oy - self.origin_y) / BOARD_CELL_PX
        cur_red_left = cur_r <= -5.0 and cur_c <= -2.5
        cur_red_right = cur_r <= -5.0 and cur_c >= 2.5
        tgt_red_left = row <= -5 and col <= -3
        tgt_red_right = row <= -5 and col >= 3
        cross_red_wings = (cur_red_left and tgt_red_right) or (cur_red_right and tgt_red_left)
        cross_desert = (
            (abs(cur_c) >= 4.0 and abs(cur_r) <= 4.0 and (row <= -5 or row >= 5))
            or (abs(cur_r) >= 4.5 and abs(col) >= 4 and abs(row) <= 4)
        )
        init_tx = self.origin_x + col * BOARD_CELL_PX
        init_ty = self.origin_y + row * BOARD_CELL_PX
        if not cross_red_wings and origin_dist > 260.0 and (
            cross_desert
            or (
                math.hypot(init_tx - def_ox, init_ty - def_oy) > 950.0
                and math.hypot(col, row) + 0.5
                < math.hypot((init_tx - def_ox) / BOARD_CELL_PX, (init_ty - def_oy) / BOARD_CELL_PX)
            )
        ):
            self._exit_and_reenter_board()
            if not self._camera_synced:
                return None

        # 重新计算当前相机位置（可能已归中）
        def_ox, def_oy = self._default_origin()
        cur_c = (def_ox - self.origin_x) / BOARD_CELL_PX
        cur_r = (def_oy - self.origin_y) / BOARD_CELL_PX
        cur_red_left = cur_r <= -5.0 and cur_c <= -2.5
        cur_red_right = cur_r <= -5.0 and cur_c >= 2.5

        # 若当前位于红臂左右翼支翼（row=-6/-10 远离 row=-8）且目标不在同一侧同一排：先回拉至 (±4,-8) 公路节点，防横穿空白区
        if (cur_red_left or cur_red_right) and abs(cur_r + 8.0) > 1.2:
            leaving_spur = (
                abs(col) < 3
                or row > -5
                or (cur_red_left and col > 0)
                or (cur_red_right and col < 0)
                or abs(row - cur_r) >= 2.0
            )
            if leaving_spur:
                wp_back = _pan_waypoint(-4 if cur_c < 0 else 4, -8)
                if wp_back is None or not self._camera_synced:
                    return None
                cur_c = (def_ox - self.origin_x) / BOARD_CELL_PX
                cur_r = (def_oy - self.origin_y) / BOARD_CELL_PX
                cur_red_left = cur_r <= -5.0 and cur_c <= -2.5
                cur_red_right = cur_r <= -5.0 and cur_c >= 2.5

        # 去上红臂左右翼（row <= -5 and abs(col) >= 3）：
        # 一律先经 (0,-8) → 沿 row=-8 横移至 (±4,-8) → 再竖移至 row=-6/-10，彻底禁止沿 row=-6/-10 横穿空白区！
        if row <= -5 and abs(col) >= 3:
            hub_c = -4 if col < 0 else 4
            same_red_wing = (col < 0 and cur_red_left) or (col > 0 and cur_red_right)
            if not same_red_wing:
                if abs(cur_c) > 1.2 or abs(cur_r + 8.0) > 1.0:
                    wp0 = _pan_waypoint(0, -8)
                    if wp0 is None or not self._camera_synced:
                        return None
                wp1 = _pan_waypoint(hub_c, -8)
                if wp1 is None or not self._camera_synced:
                    return None
            else:
                # 同侧红翼跨 row=-6 ↔ row=-10 或距主干较远时，经 (±4,-8) 竖向肋条折转
                if (cur_r >= -6.8 and row <= -9) or (cur_r <= -9.2 and row >= -7):
                    wp1 = _pan_waypoint(hub_c, -8)
                    if wp1 is None or not self._camera_synced:
                        return None
        elif (cur_red_left or cur_red_right) and row <= -5 and abs(col) < 3 and (row != -8 or abs(cur_c) >= 3.0):
            # 从红臂左右翼回到中轴（如 (-5,-8) → (0,-11)）：先沿 row=-8 回到 (0,-8) 再沿 col=0 竖移
            if abs(cur_c) > 1.2 or abs(cur_r + 8.0) > 1.0:
                wp0 = _pan_waypoint(0, -8)
                if wp0 is None or not self._camera_synced:
                    return None
        else:
            # 左右翼向内折返翼（如 (5,-3), (-5,3)）：先沿 row=0 横走至 (±7,0) 连结槽再上下拐进，避开 (±5,±1..±2) 空白区
            near_origin = math.hypot(self.origin_x - def_ox, self.origin_y - def_oy) <= 220.0
            if near_origin and abs(col) in (5, 6) and abs(row) == 3:
                wp = _pan_waypoint(7 if col > 0 else -7, 0)
                if wp is None or not self._camera_synced:
                    return None

        return self._pan_to_cell_direct(col, row)

    def _has_node_card(self, items: list[Any]) -> bool:
        card_btn_roi = self._ui_roi(BOARD_CARD_BTN_ROI, anchor="right")
        return any(
            find(items, kw, card_btn_roi) is not None
            for kw in ("算了", "取消", "前往重置", "确认", "解锁")
        )

    @staticmethod
    def _classify_card_button_state(items: list[Any], *, card_btn_roi: Rect = BOARD_CARD_BTN_ROI) -> str:
        """依据右侧节点详情卡按钮区的文字真相判定节点状态：'unlocked' | 'locked_path' | 'locked_single' | 'unknown'。"""
        if find(items, "前往重置", card_btn_roi) is not None:
            return "unlocked"
        if find(items, "确认", card_btn_roi, exact=True) is not None or find(items, "确认", card_btn_roi) is not None:
            return "locked_path"
        if find(items, "解锁", card_btn_roi, exact=True) is not None or any(
            in_roi(it, card_btn_roi) and "解锁" in it.text and "解锁数" not in it.text for it in items
        ):
            return "locked_single"
        return "unknown"

    def _tap_cell_and_inspect(self, col: int, row: int, label: str, *, allow_zoom: bool = False) -> list[Any]:
        # 统一采用 1.0x 沿主干常规滑动定位 + 拓扑锁心微调 + 空白格视觉护栏（彻底停用高失败率的缩小直点；保留 allow_zoom 形参兼容既有调用方）
        _ = allow_zoom
        pt = self._pan_to_cell(col, row)
        if pt is None:
            self._pre_card_frame = None
            self._pre_card_cell = None
            self._last_zoomed_cell = None
            return []
        frame = self.nav._frame
        pad_c = max(0, self._canvas_width() - 1280)
        tl_x = 390 + (70 if pad_c > 0 else 0)
        if self._snap_origin_by_topology(frame, max_cell_radius=1):
            snap_tx = round(self.origin_x + col * BOARD_CELL_PX)
            snap_ty = round(self.origin_y + row * BOARD_CELL_PX)
            if 80 <= snap_tx <= 1160 + pad_c and 95 <= snap_ty <= 545:
                pt = (snap_tx, snap_ty)
        # 1.0x 洁净帧上做点前视觉护栏：若落点为空白无节点区，说明相机已漂移，绝不盲点！
        # 注意：未装备卡片的外圈连结槽 ((0,-7)/(-7,0)/(7,0)) 外观为半透明灰框+白「+」号，无彩色圆环，
        # 会被圆形属性节点分类器误判为 empty，因此对连结槽坐标豁免该圆形节点空白护栏。
        if (
            (col, row) not in _CONNECT_SLOT_CELLS
            and isinstance(frame, np.ndarray)
            and frame.size > 0
            and float(np.std(frame)) > 5.0
            and 75 <= pt[0] <= 1195 + pad_c
            and 125 <= pt[1] <= 535
            and not (pt[0] > 1135 + pad_c and pt[1] < 225)
            and not (pt[0] < tl_x and pt[1] < 120)
        ):
            if classify_board_cell(frame, pt[0], pt[1]) == "empty":
                logger.warning("面板格 (%d,%d)·%s：视觉检测落点 %s 为空白无节点区，放弃盲点！", col, row, label, pt)
                self._pre_card_frame = None
                self._pre_card_cell = None
                self._camera_synced = False
                return []
        self._pre_card_frame = frame.copy() if isinstance(frame, np.ndarray) else None
        self._pre_card_cell = (col, row)
        self._last_zoomed_cell = None
        self._tap_canvas(pt, f"面板格({col},{row})·{label}")
        self.nav._sleep(0.70)
        _, items = self.nav.look(still_ok=True)
        if not self._has_node_card(items) and not self._is_connect_picker_open(items) and not self.nav.stop.is_set():
            # 偶发入场过渡未完或点击轻微抖动时补点一次
            self.nav._sleep(0.40)
            self._tap_canvas(pt, f"面板格({col},{row})·补点")
            self.nav._sleep(0.80)
            _, items = self.nav.look(still_ok=True)
        if not self._has_node_card(items) and not self._is_connect_picker_open(items):
            # 卡片与选卡器均未打开时相机并未居中，立刻清空前帧，避免 _sync_origin_after_card 误算位移
            self._pre_card_frame = None
            self._pre_card_cell = None
        else:
            self._view_zoomed = False
        return items

    def _execute_reset_node(self, col: int, row: int, *, _retried: bool = False) -> bool:
        # 相机已同步时直接就近操作，不再强制退出重进归中；若缩小直点失败触发重试，改用 1.0x 平移确保不重复同一落点
        items = self._tap_cell_and_inspect(col, row, "重置", allow_zoom=not _retried)
        if self._has_danger_diamond(items):
            logger.warning("面板重置：检测到钻石字样，立即安全取消")
            self._dismiss_node_card()
            self._last_reset_node_outcome = "failed"
            return False
        if not self._has_node_card(items):
            self._dismiss_node_card()
            if not _retried and not self.nav.stop.is_set():
                logger.info("面板重置 (%d,%d)：未点中节点卡或落点偏移，自动归中后重试一次", col, row)
                self._exit_and_reenter_board()
                return self._execute_reset_node(col, row, _retried=True)
            logger.warning("面板重置 (%d,%d)：重试后仍未点中节点卡，安全跳过", col, row)
            self._last_reset_node_outcome = "failed"
            return False
        # 四象限效果标签护栏：点击「前往重置」前必须核对详情卡象限标签，杜绝跨象限误删保留格！
        mismatch = _card_quadrant_mismatch(col, row, items, frame_size=self._screen_size())
        if mismatch:
            logger.warning("面板重置 (%d,%d)：%s，立即安全取消！", col, row, mismatch)
            self._dismiss_node_card()
            if not _retried and not self.nav.stop.is_set():
                logger.info("面板重置 (%d,%d)：自动归中后重试一次", col, row)
                self._exit_and_reenter_board()
                return self._execute_reset_node(col, row, _retried=True)
            self._last_reset_node_outcome = "failed"
            return False
        card_btn_roi = self._ui_roi(BOARD_CARD_BTN_ROI, anchor="right")
        btn_state = self._classify_card_button_state(items, card_btn_roi=card_btn_roi)
        goto_btn = find(items, "前往重置", card_btn_roi)
        if btn_state != "unlocked" or goto_btn is None:
            # 节点已锁定（可能已由前序父节点分支重置一并清掉）
            logger.info("面板重置 (%d,%d)：按钮文字=%s，节点未解锁或已被前序分支重置，跳过", col, row, btn_state)
            self._dismiss_node_card()
            self._last_reset_node_outcome = "skipped"
            return False
        if self.dry_run:
            logger.info("[干跑] 面板重置 (%d,%d)：已定位到「前往重置」，不消耗金币", col, row)
            self._dismiss_node_card()
            self._last_reset_node_outcome = "ok"
            return True
        reset_confirm_roi_16: Rect = (460, 520, 360, 140)
        reset_confirm_roi = self._ui_roi(reset_confirm_roi_16, anchor="center")
        modal_close_pt = self._ui_point(BTN_BOARD_MODAL_CLOSE, anchor="center")
        self.nav.tap(center(goto_btn), f"前往重置({col},{row})")
        confirm_btn_pt: tuple[int, int] | None = None
        m_items: list[Any] = []
        retapped_goto = False
        for poll_i in range(4):
            self.nav._sleep(0.55)
            _, m_items = self.nav.look(still_ok=True)
            if self._has_danger_diamond(m_items):
                logger.warning("面板重置弹窗：检测到钻石字样，立即安全关闭")
                self.nav.tap(modal_close_pt, "安全关闭重置弹窗")
                self.nav._sleep(0.6)
                self._dismiss_node_card()
                self._last_reset_node_outcome = "failed"
                return False
            confirm_btn = find(m_items, "重置", reset_confirm_roi, exact=True) or find(m_items, "重置", reset_confirm_roi)
            if confirm_btn is not None:
                confirm_btn_pt = center(confirm_btn)
                break
            if poll_i >= 1:
                has_reset_prompt = (
                    find(m_items, "是否重置当前选中的格子") is not None
                    or find(m_items, "复原以下材料") is not None
                )
                has_gold_kw = (
                    find(m_items, "Holo金币") is not None
                    or find(m_items, "金币") is not None
                )
                if has_reset_prompt and has_gold_kw and not self._has_danger_diamond(m_items):
                    # 第一步：在无畸变等高画布上裁剪底部按钮 ROI 放大 3× 做局部高对比度 OCR 复检（仍优先 0 钻石拦截）
                    frame_m = getattr(self.nav, "_frame", None)
                    ocr_m = getattr(self.nav, "ocr", None)
                    read_fn_m = getattr(ocr_m, "read", None) if ocr_m is not None else None
                    if (
                        isinstance(frame_m, np.ndarray)
                        and frame_m.size > 0
                        and float(np.std(frame_m)) > 5.0
                        and callable(read_fn_m)
                    ):
                        fh_m, fw_m = frame_m.shape[:2]
                        img_m, _ = _board_canvas_frame(frame_m)
                        rx_m, ry_m, rw_m, rh_m = _board_canvas_roi(
                            reset_confirm_roi_16,
                            fw_m,
                            fh_m,
                            anchor="center",
                            pad_x=45.0 if is_wide_aspect(fw_m, fh_m) else 0.0,
                        )
                        crop_m = img_m[ry_m : ry_m + rh_m, rx_m : rx_m + rw_m]
                        if crop_m.size > 0 and float(np.std(crop_m)) > 5.0:
                            big_m = cv2.resize(crop_m, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
                            hsv_m = cv2.cvtColor(big_m, cv2.COLOR_BGR2HSV)
                            wmask = ((hsv_m[:, :, 2] >= 185) & (hsv_m[:, :, 1] <= 80)).astype(np.uint8) * 255
                            bw_m = cv2.cvtColor(255 - wmask, cv2.COLOR_GRAY2BGR)
                            pad_x, pad_y = 24, 24
                            bw_pad_m = cv2.copyMakeBorder(
                                bw_m, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(255, 255, 255)
                            )
                            big_pad_m = cv2.copyMakeBorder(
                                big_m, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(255, 255, 255)
                            )
                            design_m = getattr(ocr_m, "design", None)
                            for cand_m in (bw_pad_m, big_pad_m):
                                try:
                                    sub_m = read_fn_m(cand_m)
                                except Exception:
                                    sub_m = []
                                if self._has_danger_diamond(sub_m):
                                    logger.warning("面板重置弹窗按钮区局部复检：检测到钻石字样，立即安全关闭")
                                    self.nav.tap(modal_close_pt, "安全关闭重置弹窗")
                                    self.nav._sleep(0.6)
                                    self._dismiss_node_card()
                                    self._last_reset_node_outcome = "failed"
                                    return False
                                hit_m = find(sub_m, "重置", exact=True) or find(sub_m, "重置")
                                if hit_m is not None:
                                    hx, hy = center(hit_m)
                                    ch_m, cw_m = cand_m.shape[:2]
                                    if (
                                        isinstance(design_m, (tuple, list))
                                        and len(design_m) == 2
                                        and float(design_m[0]) > 0
                                        and float(design_m[1]) > 0
                                    ):
                                        hx_px = float(hx) * (float(cw_m) / float(design_m[0]))
                                        hy_px = float(hy) * (float(ch_m) / float(design_m[1]))
                                    else:
                                        hx_px = float(hx)
                                        hy_px = float(hy)
                                    mapped_cx = rx_m + (hx_px - pad_x) / 3.0
                                    mapped_cy = ry_m + (hy_px - pad_y) / 3.0
                                    if rx_m <= mapped_cx <= rx_m + rw_m and ry_m <= mapped_cy <= ry_m + rh_m:
                                        dx_m, dy_m = _board_canvas_to_design(mapped_cx, mapped_cy, fw_m, fh_m)
                                        confirm_btn_pt = (round(dx_m), round(dy_m))
                                        logger.info(
                                            "面板重置 (%d,%d)：局部高对比度复检命中「重置」按钮 (%d,%d)",
                                            col,
                                            row,
                                            confirm_btn_pt[0],
                                            confirm_btn_pt[1],
                                        )
                                        break
                    # 第二步：三重铁锁（确认重置弹窗文案 + 确认 Holo 金币 + 全帧与局部均 0 钻石）固定居中兜底
                    if confirm_btn_pt is None:
                        confirm_btn_pt = self._ui_point((640, 588), anchor="center")
                        logger.info(
                            "面板重置 (%d,%d)：已确认 Holo 金币重置弹窗且 0 钻石，采用固定居中兜底 %s 点击「重置」",
                            col,
                            row,
                            confirm_btn_pt,
                        )
                    break
            if poll_i == 1 and not retapped_goto:
                still_goto = find(m_items, "前往重置", card_btn_roi)
                if still_goto is not None:
                    retapped_goto = True
                    logger.info("面板重置 (%d,%d)：第 2 轮仍停留在详情卡，自动补点一次「前往重置」", col, row)
                    self.nav.tap(center(still_goto), f"前往重置({col},{row})·补点")
        if confirm_btn_pt is None:
            ocr_summary = [
                str(getattr(it, "text", "") or "").strip()
                for it in m_items[:20]
                if str(getattr(it, "text", "") or "").strip()
            ]
            logger.warning("面板重置 (%d,%d)：未出现确认重置按钮，安全关闭（OCR=%s）", col, row, ocr_summary)
            self.nav.tap(modal_close_pt, "关闭重置弹窗")
            self.nav._sleep(0.6)
            self._dismiss_node_card()
            self._last_reset_node_outcome = "failed"
            return False
        for attempt in range(3):
            tap_lbl = f"确认重置({col},{row})" if attempt == 0 else f"确认重置({col},{row})·补点"
            self.nav.tap(confirm_btn_pt, tap_lbl)
            self.nav._sleep(1.45)
            _, after_reset = self.nav.look(still_ok=True)
            if self._has_danger_diamond(after_reset):
                logger.warning("面板重置弹窗：检测到钻石字样，立即安全关闭")
                self.nav.tap(modal_close_pt, "安全关闭重置弹窗")
                self.nav._sleep(0.6)
                self._dismiss_node_card()
                self._last_reset_node_outcome = "failed"
                return False
            still_btn = find(after_reset, "重置", reset_confirm_roi, exact=True) or find(after_reset, "重置", reset_confirm_roi)
            still_modal = (
                find(after_reset, "是否重置当前选中的格子") is not None
                or find(after_reset, "复原以下材料") is not None
                or still_btn is not None
            )
            if not still_modal:
                break
            if attempt == 2:
                logger.warning("面板重置 (%d,%d)：确认重置弹窗补点后仍未关闭（可能金币不足），安全关闭", col, row)
                self.nav.tap(modal_close_pt, "关闭未生效重置弹窗")
                self.nav._sleep(0.6)
                self._dismiss_node_card()
                self._last_reset_node_outcome = "failed"
                return False
            if still_btn is not None:
                confirm_btn_pt = center(still_btn)
        # 利用与颜色无关的 Sobel 边缘模板在 _dismiss_node_card 中同步原地相机位置，并自检该格确实已变为未解锁态
        self._dismiss_node_card(expect_state="locked")
        self._last_reset_node_outcome = "ok"
        return True

    def _execute_unlock_node(self, col: int, row: int, *, _retried: bool = False) -> bool:
        items = self._tap_cell_and_inspect(col, row, "解锁", allow_zoom=not _retried)
        if self._has_danger_diamond(items):
            logger.warning("面板解锁：检测到钻石字样，立即安全取消")
            self._dismiss_node_card()
            return False
        # 四象限效果标签护栏：必须在「前往重置」跳过判定之前核对，既防误点领队/全体格，也防漂移撞到已解锁异象限格而漏解锁！
        mismatch = _card_quadrant_mismatch(col, row, items, frame_size=self._screen_size())
        if mismatch:
            logger.warning("面板解锁 (%d,%d)：%s，立即安全取消！", col, row, mismatch)
            self._dismiss_node_card()
            if not _retried and not self.nav.stop.is_set():
                logger.info("面板解锁 (%d,%d)：自动归中后重试一次", col, row)
                self._exit_and_reenter_board()
                return self._execute_unlock_node(col, row, _retried=True)
            return False
        card_btn_roi = self._ui_roi(BOARD_CARD_BTN_ROI, anchor="right")
        btn_state = self._classify_card_button_state(items, card_btn_roi=card_btn_roi)
        if btn_state == "unlocked":
            logger.info("面板解锁 (%d,%d)：按钮文字=unlocked（前往重置），节点已解锁，跳过", col, row)
            self._dismiss_node_card()
            return False
        if (col, row) in _CONNECT_SLOT_CELLS and self._is_connect_picker_open(items):
            logger.info("面板解锁 (%d,%d)：连结槽位已解锁，跳过", col, row)
            self._dismiss_node_card()
            return False
        action_btn = (
            find(items, "解锁", card_btn_roi, exact=True)
            or find(items, "确认", card_btn_roi, exact=True)
            or find(items, "确认", card_btn_roi)
            or next(
                (it for it in items if in_roi(it, card_btn_roi) and "解锁" in it.text and "解锁数" not in it.text),
                None,
            )
        )
        if btn_state not in ("locked_single", "locked_path") or action_btn is None:
            self._dismiss_node_card()
            if not _retried and not self.nav.stop.is_set():
                logger.info("面板解锁 (%d,%d)：未点中节点卡（btn_state=%s），自动归中后重试一次", col, row, btn_state)
                self._exit_and_reenter_board()
                return self._execute_unlock_node(col, row, _retried=True)
            logger.info("面板解锁 (%d,%d)：未出现解锁/确认按钮（btn_state=%s），跳过", col, row, btn_state)
            return False
        if self.dry_run:
            logger.info("[干跑] 面板解锁 (%d,%d)：已定位到「%s」，不消耗材料", col, row, action_btn.text.strip())
            self._dismiss_node_card()
            return True
        btn_label = action_btn.text.strip()
        expects_multi_modal = "确认" in btn_label
        self.nav.tap(center(action_btn), f"面板·{btn_label}({col},{row})")
        unlock_confirm_roi_16: Rect = (740, 520, 380, 140)
        unlock_confirm_roi = self._ui_roi(unlock_confirm_roi_16, anchor="center")
        modal_close_pt = self._ui_point(BTN_BOARD_MODAL_CLOSE, anchor="center")
        m_items: list[Any] = []
        has_multi_modal = False
        confirm_pt: tuple[int, int] | None = None
        # 多格批量解锁（「确认」）必弹「是否消耗道具进行解锁？+ 决定」二次确认窗，轮询至多 4 次不漏窗也不被淡入误关
        for poll_i in range(4 if expects_multi_modal else 1):
            self.nav._sleep(0.55 if expects_multi_modal else 0.95)
            _, m_items = self.nav.look(still_ok=True)
            if self._has_danger_diamond(m_items):
                logger.warning("面板解锁弹窗：检测到钻石字样，立即安全关闭")
                self.nav.tap(modal_close_pt, "安全关闭解锁弹窗")
                self.nav._sleep(0.8)
                self._dismiss_node_card()
                return False
            dec = find(m_items, "决定", unlock_confirm_roi) or find(m_items, "确定", unlock_confirm_roi)
            has_unlock_prompt = find(m_items, "是否消耗道具进行解锁") is not None
            if dec is not None:
                confirm_pt = center(dec)
                has_multi_modal = True
                break
            if has_unlock_prompt and poll_i >= 1 and not self._has_danger_diamond(m_items):
                # 第一步：在无畸变等高画布上裁剪按钮区放大 3× 做局部高对比度复检（先查 0 钻石）
                frame_m = getattr(self.nav, "_frame", None)
                ocr_m = getattr(self.nav, "ocr", None)
                read_fn_m = getattr(ocr_m, "read", None) if ocr_m is not None else None
                if (
                    isinstance(frame_m, np.ndarray)
                    and frame_m.size > 0
                    and float(np.std(frame_m)) > 5.0
                    and callable(read_fn_m)
                ):
                    fh_m, fw_m = frame_m.shape[:2]
                    img_m, _ = _board_canvas_frame(frame_m)
                    rx_m, ry_m, rw_m, rh_m = _board_canvas_roi(
                        unlock_confirm_roi_16,
                        fw_m,
                        fh_m,
                        anchor="center",
                        pad_x=45.0 if is_wide_aspect(fw_m, fh_m) else 0.0,
                    )
                    crop_m = img_m[ry_m : ry_m + rh_m, rx_m : rx_m + rw_m]
                    if crop_m.size > 0 and float(np.std(crop_m)) > 5.0:
                        big_m = cv2.resize(crop_m, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
                        hsv_m = cv2.cvtColor(big_m, cv2.COLOR_BGR2HSV)
                        wmask = ((hsv_m[:, :, 2] >= 185) & (hsv_m[:, :, 1] <= 80)).astype(np.uint8) * 255
                        bw_m = cv2.cvtColor(255 - wmask, cv2.COLOR_GRAY2BGR)
                        pad_x, pad_y = 24, 24
                        bw_pad_m = cv2.copyMakeBorder(
                            bw_m, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(255, 255, 255)
                        )
                        big_pad_m = cv2.copyMakeBorder(
                            big_m, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(255, 255, 255)
                        )
                        design_m = getattr(ocr_m, "design", None)
                        for cand_m in (bw_pad_m, big_pad_m):
                            try:
                                sub_m = read_fn_m(cand_m)
                            except Exception:
                                sub_m = []
                            if self._has_danger_diamond(sub_m):
                                logger.warning("面板解锁弹窗按钮区局部复检：检测到钻石字样，立即安全关闭")
                                self.nav.tap(modal_close_pt, "安全关闭解锁弹窗")
                                self.nav._sleep(0.8)
                                self._dismiss_node_card()
                                return False
                            hit_m = (
                                find(sub_m, "决定", exact=True)
                                or find(sub_m, "确定", exact=True)
                                or find(sub_m, "决定")
                                or find(sub_m, "确定")
                            )
                            if hit_m is not None:
                                hx, hy = center(hit_m)
                                ch_m, cw_m = cand_m.shape[:2]
                                if (
                                    isinstance(design_m, (tuple, list))
                                    and len(design_m) == 2
                                    and float(design_m[0]) > 0
                                    and float(design_m[1]) > 0
                                ):
                                    hx_px = float(hx) * (float(cw_m) / float(design_m[0]))
                                    hy_px = float(hy) * (float(ch_m) / float(design_m[1]))
                                else:
                                    hx_px = float(hx)
                                    hy_px = float(hy)
                                mapped_cx = rx_m + (hx_px - pad_x) / 3.0
                                mapped_cy = ry_m + (hy_px - pad_y) / 3.0
                                if rx_m <= mapped_cx <= rx_m + rw_m and ry_m <= mapped_cy <= ry_m + rh_m:
                                    dx_m, dy_m = _board_canvas_to_design(mapped_cx, mapped_cy, fw_m, fh_m)
                                    confirm_pt = (round(dx_m), round(dy_m))
                                    logger.info(
                                        "面板解锁 (%d,%d)：局部高对比度复检命中「决定」按钮 (%d,%d)",
                                        col,
                                        row,
                                        confirm_pt[0],
                                        confirm_pt[1],
                                    )
                                    break
                # 第二步：双重铁锁（确认「是否消耗道具进行解锁」+ 全帧与局部均 0 钻石）固定居中兜底
                if confirm_pt is None:
                    confirm_pt = self._ui_point(BTN_BOARD_MODAL_UNLOCK_OK, anchor="center")
                    logger.info(
                        "面板解锁 (%d,%d)：已确认道具解锁弹窗且 0 钻石，采用固定坐标兜底 %s 点击「决定」",
                        col,
                        row,
                        confirm_pt,
                    )
                has_multi_modal = True
                break
        if has_multi_modal and confirm_pt is not None:
            for attempt in range(2):
                tap_lbl = f"确认路径解锁({col},{row})" if attempt == 0 else f"确认路径解锁({col},{row})·补点"
                self.nav.tap(confirm_pt, tap_lbl)
                self.nav._sleep(1.85)
                # 若首次点击恰逢弹窗淡入被吞，补点一次；2 次后仍未关闭则说明材料或面板点数不足，点右上角 × 退出避免卡死
                _, after = self.nav.look(still_ok=True)
                if self._has_danger_diamond(after):
                    logger.warning("面板解锁弹窗：检测到钻石字样，立即安全关闭")
                    self.nav.tap(modal_close_pt, "安全关闭解锁弹窗")
                    self.nav._sleep(0.8)
                    self._dismiss_node_card()
                    return False
                if find(after, "是否消耗道具进行解锁") is None:
                    break
                dec2 = find(after, "决定", unlock_confirm_roi) or find(after, "确定", unlock_confirm_roi)
                if attempt == 0:
                    if dec2 is not None:
                        confirm_pt = center(dec2)
                    continue
                logger.warning("面板解锁 (%d,%d)：材料或面板点数不足，跳过该路径", col, row)
                ins_name = getattr(self, "_current_unlock_member", "") or self._active_member
                ins_key = canonical_member_name(ins_name) if ins_name else "__current__"
                self._insufficient_material_members.add(ins_key)
                self.nav.tap(modal_close_pt, "关闭材料不足弹窗")
                self.nav._sleep(0.7)
                self._dismiss_node_card()
                return False
        elif expects_multi_modal:
            ocr_summary = [
                str(getattr(it, "text", "") or "").strip()
                for it in m_items[:15]
                if str(getattr(it, "text", "") or "").strip()
            ]
            logger.warning(
                "面板解锁 (%d,%d)：点击「%s」后未出现路径解锁确认弹窗/决定按钮，安全关闭并返回失败（OCR=%s）",
                col,
                row,
                btn_label,
                ocr_summary,
            )
            if find(m_items, "是否消耗道具进行解锁") is not None:
                self.nav.tap(modal_close_pt, "关闭未识别解锁弹窗")
                self.nav._sleep(0.6)
            self._dismiss_node_card()
            return False
        elif not expects_multi_modal:
            # 单格解锁点击「解锁」后不得静默视为成功：复查是否仍停留在「解锁」态（未变为「前往重置」）或弹出材料/点数不足提示
            def _has_insufficient_msg(scr_items: list[Any]) -> bool:
                for it in scr_items:
                    t = str(getattr(it, "text", "") or "").strip().lower()
                    if any(
                        kw in t
                        for kw in (
                            "材料不足",
                            "道具不足",
                            "点数不足",
                            "面板点数不足",
                            "所持数不足",
                            "金币不足",
                            "数量不足",
                            "无法解锁",
                            "insufficient",
                            "not enough",
                        )
                    ):
                        return True
                return False

            def _card_still_locked(scr_items: list[Any]) -> bool:
                if find(scr_items, "前往重置", card_btn_roi) is not None:
                    return False
                return find(scr_items, "解锁", card_btn_roi, exact=True) is not None or any(
                    in_roi(it, card_btn_roi) and "解锁" in it.text and "解锁数" not in it.text
                    for it in scr_items
                )

            ins_msg = _has_insufficient_msg(m_items)
            still_locked = _card_still_locked(m_items)
            if not ins_msg and still_locked:
                self.nav._sleep(0.55)
                _, re_items = self.nav.look(still_ok=True)
                if self._has_danger_diamond(re_items):
                    logger.warning("面板解锁弹窗：检测到钻石字样，立即安全关闭")
                    self.nav.tap(modal_close_pt, "安全关闭解锁弹窗")
                    self.nav._sleep(0.8)
                    self._dismiss_node_card()
                    return False
                ins_msg = _has_insufficient_msg(re_items)
                still_locked = _card_still_locked(re_items)
            if ins_msg or still_locked:
                logger.warning(
                    "面板解锁 (%d,%d)：单格「解锁」未生效（%s），材料或面板点数不足，跳过该格",
                    col,
                    row,
                    "检测到材料/点数不足文案" if ins_msg else "节点卡仍保留「解锁」按钮",
                )
                ins_name = getattr(self, "_current_unlock_member", "") or self._active_member
                ins_key = canonical_member_name(ins_name) if ins_name else "__current__"
                self._insufficient_material_members.add(ins_key)
                if ins_msg:
                    self.nav.tap(modal_close_pt, "关闭材料不足弹窗")
                    self.nav._sleep(0.7)
                self._dismiss_node_card()
                return False
        self.nav._sleep(0.7)
        self._dismiss_node_card(expect_state="unlocked")
        return True

    def _run_member_resets(self, plan: MemberBoardPlan) -> int:
        self._last_reset_had_failure = False
        reset_targets = order_board_targets_nearest(
            compute_reset_roots(plan.reset_nodes, kept_nodes=plan.target_unlocked or None),
            preserve_prereq_order=False,
        )
        if not reset_targets:
            return 0
        logger.info(
            "【阶段1·重置】成员 %s（需重置 %d 格 → %d 次分支重置%s）",
            plan.member or "当前成员",
            len(plan.reset_nodes),
            len(reset_targets),
            " [干跑模式]" if self.dry_run else "",
        )
        self._ensure_ready_for_member(plan.member)
        defer_recenter = self.skip_if_matched and (
            plan.expected_points_remaining() is not None or plan.expected_unlocked_count_range() is not None
        )
        same_synced = bool(
            plan.member
            and self._camera_synced
            and not self._view_zoomed
            and canonical_member_name(self._active_member) == canonical_member_name(plan.member)
        )
        if plan.member:
            self.recenter_member_board(plan.member, recenter=not (defer_recenter or same_synced))
        if self._should_skip_member_nodes(plan):
            return 0
        if defer_recenter and (not self._camera_synced or self._view_zoomed):
            self._exit_and_reenter_board()
        done = 0
        self._last_reset_executed_cells = []
        stop_plan = getattr(self, "_reconcile_stop_plan", None)
        for idx_t, (col, row) in enumerate(reset_targets):
            if self.nav.stop.is_set():
                self._last_reset_had_failure = True
                break
            self._last_reset_node_outcome = ""
            if self._execute_reset_node(col, row):
                done += 1
                self._last_reset_executed_cells.append((col, row))
                # 自动校准重置阶段：每实际重置成功 1 次且仍有剩余候选分支时，顺手读取当前 HUD 余点/解锁数；
                # 1) 一旦已完全达标立刻早停，彻底避免视觉误判导致的几十次无效空跑；
                # 2) 若出现反向恶化（解锁数低于预期下限或剩余点数高于预期），立即熔断防止误砍真节点！
                if stop_plan is not None and idx_t + 1 < len(reset_targets) and not self.nav.stop.is_set():
                    pts_now = self._verify_member_points(stop_plan, phase="校准重置早停复核")
                    exp_rng = pts_now.get("expected_unlocked_range")
                    unl_ok = (
                        pts_now.get("unlocked_match") is True
                        if exp_rng is not None
                        else pts_now.get("unlocked_match") is not False
                    )
                    if pts_now.get("points_match") is True and unl_ok:
                        self._reconcile_early_matched = pts_now
                        logger.info(
                            "⚡ [自动校准早停] %s：已重置 %d 处后剩余点数与解锁数完全一致，跳过剩余 %d 处疑似多开分支",
                            plan.member or "当前成员",
                            done,
                            len(reset_targets) - idx_t - 1,
                        )
                        break
                    cur_u = pts_now.get("game_unlocked")
                    cur_rem = pts_now.get("game_points_remaining")
                    exp_rem_now = pts_now.get("expected_points_remaining")
                    if exp_rem_now is None:
                        exp_rem_now = stop_plan.expected_points_remaining()
                    exp_rng_now = exp_rng if exp_rng is not None else stop_plan.expected_unlocked_count_range()
                    worse_unl = isinstance(cur_u, int) and exp_rng_now is not None and cur_u < int(exp_rng_now[0])
                    worse_rem = isinstance(cur_rem, int) and isinstance(exp_rem_now, int) and cur_rem > exp_rem_now
                    if worse_unl or worse_rem:
                        logger.warning(
                            "🛑 [自动校准反向熔断] %s：已重置 %d 处后出现反向恶化（解锁数 %s vs 预期下限 %s；剩余点数 %s vs 预期 %s），"
                            "立即终止剩余 %d 处重置分支防止误删！",
                            plan.member or "当前成员",
                            done,
                            cur_u,
                            exp_rng_now[0] if exp_rng_now is not None else "-",
                            cur_rem,
                            exp_rem_now,
                            len(reset_targets) - idx_t - 1,
                        )
                        break
            elif self._last_reset_node_outcome != "skipped":
                # 节点未解锁或已被前序分支级联清除（outcome=="skipped"）属正常跳过；其余 False 均计入重置失败以防虚增账本
                self._last_reset_had_failure = True
        self._dismiss_node_card()
        return done

    def _run_member_unlocks(self, plan: MemberBoardPlan) -> int:
        raw_targets = compute_unlock_targets(
            plan.unlock_nodes, fast_path=self.fast_path, kept_nodes=plan.target_unlocked or None
        )
        # 提供 target_unlocked 且开启路径解锁时，compute_unlock_targets 已按分臂就近 + 严格唯一最短路径依赖排好序，
        # 绝不再经 order_board_targets_nearest 二次打乱（否则会将侧格排到主干末端前导致路径绕开中间格）。
        if self.fast_path and plan.target_unlocked:
            unlock_targets = raw_targets
        else:
            unlock_targets = order_board_targets_nearest(raw_targets, preserve_prereq_order=True)
        if not unlock_targets:
            return 0
        canon_m = canonical_member_name(plan.member) if plan.member else ""
        if self.skip_if_matched and canon_m and canon_m in self._skip_nodes_members:
            logger.info("⚡ [余点一致跳过] %s：阶段1已确认余点与解锁数一致，直接跳过解锁", plan.member)
            return 0
        logger.info(
            "【阶段2·解锁】成员 %s（需解锁 %d 格 → %d 次%s解锁%s）",
            plan.member or "当前成员",
            len(plan.unlock_nodes),
            len(unlock_targets),
            "路径" if self.fast_path else "逐格",
            " [干跑模式]" if self.dry_run else "",
        )
        self._ensure_ready_for_member(plan.member)
        defer_recenter = self.skip_if_matched and (
            plan.expected_points_remaining() is not None or plan.expected_unlocked_count_range() is not None
        )
        same_synced = bool(
            plan.member
            and self._camera_synced
            and not self._view_zoomed
            and canonical_member_name(self._active_member) == canonical_member_name(plan.member)
        )
        if plan.member:
            self.recenter_member_board(plan.member, recenter=not (defer_recenter or same_synced))
        if self._should_skip_member_nodes(plan):
            return 0
        if defer_recenter and (not self._camera_synced or self._view_zoomed):
            self._exit_and_reenter_board()
        done = 0
        prev_unlock_member = getattr(self, "_current_unlock_member", "")
        self._current_unlock_member = plan.member or self._active_member
        try:
            for col, row in unlock_targets:
                if self.nav.stop.is_set():
                    break
                if self._execute_unlock_node(col, row):
                    done += 1
        finally:
            self._current_unlock_member = prev_unlock_member
        self._dismiss_node_card()
        return done

    def _read_digits_from_crop(
        self,
        roi: Rect,
        *,
        max_digits: int = 4,
        max_value: int | None = None,
        roi_anchor: str = "right",
    ) -> int | None:
        """个位数/小号白字精读兜底：无畸变画布裁剪 → 3× 放大 → 提取高亮白字转黑字白底留白 → 优先通用 OCR，再直调 RapidOCR rec-only。"""
        frame = self.nav._frame
        ocr = getattr(self.nav, "ocr", None)
        if not isinstance(frame, np.ndarray) or frame.size == 0 or ocr is None:
            return None
        fh, fw = frame.shape[:2]
        img, _ = _board_canvas_frame(frame)
        ih, iw = img.shape[:2]
        rx, ry, rw, rh = _board_canvas_roi(roi, fw, fh, anchor=roi_anchor)
        crop = img[max(0, ry) : min(ih, ry + rh), max(0, rx) : min(iw, rx + rw)]
        if crop.size == 0 or float(np.std(crop)) <= 5.0:
            return None

        def _in_bounds(v: int) -> bool:
            if v < 0:
                return False
            if max_value is not None and v > max_value:
                return False
            return True

        pat = re.compile(rf"\d{{1,{max_digits}}}")
        big = cv2.resize(crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        hsv = cv2.cvtColor(big, cv2.COLOR_BGR2HSV)
        # 游戏数字为高亮度低饱和纯白字，先剥离触及四边的顶栏/胶囊白色边框连通域与极小噪点，再转黑字白底留白便于识别
        mask = ((hsv[:, :, 2] >= 190) & (hsv[:, :, 1] <= 70)).astype(np.uint8) * 255
        mh, mw = mask.shape[:2]
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels > 1:
            clean = np.zeros_like(mask)
            for lbl_idx in range(1, num_labels):
                cx_b = int(stats[lbl_idx, cv2.CC_STAT_LEFT])
                cy_b = int(stats[lbl_idx, cv2.CC_STAT_TOP])
                cw_b = int(stats[lbl_idx, cv2.CC_STAT_WIDTH])
                ch_b = int(stats[lbl_idx, cv2.CC_STAT_HEIGHT])
                area_b = int(stats[lbl_idx, cv2.CC_STAT_AREA])
                if cx_b <= 1 or cy_b <= 1 or (cx_b + cw_b) >= mw - 1 or (cy_b + ch_b) >= mh - 1:
                    continue
                if area_b < 40 or ch_b < 18:
                    continue
                clean[labels == lbl_idx] = 255
            if int(np.count_nonzero(clean)) >= 15:
                mask = clean
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        bw = cv2.cvtColor(255 - mask, cv2.COLOR_GRAY2BGR)
        bw_pad = cv2.copyMakeBorder(bw, 28, 28, 36, 36, cv2.BORDER_CONSTANT, value=(255, 255, 255))

        read_fn = getattr(ocr, "read", None)
        if callable(read_fn):
            for cand_img in (bw_pad, cv2.copyMakeBorder(big, 20, 20, 28, 28, cv2.BORDER_CONSTANT, value=(255, 255, 255))):
                try:
                    sub_items = read_fn(cand_img)
                except Exception:
                    sub_items = []
                for it in sorted(sub_items, key=lambda x: x.x, reverse=True):
                    txt = it.text.strip().replace(",", "").replace(" ", "")
                    if pat.fullmatch(txt):
                        val = int(txt)
                        if _in_bounds(val):
                            return val

        # RapidOCR 识别专通道（直调 text_recognizer 绕过 DBNet 文本检测器丢弃孤立单数字 0~9）
        rapid = getattr(ocr, "_rapid", None)
        text_rec = getattr(rapid, "text_recognizer", None) if rapid is not None else None
        if callable(text_rec) or callable(rapid):
            import unicodedata

            ys, xs = np.nonzero(mask)
            raw_pad = cv2.copyMakeBorder(big, 10, 10, 24, 24, cv2.BORDER_REPLICATE)
            # 优先去背景二值化紧框 tight，其次紧框原图 big[y0:y1, x0:x1]，最后兜底 raw_pad，避免胶囊亮边误拼尾数字
            rec_cands: list[np.ndarray] = []
            tight: np.ndarray | None = None
            if xs.size >= 15 and ys.size >= 15:
                x0, x1 = max(0, int(xs.min()) - 10), min(bw.shape[1], int(xs.max()) + 11)
                y0, y1 = max(0, int(ys.min()) - 8), min(bw.shape[0], int(ys.max()) + 9)
                tight = cv2.copyMakeBorder(bw[y0:y1, x0:x1], 12, 12, 18, 18, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                rec_cands.append(tight)
                rec_cands.append(big[y0:y1, x0:x1])
            rec_cands.append(raw_pad)
            rec_res = None
            if callable(text_rec):
                try:
                    rec_res, _ = text_rec(rec_cands)
                except Exception:
                    rec_res = None
            elif callable(rapid) and tight is not None:
                try:
                    rec_res, _ = rapid(tight, use_det=False, use_cls=False, use_rec=True)
                except Exception:
                    rec_res = None
            if rec_res:
                for entry in rec_res:
                    raw_txt = str(entry[0] if len(entry) == 2 else entry[1]).strip()
                    norm = unicodedata.normalize("NFKC", raw_txt)
                    cleaned = (
                        norm.strip(" ¥￥$·.,")
                        .replace(",", "")
                        .replace(" ", "")
                        .replace("O", "0")
                        .replace("o", "0")
                        .replace("I", "1")
                        .replace("l", "1")
                        .replace("|", "1")
                    )
                    if pat.fullmatch(cleaned):
                        val = int(cleaned)
                        if _in_bounds(val):
                            return val
        return None

    def _current_remaining_points(
        self,
        items: list[Any] | None = None,
        max_points: int | None = None,
    ) -> int | None:
        """读取面板右上角该角色的剩余面板点数（全帧 OCR 优先，个位数 0~9 自动触发高对比度二值化 + rec-only 精读，并按合理上界拒收粘连脏读）。"""
        if items is None:
            _, items = self.nav.look(still_ok=True)
        upper = 400 if max_points is None else max(0, int(max_points))
        pill_roi = self._ui_roi(BOARD_POINTS_PILL_ROI, anchor="right")
        cands = [it for it in items if in_roi(it, pill_roi)]
        cands.sort(key=lambda it: it.x)
        for it in cands:
            txt = (
                it.text.strip()
                .replace(",", "")
                .replace("O", "0")
                .replace("o", "0")
                .replace("I", "1")
                .replace("l", "1")
                .replace("|", "1")
            )
            if re.fullmatch(r"\d{1,4}", txt):
                val = int(txt)
                if 0 <= val <= upper:
                    return val
        return self._read_digits_from_crop(BOARD_POINTS_DIGIT_ROI, max_digits=4, max_value=upper, roi_anchor="right")

    def _should_skip_member_nodes(self, plan: MemberBoardPlan) -> bool:
        """当开启 skip_if_matched 且实机剩余点数与解锁数均已完全吻合网页预期时，直接跳过该成员的格子重置/解锁。"""
        if not self.skip_if_matched:
            return False
        exp_rem = plan.expected_points_remaining()
        if exp_rem is None:
            return False
        rng = plan.expected_unlocked_count_range()
        max_pts = (
            int(plan.points_total)
            if (plan.points_total is not None and int(plan.points_total) > 0)
            else max(400, int(exp_rem))
        )
        game_rem: int | None = None
        game_unl: int | None = None
        # 切人后右上角个位余点(0/1)与右下角解锁数偶发淡入或单帧漏读，缺失时最多补读 2 次，杜绝误判不跳过而逐格空检
        for attempt in range(3):
            if attempt > 0:
                self.nav._sleep(0.35)
            _, items = self.nav.look(still_ok=True)
            game_rem = self._current_remaining_points(items, max_points=max_pts)
            game_unl = self._current_unlocked_count(items)
            if game_rem is not None and (rng is None or game_unl is not None):
                break
        if game_rem is None or game_rem != exp_rem:
            logger.debug(
                "[余点一致检测未跳过] %s：game_rem=%s vs exp_rem=%s, game_unl=%s, rng=%s",
                plan.member or "当前成员",
                game_rem,
                exp_rem,
                game_unl,
                rng,
            )
            return False
        if rng is not None:
            if game_unl is None or not (rng[0] <= game_unl <= rng[1]):
                logger.debug(
                    "[余点一致检测未跳过] %s：解锁数不符 game_unl=%s vs rng=%s (rem=%d==%d)",
                    plan.member or "当前成员",
                    game_unl,
                    rng,
                    game_rem,
                    exp_rem,
                )
                return False
        if plan.member:
            canon_m = canonical_member_name(plan.member)
            self._skip_nodes_members.add(canon_m)
            unl_matched = True if rng is not None else None
            v_ok = bool(unl_matched is True)
            self._skip_nodes_info[canon_m] = {
                "game_points_remaining": game_rem,
                "expected_points_remaining": exp_rem,
                "points_match": True,
                "game_unlocked": game_unl,
                "expected_unlocked_range": list(rng) if rng is not None else None,
                "unlocked_match": unl_matched,
                "verified_ok": v_ok,
                "status": "confirmed" if v_ok else "unverified_ocr",
            }
        logger.info(
            "⚡ [余点一致跳过] %s：剩余点数 (%d == %d)%s，跳过节点重置/解锁",
            plan.member or "当前成员",
            game_rem,
            exp_rem,
            f"、解锁数 ({game_unl})" if game_unl is not None else "",
        )
        return True

    def _verify_member_points(self, plan: MemberBoardPlan, *, phase: str = "点数校验") -> dict[str, Any]:
        """对比游戏内当前角色剩余面板点数与解锁格数（严格双项门禁 + 最多 3 帧稳态确认）。"""
        self._dismiss_node_card()
        exp_rem = plan.expected_points_remaining()
        exp_unl_range = plan.expected_unlocked_count_range()
        max_pts = (
            int(plan.points_total)
            if (plan.points_total is not None and int(plan.points_total) > 0)
            else max(400, int(exp_rem or 0))
        )
        game_rem: int | None = None
        game_unlocked: int | None = None
        match: bool | None = None
        unlocked_match: bool | None = None

        for attempt in range(3):
            if attempt > 0:
                if self.nav.stop.is_set():
                    break
                self.nav._sleep(0.45)
            _, items = self.nav.look(still_ok=True)
            cur_rem = self._current_remaining_points(items, max_points=max_pts)
            if cur_rem is not None and exp_rem is not None and cur_rem != exp_rem:
                crop_rem = self._read_digits_from_crop(BOARD_POINTS_DIGIT_ROI, max_digits=4, max_value=max_pts)
                if crop_rem is not None and crop_rem == exp_rem:
                    logger.debug(
                        "[%s] %s：全帧余点读数 %d 与预期 %d 不符，局部精读交叉复核为 %d，采用精读结果",
                        phase,
                        plan.member or "当前成员",
                        cur_rem,
                        exp_rem,
                        crop_rem,
                    )
                    cur_rem = crop_rem
            cur_unl = self._current_unlocked_count(items)
            # 3 帧稳态确认中保留最近一次有效读数，避免末帧偶发闪帧漏读将已读到的合法数值覆盖成 None
            if cur_rem is not None:
                game_rem = cur_rem
            if cur_unl is not None:
                game_unlocked = cur_unl
            match = (game_rem == exp_rem) if (game_rem is not None and exp_rem is not None) else None
            if exp_unl_range is not None and game_unlocked is not None:
                unlocked_match = exp_unl_range[0] <= game_unlocked <= exp_unl_range[1]
            else:
                unlocked_match = None
            if match is True and unlocked_match is True:
                break
            if exp_rem is None and exp_unl_range is None and game_rem is not None and game_unlocked is not None:
                break

        verified_ok = bool(match is True and unlocked_match is True)
        if verified_ok:
            status = "confirmed"
        elif match is False or unlocked_match is False:
            status = "mismatch"
        else:
            status = "unverified_ocr"

        unl_desc = str(game_unlocked) if game_unlocked is not None else "未知"
        if exp_unl_range is not None:
            lo_u, hi_u = exp_unl_range
            exp_u_txt = f"{lo_u}" if lo_u == hi_u else f"{lo_u}~{hi_u}"
            if game_unlocked is not None:
                if unlocked_match:
                    unl_desc = f"{game_unlocked}/{exp_u_txt}格"
                else:
                    delta_u = game_unlocked - lo_u if game_unlocked < lo_u else game_unlocked - hi_u
                    unl_desc = f"{game_unlocked}/{exp_u_txt}格({delta_u:+d})"
            else:
                unl_desc = f"未知/{exp_u_txt}格"

        member_lbl = plan.member or "当前成员"
        if status == "confirmed":
            logger.info(
                "✅ [%s] %s：双项确认一致（剩余点数 游戏 %d == 网页预期 %d；解锁数 %s）",
                phase,
                member_lbl,
                game_rem,
                exp_rem,
                unl_desc,
            )
        elif status == "mismatch":
            pts_diff = f"（差值 {game_rem - exp_rem:+d}）" if (game_rem is not None and exp_rem is not None) else ""
            logger.warning(
                "❌ [%s] %s：存在偏差（剩余点数 游戏 %s vs 网页预期 %s%s；解锁数 %s）",
                phase,
                member_lbl,
                game_rem if game_rem is not None else "未知",
                exp_rem if exp_rem is not None else "未知",
                pts_diff,
                unl_desc,
            )
        else:
            logger.warning(
                "⚠️ [%s] %s：OCR 未确认（剩余点数 游戏 %s vs 网页预期 %s；解锁数 %s）",
                phase,
                member_lbl,
                game_rem if game_rem is not None else "未知",
                exp_rem if exp_rem is not None else "未知",
                unl_desc,
            )

        return {
            "game_points_remaining": game_rem,
            "expected_points_remaining": exp_rem,
            "points_match": match,
            "game_unlocked": game_unlocked,
            "expected_unlocked_range": list(exp_unl_range) if exp_unl_range is not None else None,
            "unlocked_match": unlocked_match,
            "verified_ok": verified_ok,
            "status": status,
        }

    def _auto_reconcile_on_mismatch(self, plan: MemberBoardPlan, pts_info: dict[str, Any]) -> dict[str, Any]:
        """完成校验发现剩余点数或解锁格数与网页预期不符时，基于「点开看按钮文字真相 + 树外边界 F / 目标叶节点 L」自动校准补漏（不再调用视觉像素扫描）。"""
        if self.dry_run or self.nav.stop.is_set():
            return pts_info
        pts_bad = pts_info.get("points_match") is False
        unl_bad = pts_info.get("unlocked_match") is False
        if not (pts_bad or unl_bad):
            return pts_info
        if not (plan.target_unlocked or plan.reset_nodes or plan.unlock_nodes):
            return pts_info
        member_label = plan.member or "当前成员"
        canon_m = canonical_member_name(plan.member) if plan.member else "__current__"

        def _is_ins_member() -> bool:
            ins_set = getattr(self, "_insufficient_material_members", set())
            return canon_m in ins_set or (not plan.member and "__current__" in ins_set)

        def _is_dual_ok(info: dict[str, Any]) -> bool:
            exp_r = info.get("expected_unlocked_range")
            u_ok = info.get("unlocked_match") is True if exp_r is not None else info.get("unlocked_match") is not False
            return info.get("points_match") is True and u_ok

        def _hud_flags(info: dict[str, Any]) -> tuple[bool, bool, bool]:
            g_u = info.get("game_unlocked")
            g_p = info.get("game_points_remaining")
            e_p = info.get("expected_points_remaining")
            if e_p is None:
                e_p = plan.expected_points_remaining()
            e_r = info.get("expected_unlocked_range")
            u_match = info.get("unlocked_match")
            has_rng = isinstance(e_r, (list, tuple)) and len(e_r) == 2
            missing_only = (
                isinstance(g_u, int)
                and has_rng
                and g_u <= int(e_r[0])
                and isinstance(g_p, int)
                and isinstance(e_p, int)
                and g_p >= e_p
            )
            has_excess = (not missing_only) and (
                (isinstance(g_u, int) and has_rng and g_u > int(e_r[1]))
                or (isinstance(g_p, int) and isinstance(e_p, int) and g_p < e_p)
            )
            has_missing = (isinstance(g_u, int) and has_rng and g_u < int(e_r[0])) or (
                u_match is None and isinstance(g_p, int) and isinstance(e_p, int) and g_p > e_p
            )
            return missing_only, has_excess, has_missing

        missing_only_init, has_excess_init, _ = _hud_flags(pts_info)
        if _is_ins_member() and not has_excess_init:
            logger.info(
                "⏭️ [自动校准跳过] %s：本轮解锁已因材料或面板点数不足跳过且无多开，免去无效点开复查",
                member_label,
            )
            return pts_info

        logger.info(
            "🔧 [自动校准] %s 检测到偏差（剩余点数 %s vs 预期 %s，解锁数 %s），启动点开按钮文字真相校准…",
            member_label,
            pts_info.get("game_points_remaining"),
            pts_info.get("expected_points_remaining"),
            pts_info.get("game_unlocked"),
        )

        cur_info = dict(pts_info)
        matched_early: dict[str, Any] | None = None
        total_resets = 0
        total_unlocks = 0
        all_reset_cells: list[tuple[int, int]] = []

        def _run_reset_batch(nodes_to_reset: list[tuple[int, int]]) -> tuple[int, dict[str, Any] | None]:
            if not nodes_to_reset or self.nav.stop.is_set():
                return 0, None
            batch_plan = MemberBoardPlan(
                member=plan.member,
                reset_nodes=list(nodes_to_reset),
                target_unlocked=list(plan.target_unlocked),
            )
            self._reconcile_early_matched = None
            self._last_reset_executed_cells = []
            prev_stop_plan = getattr(self, "_reconcile_stop_plan", None)
            self._reconcile_stop_plan = plan
            try:
                cnt = self._run_member_resets(batch_plan)
            finally:
                self._reconcile_stop_plan = prev_stop_plan
            exec_cells = list(getattr(self, "_last_reset_executed_cells", None) or [])
            if exec_cells:
                all_reset_cells.extend(exec_cells)
            elif cnt > 0:
                all_reset_cells.extend(nodes_to_reset)
            early = self._reconcile_early_matched
            self._reconcile_early_matched = None
            return cnt, early

        # 阶段 A：计划格极速点开复核（漏重置/漏解锁原地补完）
        plan_reset_roots = compute_reset_roots(plan.reset_nodes, kept_nodes=plan.target_unlocked or None)
        plan_unlock_targets = compute_unlock_targets(
            plan.unlock_nodes, fast_path=self.fast_path, kept_nodes=plan.target_unlocked or None
        )
        if plan_reset_roots:
            if missing_only_init:
                logger.warning(
                    "🛡️ [自动校准防误删] %s：HUD 显示只缺不多，跳过阶段 A 的 %d 处重置复核",
                    member_label,
                    len(plan_reset_roots),
                )
            elif not self.nav.stop.is_set():
                cnt_a_r, early_a_r = _run_reset_batch(plan_reset_roots)
                total_resets += cnt_a_r
                if early_a_r is not None:
                    matched_early = early_a_r
                    cur_info = early_a_r
                elif cnt_a_r > 0 and not self.nav.stop.is_set():
                    cur_info = self._verify_member_points(plan, phase="校准阶段A重置后复核")
                    if _is_dual_ok(cur_info):
                        matched_early = cur_info

        if matched_early is None and plan_unlock_targets and not _is_ins_member() and not self.nav.stop.is_set():
            u_plan_a = MemberBoardPlan(
                member=plan.member,
                unlock_nodes=list(plan_unlock_targets),
                target_unlocked=list(plan.target_unlocked),
            )
            cnt_a_u = self._run_member_unlocks(u_plan_a)
            total_unlocks += cnt_a_u
            if cnt_a_u > 0 and not self.nav.stop.is_set():
                cur_info = self._verify_member_points(plan, phase="校准阶段A解锁后复核")
                if _is_dual_ok(cur_info):
                    matched_early = cur_info

        # 阶段 B：树外边界 F 点开验真清多开（仅当 HUD 仍明确多开时触发）
        missing_only_b, has_excess_b, _ = _hud_flags(cur_info)
        if matched_early is None and has_excess_b and not missing_only_b and plan.target_unlocked and not self.nav.stop.is_set():
            frontier = compute_target_outer_frontier(plan.target_unlocked, excluded=plan_reset_roots)
            if frontier:
                logger.info(
                    "🔧 [自动校准·阶段B] %s：HUD 仍有多开，点开树外边界 %d 格验真清理…",
                    member_label,
                    len(frontier),
                )
                cnt_b_r, early_b_r = _run_reset_batch(frontier)
                total_resets += cnt_b_r
                if early_b_r is not None:
                    matched_early = early_b_r
                    cur_info = early_b_r
                elif cnt_b_r > 0 and not self.nav.stop.is_set():
                    cur_info = self._verify_member_points(plan, phase="校准阶段B后复核")
                    if _is_dual_ok(cur_info):
                        matched_early = cur_info

        # 阶段 C：目标叶节点 L 点开验真补漏开（仅当 HUD 仍明确漏开且未缺材料时触发）
        _, _, has_missing_c = _hud_flags(cur_info)
        if matched_early is None and plan.target_unlocked and not self.nav.stop.is_set():
            g_p_c = cur_info.get("game_points_remaining")
            e_p_c = cur_info.get("expected_points_remaining")
            if e_p_c is None:
                e_p_c = plan.expected_points_remaining()
            if (
                cur_info.get("unlocked_match") is True
                and isinstance(g_p_c, int)
                and isinstance(e_p_c, int)
                and g_p_c > e_p_c
            ):
                logger.info(
                    "🔧 [自动校准·阶段C跳过] %s：已解锁格数已吻合预期（余点 %d > 预期 %d，多源自升级新增点数），免全叶复查",
                    member_label,
                    g_p_c,
                    e_p_c,
                )
            elif has_missing_c and not _is_ins_member():
                non_sock_targets = [
                    (int(c), int(r)) for c, r in plan.target_unlocked if (int(c), int(r)) not in _CONNECT_SLOT_CELLS
                ]
                plan_u_set = set(plan_unlock_targets)
                leaf_targets = [
                    c for c in compute_unlock_targets(non_sock_targets, fast_path=True) if c not in plan_u_set
                ]
                if leaf_targets:
                    logger.info(
                        "🔧 [自动校准·阶段C] %s：HUD 仍有漏开，点开目标叶节点 %d 格验真补解…",
                        member_label,
                        len(leaf_targets),
                    )
                    self._ensure_ready_for_member(plan.member)
                    if plan.member:
                        same_synced = bool(
                            self._camera_synced
                            and not self._view_zoomed
                            and canonical_member_name(self._active_member) == canonical_member_name(plan.member)
                        )
                        self.recenter_member_board(plan.member, recenter=not same_synced)
                    prev_unlock_member = getattr(self, "_current_unlock_member", "")
                    self._current_unlock_member = plan.member or self._active_member
                    try:
                        for idx_l, (col, row) in enumerate(leaf_targets):
                            if self.nav.stop.is_set() or _is_ins_member():
                                break
                            if self._execute_unlock_node(col, row):
                                total_unlocks += 1
                                if idx_l + 1 < len(leaf_targets) and not self.nav.stop.is_set():
                                    cur_info = self._verify_member_points(plan, phase="校准叶节点早停复核")
                                    if _is_dual_ok(cur_info):
                                        matched_early = cur_info
                                        break
                    finally:
                        self._current_unlock_member = prev_unlock_member
                    self._dismiss_node_card()

        # 阶段 D：受影响外圈连结槽补装 + 最终复核
        fix_connects = 0
        if total_resets > 0 and self.equip_connect_cards and plan.connect_cards and not self.nav.stop.is_set():
            # 中心 (0,0) 槽永久解锁且不会被分支重置卸下；仅复核与实际执行重置分支处于同一象限的外圈连结槽 ((±7,0)/(0,-7))
            reset_quads = {_quadrant_id(c, r) for c, r in all_reset_cells}
            affected_slots = [
                s
                for s in plan.connect_cards
                if (int(s.col), int(s.row)) != (0, 0) and _quadrant_id(int(s.col), int(s.row)) in reset_quads
            ]
            if affected_slots:
                logger.info(
                    "🔧 [自动校准] %s：已执行分支重置，复核并补装受影响的 %d 张外圈连结卡…",
                    member_label,
                    len(affected_slots),
                )
                fix_connects = self._run_member_connect_cards(
                    MemberBoardPlan(member=plan.member, connect_cards=affected_slots)
                )

        updated = dict(cur_info)
        if not self.nav.stop.is_set():
            if matched_early is not None and fix_connects == 0:
                updated = dict(matched_early)
            elif total_resets > 0 or total_unlocks > 0 or fix_connects > 0:
                updated = self._verify_member_points(plan, phase="校准后复核")
        updated["reconcile_resets"] = total_resets
        updated["reconcile_unlocks"] = total_unlocks
        if fix_connects:
            updated["reconcile_connect_cards"] = fix_connects
        return updated

    @staticmethod
    def _log_final_remaining_summary(
        plan: BoardPlan,
        summary: dict[str, dict[str, Any]],
    ) -> None:
        """执行完毕后统计并输出全员剩余点数（方块）与已解锁格数核对汇总，便于用户一眼排查。"""
        if not plan.members:
            return
        lines: list[str] = ["========== 自动调面板 · 最终剩余方块/点数核对汇总 =========="]
        tot_game_pts = 0
        tot_exp_pts = 0
        tot_game_pts_n = 0
        tot_exp_pts_n = 0
        tot_game_unl = 0
        tot_exp_unl_lo = 0
        tot_exp_unl_hi = 0
        tot_game_unl_n = 0
        tot_exp_unl_n = 0
        matched_cnt = 0
        checked_cnt = 0
        unverified_members: list[str] = []
        mismatch_members: list[str] = []

        for idx, m in enumerate(plan.members):
            key = m.member or f"member_{idx}"
            info = summary.get(key, {})
            g_pts = info.get("game_points_remaining")
            e_pts = info.get("expected_points_remaining")
            if e_pts is None:
                e_pts = m.expected_points_remaining()
            g_unl = info.get("game_unlocked")
            e_unl_range = info.get("expected_unlocked_range")
            if e_unl_range is None:
                r = m.expected_unlocked_count_range()
                e_unl_range = list(r) if r is not None else None

            pts_ok = info.get("points_match")
            unl_ok = info.get("unlocked_match")
            st = info.get("status")
            v_ok = info.get("verified_ok")
            if st is None and v_ok is None and pts_ok is None and unl_ok is None and g_pts is None and g_unl is None:
                has_any_op = bool(
                    compute_reset_roots(m.reset_nodes, kept_nodes=m.target_unlocked or None)
                    or compute_unlock_targets(m.unlock_nodes, kept_nodes=m.target_unlocked or None)
                    or m.connect_cards
                )
                if not has_any_op:
                    st = "no_op"

            if st == "no_op":
                exp_pts_part = f"预期余点 {e_pts}" if isinstance(e_pts, int) else "预期余点 -"
                if isinstance(e_unl_range, list) and len(e_unl_range) == 2:
                    lo_u, hi_u = int(e_unl_range[0]), int(e_unl_range[1])
                    exp_u_s = f"{lo_u}" if lo_u == hi_u else f"{lo_u}~{hi_u}"
                    exp_unl_part = f"解锁数 {exp_u_s}"
                else:
                    exp_unl_part = "解锁数 -"
                lines.append(f"  ⏭️ {key}：无变更跳过（{exp_pts_part} / {exp_unl_part}）")
                continue

            if isinstance(g_pts, int):
                tot_game_pts += g_pts
                tot_game_pts_n += 1
            if isinstance(e_pts, int):
                tot_exp_pts += e_pts
                tot_exp_pts_n += 1
            if isinstance(g_unl, int):
                tot_game_unl += g_unl
                tot_game_unl_n += 1
            if isinstance(e_unl_range, list) and len(e_unl_range) == 2:
                tot_exp_unl_lo += int(e_unl_range[0])
                tot_exp_unl_hi += int(e_unl_range[1])
                tot_exp_unl_n += 1

            if st is None or v_ok is None:
                if pts_ok is True and unl_ok is True:
                    v_ok = True
                    st = "confirmed"
                elif pts_ok is False or unl_ok is False:
                    v_ok = False
                    st = "mismatch"
                elif pts_ok is not None or unl_ok is not None or e_pts is not None or e_unl_range is not None:
                    v_ok = False
                    st = "unverified_ocr"
                else:
                    v_ok = False
                    st = ""

            if st in ("confirmed", "unverified_ocr", "mismatch"):
                checked_cnt += 1
                if v_ok and st == "confirmed":
                    matched_cnt += 1
                    icon = "✅"
                    st_tag = ""
                elif st == "mismatch":
                    mismatch_members.append(key)
                    icon = "❌"
                    st_tag = " [偏差]"
                else:
                    unverified_members.append(key)
                    icon = "⚠️"
                    st_tag = " [OCR 未确认]"
            else:
                icon = "•"
                st_tag = ""

            if isinstance(g_pts, int) and isinstance(e_pts, int):
                pts_txt = f"{g_pts}/{e_pts}点({g_pts - e_pts:+d})"
            elif isinstance(g_pts, int):
                pts_txt = f"{g_pts}点"
            elif isinstance(e_pts, int):
                pts_txt = f"未读/预期{e_pts}点"
            else:
                pts_txt = "-"

            if isinstance(g_unl, int) and isinstance(e_unl_range, list) and len(e_unl_range) == 2:
                lo_u, hi_u = int(e_unl_range[0]), int(e_unl_range[1])
                exp_u_s = f"{lo_u}" if lo_u == hi_u else f"{lo_u}~{hi_u}"
                unl_txt = f"{g_unl}/{exp_u_s}格"
            elif isinstance(g_unl, int):
                unl_txt = f"{g_unl}格"
            elif isinstance(e_unl_range, list) and len(e_unl_range) == 2:
                lo_u, hi_u = int(e_unl_range[0]), int(e_unl_range[1])
                exp_u_s = f"{lo_u}" if lo_u == hi_u else f"{lo_u}~{hi_u}"
                unl_txt = f"未读/预期{exp_u_s}格"
            else:
                unl_txt = "-"

            lines.append(f"  {icon} {key}：剩余点数 {pts_txt} | 解锁数 {unl_txt}{st_tag}")

        lines.append("------------------------------------------------------------")
        if tot_game_pts_n and tot_exp_pts_n and tot_game_pts_n == tot_exp_pts_n:
            lines.append(
                f"  剩余点数(方块)总计：游戏实测 {tot_game_pts} 点 / 网页预期 {tot_exp_pts} 点（差值 {tot_game_pts - tot_exp_pts:+d} 点）"
            )
        elif tot_game_pts_n:
            lines.append(f"  剩余点数(方块)总计：游戏实测合计 {tot_game_pts} 点（已读取 {tot_game_pts_n} 人；预期合计 {tot_exp_pts} 点）")
        elif tot_exp_pts_n:
            lines.append(f"  网页预期剩余点数(方块)总计：{tot_exp_pts} 点（{tot_exp_pts_n} 人）")
        if tot_game_unl_n and tot_exp_unl_n and tot_game_unl_n == tot_exp_unl_n:
            if tot_exp_unl_lo == tot_exp_unl_hi:
                lines.append(
                    f"  已解锁格数总计：游戏实测 {tot_game_unl} 格 / 计划目标 {tot_exp_unl_lo} 格（差值 {tot_game_unl - tot_exp_unl_lo:+d} 格）"
                )
            else:
                if tot_exp_unl_lo <= tot_game_unl <= tot_exp_unl_hi:
                    diff_s = "区间内一致"
                else:
                    nearest = tot_exp_unl_lo if tot_game_unl < tot_exp_unl_lo else tot_exp_unl_hi
                    diff_s = f"差值 {tot_game_unl - nearest:+d} 格"
                lines.append(
                    f"  已解锁格数总计：游戏实测 {tot_game_unl} 格 / 计划目标 {tot_exp_unl_lo}~{tot_exp_unl_hi} 格（{diff_s}）"
                )
        elif tot_game_unl_n:
            lines.append(f"  已解锁格数总计：游戏实测合计 {tot_game_unl} 格（已读取 {tot_game_unl_n} 人）")
        if checked_cnt:
            if not mismatch_members and not unverified_members:
                lines.append(f"  校验结论：全部 {matched_cnt}/{checked_cnt} 人双项确认 100% 一致！")
            else:
                parts: list[str] = [f"双项确认通过 {matched_cnt}/{checked_cnt} 人"]
                if unverified_members:
                    parts.append(f"OCR 未确认：{', '.join(unverified_members)}")
                if mismatch_members:
                    parts.append(f"存在偏差：{', '.join(mismatch_members)}")
                lines.append(f"  校验结论：{'；'.join(parts)}")
        mat_lines = format_board_materials_lines(plan.materials)
        if mat_lines:
            lines.append("------------------------------------------------------------")
            lines.extend(mat_lines)
        lines.append("============================================================")
        logger.info("\n".join(lines))

    def _is_connect_picker_open(self, items: list[Any]) -> bool:
        rarity_roi = self._ui_roi((920, 180, 260, 80), anchor="right")
        unequip_roi = self._ui_roi((690, 250, 160, 130), anchor="right")
        cur_sel_roi = self._ui_roi((690, 250, 530, 340), anchor="right")
        return (
            find(items, "稀有度", rarity_roi) is not None
            or find(items, "卸下", unequip_roi) is not None
            or find(items, "当前选择", cur_sel_roi) is not None
            or find(items, "范围内的Holo成员面板效果") is not None
        )

    def _wait_connect_grid_ready(self, timeout_s: float = 1.6) -> np.ndarray | None:
        """等待连结卡选择网格中的卡面缩略图淡入加载完毕（非纯白占位方框）。"""
        deadline = time.monotonic() + timeout_s
        last: np.ndarray | None = None
        while time.monotonic() < deadline and not self.nav.stop.is_set():
            f = self._grab_frame_only()
            if isinstance(f, np.ndarray) and f.size > 0:
                last = f
                fh, fw = f.shape[:2]
                img, _ = _board_canvas_frame(f)
                gx, gy, gw, gh = _board_canvas_roi(BOARD_CONNECT_GRID_ROI, fw, fh, anchor="right")
                sub = img[gy : gy + gh, gx : gx + gw]
                # 占位空白格均值 > 235 且标准差很低；真卡面加载后标准差显著上升（> 32）
                if sub.size > 0 and float(np.std(sub)) > 32.0:
                    return f
            self.nav._sleep(0.18)
        return last

    def _scroll_connect_picker(self, start_y: int = 515, end_y: int = 290, *, force_drag: bool = False) -> None:
        w, h = self._screen_size()
        x_d = wide_x(960.0, w, h, anchor="right")
        wheel_fn = getattr(getattr(self.nav, "touch", None), "wheel", None)
        if callable(wheel_fn) and not force_drag:
            wx = round(x_d * w / DESIGN_W)
            wy = round(390.0 * h / DESIGN_H)
            delta = -120 if end_y < start_y else 120
            notches = max(3, min(6, round(abs(end_y - start_y) / 45.0)))
            wheel_fn(wx, wy, delta, steps=notches, interval_s=0.035)
            return
        if self.nav.touch is None:
            return
        ax = round(x_d * w / DESIGN_W)
        ay = round(start_y * h / DESIGN_H)
        by = round(end_y * h / DESIGN_H)
        steps = 12
        down9 = False
        try:
            self.nav.touch.down(9, ax, ay)
            down9 = True
            self.nav.touch.flush()
            for k in range(1, steps + 1):
                if self.nav.stop.is_set():
                    break
                self.nav._sleep(0.022)
                my = round(ay + (by - ay) * k / steps)
                self.nav.touch.move(9, ax, my)
                self.nav.touch.flush()
            self.nav._sleep(0.12)
        finally:
            if down9:
                try:
                    self.nav.touch.up(9)
                    self.nav.touch.flush()
                except Exception:
                    pass

    def _connect_filter_list_crop(self, f: np.ndarray | None) -> np.ndarray | None:
        if f is None or not isinstance(f, np.ndarray) or f.size == 0 or float(np.std(f)) <= 5.0:
            return None
        fh, fw = f.shape[:2]
        img, _ = _board_canvas_frame(f)
        fx, fy, fw_c, fh_c = _board_canvas_roi(BOARD_CONNECT_FILTER_LIST_ROI, fw, fh, anchor="right")
        crop = img[fy : fy + fh_c, fx : fx + fw_c]
        return crop if crop.size > 0 else None

    def _wait_connect_filter_settled(self, timeout_s: float = 1.2) -> None:
        """等待连结卡筛选抽屉列表完全刹停（连续 2 次像素均差 < 1.2），消除 ScrollRect 惯性滑行导致 OCR 坐标过时。"""
        if not callable(getattr(self.nav.source, "grab", None)):
            return
        c0 = self._connect_filter_list_crop(self._grab_frame_only())
        if c0 is None:
            return
        self.nav._sleep(0.28)
        prev_crop = self._connect_filter_list_crop(self._grab_frame_only())
        if prev_crop is None:
            return
        budget = max(0.2, float(timeout_s))
        deadline = time.monotonic() + budget
        max_checks = max(3, int(math.ceil(budget / 0.14)) + 2)
        still_cnt = 0
        for _ in range(max_checks):
            if self.nav.stop.is_set() or time.monotonic() >= deadline:
                break
            self.nav._sleep(0.14)
            cur_crop = self._connect_filter_list_crop(self._grab_frame_only())
            if cur_crop is None or cur_crop.shape != prev_crop.shape:
                break
            mad = float(np.abs(cur_crop.astype(np.float32) - prev_crop.astype(np.float32)).mean())
            prev_crop = cur_crop
            if mad < 1.2:
                still_cnt += 1
                if still_cnt >= 2:
                    break
            else:
                still_cnt = 0

    def _scroll_connect_filter_list(self, start_y: int = 540, end_y: int = 260, *, force_drag: bool = False) -> None:
        w, h = self._screen_size()
        x_d = wide_x(1020.0, w, h, anchor="right")
        touch = getattr(self.nav, "touch", None)
        has_drag = (
            touch is not None
            and callable(getattr(touch, "down", None))
            and callable(getattr(touch, "move", None))
            and callable(getattr(touch, "up", None))
        )
        if not has_drag:
            wheel_fn = getattr(touch, "wheel", None) if touch is not None else None
            if callable(wheel_fn) and not force_drag:
                wx = round(x_d * w / DESIGN_W)
                wy = round(400.0 * h / DESIGN_H)
                delta = -120 if end_y < start_y else 120
                notches = max(3, min(5, round(abs(end_y - start_y) / 60.0)))
                wheel_fn(wx, wy, delta, steps=notches, interval_s=0.035)
            return
        ax = round(x_d * w / DESIGN_W)
        ay = round(start_y * h / DESIGN_H)
        by = round(end_y * h / DESIGN_H)
        steps = 12
        down9 = False
        try:
            self.nav.touch.down(9, ax, ay)
            down9 = True
            self.nav.touch.flush()
            for k in range(1, steps + 1):
                if self.nav.stop.is_set():
                    break
                self.nav._sleep(0.022)
                my = round(ay + (by - ay) * k / steps)
                self.nav.touch.move(9, ax, my)
                self.nav.touch.flush()
            self.nav._sleep(0.18)
        finally:
            if down9:
                try:
                    self.nav.touch.up(9)
                    self.nav.touch.flush()
                except Exception:
                    pass

    def _filter_connect_cards_by_member(self, owner_member: str) -> bool:
        """通过连结卡选择器右侧漏斗筛选抽屉，按分支 + 成员精确筛选出该成员的 1~4 张连结卡。"""
        canon = canonical_member_name(owner_member)
        if not canon:
            return False
        self.nav.tap(self._ui_point(BTN_BOARD_CONNECT_FILTER, anchor="right"), f"打开连结卡筛选·{canon}")
        self.nav._sleep(0.75)
        _, f_items = self.nav.look(still_ok=True)
        sel_all_roi = self._ui_roi((780, 120, 460, 120), anchor="right")
        reset_roi = self._ui_roi((800, 580, 220, 110), anchor="right")
        if find(f_items, "选择全部", sel_all_roi) is None and find(f_items, "重置", reset_roi) is None:
            return False
        # 先点「重置」清除上次残留成员勾选
        reset_btn = find(f_items, "重置", reset_roi)
        self.nav.tap(
            center(reset_btn)
            if reset_btn is not None
            else self._ui_point(BTN_BOARD_CONNECT_FILTER_RESET, anchor="right"),
            "重置连结卡筛选",
        )
        self.nav._sleep(0.45)
        # 按分支切到对应标签（hololive / hololive ID / hololive EN / DEV_IS）
        branch = member_branch(canon)

        def _select_branch() -> bool:
            if not branch:
                return False
            branch_aliases: dict[str, tuple[str, ...]] = {
                "hololive": ("hololive",),
                "hololive ID": ("hololive ID", "hololive Indonesia", "hololiveID"),
                "hololive EN": ("hololive EN", "hololive English", "hololiveEN"),
                "DEV_IS": ("DEV_IS", "hololive DEV_IS", "DEVIS"),
            }
            want_aliases = branch_aliases.get(branch, (branch,))
            all_pill_labels = ("全部", "hololive ID", "hololive EN", "DEV_IS", "hololive", "hololive Indonesia", "hololive English", "hololive DEV_IS")

            def _find_branch_opt(its: list[Any], roi: Rect, *, exclude_y_max: float = 0.0, allow_substr: bool = True) -> Any | None:
                filtered = [it for it in its if in_roi(it, roi) and (exclude_y_max <= 0.0 or it.y > exclude_y_max)]
                for alias in want_aliases:
                    ac = _compact(alias).lower()
                    for it in filtered:
                        if _compact(it.text).lower() == ac:
                            return it
                # hololive（JP 本家）绝不做子串匹配，避免把「hololive成员」「hololive EN」「hololive ID」误判成 JP！
                if allow_substr and branch != "hololive":
                    for alias in want_aliases:
                        ac = _compact(alias).lower()
                        for it in filtered:
                            if ac in _compact(it.text).lower():
                                return it
                return None

            _, b_now = self.nav.look(still_ok=True)
            top_roi = self._ui_roi((760, 25, 480, 125), anchor="right")
            # 先看顶栏是否已经直接展示多个分支横排标签（可直接点目标分支）或已处于目标分支（仅精确匹配）
            cur_pills = [
                it
                for it in b_now
                if in_roi(it, top_roi) and any(_compact(it.text).lower() == _compact(lbl).lower() for lbl in all_pill_labels)
            ]
            target_top = _find_branch_opt(b_now, top_roi, allow_substr=False)
            if target_top is not None and len(cur_pills) >= 2:
                # 顶部存在多分支横排标签：直接点击目标分支标签
                self.nav.tap(center(target_top), f"连结卡筛选分支标签·{branch}")
                self.nav._sleep(0.45)
                self._wait_connect_filter_settled()
                return True
            # 下拉框模式（实机验证：即使顶部胶囊已显示 hololive，该下拉框实质为分组跳转锚点，
            # 重新点选目标分组可立刻将抽屉滚回该分组顶部，避免停留在上次残留位置！）
            pill_pt = (
                center(cur_pills[0])
                if cur_pills
                else self._ui_point(BTN_BOARD_CONNECT_FILTER_BRANCH, anchor="right")
            )
            pill_y_bot = (cur_pills[0].y + cur_pills[0].h) if cur_pills else 100.0
            self.nav.tap(pill_pt, f"连结卡筛选分支·{branch}")
            self.nav._sleep(0.55)
            _, m_items = self.nav.look(still_ok=True)
            menu_roi = self._ui_roi(BOARD_CONNECT_FILTER_MENU_ROI, anchor="right")
            wide_menu_roi = self._ui_roi((420, 95, 830, 550), anchor="right")
            opt = _find_branch_opt(m_items, menu_roi, exclude_y_max=pill_y_bot - 4.0) or _find_branch_opt(
                m_items, wide_menu_roi, exclude_y_max=pill_y_bot - 4.0
            )
            if opt is not None:
                self.nav.tap(center(opt), f"选中分支·{branch}")
                self.nav._sleep(0.45)
                self._wait_connect_filter_settled()
                return True
            dump_roi = self._ui_roi((700, 25, 560, 580), anchor="right")
            menu_dump = [(round(i.x), round(i.y), i.text) for i in m_items if in_roi(i, dump_roi)]
            logger.debug("连结卡筛选分支未匹配「%s」，当前抽屉文字=%s", branch, menu_dump[:18])
            self.nav.tap(pill_pt, "收起分支下拉")
            self.nav._sleep(0.45)
            return False

        list_recently_moved = _select_branch()
        # 在筛选抽屉成员列表中查找目标成员胶囊并点击（对 OCR 易漏单字/生僻字胶囊启用 2 列相邻锚点兜底；
        # 严格避开底部「重置」栏遮挡区 y>555 与顶栏遮挡区 y<205，并在真机帧上复核胶囊点击后确实发生高亮切换）
        picked = False
        anchor_spec = _CONNECT_FILTER_NEIGHBOR_ANCHORS.get(canon)
        _, list_items = self.nav.look(still_ok=True)
        prev_sig: tuple[str, ...] = ()
        same = 0
        edge_nudges = 0
        use_drag_f = False
        did_drift_reset = False
        has_live_grab = callable(getattr(self.nav.source, "grab", None))

        def _filter_list_roi() -> Rect:
            return self._ui_roi(BOARD_CONNECT_FILTER_LIST_ROI, anchor="right")

        def _find_member_hit(items_now: list[Any]) -> tuple[tuple[int, int] | None, str, int]:
            fl_roi = _filter_list_roi()
            for it in items_now:
                if in_roi(it, fl_roi) and member_name_matches(it.text, canon):
                    pt = center(it)
                    edge = 1 if pt[1] > 555 else (-1 if pt[1] < 205 else 0)
                    return pt, it.text.strip(), edge
            if anchor_spec is not None:
                anc_member, dx_px, dy_px = anchor_spec
                sw, sh = self._screen_size()
                dx_s = float(dx_px) * wide_x_scale(sw, sh)
                min_tx = round(wide_x(840.0, sw, sh, anchor="right"))
                max_tx = round(wide_x(1190.0, sw, sh, anchor="right"))
                for it in items_now:
                    if in_roi(it, fl_roi) and member_name_matches(it.text, anc_member):
                        acx, acy = center(it)
                        tx = max(min_tx, min(max_tx, round(acx + dx_s)))
                        ty = round(acy + dy_px)
                        if 205 <= ty <= 555:
                            return (tx, ty), f"anchor:{it.text.strip()}", 0
                        if ty > 555:
                            return (tx, ty), f"anchor:{it.text.strip()}", 1
                        return (tx, ty), f"anchor:{it.text.strip()}", -1
            return None, "", 0

        def _capsule_toggled(f0: np.ndarray | None, f1: np.ndarray | None, pt: tuple[int, int]) -> bool:
            if (
                f0 is None
                or f1 is None
                or f0 is f1
                or f0.size == 0
                or f1.size == 0
                or float(np.std(f0)) <= 5.0
                or float(np.std(f1)) <= 5.0
            ):
                return True
            fh0, fw0 = f0.shape[:2]
            img0, _ = _board_canvas_frame(f0)
            img1, _ = _board_canvas_frame(f1)
            ih_c, iw_c = img0.shape[:2]
            px_f, py_f = _board_design_to_canvas(pt[0], pt[1], fw0, fh0)
            px, py = round(px_f), round(py_f)
            y0, y1 = max(0, py - 22), min(ih_c, py + 22)
            x0, x1 = max(0, px - 65), min(iw_c, px + 65)
            p0 = img0[y0:y1, x0:x1]
            p1 = img1[y0:y1, x0:x1]
            if p0.size == 0 or p1.shape != p0.shape:
                return True
            diff = np.abs(p1.astype(np.float32) - p0.astype(np.float32))
            return float(diff.mean()) >= 3.5 or float(np.percentile(diff, 95)) >= 15.0

        for step_idx in range(22):
            if self.nav.stop.is_set():
                break
            hit_pt, hit_txt, edge_dir = _find_member_hit(list_items)
            if hit_pt is not None and edge_dir != 0 and edge_nudges < 2:
                logger.debug(
                    "连结卡筛选成员·%s 命中OCR=%r 位于边缘 y=%d（安全区 205..555），轻滚归中后再点",
                    canon,
                    hit_txt,
                    hit_pt[1],
                )
                if edge_dir > 0:
                    self._scroll_connect_filter_list(470, 320, force_drag=use_drag_f)
                else:
                    self._scroll_connect_filter_list(280, 430, force_drag=use_drag_f)
                list_recently_moved = True
                if has_live_grab:
                    self._wait_connect_filter_settled()
                else:
                    self.nav._sleep(0.55)
                _, list_items = self.nav.look(still_ok=True)
                edge_nudges += 1
                continue
            if hit_pt is not None:
                # 若本轮刚刚发生过滚动或分支切换，点击前做一次 0.12s 轻量帧差复检，杜绝对移动中列表盲点
                if list_recently_moved and has_live_grab:
                    chk_c0 = self._connect_filter_list_crop(self._grab_frame_only())
                    if chk_c0 is not None:
                        self.nav._sleep(0.12)
                        chk_c1 = self._connect_filter_list_crop(self._grab_frame_only())
                        if chk_c1 is not None and chk_c1.shape == chk_c0.shape:
                            move_mad = float(np.abs(chk_c1.astype(np.float32) - chk_c0.astype(np.float32)).mean())
                            if move_mad >= 1.5:
                                logger.debug(
                                    "连结卡筛选成员·%s 点击前检测到列表仍在滑动（帧差=%.2f），等待刹停并重读坐标",
                                    canon,
                                    move_mad,
                                )
                                self._wait_connect_filter_settled()
                                _, list_items = self.nav.look(still_ok=True)
                                list_recently_moved = False
                                hit_pt, hit_txt, edge_dir = _find_member_hit(list_items)
                                if hit_pt is None or edge_dir != 0:
                                    continue
                list_recently_moved = False
                tap_pt = (hit_pt[0], max(195, min(565, hit_pt[1])))
                logger.debug("连结卡筛选成员·%s 命中OCR=%r @ %s", canon, hit_txt, tap_pt)
                before_f = self._grab_frame_only() if has_live_grab else None
                self.nav.tap(tap_pt, f"连结卡筛选成员·{canon}")
                self.nav._sleep(0.45)
                if has_live_grab:
                    after_f = self._grab_frame_only()
                    if _capsule_toggled(before_f, after_f, tap_pt):
                        picked = True
                    else:
                        logger.debug(
                            "连结卡筛选成员·%s 点击 %s 后胶囊视觉无变化，等待刹停重读列表后补点一次",
                            canon,
                            tap_pt,
                        )
                        self._wait_connect_filter_settled(timeout_s=0.8)
                        _, retry_items = self.nav.look(still_ok=True)
                        hit_pt2, hit_txt2, edge2 = _find_member_hit(retry_items)
                        if hit_pt2 is not None and abs(hit_pt2[1] - tap_pt[1]) > 12:
                            # 首击时列表发生过滑动，原 tap_pt 可能误勾隔壁行：先重置清除潜在误勾选再重定位
                            logger.warning(
                                "连结卡筛选成员·%s 重读发现纵坐标漂移 (%d→%d, Δy=%d>12px)，先点「重置」清除潜在误勾选再补点",
                                canon,
                                tap_pt[1],
                                hit_pt2[1],
                                abs(hit_pt2[1] - tap_pt[1]),
                            )
                            r_btn2 = find(retry_items, "重置", reset_roi)
                            self.nav.tap(
                                center(r_btn2)
                                if r_btn2 is not None
                                else self._ui_point(BTN_BOARD_CONNECT_FILTER_RESET, anchor="right"),
                                "重置清除潜在误勾选",
                            )
                            self.nav._sleep(0.45)
                            _select_branch()
                            _, retry_items = self.nav.look(still_ok=True)
                            hit_pt2, hit_txt2, edge2 = _find_member_hit(retry_items)
                            if hit_pt2 is None and not did_drift_reset:
                                did_drift_reset = True
                                list_items = retry_items
                                prev_sig = ()
                                same = 0
                                list_recently_moved = True
                                continue
                        if hit_pt2 is not None and edge2 != 0:
                            if edge2 > 0:
                                self._scroll_connect_filter_list(470, 320, force_drag=use_drag_f)
                            else:
                                self._scroll_connect_filter_list(280, 430, force_drag=use_drag_f)
                            self._wait_connect_filter_settled()
                            _, retry_items = self.nav.look(still_ok=True)
                            hit_pt2, hit_txt2, _ = _find_member_hit(retry_items)
                        if hit_pt2 is not None:
                            tap_pt2 = (hit_pt2[0], max(195, min(565, hit_pt2[1])))
                            before_f2 = self._grab_frame_only()
                            self.nav.tap(tap_pt2, f"连结卡筛选成员·{canon}·补点")
                            self.nav._sleep(0.45)
                            after_f2 = self._grab_frame_only()
                            picked = _capsule_toggled(before_f2, after_f2, tap_pt2)
                            if not picked:
                                logger.warning(
                                    "连结卡筛选成员·%s 补点 %s 后仍未生效（OCR=%r），交由全卡池回退扫描",
                                    canon,
                                    tap_pt2,
                                    hit_txt2,
                                )
                        else:
                            picked = False
                else:
                    picked = True
                break
            fl_roi_now = _filter_list_roi()
            sig = tuple(sorted(it.text.strip() for it in list_items if in_roi(it, fl_roi_now) and it.text.strip()))
            if step_idx > 0 and sig == prev_sig:
                same += 1
                if same == 1 and not use_drag_f and callable(getattr(getattr(self.nav, "touch", None), "wheel", None)):
                    use_drag_f = True
                elif same >= 2:
                    break
            else:
                same = 0
            prev_sig = sig
            self._scroll_connect_filter_list(540, 260, force_drag=use_drag_f)
            list_recently_moved = True
            if has_live_grab:
                self._wait_connect_filter_settled()
            else:
                self.nav._sleep(0.52)
            _, list_items = self.nav.look(still_ok=True)
        # 关闭右侧筛选抽屉，恢复完整连结卡选择网格
        self.nav.tap(self._ui_point(BTN_BOARD_CONNECT_FILTER_CLOSE, anchor="right"), "关闭连结卡筛选抽屉")
        self.nav._sleep(0.55)
        self._wait_connect_grid_ready(timeout_s=1.2)
        return picked

    def _clear_connect_card_filter(self) -> None:
        """恢复连结卡筛选为未筛选状态（供下一次查找其他成员卡牌时使用）。"""
        self.nav.tap(self._ui_point(BTN_BOARD_CONNECT_FILTER, anchor="right"), "打开连结卡筛选以重置")
        self.nav._sleep(0.65)
        _, f_items = self.nav.look(still_ok=True)
        reset_btn = find(f_items, "重置", self._ui_roi((800, 580, 220, 110), anchor="right"))
        if reset_btn is not None:
            self.nav.tap(center(reset_btn), "清空连结卡筛选")
            self.nav._sleep(0.4)
        self.nav.tap(self._ui_point(BTN_BOARD_CONNECT_FILTER_CLOSE, anchor="right"), "关闭连结卡筛选抽屉")
        self.nav._sleep(0.5)

    def _execute_connect_card(self, slot: ConnectCardSlot) -> bool:
        """在指定连结槽位 (col, row) 自动查找并装备（或卸下）计划的连结卡。"""
        col, row = int(slot.col), int(slot.row)
        label = f"连结槽({col},{row})"
        card_desc = slot.card_name or slot.card_id or ("卸下" if slot.card_id == "__REMOVE__" else "未命名连结卡")
        owner = slot.resolved_owner()

        # 0. 提前加载官方卡面缩略图（本地缓存优先），供「点开前 10ms 棋盘槽位预检」与选择器匹配共用
        thumb = None if slot.card_id == "__REMOVE__" else fetch_connect_card_thumb(slot)

        def _precheck_board_socket(sx: int, sy: int) -> bool:
            """在 1.0x 无畸变等高画布上直接用 108px 卡面做 10ms 预检：若已装备目标卡，免点开选卡面板直接跳过！"""
            pad_c = max(0, self._canvas_width() - 1280)
            if thumb is None or not (100 <= sx <= 1180 + pad_c and 100 <= sy <= 560):
                return False
            cur_f = self._grab_frame_only()
            if cur_f is None or float(np.std(cur_f)) <= 5.0:
                return False
            pre_roi = (max(0, sx - 82), max(0, sy - 82), 164, 164)
            hit_pre = match_connect_card_in_frame(
                cur_f, thumb, pre_roi, card_px_candidates=(102, 108, 114), roi_anchor="canvas"
            )
            if hit_pre is not None and hit_pre[0] >= 0.85:
                logger.info(
                    "连结卡 %s：棋盘槽位预检已装备目标卡「%s」（匹配度 %.3f），免点开直接跳过",
                    label,
                    card_desc,
                    hit_pre[0],
                )
                return True
            return False

        # 1. 定位并打开连结槽位（中心 (0,0) 若相机已同步但偏离中心 >20px，优先 1.0x 平移居中免退出重进，失步/失败再按需归中；外圈槽位先 1.0x 平移预检）
        did_reenter_origin = False
        ox_i, oy_i = round(self.origin_x), round(self.origin_y)
        if col == 0 and row == 0:
            pt0: tuple[int, int] | None = None
            def_ox, def_oy = self._default_origin()
            if not self._camera_synced:
                self._exit_and_reenter_board()
                did_reenter_origin = True
            elif math.hypot(self.origin_x - def_ox, self.origin_y - def_oy) > 20.0:
                prev_cv = bool(getattr(self, "_pan_center_view", False))
                self._pan_center_view = True
                try:
                    pt0 = self._pan_to_cell(0, 0)
                finally:
                    self._pan_center_view = prev_cv
                if pt0 is None or not self._camera_synced:
                    self._exit_and_reenter_board()
                    did_reenter_origin = True
                    pt0 = None
            ox_i, oy_i = pt0 if pt0 is not None else (round(self.origin_x), round(self.origin_y))
            if _precheck_board_socket(ox_i, oy_i):
                return True
            self._pre_card_frame = self.nav._frame.copy() if isinstance(self.nav._frame, np.ndarray) else None
            self._pre_card_cell = (0, 0)
            self._tap_canvas((ox_i, oy_i), f"面板格(0,0)·{label}")
            self.nav._sleep(1.0)
            _, items = self.nav.look(still_ok=True)
        else:
            prev_cv_out = bool(getattr(self, "_pan_center_view", False))
            self._pan_center_view = True
            try:
                if thumb is not None and self._camera_synced:
                    pt_pan = self._pan_to_cell(col, row)
                    if pt_pan is not None and _precheck_board_socket(pt_pan[0], pt_pan[1]):
                        return True
                items = self._tap_cell_and_inspect(col, row, label)
            finally:
                self._pan_center_view = prev_cv_out

        if self._has_danger_diamond(items):
            logger.warning("连结卡 %s：检测到钻石字样，立即安全取消", label)
            self._dismiss_node_card()
            return False

        card_btn_roi = self._ui_roi(BOARD_CARD_BTN_ROI, anchor="right")
        unequip_roi = self._ui_roi((690, 250, 160, 130), anchor="right")
        cur_sel_roi = self._ui_roi((690, 250, 530, 340), anchor="right")
        preview_name_roi = self._ui_roi((700, 40, 575, 180), anchor="right")
        modal_close_pt = self._ui_point(BTN_BOARD_MODAL_CLOSE, anchor="center")

        # 若该槽位尚未解锁（弹出的是普通「连结格子」解锁详情卡），非干跑模式下先解锁再重开连结卡选择器
        if not self._is_connect_picker_open(items):
            unlock_btn = find(items, "解锁", card_btn_roi)
            if unlock_btn is None and not self.nav.stop.is_set():
                # 偶发选卡面板弹出稍慢（约 1.2~1.8s 才完全淡入），补等并重检一次避免误判跳过
                self.nav._sleep(0.75)
                _, items = self.nav.look(still_ok=True)
                if self._has_danger_diamond(items):
                    logger.warning("连结卡 %s：检测到钻石字样，立即安全取消", label)
                    self._dismiss_node_card()
                    return False
                unlock_btn = find(items, "解锁", card_btn_roi)
            if not self._is_connect_picker_open(items):
                if unlock_btn is not None and (col, row) != (0, 0):
                    if self.dry_run:
                        logger.info("[干跑] 连结卡 %s：槽位尚未解锁，真实运行时将先解锁再装备「%s」", label, card_desc)
                        self._dismiss_node_card()
                        return True
                    self._dismiss_node_card()
                    if not self._execute_unlock_node(col, row):
                        logger.warning("连结卡 %s：未能解锁槽位，跳过装备「%s」", label, card_desc)
                        return False
                    prev_cv_u = bool(getattr(self, "_pan_center_view", False))
                    self._pan_center_view = True
                    try:
                        items = self._tap_cell_and_inspect(col, row, label)
                    finally:
                        self._pan_center_view = prev_cv_u
                    if self._has_danger_diamond(items):
                        logger.warning("连结卡 %s：解锁槽位后检测到钻石字样，立即安全取消", label)
                        self._dismiss_node_card()
                        return False
                elif (col, row) == (0, 0) and not self.nav.stop.is_set():
                    if not self._has_node_card(items):
                        # 中心槽 (0,0) 刚重进归中时首击可能被入场动画吞掉，且未误弹出普通节点详情卡，原地补点一次
                        logger.info("连结卡 %s：未点开选卡面板，原地补点一次", label)
                        self._tap_canvas((ox_i, oy_i), f"面板格(0,0)·{label}·补点")
                        self.nav._sleep(1.1)
                        _, items = self.nav.look(still_ok=True)
                        if self._has_danger_diamond(items):
                            logger.warning("连结卡 %s：检测到钻石字样，立即安全取消", label)
                            self._dismiss_node_card()
                            return False
                    if not self._is_connect_picker_open(items) and not did_reenter_origin and not self.nav.stop.is_set():
                        # 免归中平移/原地点击后未点开选卡面板（如相机漂移误点相邻属性格），自动归中后重试一次
                        logger.info("连结卡 %s：未点开选卡面板（可能相机漂移误点相邻格），自动归中后重试一次", label)
                        self._dismiss_node_card()
                        self._exit_and_reenter_board()
                        did_reenter_origin = True
                        rx_i, ry_i = round(self.origin_x), round(self.origin_y)
                        if _precheck_board_socket(rx_i, ry_i):
                            return True
                        self._pre_card_frame = self.nav._frame.copy() if isinstance(self.nav._frame, np.ndarray) else None
                        self._pre_card_cell = (0, 0)
                        self._tap_canvas((rx_i, ry_i), f"面板格(0,0)·{label}·归中重试")
                        self.nav._sleep(1.0)
                        _, items = self.nav.look(still_ok=True)
                        if self._has_danger_diamond(items):
                            logger.warning("连结卡 %s：检测到钻石字样，立即安全取消", label)
                            self._dismiss_node_card()
                            return False
                        if not self._is_connect_picker_open(items) and not self.nav.stop.is_set():
                            self.nav._sleep(0.75)
                            _, items = self.nav.look(still_ok=True)
                            if self._has_danger_diamond(items):
                                logger.warning("连结卡 %s：检测到钻石字样，立即安全取消", label)
                                self._dismiss_node_card()
                                return False
                if not self._is_connect_picker_open(items) and (col, row) != (0, 0) and not self.nav.stop.is_set():
                    # 外圈连结槽（如 (0,-7)/(-7,0)/(7,0)）偶发平移漂移触发空白护栏时，归中后 1.0x 居中重试一次
                    logger.info("连结卡 %s：未点开选卡面板，自动归中后重试一次", label)
                    self._dismiss_node_card()
                    self._exit_and_reenter_board()
                    prev_cv_r = bool(getattr(self, "_pan_center_view", False))
                    self._pan_center_view = True
                    try:
                        items = self._tap_cell_and_inspect(col, row, label, allow_zoom=False)
                    finally:
                        self._pan_center_view = prev_cv_r
                    if self._has_danger_diamond(items):
                        logger.warning("连结卡 %s：归中重试后检测到钻石字样，立即安全取消", label)
                        self._dismiss_node_card()
                        return False
                    unlock_btn_r = find(items, "解锁", card_btn_roi)
                    if not self._is_connect_picker_open(items) and unlock_btn_r is None and not self.nav.stop.is_set():
                        self.nav._sleep(0.75)
                        _, items = self.nav.look(still_ok=True)
                        if self._has_danger_diamond(items):
                            logger.warning("连结卡 %s：归中重试复检检测到钻石字样，立即安全取消", label)
                            self._dismiss_node_card()
                            return False
                        unlock_btn_r = find(items, "解锁", card_btn_roi)
                    if not self._is_connect_picker_open(items) and unlock_btn_r is not None:
                        if self.dry_run:
                            logger.info("[干跑] 连结卡 %s：槽位尚未解锁，真实运行时将先解锁再装备「%s」", label, card_desc)
                            self._dismiss_node_card()
                            return True
                        self._dismiss_node_card()
                        if not self._execute_unlock_node(col, row):
                            logger.warning("连结卡 %s：归中重试后仍未能解锁槽位，跳过装备「%s」", label, card_desc)
                            return False
                        prev_cv_ru = bool(getattr(self, "_pan_center_view", False))
                        self._pan_center_view = True
                        try:
                            items = self._tap_cell_and_inspect(col, row, label, allow_zoom=False)
                        finally:
                            self._pan_center_view = prev_cv_ru
                        if self._has_danger_diamond(items):
                            logger.warning("连结卡 %s：解锁槽位后检测到钻石字样，立即安全取消", label)
                            self._dismiss_node_card()
                            return False
                if not self._is_connect_picker_open(items):
                    ocr_summary = [
                        str(getattr(it, "text", "") or "").strip()
                        for it in items[:15]
                        if str(getattr(it, "text", "") or "").strip()
                    ]
                    logger.warning(
                        "连结卡 %s：未打开连结卡选择面板，安全跳过「%s」（OCR=%s）",
                        label,
                        card_desc,
                        ocr_summary,
                    )
                    self._dismiss_node_card()
                    return False

        frame = self._wait_connect_grid_ready(timeout_s=1.6)
        _, items = self.nav.look(still_ok=True)
        frame = self.nav._frame if isinstance(self.nav._frame, np.ndarray) else frame

        # 若上一槽位残留筛选状态，先清空筛选避免污染本槽位阶段 A 直扫
        if self._connect_filter_dirty:
            self._clear_connect_card_filter()
            self._connect_filter_dirty = False
            frame = self._wait_connect_grid_ready(timeout_s=1.2)
            _, items = self.nav.look(still_ok=True)
            frame = self.nav._frame if isinstance(self.nav._frame, np.ndarray) else frame

        # 2. 卸下分支
        if slot.card_id == "__REMOVE__":
            unequip = find(items, "卸下", unequip_roi)
            self.nav.tap(
                center(unequip) if unequip is not None else self._ui_point(BTN_BOARD_CONNECT_UNEQUIP, anchor="right"),
                f"{label}·卸下",
            )
            self.nav._sleep(0.45)
            _, after_unequip = self.nav.look(still_ok=True)
            if self._has_danger_diamond(after_unequip):
                logger.warning("连结卡 %s：卸下后检测到钻石字样，立即安全取消", label)
                self._dismiss_node_card()
                return False
            if self.dry_run:
                logger.info("[干跑] 连结卡 %s：已选中「卸下」，不保存", label)
                self._dismiss_node_card()
                return True
            ok_btn = find(after_unequip, "决定", card_btn_roi) or find(after_unequip, "确定", card_btn_roi)
            self.nav.tap(
                center(ok_btn) if ok_btn is not None else self._ui_point(BTN_BOARD_CONNECT_OK, anchor="right"),
                f"{label}·决定卸下",
            )
            self.nav._sleep(0.85)
            _, confirm_unequip = self.nav.look(still_ok=True)
            if self._has_danger_diamond(confirm_unequip):
                logger.warning("连结卡卸下确认弹窗：检测到钻石字样，立即安全关闭")
                self.nav.tap(modal_close_pt, "安全关闭连结卡卸下弹窗")
                self.nav._sleep(0.8)
                self._dismiss_node_card()
                return False
            unequip_modal_roi = self._ui_roi((620, 440, 430, 160), anchor="center")
            modal_ok_u = (
                find(confirm_unequip, "决定", unequip_modal_roi)
                or find(confirm_unequip, "确定", unequip_modal_roi)
                or find(confirm_unequip, "确认", unequip_modal_roi)
            )
            if modal_ok_u is not None and not self._is_connect_picker_open(confirm_unequip):
                self.nav.tap(center(modal_ok_u), f"{label}·确认卸下连结卡")
                self.nav._sleep(0.85)
            self._dismiss_node_card()
            return True

        # 3. 若前面未加载缩略图则在此补加载；若离线无缩略图但归属成员与卡名齐全，可放行走阶段 B-2（成员筛选 + 预览卡名 OCR 精准匹配），否则安全跳过
        if thumb is None:
            thumb = fetch_connect_card_thumb(slot)
        if thumb is None and not (owner and slot.card_name):
            logger.warning("连结卡 %s：未能获取「%s」官方缩略图，为防误选错卡已安全跳过", label, card_desc)
            self._dismiss_node_card()
            return False

        # 4. 已装备检查：若网格中出现「当前选择」且顶部预览卡（或离线预览卡名）与目标一致，说明已装对直接跳过！
        cur_sel_it = find(items, "当前选择", cur_sel_roi)
        if cur_sel_it is not None:
            if frame is not None and thumb is not None:
                prev_hit = match_connect_card_in_frame(frame, thumb, BOARD_CONNECT_PREVIEW_ROI, card_px_candidates=(96, 102, 108, 114))
                if prev_hit is not None and prev_hit[0] >= 0.80:
                    logger.info("连结卡 %s：已装备目标卡「%s」（预览匹配度 %.3f），无需更换", label, card_desc, prev_hit[0])
                    self._dismiss_node_card()
                    return True
            elif thumb is None and slot.card_name and _connect_card_name_matches(items, slot.card_name, roi=preview_name_roi):
                logger.info("连结卡 %s：已装备目标卡「%s」（预览卡名一致），无需更换", label, card_desc)
                self._dismiss_node_card()
                return True

        # 5. 定位目标卡：阶段 A 首页直扫（3ms）→ 阶段 B 按归属成员漏斗筛选（模板 + 预览卡名 OCR）→ 阶段 C 全网格滚动兜底
        picked_pt: tuple[int, int] | None = None
        picked_score = 0.0
        used_filter = False

        if frame is not None and thumb is not None:
            hit0 = match_connect_card_in_frame(frame, thumb, BOARD_CONNECT_GRID_ROI)
            if hit0 is not None and hit0[0] >= 0.84:
                picked_score, px, py = hit0
                if cur_sel_it is not None:
                    sx, sy = center(cur_sel_it)
                    if abs(px - sx) <= 52 and -15 <= (sy - py) <= 60:
                        logger.info("连结卡 %s：已装备目标卡「%s」（当前选择卡匹配度 %.3f），无需更换", label, card_desc, picked_score)
                        self._dismiss_node_card()
                        return True
                picked_pt = (px, py)

        picked_already_selected = False
        after_pick: list[Any] = []
        scrolled_any = False

        def _grid_roi_crop(f: np.ndarray | None) -> np.ndarray | None:
            if f is None or f.size == 0:
                return None
            fh_g, fw_g = f.shape[:2]
            img, _ = _board_canvas_frame(f)
            gx, gy, gw, gh = _board_canvas_roi(BOARD_CONNECT_GRID_ROI, fw_g, fh_g, anchor="right")
            return img[gy : gy + gh, gx : gx + gw]

        def _grid_same(c0: np.ndarray | None, c1: np.ndarray | None) -> bool:
            if c0 is None or c1 is None or c0.shape != c1.shape or c0.size == 0:
                return False
            # 实机翻页位移 160px 时网格 MAD 通常在 40~60；顶/底墙弹性回弹残余抖动约 1~12
            return float(np.abs(c1.astype(np.float32) - c0.astype(np.float32)).mean()) < 14.0

        if picked_pt is None and owner:
            used_filter = self._filter_connect_cards_by_member(owner)
            scrolled_b1 = False
            b1_home_score: float | None = None
            if thumb is not None and used_filter:
                frame_f = self._grab_frame_only()
                prev_crop_b1 = _grid_roi_crop(frame_f)
                if frame_f is not None:
                    hit_f = match_connect_card_in_frame(frame_f, thumb, BOARD_CONNECT_GRID_ROI)
                    if hit_f is not None:
                        b1_home_score = float(hit_f[0])
                        logger.debug("连结卡 %s（筛选 %s）首页模板最高分=%.3f @ (%d,%d)", label, owner, hit_f[0], hit_f[1], hit_f[2])
                    if hit_f is not None and hit_f[0] >= 0.78:
                        picked_score, px, py = hit_f
                        picked_pt = (px, py)
                if picked_pt is None:
                    for _ in range(3):
                        if self.nav.stop.is_set():
                            break
                        self._scroll_connect_picker(475, 315)
                        scrolled_b1 = True
                        scrolled_any = True
                        self.nav._sleep(0.35)
                        f_fsc = self._grab_frame_only()
                        if f_fsc is None:
                            continue
                        hit_f2 = match_connect_card_in_frame(f_fsc, thumb, BOARD_CONNECT_GRID_ROI)
                        if hit_f2 is not None and hit_f2[0] >= 0.78:
                            picked_score, px, py = hit_f2
                            picked_pt = (px, py)
                            break
                        cur_crop_b1 = _grid_roi_crop(f_fsc)
                        if _grid_same(prev_crop_b1, cur_crop_b1):
                            break
                        prev_crop_b1 = cur_crop_b1
            # 阶段 B-2：已按归属成员精确筛出 1~6 张卡，若无缩略图或因觉醒/开花换图导致缩略图模板未命中，
            # 逐个试探非空卡格并用顶部预览区 OCR 精确核对卡名（零误选风险，专治离线与开花后卡面变化）！
            if picked_pt is None and used_filter and slot.card_name and not self.nav.stop.is_set():
                if scrolled_b1:
                    # 滚回筛选列表顶部
                    for _ in range(3):
                        self._scroll_connect_picker(290, 515)
                        self.nav._sleep(0.18)
                probe_frame = self._grab_frame_only()
                _, probe_base_items = self.nav.look(still_ok=True)
                has_unequip_slot = find(probe_base_items, "卸下", unequip_roi) is not None
                probe_img = (
                    _board_canvas_frame(probe_frame)[0]
                    if isinstance(probe_frame, np.ndarray) and probe_frame.size > 0
                    else None
                )
                pad_probe = max(0, (probe_img.shape[1] if probe_img is not None else self._canvas_width()) - 1280)
                ih_probe = probe_img.shape[0] if probe_img is not None else 720
                iw_probe = probe_img.shape[1] if probe_img is not None else (1280 + pad_probe)
                grid_slots = [
                    (gx + pad_probe, gy)
                    for gy in (315, 412, 507)
                    for gx in (764, 858, 955, 1051, 1147)
                    if not (has_unequip_slot and gx == 764 and gy == 315)
                ]
                empty_streak = 0
                probed_miss_streak = 0
                for gx, gy in grid_slots[:12]:
                    if self.nav.stop.is_set():
                        break
                    if probe_img is not None:
                        patch = probe_img[max(0, gy - 30) : min(ih_probe, gy + 30), max(0, gx - 30) : min(iw_probe, gx + 30)]
                        # 仅跳过真正无卡的纯色空白格（std < 14），不再用 mean > 240 误杀亮白卡面，连续 2 格纯空才提前结束
                        if patch.size == 0 or float(np.std(patch)) < 14.0:
                            empty_streak += 1
                            if empty_streak >= 2:
                                break
                            continue
                        empty_streak = 0
                    tap_slot_pt = self._canvas_to_design_point(gx, gy)
                    self.nav.tap(tap_slot_pt, f"{label}·按卡名试探({tap_slot_pt[0]},{tap_slot_pt[1]})")
                    self.nav._sleep(0.45)
                    _, p_items = self.nav.look(still_ok=True)
                    if self._has_danger_diamond(p_items):
                        logger.warning("连结卡 %s：试探时检测到钻石字样，立即安全取消", label)
                        self._clear_connect_card_filter()
                        self._dismiss_node_card()
                        return False
                    if _connect_card_name_matches(p_items, slot.card_name, roi=preview_name_roi):
                        logger.info("连结卡 %s：按筛选+预览卡名匹配命中「%s」@ %s", label, card_desc, tap_slot_pt)
                        picked_pt = tap_slot_pt
                        picked_score = 1.0
                        picked_already_selected = True
                        after_pick = p_items
                        break
                    probed_miss_streak += 1
                    prev_txts = [it.text.strip() for it in p_items if in_roi(it, preview_name_roi) and it.text.strip()]
                    logger.debug("连结卡 %s·按卡名试探%s 未命中目标「%s」，顶部预览OCR=%s", label, tap_slot_pt, slot.card_name, prev_txts[:6])
                    if b1_home_score is not None and b1_home_score < 0.55 and probed_miss_streak >= 4:
                        logger.info(
                            "连结卡 %s：筛选后首页模板最高分 %.3f < 0.55 且连续 %d 张卡名均未命中（疑似筛选错人），提前退出试探转全卡池扫描",
                            label,
                            b1_home_score,
                            probed_miss_streak,
                        )
                        break

        if picked_pt is None and thumb is not None:
            if used_filter:
                self._clear_connect_card_filter()
                used_filter = False
                self._wait_connect_grid_ready(timeout_s=1.0)
            # 阶段 C：先复检当前视口（如已可见直接命中免滚动）；否则先向上归顶（游戏点开已有装备卡的槽位会自动把列表
            # 预滚至中段「当前选择」4★ 区，顶部 5★ 卡全在上方），归顶后先扫首页再半页重叠（160px）向下扫
            f_cur_c = self._grab_frame_only()
            if f_cur_c is not None:
                hit_cur = match_connect_card_in_frame(f_cur_c, thumb, BOARD_CONNECT_GRID_ROI)
                if hit_cur is not None and hit_cur[0] >= 0.82:
                    picked_score, px, py = hit_cur
                    picked_pt = (px, py)
            prev_crop_c = _grid_roi_crop(f_cur_c)
            if picked_pt is None:
                top_same = 0
                for _ in range(8):
                    if self.nav.stop.is_set():
                        break
                    self._scroll_connect_picker(280, 520)
                    self.nav._sleep(0.32)
                    f_top = self._grab_frame_only()
                    top_crop = _grid_roi_crop(f_top)
                    if f_top is not None:
                        f_cur_c = f_top
                    if _grid_same(prev_crop_c, top_crop):
                        top_same += 1
                        if top_same >= 2:
                            break
                    else:
                        top_same = 0
                    prev_crop_c = top_crop
                if f_cur_c is not None:
                    hit_top = match_connect_card_in_frame(f_cur_c, thumb, BOARD_CONNECT_GRID_ROI)
                    if hit_top is not None and hit_top[0] >= 0.82:
                        picked_score, px, py = hit_top
                        picked_pt = (px, py)
            bot_same = 0
            for _ in range(18):
                if picked_pt is not None or self.nav.stop.is_set():
                    break
                self._scroll_connect_picker(475, 315)
                self.nav._sleep(0.35)
                f_sc = self._grab_frame_only()
                if f_sc is None:
                    continue
                hit_s = match_connect_card_in_frame(f_sc, thumb, BOARD_CONNECT_GRID_ROI)
                if hit_s is not None and hit_s[0] >= 0.82:
                    picked_score, px, py = hit_s
                    picked_pt = (px, py)
                    break
                cur_crop_c = _grid_roi_crop(f_sc)
                if _grid_same(prev_crop_c, cur_crop_c):
                    bot_same += 1
                    if bot_same >= 2:
                        break
                else:
                    bot_same = 0
                prev_crop_c = cur_crop_c

        if picked_pt is None:
            logger.warning("连结卡 %s：未在卡池中找到「%s」（归属：%s），安全跳过", label, card_desc, owner or "未知")
            if used_filter:
                self._clear_connect_card_filter()
            self._dismiss_node_card()
            return False

        # 6. 点击选中目标卡（若阶段 B-2 已试探点中并完成预览校验则无需重复点击）
        if not picked_already_selected:
            self.nav.tap(picked_pt, f"{label}·选中连结卡「{card_desc}」")
            self.nav._sleep(0.55)
            _, after_pick = self.nav.look(still_ok=True)
            if self._has_danger_diamond(after_pick):
                logger.warning("连结卡 %s：检测到钻石字样，立即安全取消", label)
                if used_filter:
                    self._clear_connect_card_filter()
                self._dismiss_node_card()
                return False

        if self.dry_run:
            logger.info(
                "[干跑] 连结卡 %s：已定位并选中「%s」（归属 %s，匹配度 %.3f），不点击决定",
                label,
                card_desc,
                owner or "未知",
                picked_score,
            )
            if used_filter:
                self._clear_connect_card_filter()
            self._dismiss_node_card()
            return True

        # 7. 点击「决定」并处理“该卡已装备在其他成员上，是否更换连结？”二次确认弹窗
        ok_btn = find(after_pick, "决定", card_btn_roi) or find(after_pick, "确定", card_btn_roi)
        self.nav.tap(
            center(ok_btn) if ok_btn is not None else self._ui_point(BTN_BOARD_CONNECT_OK, anchor="right"),
            f"{label}·决定装备",
        )
        confirm_items: list[Any] = []
        replaced_from_other = False
        replace_modal_roi = self._ui_roi((600, 440, 450, 190), anchor="center")
        for poll_i in range(3):
            self.nav._sleep(0.75 if poll_i == 0 else 0.45)
            _, confirm_items = self.nav.look(still_ok=True)
            if self._has_danger_diamond(confirm_items):
                logger.warning("连结卡确认弹窗：检测到钻石字样，立即安全关闭")
                self.nav.tap(modal_close_pt, "安全关闭连结卡弹窗")
                self.nav._sleep(0.8)
                if used_filter:
                    _, after_close = self.nav.look(still_ok=True)
                    if self._is_connect_picker_open(after_close):
                        self._clear_connect_card_filter()
                    else:
                        self._connect_filter_dirty = True
                self._dismiss_node_card()
                return False
            is_replace_modal = (
                find(confirm_items, "是否更换连结") is not None
                or find(confirm_items, "当前正在连结") is not None
            )
            modal_ok = (
                find(confirm_items, "更换", replace_modal_roi)
                or find(confirm_items, "决定", replace_modal_roi)
                or find(confirm_items, "确定", replace_modal_roi)
                or find(confirm_items, "确认", replace_modal_roi)
            )
            if is_replace_modal or (modal_ok is not None and not self._is_connect_picker_open(confirm_items)):
                tap_pt = (
                    center(modal_ok)
                    if modal_ok is not None
                    else self._ui_point((755, 555), anchor="center")
                )
                self.nav.tap(tap_pt, f"{label}·确认更换连结")
                replaced_from_other = True
                self.nav._sleep(1.05)
                _, confirm_items = self.nav.look(still_ok=True)
                break
            # 若选卡面板已关闭且未弹确认窗，说明无冲突已直接装备完成
            if not self._is_connect_picker_open(confirm_items):
                break
        if used_filter:
            if self._is_connect_picker_open(confirm_items):
                self._clear_connect_card_filter()
            else:
                self._connect_filter_dirty = True
        self._dismiss_node_card()
        logger.info(
            "连结卡 %s：已装备「%s」（匹配度 %.3f%s）",
            label,
            card_desc,
            picked_score,
            "，已从其他成员转移过来" if replaced_from_other else "",
        )
        return True

    def _run_member_connect_cards(self, plan: MemberBoardPlan) -> int:
        """阶段 3：为当前成员装备所有计划的连结卡（按 (0,0) → (7,0) → (-7,0) → (0,-7) 顺路处理）。"""
        if not self.equip_connect_cards or not plan.connect_cards:
            return 0
        slot_order = {(0, 0): 0, (7, 0): 1, (-7, 0): 2, (0, -7): 3}
        slots = sorted(plan.connect_cards, key=lambda s: slot_order.get((s.col, s.row), 9))
        logger.info(
            "【阶段3·连结卡】成员 %s（计划填入 %d 张连结卡%s）",
            plan.member or "当前成员",
            len(slots),
            " [干跑模式]" if self.dry_run else "",
        )
        self._ensure_ready_for_member(plan.member)
        if plan.member:
            # 同成员刚做完重置/解锁且相机已同步时免退出重进，交由后续 _pan_to_cell 从当前同步位置顺路平移或按需归中
            self.recenter_member_board(plan.member, recenter=False)
        done = 0
        for s in slots:
            if self.nav.stop.is_set():
                break
            if self._execute_connect_card(s):
                done += 1
        self._dismiss_node_card()
        return done

    def execute_member(self, plan: MemberBoardPlan, *, _allow_auto_reconcile: bool = True) -> dict[str, Any]:
        """执行单个成员的重置、解锁、连结卡填入、剩余点数校验及偏差自动校准，返回实际统计。"""
        if _allow_auto_reconcile:
            canon_em = canonical_member_name(plan.member) if plan.member else "__current__"
            self._insufficient_material_members.discard(canon_em)
        resets_done = self._run_member_resets(plan)
        unlocks_done = 0 if self.nav.stop.is_set() else self._run_member_unlocks(plan)
        connects_done = 0 if self.nav.stop.is_set() else self._run_member_connect_cards(plan)
        pts_info: dict[str, Any] = {}
        if not self.nav.stop.is_set() and (resets_done or unlocks_done or connects_done or plan.expected_points_remaining() is not None):
            if plan.member and canonical_member_name(self._active_member) != canonical_member_name(plan.member):
                self._ensure_ready_for_member(plan.member)
                self.recenter_member_board(plan.member, recenter=False)
            pts_info = self._verify_member_points(plan, phase="完成校验")
            if _allow_auto_reconcile:
                pts_info = self._auto_reconcile_on_mismatch(plan, pts_info)
                resets_done += int(pts_info.get("reconcile_resets", 0) or 0)
                unlocks_done += int(pts_info.get("reconcile_unlocks", 0) or 0)
                connects_done += int(pts_info.get("reconcile_connect_cards", 0) or 0)
        logger.info(
            "成员面板完成：%s（执行重置 %d 次，解锁 %d 次，连结卡 %d 张）",
            plan.member or "当前成员",
            resets_done,
            unlocks_done,
            connects_done,
        )
        out: dict[str, Any] = {"resets": resets_done, "unlocks": unlocks_done}
        if connects_done or plan.connect_cards:
            out["connect_cards"] = connects_done
        if pts_info and (pts_info.get("game_points_remaining") is not None or pts_info.get("expected_points_remaining") is not None):
            out.update(pts_info)
        return out

    def execute_plan(self, plan: BoardPlan) -> dict[str, dict[str, Any]]:
        """执行多成员面板计划：按成员去重，稳健固定 3 阶段（全员重置退材 + 纯重置顺手装卡 → 全员解锁顺手装卡 → 纯连结卡）+ 逐人双项校验。"""
        _from_reconcile = bool(getattr(self, "_in_reconcile", False))
        if not _from_reconcile:
            self._skip_nodes_members.clear()
            self._skip_nodes_info.clear()
            self._insufficient_material_members.clear()
        deduped: list[MemberBoardPlan] = []
        seen_idx: dict[str, int] = {}
        for m in plan.members:
            canon = canonical_member_name(m.member) if m.member else ""
            if canon and canon in seen_idx:
                deduped[seen_idx[canon]] = m
            else:
                if canon:
                    seen_idx[canon] = len(deduped)
                deduped.append(m)
        plan = BoardPlan(version=plan.version, members=deduped, materials=dict(plan.materials))

        summary: dict[str, dict[str, Any]] = {
            (m.member or f"member_{idx}"): {"resets": 0, "unlocks": 0, "connect_cards": 0}
            for idx, m in enumerate(plan.members)
        }
        if len(plan.members) <= 1:
            for idx, m in enumerate(plan.members):
                if self.nav.stop.is_set():
                    break
                key = m.member or f"member_{idx}"
                summary[key] = self._run_with_relogin_retry(
                    key,
                    lambda _m=m: self.execute_member(_m, _allow_auto_reconcile=not _from_reconcile),
                )
            if not _from_reconcile and not self.nav.stop.is_set():
                self._log_final_remaining_summary(plan, summary)
            return summary

        _branch_rank_map = {"hololive": 0, "hololive ID": 1, "hololive EN": 2, "DEV_IS": 3}

        def _branch_rank(member_name: str) -> int:
            return _branch_rank_map.get(member_branch(member_name) or "", 9)

        has_reset_map: dict[int, bool] = {}
        has_unlock_map: dict[int, bool] = {}
        has_connect_map: dict[int, bool] = {}
        for idx, m in enumerate(plan.members):
            has_reset_map[idx] = bool(compute_reset_roots(m.reset_nodes, kept_nodes=m.target_unlocked or None))
            has_unlock_map[idx] = bool(
                compute_unlock_targets(m.unlock_nodes, fast_path=self.fast_path, kept_nodes=m.target_unlocked or None)
            )
            has_connect_map[idx] = bool(self.equip_connect_cards and m.connect_cards)
            if not has_reset_map[idx] and not has_unlock_map[idx] and not has_connect_map[idx]:
                key = m.member or f"member_{idx}"
                exp_rem = m.expected_points_remaining()
                exp_rng = m.expected_unlocked_count_range()
                summary[key].update(
                    {
                        "expected_points_remaining": exp_rem,
                        "expected_unlocked_range": list(exp_rng) if exp_rng is not None else None,
                        "status": "no_op",
                    }
                )

        def _finish_verify_member(
            idx: int,
            m: MemberBoardPlan,
            *,
            phase: str,
            reuse_skip_cache: bool,
        ) -> dict[str, Any]:
            key = m.member or f"member_{idx}"
            canon_m = canonical_member_name(m.member) if m.member else ""
            if reuse_skip_cache and canon_m and canon_m in self._skip_nodes_info:
                pts_info = dict(self._skip_nodes_info[canon_m])
            else:
                pts_info = self._verify_member_points(m, phase=phase)
                if not _from_reconcile:
                    pts_info = self._auto_reconcile_on_mismatch(m, pts_info)
                    summary[key]["resets"] += int(pts_info.get("reconcile_resets", 0) or 0)
                    summary[key]["unlocks"] += int(pts_info.get("reconcile_unlocks", 0) or 0)
                    summary[key]["connect_cards"] += int(pts_info.get("reconcile_connect_cards", 0) or 0)
            summary[key].update(pts_info)
            return pts_info

        # 固定 3 阶段：阶段 1 全员重置（纯重置+连结卡、或命中余点一致跳过的成员原地顺手装卡与校验）→ 阶段 2 全员解锁+顺手装卡 → 阶段 3 纯连结卡
        handled_stage3: set[int] = set()
        completed_in_stage1: set[int] = set()
        reset_entries = [(idx, m) for idx, m in enumerate(plan.members) if has_reset_map[idx]]
        reset_entries.sort(key=lambda pair: (1 if has_unlock_map[pair[0]] else 0, _branch_rank(pair[1].member), pair[0]))
        last_reset_idx: int | None = None
        for idx, m in reset_entries:
            if self.nav.stop.is_set():
                break
            key = m.member or f"member_{idx}"
            base_entry = dict(summary[key])

            def _run_stage1(
                _idx: int = idx,
                _m: MemberBoardPlan = m,
                _key: str = key,
                _base: dict[str, Any] = base_entry,
            ) -> tuple[bool, bool]:
                summary[_key] = dict(_base)
                summary[_key]["resets"] = self._run_member_resets(_m)
                canon_r = canonical_member_name(_m.member) if _m.member else ""
                skipped_in_stage1 = bool(self.skip_if_matched and canon_r and canon_r in self._skip_nodes_members)
                ran_connect = False
                completed_skip = False
                # 若该成员后续没有待解锁格（纯重置或纯重置+连结卡），或阶段 1 已命中余点+解锁数一致跳过，
                # 原地顺手完成连结卡与严格校验，不再留到阶段 2/3 二次切人
                if (not has_unlock_map[_idx] or skipped_in_stage1) and not self.nav.stop.is_set():
                    if has_connect_map[_idx]:
                        summary[_key]["connect_cards"] = self._run_member_connect_cards(_m)
                        ran_connect = True
                    if not self.nav.stop.is_set() and (
                        _m.expected_points_remaining() is not None or _m.expected_unlocked_count_range() is not None
                    ):
                        reuse_skip = bool(not ran_connect and canon_r and canon_r in self._skip_nodes_info)
                        _finish_verify_member(
                            _idx,
                            _m,
                            phase="连结卡后校验" if ran_connect else "重置后校验",
                            reuse_skip_cache=reuse_skip,
                        )
                    if skipped_in_stage1 and not self.nav.stop.is_set():
                        completed_skip = True
                return ran_connect, completed_skip

            ran_connect, completed_skip = self._run_with_relogin_retry(f"阶段1·{key}", _run_stage1)
            last_reset_idx = idx
            if ran_connect:
                handled_stage3.add(idx)
            if completed_skip:
                completed_in_stage1.add(idx)

        # 阶段 2：全局再解锁（承接最后重置成员免切人，其余按分支聚类；解锁完顺路完成连结卡与点数校验，有偏差则原地自动校准）
        unlock_entries = [
            (idx, m)
            for idx, m in enumerate(plan.members)
            if has_unlock_map[idx] and idx not in completed_in_stage1
        ]
        unlock_entries.sort(
            key=lambda pair: (0 if (last_reset_idx is not None and pair[0] == last_reset_idx) else 1, _branch_rank(pair[1].member), pair[0])
        )
        for idx, m in unlock_entries:
            if self.nav.stop.is_set():
                break
            key = m.member or f"member_{idx}"
            base_entry = dict(summary[key])

            def _run_stage2(
                _idx: int = idx,
                _m: MemberBoardPlan = m,
                _key: str = key,
                _base: dict[str, Any] = base_entry,
            ) -> bool:
                summary[_key] = dict(_base)
                canon_u = canonical_member_name(_m.member) if _m.member else ""
                skipped_without_switch = bool(self.skip_if_matched and canon_u and canon_u in self._skip_nodes_members)
                summary[_key]["unlocks"] = self._run_member_unlocks(_m)
                ran_connect = False
                if has_connect_map[_idx] and not self.nav.stop.is_set():
                    summary[_key]["connect_cards"] = self._run_member_connect_cards(_m)
                    ran_connect = True
                if not self.nav.stop.is_set():
                    # 阶段 1 已命中余点一致跳过且本轮未切到该成员（无连结卡或已跳过解锁），直接复用阶段 1 缓存的校验结果，
                    # 绝不对当前仍停留在其他成员的画面调用 _verify_member_points 引发误判与多余全盘扫描！
                    reuse_skip = bool(skipped_without_switch and not ran_connect and canon_u in self._skip_nodes_info)
                    _finish_verify_member(
                        _idx,
                        _m,
                        phase="完成校验",
                        reuse_skip_cache=reuse_skip,
                    )
                return ran_connect

            ran_connect = self._run_with_relogin_retry(f"阶段2·{key}", _run_stage2)
            if ran_connect:
                handled_stage3.add(idx)

        # 阶段 3：处理仅有连结卡变更（无重置格、无解锁格）的成员（同样按分支聚类）
        if self.equip_connect_cards:
            stage3_entries = [
                (idx, m)
                for idx, m in enumerate(plan.members)
                if idx not in handled_stage3 and m.connect_cards
            ]
            stage3_entries.sort(key=lambda pair: (_branch_rank(pair[1].member), pair[0]))
            for idx, m in stage3_entries:
                if self.nav.stop.is_set():
                    break
                key = m.member or f"member_{idx}"
                base_entry = dict(summary[key])

                def _run_stage3(
                    _idx: int = idx,
                    _m: MemberBoardPlan = m,
                    _key: str = key,
                    _base: dict[str, Any] = base_entry,
                ) -> None:
                    summary[_key] = dict(_base)
                    summary[_key]["connect_cards"] = self._run_member_connect_cards(_m)
                    if not self.nav.stop.is_set() and (
                        _m.expected_points_remaining() is not None or _m.expected_unlocked_count_range() is not None
                    ):
                        _finish_verify_member(
                            _idx,
                            _m,
                            phase="连结卡后校验",
                            reuse_skip_cache=False,
                        )

                self._run_with_relogin_retry(f"阶段3·{key}", _run_stage3)

        if not _from_reconcile and not self.nav.stop.is_set():
            self._log_final_remaining_summary(plan, summary)
        return summary


    def _scan_visible_cells(
        self,
        unlocked: set[tuple[int, int]],
        locked: set[tuple[int, int]],
    ) -> None:
        """在当前洁净无遮挡面板帧上，批量视觉判定所有落在安全视野内的网格节点（无畸变 W_720 x 720 画布）。"""
        frame = self.nav._frame
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            return
        fh, fw = frame.shape[:2]
        w720 = _board_canvas_width(fw, fh)
        pad_c = max(0, w720 - 1280)
        tl_x = 390 + (70 if pad_c > 0 else 0)
        # 仅采样完全避开顶栏、底栏与右下角头像的洁净内部视区
        min_c = max(-11, int(math.ceil((75.0 - self.origin_x) / BOARD_CELL_PX)))
        max_c = min(11, int(math.floor((1195.0 + pad_c - self.origin_x) / BOARD_CELL_PX)))
        min_r = max(-15, int(math.ceil((125.0 - self.origin_y) / BOARD_CELL_PX)))
        max_r = min(10, int(math.floor((535.0 - self.origin_y) / BOARD_CELL_PX)))
        for r in range(min_r, max_r + 1):
            for c in range(min_c, max_c + 1):
                if (c, r) not in STANDARD_BOARD_CELLS or (c, r) in _CONNECT_SLOT_CELLS:
                    continue
                cx = round(self.origin_x + c * BOARD_CELL_PX)
                cy = round(self.origin_y + r * BOARD_CELL_PX)
                # 避开右上角成就图标 (x > 1135+pad, y < 225) 与左上角标题 (x < tl_x, y < 120)
                if cx > 1135 + pad_c and cy < 225:
                    continue
                if cx < tl_x and cy < 120:
                    continue
                st = classify_board_cell(frame, cx, cy)
                if st == "unlocked":
                    unlocked.add((c, r))
                    locked.discard((c, r))
                elif st == "locked" and (c, r) not in unlocked:
                    locked.add((c, r))

    def _current_unlocked_count(self, items: list[Any]) -> int | None:
        """读取右下角游戏官方「解锁数 NN」数值（全帧 OCR 优先，个位数 0~9 自动触发局部高对比度精读，并按 0<=v<=155 拒收脏读）。"""
        label_roi = self._ui_roi((860, 635, 220, 75), anchor="right")
        cands_roi = self._ui_roi((860, 635, 260, 80), anchor="right")
        label = find(items, "解锁数", label_roi)
        cands = [it for it in items if in_roi(it, cands_roi)]
        cands.sort(key=lambda it: it.x)
        joined = " ".join(it.text.strip() for it in cands)
        m = re.search(r"解锁数\D*(\d{1,3})", joined)
        if m:
            val = int(m.group(1))
            if 0 <= val <= 155:
                return val
        if label is not None:
            for it in cands:
                if it.x >= label.x and re.fullmatch(r"\d{1,3}", it.text.strip()):
                    val = int(it.text.strip())
                    if 0 <= val <= 155:
                        return val
        return self._read_digits_from_crop(BOARD_UNLOCKED_DIGIT_ROI, max_digits=3, max_value=155, roi_anchor="right")

    def scan_member_board(self, member_name: str) -> dict[str, set[tuple[int, int]]]:
        """沿四条主干（3 格重叠步长）快速全盘视觉扫描某个成员的全部 156 格，返回 {'unlocked': set, 'locked': set}。"""

        def _scan_once() -> dict[str, set[tuple[int, int]]]:
            self._ensure_ready_for_member(member_name)
            if member_name:
                self.recenter_member_board(member_name, force=True)
            unlocked: set[tuple[int, int]] = set()
            locked: set[tuple[int, int]] = set()
            self._scan_visible_cells(unlocked, locked)

            # 按四条主轴分臂巡检（配合 _pan_center_view 居中采样，确保 STANDARD_BOARD_CELLS - _CONNECT_SLOT_CELLS 全部 152/152 格 100% 覆盖）
            arm_routes: tuple[tuple[tuple[int, int], ...], ...] = (
                ((-4, 0), (-8, 0), (-7, -2), (-7, 2), (-7, 3)),
                ((4, 0), (8, 0), (7, -2), (7, 2), (7, 3)),
                ((0, 3), (0, 6), (0, 9)),
                (
                    (0, -3),
                    (0, -4),
                    (0, -6),
                    (0, -8),
                    (-5, -8),
                    (-8, -8),
                    (-5, -6),
                    (-5, -10),
                    (0, -8),
                    (5, -8),
                    (8, -8),
                    (5, -6),
                    (5, -10),
                    (0, -8),
                    (0, -11),
                    (0, -13),
                    (0, -14),
                ),
            )
            prev_center_view = bool(getattr(self, "_pan_center_view", False))
            self._pan_center_view = True
            try:
                for route_idx, route in enumerate(arm_routes):
                    if self.nav.stop.is_set():
                        break
                    if route_idx > 0:
                        self._exit_and_reenter_board()
                        if self._camera_synced:
                            self._scan_visible_cells(unlocked, locked)
                    for col, row in route:
                        if self.nav.stop.is_set():
                            break
                        pt = self._pan_to_cell(col, row)
                        if pt is not None and self._camera_synced:
                            self._scan_visible_cells(unlocked, locked)
                        else:
                            logger.warning("全盘视觉扫描 %s：巡检点 (%d,%d) 失步，跳过该视点采样并归中", member_name, col, row)
                            self._exit_and_reenter_board()
            finally:
                self._pan_center_view = prev_center_view
            logger.info(
                "全盘视觉扫描完成：%s（识别已激活 %d 格，未激活 %d 格）",
                member_name or "当前成员",
                len(unlocked),
                len(locked),
            )
            return {"unlocked": unlocked, "locked": locked}

        return self._run_with_relogin_retry(f"全盘扫描·{member_name or '当前成员'}", _scan_once, max_retries=2)

    def audit_and_reconcile_plan(
        self,
        plan: BoardPlan,
        *,
        report_path: str | Path = "data/board_audit_report.json",
    ) -> dict[str, Any]:
        """全盘视觉识别各成员实际已激活格子 → 对比 JSON 目标状态 → 自动记录差异报告 → 按需两阶段自动修正。

        - 若成员提供 ``target_unlocked``（新版网页脚本一键导出），完整比对全盘：
          - ``extra_in_game``：JSON 显示未激活、但游戏内实际已激活的格子（自动记录报告；非干跑时先统一重置退材料）；
          - ``missing_in_game``：JSON 要求激活、且视觉实测为未激活的格子（自动记录报告；非干跑时后统一补解锁）。
        - 若为旧版仅含 ``reset_nodes`` / ``unlock_nodes`` 的 JSON，也会检测未重置完的格、未解锁的格、以及
          上方红区意外激活的领队格并写入报告。
        """
        report: dict[str, Any] = {
            "dry_run": self.dry_run,
            "members": {},
            "summary": {"total_extra_in_game": 0, "total_missing_in_game": 0, "resets_clicked": 0, "unlocks_clicked": 0},
        }
        reconcile_members: list[MemberBoardPlan] = []
        for idx, m in enumerate(plan.members):
            if self.nav.stop.is_set():
                break
            key = m.member or f"member_{idx}"
            scan = self.scan_member_board(m.member)
            game_u = scan["unlocked"]
            game_l = scan["locked"]

            unscanned_targets: list[tuple[int, int]] = []
            if m.target_unlocked:
                target_set = {(int(c), int(r)) for c, r in m.target_unlocked if (int(c), int(r)) not in _CONNECT_SLOT_CELLS}
                extra_in_game = sorted(game_u - target_set)
                missing_in_game = sorted(target_set & game_l) if game_l else sorted(target_set - game_u)
                unscanned_targets = sorted(target_set - game_u - game_l) if game_l else []
                report_only_extra: list[tuple[int, int]] = []
                mode = "full_board"
            else:
                reset_set = {(int(c), int(r)) for c, r in m.reset_nodes if (int(c), int(r)) not in _CONNECT_SLOT_CELLS}
                unlock_set = {(int(c), int(r)) for c, r in m.unlock_nodes if (int(c), int(r)) not in _CONNECT_SLOT_CELLS}
                has_top_red_unlock = any(_is_top_red_cell(c, r) for c, r in unlock_set)
                # 旧版增量 JSON 不含全盘保留态，上方红区多余领队格只写报告告警、不盲目自动重置；
                # 使用新版带 target_unlocked 的 JSON 时才会精确自动重置所有多余激活格
                report_only_extra = (
                    sorted(p for p in game_u if _is_top_red_cell(p[0], p[1]) and p not in reset_set)
                    if not has_top_red_unlock
                    else []
                )
                extra_in_game = sorted(game_u & reset_set)
                missing_in_game = sorted(unlock_set & game_l) if game_l else sorted(unlock_set - game_u)
                mode = "delta_plus_leader_report"

            pts_check = self._verify_member_points(m, phase="校对点数")
            entry: dict[str, Any] = {
                "mode": mode,
                "scanned_unlocked_count": len(game_u),
                "scanned_locked_count": len(game_l),
                "game_points_remaining": pts_check.get("game_points_remaining"),
                "expected_points_remaining": pts_check.get("expected_points_remaining"),
                "points_match": pts_check.get("points_match"),
                "game_unlocked": pts_check.get("game_unlocked"),
                "extra_in_game": [[c, r] for c, r in extra_in_game],
                "report_only_unexpected_leader": [[c, r] for c, r in report_only_extra],
                "missing_in_game": [[c, r] for c, r in missing_in_game],
                "unscanned_targets": [[c, r] for c, r in unscanned_targets],
                "extra_reset_roots": [
                    [c, r] for c, r in compute_reset_roots(extra_in_game, kept_nodes=m.target_unlocked or None)
                ],
                "missing_unlock_targets": [
                    [c, r]
                    for c, r in compute_unlock_targets(
                        missing_in_game, fast_path=self.fast_path, kept_nodes=m.target_unlocked or None
                    )
                ],
                "resets": 0,
                "unlocks": 0,
            }
            report["members"][key] = entry
            report["summary"]["total_extra_in_game"] += len(extra_in_game)
            report["summary"]["total_missing_in_game"] += len(missing_in_game)
            if extra_in_game:
                logger.warning(
                    "【差异报告】%s：发现 %d 格「JSON 未激活但游戏内已激活」→ %s",
                    key,
                    len(extra_in_game),
                    extra_in_game[:12],
                )
            if missing_in_game:
                logger.warning(
                    "【差异报告】%s：发现 %d 格「JSON 要求激活但游戏内未激活」→ %s",
                    key,
                    len(missing_in_game),
                    missing_in_game[:12],
                )
            if not extra_in_game and not missing_in_game:
                logger.info("【差异报告】%s：全盘核对 100%% 一致，无多余/漏开格子", key)
            if extra_in_game or missing_in_game:
                reconcile_members.append(
                    MemberBoardPlan(
                        member=m.member,
                        reset_nodes=extra_in_game,
                        unlock_nodes=missing_in_game,
                        target_unlocked=list(m.target_unlocked),
                    )
                )

        if reconcile_members and not self.dry_run and not self.nav.stop.is_set():
            prev_in_rec = self._in_reconcile
            self._in_reconcile = True
            try:
                exec_res = self.execute_plan(BoardPlan(members=reconcile_members))
            finally:
                self._in_reconcile = prev_in_rec
            for k, v in exec_res.items():
                if k in report["members"]:
                    report["members"][k]["resets"] = v.get("resets", 0)
                    report["members"][k]["unlocks"] = v.get("unlocks", 0)
                    report["summary"]["resets_clicked"] += v.get("resets", 0)
                    report["summary"]["unlocks_clicked"] += v.get("unlocks", 0)

        out = Path(report_path)
        _atomic_write_text(out, json.dumps(report, ensure_ascii=False, indent=2))
        logger.info(
            "全盘校对报告已保存至 %s（多开 %d 格 / 漏开 %d 格，执行重置 %d 次 / 解锁 %d 次）",
            out,
            report["summary"]["total_extra_in_game"],
            report["summary"]["total_missing_in_game"],
            report["summary"]["resets_clicked"],
            report["summary"]["unlocks_clicked"],
        )
        return report


def run_board_plan(
    cfg: Config,
    plan: BoardPlan,
    *,
    fast_path: bool = True,
    dry_run: bool = False,
    reconcile: bool = False,
    equip_connect_cards: bool = True,
    skip_if_matched: bool = False,
    report_path: str | Path = "data/board_audit_report.json",
    stop: threading.Event | None = None,
) -> dict[str, Any]:
    """连接设备并执行完整的 Holo 成员面板自动调整（含连结卡填入、剩余点数校验或全盘视觉扫描校对）。"""
    stop_ev = stop or threading.Event()
    ocr = open_ocr(cfg)
    with open_device(cfg) as (src, touch):
        nav = GameNavigator(cfg, src, touch, ocr, stop=stop_ev)
        executor = BoardExecutor(
            nav,
            fast_path=fast_path,
            dry_run=dry_run,
            equip_connect_cards=equip_connect_cards,
            skip_if_matched=skip_if_matched,
        )
        if reconcile:
            return executor.audit_and_reconcile_plan(plan, report_path=report_path)
        return executor.execute_plan(plan)
