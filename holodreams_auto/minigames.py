"""小游戏集成适配器：接入 third_party 下的猜高低（High & Low）与自动钓鱼（Fishing），并支持不在界面时自动地图寻路前往。

设计目标：
1. 保持 ``third_party/high_low`` 与 ``third_party/fishing`` 上游源码零侵入，便于后续同步更新。
2. 通过 ``open_device(cfg)`` 建立统一设备桥接，兼容 MuMu 模拟器、Steam PC 桌面版与 ADB。
3. 当尚未处于目标小游戏界面（``auto_nav=True``）时，自动回到乐园主界面打开 MAP，切换到对应区域与地图点位
   （``电玩巨蛋城 → 游玩区域 → 强欲之牌（猜高低）`` 或 ``汽水泡泡海湾 → 菈米的冰天雪堡（钓场）``），点击「移动」传送后
   走近交互并自动进入小游戏再开始运行。
4. 严格隔离顶层模块命名冲突（如 ``app_locale``、``fluent_theme``、``global_hotkey``、``gui``），
   并支持一键拉起原版独立 GUI（仅限 Steam PC 版）。
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import math
import os
import random
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from .config import Config
from .context import SetupError, open_device, open_ocr
from .device.base import hidden_subprocess_kwargs
from .geometry import is_wide_aspect
from .nav.daily import BTN_PARK_DIALOG, BTN_TOP_CLOSE, has_confirm, home_icon
from .nav.navigator import (
    BTN_DOWNLOAD_OK,
    DATE_CHANGE_OK_ROI,
    DESIGN_H,
    DESIGN_W,
    DOWNLOAD_OK_ROI,
    IN_GAME_SCREENS,
    GameNavigator,
)
from .nav.screens import (
    Rect,
    Screen,
    _compact,
    center,
    classify,
    find,
    frame_size,
    in_roi,
    is_safe_cyan_banner_ok,
    loading,
    looks_like_date_change_banner,
    wide_point,
    wide_roi,
    wide_x,
    wide_x_scale,
)
from .runner import DateChangeRelogin

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY_DIR = ROOT / "third_party"
HIGH_LOW_DIR = THIRD_PARTY_DIR / "high_low"
FISHING_DIR = THIRD_PARTY_DIR / "fishing"

HIGH_LOW_STRATEGIES = ("legacy", "phased")
FISHING_LANGUAGES = ("auto", "zh-CN", "zh-TW", "ja", "en", "ko", "id")

# 1280x720 乐园主界面与地图导航坐标（由实机与用户地图截图精确标定）
BTN_HOME_MAP = (128, 128)
BTN_MAP_TAB_ARCADE = (80, 526)        # 地图左侧中格（行星图标 → 电玩巨蛋城）
BTN_MAP_TAB_BAY = (78, 612)           # 地图左侧下格（海盗船图标 → 汽水泡泡海湾）
BTN_MAP_FLOOR_LOBBY = (213, 664)      # 电玩巨蛋城底部「大厅」分页
BTN_MAP_FLOOR_PLAY = (331, 664)       # 电玩巨蛋城底部「游玩区域」分页
BTN_MAP_PIN_ARCADE_TOP = (646, 105)    # 电玩巨蛋城 · 游玩区域顶部固定小游戏（游戏区=终极向前冲，赌场区=扑克屋！）
BTN_MAP_PIN_HIGH_LOW = (874, 253)      # 电玩巨蛋城 · 赌场区域 · 强欲之牌（猜高低）黄色手柄图标（总览固定位置）
BTN_MAP_PIN_ARCADE_LEVER = (670, 204)  # 电玩巨蛋城 · 大厅 · 切换操纵杆（更改游玩区域）蓝色时钟图标（总览固定位置）
BTN_MAP_PIN_CAPSULE_GACHA = (536, 441) # 电玩巨蛋城 · 游戏区域 · 扭蛋明猩（道具扭蛋）蓝色礼盒图标（总览固定位置）
BTN_MAP_PIN_CLAW_MACHINE = (466, 340)  # 电玩巨蛋城 · 游戏区域 · 夹萝卜机（扭蛋明猩正上方备用传送点）
BTN_MAP_PIN_LAMY_FISHING = (640, 356)  # 汽水泡泡海湾 · 菈米的冰天雪堡（钓场）蓝白鱼钩图标
BTN_MAP_MOVE = (1021, 533)             # 地图右侧弹窗「✓ 移动」按钮
BTN_MAP_CARD_CLOSE = (1192, 134)       # 地图右侧地点详情卡片关闭按钮
BTN_MAP_ZOOM_MIN = (992, 666)          # 地图右下角缩放滑条最左端（拉远至全域总览）

MAP_TITLE_ROI: Rect = (70, 30, 360, 65)
MAP_FLOOR_ROI: Rect = (140, 625, 320, 80)
MAP_CARD_ROI: Rect = (810, 110, 420, 490)
MAP_MOVE_ROI: Rect = (840, 450, 360, 145)
MAP_CANVAS_ROI: Rect = (145, 90, 1040, 545)
ARCADE_TOP_PIN_ROI: Rect = (340, 85, 480, 215)

# 实机中 3D 悬浮图标文本（如「钓鱼」）会出现在 x=715..780，真实交互气泡固定在右侧 x>=875。
PARK_INTERACT_ROI: Rect = (875, 250, 385, 270)
PARK_3D_MARKER_ROI: Rect = (220, 110, 940, 350)

# 10x10 归一化鱼钩图标掩膜（用于区分汽水泡泡海湾中的「钓场」图钉与时钟/购物车/轮船/冲刺等其它蓝色图钉）
_FISHHOOK_ICON_MASK = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 1, 1, 0, 1],
        [0, 0, 0, 0, 0, 1, 1, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
        [1, 1, 0, 0, 0, 0, 1, 1, 1, 1],
        [1, 1, 1, 0, 0, 0, 0, 1, 1, 0],
        [1, 1, 1, 0, 0, 0, 0, 1, 1, 0],
        [1, 1, 0, 0, 0, 0, 0, 1, 1, 0],
        [1, 1, 0, 0, 0, 0, 1, 1, 1, 0],
    ],
    dtype=np.float32,
)
_FISHHOOK_ICON_NORM = float(np.linalg.norm(_FISHHOOK_ICON_MASK)) + 1e-6

_MAP_ARCADE_KEYWORDS = ("电玩", "巨蛋", "arcade", "game")
_MAP_BAY_KEYWORDS = ("汽水", "泡泡", "海湾", "bay", "soda", "bubble")
_HIGH_LOW_CARD_EXACT = ("强欲", "猜高低", "shiori", "highelow", "highlow", "high", "greedy", "novella")
_ARCADE_LEVER_CARD = ("切换操纵杆", "操纵杆", "更改游玩区域", "切换两个区域", "switchlever", "lever", "changeplayarea", "切替レバー", "レバー", "전환레버", "레버")
_CAPSULE_GACHA_CARD = ("扭蛋明猩", "道具扭蛋", "胶囊扭蛋", "kaela", "gachagorilla", "capsule", "itemgacha", "ガチャゴリラ", "アイテムガチャ", "캡슐가챠")
_CLAW_MACHINE_CARD = ("夹萝卜机", "萝卜子", "娃娃机", "roboco", "cranegame", "claw", "クレーン", "크레인")
_FIXED_ARCADE_TARGETS = frozenset({"high_low", "arcade_lever", "capsule_gacha", "claw_machine"})
_ARCADE_GAME_ZONE_CARDS = ("终极向前冲", "向前冲", "megacircuit", "火热竞速", "メガサーキット", "메가서킷", *_CAPSULE_GACHA_CARD, *_CLAW_MACHINE_CARD)
_ARCADE_CASINO_ZONE_CARDS = (
    "扑克屋", "扑克", "pokajan", "poker", "赌场", "大型牌桌", "凑牌型",
    "ポーカー", "カジノ", "포커", "카지노", "casino", *_HIGH_LOW_CARD_EXACT,
)
_FISHING_CARD_PLACE = ("冰天雪堡", "雪堡", "雪景", "拉米", "菈米", "lamy", "snow")
_FISHING_CARD_TYPE = ("钓场", "钓鱼", "fish")

_HIGH_LOW_PARK_PILLS = ("猜高低", "玩猜高低", "强欲", "high", "greedy", "card", "游玩", "开始", "游戏", "对决", "挑战", "对话", "play", "start", "challenge", "talk")
_ARCADE_LEVER_PILLS = (
    "切换操纵杆",
    "拉动操纵杆",
    "拉操纵杆",
    "更改游玩区域",
    "切换游玩区域",
    "切换区域",
    "游玩区域",
    "操纵杆",
    "拉动",
    "switchlever",
    "pulllever",
    "changeplayarea",
    "lever",
    "切替レバー",
    "レバー",
    "전환레버",
    "레버",
)
_LEVER_CASINO_CHOICE = ("切换为赌场", "赌场区", "赌场", "casino", "カジノ", "카지노")
_LEVER_GAME_CHOICE = ("切换为游戏", "游戏区", "街机区", "gamearea", "arcadearea", "ゲームエリア", "게임구역")
_LEVER_CANCEL_CHOICE = ("不进行更改", "不更改", "取消", "donotchange", "cancel", "変更しない", "변경하지")
_CAPSULE_GACHA_PILLS = ("旋转操纵杆", "转操纵杆", "扭蛋明猩", "道具扭蛋", "胶囊扭蛋", "抽奖", "扭蛋", "胶囊", "操纵杆", "kaela", "capsule", "gacha", "turnlever", "spinlever", "ガチャ", "回す", "뽑기")
_FISHING_PARK_PILLS = ("钓鱼", "开始钓鱼", "钓场", "抛竿", "投竿", "垂钓", "游玩", "开始", "fish", "cast", "play", "start", "talk", "对话")
_FISHING_READY_TOKENS = (
    "钓鱼", "钓场", "鱼饵", "抛竿", "投竿", "垂钓", "钓竿", "图鉴",
    "fish", "bait", "cast", "rod", "lure", "tackle", "caught", "record", "encyclopedia",
    "つり", "釣り", "낚시",
)
_SAFE_ENTRY_CONFIRM = ("开始游玩", "开始游戏", "开始挑战", "进入", "游玩", "挑战", "开始", "确定", "确认", "ok", "yes", "play", "start", "enter", "confirm")
_LEVER_CONFIRM_BUTTONS = ("切换", "更改", "确定", "决定", "确认", "是", "ok", "yes", "confirm", "switch", "change")
_CAPSULE_DRAW_BUTTONS = ("使用游戏币", "抽1次", "抽一次", "再抽一次", "抽奖", "抽取", "扭蛋", "转一下", "draw", "spin", "pull", "回す", "引く", "뽑기")
_CAPSULE_CONFIRM_BUTTONS = ("确定", "决定", "开始", "确认", "是", "ok", "confirm", "yes")
_DANGER_WORDS = ("钻石", "付费", "购买", "商店", "消费")
_CAPSULE_DANGER_WORDS = ("红色钻石", "蓝色钻石", "钻石", "diamond", "ダイヤ", "다이아", "付费", "购买", "商店", "消费")
_DAILY_CAP_DIALOG_TOKENS = ("今天结束", "今日结束", "下次再来", "明天再来", "明日再来", "已达上限", "达到上限", "次数已用完", "limit", "tomorrow", "come back", "done for today", "finished for today")
_CAPSULE_LIMIT_TOKENS = ("无法再抽", "不能再抽", "今天无法", "今日无法", "0/3", "剩余0", "还剩0", "0次", *_DAILY_CAP_DIALOG_TOKENS, "本日", "終了", "cannotdraw", "nomoredraw")
_CAPSULE_INSUFFICIENT_TOKENS = ("游戏币不足", "硬币不足", "金币不足", "余额不足", "不足", "不够", "insufficient", "notenough", "足りません", "부족")

# 上游两个仓库共用的顶层模块名，调用前暂存并清理，避免同进程内混入旧模块对象。
_UPSTREAM_MODULE_NAMES = (
    "app_locale",
    "app_settings",
    "asset_vision",
    "auto_bot",
    "auto_fishing",
    "bot_control",
    "bot_vision",
    "challenge_reward",
    "daily_accounting",
    "diagnostics",
    "fluent_theme",
    "global_hotkey",
    "gui",
    "hotkey_settings",
    "main_ui",
    "phased_strategy",
    "poker_core",
    "recognizer",
    "reward_vision",
    "settlement",
    "startup_trace",
    "user_storage",
)

# 鼠标独立槽位 9：避免 Win32Touch 在 finger 0..5 触发音游轨道键盘按键（S,D,F,J,K,L）。
_POINTER_FINGER = 9


def _resolve_python_exe() -> str:
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        cand = exe.with_name("python.exe")
        if cand.is_file():
            return str(cand)
    return str(exe)


@contextlib.contextmanager
def _isolated_upstream(upstream_dir: Path) -> Iterator[None]:
    """临时将目标上游目录置于 ``sys.path`` 首位，并在退出时恢复 ``sys.modules`` 现场。"""
    if not upstream_dir.is_dir():
        raise SetupError(f"未找到小游戏组件目录：{upstream_dir}")

    saved_modules: dict[str, Any] = {}
    for name in _UPSTREAM_MODULE_NAMES:
        if name in sys.modules:
            saved_modules[name] = sys.modules.pop(name)

    dir_str = str(upstream_dir)
    had_path = dir_str in sys.path
    if had_path:
        sys.path.remove(dir_str)
    sys.path.insert(0, dir_str)
    importlib.invalidate_caches()
    try:
        yield
    finally:
        for name in _UPSTREAM_MODULE_NAMES:
            sys.modules.pop(name, None)
        sys.modules.update(saved_modules)
        try:
            sys.path.remove(dir_str)
        except ValueError:
            pass
        if had_path:
            sys.path.append(dir_str)


def launch_upstream_minigame_ui(kind: str) -> subprocess.Popen:
    """独立子进程打开原版 Fluent/求解器桌面工具（仅适用 Windows Steam PC 版）。"""
    if kind == "puka_fight":
        from .portal_minigames import launch_puka_solver_ui

        return launch_puka_solver_ui()
    targets = {
        "high_low": HIGH_LOW_DIR / "main_ui.py",
        "fishing": FISHING_DIR / "gui.py",
    }
    entry = targets.get(kind)
    if entry is None:
        raise ValueError(f"未知小游戏组件：{kind!r}")
    if not entry.is_file():
        raise SetupError(f"未找到原版入口脚本：{entry}")
    return subprocess.Popen(
        [_resolve_python_exe(), str(entry)],
        cwd=str(entry.parent),
        **hidden_subprocess_kwargs(pipe_stdin=False),
    )


def _check_aspect_16_9(width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise SetupError(f"游戏画面尺寸无效：{width}x{height}")
    if abs(width / height - 16.0 / 9.0) > 0.12:
        raise SetupError(f"小游戏要求 16:9 横屏比例，当前画面为 {width}x{height}，请先调为 16:9 后重试")


def _require_minigame_dep(pkg: str, hint: str) -> None:
    try:
        importlib.import_module(pkg)
    except ImportError as e:
        raise SetupError(f"运行该小游戏缺少依赖 `{pkg}`：{e}。请运行 `{hint}` 后重试。") from e


def _normalize_frame_1280(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    if (w, h) == (1280, 720):
        return frame
    return cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)


def _roi_text_compact(items: list[Any], roi: Rect) -> str:
    return "".join(_compact(it.text).lower() for it in items if in_roi(it, roi))


def _nav_screen_size(nav: Any | None = None, frame: np.ndarray | None = None) -> tuple[int, int]:
    if isinstance(frame, np.ndarray) and frame.ndim >= 2 and frame.shape[0] > 0 and frame.shape[1] > 0:
        return int(frame.shape[1]), int(frame.shape[0])
    if nav is not None:
        nf = getattr(nav, "_frame", None)
        if isinstance(nf, np.ndarray) and nf.ndim >= 2 and nf.shape[0] > 0 and nf.shape[1] > 0:
            return int(nf.shape[1]), int(nf.shape[0])
        src = getattr(nav, "source", None)
        sz = getattr(src, "size", None)
        if isinstance(sz, (tuple, list)) and len(sz) == 2 and sz[0] > 0 and sz[1] > 0:
            return int(sz[0]), int(sz[1])
    return 1280, 720


def _map_home_btn(sw: int, sh: int) -> tuple[int, int]:
    return (162, 118) if is_wide_aspect(sw, sh) else BTN_HOME_MAP


def _map_zoom_min_btn(sw: int, sh: int) -> tuple[int, int]:
    return wide_point((1030, 666), sw, sh, anchor="right") if is_wide_aspect(sw, sh) else BTN_MAP_ZOOM_MIN


def _map_area_tab_btn(is_arcade: bool, sw: int, sh: int) -> tuple[int, int]:
    if is_wide_aspect(sw, sh):
        return (115, 526) if is_arcade else (115, 612)
    return BTN_MAP_TAB_ARCADE if is_arcade else BTN_MAP_TAB_BAY


def _map_floor_roi(sw: int, sh: int) -> Rect:
    return (140, 620, 320, 85) if is_wide_aspect(sw, sh) else MAP_FLOOR_ROI


def _map_floor_btn(is_lobby: bool, sw: int, sh: int) -> tuple[int, int]:
    if is_wide_aspect(sw, sh):
        return (225, 662) if is_lobby else (319, 662)
    return BTN_MAP_FLOOR_LOBBY if is_lobby else BTN_MAP_FLOOR_PLAY


def _map_fixed_pin_candidates(pt16: tuple[int, int], sw: int, sh: int) -> list[tuple[int, int]]:
    """宽屏地图点位智能映射：优先 +24px（左挖孔），次选 0px（无挖孔），再选 -24px（反横屏右挖孔）；16:9 恒等返回原坐标。"""
    if not is_wide_aspect(sw, sh):
        return [(round(pt16[0]), round(pt16[1]))]
    cx = round(wide_x(pt16[0], sw, sh, anchor="center"))
    py = round(pt16[1])
    return [(cx + 24, py), (cx, py), (cx - 24, py)]


def _map_park_interact_roi(sw: int, sh: int) -> Rect:
    if not is_wide_aspect(sw, sh):
        return PARK_INTERACT_ROI
    x16, y16, w16, h16 = PARK_INTERACT_ROI
    x0_r = wide_x(x16, sw, sh, anchor="right")
    x0_c = wide_x(x16, sw, sh, anchor="center")
    x1_r = wide_x(x16 + w16, sw, sh, anchor="right")
    x0 = min(x0_r, x0_c)
    return (x0, float(y16), max(1.0, x1_r - x0), float(h16))


def _park_pill_tap_point(pill: Any, frame: np.ndarray | None = None) -> tuple[int, int]:
    """计算乐园右侧交互气泡的点击坐标：直接命中识别到的气泡中心，避免 20:9 宽屏下强行推偏。"""
    cx, cy = center(pill)
    px = max(0, min(DESIGN_W - 1, round(cx)))
    py = max(0, min(DESIGN_H - 1, round(cy)))
    return (px, py)


def _find_move_button(frame: np.ndarray | None, items: list[Any]) -> tuple[float, float] | None:
    """定位地图详情弹窗底部的蓝色「✓ 移动」按钮；若受动态水印干扰导致 OCR 漏字则回退 HSV 蓝色按钮质心。"""
    fw, fh = frame_size(frame)
    move_roi = wide_roi(MAP_MOVE_ROI, fw, fh, anchor="right")
    move_it = find(items, "移动", move_roi)
    if move_it is not None:
        return center(move_it)
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    img = _normalize_frame_1280(frame)
    x0, y0, rw, rh = (round(v) for v in move_roi)
    hsv_roi = cv2.cvtColor(img[y0 : y0 + rh, x0 : x0 + rw], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv_roi, (100, 140, 180), (110, 255, 255))
    sx = wide_x_scale(fw, fh)
    if int(cv2.countNonZero(mask)) < round(2500 * sx):
        return None
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
    best_idx = max(range(1, n), key=lambda i: int(stats[i, cv2.CC_STAT_AREA]), default=0)
    if best_idx <= 0 or int(stats[best_idx, cv2.CC_STAT_AREA]) < round(1500 * sx):
        return None
    return (float(cents[best_idx][0] + x0), float(cents[best_idx][1] + y0))


def _is_map_card_open(frame: np.ndarray | None, items: list[Any]) -> bool:
    if _find_move_button(frame, items) is not None or find(items, "前往附近") is not None:
        return True
    fw, fh = frame_size(frame)
    card_roi = wide_roi(MAP_CARD_ROI, fw, fh, anchor="right")
    return sum(1 for it in items if in_roi(it, card_roi)) >= 2


def _card_matches_target(
    items: list[Any],
    target: str,
    frame: np.ndarray | None = None,
) -> tuple[bool, bool]:
    """检查地图右侧打开的地点详情弹窗是否匹配目标小游戏，返回 ``(精确匹配, 备选钓场匹配)``。"""
    if _find_move_button(frame, items) is None:
        return False, False
    fw, fh = frame_size(frame)
    card_roi = wide_roi(MAP_CARD_ROI, fw, fh, anchor="right")
    card_txt = _roi_text_compact(items, card_roi)
    if not card_txt:
        return False, False
    if target == "high_low":
        ok = any(k in card_txt for k in _HIGH_LOW_CARD_EXACT)
        return ok, ok
    if target == "arcade_lever":
        ok = any(k in card_txt for k in _ARCADE_LEVER_CARD)
        return ok, ok
    if target == "capsule_gacha":
        ok = any(k in card_txt for k in _CAPSULE_GACHA_CARD)
        return ok, ok
    if target == "claw_machine":
        ok = any(k in card_txt for k in _CLAW_MACHINE_CARD)
        return ok, ok
    is_fishing = any(k in card_txt for k in _FISHING_CARD_TYPE)
    if not is_fishing:
        return False, False
    is_lamy = any(k in card_txt for k in _FISHING_CARD_PLACE)
    return is_lamy, True


def _arcade_zone_from_card(items: list[Any], frame: np.ndarray | None = None) -> str | None:
    """根据电玩巨蛋城地图右侧详情卡识别当前所属区域（``'game'`` / ``'casino'`` / ``None``）。"""
    if frame is not None and not _is_map_card_open(frame, items):
        return None
    fw, fh = frame_size(frame)
    card_roi = wide_roi(MAP_CARD_ROI, fw, fh, anchor="right")
    card_txt = _roi_text_compact(items, card_roi)
    if not card_txt:
        return None
    if any(k in card_txt for k in _ARCADE_GAME_ZONE_CARDS):
        return "game"
    if any(k in card_txt for k in _ARCADE_CASINO_ZONE_CARDS):
        return "casino"
    return None


def _detect_top_arcade_minigame_pin(frame: np.ndarray | None) -> tuple[int, int] | None:
    """探测电玩巨蛋城游玩区域正上方固定位置的小游戏橙黄图钉（游戏区=终极向前冲，赌场区=扑克屋！）。"""
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    fw, fh = frame_size(frame)
    wide = is_wide_aspect(fw, fh)
    sx = wide_x_scale(fw, fh)
    img = _normalize_frame_1280(frame)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    top_roi = wide_roi(ARCADE_TOP_PIN_ROI, fw, fh, anchor="center")
    x0, y0, rw, rh = (round(v) for v in top_roi)
    if wide:
        x0 = max(0, x0 - 24)
        rw = min(1280 - x0, rw + 48)
    mask = cv2.inRange(hsv[y0 : y0 + rh, x0 : x0 + rw], (14, 85, 175), (30, 255, 255))
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
    cands: list[tuple[int, tuple[int, int]]] = []
    min_area = round(200 * sx)
    min_w = round(18 * sx)
    for k in range(1, n):
        area = int(stats[k, cv2.CC_STAT_AREA])
        cw, ch = int(stats[k, cv2.CC_STAT_WIDTH]), int(stats[k, cv2.CC_STAT_HEIGHT])
        cw_norm = cw / max(sx, 0.5)
        if min_area <= area <= 2600 and min_w <= cw <= 75 and 18 <= ch <= 75 and 0.6 <= cw_norm / max(1, ch) <= 1.6:
            cands.append((area, (round(cents[k][0]) + x0, round(cents[k][1]) + y0)))
    if not cands:
        return None
    min_y = min(pt[1] for _, pt in cands)
    top_cands = [(area, pt) for area, pt in cands if pt[1] <= min_y + 25]
    _, best_pt = max(top_cands, key=lambda item: (item[0], -abs(item[1][0] - 640)))
    return best_pt


def _detect_arcade_play_zone_visual(frame: np.ndarray | None) -> str | None:
    """依据电玩巨蛋城地图中央圆盘底色兜底区分游戏区（灰白冷色）与赌场区（红棕地毯）。"""
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    img = _normalize_frame_1280(frame)
    roi = img[190:580, 350:760]
    if float(roi.std()) < 15.0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    r_i = roi[:, :, 2].astype(np.int16)
    b_i = roi[:, :, 0].astype(np.int16)
    r_minus_b = float((r_i - b_i).mean())
    casino_red = (
        ((hsv[:, :, 0] <= 14) | (hsv[:, :, 0] >= 168))
        & (hsv[:, :, 1] >= 45)
        & (hsv[:, :, 1] <= 190)
        & (hsv[:, :, 2] >= 90)
        & (hsv[:, :, 2] <= 215)
    )
    casino_red_ratio = float(casino_red.mean())
    if casino_red_ratio >= 0.18 and r_minus_b >= 10.0:
        return "casino"
    cool_ring = (
        (hsv[:, :, 2] >= 120)
        & (hsv[:, :, 2] <= 215)
        & (b_i >= r_i)
    )
    if casino_red_ratio <= 0.02 and float(cool_ring.mean()) >= 0.02 and r_minus_b <= -12.0:
        return "game"
    return None


def _detect_arcade_play_zone(nav: GameNavigator) -> str | None:
    """在电玩巨蛋城「游玩区域」先识别当前地区（优先点顶部固定小游戏，次选圆盘底色）。"""
    zone = _arcade_zone_from_card(nav._items, nav._frame)
    if zone is not None:
        return zone
    sw, sh = _nav_screen_size(nav)
    card_close = wide_point(BTN_MAP_CARD_CLOSE, sw, sh, anchor="right")
    top_pin = _detect_top_arcade_minigame_pin(nav._frame)
    probe_pins: list[tuple[int, int]] = [top_pin] if top_pin is not None else []
    if is_wide_aspect(sw, sh) and not probe_pins:
        probe_pins = _map_fixed_pin_candidates(BTN_MAP_PIN_ARCADE_TOP, sw, sh)
    for pin_pt in probe_pins:
        nav.tap(pin_pt, "识别电玩区域·顶部小游戏")
        nav._sleep(0.85)
        _, items = nav.look()
        zone = _arcade_zone_from_card(items, nav._frame)
        if _is_map_card_open(nav._frame, items):
            nav.tap(card_close, "关闭顶部小游戏详情卡")
            nav._sleep(0.55)
            nav.look()
        if zone is not None:
            return zone
    return _detect_arcade_play_zone_visual(nav._frame)


def _fishhook_score(img: np.ndarray, cx: int, cy: int, cw: int) -> float:
    """计算 1280x720 蓝色图钉内部白色图标与「鱼钩」掩膜的余弦相似度。"""
    radius = max(12, round(cw * 16 / 58))
    x1, y1 = max(0, cx - radius), max(0, cy - radius)
    x2, y2 = min(img.shape[1], cx + radius), min(img.shape[0], cy + radius)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    gray = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    hi = float(np.percentile(gray, 96))
    lo = float(np.percentile(gray, 25))
    thr = lo + 0.65 * max(20.0, hi - lo)
    small = cv2.resize((gray > thr).astype(np.float32), (10, 10), interpolation=cv2.INTER_AREA)
    return float(np.dot(_FISHHOOK_ICON_MASK.ravel(), small.ravel()) / (_FISHHOOK_ICON_NORM * (float(np.linalg.norm(small)) + 1e-6)))


def _detect_map_pins(
    frame: np.ndarray | None,
    target: str,
    *,
    card_open: bool = False,
) -> list[tuple[int, int]]:
    """按 1280x720 地图坐标生成候选用图钉点位列表（HSV 视觉探测优先，未检出时回退标定/宽屏挖孔自适应坐标）。"""
    primary_map = {
        "high_low": BTN_MAP_PIN_HIGH_LOW,
        "arcade_lever": BTN_MAP_PIN_ARCADE_LEVER,
        "capsule_gacha": BTN_MAP_PIN_CAPSULE_GACHA,
        "claw_machine": BTN_MAP_PIN_CLAW_MACHINE,
        "fishing": BTN_MAP_PIN_LAMY_FISHING,
    }
    primary16 = primary_map.get(target, BTN_MAP_PIN_LAMY_FISHING)
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return [primary16]

    fw, fh = frame_size(frame)
    wide = is_wide_aspect(fw, fh)
    sx = wide_x_scale(fw, fh)
    fallback_pins = _map_fixed_pin_candidates(primary16, fw, fh)
    primary = fallback_pins[0]

    def _append_fallbacks(cands: list[tuple[int, int]], limit: int) -> list[tuple[int, int]]:
        for fb in fallback_pins:
            if all(math.dist(fb, ex) >= 18.0 for ex in cands):
                cands.append(fb)
        return cands[:limit]

    img = _normalize_frame_1280(frame)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    canvas_roi = wide_roi(MAP_CANVAS_ROI, fw, fh, anchor="center")
    x0, y0, rw, rh = (round(v) for v in canvas_roi)
    if wide:
        x0 = max(0, x0 - 24)
        rw = min(1280 - x0, rw + 48)
    roi_hsv = hsv[y0 : y0 + rh, x0 : x0 + rw]
    card_excl_x = wide_x(820.0, fw, fh, anchor="right")
    max_fixed_out = 4 if wide else 2

    candidates: list[tuple[int, int]] = []
    if target == "high_low":
        mask = cv2.inRange(roi_hsv, (14, 85, 175), (30, 255, 255))
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
        detected: list[tuple[int, int]] = []
        for k in range(1, n):
            area = int(stats[k, cv2.CC_STAT_AREA])
            cw, ch = int(stats[k, cv2.CC_STAT_WIDTH]), int(stats[k, cv2.CC_STAT_HEIGHT])
            cw_norm = cw / max(sx, 0.5)
            if round(200 * sx) <= area <= 2600 and round(18 * sx) <= cw <= 75 and 18 <= ch <= 75 and 0.6 <= cw_norm / max(1, ch) <= 1.6:
                pt = (round(cents[k][0]) + x0, round(cents[k][1]) + y0)
                if card_open and pt[0] >= card_excl_x and 110 <= pt[1] <= 600:
                    continue
                detected.append(pt)
        non_top = [pt for pt in detected if not (560 <= pt[0] <= 730 and pt[1] <= 175)]
        if non_top:
            detected = non_top
        # 强欲之牌位于固定右侧坐标附近，直接锁定最近点位避免逐个排查
        detected.sort(key=lambda pt: math.dist(pt, primary))
        if detected and math.dist(detected[0], primary) <= 95.0:
            return [detected[0]] if not wide else _append_fallbacks([detected[0]], max_fixed_out)
        if detected:
            candidates.append(detected[0])
        return _append_fallbacks(candidates, max_fixed_out)
    elif target in ("arcade_lever", "capsule_gacha", "claw_machine"):
        mask = cv2.inRange(roi_hsv, (92, 110, 180), (108, 255, 255))
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
        sized_pins: list[tuple[int, int, int, tuple[int, int]]] = []
        min_side = 25 if target == "claw_machine" else 30
        for k in range(1, n):
            area = int(stats[k, cv2.CC_STAT_AREA])
            cw, ch = int(stats[k, cv2.CC_STAT_WIDTH]), int(stats[k, cv2.CC_STAT_HEIGHT])
            cw_norm = cw / max(sx, 0.5)
            if round(350 * sx) <= area <= 3200 and round(min_side * sx) <= cw <= 75 and min_side <= ch <= 75 and 0.7 <= cw_norm / max(1, ch) <= 1.4:
                pt = (round(cents[k][0]) + x0, round(cents[k][1]) + y0)
                if card_open and pt[0] >= card_excl_x and 110 <= pt[1] <= 600:
                    continue
                sized_pins.append((area, cw, ch, pt))
        if target == "arcade_lever":
            sized_pins.sort(key=lambda item: math.dist(item[3], primary))
            if sized_pins and math.dist(sized_pins[0][3], primary) <= 85.0:
                return [sized_pins[0][3]] if not wide else _append_fallbacks([sized_pins[0][3]], max_fixed_out)
            if sized_pins:
                candidates.append(sized_pins[0][3])
            return _append_fallbacks(candidates, max_fixed_out)
        if target == "capsule_gacha":
            # 扭蛋明猩是大图标地标且位于固定位置，直接点击大图标不再遍历普通小蓝格
            large_area = round(1150 * sx)
            large_w = round(46 * sx)
            sized_pins.sort(
                key=lambda item: (
                    0 if (item[0] >= large_area and item[1] >= large_w and item[2] >= 46) else 1,
                    math.dist(item[3], primary),
                )
            )
            if sized_pins:
                top_area, top_w, top_h, top_pt = sized_pins[0]
                is_large = top_area >= large_area and top_w >= large_w and top_h >= 46
                if is_large and math.dist(top_pt, primary) <= 85.0:
                    return [top_pt] if not wide else _append_fallbacks([top_pt], max_fixed_out)
                candidates.append(top_pt)
            return _append_fallbacks(candidates, max_fixed_out)
        sized_pins.sort(key=lambda item: math.dist(item[3], primary))
        if sized_pins and math.dist(sized_pins[0][3], primary) <= 70.0:
            return [sized_pins[0][3]] if not wide else _append_fallbacks([sized_pins[0][3]], max_fixed_out)
        candidates = _append_fallbacks([], max_fixed_out)
        if sized_pins and math.dist(sized_pins[0][3], primary) <= 140.0:
            if all(math.dist(sized_pins[0][3], ex) >= 24.0 for ex in candidates):
                candidates.append(sized_pins[0][3])
        return candidates[:max_fixed_out]
    else:
        mask = cv2.inRange(roi_hsv, (92, 110, 180), (108, 255, 255))
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
        scored: list[tuple[float, tuple[int, int]]] = []
        for k in range(1, n):
            area = int(stats[k, cv2.CC_STAT_AREA])
            cw, ch = int(stats[k, cv2.CC_STAT_WIDTH]), int(stats[k, cv2.CC_STAT_HEIGHT])
            cw_norm = cw / max(sx, 0.5)
            if round(350 * sx) <= area <= 3000 and round(30 * sx) <= cw <= 75 and 30 <= ch <= 75 and 0.7 <= cw_norm / max(1, ch) <= 1.4:
                pt = (round(cents[k][0]) + x0, round(cents[k][1]) + y0)
                if card_open and pt[0] >= card_excl_x and 110 <= pt[1] <= 600:
                    continue
                scored.append((_fishhook_score(img, pt[0], pt[1], cw), pt))
        # 优先尝试鱼钩特征分 >= 0.72 的真实钓场图钉（靠左的雪堡优先于右侧 Kobo/南侧点位）；
        # 若玩家当前已站在雪堡旁导致玩家指针遮挡鱼钩图标，则在真实鱼钩之后优先尝试 (443, 401) 附近点位。
        alt_lamy = _map_fixed_pin_candidates((443, 401), fw, fh)[0]
        scored.sort(
            key=lambda item: (
                0 if item[0] >= 0.72 else 1,
                item[1][0] if item[0] >= 0.72 else round(math.dist(item[1], alt_lamy)),
            )
        )
        detected = [pt for _, pt in scored]

    for pt in detected:
        if all(math.dist(pt, ex) >= 24.0 for ex in candidates):
            candidates.append(pt)
    if not candidates or (len(candidates) == 1 and target == "high_low" and math.dist(candidates[0], primary) >= 24.0):
        for fb in fallback_pins:
            if all(math.dist(fb, ex) >= 24.0 for ex in candidates):
                candidates.append(fb)
    elif not detected:
        candidates.append(primary)
    return candidates or [primary]


def _is_high_low_backdrop(frame: np.ndarray) -> bool:
    """检查画面左侧边缘是否呈现 High & Low 专属暗紫色丝绒牌桌底色，避免钓获结算页误判。"""
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return False
    img = _normalize_frame_1280(frame)
    hsv = cv2.cvtColor(img[250:500, 0:60], cv2.COLOR_BGR2HSV)
    med = np.median(hsv.reshape(-1, 3), axis=0)
    return bool(118 <= med[0] <= 158 and med[1] >= 75 and 18 <= med[2] <= 105)


def _is_in_high_low(frame: np.ndarray, items: list[Any], auto_bot: Any) -> bool:
    screen = classify(items) if items else Screen.UNKNOWN
    if screen is not Screen.UNKNOWN:
        return False
    all_txt = " ".join(_compact(it.text).lower() for it in items) if items else ""
    if any(bad in all_txt for bad in (*_FISHING_READY_TOKENS, "尺寸", "刷新纪录", "更换鱼饵", "钓到的鱼", "活动", "演出", "扭蛋", "任务", "成就")):
        return False
    if items:
        if find(items, "HIGH") is not None and find(items, "LOW") is not None:
            return True
        if any(tok in all_txt for tok in ("high&low", "highlow", "highelow", "押注并开始", "请选择要留下的卡片", "两对以上可获得加倍")):
            return True
    if not _is_high_low_backdrop(frame):
        return False
    ref_w = int(getattr(auto_bot, "REFERENCE_WIDTH", 1920))
    ref_h = int(getattr(auto_bot, "REFERENCE_HEIGHT", 1080))
    fh, fw = frame.shape[:2]
    norm = frame if (fw, fh) == (ref_w, ref_h) else cv2.resize(frame, (ref_w, ref_h), interpolation=cv2.INTER_CUBIC)
    try:
        return auto_bot.detect_game_state(norm) != "UNKNOWN"
    except Exception:
        return False


def _is_in_fishing(
    frame: np.ndarray,
    items: list[Any],
    bot_vision: Any,
    *,
    language: str = "auto",
    just_entered: bool = False,
) -> bool:
    screen = classify(items) if items else Screen.UNKNOWN
    if screen is not Screen.UNKNOWN:
        return False
    if loading(items):
        return False
    # 3D 乐园 PC 端右下角若仍显示 Alt/Space 操作提示，说明人还在 3D 乐园里，绝未进入钓鱼小游戏
    if find(items, "Alt", (1040, 580, 240, 140)) is not None or find(items, "Space", (1000, 540, 240, 170)) is not None:
        return False
    txt = "".join(_compact(it.text).lower() for it in items) if items else ""
    if any(
        bad in txt
        for bad in (
            "highelow",
            "high&low",
            "highlow",
            "押注并开始",
            "请选择要留下的卡片",
            "获得代币",
            "抽取记录",
            "扭蛋详情",
            "活动",
            "演出",
            "扭蛋",
            "任务",
            "成就",
            "菜单",
        )
    ):
        return False
    try:
        d = bot_vision.analyze(frame, language)
    except Exception:
        return False
    if d.track_present or d.tap or d.catch_result:
        return True
    if d.scene in ("reel", "tap", "result_continue", "reward_continue"):
        return True
    # 传送白屏或雪堡亮白雪景容易被上游 bot_vision 误判为 item_detail（纸张浅色面积 > 0.65），
    # 因此 reward / encyclopedia / item_detail 必须同时看到钓鱼文字或确已从乐园交互进入且有页面内容
    if d.scene in ("reward", "encyclopedia", "item_detail"):
        if any(k in txt for k in _FISHING_READY_TOKENS):
            return True
        if just_entered and items and not home_icon(items) and not any(k in txt for k in ("地图", "播报", "map")):
            return True
        return False
    if d.scene == "action" and not home_icon(items):
        if any(k in txt for k in _FISHING_READY_TOKENS):
            return True
        if just_entered and items and not any(k in txt for k in ("地图", "播报", "map")):
            return True
    return False


def _tap_map_move(nav: GameNavigator, items: list[Any]) -> None:
    sw, sh = _nav_screen_size(nav)
    move_pt = _find_move_button(nav._frame, items) or wide_point(BTN_MAP_MOVE, sw, sh, anchor="right")
    nav.tap(move_pt, "地图·移动")
    nav._sleep(0.8)


def _estimate_map_pan_shift(before_frame: np.ndarray | None, after_frame: np.ndarray | None) -> tuple[int, int]:
    """根据开闭详情卡前后的地图区域模板匹配，估算地图背景平移量 ``(dx, dy)``。"""
    if (
        not isinstance(before_frame, np.ndarray)
        or not isinstance(after_frame, np.ndarray)
        or before_frame.size == 0
        or after_frame.size == 0
    ):
        return (0, 0)
    b = _normalize_frame_1280(before_frame)
    a = _normalize_frame_1280(after_frame)
    patch = b[180:400, 300:620]
    if float(np.std(patch)) < 5.0:
        return (0, 0)
    search = a[100:620, 145:1185]
    res = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
    _, maxv, _, maxl = cv2.minMaxLoc(res)
    if maxv < 0.75:
        return (0, 0)
    return (int(maxl[0] + 145 - 300), int(maxl[1] + 100 - 180))


def _shift_pin(pt: tuple[int, int], dx: int, dy: int) -> tuple[int, int]:
    return (pt[0] + dx, pt[1] + dy)


def _pin_in_canvas(pt: tuple[int, int], frame: np.ndarray | None = None) -> bool:
    fw, fh = frame_size(frame)
    x0, y0, rw, rh = (round(v) for v in wide_roi(MAP_CANVAS_ROI, fw, fh, anchor="center"))
    if is_wide_aspect(fw, fh):
        x0 = max(0, x0 - 24)
        rw = min(1280 - x0, rw + 48)
    return x0 <= pt[0] <= x0 + rw and y0 <= pt[1] <= y0 + rh


def _zoom_map_overview(nav: GameNavigator) -> None:
    """将地图右下角缩放滑条拉至最左端，避免跨区前残留缩放/偏移把点位挤出视野。"""
    sw, sh = _nav_screen_size(nav)
    nav.tap(_map_zoom_min_btn(sw, sh), "缩放地图总览")
    nav._sleep(0.65)
    grab_fn = getattr(nav.source, "grab", None)
    if callable(grab_fn):
        try:
            frame, _ = grab_fn()
            if isinstance(frame, np.ndarray) and frame.size > 0:
                nav._frame = frame
        except Exception:
            pass


def _try_visible_map_pins(nav: GameNavigator, target: str) -> tuple[bool, tuple[int, int] | None]:
    """逐个点击当前地图视野内的候选图钉（自动补偿开卡造成的平移）；找到精确目标并点击移动时返回 ``(True, None)``。"""
    sw, sh = _nav_screen_size(nav)
    wide = is_wide_aspect(sw, sh)
    card_close = wide_point(BTN_MAP_CARD_CLOSE, sw, sh, anchor="right")
    fallback_pin: tuple[int, int] | None = None
    card_open = _is_map_card_open(nav._frame, nav._items)
    remaining = list(_detect_map_pins(nav._frame, target, card_open=card_open))
    tries = 0
    max_tries = (4 if wide else 2) if target in _FIXED_ARCADE_TARGETS else 6
    while remaining and tries < max_tries:
        if nav.stop.is_set():
            return True, None
        pt = remaining.pop(0)
        if tries > 0 and not _pin_in_canvas(pt, nav._frame):
            continue
        tries += 1
        before_frame = (
            nav._frame.copy()
            if isinstance(nav._frame, np.ndarray) and nav._frame.size > 0
            else None
        )
        nav.tap(pt, f"选中地图点位#{tries}")
        nav._sleep(0.85)
        _, items = nav.look()
        exact, fallback = _card_matches_target(items, target, nav._frame)
        if exact:
            _tap_map_move(nav, items)
            return True, None
        if fallback and fallback_pin is None:
            fallback_pin = pt
        if _is_map_card_open(nav._frame, items):
            nav.tap(card_close, "关闭非目标点位卡")
            nav._sleep(0.55)
            _, _ = nav.look()
            dx, dy = _estimate_map_pan_shift(before_frame, nav._frame)
            if dx or dy:
                remaining = [_shift_pin(p, dx, dy) for p in remaining]
                if fallback_pin is not None:
                    fallback_pin = _shift_pin(fallback_pin, dx, dy)
        card_open = _is_map_card_open(nav._frame, nav._items)
    return False, fallback_pin


def _navigate_via_map(nav: GameNavigator, target: str, *, allow_zone_switch: bool = True) -> None:
    """打开公园 MAP，切到目标区域/楼层，选择目标点位并点击「移动」；电玩巨蛋城游玩区域不匹配时自动经「切换操纵杆」切换。"""
    sw, sh = _nav_screen_size(nav)
    is_arcade = target in _FIXED_ARCADE_TARGETS
    title_kw = _MAP_ARCADE_KEYWORDS if is_arcade else _MAP_BAY_KEYWORDS
    area_tab = _map_area_tab_btn(is_arcade, sw, sh)
    area_name = "电玩巨蛋城" if is_arcade else "汽水泡泡海湾"
    card_close = wide_point(BTN_MAP_CARD_CLOSE, sw, sh, anchor="right")
    floor_roi = _map_floor_roi(sw, sh)

    screen, items = nav.look()
    if screen is not Screen.MAP:
        looks_in_game = getattr(nav, "_looks_like_in_game", None)
        if not (screen in IN_GAME_SCREENS or (callable(looks_in_game) and looks_in_game(screen, items))):
            screen = nav.ensure_in_game(timeout_s=120.0)
        if screen is not Screen.HOME:
            nav.go_home(timeout_s=60.0)
            screen, items = nav.look()
        opened = screen is Screen.MAP
        for _ in range(10):
            if opened:
                break
            if nav._dismiss(screen, items) or (
                screen is Screen.UNKNOWN and nav._leave_unknown_screen(screen, items)
            ):
                nav._sleep(0.8)
                screen, items = nav.look()
                if screen is Screen.MAP:
                    opened = True
                continue
            if any(in_roi(it, (280, 550, 740, 145)) for it in items) and not has_confirm(items):
                nav.tap(BTN_PARK_DIALOG, "推进乐园对话")
                nav._sleep(0.6)
            sw, sh = _nav_screen_size(nav)
            nav.tap(_map_home_btn(sw, sh), "打开地图(MAP)")
            nav._sleep(1.0)
            screen, items = nav.look()
            if screen is Screen.MAP:
                opened = True
                break
        if not opened:
            raise SetupError("未能打开乐园地图（MAP），请手动前往后重试")

    sw, sh = _nav_screen_size(nav)
    area_tab = _map_area_tab_btn(is_arcade, sw, sh)
    card_close = wide_point(BTN_MAP_CARD_CLOSE, sw, sh, anchor="right")
    floor_roi = _map_floor_roi(sw, sh)

    exact, _ = _card_matches_target(items, target, nav._frame)
    if exact:
        _tap_map_move(nav, items)
        return

    if _is_map_card_open(nav._frame, items):
        nav.tap(card_close, "关闭当前地图详情卡")
        nav._sleep(0.55)
        _, items = nav.look()

    # 1. 切换到目标地图大区（电玩巨蛋城 / 汽水泡泡海湾）
    for _ in range(3):
        title_txt = _roi_text_compact(items, MAP_TITLE_ROI)
        if any(k in title_txt for k in title_kw):
            break
        nav.tap(area_tab, f"切换地图区域·{area_name}")
        nav._sleep(1.1)
        _, items = nav.look()

    # 2. 电玩巨蛋城需确保处于对应分页（「大厅」→ 切换操纵杆；「游玩区域」→ 猜高低 / 扭蛋明猩）
    if target == "arcade_lever":
        lobby_tab = find(items, "大厅", floor_roi)
        nav.tap(center(lobby_tab) if lobby_tab is not None else _map_floor_btn(True, sw, sh), "切换大厅")
        nav._sleep(0.8)
        _, items = nav.look()
    elif target in ("high_low", "capsule_gacha", "claw_machine"):
        play_tab = find(items, "游玩区域", floor_roi)
        nav.tap(center(play_tab) if play_tab is not None else _map_floor_btn(False, sw, sh), "切换游玩区域")
        nav._sleep(0.8)
        _, items = nav.look()

    # 3. 拉远地图至全域总览，电玩巨蛋城先通过顶部固定小游戏识别地区，不匹配时直接切换区域再找点位
    _zoom_map_overview(nav)
    detected_zone: str | None = None
    if allow_zone_switch and target in ("high_low", "capsule_gacha", "claw_machine"):
        want_zone_code = "casino" if target == "high_low" else "game"
        want_zone = "赌场区域" if want_zone_code == "casino" else "游戏区域"
        detected_zone = _detect_arcade_play_zone(nav)
        if detected_zone is not None and detected_zone != want_zone_code:
            cur_zone = "赌场区域" if detected_zone == "casino" else "游戏区域"
            logger.info("电玩巨蛋城当前识别为%s（目标为%s），先前往大厅通过「切换操纵杆」切换游玩区域...", cur_zone, want_zone)
            if toggle_arcade_play_area(nav, target_zone=want_zone_code):
                if nav.stop.is_set():
                    return
                _navigate_via_map(nav, target, allow_zone_switch=False)
                return

    moved, fallback_pin = _try_visible_map_pins(nav, target)
    if moved or nav.stop.is_set():
        return

    # 3.5 若事前未能识别出当前游玩区域，未找到目标点位时仍兜底经大厅「切换操纵杆」自动切换后重试
    if allow_zone_switch and target in ("high_low", "capsule_gacha", "claw_machine") and detected_zone is None:
        want_zone_code = "casino" if target == "high_low" else "game"
        want_zone = "赌场区域" if target == "high_low" else "游戏区域"
        logger.info("电玩巨蛋城当前未处于%s，先前往大厅通过「切换操纵杆」切换游玩区域...", want_zone)
        if toggle_arcade_play_area(nav, target_zone=want_zone_code):
            if nav.stop.is_set():
                return
            _navigate_via_map(nav, target, allow_zone_switch=False)
            return

    # 4. 若仍未找到精确雪堡点位（如视野过近），南滑地图后再检索一轮
    panned_south = False
    if target == "fishing":
        nav.swipe((640, 520), (640, 180), duration_s=0.45)
        panned_south = True
        nav._sleep(0.85)
        _, _ = nav.look()
        moved, fallback_south = _try_visible_map_pins(nav, target)
        if moved or nav.stop.is_set():
            return
        if fallback_south is not None:
            nav.tap(fallback_south, "选中备选钓场点位")
            nav._sleep(0.85)
            _, items = nav.look()
            if _card_matches_target(items, target, nav._frame)[1]:
                _tap_map_move(nav, items)
                return

    if fallback_pin is not None:
        if panned_south:
            nav.swipe((640, 180), (640, 520), duration_s=0.45)
            nav._sleep(0.85)
            _, _ = nav.look()
        nav.tap(fallback_pin, "选中备选钓场点位")
        nav._sleep(0.85)
        _, items = nav.look()
        if _card_matches_target(items, target, nav._frame)[1]:
            _tap_map_move(nav, items)
            return

    target_labels = {
        "high_low": "强欲之牌（猜高低）",
        "arcade_lever": "切换操纵杆（更改游玩区域）",
        "capsule_gacha": "扭蛋明猩（道具扭蛋）",
        "claw_machine": "夹萝卜机（扭蛋备选传送点）",
        "fishing": "菈米的冰天雪堡（钓场）",
    }
    target_label = target_labels.get(target, target)
    raise SetupError(f"在「{area_name}」地图上未找到「{target_label}」点位与「移动」按钮")


def _find_park_pill(
    items: list[Any],
    keywords: tuple[str, ...],
    frame: np.ndarray | None = None,
) -> Any | None:
    """在 3D 乐园右侧交互气泡区查找优先级最高的目标交互按钮（排除 HUD 与播报，兼容 16:9 与宽屏右锚）。"""
    fw, fh = frame_size(frame)
    interact_roi = _map_park_interact_roi(fw, fh)
    best_pill = None
    best_pri = 999
    for it in items:
        if not in_roi(it, interact_roi):
            continue
        txt = _compact(it.text).lower()
        max_len = 18 if txt.isascii() else 10
        if not txt or len(txt) > max_len or any(
            bad in txt for bad in ("播报", "菜单", "活动", "演出", "任务", "成就", "持有", "地图", "公告", "设置")
        ):
            continue
        for pri, kw in enumerate(keywords):
            if kw in txt and pri < best_pri:
                best_pill = it
                best_pri = pri
                break
    return best_pill


def _wait_park_home(nav: GameNavigator, timeout_s: float = 26.0) -> tuple[Screen, list[Any]]:
    """地图传送后等待稳定回到 3D 乐园主界面（需连续 2 帧 HOME 确认，避免刚关闭地图尚未进入过场黑屏时的 1 帧闪烁误判）。"""
    deadline = time.monotonic() + timeout_s
    screen, items = Screen.UNKNOWN, []
    stable_home = 0
    while time.monotonic() < deadline and not nav.stop.is_set():
        screen, items = nav.look(still_ok=True)
        if screen is Screen.HOME:
            stable_home += 1
            if stable_home >= 2:
                return screen, items
            nav._sleep(0.75)
            continue
        stable_home = 0
        nav._sleep(0.7)
    return screen, items


def toggle_arcade_play_area(
    nav: GameNavigator,
    *,
    target_zone: str = "toggle",
    timeout_s: float = 45.0,
    skip_navigate: bool = False,
    out_info: dict[str, Any] | None = None,
) -> bool:
    """前往电玩巨蛋城「大厅 → 切换操纵杆」拉动操纵杆切换游玩区域。

    ``target_zone`` 可选：
    - ``"casino"``：确保切换为赌场区（若当前已是赌场区则点「不进行更改」直接返回 True）；
    - ``"game"``：确保切换为游戏区（若当前已是游戏区则点「不进行更改」直接返回 True）；
    - ``"toggle"``：无条件切换到另一个区域。
    当 ``skip_navigate=True`` 时，跳过地图传送直接原地操作眼前的「切换操纵杆」。
    """
    if not skip_navigate:
        _navigate_via_map(nav, "arcade_lever", allow_zone_switch=False)
        if nav.stop.is_set():
            return False
        _wait_park_home(nav, timeout_s=26.0)
    deadline = time.monotonic() + timeout_s
    opened_menu = False
    menu_wait_polls = 0
    home_idle_polls = 0
    diag_saved = False
    confirmed_switch = False
    saw_cutscene = False
    walk_steps = 0
    calm = 0
    while time.monotonic() < deadline and not nav.stop.is_set():
        screen, items = nav.look(still_ok=True)
        if confirmed_switch and screen is Screen.SKIPPABLE:
            saw_cutscene = True
        if nav._dismiss(screen, items):
            calm = 0
            continue
        full_txt = "".join(_compact(it.text) for it in items).lower()
        if any(bad in full_txt for bad in _CAPSULE_DANGER_WORDS):
            logger.warning("切换操纵杆：检测到付费/钻石提示，安全取消")
            cancel = find(items, "取消") or find(items, "关闭")
            nav.tap(center(cancel) if cancel is not None else BTN_TOP_CLOSE, "取消切换操纵杆")
            nav._sleep(0.8)
            return False

        # 实机点击「切换操纵杆」后会弹出两个右侧气泡：「切换为赌场区 / 切换为游戏区」与「不进行更改」
        nav_frame = getattr(nav, "_frame", None)
        casino_pill = _find_park_pill(items, _LEVER_CASINO_CHOICE, nav_frame)
        game_pill = _find_park_pill(items, _LEVER_GAME_CHOICE, nav_frame)
        cancel_pill = _find_park_pill(items, _LEVER_CANCEL_CHOICE, nav_frame)
        if casino_pill is not None or game_pill is not None:
            want_pill = None
            already_ok = False
            if target_zone == "casino":
                if casino_pill is not None:
                    want_pill = casino_pill
                elif game_pill is not None:
                    already_ok = True
            elif target_zone == "game":
                if game_pill is not None:
                    want_pill = game_pill
                elif casino_pill is not None:
                    already_ok = True
            else:
                want_pill = casino_pill or game_pill

            if already_ok:
                logger.info("电玩巨蛋城：当前已处于目标区域（%s），无需重复切换", target_zone)
                if out_info is not None:
                    out_info["already_ok"] = True
                    out_info["switched"] = False
                if cancel_pill is not None:
                    nav.tap(_park_pill_tap_point(cancel_pill, nav_frame), "切换操纵杆·不进行更改")
                    nav._sleep(0.8)
                return True

            if want_pill is not None:
                nav.tap(_park_pill_tap_point(want_pill, nav_frame), f"切换操纵杆·{want_pill.text.strip()}")
                confirmed_switch = True
                calm = 0
                nav._sleep(1.5)
                continue

        # 兜底兼容弹窗确认或 3D 对话
        if has_confirm(items) or screen in (Screen.POPUP, Screen.OK_POPUP):
            for kw in _LEVER_CONFIRM_BUTTONS:
                btn = find(items, kw)
                if btn is not None and center(btn)[1] >= 360:
                    nav.tap(center(btn), f"切换操纵杆·确认({btn.text.strip()})")
                    confirmed_switch = True
                    calm = 0
                    nav._sleep(1.2)
                    break
            else:
                nav._sleep(0.6)
            continue

        dlg_items = [it for it in items if in_roi(it, (280, 550, 740, 145))]
        if dlg_items and not has_confirm(items):
            nav.tap(BTN_PARK_DIALOG, "切换操纵杆·推进对话")
            calm = 0
            nav._sleep(0.8)
            continue

        if screen is Screen.HOME:
            if confirmed_switch:
                # 实机切换游玩区域会播放约 10~13 秒过场动画（期间为 Screen.UNKNOWN），动画结束回到主界面即切换完成
                calm += 1
                if (saw_cutscene and calm >= 1) or calm >= 4:
                    logger.info("电玩巨蛋城：已完成「切换操纵杆」游玩区域切换（目标=%s）", target_zone)
                    if out_info is not None:
                        out_info["already_ok"] = False
                        out_info["switched"] = True
                    return True
                nav._sleep(1.0)
                continue
            pill = _find_park_pill(items, _ARCADE_LEVER_PILLS, nav_frame)
            if pill is not None:
                home_idle_polls = 0
                if not opened_menu:
                    nav.tap(_park_pill_tap_point(pill, nav_frame), f"乐园·{pill.text.strip()}")
                    opened_menu = True
                    menu_wait_polls = 0
                    calm = 0
                    nav._sleep(1.1)
                    continue
                # 点击气泡后未立即弹出「切换为赌场区/游戏区」选项时，优先原地再等或重试点气泡，绝不盲目走动
                menu_wait_polls += 1
                if menu_wait_polls < 2:
                    nav._sleep(0.6)
                    continue
                nav.tap(_park_pill_tap_point(pill, nav_frame), f"乐园·{pill.text.strip()}")
                menu_wait_polls = 0
                calm = 0
                nav._sleep(1.1)
                continue
            if opened_menu:
                # 刚点完气泡且选项气泡可能仍在淡入：先静等复检再恢复找气泡，不直接走动
                menu_wait_polls += 1
                if menu_wait_polls < 2:
                    nav._sleep(0.75)
                    continue
                opened_menu = False
                menu_wait_polls = 0
                home_idle_polls = 0
                nav._sleep(0.75)
                continue
            # 传送落地到达 HOME 后，先原地静等至少 3 轮（约 2.5~3 秒）让 3D 场景与交互气泡完整刷出，期间不走动
            home_idle_polls += 1
            if home_idle_polls < 3:
                nav._sleep(0.9)
                continue
            if not diag_saved:
                diag_saved = True
                interact_roi = _map_park_interact_roi(*_nav_screen_size(nav, nav_frame))
                right_texts = [it.text.strip() for it in items if in_roi(it, interact_roi) and it.text.strip()]
                save_fn = getattr(nav, "save_debug", None)
                dbg_path = save_fn("arcade_lever_no_pill") if callable(save_fn) else None
                logger.warning(
                    "切换操纵杆：原地静等 %d 轮仍未见交互气泡（右侧OCR=%s，诊断图=%s）",
                    home_idle_polls,
                    right_texts or "无",
                    dbg_path or "无",
                )
            if walk_steps < 2:
                nav._walk_step(0, -45, 0.22)
                walk_steps += 1
                home_idle_polls = 0
                nav._sleep(0.85)
                continue
        else:
            if confirmed_switch:
                saw_cutscene = True
            calm = 0
        nav._sleep(0.85)

    if confirmed_switch:
        logger.info("电玩巨蛋城：已触发「切换操纵杆」，返回主界面")
        if out_info is not None:
            out_info["already_ok"] = False
            out_info["switched"] = True
        nav.go_home(timeout_s=20.0)
        return True
    logger.warning("电玩巨蛋城：未能在限时内触发「切换操纵杆」")
    return False


def run_arcade_capsule_gacha(
    nav: GameNavigator,
    *,
    max_draws: int = 3,
    restore_casino: bool = True,
    timeout_s: float = 125.0,
) -> tuple[int, bool]:
    """前往电玩巨蛋城「游戏区域 → 扭蛋明猩（道具扭蛋）」，使用游戏币完成每日最多 3 次抽奖，抽完后自动调回赌场区域。

    返回 ``(实际完成抽奖次数, 今日次数是否已耗尽)``；严格禁止任何红/蓝钻石消耗。
    """
    logger.info("扭蛋明猩：正在通过地图前往电玩巨蛋城游戏区域...")
    date_relogins = 0
    for _ in range(3):
        try:
            _navigate_via_map(nav, "capsule_gacha", allow_zone_switch=True)
            break
        except DateChangeRelogin:
            if nav.stop.is_set() or date_relogins >= 2:
                raise
            date_relogins += 1
            logger.info("扭蛋明猩：前往途中遇到跨日重登，重新前往电玩巨蛋城游戏区域（%d/2）...", date_relogins)
    if nav.stop.is_set():
        return 0, False

    draws = 0
    exhausted = False
    entered_game_area = True
    try:
        from .nav.park_mover import CapsuleNavController

        _wait_park_home(nav, timeout_s=26.0)
        logger.info("扭蛋明猩：已抵达扭蛋机附近，正在靠近寻找「旋转操纵杆」...")
        deadline = time.monotonic() + timeout_s
        capsule_nav = CapsuleNavController()
        capsule_nav.reset_for_gacha(getattr(nav, "_frame", None))
        walk_steps = 0
        tried_left_backup = False
        tried_claw_backup = False
        pending_draw = False
        pending_since = 0.0
        interacted = False
        interacted_at = 0.0
        interacted_home_streak = 0
        idle_home = 0

        def _reteleport_for_next_draw(*, allow_zone_switch: bool = False) -> None:
            nonlocal walk_steps, interacted, interacted_at, interacted_home_streak
            nonlocal tried_left_backup, tried_claw_backup, pending_draw, idle_home, deadline
            logger.info("扭蛋明猩：准备第 %d/%d 次抽奖，重新传送至扭蛋明猩重置位置...", draws + 1, max_draws)
            _navigate_via_map(nav, "capsule_gacha", allow_zone_switch=allow_zone_switch)
            if nav.stop.is_set():
                return
            _wait_park_home(nav, timeout_s=26.0)
            capsule_nav.reset_for_gacha(getattr(nav, "_frame", None))
            walk_steps = capsule_nav.total_walk_steps
            interacted = False
            interacted_at = 0.0
            interacted_home_streak = 0
            pending_draw = False
            tried_left_backup = False
            tried_claw_backup = False
            idle_home = 0
            deadline = max(deadline, time.monotonic() + 90.0)

        while time.monotonic() < deadline and not nav.stop.is_set() and draws < max_draws:
            try:
                screen, items = nav.look(still_ok=True)
            except DateChangeRelogin:
                if nav.stop.is_set() or date_relogins >= 2:
                    raise
                date_relogins += 1
                logger.info(
                    "扭蛋明猩：检测到跨日重登，重新前往游戏区域扭蛋明猩继续剩余抽奖（第 %d/2 次，已完成 %d/%d 次）...",
                    date_relogins,
                    draws,
                    max_draws,
                )
                _reteleport_for_next_draw(allow_zone_switch=True)
                continue
            full_txt = "".join(_compact(it.text) for it in items).lower()

            # 绝对钻石安全护栏：出现任何红/蓝钻石、付费、购买字样立即取消退出
            if any(bad in full_txt for bad in _CAPSULE_DANGER_WORDS):
                logger.warning("扭蛋明猩：检测到钻石/付费提示（绝不消耗钻石），立即取消并退出")
                cancel = find(items, "取消") or find(items, "关闭")
                nav.tap(center(cancel) if cancel is not None else BTN_TOP_CLOSE, "扭蛋明猩·安全取消")
                nav._sleep(0.8)
                break

            # 奖励结算弹窗 / 跳过动画：确认完成一次抽奖（兼容 PC 端奖励框被识为无取消键的 Screen.POPUP/OK_POPUP）
            is_pending_reward_popup = (
                pending_draw
                and screen in (Screen.POPUP, Screen.OK_POPUP)
                and find(items, "取消") is None
                and find(items, "算了") is None
                and not any(k in full_txt for k in ("电玩巨蛋城代币", "进行抽选", "抽选"))
                and not any(tok in full_txt for tok in _CAPSULE_LIMIT_TOKENS)
                and not any(tok in full_txt for tok in _CAPSULE_INSUFFICIENT_TOKENS)
                and (find(items, "关闭") is not None or find(items, "OK") is not None)
            )
            if (
                screen is Screen.REWARD
                or is_pending_reward_popup
                or (
                    not has_confirm(items)
                    and any(find(items, t) is not None for t in ("获得奖励", "获取奖励", "GET!"))
                )
            ):
                completed_draw = False
                if pending_draw:
                    draws += 1
                    pending_draw = False
                    completed_draw = True
                    logger.info("扭蛋明猩：已完成第 %d/%d 次游戏币抽奖", draws, max_draws)
                if not nav._dismiss(screen, items):
                    closer = find(items, "关闭") or find(items, "OK")
                    nav.tap(center(closer) if closer is not None else (640, 650), "扭蛋明猩·关闭奖励")
                nav._sleep(0.9)
                interacted_home_streak = 0
                idle_home = 0
                if completed_draw and draws < max_draws:
                    interacted_at = time.monotonic()
                    deadline = max(deadline, time.monotonic() + 60.0)
                continue

            if screen is Screen.SKIPPABLE or find(items, "跳过") is not None or find(items, "点击继续") is not None:
                if not nav._dismiss(screen, items):
                    nav.tap((640, 620), "扭蛋明猩·跳过演出")
                nav._sleep(0.8)
                idle_home = 0
                continue

            # 今日 3 次已用完或游戏币不足检测（实机为「您今天无法再抽卡了。」+ 右下角 OK；防止 3D 乐园 NPC 气泡误触发）
            if interacted or (screen is not Screen.HOME and (find(items, "OK") or find(items, "关闭") or find(items, "取消")) is not None):
                if any(tok in full_txt for tok in _CAPSULE_LIMIT_TOKENS):
                    logger.info("扭蛋明猩：今日游戏币抽奖次数已用完（本次已完成 %d 次）", draws)
                    exhausted = True
                    closer = find(items, "OK") or find(items, "关闭") or find(items, "取消")
                    if closer is not None:
                        nav.tap(center(closer), "扭蛋明猩·关闭上限提示")
                    elif any(in_roi(it, (280, 550, 740, 145)) for it in items):
                        nav.tap(BTN_PARK_DIALOG, "扭蛋明猩·关闭上限对话")
                    nav._sleep(0.8)
                    break
                if any(tok in full_txt for tok in _CAPSULE_INSUFFICIENT_TOKENS):
                    logger.info("扭蛋明猩：游戏币不足，停止继续抽奖（本次已完成 %d 次）", draws)
                    closer = find(items, "OK") or find(items, "关闭") or find(items, "取消")
                    if closer is not None:
                        nav.tap(center(closer), "扭蛋明猩·关闭余额不足提示")
                    elif any(in_roi(it, (280, 550, 740, 145)) for it in items):
                        nav.tap(BTN_PARK_DIALOG, "扭蛋明猩·关闭余额不足对话")
                    nav._sleep(0.8)
                    break

            # 消耗电玩巨蛋城代币抽选二次确认弹窗（「是否消耗300个电玩巨蛋城代币进行抽选？ / × 算了 / ✓ OK」）
            is_token_draw_confirm = (
                any(k in full_txt for k in ("电玩巨蛋城代币", "进行抽选", "抽选"))
                and (
                    find(items, "OK", (600, 470, 320, 140)) is not None
                    or find(items, "算了", (380, 470, 300, 140)) is not None
                )
            )
            if is_token_draw_confirm:
                ok_btn = (
                    find(items, "OK", (600, 470, 320, 140))
                    or find(items, "确定", (600, 470, 320, 140))
                    or find(items, "决定", (600, 470, 320, 140))
                )
                nav.tap(center(ok_btn) if ok_btn is not None else (755, 540), "扭蛋明猩·确认消耗代币抽选")
                pending_draw = True
                pending_since = time.monotonic()
                interacted = True
                interacted_home_streak = 0
                idle_home = 0
                nav._sleep(1.2)
                continue

            # 3D 字幕对话框（仅在已交互「旋转操纵杆」后推进，避免在走近途中被 NPC 头顶气泡误吸）
            dlg_items = [it for it in items if in_roi(it, (280, 550, 740, 145))]
            has_cancel_ok_modal = (
                find(items, "算了", (380, 470, 300, 140)) is not None
                and find(items, "OK", (600, 470, 320, 140)) is not None
            )
            if interacted and dlg_items and not has_confirm(items) and not has_cancel_ok_modal:
                nav.tap(BTN_PARK_DIALOG, "扭蛋明猩·推进对话")
                interacted_home_streak = 0
                idle_home = 0
                nav._sleep(0.75)
                continue

            # 扭蛋机界面内：查找游戏币抽奖按钮或安全确认按钮（仅限已点击「旋转操纵杆」后且限短按钮文案，绝不误点 NPC 长句气泡）
            if interacted and screen is not Screen.HOME:
                draw_btn = None
                for kw in _CAPSULE_DRAW_BUTTONS:
                    for it in items:
                        if not in_roi(it, (200, 300, 1020, 400)):
                            continue
                        compact = _compact(it.text)
                        if not compact or len(compact) > (16 if compact.isascii() else 8):
                            continue
                        if kw in compact.lower():
                            draw_btn = it
                            break
                    if draw_btn is not None:
                        break
                if draw_btn is not None:
                    nav.tap(center(draw_btn), f"扭蛋明猩·抽奖({draw_btn.text.strip()})")
                    pending_draw = True
                    pending_since = time.monotonic()
                    idle_home = 0
                    nav._sleep(1.1)
                    continue
                if has_confirm(items) or screen in (Screen.POPUP, Screen.OK_POPUP) or find(items, "OK", (600, 470, 660, 230)):
                    for kw in _CAPSULE_CONFIRM_BUTTONS:
                        btn = find(items, kw)
                        if btn is not None and center(btn)[1] >= 360:
                            nav.tap(center(btn), f"扭蛋明猩·确认({btn.text.strip()})")
                            pending_draw = True
                            pending_since = time.monotonic()
                            idle_home = 0
                            nav._sleep(1.1)
                            break
                    else:
                        nav._sleep(0.6)
                    continue
                if nav._dismiss(screen, items):
                    idle_home = 0
                    continue
                nav._sleep(0.75)
                continue

            if not interacted and screen in (Screen.POPUP, Screen.OK_POPUP) and nav._dismiss(screen, items):
                idle_home = 0
                continue

            # 3D 乐园主界面：确认抽选后会先在 3D 画面播放约 8 秒转蛋动画（顶栏仍在但交互气泡消失），需耐心等待「获得奖励」弹窗
            pill = _find_park_pill(items, _CAPSULE_GACHA_PILLS, getattr(nav, "_frame", None))
            valid_pill = pill is not None and "切换" not in _compact(pill.text)
            if pending_draw:
                wait_elapsed = time.monotonic() - pending_since
                if valid_pill and wait_elapsed >= 4.0:
                    draws += 1
                    pending_draw = False
                    logger.info("扭蛋明猩：已完成第 %d/%d 次游戏币抽奖", draws, max_draws)
                    if draws >= max_draws:
                        break
                    interacted_at = time.monotonic()
                    interacted_home_streak = 0
                    idle_home = 0
                    deadline = max(deadline, time.monotonic() + 60.0)
                elif wait_elapsed < 16.0:
                    idle_home = 0
                    nav._sleep(0.75)
                    continue
                else:
                    pending_draw = False
                    idle_home = 0
                    continue

            if valid_pill and pill is not None:
                nav.tap(_park_pill_tap_point(pill, getattr(nav, "_frame", None)), f"乐园·{pill.text.strip()}")
                interacted = True
                interacted_at = time.monotonic()
                interacted_home_streak = 0
                idle_home = 0
                nav._sleep(1.2)
                continue

            # 主界面无确认窗/无对话/无气泡自愈：
            # - draws == 0（首次点空）：连续 2 轮或超 3.0s 重置 interacted=False 放行当前走位与 2/3 号机切换；
            # - draws > 0（已完成上一抽后原地气泡消失，如机台被占）：连续 3 轮或超 3.5s 才触发重传换机台兜底
            if interacted and not pending_draw and screen is Screen.HOME and not valid_pill:
                interacted_home_streak += 1
                if draws > 0:
                    if interacted_home_streak >= 3 or (interacted_at > 0 and time.monotonic() - interacted_at >= 3.5):
                        logger.info(
                            "扭蛋明猩：原地等待下一次「旋转操纵杆」超时未出现（可能机台被占用），重新传送重置位置换机台继续..."
                        )
                        if not nav.stop.is_set():
                            _reteleport_for_next_draw()
                        continue
                elif interacted_home_streak >= 2 or (interacted_at > 0 and time.monotonic() - interacted_at >= 3.0):
                    logger.info(
                        "扭蛋明猩：点击「旋转操纵杆」后未弹出确认窗且气泡消失（疑似站位略偏或吞点击），重置交互状态并继续走位/切换备选机台"
                    )
                    interacted = False
                    interacted_at = 0.0
                    interacted_home_streak = 0
                    idle_home = 0

            def _has_valid_capsule_pill() -> bool:
                cur_items = getattr(nav, "_items", None) or []
                cand_pill = _find_park_pill(cur_items, _CAPSULE_GACHA_PILLS, getattr(nav, "_frame", None))
                return cand_pill is not None and "切换" not in _compact(cand_pill.text)

            if not interacted and capsule_nav.step(nav, stop_if=_has_valid_capsule_pill):
                walk_steps = capsule_nav.total_walk_steps
                continue

            if not interacted and capsule_nav.front_stage_exhausted and not tried_left_backup and not exhausted:
                tried_left_backup = True
                logger.info("扭蛋明猩：1 号机未触发交互，先重新传送至扭蛋明猩重置位置，再左转视角前往左侧 2 号机...")
                try:
                    _navigate_via_map(nav, "capsule_gacha", allow_zone_switch=False)
                    if nav.stop.is_set():
                        break
                    _wait_park_home(nav, timeout_s=26.0)
                    capsule_nav.reset_for_left_machine(getattr(nav, "_frame", None))
                    walk_steps = capsule_nav.total_walk_steps
                    idle_home = 0
                    deadline = max(deadline, time.monotonic() + 75.0)
                    continue
                except DateChangeRelogin:
                    if nav.stop.is_set() or date_relogins >= 2:
                        raise
                    date_relogins += 1
                    logger.info("扭蛋明猩：切 2 号机途中遇到跨日重登，重新前往扭蛋明猩继续（%d/2）...", date_relogins)
                    _reteleport_for_next_draw(allow_zone_switch=True)
                    continue
                except Exception as e:
                    logger.warning("扭蛋明猩：重传至扭蛋明猩准备前往 2 号机失败：%s", e)

            if not interacted and capsule_nav.left_stage_exhausted and not tried_claw_backup and not exhausted:
                tried_claw_backup = True
                logger.info("扭蛋明猩：1 号机直走与 2 号机转视角均未触发「旋转操纵杆」，切换第三种方案（经「夹萝卜机」传送 → 退后到棕榈树 → 向右寻按钮）...")
                try:
                    _navigate_via_map(nav, "claw_machine", allow_zone_switch=False)
                    if nav.stop.is_set():
                        break
                    _wait_park_home(nav, timeout_s=26.0)
                    capsule_nav.reset_for_claw_backup(getattr(nav, "_frame", None))
                    walk_steps = capsule_nav.total_walk_steps
                    idle_home = 0
                    deadline = max(deadline, time.monotonic() + 75.0)
                    continue
                except DateChangeRelogin:
                    if nav.stop.is_set() or date_relogins >= 2:
                        raise
                    date_relogins += 1
                    logger.info("扭蛋明猩：切 3 号机途中遇到跨日重登，重新前往扭蛋明猩继续（%d/2）...", date_relogins)
                    _reteleport_for_next_draw(allow_zone_switch=True)
                    continue
                except Exception as e:
                    logger.warning("扭蛋明猩：切换至「夹萝卜机」备选传送点失败：%s", e)

            idle_home += 1
            idle_limit = 8 if draws > 0 else 3
            if idle_home >= idle_limit:
                if draws == 0 and not exhausted:
                    interact_roi = _map_park_interact_roi(*_nav_screen_size(nav))
                    right_txts = [it.text.strip() for it in items if in_roi(it, interact_roi) and it.text.strip()]
                    logger.warning(
                        "扭蛋明猩：走位 %d 步后仍未检测到「旋转操纵杆」（可能机台被占用或同区传送视角偏转，右侧文字=%s），跳过本次抽奖",
                        walk_steps,
                        right_txts or "空",
                    )
                break
            nav._sleep(0.75)

        if not nav.stop.is_set():
            nav.go_home(timeout_s=25.0)
    finally:
        if restore_casino and entered_game_area and not nav.stop.is_set():
            logger.info("扭蛋明猩：准备通过「切换操纵杆」将电玩巨蛋城调回赌场区域...")
            try:
                toggle_arcade_play_area(nav, target_zone="casino")
                nav.go_home(timeout_s=25.0)
            except Exception as e:
                logger.warning("扭蛋明猩：调回赌场区域时出现异常：%s", e)

    return draws, (exhausted or draws >= max_draws)


def _enter_minigame_from_park(
    nav: GameNavigator,
    target: str,
    check_ready: Callable[[np.ndarray, list[Any], bool], bool],
    timeout_s: float = 45.0,
) -> bool:
    """点击地图「移动」传送后等待回到 3D 乐园并自动走近交互进入小游戏界面。"""
    label = "猜高低" if target == "high_low" else "自动钓鱼"
    pill_words = _HIGH_LOW_PARK_PILLS if target == "high_low" else _FISHING_PARK_PILLS

    # 等待传送加载（跨区传送耗时可达 15s+；过滤纯白/加载过渡帧，防止传送中误判已进小游戏）
    wait_deadline = time.monotonic() + 26.0
    while time.monotonic() < wait_deadline and not nav.stop.is_set():
        screen, items = nav.look(still_ok=True)
        if screen is Screen.HOME:
            break
        if items and not loading(items) and isinstance(nav._frame, np.ndarray) and check_ready(nav._frame, items, False):
            return True
        nav._sleep(0.7)

    deadline = time.monotonic() + timeout_s
    tapped_interact = False
    walk_steps = 0
    while time.monotonic() < deadline and not nav.stop.is_set():
        screen, items = nav.look(still_ok=True)
        if isinstance(nav._frame, np.ndarray) and check_ready(nav._frame, items, tapped_interact):
            logger.info("已成功进入%s界面", label)
            return True

        if nav._dismiss(screen, items):
            continue
        modal_close = nav._detect_modal_close() if screen is Screen.UNKNOWN else None
        if modal_close is not None:
            nav.tap(modal_close, f"{label}·关闭浮层弹窗")
            nav._sleep(0.8)
            continue

        # 引导图/规则说明或确定进入弹窗（严格排除任何钻石/购买提示）
        if has_confirm(items) or screen in (Screen.POPUP, Screen.OK_POPUP):
            full_txt = "".join(_compact(it.text) for it in items)
            if not any(bad in full_txt for bad in _DANGER_WORDS):
                for kw in _SAFE_ENTRY_CONFIRM:
                    btn = find(items, kw)
                    if btn is not None and center(btn)[1] >= 360:
                        nav.tap(center(btn), f"{label}·确认({btn.text.strip()})")
                        tapped_interact = True
                        nav._sleep(0.9)
                        break
                else:
                    nav._sleep(0.6)
                continue

        # 3D 对话字幕框
        dlg_items = [it for it in items if in_roi(it, (280, 550, 740, 145))]
        if dlg_items and not has_confirm(items):
            dlg_txt = "".join(_compact(it.text) for it in dlg_items)
            if any(k in dlg_txt for k in _DAILY_CAP_DIALOG_TOKENS):
                logger.info("%s今日游戏上限已满（%s），自动结束本次小游戏", label, dlg_txt)
                nav.tap(BTN_PARK_DIALOG, f"{label}·关闭上限提示")
                nav._sleep(0.75)
                return False
            nav.tap(BTN_PARK_DIALOG, f"{label}·推进对话")
            tapped_interact = True
            nav._sleep(0.75)
            continue

        if screen is Screen.HOME or (tapped_interact and home_icon(items, frame=nav._frame)):
            # 在右侧寻找小游戏交互气泡（排除园区播报 / HUD 按钮）
            interact_roi = _map_park_interact_roi(*_nav_screen_size(nav))
            best_pill = None
            best_pri = 99
            for it in items:
                if not in_roi(it, interact_roi):
                    continue
                txt = _compact(it.text).lower()
                if not txt or any(bad in txt for bad in ("播报", "菜单", "活动", "演出", "扭蛋", "任务", "成就", "持有")):
                    continue
                for pri, kw in enumerate(pill_words):
                    if kw in txt and pri < best_pri:
                        best_pill = it
                        best_pri = pri
                        break
            if best_pill is not None:
                py = round(center(best_pill)[1])
                px = max(950, round(center(best_pill)[0]))
                nav.tap((px, py), f"进入{label}({best_pill.text.strip()})")
                tapped_interact = True
                nav._sleep(1.1)
                continue

            if walk_steps < 10:
                # 地图传送落地后角色正对目标点，直接笔直向前走即可，避免向偏右悬浮标签斜走（W+D）撞到脚架或地形边沿卡住
                nav._walk_step(0, -65, 0.42)
                walk_steps += 1
                continue

        nav._sleep(0.75)

    if nav.stop.is_set():
        return False
    save_fn = getattr(nav, "save_debug", None)
    shot = ""
    if callable(save_fn):
        try:
            p = save_fn(f"{target}_enter_timeout")
            if p:
                shot = f"（截图 {p}）"
        except Exception:
            pass
    raise SetupError(f"已寻路传送到{label}所在区域，但 {timeout_s:.0f}s 内未成功进入{label}界面，请检查屏幕是否被弹窗或建筑遮挡{shot}")


def _make_inline_ok_tapper(source: Any, touch: Any) -> Callable[[tuple[int, int]], None]:
    """生成按当前 ``source.size`` 原地轻点 1280×720 设计坐标的回调（PC 3D 模式不锁鼠）。"""
    set_alt = getattr(touch, "set_hold_alt", None)

    def _tap(design_pt: tuple[int, int]) -> None:
        if callable(set_alt):
            set_alt(False)
        cur_w, cur_h = source.size
        tx = max(0, min(cur_w - 1, round(design_pt[0] * cur_w / DESIGN_W)))
        ty = max(0, min(cur_h - 1, round(design_pt[1] * cur_h / DESIGN_H)))
        touch.tap(tx, ty)

    return _tap


class _DateChangeWatcher:
    """高速视觉挂机（猜高低 / 40fps 自动钓鱼）通用凌晨 4 点跨日弹窗低开销哨兵。

    三段漏斗：时间节流（默认 1.5s）→ <0.2ms OpenCV 青色横幅快筛 → 连续 ``confirm_hits`` 次命中后
    惰性加载 OCR 二次核实 ``classify(items) in (Screen.DATE_CHANGE, Screen.TITLE)``，
    既保证高频主循环零 OCR 开销，又杜绝单帧过渡色误停挂机。
    若核实为原地按需数据下载提示 ``Screen.DOWNLOAD_NOTICE``，绝不置 ``triggered``，
    而是通过 ``on_inline_ok`` 原地点击右下角 OK 放行继续挂机。
    """

    def __init__(
        self,
        ocr_loader: Callable[[], Any],
        *,
        check_interval_s: float = 1.5,
        confirm_hits: int = 2,
        on_inline_ok: Callable[[tuple[int, int]], None] | None = None,
    ) -> None:
        self._ocr_loader = ocr_loader
        self._ocr: Any = None
        self._check_interval_s = max(0.0, float(check_interval_s))
        self._confirm_hits = max(1, int(confirm_hits))
        self._on_inline_ok = on_inline_ok
        self._last_check_ts: float = -1e9
        self._visual_hits: int = 0
        self.triggered: bool = False

    def reset(self) -> None:
        self._last_check_ts = -1e9
        self._visual_hits = 0
        self.triggered = False

    def check(self, frame: np.ndarray | None, *, now: float | None = None) -> bool:
        if self.triggered:
            return True
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return False
        t = time.monotonic() if now is None else float(now)
        if t - self._last_check_ts < self._check_interval_s:
            return False
        self._last_check_ts = t
        if not looks_like_date_change_banner(frame):
            self._visual_hits = 0
            return False
        self._visual_hits += 1
        if self._visual_hits < self._confirm_hits:
            return False
        try:
            if self._ocr is None:
                self._ocr = self._ocr_loader()
            items = self._ocr.read(frame)
            scr = classify(items)
        except Exception as e:
            logger.warning("跨日哨兵 OCR 核实失败，忽略本次视觉命中：%s", e)
            self._visual_hits = 0
            return False
        if scr is Screen.DOWNLOAD_NOTICE:
            ok_btn = (
                find(items, "OK", DATE_CHANGE_OK_ROI, exact=True)
                or find(items, "OK", DATE_CHANGE_OK_ROI)
                or find(items, "OK", DOWNLOAD_OK_ROI, exact=True)
                or find(items, "OK", DOWNLOAD_OK_ROI)
            )
            ok_pt = center(ok_btn) if ok_btn is not None else BTN_DOWNLOAD_OK
            logger.info("跨日/更新哨兵：检测到按需数据下载提示，原地点击右下角 OK %s 继续小游戏", ok_pt)
            if callable(self._on_inline_ok):
                try:
                    self._on_inline_ok(ok_pt)
                except Exception as e:
                    logger.warning("跨日/更新哨兵：原地点击按需数据下载提示 OK 失败：%s", e)
            self._visual_hits = 0
            return False
        if scr in (Screen.DATE_CHANGE, Screen.DATA_DOWNLOAD, Screen.TITLE) or is_safe_cyan_banner_ok(frame, items):
            self.triggered = True
            logger.warning(
                "跨日/更新哨兵：检测到 %s，准备中止当前小游戏并执行自动重登/下载续挂",
                scr if scr is not Screen.UNKNOWN else "青色横幅系统提示",
            )
            return True
        self._visual_hits = 0
        return False


class _CompositeStopEvent:
    """组合停止事件：外部用户停止或跨日哨兵触发任一置位即中止当前上游子会话，不污染外部 stop_event。"""

    def __init__(self, outer: threading.Event, inner: threading.Event) -> None:
        self._outer = outer
        self._inner = inner

    def is_set(self) -> bool:
        return self._outer.is_set() or self._inner.is_set()

    def set(self) -> None:
        self._inner.set()

    def clear(self) -> None:
        self._inner.clear()

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        if timeout is None:
            while not self.is_set():
                time.sleep(0.05)
            return True
        deadline = time.monotonic() + max(0.0, float(timeout))
        while not self.is_set():
            rem = deadline - time.monotonic()
            if rem <= 0:
                return False
            self._inner.wait(min(0.05, rem))
        return True


def ensure_minigame_ready(
    cfg: Config,
    source: Any,
    touch: Any,
    target: str,
    check_ready: Callable[[np.ndarray, list[Any], bool], bool],
    stop: threading.Event,
) -> bool:
    """若当前尚未处于目标小游戏界面，则自动完成重登/清弹窗并通过 MAP 寻路走近进入。"""
    frame, _ = source.grab()
    ocr = open_ocr(cfg)
    items = ocr.read(frame) if isinstance(frame, np.ndarray) and frame.size > 0 else []
    if isinstance(frame, np.ndarray) and frame.size > 0 and check_ready(frame, items, False):
        return True

    label = "猜高低" if target == "high_low" else "自动钓鱼"
    logger.info("当前未处于%s界面，开始确认登录状态并通过地图自动寻路前往...", label)
    nav = GameNavigator(cfg, source, touch, ocr, stop=stop)
    nav._frame = frame
    nav._items = items
    if frame is not None:
        nav.last_screen = classify(items)

    for attempt in range(2):
        try:
            nav.ensure_in_game(timeout_s=180.0)
            if stop.is_set():
                return False
            _navigate_via_map(nav, target)
            if stop.is_set():
                return False
            return _enter_minigame_from_park(nav, target, check_ready)
        except DateChangeRelogin:
            if stop.is_set() or attempt >= 1:
                raise
            logger.info("%s：地图寻路途中遇到跨日重登，重新前往目标点位...", label)
    return False


def run_high_low(
    cfg: Config,
    stop: threading.Event | None = None,
    *,
    strategy: str = "legacy",
    max_coins: int = 20000,
    auto_nav: bool = True,
    status_callback: Callable[[str, dict[str, Any]], None] | None = None,
) -> int:
    """运行猜高低（High & Low）自动程序，支持不在界面时自动通过地图寻路前往。"""
    if strategy not in HIGH_LOW_STRATEGIES:
        raise SetupError(f"猜高低策略应为 {'/'.join(HIGH_LOW_STRATEGIES)}：{strategy}")
    if max_coins < 0:
        raise SetupError(f"猜高低代币上限应为 >= 0 的整数：{max_coins}")

    _require_minigame_dep("ddddocr", "pip install ddddocr")
    _require_minigame_dep("numba", "pip install numba")
    _require_minigame_dep("pydirectinput", "pip install pydirectinput pygetwindow mss")

    stop_ev = stop or threading.Event()
    effective_cap = max_coins if max_coins > 0 else 20000
    last_stats: dict[str, Any] = {}

    with open_device(cfg) as (source, touch), _isolated_upstream(HIGH_LOW_DIR):
        fw, fh = source.size
        _check_aspect_16_9(fw, fh)

        auto_bot = importlib.import_module("auto_bot")
        auto_bot.prepare_user_data(HIGH_LOW_DIR)

        if auto_nav and not stop_ev.is_set():
            ok = ensure_minigame_ready(
                cfg,
                source,
                touch,
                "high_low",
                lambda frm, its, _entered: _is_in_high_low(frm, its, auto_bot),
                stop_ev,
            )
            if not ok or stop_ev.is_set():
                return 0

        set_alt = getattr(touch, "set_hold_alt", None)
        if callable(set_alt):
            set_alt(False)

        ref_w = int(getattr(auto_bot, "REFERENCE_WIDTH", 1920))
        ref_h = int(getattr(auto_bot, "REFERENCE_HEIGHT", 1080))
        frame_size = [fw, fh]

        orig_capture = auto_bot.capture_game_window
        orig_click = auto_bot.safe_click
        orig_print = auto_bot.__dict__.get("print")
        watcher_done = threading.Event()
        dc_watcher = _DateChangeWatcher(
            lambda: open_ocr(cfg),
            check_interval_s=1.5,
            confirm_hits=2,
            on_inline_ok=_make_inline_ok_tapper(source, touch),
        )

        def _bridge_capture():
            if stop_ev.is_set() or not auto_bot.bot_running:
                auto_bot.bot_running = False
                return None, 0, 0
            frame, _ = source.grab()
            if frame is None or frame.size == 0:
                return None, 0, 0
            if dc_watcher.check(frame):
                auto_bot.bot_running = False
                return None, 0, 0
            cur_h, cur_w = frame.shape[:2]
            frame_size[0], frame_size[1] = cur_w, cur_h
            normalized = (
                frame
                if (cur_w, cur_h) == (ref_w, ref_h)
                else cv2.resize(frame, (ref_w, ref_h), interpolation=cv2.INTER_CUBIC)
            )
            return normalized, 0, 0

        def _bridge_click(rel_x: float, rel_y: float, _win_left: int = 0, _win_top: int = 0) -> bool:
            if stop_ev.is_set() or not auto_bot.bot_running:
                return False
            cur_w, cur_h = frame_size
            tx = max(0, min(cur_w - 1, round(rel_x * cur_w / ref_w) + random.randint(-3, 3)))
            ty = max(0, min(cur_h - 1, round(rel_y * cur_h / ref_h) + random.randint(-3, 3)))
            touch.tap(tx, ty)
            time.sleep(random.uniform(0.05, 0.1))
            return True

        def _bridge_print(*args: Any, **_kwargs: Any) -> None:
            txt = " ".join(str(a) for a in args).strip()
            if txt:
                logger.info("%s", txt)

        def _notify(kind: str, values: dict[str, Any]) -> None:
            if status_callback is not None:
                status_callback(kind, values)
            if kind == "stats":
                last_stats.update(values)
                coins = int(values.get("coins", 0))
                if effective_cap > 0 and coins >= effective_cap:
                    logger.info("猜高低今日累计代币 %d 已达设定上限 %d，准备停止", coins, effective_cap)
                    auto_bot.bot_running = False
            elif kind == "state":
                st = values.get("state")
                if st and st != "UNKNOWN":
                    logger.info("猜高低状态切换：%s", st)

        def _watch_stop() -> None:
            while not watcher_done.wait(0.15):
                if stop_ev.is_set():
                    auto_bot.bot_running = False
                    break

        watcher = threading.Thread(target=_watch_stop, daemon=True)
        auto_bot.capture_game_window = _bridge_capture
        auto_bot.safe_click = _bridge_click
        auto_bot.__dict__["print"] = _bridge_print
        auto_bot.bot_running = not stop_ev.is_set()
        watcher.start()

        logger.info(
            "开始运行猜高低（策略=%s，今日代币上限=%d，设备画面=%dx%d）",
            strategy,
            effective_cap,
            fw,
            fh,
        )
        relogin_count = 0
        max_relogins = 3
        try:
            while not stop_ev.is_set():
                auto_bot.bot_running = True
                auto_bot.auto_play_loop(mode=strategy, notify=_notify)
                if not dc_watcher.triggered or stop_ev.is_set():
                    break
                if effective_cap > 0 and int(last_stats.get("coins", 0)) >= effective_cap:
                    break
                if relogin_count >= max_relogins:
                    logger.warning("猜高低：跨日自动重登已达上限 (%d 次)，停止续挂", max_relogins)
                    break
                relogin_count += 1
                dc_watcher.reset()
                touch.release_all()
                logger.info("猜高低：检测到凌晨 4 点跨日变更，正在自动重新登录并返回猜高低台续挂（第 %d/%d 次）...", relogin_count, max_relogins)
                ok = ensure_minigame_ready(
                    cfg,
                    source,
                    touch,
                    "high_low",
                    lambda frm, its, _entered: _is_in_high_low(frm, its, auto_bot),
                    stop_ev,
                )
                if not ok or stop_ev.is_set():
                    break
                if callable(set_alt):
                    set_alt(False)
        finally:
            watcher_done.set()
            auto_bot.bot_running = False
            auto_bot.capture_game_window = orig_capture
            auto_bot.safe_click = orig_click
            if orig_print is None:
                auto_bot.__dict__.pop("print", None)
            else:
                auto_bot.__dict__["print"] = orig_print
            touch.release_all()
            watcher.join(timeout=1.0)

    return int(last_stats.get("coins", 0))


class _BridgeWindowCapture:
    """适配器：将上游钓鱼的 WindowCapture 接口桥接到 HoloDreams-Auto ``FrameSource``。"""

    def __init__(
        self,
        source: Any,
        cfg: Config,
        *,
        dc_watcher: _DateChangeWatcher | None = None,
        on_date_change: Callable[[], None] | None = None,
    ) -> None:
        self._source = source
        self._cfg = cfg
        self._dc_watcher = dc_watcher
        self._on_date_change = on_date_change
        self.hwnd = int(getattr(source, "hwnd", 1) or 1)
        w, h = source.size
        _check_aspect_16_9(w, h)

    def activate(self, stop_event: threading.Event | None = None) -> bool:
        if stop_event is not None and stop_event.is_set():
            return False
        if self._cfg.device.backend == "pc" and self._cfg.device.pc_input_mode == "sendinput":
            try:
                import ctypes

                user32 = ctypes.windll.user32
                if user32.GetForegroundWindow() != self.hwnd:
                    user32.SetForegroundWindow(self.hwnd)
            except Exception:
                pass
        return True

    def client_rect(self) -> tuple[int, int, int, int]:
        w, h = self._source.size
        return 0, 0, w, h

    def grab(self) -> np.ndarray:
        frame, _ = self._source.grab()
        if self._dc_watcher is not None and self._dc_watcher.check(frame):
            if callable(self._on_date_change):
                self._on_date_change()
        return frame

    def close(self) -> None:
        pass


class _BridgeMouseController:
    """适配器：将上游钓鱼的点击/长按接口桥接到 ``TouchBackend``（固定槽位 9）。"""

    def __init__(self, touch: Any) -> None:
        self._touch = touch
        self.held = False
        self.input_down_count = 0
        self.input_move_count = 0

    @staticmethod
    def gameplay_point(width: int, height: int) -> tuple[int, int]:
        return round(0.5 * width), round(0.5 * height)

    def click(self, point: tuple[float, float], duration: float = 0.065) -> None:
        self.release()
        tx, ty = round(point[0]), round(point[1])
        self._touch.tap(tx, ty, hold_s=duration)
        self.input_down_count += 1

    def click_gameplay(self, width: int, height: int) -> None:
        self.click(self.gameplay_point(width, height), duration=0.045)

    def press_gameplay(self, width: int, height: int) -> None:
        if self.held:
            return
        tx, ty = self.gameplay_point(width, height)
        self._touch.down(_POINTER_FINGER, tx, ty)
        self._touch.flush()
        self.held = True
        self.input_down_count += 1

    def release(self) -> None:
        if not self.held:
            return
        self._touch.up(_POINTER_FINGER)
        self._touch.flush()
        self.held = False

    def close(self) -> None:
        self.release()


def run_fishing(
    cfg: Config,
    stop: threading.Event | None = None,
    *,
    language: str = "auto",
    fps: float = 40.0,
    lead: float = 0.20,
    target_catches: int = 0,
    target_streak: int = 0,
    max_seconds: float = 0.0,
    once: bool = False,
    stop_hotkey: str = "F9",
    auto_nav: bool = True,
    debug_dir: str = "",
    status_callback: Callable[[str], None] | None = None,
    progress_callback: Callable[[dict[str, int]], None] | None = None,
) -> int:
    """运行自动钓鱼（Auto Fishing），支持不在界面时自动通过地图寻路前往菈米的冰天雪堡钓场。"""
    if language not in FISHING_LANGUAGES:
        raise SetupError(f"钓鱼界面语言应为 {'/'.join(FISHING_LANGUAGES)}：{language}")
    if fps <= 0:
        raise SetupError(f"识别帧率 fps 应大于 0：{fps}")
    if lead < 0:
        raise SetupError(f"刹车提前量 lead 不能为负数：{lead}")
    if target_catches < 0 or target_streak < 0 or max_seconds < 0:
        raise SetupError("钓鱼目标数量与时长不能为负数")

    if os.name == "nt":
        _require_minigame_dep("win32gui", "pip install pywin32")

    if cfg.device.backend == "adb":
        logger.warning("通用 ADB 截图延迟通常较高（>150ms），可能影响钓鱼条实时追踪精度；推荐使用 MuMu IPC 或 Steam PC 桌面版")

    stop_ev = stop or threading.Event()
    summary: dict[str, int] = {"catches": 0}
    disable_hotkey = stop_hotkey.strip().lower() in ("", "none", "off", "false")
    effective_hotkey = "F9" if disable_hotkey else stop_hotkey.strip()

    with open_device(cfg) as (source, touch), _isolated_upstream(FISHING_DIR):
        orig_idle = getattr(source, "idle_s", None)
        if isinstance(orig_idle, (int, float)) and orig_idle > 0.012:
            # 钓鱼 40fps 追踪要求帧年龄 <= 150ms，降低静止帧间隔以确保低延迟返回。
            source.idle_s = 0.012

        bot_vision = importlib.import_module("bot_vision")
        auto_fishing = importlib.import_module("auto_fishing")
        try:
            if auto_nav and not stop_ev.is_set():
                ok = ensure_minigame_ready(
                    cfg,
                    source,
                    touch,
                    "fishing",
                    lambda frm, its, entered: _is_in_fishing(frm, its, bot_vision, language=language, just_entered=entered),
                    stop_ev,
                )
                if not ok or stop_ev.is_set():
                    return 0

            set_alt = getattr(touch, "set_hold_alt", None)
            if callable(set_alt):
                set_alt(False)

            orig_wc = auto_fishing.WindowCapture
            orig_mc = auto_fishing.MouseController
            orig_win32gui = auto_fishing.win32gui
            orig_hotkey_pressed = auto_fishing.stop_hotkey_pressed
            orig_print = auto_fishing.__dict__.get("print")

            needs_foreground = cfg.device.backend == "pc" and cfg.device.pc_input_mode == "sendinput"
            dc_watcher = _DateChangeWatcher(
                lambda: open_ocr(cfg),
                check_interval_s=1.5,
                confirm_hits=2,
                on_inline_ok=_make_inline_ok_tapper(source, touch),
            )
            dc_stop = threading.Event()
            session_stop = _CompositeStopEvent(stop_ev, dc_stop)

            def _make_bridge_window(_title: str) -> _BridgeWindowCapture:
                return _BridgeWindowCapture(
                    source,
                    cfg,
                    dc_watcher=dc_watcher,
                    on_date_change=dc_stop.set,
                )

            def _make_bridge_mouse(_window: Any) -> _BridgeMouseController:
                return _BridgeMouseController(touch)

            class _BackgroundWin32Proxy:
                def __init__(self, real_mod: Any, hwnd: int) -> None:
                    self._real = real_mod
                    self._hwnd = hwnd

                def GetForegroundWindow(self) -> int:
                    return self._hwnd

                def __getattr__(self, name: str) -> Any:
                    return getattr(self._real, name)

            auto_fishing.WindowCapture = _make_bridge_window
            auto_fishing.MouseController = _make_bridge_mouse
            # 屏蔽上游自带的 print（状态已通过 status_callback -> logger.info 以 UTF-8 JSON 输出，避免 GUI 出现重复乱码行）
            auto_fishing.__dict__["print"] = lambda *_a, **_kw: None
            if not needs_foreground:
                win_hwnd = int(getattr(source, "hwnd", 1) or 1)
                auto_fishing.win32gui = _BackgroundWin32Proxy(orig_win32gui, win_hwnd)
            if disable_hotkey:
                auto_fishing.stop_hotkey_pressed = lambda *_a, **_kw: False

            base_catches = 0

            def _on_status(msg: str) -> None:
                logger.info("%s", msg)
                if status_callback is not None:
                    status_callback(msg)

            def _on_progress(info: dict[str, int]) -> None:
                session_catches = int(info.get("catches", 0))
                total_catches = base_catches + session_catches
                summary["catches"] = total_catches
                if progress_callback is not None:
                    merged = dict(info)
                    merged["catches"] = total_catches
                    progress_callback(merged)

            start_t = time.monotonic()
            args = SimpleNamespace(
                window_title=cfg.device.window_title or "hololive-Dreams",
                language=language,
                fps=float(fps),
                lead=float(lead),
                once=bool(once),
                target_streak=int(target_streak),
                target_catches=int(target_catches),
                stop_hotkey=effective_hotkey,
                max_seconds=float(max_seconds),
                debug_dir=debug_dir or None,
                record=False,
            )
            logger.info(
                "开始运行自动钓鱼（目标钓获=%s，目标连胜=%s，fps=%.0f，lead=%.2fs，停止热键=%s）",
                target_catches or "不限",
                target_streak or "不限",
                fps,
                lead,
                "禁用" if disable_hotkey else effective_hotkey,
            )
            relogin_count = 0
            max_relogins = 3
            try:
                while not stop_ev.is_set():
                    dc_stop.clear()
                    auto_fishing.run(
                        args,
                        stop_event=session_stop,
                        status_callback=_on_status,
                        progress_callback=_on_progress,
                    )
                    if not dc_watcher.triggered or stop_ev.is_set():
                        break
                    base_catches = summary["catches"]
                    if target_catches > 0 and base_catches >= target_catches:
                        break
                    if once and base_catches >= 1:
                        break
                    rem_seconds = float(max_seconds)
                    if max_seconds > 0:
                        rem_seconds = max(0.0, float(max_seconds) - (time.monotonic() - start_t))
                        if rem_seconds <= 1.0:
                            break
                    if relogin_count >= max_relogins:
                        logger.warning("自动钓鱼：跨日自动重登已达上限 (%d 次)，停止续钓", max_relogins)
                        break
                    relogin_count += 1
                    dc_watcher.reset()
                    touch.release_all()
                    logger.info(
                        "自动钓鱼：检测到凌晨 4 点跨日变更，正在自动重新登录并返回钓场续钓（第 %d/%d 次，已钓获 %d 条）...",
                        relogin_count,
                        max_relogins,
                        base_catches,
                    )
                    ok = ensure_minigame_ready(
                        cfg,
                        source,
                        touch,
                        "fishing",
                        lambda frm, its, entered: _is_in_fishing(frm, its, bot_vision, language=language, just_entered=entered),
                        stop_ev,
                    )
                    if not ok or stop_ev.is_set():
                        break
                    if callable(set_alt):
                        set_alt(False)
                    if target_catches > 0:
                        args.target_catches = max(1, target_catches - base_catches)
                    if max_seconds > 0:
                        args.max_seconds = rem_seconds
            finally:
                auto_fishing.WindowCapture = orig_wc
                auto_fishing.MouseController = orig_mc
                auto_fishing.win32gui = orig_win32gui
                auto_fishing.stop_hotkey_pressed = orig_hotkey_pressed
                if orig_print is None:
                    auto_fishing.__dict__.pop("print", None)
                else:
                    auto_fishing.__dict__["print"] = orig_print
        finally:
            if orig_idle is not None:
                source.idle_s = orig_idle
            touch.release_all()

    return summary["catches"]
