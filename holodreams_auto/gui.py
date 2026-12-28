"""HoloDreams-Auto 原生可视化桌面界面（MAA 风格极简浅色界面，基于 CustomTkinter）。

支持：
1. 顶部标签导航（一键日常 / 小工具 / 设置）+「一键日常」经典三栏工作台：
   - 左侧：支持拖动排序与勾选的任务队列、齿轮聚焦切换、推荐/全选/清空、完成后动作与启动按钮。
   - 中间：当前选中任务的详细参数设置、单任务独立运行与运行摘要安全护栏（含打歌清体力模式、选曲、难度与判定偏移设置）。
   - 右侧：MAA 风格白底带时间戳分级彩色运行日志。
2. 完整配置 MuMu 模拟器 12/15（自动扫描路径）、Steam PC 桌面版及通用 ADB 参数并持久化至 ``config.yaml``。
3. 内置实时画面截图预览、音轨判定线叠加、1280×720 网格、OCR 状态诊断、交互式坐标拾取与本地演出统计。
4. 修复 Windows 下 ``pythonw.exe`` 无控制台启动子进程时出现 ``OSError: [WinError 6/50]`` 的句柄继承问题。
"""

from __future__ import annotations

import ctypes
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any, Callable

import customtkinter as ctk
import cv2
from PIL import Image, ImageTk

from . import __version__
from .commands import overlay_geometry, overlay_grid
from .config import (
    Config,
    GLOBAL_PACKAGE,
    JP_PACKAGE,
    PLAY_METHODS,
    load_config,
    parse_int_number,
    save_config,
    sync_config_aliases,
)
from .context import open_device, open_ocr
from .device.base import hidden_subprocess_kwargs
from .geometry import Geometry
from .hotkey import GlobalHotkeyWatcher, normalize_stop_hotkey, tk_event_to_hotkey
from .nav.screens import classify
from .player.chart import ChartError, cached_chart_count, cached_chart_stats, sync_all_charts
from .profiles import ProfileEntry, ProfileError, ProfileManager
from .records import RecordStore

ROOT = Path(__file__).resolve().parents[1]
GUI_STATE_FILE = ROOT / "data" / "gui_state.json"
APP_ICON_ICO = ROOT / "resource" / "image" / "app_icon.ico"
APP_ICON_PNG = ROOT / "resource" / "image" / "app_icon.png"


def _set_windows_app_id() -> None:
    """在 Windows 下设置独立 AppUserModelID，确保任务栏显示程序专属彗星图标。"""
    if os.name != "nt":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("HoloDreamsAuto.App")
    except Exception:
        pass

# MAA / Fluent 风格极简浅色配色规范
BG_PAGE = "#F4F6F9"
BG_CARD = "#FFFFFF"
BG_SUBTLE = "#F8FAFC"
BG_TIP = "#F0F7FF"
BORDER_TIP = "#D5E6FA"
BG_ACTIVE_ROW = "#EBF4FF"
BG_HOVER = "#F1F5F9"
BORDER_LIGHT = "#E5E9F0"
BORDER_CONTROL = "#D0D7E2"
DIVIDER = "#E5E9F0"
ACCENT = "#0078D4"
ACCENT_HOVER = "#0063B1"
TEXT_PRIMARY = "#1E293B"
TEXT_SECONDARY = "#475569"
TEXT_MUTED = "#64748B"
TEXT_SUBTLE = "#94A3B8"
SUCCESS = "#059669"
WARN = "#D97706"
DANGER = "#DC2626"
DANGER_HOVER = "#B91C1C"

_WIN_TK_BRUSHES: dict[str, int] = {}


def _hex_to_colorref(hex_color: str) -> int:
    s = hex_color.lstrip("#")
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return (b << 16) | (g << 8) | r


def _install_windows_tk_brushes(top_hwnd: int, child_hwnd: int) -> None:
    """为 Windows 下 TkTopLevel / TkChild 窗口类设置浅色背景画刷，根治最小化恢复时 DWM 未重绘区闪现黑块。"""
    if os.name != "nt":
        return
    try:
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        gdi32.CreateSolidBrush.argtypes = [ctypes.c_uint32]
        gdi32.CreateSolidBrush.restype = ctypes.c_void_p
        set_cls = getattr(user32, "SetClassLongPtrW", None) or user32.SetClassLongW
        set_cls.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        set_cls.restype = ctypes.c_void_p

        if "top" not in _WIN_TK_BRUSHES:
            b_top = gdi32.CreateSolidBrush(_hex_to_colorref(BG_PAGE))
            if b_top:
                _WIN_TK_BRUSHES["top"] = int(b_top)
        if "child" not in _WIN_TK_BRUSHES:
            b_child = gdi32.CreateSolidBrush(_hex_to_colorref(BG_CARD))
            if b_child:
                _WIN_TK_BRUSHES["child"] = int(b_child)

        GCLP_HBRBACKGROUND = -10
        if top_hwnd and "top" in _WIN_TK_BRUSHES:
            set_cls(ctypes.c_void_p(top_hwnd), GCLP_HBRBACKGROUND, ctypes.c_void_p(_WIN_TK_BRUSHES["top"]))
        if child_hwnd and "child" in _WIN_TK_BRUSHES:
            set_cls(ctypes.c_void_p(child_hwnd), GCLP_HBRBACKGROUND, ctypes.c_void_p(_WIN_TK_BRUSHES["child"]))
    except Exception:
        pass


def _win_redraw_window(hwnd: int) -> None:
    """在窗口恢复映射时同步刷新 Win32 客户区及其全部子窗口，消除异步空闲重绘黑块。"""
    if os.name != "nt" or not hwnd:
        return
    try:
        user32 = ctypes.windll.user32
        user32.RedrawWindow.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
        user32.RedrawWindow.restype = ctypes.c_int
        RDW_INVALIDATE = 0x0001
        RDW_UPDATENOW = 0x0100
        RDW_ALLCHILDREN = 0x0080
        user32.RedrawWindow(ctypes.c_void_p(hwnd), None, None, RDW_INVALIDATE | RDW_UPDATENOW | RDW_ALLCHILDREN)
    except Exception:
        pass


class _SmoothScrollFrame(tk.Frame):
    """轻量平滑滚动容器：原生 tk.Frame+Canvas 零额外 CTkCanvas 开销，自动显隐细滚动条 + 缓动滚轮。"""

    def __init__(self, master: Any, *, bg: str = BG_CARD) -> None:
        self._bg = bg
        self._outer = tk.Frame(master, bg=bg, highlightthickness=0, bd=0)
        self._outer.grid_columnconfigure(0, weight=1)
        self._outer.grid_columnconfigure(1, weight=0)
        self._outer.grid_rowconfigure(0, weight=1)

        self._canvas = tk.Canvas(
            self._outer,
            bg=bg,
            highlightthickness=0,
            bd=0,
            yscrollincrement=1,
        )
        self._canvas.grid(row=0, column=0, sticky="nsew")

        self._scrollbar = ctk.CTkScrollbar(
            self._outer,
            orientation="vertical",
            command=self._canvas.yview,
            width=10,
            fg_color="transparent",
            button_color="#CBD5E1",
            button_hover_color="#94A3B8",
        )
        self._scrollbar_visible = False
        self._canvas.configure(yscrollcommand=self._on_yscroll)

        super().__init__(self._canvas, bg=bg, highlightthickness=0, bd=0)
        self._win_id = self._canvas.create_window((0, 0), window=self, anchor="nw")

        self._scroll_anim_id: str | None = None
        self._scroll_pending_px: float = 0.0
        self._sync_after_id: str | None = None

        self.bind("<Configure>", self._schedule_sync)
        self._canvas.bind("<Configure>", self._on_canvas_configure)

    def _on_yscroll(self, first: str, last: str) -> None:
        self._scrollbar.set(first, last)
        try:
            need = (float(last) - float(first)) < 0.998
        except ValueError:
            need = False
        self._set_scrollbar_visible(need)

    def _set_scrollbar_visible(self, visible: bool) -> None:
        if visible == self._scrollbar_visible:
            return
        self._scrollbar_visible = visible
        if visible:
            self._scrollbar.grid(row=0, column=1, sticky="ns", padx=(4, 0), pady=2)
        else:
            self._scrollbar.grid_remove()

    def _on_canvas_configure(self, event: Any) -> None:
        w = max(1, int(getattr(event, "width", self._canvas.winfo_width())))
        try:
            self._canvas.itemconfigure(self._win_id, width=w)
        except tk.TclError:
            pass
        self._schedule_sync()

    def _schedule_sync(self, _event: Any = None) -> None:
        if self._sync_after_id is not None:
            return
        try:
            self._sync_after_id = self._outer.after_idle(self._sync_scrollregion)
        except tk.TclError:
            pass

    def _sync_scrollregion(self) -> None:
        self._sync_after_id = None
        try:
            if not self._canvas.winfo_exists():
                return
            req_h = max(1, self.winfo_reqheight())
            view_h = max(1, self._canvas.winfo_height())
            view_w = max(1, self._canvas.winfo_width())
            self._canvas.configure(scrollregion=(0, 0, view_w, req_h))
            need = req_h > view_h + 2
            self._set_scrollbar_visible(need)
            if not need:
                self._canvas.yview_moveto(0.0)
        except tk.TclError:
            pass

    def can_scroll(self) -> bool:
        try:
            if not self._canvas.winfo_exists() or not self._outer.winfo_viewable():
                return False
            first, last = self._canvas.yview()
            return (last - first) < 0.998
        except tk.TclError:
            return False

    def smooth_scroll_by(self, delta_px: float) -> None:
        if not self.can_scroll():
            return
        # 反向滚动时清空残留惯性，跟手立即掉头
        if self._scroll_pending_px * delta_px < 0:
            self._scroll_pending_px = 0.0
        self._scroll_pending_px = max(-360.0, min(360.0, self._scroll_pending_px + delta_px))
        if self._scroll_anim_id is None:
            self._step_smooth_scroll()

    def _step_smooth_scroll(self) -> None:
        self._scroll_anim_id = None
        try:
            if not self._canvas.winfo_exists():
                self._scroll_pending_px = 0.0
                return
            rem = self._scroll_pending_px
            if abs(rem) < 1.0:
                self._scroll_pending_px = 0.0
                return
            step = rem * 0.42
            if abs(step) < 1.0:
                step = 1.0 if rem > 0 else -1.0
            units = int(round(step))
            if units == 0:
                units = 1 if rem > 0 else -1
            self._canvas.yview_scroll(units, "units")
            self._scroll_pending_px -= units
            if abs(self._scroll_pending_px) >= 1.0:
                self._scroll_anim_id = self._outer.after(14, self._step_smooth_scroll)
            else:
                self._scroll_pending_px = 0.0
        except tk.TclError:
            self._scroll_pending_px = 0.0

    def scroll_to_top(self) -> None:
        self._scroll_pending_px = 0.0
        if self._scroll_anim_id is not None:
            try:
                self._outer.after_cancel(self._scroll_anim_id)
            except tk.TclError:
                pass
            self._scroll_anim_id = None
        try:
            self._canvas.yview_moveto(0.0)
        except tk.TclError:
            pass

    def grid(self, **kwargs: Any) -> None:
        self._outer.grid(**kwargs)

    def grid_remove(self) -> None:
        self._outer.grid_remove()

    def grid_forget(self) -> None:
        self._outer.grid_forget()

    def pack(self, **kwargs: Any) -> None:
        self._outer.pack(**kwargs)

    def pack_forget(self) -> None:
        self._outer.pack_forget()

    def destroy(self) -> None:
        for aid_attr in ("_scroll_anim_id", "_sync_after_id"):
            aid = getattr(self, aid_attr, None)
            if aid is not None:
                try:
                    self._outer.after_cancel(aid)
                except Exception:
                    pass
                setattr(self, aid_attr, None)
        try:
            super().destroy()
        except Exception:
            pass
        try:
            if self._outer.winfo_exists():
                self._outer.destroy()
        except Exception:
            pass

MUMU_PATH_CANDIDATES = (
    r"D:\MuMuPlayer",
    r"D:\Program Files\Netease\MuMuPlayer-12.0",
    r"C:\Program Files\Netease\MuMuPlayer-12.0",
    r"D:\Program Files\Netease\MuMuPlayer",
    r"C:\Program Files\Netease\MuMuPlayer",
    r"E:\MuMuPlayer",
    r"E:\Program Files\Netease\MuMuPlayer-12.0",
)

BACKEND_LABELS = {
    "MuMu 模拟器 (12/15)": "mumu",
    "Steam PC 桌面版": "pc",
    "通用 ADB 设备": "adb",
}
BACKEND_TO_LABEL = {v: k for k, v in BACKEND_LABELS.items()}

PLAY_METHOD_LABELS = {
    "实时视觉自动打歌": "vision",
    "看谱打歌 (优先AP/无谱回退)": "chart",
    "游戏内置 AUTO（消耗自动券）": "auto_ticket",
}
PLAY_METHOD_TO_LABEL = {v: k for k, v in PLAY_METHOD_LABELS.items()}

LIVE_MODE_LABELS = {
    "个人演出 (SOLO)": "solo",
    "共同演出 · 得分接近 (GRADE)": "multi_grade",
    "共同演出 · 组排房间 (PARTY)": "multi_party",
}
LIVE_MODE_TO_LABEL = {v: k for k, v in LIVE_MODE_LABELS.items()}

SONG_MODE_LABELS = {
    "当前曲目 (current)": "current",
    "随机选曲 (random)": "random",
    "按歌单 (list)": "list",
}
SONG_MODE_TO_LABEL = {v: k for k, v in SONG_MODE_LABELS.items()}

PACKAGE_LABELS = {
    "自动检测区服 (auto)": "auto",
    f"国际服 ({GLOBAL_PACKAGE})": GLOBAL_PACKAGE,
    f"日服 ({JP_PACKAGE})": JP_PACKAGE,
}
PACKAGE_TO_LABEL = {v: k for k, v in PACKAGE_LABELS.items()}

TOUCH_LABELS = {
    "MuMu IPC（推荐，最快）": "mumu",
    "minitouch（ADB evdev）": "minitouch",
    "通用 ADB input": "adb",
}
TOUCH_TO_LABEL = {v: k for k, v in TOUCH_LABELS.items()}

PC_INPUT_LABELS = {
    "前台键鼠模拟 (sendinput)": "sendinput",
}
PC_INPUT_TO_LABEL = {v: k for k, v in PC_INPUT_LABELS.items()}

STOP_HOTKEY_LABELS = {
    "F9（推荐）": "F9",
    "F10": "F10",
    "F11": "F11",
    "F12": "F12",
    "Pause": "Pause",
    "End": "End",
    "关闭": "none",
}
STOP_HOTKEY_TO_LABEL = {v: k for k, v in STOP_HOTKEY_LABELS.items()}

LANG_MODEL_LABELS = {
    "自动识别（简/繁/日/英）": "",
    "韩文界面增强 (ko_kr)": "ko_kr",
}
LANG_MODEL_TO_LABEL = {v: k for k, v in LANG_MODEL_LABELS.items()}

HIGH_LOW_STRATEGY_LABELS = {
    "稳健普通策略 (legacy)": "legacy",
    "三阶段翻倍策略 (phased)": "phased",
}
AP_S_TARGET_LABELS = {
    "补 AP + S（两者都要）": "both",
    "仅补 AP（完美）": "ap",
    "仅补 S 评级": "s",
}
AP_S_DIFFICULTY_LABELS = {
    "EXPERT": "expert",
    "HARD": "hard",
    "NORMAL": "normal",
    "EASY": "easy",
    "全难度 (EASY~EXPERT)": "all",
}
FISHING_LANGUAGE_OPTIONS = ["auto", "zh-CN", "zh-TW", "ja", "en", "ko", "id"]

POST_ACTION_VALUES = ["无动作", "完成后提示音", "完成后弹窗通知"]

DAILY_JOB_DEFS = (
    ("park", "乐园「通知」（Holowork / 大转盘 / 成员礼物）", True),
    ("capsule", "电玩巨蛋城「扭蛋明猩」（游戏币每日 3 抽，抽完自动调回赌场区域）", True),
    ("missions", "日常与成就任务（任务 / 成就）", True),
    ("pass", "任务通行证奖励（免费通行证）", True),
    ("event", "活动任务奖励（活动一览 → 任务）", True),
    ("shop", "商店每周免费礼包（周一 03:00 刷新，严格 0 钻石校验）", True),
    ("gifts", "礼物全部领取（Gift）", True),
)

TASK_QUEUE_DEFS = (
    ("start", "启动游戏", True),
    ("daily", "领取奖励", True),
    ("clear_solo", "单人清体力", True),
    ("clear_multi_grade", "多人野排清体力", False),
    ("clear_multi_party", "多人组排打歌", False),
    ("score", "目标刷分", False),
    ("ap_s", "补 AP/S", False),
    ("high_low", "猜高低", False),
    ("fishing", "自动钓鱼", False),
)
TASK_TITLE_MAP = {k: title for k, title, _ in TASK_QUEUE_DEFS}

STANDALONE_PLAY_KEY = "standalone_play"
STANDALONE_PLAY_TITLE = "独立打歌（仅打歌）"
STANDALONE_METHOD_LABELS = {
    "看谱打歌（推荐）": "chart",
    "实时视觉": "vision",
}
STANDALONE_DIFF_OPTIONS = ["自动识别", "EXPERT", "HARD", "NORMAL", "EASY"]

CHART_OFFSET_MIN_MS = -200.0
CHART_OFFSET_MAX_MS = 200.0


def parse_chart_offset_ms(raw: Any) -> float | None:
    """解析并限幅看谱判定偏移微调（ms，[-200.0, 200.0]）；非法或空串返回 None。"""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        val = float(s)
    except (ValueError, TypeError):
        return None
    import math

    if not math.isfinite(val):
        return None
    val = max(CHART_OFFSET_MIN_MS, min(CHART_OFFSET_MAX_MS, val))
    return 0.0 if abs(val) < 1e-9 else val


def format_chart_offset_ms(val: float) -> str:
    v = max(CHART_OFFSET_MIN_MS, min(CHART_OFFSET_MAX_MS, float(val or 0.0)))
    if abs(v) < 1e-9:
        v = 0.0
    return f"{v:g}"


CHART_HUMANIZE_MAX_COUNT = 500
CHART_HUMANIZE_MAX_MS = 120.0


def parse_chart_humanize_count(raw: Any) -> int | None:
    """解析并限幅看谱拟人化每局键数（0..500）；非法或空串返回 None。"""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        val = int(float(s)) if "." not in s else int(round(float(s)))
    except (ValueError, TypeError):
        return None
    return max(0, min(CHART_HUMANIZE_MAX_COUNT, val))


def parse_chart_humanize_ms(raw: Any) -> float | None:
    """解析并限幅看谱拟人化额外偏移幅度（ms，0.0..120.0）；非法或空串返回 None。"""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        val = float(s)
    except (ValueError, TypeError):
        return None
    import math

    if not math.isfinite(val):
        return None
    val = max(0.0, min(CHART_HUMANIZE_MAX_MS, val))
    return 0.0 if abs(val) < 1e-9 else val


def format_chart_humanize_ms(val: float) -> str:
    v = max(0.0, min(CHART_HUMANIZE_MAX_MS, float(val or 0.0)))
    if abs(v) < 1e-9:
        v = 0.0
    return f"{v:g}"


CHART_HUMANIZE_PREFIXES: tuple[str, ...] = ("solo", "grade", "party", "score", "aps", "standalone")


def normalize_chart_humanize_fields(
    enabled: Any,
    raw_count: Any,
    raw_min: Any,
    raw_max: Any,
) -> tuple[bool, str, str, str]:
    """规整单个功能的看谱拟人化字段，非法值回落默认并保证 min <= max。"""
    en = bool(enabled)
    cnt = parse_chart_humanize_count(raw_count)
    if cnt is None:
        cnt = 8
    lo = parse_chart_humanize_ms(raw_min)
    if lo is None:
        lo = 28.0
    hi = parse_chart_humanize_ms(raw_max)
    if hi is None:
        hi = 42.0
    if lo > hi:
        lo, hi = hi, lo
    return en, str(cnt), format_chart_humanize_ms(lo), format_chart_humanize_ms(hi)


def _append_chart_humanize_args(
    args: list[str],
    enabled: Any,
    raw_count: Any,
    raw_min: Any,
    raw_max: Any,
) -> list[str]:
    """为看谱打歌命令追加拟人化覆写参数（开启且 N>0 传具体范围；否则显式传 --humanize-count 0 隔离全局配置）。"""
    en, cnt_s, lo_s, hi_s = normalize_chart_humanize_fields(enabled, raw_count, raw_min, raw_max)
    if en and int(cnt_s) > 0:
        args += ["--humanize-count", cnt_s, "--humanize-min-ms", lo_s, "--humanize-max-ms", hi_s]
    else:
        args += ["--humanize-count", "0"]
    return args

CLEAR_MODE_SPECS: dict[str, dict[str, Any]] = {
    "solo": {
        "task_key": "clear_solo",
        "live_mode": "solo",
        "default_lb_cost": "3",
        "default_pickup": False,
        "default_reselect": False,
        "has_pickup": False,
        "has_reselect": False,
        "has_song_select": True,
        "clear_boost": True,
        "tip": "玩法说明：个人演出（SOLO）清体力，独立保存选曲、难度、执行方式与消耗设定；绝不触发多人领队切换或 Pickup。",
    },
    "grade": {
        "task_key": "clear_multi_grade",
        "live_mode": "multi_grade",
        "default_lb_cost": "3",
        "default_pickup": True,
        "default_reselect": True,
        "has_pickup": True,
        "has_reselect": True,
        "has_song_select": True,
        "clear_boost": True,
        "tip": "玩法说明：共同演出 · 得分接近（GRADE 野排）清体力，独立保存 Pickup 选曲、领队重切（防领队加成失效 Bug）与能量设定。",
    },
    "party": {
        "task_key": "clear_multi_party",
        "live_mode": "multi_party",
        "default_lb_cost": "0",
        "default_pickup": True,
        "default_reselect": True,
        "has_pickup": True,
        "has_reselect": True,
        "has_song_select": False,
        "clear_boost": False,
        "tip": "玩法说明：共同演出 · 组排房间（PARTY），进入多人等候室后持续循环打歌直到手动停止（默认 0 能量不退房，支持 Pickup 选曲与领队重切）。",
    },
}
CLEAR_TASK_TO_PREFIX = {spec["task_key"]: prefix for prefix, spec in CLEAR_MODE_SPECS.items()}


def normalize_task_order(order: Any) -> list[str]:
    """规范化左侧任务队列顺序，保留合法项（并将旧版 clear 展开为三项独立打歌模式）并补全缺失默认任务。"""
    default_order = [k for k, _, _ in TASK_QUEUE_DEFS]
    valid = set(default_order)
    seen: set[str] = set()
    result: list[str] = []
    if isinstance(order, (list, tuple)):
        for raw in order:
            key = str(raw)
            if key == "clear":
                for expanded in ("clear_solo", "clear_multi_grade", "clear_multi_party"):
                    if expanded not in seen:
                        seen.add(expanded)
                        result.append(expanded)
                continue
            if key in valid and key not in seen:
                seen.add(key)
                result.append(key)
    for key in default_order:
        if key not in seen:
            result.append(key)
    return result


def build_task_queue_steps(
    task_order: list[str],
    enabled_tasks: dict[str, bool],
    daily_jobs: list[str],
    clear_args: list[str] | None = None,
    score_args: list[str] | None = None,
    high_low_args: list[str] | None = None,
    fishing_args: list[str] | None = None,
    ap_s_args: list[str] | None = None,
    *,
    clear_solo_args: list[str] | None = None,
    clear_multi_grade_args: list[str] | None = None,
    clear_multi_party_args: list[str] | None = None,
) -> list[tuple[list[str], str]]:
    """按排序后的任务顺序构建串行子命令列表。"""
    order = normalize_task_order(task_order)
    steps: list[tuple[list[str], str]] = []
    for key in order:
        if not enabled_tasks.get(key):
            continue
        if key == "start":
            steps.append((["start"], "启动游戏"))
        elif key == "daily":
            jobs = list(daily_jobs) or [k for k, _, _ in DAILY_JOB_DEFS]
            steps.append((["daily", "--jobs", ",".join(jobs)], "领取奖励"))
        elif key == "clear_solo":
            steps.append(
                (
                    list(clear_solo_args if clear_solo_args is not None else (clear_args or ["run", "--live-mode", "solo", "--until-lb-empty"])),
                    "单人清体力",
                )
            )
        elif key == "clear_multi_grade":
            steps.append(
                (
                    list(clear_multi_grade_args or ["run", "--live-mode", "multi_grade", "--until-lb-empty"]),
                    "多人野排清体力",
                )
            )
        elif key == "clear_multi_party":
            steps.append(
                (
                    list(clear_multi_party_args or ["run", "--live-mode", "multi_party", "--no-until-lb-empty"]),
                    "多人组排打歌",
                )
            )
        elif key == "score":
            steps.append((list(score_args or ["run", "--live-mode", "solo", "--lb-cost", "0", "--no-until-lb-empty"]), "目标刷分"))
        elif key == "ap_s":
            steps.append((list(ap_s_args or ["ap-s"]), "补 AP/S"))
        elif key == "high_low":
            steps.append((list(high_low_args or ["high-low"]), "猜高低"))
        elif key == "fishing":
            steps.append((list(fishing_args or ["fishing", "--stop-hotkey", "none"]), "自动钓鱼"))
    return steps


def _resolve_worker_python() -> str:
    """当界面运行在 pythonw.exe 时，优先返回同目录 python.exe 供后台子进程使用。"""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        cand = exe.with_name("python.exe")
        if cand.is_file():
            return str(cand)
    return str(exe)


def detect_mumu_path(current: str = "") -> str:
    """自动扫描本机 MuMu 模拟器安装目录。"""
    from .device.mumu_ipc import find_dll, resolve_mumu_dir

    resolved = resolve_mumu_dir(current)
    try:
        find_dll(resolved)
        return resolved
    except FileNotFoundError:
        pass
    for cand in (current, *MUMU_PATH_CANDIDATES):
        if not cand:
            continue
        try:
            find_dll(cand)
            return cand
        except FileNotFoundError:
            continue
    try:
        import winreg

        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            for subkey in (
                r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\MuMuPlayer-12.0",
                r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\MuMuPlayer",
                r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\MuMuPlayer-12.0",
                r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\MuMuPlayer",
            ):
                try:
                    with winreg.OpenKey(hive, subkey) as k:
                        loc, _ = winreg.QueryValueEx(k, "InstallLocation")
                        if loc:
                            try:
                                find_dll(str(loc))
                                return str(loc)
                            except FileNotFoundError:
                                parent = str(Path(str(loc)).parent)
                                find_dll(parent)
                                return parent
                except OSError:
                    continue
    except ImportError:
        pass
    return current or r"D:\MuMuPlayer"


class HoloDreamsApp(ctk.CTk):
    def __init__(self, config_path: str | Path = "config.yaml", profile: str | None = None) -> None:
        _set_windows_app_id()
        ctk.set_appearance_mode("Light")
        ctk.set_default_color_theme("blue")
        super().__init__(fg_color=BG_PAGE)

        self.profile_mgr = ProfileManager(
            default_config_path=Path(config_path),
            default_gui_state_path=GUI_STATE_FILE,
        )
        if profile:
            chosen = self.profile_mgr.get_profile(profile) or self.profile_mgr.active_profile()
        elif Path(config_path).name.lower() != "config.yaml":
            # 显式传入了非默认配置文件名（如 -c custom.yaml 或测试临时配置）时，尊重该路径而非覆盖为其他激活方案
            chosen = self.profile_mgr.get_profile("default") or self.profile_mgr.active_profile()
        else:
            chosen = self.profile_mgr.active_profile()
        self.active_profile: ProfileEntry = chosen
        self.config_path = self.active_profile.config_path
        self.gui_state_path = self.active_profile.gui_state_path
        self.cfg: Config = load_config(self.config_path)
        self.gui_state = self._load_gui_state()

        self._update_window_title()
        self.geometry("1160x740")
        self.minsize(980, 620)
        self._window_icon_photo: ImageTk.PhotoImage | None = None
        self._apply_window_icon()

        self._log_queue: queue.Queue[tuple[str, str, str]] = queue.Queue()
        self._worker_proc: subprocess.Popen | None = None
        self._worker_thread: threading.Thread | None = None
        self._stop_requested = threading.Event()
        self._chart_sync_stop = threading.Event()
        self._chart_sync_thread: threading.Thread | None = None
        self._chart_sync_buttons: list[ctk.CTkButton] = []
        self._destroyed = False
        self._preview_ctk_img: ctk.CTkImage | None = None
        self._running = False
        self._active_tab = ""
        self._selected_task = ""
        self._font_cache: dict[tuple[int, str], ctk.CTkFont] = {}
        self._was_minimized = False
        self._restore_alpha_hidden = False
        self._restore_reveal_id: str | None = None
        self._win_brushes_applied = False
        self._toast_frame: ctk.CTkFrame | None = None
        self._toast_label: tk.Label | None = None
        self._toast_after_id: str | None = None
        self._drag_key: str | None = None
        self._drag_moved = False
        self._drag_start_y = 0
        self._drag_start_order: list[str] = []

        self._init_variables()
        self._build_layout()
        self._load_config_into_widgets()
        self._select_top_tab("daily")
        self._select_task("daily")
        self._refresh_daily_summary()
        self._refresh_records_view()
        self._refresh_start_button_label()
        self._install_window_ux_hooks()

        self._hotkey_watcher = GlobalHotkeyWatcher(
            self.cfg.device.stop_hotkey,
            self._schedule_global_stop_hotkey,
        )
        self._hotkey_watcher.start()

        self._log_poll_after_id = self.after(100, self._poll_log_queue)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        hk = normalize_stop_hotkey(self.cfg.device.stop_hotkey)
        hk_tip = f"；游戏前台运行中按 {hk} 可随时停止任务" if hk != "none" else ""
        self._append_log(
            "INFO",
            f"HoloDreams-Auto v{__version__} 已就绪（当前配置方案：{self.active_profile.name}{hk_tip}）。",
        )

    def _update_window_title(self) -> None:
        admin_tag = " [管理员]" if (os.name == "nt" and _is_windows_admin()) else ""
        self.title(f"HoloDreams-Auto v{__version__} [{self.active_profile.name}]{admin_tag} — hololive Dreams 全自动助手")

    # ------------------------------------------------------------ 字体与样式辅助

    def _font(self, size: int = 13, weight: str = "normal") -> ctk.CTkFont:
        cache = getattr(self, "_font_cache", None)
        key = (size, weight)
        if cache is not None and key in cache:
            return cache[key]
        family = "Microsoft YaHei UI" if os.name == "nt" else "Sans"
        f = ctk.CTkFont(family=family, size=size, weight=weight)
        if cache is not None:
            cache[key] = f
        return f

    def _tk_font(self, size: int = 13, weight: str = "normal") -> tuple[str, int, str]:
        """为原生 tk.Label 返回已按窗口 DPI 缩放的像素字号元组，彻底避免高 DPI 下字体发小。"""
        family = "Microsoft YaHei UI" if os.name == "nt" else "Sans"
        try:
            scale = float(self._get_window_scaling())
        except Exception:
            scale = 1.0
        px = max(10, round(size * scale))
        return (family, -px, weight)

    def _apply_window_icon(self) -> None:
        """应用自定义程序图标（标题栏与任务栏）。"""
        try:
            if APP_ICON_PNG.is_file():
                with Image.open(APP_ICON_PNG) as im:
                    self._window_icon_photo = ImageTk.PhotoImage(im.copy())
                self.iconphoto(True, self._window_icon_photo)
        except Exception:
            pass
        try:
            if APP_ICON_ICO.is_file():
                self.iconbitmap(str(APP_ICON_ICO))
        except Exception:
            pass

    def _windows_set_titlebar_icon(self) -> None:
        """覆盖 CustomTkinter 的延迟重设行为，保持自定义程序图标生效。"""
        self._apply_window_icon()

    def _install_window_ux_hooks(self) -> None:
        """安装 Windows 恢复防黑块护盾与全局统一平滑滚轮分发。"""
        self.bind("<Unmap>", self._on_root_unmap, add="+")
        self.bind("<Map>", self._on_root_map, add="+")
        self.bind("<FocusIn>", self._on_root_focus_in, add="+")
        self.bind_all("<MouseWheel>", self._on_global_mousewheel, add="+")
        if os.name == "nt":
            try:
                self.after_idle(self._ensure_windows_tk_brushes)
            except Exception:
                pass

    def _ensure_windows_tk_brushes(self) -> None:
        if self._destroyed or self._win_brushes_applied or os.name != "nt":
            return
        try:
            top_hwnd = ctypes.windll.user32.GetParent(self.winfo_id()) or self.winfo_id()
            child_hwnd = self._page_host.winfo_id() if hasattr(self, "_page_host") else 0
            _install_windows_tk_brushes(int(top_hwnd), int(child_hwnd))
            self._win_brushes_applied = True
        except Exception:
            pass

    def _on_root_unmap(self, event: Any) -> None:
        if getattr(event, "widget", None) is not self:
            return
        try:
            if self.state() == "iconic":
                self._was_minimized = True
                if os.name == "nt" and not self._restore_alpha_hidden:
                    # 最小化时将不透明度暂置 0，恢复首帧完成全部 Canvas 重绘后再瞬间显形，彻底杜绝黑块闪现
                    self.attributes("-alpha", 0.0)
                    self._restore_alpha_hidden = True
        except tk.TclError:
            pass

    def _on_root_map(self, event: Any) -> None:
        if getattr(event, "widget", None) is not self:
            return
        self._ensure_windows_tk_brushes()
        if self._was_minimized or self._restore_alpha_hidden:
            self._was_minimized = False
            try:
                self.update_idletasks()
                if os.name == "nt":
                    hwnd = ctypes.windll.user32.GetParent(self.winfo_id()) or self.winfo_id()
                    _win_redraw_window(int(hwnd))
                if self._restore_reveal_id is not None:
                    self.after_cancel(self._restore_reveal_id)
                self._restore_reveal_id = self.after(24, self._reveal_after_restore)
            except tk.TclError:
                self._reveal_after_restore()

    def _on_root_focus_in(self, event: Any) -> None:
        if getattr(event, "widget", None) is not self:
            return
        if self._restore_alpha_hidden and self._restore_reveal_id is None:
            try:
                if self.state() != "iconic":
                    self._restore_reveal_id = self.after(24, self._reveal_after_restore)
            except tk.TclError:
                self._reveal_after_restore()

    def _reveal_after_restore(self) -> None:
        aid = self._restore_reveal_id
        self._restore_reveal_id = None
        if aid is not None:
            try:
                self.after_cancel(aid)
            except Exception:
                pass
        if self._destroyed:
            return
        try:
            self.update_idletasks()
        except tk.TclError:
            pass
        if self._restore_alpha_hidden:
            self._restore_alpha_hidden = False
            try:
                self.attributes("-alpha", 1.0)
            except tk.TclError:
                pass

    def _on_global_mousewheel(self, event: Any) -> None:
        widget = getattr(event, "widget", None)
        if widget is None:
            return
        # 日志框、记录框、面板画布及原生下拉菜单保持自身滚动行为
        if isinstance(widget, (tk.Text, ctk.CTkScrollbar, ctk.CTkSlider, ctk.CTkTextbox)):
            return
        if hasattr(self, "board_canvas") and widget is self.board_canvas:
            return
        cur: Any = widget
        while cur is not None:
            if isinstance(cur, _SmoothScrollFrame):
                delta = int(getattr(event, "delta", 0))
                if delta:
                    # 每格滚轮（±120）平滑滚动 54px
                    cur.smooth_scroll_by(-delta * (54.0 / 120.0))
                return
            if isinstance(cur, (tk.Text, ctk.CTkTextbox, ctk.CTkScrollableFrame)):
                return
            cur = getattr(cur, "master", None)

    def _show_toast(self, message: str, *, kind: str = "ok", duration_ms: int = 2100) -> None:
        """在窗口底部居中显示非阻塞式轻提示，避免频繁弹窗打断操作节奏。"""
        if self._destroyed:
            return
        palette = {
            "ok": ("#ECFDF5", "#A7F3D0", "#065F46"),
            "info": ("#EFF6FF", "#BFDBFE", "#1E40AF"),
            "warn": ("#FFFBEB", "#FDE68A", "#92400E"),
        }
        bg, border, fg = palette.get(kind, palette["info"])
        try:
            if self._toast_after_id is not None:
                self.after_cancel(self._toast_after_id)
                self._toast_after_id = None
            if self._toast_frame is None or not self._toast_frame.winfo_exists():
                self._toast_frame = ctk.CTkFrame(
                    self,
                    fg_color=bg,
                    border_width=1,
                    border_color=border,
                    corner_radius=16,
                )
                self._toast_label = tk.Label(
                    self._toast_frame,
                    text=message,
                    font=self._tk_font(12, "bold"),
                    bg=bg,
                    fg=fg,
                )
                self._toast_label.pack(padx=16, pady=6)
            else:
                self._toast_frame.configure(fg_color=bg, border_color=border)
                assert self._toast_label is not None
                self._toast_label.configure(text=message, bg=bg, fg=fg)
            self._toast_frame.place(relx=0.5, rely=1.0, y=-18, anchor="s")
            self._toast_frame.lift()
            self._toast_after_id = self.after(duration_ms, self._hide_toast)
        except Exception:
            pass

    def _hide_toast(self) -> None:
        self._toast_after_id = None
        try:
            if self._toast_frame is not None and self._toast_frame.winfo_exists():
                self._toast_frame.place_forget()
        except Exception:
            pass

    @staticmethod
    def _card(parent: Any, **kwargs: Any) -> ctk.CTkFrame:
        return ctk.CTkFrame(
            parent,
            fg_color=BG_CARD,
            corner_radius=8,
            border_width=1,
            border_color=BORDER_LIGHT,
            **kwargs,
        )

    @staticmethod
    def _flat(parent: Any, bg: str = BG_CARD, **kwargs: Any) -> tk.Frame:
        return tk.Frame(parent, bg=bg, highlightthickness=0, bd=0, **kwargs)

    @staticmethod
    def _divider(parent: Any, *, height: int = 1, width: int | None = None, color: str = DIVIDER) -> tk.Frame:
        kw: dict[str, Any] = {"bg": color, "highlightthickness": 0, "bd": 0, "height": height}
        if width is not None:
            kw["width"] = width
        return tk.Frame(parent, **kw)

    def _label(
        self,
        parent: Any,
        text: str = "",
        *,
        size: int = 13,
        weight: str = "normal",
        color: str = TEXT_PRIMARY,
        bg: str = BG_CARD,
        **kwargs: Any,
    ) -> tk.Label:
        return tk.Label(
            parent,
            text=text,
            font=self._tk_font(size, weight),
            fg=color,
            bg=bg,
            bd=0,
            highlightthickness=0,
            **kwargs,
        )

    def _section_header(self, parent: Any, title: str, *, bg: str = BG_CARD, top_pad: int = 10) -> None:
        wrap = self._flat(parent, bg=bg)
        wrap.pack(fill="x", pady=(top_pad, 4))
        wrap.grid_columnconfigure(1, weight=1)
        self._label(wrap, title, size=11, weight="bold", color=TEXT_MUTED, bg=bg).grid(row=0, column=0, padx=(0, 8))
        self._divider(wrap, height=1, color=DIVIDER).grid(row=0, column=1, sticky="ew")

    def _tip_banner(self, parent: Any, text: str, *, pady: tuple[int, int] = (0, 8)) -> tk.Frame:
        """带左侧蓝条的轻提示框，文字宽度随容器自动换行，无多余 CTkCanvas 开销。"""
        outer = tk.Frame(parent, bg=BORDER_TIP, highlightthickness=0, bd=0)
        outer.pack(fill="x", pady=pady)
        inner = tk.Frame(outer, bg=BG_TIP, highlightthickness=0, bd=0)
        inner.pack(fill="x", padx=1, pady=1)
        tk.Frame(inner, bg=ACCENT, width=3, highlightthickness=0, bd=0).pack(side="left", fill="y")
        lbl = tk.Label(
            inner,
            text=text,
            font=self._tk_font(12),
            fg=TEXT_SECONDARY,
            bg=BG_TIP,
            justify="left",
            anchor="w",
            wraplength=300,
            bd=0,
        )
        lbl.pack(side="left", fill="x", expand=True, padx=(9, 10), pady=7)

        def _sync_wrap(ev: Any, _lbl: tk.Label = lbl) -> None:
            w = max(180, int(getattr(ev, "width", 320)) - 24)
            if abs(int(_lbl.cget("wraplength")) - w) >= 6:
                _lbl.configure(wraplength=w)

        inner.bind("<Configure>", _sync_wrap, add="+")
        return outer

    @staticmethod
    def _opt_style() -> dict[str, Any]:
        return {
            "fg_color": BG_SUBTLE,
            "button_color": "#E8EDF5",
            "button_hover_color": "#DCE4F0",
            "text_color": TEXT_PRIMARY,
            "dropdown_fg_color": BG_CARD,
            "dropdown_hover_color": BG_ACTIVE_ROW,
            "dropdown_text_color": TEXT_PRIMARY,
            "corner_radius": 6,
            "height": 30,
        }

    def _entry_style(self) -> dict[str, Any]:
        return {
            "fg_color": BG_CARD,
            "border_color": BORDER_CONTROL,
            "border_width": 1,
            "text_color": TEXT_PRIMARY,
            "placeholder_text_color": TEXT_SUBTLE,
            "corner_radius": 6,
            "height": 30,
            "font": self._font(12),
        }

    def _outline_btn(
        self,
        parent: Any,
        text: str,
        command: Callable[[], None],
        *,
        accent: bool = False,
        height: int = 30,
        width: int | None = None,
        font_size: int = 12,
        bold: bool = False,
    ) -> ctk.CTkButton:
        kw: dict[str, Any] = {
            "text": text,
            "command": command,
            "height": height,
            "corner_radius": 6,
            "fg_color": ACCENT if accent else BG_CARD,
            "hover_color": ACCENT_HOVER if accent else BG_HOVER,
            "text_color": "#FFFFFF" if accent else TEXT_PRIMARY,
            "border_width": 0 if accent else 1,
            "border_color": BORDER_CONTROL,
            "font": self._font(font_size, "bold" if bold else "normal"),
            "cursor": "hand2",
        }
        if width is not None:
            kw["width"] = width
        return ctk.CTkButton(parent, **kw)

    # ------------------------------------------------------------ 变量与持久化状态

    def _init_variables(self) -> None:
        self.var_q_start = ctk.BooleanVar(value=self.gui_state.get("queue_start", True))
        self.var_q_daily = ctk.BooleanVar(value=self.gui_state.get("queue_daily", True))
        q_solo, q_grade, q_party = self._resolve_clear_queue_flags(self.gui_state)
        self.var_q_clear_solo = ctk.BooleanVar(value=q_solo)
        self.var_q_clear_multi_grade = ctk.BooleanVar(value=q_grade)
        self.var_q_clear_multi_party = ctk.BooleanVar(value=q_party)
        self.var_q_score = ctk.BooleanVar(value=self.gui_state.get("queue_score", False))
        self.var_q_ap_s = ctk.BooleanVar(value=self.gui_state.get("queue_ap_s", False))
        self.var_q_high_low = ctk.BooleanVar(value=self.gui_state.get("queue_high_low", False))
        self.var_q_fishing = ctk.BooleanVar(value=self.gui_state.get("queue_fishing", False))
        self.task_order: list[str] = normalize_task_order(self.gui_state.get("task_order"))
        self.queue_vars: dict[str, ctk.BooleanVar] = {
            "start": self.var_q_start,
            "daily": self.var_q_daily,
            "clear_solo": self.var_q_clear_solo,
            "clear_multi_grade": self.var_q_clear_multi_grade,
            "clear_multi_party": self.var_q_clear_multi_party,
            "score": self.var_q_score,
            "ap_s": self.var_q_ap_s,
            "high_low": self.var_q_high_low,
            "fishing": self.var_q_fishing,
        }
        for var in self.queue_vars.values():
            var.trace_add("write", lambda *_: (self._refresh_daily_summary(), self._refresh_start_button_label()))

        saved_jobs = dict(self.gui_state.get("daily_jobs", {}))
        valid_job_keys = {k for k, _, _ in DAILY_JOB_DEFS}
        if any(k not in valid_job_keys for k in saved_jobs):
            saved_jobs.pop("event", None)
        self.daily_job_vars: dict[str, ctk.BooleanVar] = {}
        for key, _label, default in DAILY_JOB_DEFS:
            var = ctk.BooleanVar(value=bool(saved_jobs.get(key, default)))
            var.trace_add("write", lambda *_: self._refresh_daily_summary())
            self.daily_job_vars[key] = var

        post = self.gui_state.get("post_action", "无动作")
        self.var_post_action = ctk.StringVar(value=post if post in POST_ACTION_VALUES else "无动作")
        self.var_debug_log = ctk.BooleanVar(value=False)

        # 设备与全局
        self.var_backend_label = ctk.StringVar(value="MuMu 模拟器 (12/15)")
        self.var_mumu_path = ctk.StringVar(value="")
        self.var_instance = ctk.StringVar(value="0")
        self.var_touch = ctk.StringVar(value=list(TOUCH_LABELS.keys())[0])
        self.var_package = ctk.StringVar(value=list(PACKAGE_LABELS.keys())[0])
        self.var_lang_model = ctk.StringVar(value=list(LANG_MODEL_LABELS.keys())[0])
        self.var_win_title = ctk.StringVar(value="hololive")
        self.var_pc_input = ctk.StringVar(value=list(PC_INPUT_LABELS.keys())[0])
        self.var_pc_keys = ctk.StringVar(value="S,D,F,J,K,L")
        self.var_stop_hotkey = ctk.StringVar(value="F9")
        self._recording_hotkey = False
        self._hotkey_bind_id: str | None = None

        # 三项独立清体力模式参数（solo / grade / party 互不串扰）
        self._clear_vars: dict[str, dict[str, Any]] = {}
        for prefix in CLEAR_MODE_SPECS:
            vals = self._read_clear_mode_defaults(self.gui_state, prefix)
            vmap = {
                "play_method": ctk.StringVar(value=vals["play_method"]),
                "difficulty": ctk.StringVar(value=vals["difficulty"]),
                "song_mode": ctk.StringVar(value=vals["song_mode"]),
                "song_list": ctk.StringVar(value=vals["song_list"]),
                "multi_pickup": ctk.BooleanVar(value=vals["multi_pickup"]),
                "multi_reselect_leader": ctk.BooleanVar(value=vals["multi_reselect_leader"]),
                "lb_cost": ctk.StringVar(value=vals["lb_cost"]),
                "max_plays": ctk.StringVar(value=vals["max_plays"]),
                "target_event_pt": ctk.StringVar(value=vals["target_event_pt"]),
                "target_event_badges": ctk.StringVar(value=vals["target_event_badges"]),
                "lb_refill": ctk.BooleanVar(value=vals["lb_refill"]),
                "refill_limit": ctk.StringVar(value=vals["refill_limit"]),
            }
            self._clear_vars[prefix] = vmap
            for fname, var in vmap.items():
                setattr(self, f"var_{prefix}_{fname}", var)

        # 目标刷分（仅支持个人演出 SOLO，与三项清体力完全隔离）
        self.var_target_score = ctk.StringVar(value="0")
        self.var_score_lb_cost = ctk.StringVar(value=str(self.gui_state.get("score_lb_cost", "0")))
        self.var_score_max_plays = ctk.StringVar(value=str(self.gui_state.get("score_max_plays", "0")))

        default_pm = PLAY_METHOD_TO_LABEL.get(self.cfg.game.play_method, list(PLAY_METHOD_LABELS.keys())[0])
        score_pm = str(self.gui_state.get("score_play_method", default_pm))
        if score_pm not in PLAY_METHOD_LABELS:
            score_pm = default_pm
        self.var_score_play_method = ctk.StringVar(value=score_pm)

        score_diff = str(self.gui_state.get("score_difficulty", (self.cfg.game.difficulty or "expert").upper())).strip().upper()
        if score_diff not in ("EASY", "NORMAL", "HARD", "EXPERT"):
            score_diff = "EXPERT"
        self.var_score_difficulty = ctk.StringVar(value=score_diff)

        score_sm = str(self.gui_state.get("score_song_mode", "当前曲目 (current)"))
        if score_sm not in SONG_MODE_LABELS:
            score_sm = "当前曲目 (current)"
        self.var_score_song_mode = ctk.StringVar(value=score_sm)
        self.var_score_song_list = ctk.StringVar(value=str(self.gui_state.get("score_song_list", "")))

        # 补 AP / S 独立配置（与打歌清体力、目标刷分完全隔离）
        aps_target = str(self.gui_state.get("aps_target", list(AP_S_TARGET_LABELS.keys())[0]))
        if aps_target not in AP_S_TARGET_LABELS:
            aps_target = list(AP_S_TARGET_LABELS.keys())[0]
        self.var_aps_target = ctk.StringVar(value=aps_target)

        aps_diff = str(self.gui_state.get("aps_difficulty", "EXPERT"))
        if aps_diff not in AP_S_DIFFICULTY_LABELS:
            aps_diff = "EXPERT"
        self.var_aps_difficulty = ctk.StringVar(value=aps_diff)
        self.var_aps_retries = ctk.StringVar(value=str(self.gui_state.get("aps_retries", "2")))
        self.var_aps_lb_cost = ctk.StringVar(value=str(self.gui_state.get("aps_lb_cost", "0")))
        self.var_aps_max_plays = ctk.StringVar(value=str(self.gui_state.get("aps_max_plays", "0")))
        aps_pm = str(self.gui_state.get("aps_play_method", default_pm))
        if aps_pm not in PLAY_METHOD_LABELS:
            aps_pm = default_pm
        self.var_aps_play_method = ctk.StringVar(value=aps_pm)
        self.var_aps_use_filter = ctk.BooleanVar(value=bool(self.gui_state.get("aps_use_filter", True)))

        # 小游戏（猜高低 / 自动钓鱼）
        hl_strat = str(self.gui_state.get("high_low_strategy", list(HIGH_LOW_STRATEGY_LABELS.keys())[0]))
        if hl_strat not in HIGH_LOW_STRATEGY_LABELS:
            hl_strat = list(HIGH_LOW_STRATEGY_LABELS.keys())[0]
        self.var_hl_strategy = ctk.StringVar(value=hl_strat)
        self.var_hl_max_coins = ctk.StringVar(value=str(self.gui_state.get("high_low_max_coins", "20000")))
        self.var_hl_auto_nav = ctk.BooleanVar(value=bool(self.gui_state.get("high_low_auto_nav", True)))

        fish_lang = str(self.gui_state.get("fishing_language", "auto"))
        if fish_lang not in FISHING_LANGUAGE_OPTIONS:
            fish_lang = "auto"
        self.var_fish_language = ctk.StringVar(value=fish_lang)
        self.var_fish_catches = ctk.StringVar(value=str(self.gui_state.get("fishing_target_catches", "0")))
        self.var_fish_streak = ctk.StringVar(value=str(self.gui_state.get("fishing_target_streak", "0")))
        self.var_fish_max_sec = ctk.StringVar(value=str(self.gui_state.get("fishing_max_seconds", "0")))
        self.var_fish_lead = ctk.StringVar(value=str(self.gui_state.get("fishing_lead", "0.20")))
        self.var_fish_fps = ctk.StringVar(value=str(self.gui_state.get("fishing_fps", "40")))
        self.var_fish_once = ctk.BooleanVar(value=bool(self.gui_state.get("fishing_once", False)))
        self.var_fish_auto_nav = ctk.BooleanVar(value=bool(self.gui_state.get("fishing_auto_nav", True)))

        # 独立打歌（仅打歌 / 测上限，不加入日常任务队列，完全独立持久化）
        sa_pm = str(self.gui_state.get("standalone_play_method", "看谱打歌（推荐）"))
        if sa_pm not in STANDALONE_METHOD_LABELS:
            sa_pm = "看谱打歌（推荐）"
        self.var_standalone_play_method = ctk.StringVar(value=sa_pm)
        self.var_standalone_song = ctk.StringVar(value=str(self.gui_state.get("standalone_song", "")))
        sa_diff = str(self.gui_state.get("standalone_difficulty", "EXPERT")).strip()
        if sa_diff not in STANDALONE_DIFF_OPTIONS:
            sa_diff = "EXPERT"
        self.var_standalone_difficulty = ctk.StringVar(value=sa_diff)
        self.var_standalone_loop = ctk.BooleanVar(value=bool(self.gui_state.get("standalone_loop", True)))
        self.var_standalone_no_life_guard = ctk.BooleanVar(
            value=bool(self.gui_state.get("standalone_no_life_guard", True))
        )
        chart_off_str = format_chart_offset_ms(float(getattr(self.cfg.play, "chart_offset_ms", 0.0) or 0.0))
        self.var_chart_offset_ms = ctk.StringVar(value=chart_off_str)
        # 兼容别名：统一指向方案级 var_chart_offset_ms
        self.var_standalone_offset_ms = self.var_chart_offset_ms
        self.humanize_vars: dict[str, tuple[ctk.BooleanVar, ctk.StringVar, ctk.StringVar, ctk.StringVar]] = {}
        for _hp in CHART_HUMANIZE_PREFIXES:
            _h_en, _h_cnt, _h_min, _h_max = normalize_chart_humanize_fields(
                self.gui_state.get(f"{_hp}_humanize_enabled", False),
                self.gui_state.get(f"{_hp}_humanize_count", "8"),
                self.gui_state.get(f"{_hp}_humanize_min_ms", "28"),
                self.gui_state.get(f"{_hp}_humanize_max_ms", "42"),
            )
            self.humanize_vars[_hp] = (
                ctk.BooleanVar(value=_h_en),
                ctk.StringVar(value=_h_cnt),
                ctk.StringVar(value=_h_min),
                ctk.StringVar(value=_h_max),
            )

        self.var_note_speed = ctk.StringVar(value=f"{self.cfg.game.note_speed:g}")
        self.var_chart_cache_status = ctk.StringVar(value=self._format_chart_cache_status())
        self.var_offset_ms = ctk.StringVar(value="0")
        self.var_vision_lead = ctk.StringVar(value="22")
        self.var_autotune = ctk.BooleanVar(value=True)

        # 推送通知
        self.var_notify_channel = ctk.StringVar(value="关闭")
        self.var_notify_target = ctk.StringVar(value="")
        self.var_profile_name = ctk.StringVar(value=self.active_profile.name)

    def _resolve_clear_queue_flags(self, st: dict[str, Any]) -> tuple[bool, bool, bool]:
        """解析三项独立清体力任务的勾选状态，兼容旧版 queue_clear 迁移。"""
        if any(k in st for k in ("queue_clear_solo", "queue_clear_multi_grade", "queue_clear_multi_party")):
            return (
                bool(st.get("queue_clear_solo", False)),
                bool(st.get("queue_clear_multi_grade", False)),
                bool(st.get("queue_clear_multi_party", False)),
            )
        if "queue_clear" in st:
            old_q = bool(st.get("queue_clear", True))
            lm = self.cfg.game.live_mode
            return (
                old_q and lm == "solo",
                old_q and lm == "multi_grade",
                old_q and lm == "multi_party",
            )
        lm = self.cfg.game.live_mode
        if lm == "multi_grade":
            return False, True, False
        if lm == "multi_party":
            return False, False, True
        return True, False, False

    def _read_clear_mode_defaults(self, st: dict[str, Any], prefix: str) -> dict[str, Any]:
        """读取指定清体力模式的持久化参数；首次迁移时仅在 cfg.game.live_mode 匹配时从 cfg 继承初值。"""
        spec = CLEAR_MODE_SPECS[prefix]
        cfg = self.cfg
        seed_from_cfg = (f"{prefix}_lb_cost" not in st) and (cfg.game.live_mode == spec["live_mode"])
        default_pm = PLAY_METHOD_TO_LABEL.get(cfg.game.play_method, list(PLAY_METHOD_LABELS.keys())[0])

        pm = str(st.get(f"{prefix}_play_method", default_pm if seed_from_cfg else list(PLAY_METHOD_LABELS.keys())[0]))
        if pm not in PLAY_METHOD_LABELS:
            pm = default_pm

        raw_diff = (
            (cfg.game.difficulty or "expert").upper()
            if seed_from_cfg and f"{prefix}_difficulty" not in st
            else str(st.get(f"{prefix}_difficulty", "EXPERT")).strip().upper()
        )
        if raw_diff not in ("EASY", "NORMAL", "HARD", "EXPERT"):
            raw_diff = "EXPERT"

        raw_sm = (
            SONG_MODE_TO_LABEL.get(cfg.loop.song_mode, "当前曲目 (current)")
            if seed_from_cfg and f"{prefix}_song_mode" not in st
            else str(st.get(f"{prefix}_song_mode", "当前曲目 (current)"))
        )
        if raw_sm not in SONG_MODE_LABELS:
            raw_sm = "当前曲目 (current)"

        if seed_from_cfg and f"{prefix}_song_list" not in st:
            raw_song = cfg.loop.song_list or (cfg.loop.song or "")
        else:
            raw_song = str(st.get(f"{prefix}_song_list", ""))

        if seed_from_cfg and f"{prefix}_lb_cost" not in st:
            if cfg.game.lb_auto:
                raw_lb = "自动（按持有能量）"
            elif cfg.game.lb_cost is None:
                raw_lb = "保持游戏设置"
            else:
                raw_lb = str(cfg.game.lb_cost)
        else:
            raw_lb = str(st.get(f"{prefix}_lb_cost", spec["default_lb_cost"]))

        raw_runs = (
            str(cfg.loop.runs or 0)
            if seed_from_cfg and f"{prefix}_max_plays" not in st
            else str(st.get(f"{prefix}_max_plays", "0"))
        )
        raw_pt = (
            str(cfg.loop.target_event_pt or 0)
            if seed_from_cfg and f"{prefix}_target_event_pt" not in st
            else str(st.get(f"{prefix}_target_event_pt", "0"))
        )
        raw_badges = (
            str(cfg.loop.target_event_badges or 0)
            if seed_from_cfg and f"{prefix}_target_event_badges" not in st
            else str(st.get(f"{prefix}_target_event_badges", "0"))
        )
        raw_refill = (
            bool(cfg.game.lb_refill)
            if seed_from_cfg and f"{prefix}_lb_refill" not in st
            else bool(st.get(f"{prefix}_lb_refill", False))
        )
        raw_refill_limit = (
            str(cfg.game.lb_refill_limit)
            if seed_from_cfg and f"{prefix}_refill_limit" not in st
            else str(st.get(f"{prefix}_refill_limit", "0"))
        )
        raw_pickup = (
            bool(cfg.loop.multi_pickup)
            if seed_from_cfg and f"{prefix}_multi_pickup" not in st
            else bool(st.get(f"{prefix}_multi_pickup", spec["default_pickup"]))
        )
        raw_reselect = bool(st.get(f"{prefix}_multi_reselect_leader", spec["default_reselect"]))
        return {
            "play_method": pm,
            "difficulty": raw_diff,
            "song_mode": raw_sm,
            "song_list": raw_song,
            "multi_pickup": raw_pickup,
            "multi_reselect_leader": raw_reselect,
            "lb_cost": raw_lb,
            "max_plays": raw_runs,
            "target_event_pt": raw_pt,
            "target_event_badges": raw_badges,
            "lb_refill": raw_refill,
            "refill_limit": raw_refill_limit,
        }

    def _default_gui_state(self) -> dict[str, Any]:
        default_pm = list(PLAY_METHOD_LABELS.keys())[0]
        return {
            "queue_start": True,
            "queue_daily": True,
            "queue_score": False,
            "queue_ap_s": False,
            "queue_high_low": False,
            "queue_fishing": False,
            "task_order": [k for k, _, _ in TASK_QUEUE_DEFS],
            "post_action": "无动作",
            "score_lb_cost": "0",
            "score_max_plays": "0",
            "score_play_method": default_pm,
            "score_difficulty": "EXPERT",
            "score_song_mode": "当前曲目 (current)",
            "score_song_list": "",
            "aps_target": list(AP_S_TARGET_LABELS.keys())[0],
            "aps_difficulty": "EXPERT",
            "aps_retries": "2",
            "aps_lb_cost": "0",
            "aps_max_plays": "0",
            "aps_play_method": default_pm,
            "aps_use_filter": True,
            "high_low_strategy": list(HIGH_LOW_STRATEGY_LABELS.keys())[0],
            "high_low_max_coins": "20000",
            "high_low_auto_nav": True,
            "fishing_language": "auto",
            "fishing_target_catches": "0",
            "fishing_target_streak": "0",
            "fishing_max_seconds": "0",
            "fishing_lead": "0.20",
            "fishing_fps": "40",
            "fishing_once": False,
            "fishing_auto_nav": True,
            "standalone_play_method": "看谱打歌（推荐）",
            "standalone_song": "",
            "standalone_difficulty": "EXPERT",
            "standalone_loop": True,
            "standalone_no_life_guard": True,
            "standalone_offset_ms": format_chart_offset_ms(float(getattr(self.cfg.play, "chart_offset_ms", 0.0) or 0.0)),
            "daily_jobs": {k: default for k, _, default in DAILY_JOB_DEFS},
            **{
                k: v
                for hp in CHART_HUMANIZE_PREFIXES
                for k, v in (
                    (f"{hp}_humanize_enabled", False),
                    (f"{hp}_humanize_count", "8"),
                    (f"{hp}_humanize_min_ms", "28"),
                    (f"{hp}_humanize_max_ms", "42"),
                )
            },
        }

    def _load_gui_state(self) -> dict[str, Any]:
        loaded: dict[str, Any] | None = None
        if self.gui_state_path.is_file():
            try:
                raw = json.loads(self.gui_state_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    loaded = raw
            except Exception:
                pass
        st = dict(loaded) if loaded is not None else self._default_gui_state()
        cfg_off = parse_chart_offset_ms(getattr(self.cfg.play, "chart_offset_ms", 0.0))
        if cfg_off is None:
            cfg_off = 0.0
        # 老用户平滑迁移：cfg.play.chart_offset_ms == 0 且旧 gui_state 有非零 standalone_offset_ms 时迁移一次
        if abs(cfg_off) < 1e-9 and loaded is not None and "standalone_offset_ms" in loaded:
            legacy_off = parse_chart_offset_ms(loaded.get("standalone_offset_ms"))
            if legacy_off is not None and abs(legacy_off) >= 1e-9:
                cfg_off = legacy_off
                self.cfg.play.chart_offset_ms = cfg_off
                try:
                    save_config(self.cfg, self.config_path)
                except Exception:
                    pass
        self.cfg.play.chart_offset_ms = cfg_off
        st["standalone_offset_ms"] = format_chart_offset_ms(cfg_off)
        for hp in CHART_HUMANIZE_PREFIXES:
            h_en, h_cnt, h_min, h_max = normalize_chart_humanize_fields(
                st.get(f"{hp}_humanize_enabled", False),
                st.get(f"{hp}_humanize_count", "8"),
                st.get(f"{hp}_humanize_min_ms", "28"),
                st.get(f"{hp}_humanize_max_ms", "42"),
            )
            st[f"{hp}_humanize_enabled"] = h_en
            st[f"{hp}_humanize_count"] = h_cnt
            st[f"{hp}_humanize_min_ms"] = h_min
            st[f"{hp}_humanize_max_ms"] = h_max
        return st

    def _apply_gui_state_to_widgets(self) -> None:
        """将当前配置方案的 ``self.gui_state`` 全部同步回界面控件（切换配置方案时调用）。"""
        st = self.gui_state
        self.var_q_start.set(bool(st.get("queue_start", True)))
        self.var_q_daily.set(bool(st.get("queue_daily", True)))
        q_solo, q_grade, q_party = self._resolve_clear_queue_flags(st)
        self.var_q_clear_solo.set(q_solo)
        self.var_q_clear_multi_grade.set(q_grade)
        self.var_q_clear_multi_party.set(q_party)
        self.var_q_score.set(bool(st.get("queue_score", False)))
        self.var_q_ap_s.set(bool(st.get("queue_ap_s", False)))
        self.var_q_high_low.set(bool(st.get("queue_high_low", False)))
        self.var_q_fishing.set(bool(st.get("queue_fishing", False)))
        self.task_order = normalize_task_order(st.get("task_order"))

        saved_jobs = dict(st.get("daily_jobs", {}))
        for key, _label, default in DAILY_JOB_DEFS:
            self.daily_job_vars[key].set(bool(saved_jobs.get(key, default)))

        post = st.get("post_action", "无动作")
        self.var_post_action.set(post if post in POST_ACTION_VALUES else "无动作")

        for prefix in CLEAR_MODE_SPECS:
            vals = self._read_clear_mode_defaults(st, prefix)
            vmap = self._clear_vars[prefix]
            for fname, val in vals.items():
                vmap[fname].set(val)

        self.var_score_lb_cost.set(str(st.get("score_lb_cost", "0")))
        self.var_score_max_plays.set(str(st.get("score_max_plays", "0")))
        default_pm = PLAY_METHOD_TO_LABEL.get(self.cfg.game.play_method, list(PLAY_METHOD_LABELS.keys())[0])
        score_pm = str(st.get("score_play_method", default_pm))
        self.var_score_play_method.set(score_pm if score_pm in PLAY_METHOD_LABELS else default_pm)
        score_diff = str(st.get("score_difficulty", (self.cfg.game.difficulty or "expert").upper())).strip().upper()
        self.var_score_difficulty.set(score_diff if score_diff in ("EASY", "NORMAL", "HARD", "EXPERT") else "EXPERT")
        score_sm = str(st.get("score_song_mode", "当前曲目 (current)"))
        self.var_score_song_mode.set(score_sm if score_sm in SONG_MODE_LABELS else "当前曲目 (current)")
        self.var_score_song_list.set(str(st.get("score_song_list", "")))

        aps_target = str(st.get("aps_target", list(AP_S_TARGET_LABELS.keys())[0]))
        self.var_aps_target.set(aps_target if aps_target in AP_S_TARGET_LABELS else list(AP_S_TARGET_LABELS.keys())[0])
        aps_diff = str(st.get("aps_difficulty", "EXPERT"))
        self.var_aps_difficulty.set(aps_diff if aps_diff in AP_S_DIFFICULTY_LABELS else "EXPERT")
        self.var_aps_retries.set(str(st.get("aps_retries", "2")))
        self.var_aps_lb_cost.set(str(st.get("aps_lb_cost", "0")))
        self.var_aps_max_plays.set(str(st.get("aps_max_plays", "0")))
        aps_pm = str(st.get("aps_play_method", default_pm))
        self.var_aps_play_method.set(aps_pm if aps_pm in PLAY_METHOD_LABELS else default_pm)
        self.var_aps_use_filter.set(bool(st.get("aps_use_filter", True)))

        hl_strat = str(st.get("high_low_strategy", list(HIGH_LOW_STRATEGY_LABELS.keys())[0]))
        self.var_hl_strategy.set(hl_strat if hl_strat in HIGH_LOW_STRATEGY_LABELS else list(HIGH_LOW_STRATEGY_LABELS.keys())[0])
        self.var_hl_max_coins.set(str(st.get("high_low_max_coins", "20000")))
        self.var_hl_auto_nav.set(bool(st.get("high_low_auto_nav", True)))

        fish_lang = str(st.get("fishing_language", "auto"))
        self.var_fish_language.set(fish_lang if fish_lang in FISHING_LANGUAGE_OPTIONS else "auto")
        self.var_fish_catches.set(str(st.get("fishing_target_catches", "0")))
        self.var_fish_streak.set(str(st.get("fishing_target_streak", "0")))
        self.var_fish_max_sec.set(str(st.get("fishing_max_seconds", "0")))
        self.var_fish_lead.set(str(st.get("fishing_lead", "0.20")))
        self.var_fish_fps.set(str(st.get("fishing_fps", "40")))
        self.var_fish_once.set(bool(st.get("fishing_once", False)))
        self.var_fish_auto_nav.set(bool(st.get("fishing_auto_nav", True)))

        sa_pm = str(st.get("standalone_play_method", "看谱打歌（推荐）"))
        self.var_standalone_play_method.set(sa_pm if sa_pm in STANDALONE_METHOD_LABELS else "看谱打歌（推荐）")
        self.var_standalone_song.set(str(st.get("standalone_song", "")))
        sa_diff = str(st.get("standalone_difficulty", "EXPERT")).strip()
        self.var_standalone_difficulty.set(sa_diff if sa_diff in STANDALONE_DIFF_OPTIONS else "EXPERT")
        self.var_standalone_loop.set(bool(st.get("standalone_loop", True)))
        self.var_standalone_no_life_guard.set(bool(st.get("standalone_no_life_guard", True)))
        self.var_chart_offset_ms.set(
            format_chart_offset_ms(float(getattr(self.cfg.play, "chart_offset_ms", 0.0) or 0.0))
        )
        for hp in CHART_HUMANIZE_PREFIXES:
            h_en, h_cnt, h_min, h_max = normalize_chart_humanize_fields(
                st.get(f"{hp}_humanize_enabled", False),
                st.get(f"{hp}_humanize_count", "8"),
                st.get(f"{hp}_humanize_min_ms", "28"),
                st.get(f"{hp}_humanize_max_ms", "42"),
            )
            v_en, v_cnt, v_min, v_max = self.humanize_vars[hp]
            v_en.set(h_en)
            v_cnt.set(h_cnt)
            v_min.set(h_min)
            v_max.set(h_max)

    def _save_gui_state(self) -> None:
        try:
            self.gui_state_path.parent.mkdir(parents=True, exist_ok=True)
            state: dict[str, Any] = {
                "queue_start": bool(self.var_q_start.get()),
                "queue_daily": bool(self.var_q_daily.get()),
                "queue_clear_solo": bool(self.var_q_clear_solo.get()),
                "queue_clear_multi_grade": bool(self.var_q_clear_multi_grade.get()),
                "queue_clear_multi_party": bool(self.var_q_clear_multi_party.get()),
                "queue_score": bool(self.var_q_score.get()),
                "queue_ap_s": bool(self.var_q_ap_s.get()),
                "queue_high_low": bool(self.var_q_high_low.get()),
                "queue_fishing": bool(self.var_q_fishing.get()),
                "task_order": list(self.task_order),
                "post_action": self.var_post_action.get(),
                "score_lb_cost": self.var_score_lb_cost.get().strip() or "0",
                "score_max_plays": self.var_score_max_plays.get().strip() or "0",
                "score_play_method": self.var_score_play_method.get(),
                "score_difficulty": self.var_score_difficulty.get(),
                "score_song_mode": self.var_score_song_mode.get(),
                "score_song_list": self.var_score_song_list.get().strip(),
                "aps_target": self.var_aps_target.get(),
                "aps_difficulty": self.var_aps_difficulty.get(),
                "aps_retries": self.var_aps_retries.get().strip() or "2",
                "aps_lb_cost": self.var_aps_lb_cost.get().strip() or "0",
                "aps_max_plays": self.var_aps_max_plays.get().strip() or "0",
                "aps_play_method": self.var_aps_play_method.get(),
                "aps_use_filter": bool(self.var_aps_use_filter.get()),
                "high_low_strategy": self.var_hl_strategy.get(),
                "high_low_max_coins": self.var_hl_max_coins.get().strip() or "20000",
                "high_low_auto_nav": bool(self.var_hl_auto_nav.get()),
                "fishing_language": self.var_fish_language.get(),
                "fishing_target_catches": self.var_fish_catches.get().strip() or "0",
                "fishing_target_streak": self.var_fish_streak.get().strip() or "0",
                "fishing_max_seconds": self.var_fish_max_sec.get().strip() or "0",
                "fishing_lead": self.var_fish_lead.get().strip() or "0.20",
                "fishing_fps": self.var_fish_fps.get().strip() or "40",
                "fishing_once": bool(self.var_fish_once.get()),
                "fishing_auto_nav": bool(self.var_fish_auto_nav.get()),
                "standalone_play_method": self.var_standalone_play_method.get(),
                "standalone_song": self.var_standalone_song.get().strip(),
                "standalone_difficulty": self.var_standalone_difficulty.get(),
                "standalone_loop": bool(self.var_standalone_loop.get()),
                "standalone_no_life_guard": bool(self.var_standalone_no_life_guard.get()),
                "standalone_offset_ms": format_chart_offset_ms(
                    float(getattr(self.cfg.play, "chart_offset_ms", 0.0) or 0.0)
                ),
                "daily_jobs": {k: bool(var.get()) for k, var in self.daily_job_vars.items()},
            }
            for prefix in CLEAR_MODE_SPECS:
                vmap = self._clear_vars[prefix]
                state.update(
                    {
                        f"{prefix}_play_method": vmap["play_method"].get(),
                        f"{prefix}_difficulty": vmap["difficulty"].get(),
                        f"{prefix}_song_mode": vmap["song_mode"].get(),
                        f"{prefix}_song_list": vmap["song_list"].get().strip(),
                        f"{prefix}_multi_pickup": bool(vmap["multi_pickup"].get()),
                        f"{prefix}_multi_reselect_leader": bool(vmap["multi_reselect_leader"].get()),
                        f"{prefix}_lb_cost": vmap["lb_cost"].get().strip() or CLEAR_MODE_SPECS[prefix]["default_lb_cost"],
                        f"{prefix}_max_plays": vmap["max_plays"].get().strip() or "0",
                        f"{prefix}_target_event_pt": vmap["target_event_pt"].get().strip() or "0",
                        f"{prefix}_target_event_badges": vmap["target_event_badges"].get().strip() or "0",
                        f"{prefix}_lb_refill": bool(vmap["lb_refill"].get()),
                        f"{prefix}_refill_limit": vmap["refill_limit"].get().strip() or "0",
                    }
                )
            for hp in CHART_HUMANIZE_PREFIXES:
                v_en, v_cnt, v_min, v_max = self.humanize_vars[hp]
                h_en, h_cnt, h_min, h_max = normalize_chart_humanize_fields(
                    v_en.get(), v_cnt.get(), v_min.get(), v_max.get()
                )
                v_cnt.set(h_cnt)
                v_min.set(h_min)
                v_max.set(h_max)
                state[f"{hp}_humanize_enabled"] = h_en
                state[f"{hp}_humanize_count"] = h_cnt
                state[f"{hp}_humanize_min_ms"] = h_min
                state[f"{hp}_humanize_max_ms"] = h_max
            import tempfile

            payload = json.dumps(state, ensure_ascii=False, indent=2).encode("utf-8")
            self.gui_state_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=f"{self.gui_state_path.name}.",
                suffix=".tmp",
                dir=str(self.gui_state_path.parent),
            )
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(payload)
                    fh.flush()
                os.replace(tmp_name, self.gui_state_path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        except Exception:
            pass

    # ------------------------------------------------------------ 顶栏与页面总框架

    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=0)
        self.grid_rowconfigure(2, weight=1)

        # 顶部 MAA / Fluent 风格导航条（白底 + 底部细线 + 选中项蓝色下划线）
        topbar = self._flat(self, bg=BG_CARD, height=48)
        topbar.grid(row=0, column=0, sticky="ew")
        topbar.grid_propagate(False)

        self._tab_buttons: dict[str, tuple[ctk.CTkButton, tk.Frame]] = {}
        tab_wrap = self._flat(topbar, bg=BG_CARD, width=330, height=48)
        tab_wrap.pack(side="left", fill="y", padx=(14, 0))

        for key, label in (
            ("daily", "一键日常"),
            ("tools", "小工具"),
            ("settings", "设置"),
        ):
            holder = self._flat(tab_wrap, bg=BG_CARD, width=98, height=48)
            holder.pack(side="left", fill="y", padx=3)
            holder.pack_propagate(False)
            btn = ctk.CTkButton(
                holder,
                text=label,
                width=98,
                height=42,
                corner_radius=0,
                fg_color="transparent",
                hover_color=BG_HOVER,
                text_color=TEXT_SECONDARY,
                font=self._font(14),
                cursor="hand2",
                command=lambda k=key: self._select_top_tab(k),
            )
            btn.pack(side="top", pady=(2, 0))
            bar = self._flat(holder, bg=BG_CARD, width=98, height=3)
            bar.pack(side="bottom", fill="x")
            self._tab_buttons[key] = (btn, bar)

        # 顶栏中部：多配置方案快速切换与管理
        profile_bar = self._flat(topbar, bg=BG_CARD, height=48)
        profile_bar.pack(side="left", fill="y", padx=(14, 0))
        self._label(profile_bar, "配置", size=12, color=TEXT_MUTED, bg=BG_CARD).pack(
            side="left", padx=(0, 6)
        )
        self.opt_profile = ctk.CTkOptionMenu(
            profile_bar,
            width=148,
            variable=self.var_profile_name,
            values=[p.name for p in self.profile_mgr.list_profiles()],
            command=self._on_profile_selected,
            font=self._font(12),
            dropdown_font=self._font(12),
            **self._opt_style(),
        )
        self.opt_profile.pack(side="left", pady=9)
        self.btn_profile_mgr = self._outline_btn(
            profile_bar,
            "管理",
            self._open_profile_manager,
            width=52,
            height=28,
            font_size=12,
        )
        self.btn_profile_mgr.pack(side="left", padx=(6, 0), pady=9)

        # 顶栏右侧：状态指示 + 平台快速切换
        right_bar = self._flat(topbar, bg=BG_CARD, height=48)
        right_bar.pack(side="right", fill="y", padx=(0, 14))

        self.opt_backend = ctk.CTkOptionMenu(
            right_bar,
            width=155,
            variable=self.var_backend_label,
            values=list(BACKEND_LABELS.keys()),
            command=self._on_backend_changed,
            font=self._font(12),
            dropdown_font=self._font(12),
            **self._opt_style(),
        )
        self.opt_backend.pack(side="right", pady=9)

        self.status_badge = self._label(
            right_bar,
            "● 空闲就绪",
            size=12,
            weight="bold",
            color=SUCCESS,
            bg=BG_CARD,
        )
        self.status_badge.pack(side="right", padx=(0, 14))

        # 顶栏底部 1px 分隔线
        self._divider(self, height=1, color=DIVIDER).grid(row=1, column=0, sticky="ew")

        # 主内容栈容器（原生 tk.Frame 零多余 Canvas）
        self._page_host = self._flat(self, bg=BG_PAGE)
        self._page_host.grid(row=2, column=0, sticky="nsew")
        self._page_host.grid_columnconfigure(0, weight=1)
        self._page_host.grid_rowconfigure(0, weight=1)

        self._pages: dict[str, tk.Frame] = {
            "daily": self._flat(self._page_host, bg=BG_PAGE),
            "tools": self._flat(self._page_host, bg=BG_PAGE),
            "settings": self._flat(self._page_host, bg=BG_PAGE),
        }
        self._build_page_daily(self._pages["daily"])
        self._build_page_tools(self._pages["tools"])
        self._build_page_settings(self._pages["settings"])

    def _select_top_tab(self, key: str) -> None:
        if key == self._active_tab:
            return
        if getattr(self, "_recording_hotkey", False) and key != "settings":
            self._cancel_hotkey_recording()
        self._active_tab = key
        for k, (btn, bar) in self._tab_buttons.items():
            active = k == key
            btn.configure(
                text_color=ACCENT if active else TEXT_SECONDARY,
                font=self._font(14, "bold" if active else "normal"),
            )
            bar.configure(bg=ACCENT if active else BG_CARD)
        for k, frame in self._pages.items():
            if k == key:
                frame.grid(row=0, column=0, sticky="nsew")
            else:
                frame.grid_remove()
        try:
            self.update_idletasks()
        except tk.TclError:
            pass

    # ------------------------------------------------------------ 第 1 页：一键日常（三栏 MAA 风格）

    def _build_page_daily(self, root: tk.Frame) -> None:
        root.grid_columnconfigure(0, weight=0, minsize=254)
        root.grid_columnconfigure(1, weight=1, minsize=365)
        root.grid_columnconfigure(2, weight=1, minsize=315)
        root.grid_rowconfigure(0, weight=1)

        # ==================== 左栏：任务列表 + 底部动作按钮 ====================
        left_col = self._flat(root, bg=BG_PAGE, width=254)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(16, 8), pady=14)
        left_col.grid_propagate(False)
        left_col.grid_columnconfigure(0, weight=1)
        left_col.grid_rowconfigure(0, weight=1)

        task_card = self._card(left_col)
        task_card.grid(row=0, column=0, sticky="nsew")
        task_card.grid_columnconfigure(0, weight=1)
        task_card.grid_rowconfigure(0, weight=1)

        list_wrap = self._flat(task_card, bg=BG_CARD)
        list_wrap.grid(row=0, column=0, sticky="nsew", padx=8, pady=(10, 6))

        self._list_wrap = list_wrap
        self._task_rows: dict[str, tuple[tk.Frame, tk.Frame, tk.Label, tk.Label, tk.Label]] = {}
        self._hovered_task_key: str | None = None
        for key, title, _default in TASK_QUEUE_DEFS:
            row = tk.Frame(list_wrap, bg=BG_CARD, height=38, highlightthickness=0, bd=0, cursor="hand2")

            indicator = tk.Frame(row, bg=BG_CARD, width=3, height=22, highlightthickness=0, bd=0)
            indicator.pack(side="left", padx=(2, 4), pady=7, fill="y")

            grip = self._label(
                row,
                "⋮⋮",
                size=12,
                weight="bold",
                color=TEXT_SUBTLE,
                bg=BG_CARD,
                width=2,
                cursor="fleur",
            )
            grip.pack(side="left", padx=(0, 2))

            cb = ctk.CTkCheckBox(
                row,
                text="",
                variable=self.queue_vars[key],
                width=24,
                height=24,
                checkbox_width=18,
                checkbox_height=18,
                corner_radius=4,
                border_width=1.5,
                fg_color=ACCENT,
                hover_color=ACCENT_HOVER,
                border_color=BORDER_CONTROL,
                bg_color=BG_CARD,
            )
            cb.pack(side="left", padx=(2, 4))

            name_lbl = self._label(
                row,
                title,
                size=13,
                color=TEXT_PRIMARY,
                bg=BG_CARD,
                anchor="w",
                cursor="hand2",
            )
            name_lbl.pack(side="left", fill="both", expand=True, pady=4)

            gear_lbl = self._label(
                row,
                "⚙",
                size=14,
                color=TEXT_SUBTLE,
                bg=BG_CARD,
                width=2,
                cursor="hand2",
            )
            gear_lbl.pack(side="right", padx=(2, 6))

            self._bind_drag_widget(grip, key, select_on_click=False)
            self._bind_drag_widget(name_lbl, key, select_on_click=True)
            self._bind_drag_widget(row, key, select_on_click=True)
            gear_lbl.bind("<Button-1>", lambda _e, k=key: self._select_task(k), add="+")
            for w in (row, indicator, grip, name_lbl, gear_lbl):
                w.bind("<Enter>", lambda _e, k=key: self._on_task_row_hover(k, True), add="+")
                w.bind("<Leave>", lambda _e, k=key: self._on_task_row_hover(k, False), add="+")
            self._task_rows[key] = (row, indicator, grip, name_lbl, gear_lbl)

        self._render_task_rows()

        # 任务卡片底部分段栏：推荐 | 全选 | 清空
        self._divider(task_card, height=1, color=DIVIDER).grid(row=1, column=0, sticky="ew", padx=1)
        footer_bar = self._flat(task_card, bg=BG_CARD, height=36)
        footer_bar.grid(row=2, column=0, sticky="ew", padx=4, pady=3)
        footer_bar.grid_propagate(False)
        for i in range(3):
            footer_bar.grid_columnconfigure(i * 2, weight=1)
        for col, (lbl, cmd) in enumerate(
            (
                ("推荐", self._select_recommended_queue),
                ("全选", lambda: self._set_all_queue(True)),
                ("清空", lambda: self._set_all_queue(False)),
            )
        ):
            if col > 0:
                self._divider(footer_bar, width=1, height=20, color=DIVIDER).grid(
                    row=0, column=col * 2 - 1, sticky="ns", pady=8
                )
            ctk.CTkButton(
                footer_bar,
                text=lbl,
                width=60,
                height=32,
                corner_radius=5,
                fg_color="transparent",
                hover_color=BG_HOVER,
                text_color=TEXT_PRIMARY,
                font=self._font(12),
                cursor="hand2",
                command=cmd,
            ).grid(row=0, column=col * 2, sticky="ew", padx=2)

        # 独立工具入口：独立打歌（仅打歌），严格不加入日常队列
        self._divider(task_card, height=1, color=DIVIDER).grid(row=3, column=0, sticky="ew", padx=1)
        sa_wrap = self._flat(task_card, bg=BG_CARD)
        sa_wrap.grid(row=4, column=0, sticky="ew", padx=8, pady=(6, 8))
        self._label(sa_wrap, "独立工具 · 不入日常队列", size=10, color=TEXT_SUBTLE, bg=BG_CARD).pack(
            anchor="w", padx=4, pady=(0, 3)
        )
        sa_row = tk.Frame(sa_wrap, bg="#F4FAFF", height=36, highlightthickness=1, highlightbackground="#BAE6FD", cursor="hand2")
        sa_row.pack(fill="x")
        sa_row.pack_propagate(False)
        sa_ind = tk.Frame(sa_row, bg=ACCENT, width=3, height=20, highlightthickness=0, bd=0)
        sa_ind.pack(side="left", padx=(2, 6), pady=7, fill="y")
        sa_icon = self._label(sa_row, "♪", size=13, weight="bold", color=ACCENT, bg="#F4FAFF", cursor="hand2")
        sa_icon.pack(side="left", padx=(0, 4))
        sa_lbl = self._label(sa_row, STANDALONE_PLAY_TITLE, size=13, weight="bold", color=TEXT_PRIMARY, bg="#F4FAFF", anchor="w", cursor="hand2")
        sa_lbl.pack(side="left", fill="both", expand=True)
        self._standalone_row_widgets = (sa_row, sa_ind, sa_icon, sa_lbl)
        for w in (sa_row, sa_ind, sa_icon, sa_lbl):
            w.bind("<Button-1>", lambda _e: self._select_task(STANDALONE_PLAY_KEY), add="+")

        # 完成后动作（匹配 MAA 「完成后 | 无动作」）
        after_wrap = self._flat(left_col, bg=BG_PAGE)
        after_wrap.grid(row=1, column=0, sticky="ew", pady=(10, 6))
        after_hdr = self._flat(after_wrap, bg=BG_PAGE, height=18)
        after_hdr.pack(fill="x", pady=(0, 4))
        after_hdr.grid_columnconfigure(0, weight=1)
        after_hdr.grid_columnconfigure(2, weight=1)
        self._divider(after_hdr, height=1, color=DIVIDER).grid(row=0, column=0, sticky="ew")
        self._label(after_hdr, "完成后", size=11, color=TEXT_MUTED, bg=BG_PAGE).grid(
            row=0, column=1, padx=8
        )
        self._divider(after_hdr, height=1, color=DIVIDER).grid(row=0, column=2, sticky="ew")

        ctk.CTkOptionMenu(
            after_wrap,
            variable=self.var_post_action,
            values=POST_ACTION_VALUES,
            font=self._font(12),
            dropdown_font=self._font(12),
            **self._opt_style(),
        ).pack(fill="x")

        # 底部主行动按钮（醒目主色 CTA：开始运行 / 停止任务）
        self.btn_main_start = ctk.CTkButton(
            left_col,
            text="开始运行",
            height=44,
            corner_radius=8,
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            border_width=0,
            text_color="#FFFFFF",
            font=self._font(14, "bold"),
            cursor="hand2",
            command=self._on_main_action_click,
        )
        self.btn_main_start.grid(row=2, column=0, sticky="ew", pady=(8, 0))

        # ==================== 中栏：当前选中任务的详细设置（随点击/齿轮切换） ====================
        mid_card = self._card(root)
        mid_card.grid(row=0, column=1, sticky="nsew", padx=8, pady=14)
        mid_card.grid_columnconfigure(0, weight=1)
        mid_card.grid_rowconfigure(2, weight=1)

        mid_hdr = self._flat(mid_card, bg=BG_CARD)
        mid_hdr.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 9))
        self.lbl_ctx_title = self._label(
            mid_hdr,
            "领取奖励",
            size=15,
            weight="bold",
            color=TEXT_PRIMARY,
            bg=BG_CARD,
        )
        self.lbl_ctx_title.pack(side="left")
        self.btn_run_selected = self._outline_btn(
            mid_hdr,
            "单独运行此项",
            self._run_selected_context_task,
            height=28,
            width=102,
            font_size=12,
        )
        self.btn_run_selected.pack(side="right")

        self._divider(mid_card, height=1, color=DIVIDER).grid(row=1, column=0, sticky="ew", padx=1)

        self._ctx_host = self._flat(mid_card, bg=BG_CARD)
        self._ctx_host.grid(row=2, column=0, sticky="nsew", padx=14, pady=(10, 12))
        self._ctx_host.grid_columnconfigure(0, weight=1)
        self._ctx_host.grid_rowconfigure(0, weight=1)

        self._ctx_panels: dict[str, Any] = {
            "start": self._build_ctx_start(self._ctx_host),
            "daily": self._build_ctx_daily(self._ctx_host),
            "clear_solo": self._build_ctx_clear_mode(self._ctx_host, "solo"),
            "clear_multi_grade": self._build_ctx_clear_mode(self._ctx_host, "grade"),
            "clear_multi_party": self._build_ctx_clear_mode(self._ctx_host, "party"),
            "score": self._build_ctx_score(self._ctx_host),
            "ap_s": self._build_ctx_ap_s(self._ctx_host),
            "high_low": self._build_ctx_high_low(self._ctx_host),
            "fishing": self._build_ctx_fishing(self._ctx_host),
            STANDALONE_PLAY_KEY: self._build_ctx_standalone_play(self._ctx_host),
        }

        # ==================== 右栏：MAA 风格白底彩色运行日志 ====================
        log_card = self._card(root)
        log_card.grid(row=0, column=2, sticky="nsew", padx=(8, 16), pady=14)
        log_card.grid_columnconfigure(0, weight=1)
        log_card.grid_rowconfigure(2, weight=1)

        log_hdr = self._flat(log_card, bg=BG_CARD)
        log_hdr.grid(row=0, column=0, sticky="ew", padx=14, pady=(11, 9))
        self._label(log_hdr, "运行日志", size=14, weight="bold", color=TEXT_PRIMARY, bg=BG_CARD).pack(side="left")

        ctk.CTkButton(
            log_hdr,
            text="清空",
            width=42,
            height=24,
            corner_radius=5,
            fg_color="transparent",
            hover_color=BG_HOVER,
            text_color=TEXT_MUTED,
            font=self._font(11),
            cursor="hand2",
            command=self._clear_log,
        ).pack(side="right", padx=(2, 0))

        ctk.CTkButton(
            log_hdr,
            text="复制",
            width=42,
            height=24,
            corner_radius=5,
            fg_color="transparent",
            hover_color=BG_HOVER,
            text_color=TEXT_MUTED,
            font=self._font(11),
            cursor="hand2",
            command=self._copy_log,
        ).pack(side="right", padx=2)

        ctk.CTkButton(
            log_hdr,
            text="截图目录",
            width=60,
            height=24,
            corner_radius=5,
            fg_color="transparent",
            hover_color=BG_HOVER,
            text_color=TEXT_MUTED,
            font=self._font(11),
            cursor="hand2",
            command=lambda: self._open_folder(ROOT / "debug"),
        ).pack(side="right", padx=2)

        ctk.CTkCheckBox(
            log_hdr,
            text="调试(-v)",
            variable=self.var_debug_log,
            width=72,
            height=22,
            checkbox_width=15,
            checkbox_height=15,
            border_width=1.5,
            fg_color=ACCENT,
            border_color=BORDER_CONTROL,
            text_color=TEXT_MUTED,
            font=self._font(11),
            bg_color=BG_CARD,
        ).pack(side="right", padx=(4, 4))

        self._divider(log_card, height=1, color=DIVIDER).grid(row=1, column=0, sticky="ew", padx=1)

        self.log_box = ctk.CTkTextbox(
            log_card,
            fg_color=BG_CARD,
            border_width=0,
            text_color=TEXT_PRIMARY,
            font=self._font(12),
            wrap="word",
            scrollbar_button_color="#CBD5E1",
            scrollbar_button_hover_color="#94A3B8",
        )
        self.log_box.grid(row=2, column=0, sticky="nsew", padx=8, pady=(6, 8))
        self._init_log_tags()
        self.log_box.configure(state="disabled")

    def _init_log_tags(self) -> None:
        tb = self.log_box._textbox
        tb.tag_config("ts", foreground=TEXT_SUBTLE)
        tb.tag_config("info", foreground=TEXT_PRIMARY)
        tb.tag_config("ok", foreground=SUCCESS)
        tb.tag_config("warn", foreground=WARN)
        tb.tag_config("err", foreground=DANGER)
        tb.tag_config("debug", foreground=TEXT_MUTED)

    def _form_row(
        self,
        parent: Any,
        label: str,
        widget_fn: Callable[[Any], Any],
        hint: str = "",
        *,
        bg: str = BG_CARD,
    ) -> None:
        row = self._flat(parent, bg=bg)
        row.pack(fill="x", pady=4)
        left = self._flat(row, bg=bg)
        left.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self._label(left, label, size=12, color=TEXT_PRIMARY, bg=bg, anchor="w").pack(anchor="w")
        if hint:
            self._label(left, hint, size=11, color=TEXT_MUTED, bg=bg, anchor="w").pack(anchor="w")
        w = widget_fn(row)
        w.pack(side="right")

    def _build_ctx_daily(self, parent: Any) -> tk.Frame:
        panel = self._flat(parent, bg=BG_CARD)
        panel.grid_columnconfigure(0, weight=1)
        panel.grid_rowconfigure(1, weight=1)

        seg_row = self._flat(panel, bg=BG_CARD)
        seg_row.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self._outline_btn(
            seg_row,
            "推荐项",
            lambda: [var.set(default) for (_, _, default), var in zip(DAILY_JOB_DEFS, self.daily_job_vars.values())],
            width=72,
            height=26,
            font_size=11,
        ).pack(side="left", padx=(0, 6))
        self._outline_btn(
            seg_row,
            "全选",
            lambda: [var.set(True) for var in self.daily_job_vars.values()],
            width=58,
            height=26,
            font_size=11,
        ).pack(side="left", padx=(0, 6))
        self._outline_btn(
            seg_row,
            "清空",
            lambda: [var.set(False) for var in self.daily_job_vars.values()],
            width=58,
            height=26,
            font_size=11,
        ).pack(side="left")

        list_box = self._flat(panel, bg=BG_CARD)
        list_box.grid(row=1, column=0, sticky="nsew")
        for key, label, _default in DAILY_JOB_DEFS:
            item_row = self._flat(list_box, bg=BG_CARD)
            item_row.pack(fill="x", pady=4)
            ctk.CTkCheckBox(
                item_row,
                text=label,
                variable=self.daily_job_vars[key],
                checkbox_width=18,
                checkbox_height=18,
                corner_radius=4,
                border_width=1.5,
                fg_color=ACCENT,
                hover_color=ACCENT_HOVER,
                border_color=BORDER_CONTROL,
                text_color=TEXT_PRIMARY,
                font=self._font(12),
                bg_color=BG_CARD,
            ).pack(anchor="w")

        # 队列预览与钻石安全护栏（自适应换行）
        summary_box = ctk.CTkFrame(
            panel,
            fg_color=BG_SUBTLE,
            corner_radius=6,
            border_width=1,
            border_color=BORDER_LIGHT,
        )
        summary_box.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        self._label(
            summary_box,
            "队列摘要与钻石安全护栏",
            size=12,
            weight="bold",
            color=TEXT_PRIMARY,
            bg=BG_SUBTLE,
        ).pack(anchor="w", padx=10, pady=(8, 2))
        self.lbl_daily_summary = self._label(
            summary_box,
            "",
            size=11,
            color=TEXT_SECONDARY,
            bg=BG_SUBTLE,
            justify="left",
            anchor="w",
            wraplength=310,
        )
        self.lbl_daily_summary.pack(fill="x", padx=10, pady=(0, 8))
        summary_box.bind(
            "<Configure>",
            lambda ev: self.lbl_daily_summary.configure(wraplength=max(200, int(getattr(ev, "width", 330)) - 22)),
            add="+",
        )
        return panel

    def _build_ctx_start(self, parent: Any) -> tk.Frame:
        panel = self._flat(parent, bg=BG_CARD)
        self._form_row(
            panel,
            "当前运行平台",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=165,
                variable=self.var_backend_label,
                values=list(BACKEND_LABELS.keys()),
                command=self._on_backend_changed,
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
        )
        self._form_row(
            panel,
            "游戏区服包名",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=165,
                variable=self.var_package,
                values=list(PACKAGE_LABELS.keys()),
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
        )
        self._form_row(
            panel,
            "MuMu 实例编号",
            lambda r: ctk.CTkEntry(r, width=80, textvariable=self.var_instance, **self._entry_style()),
            hint="默认单开填 0",
        )
        self._form_row(
            panel,
            "OCR 语言模型",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=165,
                variable=self.var_lang_model,
                values=list(LANG_MODEL_LABELS.keys()),
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
        )
        btn_row = self._flat(panel, bg=BG_CARD)
        btn_row.pack(fill="x", pady=(14, 0))
        self._outline_btn(btn_row, "测试连接并截图", self.preview_capture_and_switch, width=132).pack(side="left")
        self._outline_btn(
            btn_row, "更多设备设置", lambda: self._select_top_tab("settings"), width=108
        ).pack(side="right")
        return panel

    def _add_common_live_rows(
        self,
        panel: Any,
        *,
        humanize_prefix: str = "solo",
        play_method_var: ctk.StringVar,
        diff_var: ctk.StringVar,
        song_mode_var: ctk.StringVar | None = None,
        song_list_var: ctk.StringVar | None = None,
        multi_pickup_var: ctk.BooleanVar | None = None,
        multi_reselect_leader_var: ctk.BooleanVar | None = None,
        include_pickup: bool = False,
        include_reselect_leader: bool = False,
        include_song_select: bool = True,
    ) -> None:
        """添加打歌共用的执行方式、难度、可选共同演出 Pickup/重切领队与选曲设置行，按模式展示所需项。"""
        self._form_row(
            panel,
            "执行方式",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=210,
                variable=play_method_var,
                values=list(PLAY_METHOD_LABELS.keys()),
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
        )
        self._form_row(
            panel,
            "游戏流速 note_speed",
            lambda r: ctk.CTkEntry(r, width=78, textvariable=self.var_note_speed, **self._entry_style()),
            hint="须与游戏内音符流速一致（如 10.0）",
        )
        self._add_chart_offset_row(panel)
        self._add_chart_humanize_rows(panel, humanize_prefix)
        self._add_chart_sync_row(panel)
        self._form_row(
            panel,
            "乐曲难度",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=110,
                variable=diff_var,
                values=["EASY", "NORMAL", "HARD", "EXPERT"],
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
        )
        if include_pickup and multi_pickup_var is not None:
            pickup_text = (
                "选曲时点 Pickup（关闭按选曲方式）"
                if include_song_select
                else "选曲时点 Pickup（关闭直接确认当前曲目）"
            )
            self._form_row(
                panel,
                "共同演出 Pick",
                lambda r: ctk.CTkCheckBox(
                    r,
                    text=pickup_text,
                    variable=multi_pickup_var,
                    checkbox_width=18,
                    checkbox_height=18,
                    border_width=1.5,
                    fg_color=ACCENT,
                    border_color=BORDER_CONTROL,
                    font=self._font(12),
                    bg_color=BG_CARD,
                ),
            )
        if include_reselect_leader and multi_reselect_leader_var is not None:
            self._form_row(
                panel,
                "多人重切领队",
                lambda r: ctk.CTkCheckBox(
                    r,
                    text="切其他领队再切回（防领队加成Bug）",
                    variable=multi_reselect_leader_var,
                    checkbox_width=18,
                    checkbox_height=18,
                    border_width=1.5,
                    fg_color=ACCENT,
                    border_color=BORDER_CONTROL,
                    font=self._font(12),
                    bg_color=BG_CARD,
                ),
            )
        if include_song_select and song_mode_var is not None and song_list_var is not None:
            self._form_row(
                panel,
                "选曲方式",
                lambda r: ctk.CTkOptionMenu(
                    r,
                    width=155,
                    variable=song_mode_var,
                    values=list(SONG_MODE_LABELS.keys()),
                    font=self._font(12),
                    dropdown_font=self._font(12),
                    **self._opt_style(),
                ),
            )
            self._form_row(
                panel,
                "指定曲名 / 歌单",
                lambda r: ctk.CTkEntry(
                    r,
                    width=165,
                    textvariable=song_list_var,
                    placeholder_text="单曲或逗号歌单，留空按选曲方式",
                    **self._entry_style(),
                ),
            )

    def _build_ctx_clear_mode(self, parent: Any, prefix: str) -> _SmoothScrollFrame:
        spec = CLEAR_MODE_SPECS[prefix]
        vmap = self._clear_vars[prefix]
        panel = _SmoothScrollFrame(parent, bg=BG_CARD)

        self._tip_banner(panel, spec["tip"], pady=(0, 6))
        self._section_header(panel, "演出能量与停止条件", top_pad=4)

        self._form_row(
            panel,
            "使用恢复饮料",
            lambda r: ctk.CTkCheckBox(
                r,
                text="不足时用道具补充（绝不用钻石）",
                variable=vmap["lb_refill"],
                checkbox_width=18,
                checkbox_height=18,
                border_width=1.5,
                fg_color=ACCENT,
                border_color=BORDER_CONTROL,
                font=self._font(12),
                bg_color=BG_CARD,
            ),
        )
        self._form_row(
            panel,
            "补充上限 (演出能量)",
            lambda r: ctk.CTkEntry(r, width=85, textvariable=vmap["refill_limit"], **self._entry_style()),
            hint="0 = 直到饮料用完",
        )
        lb_values = (
            ["0", "1", "2", "3", "5", "10", "自动（按持有能量）", "保持游戏设置"]
            if prefix == "party"
            else ["自动（按持有能量）", "保持游戏设置", "0", "1", "2", "3", "5", "10"]
        )
        self._form_row(
            panel,
            "单局演出能量消耗",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=145,
                variable=vmap["lb_cost"],
                values=lb_values,
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
        )
        self._form_row(
            panel,
            "最多演出局数",
            lambda r: ctk.CTkEntry(r, width=85, textvariable=vmap["max_plays"], **self._entry_style()),
            hint="0 = 直到手动停止" if prefix == "party" else "0 = 直到演出能量耗尽",
        )
        self._form_row(
            panel,
            "目标累计活动Pt",
            lambda r: ctk.CTkEntry(r, width=95, textvariable=vmap["target_event_pt"], **self._entry_style()),
            hint="0 = 不限；达到累计值后停止",
        )
        self._form_row(
            panel,
            "目标持有活动徽章",
            lambda r: ctk.CTkEntry(r, width=95, textvariable=vmap["target_event_badges"], **self._entry_style()),
            hint="0 = 不限；达到持有值后停止",
        )
        self._section_header(panel, "打歌与选曲设置", top_pad=8)
        self._add_common_live_rows(
            panel,
            humanize_prefix=prefix,
            play_method_var=vmap["play_method"],
            diff_var=vmap["difficulty"],
            song_mode_var=vmap["song_mode"],
            song_list_var=vmap["song_list"],
            multi_pickup_var=vmap["multi_pickup"],
            multi_reselect_leader_var=vmap["multi_reselect_leader"],
            include_pickup=spec["has_pickup"],
            include_reselect_leader=spec["has_reselect"],
            include_song_select=spec["has_song_select"],
        )
        return panel

    def _build_ctx_score(self, parent: Any) -> _SmoothScrollFrame:
        panel = _SmoothScrollFrame(parent, bg=BG_CARD)
        self._tip_banner(
            panel,
            "仅支持单人个人演出（SOLO）；打歌至结算页读取 SCORE，低于目标分数自动重刷，达标后停止并通知（默认 0 能量不扣体力）。",
            pady=(0, 6),
        )
        self._section_header(panel, "刷分目标与体力", top_pad=4)

        self._form_row(
            panel,
            "目标单局分数",
            lambda r: ctk.CTkEntry(
                r,
                width=130,
                textvariable=self.var_target_score,
                placeholder_text="例如 2,963,619",
                **self._entry_style(),
            ),
            hint=">= 该分数才停止，支持逗号分隔（0 = 不限）",
        )
        self._form_row(
            panel,
            "单局演出能量消耗",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=145,
                variable=self.var_score_lb_cost,
                values=["0", "保持游戏设置", "自动（按持有能量）", "1", "2", "3", "5", "10"],
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
            hint="默认 0（刷分不扣体力）",
        )
        self._form_row(
            panel,
            "最多兜底局数",
            lambda r: ctk.CTkEntry(r, width=85, textvariable=self.var_score_max_plays, **self._entry_style()),
            hint="0 = 一直刷直到分数达标",
        )
        self._section_header(panel, "打歌与选曲设置", top_pad=8)
        self._add_common_live_rows(
            panel,
            humanize_prefix="score",
            play_method_var=self.var_score_play_method,
            diff_var=self.var_score_difficulty,
            song_mode_var=self.var_score_song_mode,
            song_list_var=self.var_score_song_list,
            include_pickup=False,
            include_reselect_leader=False,
            include_song_select=True,
        )
        return panel

    def _build_ctx_ap_s(self, parent: Any) -> _SmoothScrollFrame:
        panel = _SmoothScrollFrame(parent, bg=BG_CARD)
        self._tip_banner(
            panel,
            "自动扫描个人演出曲目列表的 AP 彩虹圆点与 S/S+ 徽章，缺项自动补打、已达标自动跳过；推荐开启「筛选加速」（默认 0 体力且绝不消耗钻石）。",
            pady=(0, 6),
        )
        self._section_header(panel, "补打目标与筛选", top_pad=4)

        self._form_row(
            panel,
            "补打目标",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=185,
                variable=self.var_aps_target,
                values=list(AP_S_TARGET_LABELS.keys()),
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
        )
        self._form_row(
            panel,
            "目标难度",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=185,
                variable=self.var_aps_difficulty,
                values=list(AP_S_DIFFICULTY_LABELS.keys()),
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
        )
        self._form_row(
            panel,
            "游戏内筛选加速",
            lambda r: ctk.CTkCheckBox(
                r,
                text="使用「未达成AP / 未获得S」过滤",
                variable=self.var_aps_use_filter,
                checkbox_width=18,
                checkbox_height=18,
                border_width=1.5,
                fg_color=ACCENT,
                border_color=BORDER_CONTROL,
                font=self._font(12),
                bg_color=BG_CARD,
            ),
            hint="推荐开启；结束后自动还原筛选",
        )
        self._form_row(
            panel,
            "单曲最多尝试次数",
            lambda r: ctk.CTkEntry(r, width=85, textvariable=self.var_aps_retries, **self._entry_style()),
            hint="默认 2；超过仍未达标则跳过",
        )
        self._form_row(
            panel,
            "单局演出能量消耗",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=145,
                variable=self.var_aps_lb_cost,
                values=["0", "保持游戏设置", "自动（按持有能量）", "1", "2", "3", "5", "10"],
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
            hint="默认 0（补 AP/S 不扣体力）",
        )
        self._form_row(
            panel,
            "最多补打局数",
            lambda r: ctk.CTkEntry(r, width=85, textvariable=self.var_aps_max_plays, **self._entry_style()),
            hint="0 = 扫完全部未达标曲目",
        )
        self._section_header(panel, "打歌与谱面设置", top_pad=8)
        self._form_row(
            panel,
            "执行方式",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=210,
                variable=self.var_aps_play_method,
                values=list(PLAY_METHOD_LABELS.keys()),
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
            hint="补 AP 推荐看谱打歌或实时视觉（AUTO 不计 AP）",
        )
        self._form_row(
            panel,
            "游戏流速 note_speed",
            lambda r: ctk.CTkEntry(r, width=78, textvariable=self.var_note_speed, **self._entry_style()),
            hint="须与游戏内音符流速一致（如 10.0）",
        )
        self._add_chart_offset_row(panel)
        self._add_chart_humanize_rows(panel, "aps")
        self._add_chart_sync_row(panel)
        return panel

    def _build_ctx_high_low(self, parent: Any) -> _SmoothScrollFrame:
        panel = _SmoothScrollFrame(parent, bg=BG_CARD)
        self._tip_banner(
            panel,
            "若尚未进入猜高低界面，开启「自动寻路」后会打开 MAP 前往「电玩巨蛋城 → 游玩区域 → 强欲之牌」并进入开打；支持 MuMu 与 Steam PC。",
            pady=(0, 8),
        )

        self._form_row(
            panel,
            "自动寻路",
            lambda r: ctk.CTkCheckBox(
                r,
                text="不在界面时自动打开地图前往并进入",
                variable=self.var_hl_auto_nav,
                checkbox_width=18,
                checkbox_height=18,
                border_width=1.5,
                fg_color=ACCENT,
                border_color=BORDER_CONTROL,
                font=self._font(12),
                bg_color=BG_CARD,
            ),
        )

        self._form_row(
            panel,
            "策略模式",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=200,
                variable=self.var_hl_strategy,
                values=list(HIGH_LOW_STRATEGY_LABELS.keys()),
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
        )
        self._form_row(
            panel,
            "今日代币上限",
            lambda r: ctk.CTkEntry(r, width=95, textvariable=self.var_hl_max_coins, **self._entry_style()),
            hint="默认 20000；达到上限后自动停止",
        )

        btn_row = self._flat(panel, bg=BG_CARD)
        btn_row.pack(fill="x", pady=(14, 4))
        self._outline_btn(
            btn_row,
            "打开原版独立窗口（仅 Steam PC）",
            lambda: self._open_native_minigame_ui("high_low", "猜高低原版窗口"),
            width=210,
            height=30,
            font_size=12,
        ).pack(side="left")
        return panel

    def _build_ctx_fishing(self, parent: Any) -> _SmoothScrollFrame:
        panel = _SmoothScrollFrame(parent, bg=BG_CARD)
        self._tip_banner(
            panel,
            "若尚未进入钓鱼界面，开启「自动寻路」后会打开 MAP 前往「汽水泡泡海湾 → 菈米的冰天雪堡」并进入开钓；建议使用 MuMu IPC 或 Steam PC。",
            pady=(0, 8),
        )

        self._form_row(
            panel,
            "自动寻路",
            lambda r: ctk.CTkCheckBox(
                r,
                text="不在界面时自动打开地图前往雪堡钓场",
                variable=self.var_fish_auto_nav,
                checkbox_width=18,
                checkbox_height=18,
                border_width=1.5,
                fg_color=ACCENT,
                border_color=BORDER_CONTROL,
                font=self._font(12),
                bg_color=BG_CARD,
            ),
        )

        self._form_row(
            panel,
            "目标钓获数量",
            lambda r: ctk.CTkEntry(r, width=85, textvariable=self.var_fish_catches, **self._entry_style()),
            hint="0 = 不限；确认钓获达到后停止",
        )
        self._form_row(
            panel,
            "目标连续成功数",
            lambda r: ctk.CTkEntry(r, width=85, textvariable=self.var_fish_streak, **self._entry_style()),
            hint="0 = 不限",
        )
        self._form_row(
            panel,
            "最长运行时长 (秒)",
            lambda r: ctk.CTkEntry(r, width=85, textvariable=self.var_fish_max_sec, **self._entry_style()),
            hint="0 = 不限",
        )
        self._form_row(
            panel,
            "刹车提前量 lead (秒)",
            lambda r: ctk.CTkEntry(r, width=85, textvariable=self.var_fish_lead, **self._entry_style()),
            hint="默认 0.20",
        )
        self._form_row(
            panel,
            "识别帧率 (fps)",
            lambda r: ctk.CTkEntry(r, width=85, textvariable=self.var_fish_fps, **self._entry_style()),
            hint="默认 40",
        )
        self._form_row(
            panel,
            "游戏界面语言",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=120,
                variable=self.var_fish_language,
                values=FISHING_LANGUAGE_OPTIONS,
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
        )
        self._form_row(
            panel,
            "单次模式",
            lambda r: ctk.CTkCheckBox(
                r,
                text="只钓一轮（拉扯结束后停止）",
                variable=self.var_fish_once,
                checkbox_width=18,
                checkbox_height=18,
                border_width=1.5,
                fg_color=ACCENT,
                border_color=BORDER_CONTROL,
                font=self._font(12),
                bg_color=BG_CARD,
            ),
        )

        btn_row = self._flat(panel, bg=BG_CARD)
        btn_row.pack(fill="x", pady=(12, 4))
        self._outline_btn(
            btn_row,
            "打开原版独立窗口（仅 Steam PC）",
            lambda: self._open_native_minigame_ui("fishing", "自动钓鱼原版窗口"),
            width=210,
            height=30,
            font_size=12,
        ).pack(side="left")
        return panel

    def _load_local_song_choices(self) -> list[str]:
        cache_dir = self._chart_cache_dir_path()
        idx_path = cache_dir / "song_index.json"
        if not idx_path.is_file():
            return []
        try:
            data = json.loads(idx_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        songs = data.get("songs") if isinstance(data, dict) else None
        if not isinstance(songs, dict):
            return []
        out: list[str] = []
        for mid, info in sorted(songs.items()):
            if not isinstance(info, dict):
                continue
            mid_s = str(mid or "").strip().lower()
            if mid_s.startswith("m") and mid_s[1:].isdigit() and int(mid_s[1:]) >= 9000:
                continue
            titles = info.get("titles") or {}
            primary = str(titles.get("chs") or titles.get("eng") or titles.get("jpn") or mid_s).strip()
            out.append(f"{primary} ({mid_s})")
        return out

    def _build_ctx_standalone_play(self, parent: Any) -> _SmoothScrollFrame:
        panel = _SmoothScrollFrame(parent, bg=BG_CARD)
        self._tip_banner(
            panel,
            "不会点击任何菜单，请在游戏内自行选模式 / 选歌开始（适配分数/技术/错漏/生存比拼与多人房），按停止快捷键随时停止。",
            pady=(0, 6),
        )
        self._section_header(panel, "打歌引擎与曲目", top_pad=4)
        self._form_row(
            panel,
            "打歌方式",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=185,
                variable=self.var_standalone_play_method,
                values=list(STANDALONE_METHOD_LABELS.keys()),
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
            hint="看谱未命中或无谱时自动回退实时视觉",
        )

        def _build_song_picker(r: Any) -> Any:
            box = self._flat(r, bg=BG_CARD)
            choices = self._load_local_song_choices()
            combo = ctk.CTkComboBox(
                box,
                width=210,
                variable=self.var_standalone_song,
                values=choices if choices else [""],
                font=self._font(12),
                dropdown_font=self._font(12),
            )
            combo.pack(side="left", padx=(0, 6))
            self._outline_btn(
                box,
                "清空·自动识曲",
                lambda: self.var_standalone_song.set(""),
                width=96,
                height=28,
                font_size=11,
            ).pack(side="left")
            return box

        self._form_row(
            panel,
            "指定曲目（留空=自动识曲）",
            _build_song_picker,
            hint="输入曲名 / music_id 或下拉选择本地曲库；留空自动 OCR 识曲",
        )
        self._form_row(
            panel,
            "目标难度",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=120,
                variable=self.var_standalone_difficulty,
                values=STANDALONE_DIFF_OPTIONS,
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
            hint="显式难度优先；「自动识别」则从画面提取",
        )
        self._section_header(panel, "待命与精调", top_pad=8)
        self._form_row(
            panel,
            "连续待命",
            lambda r: ctk.CTkCheckBox(
                r,
                text="打完一局自动复位守候下一局",
                variable=self.var_standalone_loop,
                checkbox_width=18,
                checkbox_height=18,
                border_width=1.5,
                fg_color=ACCENT,
                border_color=BORDER_CONTROL,
                font=self._font(12),
                bg_color=BG_CARD,
            ),
        )
        self._form_row(
            panel,
            "无血条守卫",
            lambda r: ctk.CTkCheckBox(
                r,
                text="关闭 No Life 提前停手（适配技术/生存/多人等模式）",
                variable=self.var_standalone_no_life_guard,
                checkbox_width=18,
                checkbox_height=18,
                border_width=1.5,
                fg_color=ACCENT,
                border_color=BORDER_CONTROL,
                font=self._font(12),
                bg_color=BG_CARD,
            ),
        )
        self._form_row(
            panel,
            "游戏流速 note_speed",
            lambda r: ctk.CTkEntry(r, width=78, textvariable=self.var_note_speed, **self._entry_style()),
            hint="须与游戏内音符流速一致（如 10.0）",
        )
        self._add_chart_offset_row(panel)
        self._add_chart_humanize_rows(panel, "standalone")
        self._add_chart_sync_row(panel)

        btn_bar = self._flat(panel, bg=BG_CARD)
        btn_bar.pack(fill="x", pady=(14, 4))
        ctk.CTkButton(
            btn_bar,
            text="♪ 启动独立打歌",
            height=38,
            corner_radius=8,
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            border_width=0,
            text_color="#FFFFFF",
            font=self._font(13, "bold"),
            cursor="hand2",
            command=lambda: self.start_single_command(self._run_args_for_standalone_play(), STANDALONE_PLAY_TITLE),
        ).pack(fill="x")
        return panel

    def _bind_drag_widget(self, widget: Any, key: str, *, select_on_click: bool) -> None:
        widget.bind("<ButtonPress-1>", lambda e, k=key: self._on_task_drag_start(e, k), add="+")
        widget.bind("<B1-Motion>", lambda e, k=key: self._on_task_drag_motion(e, k), add="+")
        widget.bind("<ButtonRelease-1>", lambda e, k=key, sel=select_on_click: self._on_task_drag_end(e, k, sel), add="+")

    def _style_task_row(self, key: str, *, dragging: bool = False) -> None:
        row, indicator, grip, name_lbl, gear_lbl = self._task_rows[key]
        active = key == self._selected_task
        hovered = key == self._hovered_task_key
        if dragging:
            bg = "#DCEEFF"
            ind_bg = ACCENT
            txt_fg = ACCENT
            sub_fg = ACCENT
            font = self._tk_font(13, "bold")
        elif active:
            bg = BG_ACTIVE_ROW
            ind_bg = ACCENT
            txt_fg = ACCENT
            sub_fg = ACCENT
            font = self._tk_font(13, "bold")
        elif hovered:
            bg = BG_HOVER
            ind_bg = BG_HOVER
            txt_fg = TEXT_PRIMARY
            sub_fg = TEXT_SECONDARY
            font = self._tk_font(13)
        else:
            bg = BG_CARD
            ind_bg = BG_CARD
            txt_fg = TEXT_PRIMARY
            sub_fg = TEXT_SUBTLE
            font = self._tk_font(13)
        row.configure(bg=bg, highlightthickness=1 if dragging else 0, highlightbackground=ACCENT)
        indicator.configure(bg=ind_bg)
        grip.configure(bg=bg, fg=sub_fg)
        name_lbl.configure(bg=bg, fg=txt_fg, font=font)
        gear_lbl.configure(bg=bg, fg=sub_fg)
        for child in row.winfo_children():
            if isinstance(child, ctk.CTkCheckBox):
                child.configure(bg_color=bg)

    def _on_task_row_hover(self, key: str, entering: bool) -> None:
        if self._drag_key is not None:
            return
        if entering:
            prev = self._hovered_task_key
            self._hovered_task_key = key
            if prev and prev != key and prev in self._task_rows:
                self._style_task_row(prev)
            self._style_task_row(key)
        else:
            if self._hovered_task_key == key:
                self._hovered_task_key = None
                self._style_task_row(key)

    def _render_task_rows(self) -> None:
        self.task_order = normalize_task_order(self.task_order)
        for row, _ind, _grip, _name_lbl, _gear_lbl in self._task_rows.values():
            row.pack_forget()
        for key in self.task_order:
            row = self._task_rows[key][0]
            row.pack(fill="x", pady=1)
            row.pack_propagate(False)

    def _on_task_drag_start(self, event: Any, key: str) -> None:
        self._drag_key = key
        self._drag_moved = False
        self._drag_start_y = int(getattr(event, "y_root", 0))
        self._drag_start_order = list(self.task_order)

    def _on_task_drag_motion(self, event: Any, key: str) -> None:
        if self._drag_key != key:
            return
        y_root = int(getattr(event, "y_root", self._drag_start_y))
        if not self._drag_moved:
            if abs(y_root - self._drag_start_y) < 6:
                return
            self._drag_moved = True
            self._style_task_row(key, dragging=True)

        cur_idx = self.task_order.index(key)
        swapped = False
        while cur_idx > 0:
            prev_row = self._task_rows[self.task_order[cur_idx - 1]][0]
            mid_y = prev_row.winfo_rooty() + prev_row.winfo_height() * 0.5
            if y_root < mid_y:
                self.task_order[cur_idx], self.task_order[cur_idx - 1] = (
                    self.task_order[cur_idx - 1],
                    self.task_order[cur_idx],
                )
                cur_idx -= 1
                swapped = True
            else:
                break
        while cur_idx < len(self.task_order) - 1:
            next_row = self._task_rows[self.task_order[cur_idx + 1]][0]
            mid_y = next_row.winfo_rooty() + next_row.winfo_height() * 0.5
            if y_root > mid_y:
                self.task_order[cur_idx], self.task_order[cur_idx + 1] = (
                    self.task_order[cur_idx + 1],
                    self.task_order[cur_idx],
                )
                cur_idx += 1
                swapped = True
            else:
                break
        if swapped:
            self._render_task_rows()
            self.update_idletasks()

    def _on_task_drag_end(self, _event: Any, key: str, select_on_click: bool) -> None:
        if self._drag_key != key:
            return
        moved = self._drag_moved
        self._drag_key = None
        self._drag_moved = False
        self._style_task_row(key, dragging=False)
        if not moved and select_on_click:
            self._select_task(key)
        else:
            for k in self._task_rows:
                self._style_task_row(k)
        if moved and self.task_order != self._drag_start_order:
            self._save_gui_state()
            self._refresh_daily_summary()
            seq_txt = " → ".join(TASK_TITLE_MAP.get(k, k) for k in self.task_order)
            self._append_log("INFO", f"已调整任务顺序：{seq_txt}")
            self._show_toast("已保存任务排序", kind="info")

    def _select_task(self, key: str) -> None:
        if key not in self._ctx_panels:
            return
        changed = key != self._selected_task
        self._selected_task = key
        title = STANDALONE_PLAY_TITLE if key == STANDALONE_PLAY_KEY else TASK_TITLE_MAP.get(key, key)
        self.lbl_ctx_title.configure(text=title)
        if hasattr(self, "btn_run_selected"):
            self.btn_run_selected.configure(
                text="启动独立打歌" if key == STANDALONE_PLAY_KEY else "单独运行此项"
            )
        for k in self._task_rows:
            self._style_task_row(k)
        if hasattr(self, "_standalone_row_widgets"):
            sa_row, sa_ind, sa_icon, sa_lbl = self._standalone_row_widgets
            is_sa = key == STANDALONE_PLAY_KEY
            bg = BG_ACTIVE_ROW if is_sa else "#F4FAFF"
            fg = ACCENT if is_sa else TEXT_PRIMARY
            sa_row.configure(bg=bg, highlightbackground=ACCENT if is_sa else "#BAE6FD")
            sa_ind.configure(bg=ACCENT)
            sa_icon.configure(bg=bg, fg=ACCENT)
            sa_lbl.configure(bg=bg, fg=fg)
        if not changed:
            return
        for k, panel in self._ctx_panels.items():
            if k == key:
                panel.grid(row=0, column=0, sticky="nsew")
                if isinstance(panel, _SmoothScrollFrame):
                    panel.scroll_to_top()
                    panel._schedule_sync()
            else:
                panel.grid_remove()
        try:
            self.update_idletasks()
        except tk.TclError:
            pass

    def _refresh_start_button_label(self) -> None:
        if self._running or not hasattr(self, "btn_main_start"):
            return
        n = sum(1 for var in self.queue_vars.values() if var.get())
        txt = f"开始运行（已选 {n} 项）" if n > 0 else "开始运行（未选任务）"
        self.btn_main_start.configure(text=txt)

    def _select_recommended_queue(self) -> None:
        rec = {
            "start": True,
            "daily": True,
            "clear_solo": True,
            "clear_multi_grade": False,
            "clear_multi_party": False,
            "score": False,
            "ap_s": False,
            "high_low": False,
            "fishing": False,
        }
        for k, var in self.queue_vars.items():
            var.set(rec.get(k, False))
        self._show_toast("已勾选推荐日常队列", kind="info")

    def _set_all_queue(self, val: bool) -> None:
        for var in self.queue_vars.values():
            var.set(val)

    def _refresh_daily_summary(self) -> None:
        if not hasattr(self, "lbl_daily_summary"):
            return
        jobs_on = [k for k, var in self.daily_job_vars.items() if var.get()]
        steps = [TASK_TITLE_MAP[k] for k in self.task_order if self.queue_vars[k].get()]
        queue_txt = " → ".join(steps) if steps else "未勾选任何步骤"
        self.lbl_daily_summary.configure(
            text=(
                f"配置方案：{self.active_profile.name}  |  平台：{self.var_backend_label.get()}\n"
                f"连续队列：{queue_txt}\n"
                f"日常启用：{len(jobs_on)}/{len(DAILY_JOB_DEFS)} 项（{', '.join(jobs_on) or '无'}）\n"
                "护栏承诺：商店每周免费礼包（周一 03:00 刷新）仅领「免费」且确认消耗 0 钻石（红色钻石/蓝色钻石），绝不消耗任何钻石。"
            )
        )

    # ------------------------------------------------------------ 第 2 页：小工具（预览与演出统计）

    def _build_page_tools(self, root: tk.Frame) -> None:
        root.grid_columnconfigure(0, weight=0, minsize=240)
        root.grid_columnconfigure(1, weight=1)
        root.grid_rowconfigure(0, weight=1)

        ctrl = self._card(root, width=240)
        ctrl.grid(row=0, column=0, sticky="nsew", padx=(16, 8), pady=14)
        ctrl.grid_propagate(False)
        c_in = self._flat(ctrl, bg=BG_CARD)
        c_in.pack(fill="both", expand=True, padx=14, pady=14)

        self._label(c_in, "实用工具", size=14, weight="bold", color=TEXT_PRIMARY, bg=BG_CARD).pack(
            anchor="w", pady=(0, 10)
        )
        self._outline_btn(
            c_in,
            "自动调面板（Holo成员面板）",
            lambda: (self.tools_seg.set("自动调面板"), self._switch_tools_view("自动调面板")),
            accent=True,
            height=34,
        ).pack(fill="x", pady=4)
        self._outline_btn(
            c_in,
            "演出统计记录",
            lambda: (self.tools_seg.set("演出统计记录"), self._switch_tools_view("演出统计记录")),
            height=34,
        ).pack(fill="x", pady=4)
        self._outline_btn(
            c_in,
            "测试连接并截图",
            lambda: self._run_preview("raw"),
            height=34,
        ).pack(fill="x", pady=4)

        self._divider(c_in, height=1, color=DIVIDER).pack(fill="x", pady=10)
        self._outline_btn(
            c_in,
            "下载韩文 OCR 模型",
            lambda: self.start_single_command_script(
                [_resolve_worker_python(), str(ROOT / "tools" / "fetch_ocr.py"), "--model", "ko_kr"],
                "下载韩文 OCR 模型",
            ),
            height=32,
        ).pack(fill="x", pady=4)

        self.lbl_preview_info = self._label(
            c_in,
            "点击上方按钮可管理 Holo 成员面板、查看演出记录或测试设备连接画面。",
            size=12,
            color=TEXT_MUTED,
            bg=BG_CARD,
            justify="left",
            wraplength=208,
        )
        self.lbl_preview_info.pack(anchor="w", pady=(14, 0))

        # 右侧：视图切换（画面预览 / 演出统计）
        right = self._card(root)
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 16), pady=14)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        r_hdr = self._flat(right, bg=BG_CARD)
        r_hdr.grid(row=0, column=0, sticky="ew", padx=14, pady=(10, 8))

        self.tools_seg = ctk.CTkSegmentedButton(
            r_hdr,
            values=["画面实时预览", "演出统计记录", "自动调面板"],
            command=self._switch_tools_view,
            selected_color=BG_CARD,
            selected_hover_color=BG_CARD,
            unselected_color=BG_SUBTLE,
            unselected_hover_color=BG_HOVER,
            text_color=TEXT_PRIMARY,
            fg_color=BG_SUBTLE,
            font=self._font(12),
            height=28,
        )
        self.tools_seg.set("画面实时预览")
        self.tools_seg.pack(side="left")

        self._outline_btn(r_hdr, "刷新记录", self._refresh_records_view, width=80, height=26, font_size=11).pack(
            side="right"
        )

        self._tools_stack = self._flat(right, bg=BG_CARD)
        self._tools_stack.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))
        self._tools_stack.grid_columnconfigure(0, weight=1)
        self._tools_stack.grid_rowconfigure(0, weight=1)

        self._tools_preview_pane = ctk.CTkFrame(self._tools_stack, fg_color=BG_SUBTLE, corner_radius=6)
        self._tools_preview_pane.grid(row=0, column=0, sticky="nsew")
        self._tools_preview_pane.grid_columnconfigure(0, weight=1)
        self._tools_preview_pane.grid_rowconfigure(0, weight=1)

        self.lbl_preview_image = ctk.CTkLabel(
            self._tools_preview_pane,
            text="尚未截图\n点击左侧「立即截图预览」或「识别当前画面与 OCR」查看",
            font=self._font(13),
            text_color=TEXT_MUTED,
        )
        self.lbl_preview_image.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        self._tools_records_pane = self._flat(self._tools_stack, bg=BG_CARD)
        self._tools_records_pane.grid_columnconfigure(0, weight=1)
        self._tools_records_pane.grid_rowconfigure(1, weight=1)
        self.lbl_records_summary = self._label(
            self._tools_records_pane,
            "本地演出记录",
            size=13,
            weight="bold",
            color=TEXT_PRIMARY,
            bg=BG_CARD,
        )
        self.lbl_records_summary.grid(row=0, column=0, sticky="w", pady=(2, 6))
        self.txt_records = ctk.CTkTextbox(
            self._tools_records_pane,
            fg_color=BG_SUBTLE,
            border_width=1,
            border_color=BORDER_LIGHT,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Consolas", size=12),
        )
        self.txt_records.grid(row=1, column=0, sticky="nsew")

        # 第 3 个视图：Holo 成员面板自动调整（导入 holodori.best 截图 / 剪贴板 / JSON → 可视化核对 → 一键执行）
        self._board_plans: list[Any] = []
        self._board_materials: dict[str, Any] = {}
        self._board_preview_img: Any = None
        self._tools_board_pane = self._flat(self._tools_stack, bg=BG_CARD)
        self._tools_board_pane.grid_columnconfigure(0, weight=1)
        self._tools_board_pane.grid_rowconfigure(2, weight=1)

        b_bar = self._flat(self._tools_board_pane, bg=BG_CARD)
        b_bar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self._outline_btn(b_bar, "复制网页提取脚本", self._board_copy_extractor_js, accent=True, width=132, height=30, font_size=12).pack(side="left", padx=(0, 6))
        self._outline_btn(b_bar, "粘贴网页 JSON", self._board_paste_json, accent=True, width=110, height=30, font_size=12).pack(side="left", padx=(0, 6))
        self._outline_btn(b_bar, "导入 JSON", self._board_import_json, width=84, height=30, font_size=12).pack(side="left", padx=(0, 6))
        self._outline_btn(b_bar, "导出 JSON", self._board_export_json, width=84, height=30, font_size=12).pack(side="left", padx=(0, 6))
        self._outline_btn(b_bar, "导入截图", self._board_import_screenshots, width=74, height=30, font_size=12).pack(side="left", padx=(0, 6))
        self._outline_btn(b_bar, "粘贴截图", self._board_paste_clipboard, width=74, height=30, font_size=12).pack(side="left", padx=(0, 6))
        self._outline_btn(b_bar, "查看校对报告", self._board_show_audit_report, width=96, height=30, font_size=12).pack(side="left", padx=(0, 6))
        self._outline_btn(b_bar, "清空", self._board_clear_plans, width=52, height=30, font_size=12).pack(side="left")

        b_opts = ctk.CTkFrame(self._tools_board_pane, fg_color=BG_SUBTLE, corner_radius=6, border_width=1, border_color=BORDER_LIGHT)
        b_opts.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        self.var_board_fast_path = ctk.BooleanVar(value=True)
        self.var_board_connect = ctk.BooleanVar(value=True)
        self.var_board_skip_matched = ctk.BooleanVar(value=False)
        self.var_board_dry_run = ctk.BooleanVar(value=False)
        self.var_board_reconcile = ctk.BooleanVar(value=False)
        self.var_board_member_override = ctk.StringVar(value="")
        ctk.CTkCheckBox(
            b_opts,
            text="快速路径解锁",
            variable=self.var_board_fast_path,
            font=self._font(12),
            text_color=TEXT_PRIMARY,
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            command=self._refresh_board_plan_list,
        ).pack(side="left", padx=(10, 8), pady=8)
        ctk.CTkCheckBox(
            b_opts,
            text="自动填连结卡",
            variable=self.var_board_connect,
            font=self._font(12),
            text_color=TEXT_PRIMARY,
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
        ).pack(side="left", padx=(0, 8), pady=8)
        ctk.CTkCheckBox(
            b_opts,
            text="余点一致跳过",
            variable=self.var_board_skip_matched,
            font=self._font(12),
            text_color=TEXT_PRIMARY,
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
        ).pack(side="left", padx=(0, 8), pady=8)
        ctk.CTkCheckBox(
            b_opts,
            text="全盘扫描校对",
            variable=self.var_board_reconcile,
            font=self._font(12),
            text_color=TEXT_PRIMARY,
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
        ).pack(side="left", padx=(0, 8), pady=8)
        ctk.CTkCheckBox(
            b_opts,
            text="干跑校验",
            variable=self.var_board_dry_run,
            font=self._font(12),
            text_color=TEXT_PRIMARY,
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
        ).pack(side="left", padx=(0, 8), pady=8)
        ctk.CTkLabel(b_opts, text="成员:", font=self._font(12), text_color=TEXT_SECONDARY).pack(side="left", padx=(2, 4))
        ctk.CTkEntry(
            b_opts,
            textvariable=self.var_board_member_override,
            placeholder_text="留空自动识别",
            width=96,
            height=26,
            font=self._font(12),
        ).pack(side="left", padx=(0, 6), pady=6)
        self._outline_btn(b_opts, "开始自动调面板", self._start_board_apply, accent=True, width=124, height=28, font_size=12).pack(side="right", padx=10, pady=6)

        b_body = ctk.CTkFrame(self._tools_board_pane, fg_color="transparent")
        b_body.grid(row=2, column=0, sticky="nsew")
        b_body.grid_columnconfigure(0, weight=2)
        b_body.grid_columnconfigure(1, weight=3)
        b_body.grid_rowconfigure(0, weight=1)

        self.txt_board_plans = ctk.CTkTextbox(
            b_body,
            fg_color=BG_SUBTLE,
            border_width=1,
            border_color=BORDER_LIGHT,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Consolas", size=12),
        )
        self.txt_board_plans.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.txt_board_plans._textbox.bind("<ButtonRelease-1>", self._on_board_list_click)

        # 右侧区域：无方案时显示推荐用法；导入/粘贴方案后自动切换为交互式成员面板画布（支持选人/缩放/平移/点格编辑）
        self._board_right_host = ctk.CTkFrame(
            b_body, fg_color=BG_SUBTLE, border_width=1, border_color=BORDER_LIGHT, corner_radius=6
        )
        self._board_right_host.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self._board_right_host.grid_columnconfigure(0, weight=1)
        self._board_right_host.grid_rowconfigure(0, weight=1)

        self._board_guide_text = (
            "推荐用法（无需逐个截图，一次导入全部成员）：\n"
            "1. 在浏览器打开 holodori.best 优化结果页\n"
            "   （或到 holodori.best/game-data?tab=shares 拖入 .hdbest）\n"
            "2. 点上方「复制网页提取脚本」→ 浏览器按 F12 → Console 粘贴回车\n"
            "3. 回到这里点「粘贴网页 JSON」，全部成员坐标 100% 精确导入\n"
            "4. 点击「开始自动调面板」（严格 0 钻石安全护栏）\n\n"
            "导入后此处将自动显示交互式成员面板（支持选人、滚轮缩放、拖拽平移与点击调整格子）。"
        )
        self.lbl_board_preview = ctk.CTkLabel(
            self._board_right_host,
            text=self._board_guide_text,
            font=self._font(12),
            text_color=TEXT_MUTED,
            fg_color="transparent",
            corner_radius=6,
            justify="left",
            wraplength=420,
        )
        self.lbl_board_preview.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)

        self._board_editor_pane = ctk.CTkFrame(self._board_right_host, fg_color="transparent")
        self._board_editor_pane.grid_columnconfigure(0, weight=1)
        self._board_editor_pane.grid_rowconfigure(1, weight=1)

        # 顶部控制栏：成员切换 + 缩放/居中 + 画笔模式
        ed_top = ctk.CTkFrame(self._board_editor_pane, fg_color=BG_CARD, corner_radius=6)
        ed_top.grid(row=0, column=0, sticky="ew", padx=6, pady=(6, 4))
        self._board_selected_idx: int = 0
        self.var_board_member_sel = ctk.StringVar(value="")
        self.var_board_brush = ctk.StringVar(value="循环切换")
        self._outline_btn(ed_top, "◀", lambda: self._board_step_member(-1), width=28, height=26, font_size=11).pack(
            side="left", padx=(6, 2), pady=5
        )
        self.opt_board_member = ctk.CTkOptionMenu(
            ed_top,
            variable=self.var_board_member_sel,
            values=["(无成员)"],
            command=self._on_board_member_selected,
            width=195,
            height=26,
            font=self._font(11),
            fg_color=BG_SUBTLE,
            button_color=BORDER_CONTROL,
            button_hover_color=BG_ACTIVE_ROW,
            text_color=TEXT_PRIMARY,
            dropdown_fg_color=BG_CARD,
            dropdown_text_color=TEXT_PRIMARY,
        )
        self.opt_board_member.pack(side="left", padx=2, pady=5)
        self._outline_btn(ed_top, "▶", lambda: self._board_step_member(1), width=28, height=26, font_size=11).pack(
            side="left", padx=(2, 6), pady=5
        )
        self.opt_board_brush = ctk.CTkOptionMenu(
            ed_top,
            variable=self.var_board_brush,
            values=["循环切换", "设为:解锁", "设为:重置", "设为:保留", "设为:未激活"],
            width=102,
            height=26,
            font=self._font(11),
            fg_color=BG_SUBTLE,
            button_color=BORDER_CONTROL,
            button_hover_color=BG_ACTIVE_ROW,
            text_color=TEXT_PRIMARY,
            dropdown_fg_color=BG_CARD,
            dropdown_text_color=TEXT_PRIMARY,
        )
        self.opt_board_brush.pack(side="left", padx=(0, 6), pady=5)
        self._outline_btn(ed_top, "居中", self._board_canvas_reset_view, width=42, height=26, font_size=11).pack(
            side="right", padx=(2, 6), pady=5
        )
        self._outline_btn(ed_top, "+", lambda: self._board_canvas_zoom_by(1.22), width=26, height=26, font_size=12).pack(
            side="right", padx=2, pady=5
        )
        self._outline_btn(ed_top, "−", lambda: self._board_canvas_zoom_by(1 / 1.22), width=26, height=26, font_size=12).pack(
            side="right", padx=2, pady=5
        )
        self._outline_btn(ed_top, "蓝⇄黄", self._board_swap_lr_colors, width=48, height=26, font_size=11).pack(
            side="right", padx=(2, 4), pady=5
        )

        # 交互式画布
        self._board_canvas_zoom: float = 1.0
        self._board_canvas_pan_x: float = 0.0
        self._board_canvas_pan_y: float = 0.0
        self._board_canvas_drag_start: tuple[int, int] | None = None
        self._board_canvas_drag_origin: tuple[float, float] = (0.0, 0.0)
        self._board_canvas_dragged: bool = False
        self._board_canvas_node_pos: dict[tuple[int, int], tuple[float, float, float]] = {}
        self.board_canvas = tk.Canvas(
            self._board_editor_pane,
            bg="#F8FAFC",
            highlightthickness=1,
            highlightbackground=BORDER_LIGHT,
            cursor="hand2",
        )
        self.board_canvas.grid(row=1, column=0, sticky="nsew", padx=6, pady=2)
        self.board_canvas.bind("<Configure>", lambda _e: self._render_board_canvas())
        self.board_canvas.bind("<MouseWheel>", self._on_board_canvas_wheel)
        self.board_canvas.bind("<ButtonPress-1>", self._on_board_canvas_press)
        self.board_canvas.bind("<B1-Motion>", self._on_board_canvas_drag)
        self.board_canvas.bind("<ButtonRelease-1>", self._on_board_canvas_release)
        self.board_canvas.bind("<Button-3>", self._on_board_canvas_right_click)
        self.board_canvas.bind("<Motion>", self._on_board_canvas_motion)

        # 底部图例 + 悬停提示栏
        ed_bot = ctk.CTkFrame(self._board_editor_pane, fg_color=BG_CARD, corner_radius=6)
        ed_bot.grid(row=2, column=0, sticky="ew", padx=6, pady=(2, 6))
        self.lbl_board_canvas_status = ctk.CTkLabel(
            ed_bot,
            text="实心色=真实象限(红/绿/蓝/黄) · 灰心=未激活 ｜ 外绿环=需解锁 · 外红环(×)=需重置 · 金虚环=路径末端",
            font=self._font(11),
            text_color=TEXT_SECONDARY,
            anchor="w",
        )
        self.lbl_board_canvas_status.pack(fill="x", padx=8, pady=4)

        self._refresh_board_plan_list()

    def _switch_tools_view(self, view: str) -> None:
        self._tools_preview_pane.grid_remove()
        self._tools_records_pane.grid_remove()
        self._tools_board_pane.grid_remove()
        if view == "画面实时预览":
            self._tools_preview_pane.grid(row=0, column=0, sticky="nsew")
        elif view == "自动调面板":
            self._tools_board_pane.grid(row=0, column=0, sticky="nsew")
            self._refresh_board_plan_list()
        else:
            self._tools_records_pane.grid(row=0, column=0, sticky="nsew")
            self._refresh_records_view()

    def _refresh_board_plan_list(self) -> None:
        if not hasattr(self, "txt_board_plans"):
            return
        from .board_optimizer import compute_reset_roots, compute_unlock_targets

        fast = bool(self.var_board_fast_path.get()) if hasattr(self, "var_board_fast_path") else True
        lines = []
        if not self._board_plans:
            lines.append("当前未导入任何成员面板方案。")
            lines.append("点击上方「导入网站截图」或「粘贴剪贴板截图」添加。")
        else:
            tot_r = tot_u = tot_rc = tot_uc = tot_cc = 0
            tot_rem_pts = 0
            tot_rem_cnt = 0
            tot_exp_unl_lo = 0
            tot_exp_unl_hi = 0
            tot_exp_unl_cnt = 0
            for idx, m in enumerate(self._board_plans, 1):
                rc = len(compute_reset_roots(m.reset_nodes, kept_nodes=m.target_unlocked or None))
                uc = len(compute_unlock_targets(m.unlock_nodes, fast_path=fast, kept_nodes=m.target_unlocked or None))
                cc_n = len(getattr(m, "connect_cards", None) or [])
                rem_pts = m.expected_points_remaining() if hasattr(m, "expected_points_remaining") else None
                unl_rng = m.expected_unlocked_count_range() if hasattr(m, "expected_unlocked_count_range") else None
                tot_r += len(m.reset_nodes)
                tot_u += len(m.unlock_nodes)
                tot_rc += rc
                tot_uc += uc
                tot_cc += cc_n
                if rem_pts is not None:
                    tot_rem_pts += rem_pts
                    tot_rem_cnt += 1
                if unl_rng is not None:
                    tot_exp_unl_lo += unl_rng[0]
                    tot_exp_unl_hi += unl_rng[1]
                    tot_exp_unl_cnt += 1
                extra_lines = []
                pts_parts = []
                if rem_pts is not None:
                    pts_parts.append(f"预期最终剩余方块(点数): {rem_pts}")
                if unl_rng is not None:
                    lo_u, hi_u = unl_rng
                    u_txt = f"{lo_u}" if lo_u == hi_u else f"{lo_u}~{hi_u}"
                    pts_parts.append(f"预期最终解锁数: {u_txt} 格")
                if pts_parts:
                    extra_lines.append("    " + " | ".join(pts_parts))
                if cc_n:
                    cc_desc = "、".join(
                        f"({c.col},{c.row}){c.card_name or c.resolved_owner() or c.card_id}"
                        for c in m.connect_cards
                    )
                    extra_lines.append(f"    连结卡 ({cc_n}张): {cc_desc}")
                extra_txt = ("\n" + "\n".join(extra_lines)) if extra_lines else ""
                lines.append(
                    f"[{idx}] {m.member or '(未识别成员名，请在上方覆盖填写)'}\n"
                    f"    需重置: {len(m.reset_nodes)} 格（压缩为 {rc} 次分支重置）\n"
                    f"    需解锁: {len(m.unlock_nodes)} 格（压缩为 {uc} 次{'路径' if fast else '逐格'}解锁）{extra_txt}"
                )
            lines.append("-" * 46)
            cc_tail = f" / 连结卡 {tot_cc} 张" if tot_cc else ""
            lines.append(f"合计 {len(self._board_plans)} 位成员：重置 {tot_r} 格({tot_rc}次) / 解锁 {tot_u} 格({tot_uc}次){cc_tail}")
            check_parts = []
            if tot_rem_cnt:
                check_parts.append(f"全员预期剩余方块(点数)合计: {tot_rem_pts}")
            if tot_exp_unl_cnt:
                u_tot_s = f"{tot_exp_unl_lo}" if tot_exp_unl_lo == tot_exp_unl_hi else f"{tot_exp_unl_lo}~{tot_exp_unl_hi}"
                check_parts.append(f"预期总解锁数: {u_tot_s} 格")
            if check_parts:
                lines.append("检查基准：" + " | ".join(check_parts))
            from .board_optimizer import format_board_materials_lines

            mat_lines = format_board_materials_lines(getattr(self, "_board_materials", None))
            if mat_lines:
                lines.append("-" * 46)
                lines.extend(mat_lines)
        self.txt_board_plans.configure(state="normal")
        self.txt_board_plans.delete("1.0", "end")
        self.txt_board_plans.insert("1.0", "\n".join(lines))
        self.txt_board_plans.configure(state="disabled")
        self._sync_board_editor_view()

    def _board_member_label(self, idx: int, m: Any) -> str:
        name = m.member or f"成员#{idx + 1}"
        rem = m.expected_points_remaining() if hasattr(m, "expected_points_remaining") else None
        cc_n = len(getattr(m, "connect_cards", None) or [])
        parts = [f"重{len(m.reset_nodes)}/解{len(m.unlock_nodes)}"]
        if cc_n:
            parts.append(f"卡{cc_n}")
        if rem is not None:
            parts.append(f"余{rem}点")
        return f"[{idx + 1}] {name} ({' · '.join(parts)})"

    def _sync_board_editor_view(self) -> None:
        if not hasattr(self, "_board_editor_pane"):
            return
        if not self._board_plans:
            self._board_editor_pane.grid_remove()
            self.lbl_board_preview.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)
            return
        self.lbl_board_preview.grid_remove()
        self._board_editor_pane.grid(row=0, column=0, sticky="nsew")
        self._board_selected_idx = max(0, min(self._board_selected_idx, len(self._board_plans) - 1))
        labels = [self._board_member_label(i, m) for i, m in enumerate(self._board_plans)]
        self.opt_board_member.configure(values=labels)
        self.var_board_member_sel.set(labels[self._board_selected_idx])
        self._render_board_canvas()

    def _on_board_member_selected(self, choice: str) -> None:
        m = re.match(r"^\[(\d+)\]", str(choice).strip())
        if m:
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(self._board_plans):
                self._board_selected_idx = idx
                self._board_canvas_reset_view()

    def _board_step_member(self, delta: int) -> None:
        if not self._board_plans:
            return
        self._board_selected_idx = (self._board_selected_idx + delta) % len(self._board_plans)
        labels = [self._board_member_label(i, m) for i, m in enumerate(self._board_plans)]
        self.var_board_member_sel.set(labels[self._board_selected_idx])
        self._board_canvas_reset_view()

    def _on_board_list_click(self, event: Any) -> None:
        if not self._board_plans:
            return
        try:
            idx_str = self.txt_board_plans._textbox.index(f"@{event.x},{event.y}")
            line_no = int(idx_str.split(".")[0])
            # 向上最多回溯 2 行找到所属 "[N] 成员名" 标题行
            for ln in range(line_no, max(0, line_no - 3), -1):
                line_txt = self.txt_board_plans._textbox.get(f"{ln}.0", f"{ln}.end").strip()
                m = re.match(r"^\[(\d+)\]", line_txt)
                if m:
                    idx = int(m.group(1)) - 1
                    if 0 <= idx < len(self._board_plans) and idx != self._board_selected_idx:
                        self._board_selected_idx = idx
                        self._sync_board_editor_view()
                    break
        except Exception:
            pass

    def _board_swap_lr_colors(self) -> None:
        if not (0 <= self._board_selected_idx < len(self._board_plans)):
            return
        plan = self._board_plans[self._board_selected_idx]
        cur_left = self._board_arm_color(plan, -1, 0)
        new_left = "yellow" if cur_left == "blue" else "blue"
        new_right = "blue" if new_left == "yellow" else "yellow"
        plan.arm_colors = {"top": "red", "bottom": "green", "left": new_left, "right": new_right}
        self._render_board_canvas()

    @staticmethod
    def _board_arm_color(plan: Any, c: int, r: int) -> str:
        from .board_optimizer import _is_bottom_green_cell, _is_top_red_cell, canonical_member_name

        ac = getattr(plan, "arm_colors", None) or {}
        if _is_top_red_cell(c, r):
            return ac.get("top", "red")
        if _is_bottom_green_cell(c, r):
            return ac.get("bottom", "green")
        # 已知左黄右蓝的常见成员默认极性（有 arm_colors 时优先以网页提取为准）
        _left_yellow_defaults = {
            "Ninomae Ina'nis", "Sakura Miko", "IRyS", "Usada Pekora", "Houshou Marine",
            "Tokino Sora", "Shiori Novella", "Mococo Abyssgard", "Fuwawa Abyssgard",
            "Mori Calliope", "Kureiji Ollie", "Kaela Kovalskia", "Otonose Kanade", "Juufuutei Raden",
        }
        default_left = "yellow" if canonical_member_name(getattr(plan, "member", "")) in _left_yellow_defaults else "blue"
        default_right = "blue" if default_left == "yellow" else "yellow"
        return ac.get("left", default_left) if c < 0 else ac.get("right", default_right)

    def _board_canvas_reset_view(self) -> None:
        self._board_canvas_zoom = 1.0
        self._board_canvas_pan_x = 0.0
        self._board_canvas_pan_y = 0.0
        self._render_board_canvas()

    def _board_canvas_zoom_by(self, factor: float) -> None:
        self._board_canvas_zoom = max(0.55, min(3.2, self._board_canvas_zoom * factor))
        self._render_board_canvas()

    def _on_board_canvas_wheel(self, event: Any) -> None:
        factor = 1.15 if getattr(event, "delta", 0) > 0 else (1.0 / 1.15)
        old_z = self._board_canvas_zoom
        new_z = max(0.55, min(3.2, old_z * factor))
        if abs(new_z - old_z) < 1e-4:
            return
        cw = max(1, self.board_canvas.winfo_width())
        ch = max(1, self.board_canvas.winfo_height())
        # 以鼠标位置为中心缩放
        mx = event.x - cw / 2.0
        my = event.y - ch / 2.0
        ratio = new_z / old_z
        self._board_canvas_pan_x = mx - (mx - self._board_canvas_pan_x) * ratio
        self._board_canvas_pan_y = my - (my - self._board_canvas_pan_y) * ratio
        self._board_canvas_zoom = new_z
        self._render_board_canvas()

    def _board_hit_test_cell(self, x: float, y: float) -> tuple[int, int] | None:
        best: tuple[int, int] | None = None
        best_d2 = 1e18
        for cell, (cx, cy, rad) in self._board_canvas_node_pos.items():
            d2 = (x - cx) ** 2 + (y - cy) ** 2
            hit_r = max(rad + 3.0, 9.0)
            if d2 <= hit_r * hit_r and d2 < best_d2:
                best_d2 = d2
                best = cell
        return best

    def _on_board_canvas_press(self, event: Any) -> None:
        self._board_canvas_drag_start = (event.x, event.y)
        self._board_canvas_drag_origin = (self._board_canvas_pan_x, self._board_canvas_pan_y)
        self._board_canvas_dragged = False

    def _on_board_canvas_drag(self, event: Any) -> None:
        if self._board_canvas_drag_start is None:
            return
        dx = event.x - self._board_canvas_drag_start[0]
        dy = event.y - self._board_canvas_drag_start[1]
        if not self._board_canvas_dragged and (dx * dx + dy * dy) < 25:
            return
        self._board_canvas_dragged = True
        self._board_canvas_pan_x = self._board_canvas_drag_origin[0] + dx
        self._board_canvas_pan_y = self._board_canvas_drag_origin[1] + dy
        self._render_board_canvas()

    def _on_board_canvas_release(self, event: Any) -> None:
        was_dragged = self._board_canvas_dragged
        self._board_canvas_drag_start = None
        self._board_canvas_dragged = False
        if was_dragged or not self._board_plans:
            return
        cell = self._board_hit_test_cell(event.x, event.y)
        if cell is None or cell == (0, 0):
            return
        brush_map = {
            "循环切换": "cycle",
            "设为:解锁": "unlock",
            "设为:重置": "reset",
            "设为:保留": "kept",
            "设为:未激活": "locked",
        }
        mode = brush_map.get(self.var_board_brush.get(), "cycle")
        self._apply_board_cell_edit(cell, mode)

    def _on_board_canvas_right_click(self, event: Any) -> None:
        if not self._board_plans:
            return
        cell = self._board_hit_test_cell(event.x, event.y)
        if cell is None or cell == (0, 0):
            return
        # 右键快捷清空该格的重置/解锁标记（切回未激活）
        self._apply_board_cell_edit(cell, "locked")

    def _apply_board_cell_edit(self, cell: tuple[int, int], mode: str) -> None:
        if not (0 <= self._board_selected_idx < len(self._board_plans)):
            return
        from .board_optimizer import set_board_node_state

        plan = self._board_plans[self._board_selected_idx]
        new_state = set_board_node_state(plan, cell, mode)
        state_cn = {"unlock": "需解锁", "reset": "需重置", "kept": "保留已激活", "locked": "未激活", "origin": "原点"}
        self._refresh_board_plan_list()
        if hasattr(self, "lbl_board_canvas_status"):
            self.lbl_board_canvas_status.configure(
                text=f"已调整 {plan.member} 格 ({cell[0]},{cell[1]}) → {state_cn.get(new_state, new_state)} ｜ 左键编辑 · 右键清除 · 滚轮缩放 · 拖动平移"
            )

    def _on_board_canvas_motion(self, event: Any) -> None:
        if not (0 <= self._board_selected_idx < len(self._board_plans)):
            return
        cell = self._board_hit_test_cell(event.x, event.y)
        if cell is None or cell == getattr(self, "_board_hover_cell", None):
            return
        self._board_hover_cell = cell
        from .board_optimizer import (
            _CONNECT_SLOT_CELLS,
            compute_reset_roots,
            compute_unlock_targets,
            get_board_node_state,
        )

        plan = self._board_plans[self._board_selected_idx]
        c, r = cell
        st = get_board_node_state(plan, cell)
        state_cn = {"origin": "中心原点", "unlock": "需解锁", "reset": "需重置", "kept": "保留已激活", "locked": "未激活"}
        if cell == (0, 0):
            quad = "中心起点"
        elif cell in _CONNECT_SLOT_CELLS:
            quad = "连结槽"
        else:
            ac = self._board_arm_color(plan, c, r)
            quad_map = {"red": "上红·领队", "green": "下绿·全体", "blue": "蓝·成员效果", "yellow": "黄·乐曲加成"}
            side_prefix = "" if ac in ("red", "green") else ("左" if c < 0 else "右")
            quad = f"{side_prefix}{quad_map.get(ac, ac)}"
        fast = bool(self.var_board_fast_path.get()) if hasattr(self, "var_board_fast_path") else True
        cache_key = (self._board_selected_idx, fast)
        if getattr(self, "_board_cached_key", None) == cache_key and hasattr(self, "_board_cached_roots") and hasattr(self, "_board_cached_tips"):
            roots = self._board_cached_roots
            tips = self._board_cached_tips
        else:
            roots = set(compute_reset_roots(plan.reset_nodes, kept_nodes=plan.target_unlocked or None))
            tips = set(compute_unlock_targets(plan.unlock_nodes, fast_path=fast, kept_nodes=plan.target_unlocked or None))
            self._board_cached_roots = roots
            self._board_cached_tips = tips
            self._board_cached_key = cache_key
        extra = " ⚡实际点击(路径末端)" if cell in tips else (" ✂实际点击(分支重置根)" if cell in roots else "")
        cc_map = {(cc.col, cc.row): cc for cc in (getattr(plan, "connect_cards", None) or [])}
        if cell in cc_map:
            cc = cc_map[cell]
            owner = cc.resolved_owner()
            cc_label = f"{cc.card_name or cc.card_id}" + (f" [{owner}]" if owner else "")
            extra += f" ◆连结卡:{cc_label}"
        self.lbl_board_canvas_status.configure(
            text=f"({c},{r}) {quad} · {state_cn.get(st, st)}{extra} ｜ 左键编辑 · 右键清除 · 滚轮缩放 · 拖动平移"
        )

    def _render_board_canvas(self) -> None:
        if not hasattr(self, "board_canvas") or not (0 <= self._board_selected_idx < len(self._board_plans)):
            return
        from .board_optimizer import (
            STANDARD_BOARD_CELLS,
            _CONNECT_SLOT_CELLS,
            _is_bottom_green_cell,
            _is_top_red_cell,
            compute_reset_roots,
            compute_unlock_targets,
            get_board_node_state,
        )

        cv = self.board_canvas
        cv.delete("all")
        self._board_canvas_node_pos.clear()
        self._board_hover_cell = None

        cw = max(240, cv.winfo_width())
        ch = max(200, cv.winfo_height())
        plan = self._board_plans[self._board_selected_idx]
        fast = bool(self.var_board_fast_path.get()) if hasattr(self, "var_board_fast_path") else True
        all_cells = set(STANDARD_BOARD_CELLS) | set(plan.reset_nodes) | set(plan.unlock_nodes) | set(plan.target_unlocked)
        reset_roots = set(compute_reset_roots(plan.reset_nodes, kept_nodes=plan.target_unlocked or None))
        unlock_tips = set(compute_unlock_targets(plan.unlock_nodes, fast_path=fast, kept_nodes=plan.target_unlocked or None))
        self._board_cached_roots = reset_roots
        self._board_cached_tips = unlock_tips
        self._board_cached_key = (self._board_selected_idx, fast)

        min_c = min(c for c, _ in all_cells)
        max_c = max(c for c, _ in all_cells)
        min_r = min(r for _, r in all_cells)
        max_r = max(r for _, r in all_cells)
        span_c = max(1, max_c - min_c + 2)
        span_r = max(1, max_r - min_r + 2)
        base_step = min((cw - 24) / span_c, (ch - 24) / span_r)
        step = max(8.0, base_step * self._board_canvas_zoom)
        rad = max(3.5, step * 0.36)
        mid_c = (min_c + max_c) / 2.0
        mid_r = (min_r + max_r) / 2.0
        ox = cw / 2.0 + self._board_canvas_pan_x - mid_c * step
        oy = ch / 2.0 + self._board_canvas_pan_y - mid_r * step

        # 1. 背景四象限水印文字 + 节点连线
        cv.create_text(
            ox, oy - 3.5 * step, text="领队效果区", fill="#FECACA", font=("Microsoft YaHei UI", max(8, int(step * 0.45)), "bold")
        )
        cv.create_text(
            ox, oy + 4.5 * step, text="全体效果区", fill="#BBF7D0", font=("Microsoft YaHei UI", max(8, int(step * 0.45)), "bold")
        )
        for c, r in all_cells:
            x1, y1 = ox + c * step, oy + r * step
            for dx, dy in ((1, 0), (0, 1)):
                nb = (c + dx, r + dy)
                if nb in all_cells:
                    x2, y2 = ox + nb[0] * step, oy + nb[1] * step
                    cv.create_line(x1, y1, x2, y2, fill="#CBD5E1", width=max(1, int(step * 0.08)))

        # 2. 逐格绘制节点：节点本身严格还原游戏真实四象限颜色（实心红/绿/蓝/黄；未激活为灰心+彩色边），
        #    「需解锁 / 需重置」标记只画在圆外分离细环上，绝不把蓝色/黄色/红色节点染成一片绿！
        palette_active = {
            "red": ("#EF4444", "#B91C1C"),
            "green": ("#10B981", "#047857"),
            "blue": ("#3B82F6", "#1D4ED8"),
            "yellow": ("#F59E0B", "#B45309"),
        }
        palette_unlock = {
            "red": ("#F87171", "#DC2626"),
            "green": ("#34D399", "#059669"),
            "blue": ("#60A5FA", "#2563EB"),
            "yellow": ("#FBBF24", "#D97706"),
        }
        palette_locked_ring = {
            "red": "#FCA5A5",
            "green": "#86EFAC",
            "blue": "#93C5FD",
            "yellow": "#FCD34D",
        }
        cc_slots = {(cc.col, cc.row): cc for cc in (getattr(plan, "connect_cards", None) or [])}
        for cell in sorted(all_cells, key=lambda p: (p[1], p[0])):
            c, r = cell
            cx, cy = ox + c * step, oy + r * step
            self._board_canvas_node_pos[cell] = (cx, cy, rad)
            st = get_board_node_state(plan, cell)
            is_sock = cell in _CONNECT_SLOT_CELLS and cell != (0, 0)
            has_cc = cell in cc_slots
            arm_col = self._board_arm_color(plan, c, r)

            if cell == (0, 0):
                fill, outline, lw = ("#7C3AED", "#F59E0B", 2.2) if has_cc else ("#6366F1", "#312E81", 2.0)
            elif is_sock:
                if has_cc:
                    fill, outline, lw = "#8B5CF6", "#F59E0B", 2.2
                elif st in ("kept", "unlock"):
                    fill, outline, lw = "#A855F7", "#6B21A8", 2.0
                elif st == "reset":
                    fill, outline, lw = "#A855F7", "#DC2626", 2.0
                else:
                    fill, outline, lw = "#F3E8FF", "#A855F7", 1.5
            elif st == "kept":
                fill, outline = palette_active.get(arm_col, ("#3B82F6", "#1D4ED8"))
                lw = 1.6
            elif st == "unlock":
                # 需解锁：保持醒目的实心象限原色（蓝/黄/红/绿），仅在圆外加分离绿环标示“计划解锁”
                fill, outline = palette_unlock.get(arm_col, ("#60A5FA", "#2563EB"))
                lw = 1.6
            elif st == "reset":
                # 需重置：保持象限原色 + 白色 ×，圆外加红环标示“计划重置”
                fill, outline = palette_active.get(arm_col, ("#3B82F6", "#1D4ED8"))
                lw = 1.6
            else:
                if is_sock:
                    fill, outline, lw = ("#8B5CF6", "#F59E0B", 2.2) if has_cc else ("#F3E8FF", "#A855F7", 1.5)
                else:
                    # 未激活：与游戏内一致的灰白圆心 + 对应象限彩色描边
                    fill = "#E2E8F0"
                    outline = palette_locked_ring.get(arm_col, "#94A3B8")
                    lw = 1.4

            # 先画分离外环（在节点圆之外，不压住节点本色）
            if st == "unlock":
                hr = rad + max(2.2, step * 0.12)
                ring_col = "#CA8A04" if cell in unlock_tips else "#22C55E"
                ring_dash = (4, 2) if cell in unlock_tips else ()
                cv.create_oval(
                    cx - hr, cy - hr, cx + hr, cy + hr,
                    outline=ring_col, width=max(1.8, step * 0.10), dash=ring_dash,
                )
            elif st == "reset":
                hr = rad + max(2.2, step * 0.12)
                ring_col = "#EA580C" if cell in reset_roots else "#DC2626"
                ring_dash = (4, 2) if cell in reset_roots else ()
                cv.create_oval(
                    cx - hr, cy - hr, cx + hr, cy + hr,
                    outline=ring_col, width=max(1.8, step * 0.10), dash=ring_dash,
                )

            if is_sock or cell == (0, 0):
                cv.create_rectangle(cx - rad, cy - rad, cx + rad, cy + rad, fill=fill, outline=outline, width=lw)
            else:
                cv.create_oval(cx - rad, cy - rad, cx + rad, cy + rad, fill=fill, outline=outline, width=lw)

            if st == "reset" and rad >= 4.2:
                d = rad * 0.45
                cv.create_line(cx - d, cy - d, cx + d, cy + d, fill="#FFFFFF", width=max(1.6, rad * 0.28))
                cv.create_line(cx - d, cy + d, cx + d, cy - d, fill="#FFFFFF", width=max(1.6, rad * 0.28))
            elif cell == (0, 0) and rad >= 5.0:
                cv.create_text(cx, cy, text="◆" if has_cc else "★", fill="#FEF08A" if has_cc else "#FFFFFF", font=("Segoe UI Symbol", max(7, int(rad * 1.1))))
            elif is_sock and rad >= 5.0:
                cv.create_text(cx, cy, text="◆" if has_cc else "+", fill="#FEF08A" if has_cc else "#6B21A8", font=("Consolas", max(7, int(rad * 1.2)), "bold"))

        # 右上角悬浮当前成员摘要角标（含预期剩余点数与连结卡数）
        rem_pts = plan.expected_points_remaining() if hasattr(plan, "expected_points_remaining") else None
        pts_seg = f" · 余 {rem_pts} 点" if rem_pts is not None else ""
        cc_seg = f" · 连结卡 {len(cc_slots)}" if cc_slots else ""
        badge = f"{plan.member or '未命名'}  |  重置 {len(plan.reset_nodes)}({len(reset_roots)}次) · 解锁 {len(plan.unlock_nodes)}({len(unlock_tips)}次){cc_seg}{pts_seg}"
        cv.create_text(10, 10, anchor="nw", text=badge, fill="#334155", font=("Microsoft YaHei UI", 10, "bold"))

    def _show_board_preview_bgr(self, vis_bgr: Any) -> None:
        rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        pil_img.thumbnail((520, 380))
        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=pil_img.size)
        self._board_preview_img = ctk_img
        if self._board_plans:
            self._board_selected_idx = len(self._board_plans) - 1
            self._sync_board_editor_view()
        else:
            self.lbl_board_preview.configure(image=ctk_img, text="")

    def _board_import_screenshots(self) -> None:
        paths = filedialog.askopenfilenames(
            title="选择 holodori.best 面板截图（可多选）",
            filetypes=[("图片文件", "*.png;*.jpg;*.jpeg;*.webp;*.bmp"), ("所有文件", "*.*")],
        )
        if not paths:
            return
        from .board_optimizer import parse_holodori_board_screenshot, render_board_plan_preview

        override = self.var_board_member_override.get().strip()
        ocr = None
        try:
            ocr = open_ocr(self.cfg)
        except Exception:
            ocr = None
        last_vis = None
        for p in paths:
            try:
                m_plan = parse_holodori_board_screenshot(p, member=override if len(paths) == 1 else "", ocr=ocr)
                self._board_plans.append(m_plan)
                last_vis = render_board_plan_preview(p, m_plan, fast_path=bool(self.var_board_fast_path.get()))
            except Exception as e:
                messagebox.showerror("解析失败", f"{Path(p).name} 解析失败：{e}")
        self._refresh_board_plan_list()
        if last_vis is not None:
            self._show_board_preview_bgr(last_vis)

    def _board_paste_clipboard(self) -> None:
        try:
            from PIL import ImageGrab
            import numpy as np
        except Exception as e:
            messagebox.showerror("无法读取剪贴板", str(e))
            return
        clip = ImageGrab.grabclipboard()
        if clip is None or not isinstance(clip, Image.Image):
            messagebox.showinfo("剪贴板无图片", "请先在 holodori.best 展开成员面板并截图（如 Win+Shift+S）后再点击粘贴。")
            return
        from .board_optimizer import parse_holodori_board_screenshot, render_board_plan_preview

        bgr = cv2.cvtColor(np.array(clip.convert("RGB")), cv2.COLOR_RGB2BGR)
        override = self.var_board_member_override.get().strip()
        ocr = None
        try:
            ocr = open_ocr(self.cfg)
        except Exception:
            ocr = None
        try:
            m_plan = parse_holodori_board_screenshot(bgr, member=override, ocr=ocr)
            self._board_plans.append(m_plan)
            vis = render_board_plan_preview(bgr, m_plan, fast_path=bool(self.var_board_fast_path.get()))
            self._refresh_board_plan_list()
            self._show_board_preview_bgr(vis)
        except Exception as e:
            messagebox.showerror("解析剪贴板截图失败", str(e))

    def _board_copy_extractor_js(self) -> None:
        from .board_optimizer import HOLODORI_BROWSER_EXTRACTOR_JS

        self.clipboard_clear()
        self.clipboard_append(HOLODORI_BROWSER_EXTRACTOR_JS)
        self.update()
        messagebox.showinfo(
            "已复制网页一键提取脚本",
            "接下来只需 2 步即可一次导入全部成员（无需逐个截图）：\n\n"
            "1. 在浏览器打开 holodori.best 优化结果页（或到 holodori.best/game-data?tab=shares 上传 .hdbest）\n"
            "2. 按 F12 打开 Console（控制台），粘贴回车运行；弹窗提示复制成功后，回到本工具点击「粘贴网页 JSON」即可！",
        )

    def _merge_board_plans(self, new_members: list[Any], *, replace_if_multi: bool = False) -> None:
        """合入新导入的成员方案并按规范成员名去重覆盖，避免重复粘贴导致同一成员被执行两次。"""
        from .board_optimizer import canonical_member_name

        if replace_if_multi and len(new_members) > 1:
            self._board_plans = list(new_members)
            self._board_selected_idx = 0
            return
        idx_by_canon = {
            canonical_member_name(m.member): i for i, m in enumerate(self._board_plans) if m.member
        }
        for m in new_members:
            canon = canonical_member_name(m.member) if m.member else ""
            if canon and canon in idx_by_canon:
                self._board_plans[idx_by_canon[canon]] = m
            else:
                if canon:
                    idx_by_canon[canon] = len(self._board_plans)
                self._board_plans.append(m)

    def _board_paste_json(self) -> None:
        try:
            text = self.clipboard_get()
        except Exception:
            messagebox.showinfo("剪贴板为空", "未读取到文本内容，请先在浏览器控制台运行网页提取脚本。")
            return
        from .board_optimizer import load_board_plan_json_text

        try:
            plan = load_board_plan_json_text(text)
            self._merge_board_plans(plan.members, replace_if_multi=True)
            if plan.materials:
                self._board_materials = dict(plan.materials)
            elif len(plan.members) > 1:
                self._board_materials = {}
            self._refresh_board_plan_list()
            from .board_optimizer import format_board_materials_lines

            mat_lines = format_board_materials_lines(self._board_materials)
            extra_msg = ("\n\n" + "\n".join(mat_lines)) if mat_lines else ""
            messagebox.showinfo("导入成功", f"已从剪贴板一键导入 {len(plan.members)} 位成员面板方案！{extra_msg}")
        except Exception as e:
            messagebox.showerror("粘贴网页 JSON 失败", str(e))

    def _board_import_json(self) -> None:
        path = filedialog.askopenfilename(title="导入面板 JSON 方案", filetypes=[("JSON 文件", "*.json"), ("所有文件", "*.*")])
        if not path:
            return
        from .board_optimizer import load_board_plan_json

        try:
            plan = load_board_plan_json(path)
            self._merge_board_plans(plan.members, replace_if_multi=True)
            if plan.materials:
                self._board_materials = dict(plan.materials)
            elif len(plan.members) > 1:
                self._board_materials = {}
            self._refresh_board_plan_list()
        except Exception as e:
            messagebox.showerror("导入失败", str(e))

    def _board_export_json(self) -> None:
        if not self._board_plans:
            messagebox.showinfo("提示", "当前没有可导出的面板方案。")
            return
        path = filedialog.asksaveasfilename(
            title="导出面板 JSON 方案",
            defaultextension=".json",
            initialfile="board_plan.json",
            filetypes=[("JSON 文件", "*.json")],
        )
        if not path:
            return
        from .board_optimizer import BoardPlan, save_board_plan_json

        save_board_plan_json(
            BoardPlan(members=list(self._board_plans), materials=dict(getattr(self, "_board_materials", {}) or {})),
            path,
        )
        messagebox.showinfo("导出成功", f"已保存 {len(self._board_plans)} 位成员方案至：\n{path}")

    def _board_show_audit_report(self) -> None:
        report_path = ROOT / "data" / "board_audit_report.json"
        if not report_path.exists():
            messagebox.showinfo(
                "暂无校对报告",
                "尚未生成全盘校对报告。\n请勾选「全盘扫描校对并出报告」并点击「开始自动调面板」（可先勾「干跑校验」只查不改）。",
            )
            return
        try:
            data = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception as e:
            messagebox.showerror("读取报告失败", str(e))
            return
        sm = data.get("summary", {})
        lines = [
            f"=== 全盘视觉扫描校对报告（{'干跑只查不改' if data.get('dry_run') else '自动修正模式'}） ===",
            f"报告文件：{report_path}",
            f"合计：多开(JSON未激活但游戏内已激活) {sm.get('total_extra_in_game', 0)} 格"
            f" | 漏开 {sm.get('total_missing_in_game', 0)} 格"
            f" | 自动重置 {sm.get('resets_clicked', 0)} 次 / 补解锁 {sm.get('unlocks_clicked', 0)} 次",
            "-" * 54,
        ]
        for name, entry in (data.get("members") or {}).items():
            extra = entry.get("extra_in_game") or []
            missing = entry.get("missing_in_game") or []
            warn_red = entry.get("report_only_unexpected_leader") or []
            g_pts = entry.get("game_points_remaining")
            e_pts = entry.get("expected_points_remaining")
            pts_m = entry.get("points_match")
            pts_tag = ""
            if g_pts is not None and e_pts is not None:
                pts_tag = f" | 剩余点数: 游戏{g_pts} vs 预期{e_pts} ({'✅一致' if pts_m else '⚠偏差'})"
            elif g_pts is not None:
                pts_tag = f" | 游戏剩余点数: {g_pts}"
            lines.append(
                f"● {name} [{entry.get('mode', '')}]  扫到已激活 {entry.get('scanned_unlocked_count', 0)} 格"
                f"  (执行重置 {entry.get('resets', 0)} 次 / 解锁 {entry.get('unlocks', 0)} 次){pts_tag}"
            )
            if extra:
                lines.append(f"   ⚠ JSON未激活但游戏内已激活 ({len(extra)} 格): {extra}")
            if warn_red:
                lines.append(f"   ⚠ 检测到未计划的上方领队格 ({len(warn_red)} 格，仅报告): {warn_red}")
            if missing:
                lines.append(f"   ⚠ JSON要求激活但游戏内未激活 ({len(missing)} 格): {missing}")
            if not extra and not missing and not warn_red:
                lines.append("   ✓ 全盘 100% 一致，无多余/漏开格子")
        self.txt_board_plans.configure(state="normal")
        self.txt_board_plans.delete("1.0", "end")
        self.txt_board_plans.insert("1.0", "\n".join(lines))
        self.txt_board_plans.configure(state="disabled")

    def _board_clear_plans(self) -> None:
        self._board_plans.clear()
        self._board_materials = {}
        self._board_selected_idx = 0
        self._board_preview_img = None
        self.lbl_board_preview.configure(image=None, text=self._board_guide_text)
        self._refresh_board_plan_list()

    def _start_board_apply(self) -> None:
        self.save_from_widgets(notify_user=False)
        if not self._board_plans:
            messagebox.showinfo("提示", "请先导入至少一张 holodori.best 面板截图或 JSON 方案。")
            return
        from .board_optimizer import BoardPlan, save_board_plan_json

        override = self.var_board_member_override.get().strip()
        if len(self._board_plans) == 1 and override:
            self._board_plans[0].member = override
        out_path = ROOT / "data" / "board_plan_active.json"
        save_board_plan_json(
            BoardPlan(members=list(self._board_plans), materials=dict(getattr(self, "_board_materials", {}) or {})),
            out_path,
        )
        argv = ["board-apply", "--plan", str(out_path)]
        if not bool(self.var_board_fast_path.get()):
            argv.append("--step-by-step")
        if hasattr(self, "var_board_connect") and not bool(self.var_board_connect.get()):
            argv.append("--no-equip-connect")
        if hasattr(self, "var_board_skip_matched") and bool(self.var_board_skip_matched.get()):
            argv.append("--skip-if-matched")
        if bool(self.var_board_reconcile.get()):
            argv.append("--reconcile")
        if bool(self.var_board_dry_run.get()):
            argv.append("--dry-run")
        self._select_top_tab("daily")
        self.start_single_command(argv, "全盘扫描校对面板" if bool(self.var_board_reconcile.get()) else "自动调面板")

    # ------------------------------------------------------------ 第 4 页：设置

    def _build_page_settings(self, root: tk.Frame) -> None:
        root.grid_columnconfigure(0, weight=1)
        root.grid_columnconfigure(1, weight=1)
        root.grid_rowconfigure(0, weight=1)

        left = self._card(root)
        left.grid(row=0, column=0, sticky="nsew", padx=(16, 8), pady=14)
        l_in = self._flat(left, bg=BG_CARD)
        l_in.pack(fill="both", expand=True, padx=16, pady=14)

        self._label(l_in, "MuMu 模拟器与通用设备设置", size=15, weight="bold", color=TEXT_PRIMARY, bg=BG_CARD).pack(
            anchor="w", pady=(0, 8)
        )
        self._divider(l_in, height=1, color=DIVIDER).pack(fill="x", pady=(0, 10))

        self._form_row(
            l_in,
            "当前运行平台",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=210,
                variable=self.var_backend_label,
                values=list(BACKEND_LABELS.keys()),
                command=self._on_backend_changed,
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
        )

        self._label(
            l_in,
            "MuMu 安装根目录（含 nx_main 或 shell 的目录）：",
            size=12,
            color=TEXT_SECONDARY,
            bg=BG_CARD,
        ).pack(anchor="w", pady=(8, 4))
        path_row = self._flat(l_in, bg=BG_CARD)
        path_row.pack(fill="x", pady=(0, 8))
        self.ent_mumu_path = ctk.CTkEntry(path_row, textvariable=self.var_mumu_path, **self._entry_style())
        self.ent_mumu_path.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._outline_btn(path_row, "浏览...", self._browse_mumu_path, width=64).pack(side="left", padx=(0, 4))
        self._outline_btn(path_row, "自动检测", self._auto_detect_mumu, width=76).pack(side="left")

        self._form_row(
            l_in,
            "MuMu 多开器实例编号",
            lambda r: ctk.CTkEntry(r, width=85, textvariable=self.var_instance, **self._entry_style()),
            hint="默认第一个实例为 0",
        )
        self._form_row(
            l_in,
            "模拟器触控后端",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=210,
                variable=self.var_touch,
                values=list(TOUCH_LABELS.keys()),
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
        )
        self._form_row(
            l_in,
            "游戏区服包名",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=210,
                variable=self.var_package,
                values=list(PACKAGE_LABELS.keys()),
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
        )
        self._form_row(
            l_in,
            "游戏内语言 OCR 增强",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=210,
                variable=self.var_lang_model,
                values=list(LANG_MODEL_LABELS.keys()),
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
        )

        # 右卡：Steam PC + 消息推送 + 配置管理
        right = self._card(root)
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 16), pady=14)
        r_in = self._flat(right, bg=BG_CARD)
        r_in.pack(fill="both", expand=True, padx=16, pady=14)

        self._label(
            r_in,
            "Steam PC 桌面版 (App ID 4282500) 与消息推送",
            size=15,
            weight="bold",
            color=TEXT_PRIMARY,
            bg=BG_CARD,
        ).pack(anchor="w", pady=(0, 8))
        self._divider(r_in, height=1, color=DIVIDER).pack(fill="x", pady=(0, 10))

        self._form_row(
            r_in,
            "PC 窗口标题关键字",
            lambda r: ctk.CTkEntry(
                r, width=200, textvariable=self.var_win_title, placeholder_text="hololive", **self._entry_style()
            ),
        )
        self._form_row(
            r_in,
            "PC 窗口输入方式",
            lambda r: self._label(
                r,
                textvariable=self.var_pc_input,
                size=12,
                color=TEXT_MUTED,
                bg=BG_CARD,
            ),
        )
        self._form_row(
            r_in,
            "PC 音游 6 轨键盘按键",
            lambda r: ctk.CTkEntry(
                r, width=200, textvariable=self.var_pc_keys, placeholder_text="S,D,F,J,K,L", **self._entry_style()
            ),
        )
        def _build_hotkey_ctrl(r: Any) -> Any:
            box = self._flat(r, bg=BG_CARD)
            self.btn_hotkey_record = ctk.CTkButton(
                box,
                text="F9（点击设置）",
                width=146,
                height=30,
                corner_radius=7,
                fg_color=BG_CARD,
                hover_color=BG_ACTIVE_ROW,
                border_width=1,
                border_color=BORDER_CONTROL,
                text_color=TEXT_PRIMARY,
                font=self._font(12, "bold"),
                cursor="hand2",
                command=self._toggle_hotkey_recording,
            )
            self.btn_hotkey_record.pack(side="left", padx=(0, 6))
            self.btn_hotkey_clear = ctk.CTkButton(
                box,
                text="关闭",
                width=48,
                height=30,
                corner_radius=7,
                fg_color=BG_CARD,
                hover_color="#FEF2F2",
                border_width=1,
                border_color=BORDER_CONTROL,
                text_color=TEXT_MUTED,
                font=self._font(12),
                cursor="hand2",
                command=lambda: self._set_stop_hotkey("none", persist=True, log=True),
            )
            self.btn_hotkey_clear.pack(side="left")
            return box

        self._form_row(
            r_in,
            "全局停止快捷键",
            _build_hotkey_ctrl,
            hint="点击左侧按钮后按下任意单键或组合键（如 F8、Ctrl+Shift+Q）",
        )

        self._divider(r_in, height=1, color=DIVIDER).pack(fill="x", pady=12)

        self._form_row(
            r_in,
            "消息推送渠道 (notify.channel)",
            lambda r: ctk.CTkOptionMenu(
                r,
                width=165,
                variable=self.var_notify_channel,
                values=["关闭", "ntfy", "serverchan", "bark", "webhook"],
                font=self._font(12),
                dropdown_font=self._font(12),
                **self._opt_style(),
            ),
        )
        self._form_row(
            r_in,
            "推送目标 URL / Key",
            lambda r: ctk.CTkEntry(
                r, width=210, textvariable=self.var_notify_target, placeholder_text="URL 或 SendKey", **self._entry_style()
            ),
        )

        btn_row = self._flat(r_in, bg=BG_CARD)
        btn_row.pack(fill="x", pady=(12, 8))
        self._outline_btn(btn_row, "测试连接并截图", self.preview_capture_and_switch, width=130, height=34).pack(
            side="left", padx=(0, 8)
        )
        self._outline_btn(
            btn_row,
            "发送测试推送",
            lambda: self.start_single_command(["notify-test"], "推送测试"),
            width=116,
            height=34,
        ).pack(side="left")
        self._outline_btn(
            btn_row,
            "保存设置",
            lambda: self.save_from_widgets(notify_user=True),
            accent=True,
            width=96,
            height=34,
        ).pack(side="right")

        lbl_set_tip = self._label(
            r_in,
            "提示：MuMu 与 Steam PC 端均建议使用 16:9 横屏；PC 端固定采用前台键鼠模拟，请保持游戏窗口不被遮挡或最小化（若游戏以管理员运行，请同样以管理员身份启动本助手）。",
            size=11,
            color=TEXT_MUTED,
            bg=BG_CARD,
            justify="left",
            anchor="w",
            wraplength=410,
        )
        lbl_set_tip.pack(anchor="w", side="bottom", fill="x", pady=(6, 0))
        r_in.bind(
            "<Configure>",
            lambda ev: lbl_set_tip.configure(wraplength=max(240, int(getattr(ev, "width", 430)) - 10)),
            add="+",
        )

    # ------------------------------------------------------------ 配置 <-> 控件同步

    @staticmethod
    def _parse_lb_cost_label(lb_raw: str, *, default_cost: int = 3) -> tuple[bool, int | None]:
        raw = lb_raw.strip()
        if raw.startswith("自动"):
            return True, None
        if raw.startswith("保持"):
            return False, None
        try:
            return False, max(0, min(10, int(raw)))
        except ValueError:
            return False, default_cost

    def _active_clear_sync_prefix(self) -> str:
        """确定写入 config.yaml 兼容性字段的三项清体力模式之一，绝不互相覆盖 GUI 独立配置。"""
        if self._selected_task in CLEAR_TASK_TO_PREFIX:
            return CLEAR_TASK_TO_PREFIX[self._selected_task]
        if self.var_q_clear_multi_grade.get() and not self.var_q_clear_solo.get():
            return "grade"
        if self.var_q_clear_multi_party.get() and not self.var_q_clear_solo.get():
            return "party"
        return "solo"

    def _load_config_into_widgets(self) -> None:
        cfg = self.cfg
        self.var_backend_label.set(BACKEND_TO_LABEL.get(cfg.device.backend, "MuMu 模拟器 (12/15)"))
        self.var_mumu_path.set(detect_mumu_path(cfg.device.mumu_path))
        self.var_instance.set(str(cfg.device.instance))
        self.var_touch.set(TOUCH_TO_LABEL.get(cfg.device.touch, "MuMu IPC（推荐，最快）"))
        self.var_package.set(PACKAGE_TO_LABEL.get(cfg.device.package, "自动检测区服 (auto)"))
        self.var_lang_model.set(LANG_MODEL_TO_LABEL.get(cfg.loop.ocr_model, "自动识别（简/繁/日/英）"))

        self.var_win_title.set(cfg.device.window_title or "hololive")
        self.var_pc_input.set(PC_INPUT_TO_LABEL.get(cfg.device.pc_input_mode, "前台键鼠模拟 (sendinput)"))
        self.var_pc_keys.set(cfg.device.pc_lane_keys or "S,D,F,J,K,L")
        self._set_stop_hotkey(cfg.device.stop_hotkey, persist=False, log=False)

        self.var_target_score.set(str(cfg.loop.target_score or 0))
        self.var_note_speed.set(f"{cfg.game.note_speed:g}")
        self.var_chart_offset_ms.set(
            format_chart_offset_ms(float(getattr(cfg.play, "chart_offset_ms", 0.0) or 0.0))
        )
        if self._chart_sync_thread is None or not self._chart_sync_thread.is_alive():
            self.var_chart_cache_status.set(self._format_chart_cache_status())
        self.var_offset_ms.set(f"{cfg.play.offset_ms:g}")
        self.var_vision_lead.set(f"{cfg.play.vision.lead_ms:g}")
        self.var_autotune.set(bool(cfg.play.autotune.enabled))

        ch = cfg.notify.channel.strip()
        self.var_notify_channel.set(ch if ch else "关闭")
        self.var_notify_target.set(cfg.notify.target)

    def save_from_widgets(self, notify_user: bool = False) -> Config:
        cfg = self.cfg
        cfg.device.backend = BACKEND_LABELS.get(self.var_backend_label.get(), "mumu")
        cfg.device.mumu_path = self.var_mumu_path.get().strip() or r"D:\MuMuPlayer"
        try:
            cfg.device.instance = max(0, int(self.var_instance.get().strip() or "0"))
        except ValueError:
            cfg.device.instance = 0
        cfg.device.touch = TOUCH_LABELS.get(self.var_touch.get(), "mumu")
        cfg.device.package = PACKAGE_LABELS.get(self.var_package.get(), "auto")
        cfg.loop.ocr_model = LANG_MODEL_LABELS.get(self.var_lang_model.get(), "")

        cfg.device.window_title = self.var_win_title.get().strip() or "hololive"
        cfg.device.pc_input_mode = PC_INPUT_LABELS.get(self.var_pc_input.get(), "sendinput")
        cfg.device.pc_lane_keys = self.var_pc_keys.get().strip() or "S,D,F,J,K,L"
        cfg.device.stop_hotkey = normalize_stop_hotkey(self.var_stop_hotkey.get())
        if hasattr(self, "_hotkey_watcher"):
            self._hotkey_watcher.set_hotkey(cfg.device.stop_hotkey)

        sync_prefix = self._active_clear_sync_prefix()
        sync_spec = CLEAR_MODE_SPECS[sync_prefix]
        sv = self._clear_vars[sync_prefix]
        cfg.game.live_mode = sync_spec["live_mode"]
        pm = PLAY_METHOD_LABELS.get(sv["play_method"].get(), "vision")
        cfg.game.play_method = pm
        cfg.loop.auto_live = pm == "auto_ticket"
        cfg.play.mode = "chart" if pm == "chart" else "vision"

        diff = sv["difficulty"].get().strip().lower() or "expert"
        cfg.game.difficulty = diff
        cfg.loop.difficulty = diff

        sm = SONG_MODE_LABELS.get(sv["song_mode"].get(), "current") if sync_spec["has_song_select"] else "current"
        cfg.loop.song_mode = sm
        cfg.loop.random_each = sm == "random"
        song_txt = sv["song_list"].get().strip() if sync_spec["has_song_select"] else ""
        cfg.loop.song_list = song_txt
        cfg.loop.song = song_txt if song_txt else None
        cfg.loop.multi_pickup = bool(sv["multi_pickup"].get()) if sync_spec["has_pickup"] else False
        cfg.loop.multi_reselect_leader = bool(sv["multi_reselect_leader"].get()) if sync_spec["has_reselect"] else False

        lb_auto, lb_cost = self._parse_lb_cost_label(
            sv["lb_cost"].get(), default_cost=int(sync_spec["default_lb_cost"])
        )
        cfg.game.lb_auto = lb_auto
        cfg.game.lb_cost = lb_cost

        try:
            mp = max(0, int(sv["max_plays"].get().strip() or "0"))
        except ValueError:
            mp = 0
        cfg.loop.runs = mp

        try:
            cfg.loop.target_event_pt = max(0, parse_int_number(sv["target_event_pt"].get(), default=0))
        except ValueError:
            cfg.loop.target_event_pt = 0
        try:
            cfg.loop.target_event_badges = max(0, parse_int_number(sv["target_event_badges"].get(), default=0))
        except ValueError:
            cfg.loop.target_event_badges = 0
        try:
            cfg.loop.target_score = max(0, parse_int_number(self.var_target_score.get(), default=0))
        except ValueError:
            cfg.loop.target_score = 0

        cfg.game.lb_refill = bool(sv["lb_refill"].get())
        try:
            cfg.game.lb_refill_limit = max(0, int(sv["refill_limit"].get().strip() or "0"))
        except ValueError:
            cfg.game.lb_refill_limit = 0

        raw_speed = self.var_note_speed.get().strip()
        if raw_speed:
            try:
                cfg.game.note_speed = max(1.0, min(12.0, float(raw_speed)))
            except ValueError:
                pass

        parsed_chart_off = parse_chart_offset_ms(self.var_chart_offset_ms.get())
        if parsed_chart_off is not None:
            cfg.play.chart_offset_ms = parsed_chart_off
            self.var_chart_offset_ms.set(format_chart_offset_ms(parsed_chart_off))

        try:
            cfg.play.offset_ms = float(self.var_offset_ms.get().strip() or "0")
        except ValueError:
            pass
        try:
            cfg.play.vision.lead_ms = float(self.var_vision_lead.get().strip() or "22")
        except ValueError:
            pass

        cfg.play.autotune.enabled = bool(self.var_autotune.get())
        cfg.autotune.enabled = bool(self.var_autotune.get())

        ch = self.var_notify_channel.get().strip()
        cfg.notify.channel = "" if ch == "关闭" else ch
        cfg.notify.target = self.var_notify_target.get().strip()

        sync_config_aliases(cfg)
        save_config(cfg, self.config_path)
        self._save_gui_state()
        self._refresh_daily_summary()
        if notify_user:
            self._append_log("INFO", f"已保存配置到 {self.config_path}")
            self._show_toast("✔ 配置已保存", kind="ok")
        return cfg

    # ------------------------------------------------------------ 事件与任务执行

    def _on_backend_changed(self, _val: str) -> None:
        self.save_from_widgets(notify_user=False)
        backend = BACKEND_LABELS.get(self.var_backend_label.get(), "mumu")
        self._append_log("INFO", f"已切换运行平台为：{self.var_backend_label.get()} (device.backend={backend})")

    # ------------------------------------------------------------ 多配置方案（Profiles）切换与管理

    def _refresh_profile_selector(self) -> None:
        names = [p.name for p in self.profile_mgr.list_profiles()]
        if hasattr(self, "opt_profile"):
            self.opt_profile.configure(values=names)
        self.var_profile_name.set(self.active_profile.name)

    def _on_profile_selected(self, chosen_name: str) -> None:
        if chosen_name == self.active_profile.name:
            return
        if self._running or self._is_busy():
            self.var_profile_name.set(self.active_profile.name)
            messagebox.showinfo("任务运行中", "请先停止当前正在运行的任务，再切换配置方案。")
            return
        try:
            self.switch_profile(chosen_name)
        except ProfileError as e:
            self.var_profile_name.set(self.active_profile.name)
            messagebox.showerror("切换配置失败", str(e))

    def switch_profile(
        self,
        name_or_id: str,
        *,
        save_current: bool = True,
        persist_active: bool = True,
    ) -> ProfileEntry:
        """切换到指定名称或 ID 的配置方案：先保存当前方案，再加载目标方案的全部参数与界面状态。"""
        if self._running or self._is_busy():
            raise ProfileError("当前有任务正在运行，请先停止任务再切换配置方案")
        old_name = self.active_profile.name
        if save_current:
            self.save_from_widgets(notify_user=False)
        entry = self.profile_mgr.set_active(name_or_id) if persist_active else self.profile_mgr.get_profile(name_or_id)
        if entry is None:
            raise ProfileError(f"未找到配置方案：{name_or_id!r}")

        self.active_profile = entry
        self.config_path = entry.config_path
        self.gui_state_path = entry.gui_state_path
        self.cfg = load_config(self.config_path)
        self.gui_state = self._load_gui_state()

        self._apply_gui_state_to_widgets()
        self._load_config_into_widgets()
        if hasattr(self, "_task_rows"):
            self._render_task_rows()
        self._refresh_profile_selector()
        self._update_window_title()
        self._refresh_daily_summary()
        if old_name != entry.name:
            self._append_log("INFO", f"已切换配置方案：{old_name} → {entry.name}")
        return entry

    def create_profile(self, name: str, *, copy_current: bool = True, switch_to: bool = True) -> ProfileEntry:
        """创建新配置方案（可选复制当前方案参数），默认创建后立即切换。"""
        if self._running or self._is_busy():
            raise ProfileError("当前有任务正在运行，请先停止任务再新建配置方案")
        if copy_current:
            self.save_from_widgets(notify_user=False)
        entry = self.profile_mgr.create_profile(
            name,
            copy_from=self.active_profile.id if copy_current else None,
            activate=switch_to,
            default_gui_state=self._default_gui_state(),
        )
        if switch_to:
            self.switch_profile(entry.id, save_current=False, persist_active=True)
        else:
            self._refresh_profile_selector()
        mode = "复制当前方案" if copy_current else "新建空白方案"
        self._append_log("OK", f"✔ 已{mode}：{entry.name}")
        return entry

    def rename_profile(self, name_or_id: str, new_name: str) -> ProfileEntry:
        """重命名指定配置方案并刷新界面显示。"""
        entry = self.profile_mgr.rename_profile(name_or_id, new_name)
        if entry.id == self.active_profile.id:
            self.active_profile = entry
            self._update_window_title()
        self._refresh_profile_selector()
        self._refresh_daily_summary()
        self._append_log("INFO", f"已重命名配置方案为：{entry.name}")
        return entry

    def delete_profile(self, name_or_id: str) -> ProfileEntry:
        """删除自定义配置方案；若删除了当前激活方案，自动切回默认配置。"""
        if self._running or self._is_busy():
            raise ProfileError("当前有任务正在运行，请先停止任务再删除配置方案")
        target = self.profile_mgr.get_profile(name_or_id)
        was_active = target is not None and target.id == self.active_profile.id
        deleted_name = target.name if target is not None else str(name_or_id)
        new_active = self.profile_mgr.delete_profile(name_or_id)
        if was_active:
            self.switch_profile(new_active.id, save_current=False, persist_active=True)
        else:
            self._refresh_profile_selector()
        self._append_log("INFO", f"已删除配置方案：{deleted_name}")
        return new_active

    def _profile_summary_text(self, entry: ProfileEntry) -> str:
        try:
            c = load_config(entry.config_path)
        except Exception:
            return "未初始化"
        if c.device.backend == "pc":
            dev = "Steam PC"
        elif c.device.backend == "adb":
            dev = f"ADB ({c.device.adb_serial or '默认'})"
        else:
            dev = f"MuMu #{c.device.instance}"
        lb = "自动" if c.game.lb_auto else ("保持" if c.game.lb_cost is None else f"{c.game.lb_cost}体力")
        return f"{dev} · {c.game.difficulty.upper()} · {lb}"

    def _open_profile_manager(self) -> None:
        if self._running or self._is_busy():
            messagebox.showinfo("任务运行中", "请先停止当前正在运行的任务，再管理配置方案。")
            return
        self.save_from_widgets(notify_user=False)

        win = ctk.CTkToplevel(self)
        win.title("配置方案管理")
        win.geometry("500x430")
        win.resizable(False, False)
        win.configure(fg_color=BG_PAGE)
        win.transient(self)
        win.grab_set()

        selected_id = [self.active_profile.id]

        hdr = ctk.CTkFrame(win, fg_color="transparent")
        hdr.pack(fill="x", padx=18, pady=(14, 6))
        ctk.CTkLabel(hdr, text="配置方案管理", font=self._font(16, "bold"), text_color=TEXT_PRIMARY).pack(anchor="w")
        ctk.CTkLabel(
            hdr,
            text="每套方案独立保存设备/实例编号、任务队列、清体力/刷分/补AP/S及小游戏参数。",
            font=self._font(11),
            text_color=TEXT_MUTED,
            wraplength=460,
            justify="left",
        ).pack(anchor="w", pady=(2, 0))

        list_card = self._card(win)
        list_card.pack(fill="both", expand=True, padx=18, pady=(4, 10))
        scroll = ctk.CTkScrollableFrame(list_card, fg_color="transparent")
        scroll.pack(fill="both", expand=True, padx=8, pady=8)

        def _render_list() -> None:
            for child in scroll.winfo_children():
                child.destroy()
            profiles = self.profile_mgr.list_profiles()
            if not any(p.id == selected_id[0] for p in profiles):
                selected_id[0] = self.active_profile.id
            for entry in profiles:
                is_sel = entry.id == selected_id[0]
                is_act = entry.id == self.active_profile.id
                row = ctk.CTkFrame(
                    scroll,
                    fg_color=BG_ACTIVE_ROW if is_sel else BG_CARD,
                    border_width=1,
                    border_color=ACCENT if is_sel else BORDER_LIGHT,
                    corner_radius=6,
                )
                row.pack(fill="x", pady=4)
                inner = ctk.CTkFrame(row, fg_color="transparent")
                inner.pack(fill="x", padx=10, pady=8)

                def _select(pid: str = entry.id) -> None:
                    selected_id[0] = pid
                    _render_list()

                title_row = ctk.CTkFrame(inner, fg_color="transparent")
                title_row.pack(fill="x")
                name_lbl = ctk.CTkLabel(
                    title_row,
                    text=entry.name,
                    font=self._font(13, "bold" if (is_sel or is_act) else "normal"),
                    text_color=ACCENT if is_sel else TEXT_PRIMARY,
                )
                name_lbl.pack(side="left")
                if is_act:
                    ctk.CTkLabel(
                        title_row,
                        text="当前使用",
                        font=self._font(10, "bold"),
                        text_color="#FFFFFF",
                        fg_color=ACCENT,
                        corner_radius=4,
                        padx=6,
                        pady=1,
                    ).pack(side="left", padx=(8, 0))
                if entry.is_default:
                    ctk.CTkLabel(
                        title_row,
                        text="默认",
                        font=self._font(10),
                        text_color=TEXT_MUTED,
                        fg_color=BG_SUBTLE,
                        corner_radius=4,
                        padx=6,
                        pady=1,
                    ).pack(side="left", padx=(6, 0))

                sub_lbl = ctk.CTkLabel(
                    inner,
                    text=self._profile_summary_text(entry),
                    font=self._font(11),
                    text_color=TEXT_MUTED,
                    anchor="w",
                )
                sub_lbl.pack(fill="x", pady=(2, 0))

                for w in (row, inner, title_row, name_lbl, sub_lbl):
                    w.bind("<Button-1>", lambda _e, fn=_select: fn())

        def _ask_name(title: str, prompt: str) -> str | None:
            dlg = ctk.CTkInputDialog(text=prompt, title=title)
            val = dlg.get_input()
            return val.strip() if val is not None else None

        def _do_new(copy_current: bool) -> None:
            tip = "输入新配置方案名称（将复制当前配置全部参数）：" if copy_current else "输入新配置方案名称（新建空白默认配置）："
            name = _ask_name("复制当前配置" if copy_current else "新建配置方案", tip)
            if not name:
                return
            try:
                entry = self.create_profile(name, copy_current=copy_current, switch_to=True)
                selected_id[0] = entry.id
                _render_list()
            except ProfileError as e:
                messagebox.showerror("创建失败", str(e), parent=win)

        def _do_rename() -> None:
            cur = self.profile_mgr.get_profile(selected_id[0])
            if cur is None:
                return
            name = _ask_name("重命名配置方案", f"请输入「{cur.name}」的新名称：")
            if not name:
                return
            try:
                self.rename_profile(cur.id, name)
                _render_list()
            except ProfileError as e:
                messagebox.showerror("重命名失败", str(e), parent=win)

        def _do_delete() -> None:
            cur = self.profile_mgr.get_profile(selected_id[0])
            if cur is None:
                return
            if cur.is_default:
                messagebox.showinfo("提示", "默认配置不可删除，可对其重命名或新建其他配置方案。", parent=win)
                return
            if not messagebox.askyesno("确认删除", f"确定要删除配置方案「{cur.name}」及其全部保存的参数吗？", parent=win):
                return
            try:
                new_act = self.delete_profile(cur.id)
                selected_id[0] = new_act.id
                _render_list()
            except ProfileError as e:
                messagebox.showerror("删除失败", str(e), parent=win)

        def _do_use() -> None:
            try:
                self.switch_profile(selected_id[0])
                win.destroy()
            except ProfileError as e:
                messagebox.showerror("切换失败", str(e), parent=win)

        _render_list()

        btn_bar = ctk.CTkFrame(win, fg_color="transparent")
        btn_bar.pack(fill="x", padx=18, pady=(0, 14))
        self._outline_btn(btn_bar, "新建空白", lambda: _do_new(False), width=82, height=32).pack(side="left", padx=(0, 6))
        self._outline_btn(btn_bar, "复制当前", lambda: _do_new(True), width=82, height=32).pack(side="left", padx=(0, 6))
        self._outline_btn(btn_bar, "重命名", _do_rename, width=68, height=32).pack(side="left", padx=(0, 6))
        self._outline_btn(btn_bar, "删除", _do_delete, width=58, height=32).pack(side="left")
        self._outline_btn(btn_bar, "切换使用", _do_use, accent=True, width=88, height=32, bold=True).pack(side="right")

    def _browse_mumu_path(self) -> None:
        folder = filedialog.askdirectory(title="选择 MuMu 模拟器安装根目录")
        if folder:
            self.var_mumu_path.set(folder)

    def _auto_detect_mumu(self) -> None:
        found = detect_mumu_path(self.var_mumu_path.get().strip())
        self.var_mumu_path.set(found)
        self._append_log("INFO", f"MuMu 路径检测结果：{found}")

    def _selected_daily_jobs_arg(self) -> str:
        jobs = [k for k, var in self.daily_job_vars.items() if var.get()]
        if not jobs:
            jobs = [k for k, _, _ in DAILY_JOB_DEFS]
        return ",".join(jobs)

    @staticmethod
    def _assemble_live_args(
        *,
        difficulty: str,
        live_mode: str,
        song_mode: str,
        song: str | None,
        multi_pickup: bool = True,
        multi_reselect_leader: bool = True,
        play_method: str,
        runs: int | None,
        target_pt: int,
        target_badges: int,
        target_score: int,
        lb_auto: bool,
        lb_cost: int | None,
        lb_refill: bool = False,
        lb_refill_limit: int = 0,
        clear_boost: bool = False,
        explicit_no_clear: bool = False,
        chart_humanize: tuple[Any, Any, Any, Any] | None = None,
    ) -> list[str]:
        args = ["run", "-d", difficulty, "--live-mode", live_mode, "--mode", song_mode]
        args.append("--multi-pickup" if multi_pickup else "--no-multi-pickup")
        args.append("--multi-reselect-leader" if multi_reselect_leader else "--no-multi-reselect-leader")
        if song:
            args += ["--song", song]
        if runs is not None:
            args += ["-n", str(runs)]
        if target_pt > 0:
            args += ["--target-pt", str(target_pt)]
        if target_badges > 0:
            args += ["--target-badges", str(target_badges)]
        args += ["--target-score", str(target_score)]
        if lb_auto:
            args.append("--lb-auto")
        elif lb_cost is not None:
            args += ["--lb-cost", str(lb_cost)]
        if play_method == "auto_ticket":
            args.append("--auto-live")
        if play_method in PLAY_METHODS:
            args += ["--play-mode", play_method]
        if play_method == "chart" and chart_humanize is not None:
            _append_chart_humanize_args(args, *chart_humanize)
        if lb_refill:
            args += ["--lb-refill", str(lb_refill_limit)]
        if clear_boost:
            args.append("--until-lb-empty")
        elif explicit_no_clear:
            args.append("--no-until-lb-empty")
        return args

    def _run_args_for_clear_mode(self, prefix: str, *, clear_boost: bool | None = None) -> list[str]:
        self.save_from_widgets(notify_user=False)
        spec = CLEAR_MODE_SPECS[prefix]
        vmap = self._clear_vars[prefix]
        lb_auto, lb_cost = self._parse_lb_cost_label(
            vmap["lb_cost"].get(), default_cost=int(spec["default_lb_cost"])
        )
        try:
            runs_val = max(0, int(vmap["max_plays"].get().strip() or "0"))
        except ValueError:
            runs_val = 0
        try:
            target_pt = max(0, int(vmap["target_event_pt"].get().strip() or "0"))
        except ValueError:
            target_pt = 0
        try:
            target_badges = max(0, int(vmap["target_event_badges"].get().strip() or "0"))
        except ValueError:
            target_badges = 0
        try:
            refill_limit = max(0, int(vmap["refill_limit"].get().strip() or "0"))
        except ValueError:
            refill_limit = 0

        is_party = spec["live_mode"] == "multi_party"
        want_clear = bool(spec["clear_boost"]) if clear_boost is None else bool(clear_boost)
        return self._assemble_live_args(
            difficulty=vmap["difficulty"].get().strip().lower() or "expert",
            live_mode=spec["live_mode"],
            song_mode=SONG_MODE_LABELS.get(vmap["song_mode"].get(), "current") if spec["has_song_select"] else "current",
            song=(vmap["song_list"].get().strip() or None) if spec["has_song_select"] else None,
            multi_pickup=bool(vmap["multi_pickup"].get()) if spec["has_pickup"] else False,
            multi_reselect_leader=bool(vmap["multi_reselect_leader"].get()) if spec["has_reselect"] else False,
            play_method=PLAY_METHOD_LABELS.get(vmap["play_method"].get(), "vision"),
            runs=runs_val if runs_val > 0 else None,
            target_pt=target_pt,
            target_badges=target_badges,
            target_score=0,
            lb_auto=lb_auto,
            lb_cost=lb_cost,
            lb_refill=bool(vmap["lb_refill"].get()),
            lb_refill_limit=refill_limit,
            clear_boost=False if is_party else want_clear,
            explicit_no_clear=is_party,
            chart_humanize=tuple(v.get() for v in self.humanize_vars[prefix]),
        )

    def _run_args_for_clear_solo(self) -> list[str]:
        return self._run_args_for_clear_mode("solo")

    def _run_args_for_clear_multi_grade(self) -> list[str]:
        return self._run_args_for_clear_mode("grade")

    def _run_args_for_clear_multi_party(self) -> list[str]:
        return self._run_args_for_clear_mode("party")

    def _run_args_for_score_farm(self) -> list[str]:
        cfg = self.save_from_widgets(notify_user=False)
        try:
            score_runs = max(0, int(self.var_score_max_plays.get().strip() or "0"))
        except ValueError:
            score_runs = 0
        lb_auto, lb_cost = self._parse_lb_cost_label(self.var_score_lb_cost.get(), default_cost=0)
        return self._assemble_live_args(
            difficulty=self.var_score_difficulty.get().strip().lower() or "expert",
            live_mode="solo",
            song_mode=SONG_MODE_LABELS.get(self.var_score_song_mode.get(), "current"),
            song=self.var_score_song_list.get().strip() or None,
            multi_pickup=False,
            multi_reselect_leader=False,
            play_method=PLAY_METHOD_LABELS.get(self.var_score_play_method.get(), "vision"),
            runs=score_runs,
            target_pt=0,
            target_badges=0,
            target_score=cfg.loop.target_score,
            lb_auto=lb_auto,
            lb_cost=lb_cost,
            explicit_no_clear=True,
            chart_humanize=tuple(v.get() for v in self.humanize_vars["score"]),
        )

    def _run_args_for_ap_s(self) -> list[str]:
        self.save_from_widgets(notify_user=False)
        target = AP_S_TARGET_LABELS.get(self.var_aps_target.get(), "both")
        diff = AP_S_DIFFICULTY_LABELS.get(self.var_aps_difficulty.get(), "expert")
        try:
            retries = max(1, int(self.var_aps_retries.get().strip() or "2"))
        except ValueError:
            retries = 2
        try:
            max_plays = max(0, int(self.var_aps_max_plays.get().strip() or "0"))
        except ValueError:
            max_plays = 0
        play_method = PLAY_METHOD_LABELS.get(self.var_aps_play_method.get(), "vision")
        lb_raw = self.var_aps_lb_cost.get().strip()
        args = [
            "ap-s",
            "--target",
            target,
            "-d",
            diff,
            "--retries",
            str(retries),
            "-n",
            str(max_plays),
            "--play-mode",
            play_method,
        ]
        if lb_raw.startswith("自动"):
            args.append("--lb-auto")
        elif lb_raw.startswith("保持"):
            args.append("--lb-keep")
        else:
            try:
                lb_val = max(0, min(10, int(lb_raw or "0")))
            except ValueError:
                lb_val = 0
            args += ["--lb-cost", str(lb_val)]
        if not self.var_aps_use_filter.get():
            args.append("--no-game-filter")
        if play_method == "chart":
            _append_chart_humanize_args(args, *(v.get() for v in self.humanize_vars["aps"]))
        return args

    def _run_args_for_high_low(self) -> list[str]:
        self.save_from_widgets(notify_user=False)
        strat = HIGH_LOW_STRATEGY_LABELS.get(self.var_hl_strategy.get(), "legacy")
        try:
            cap = max(0, int(self.var_hl_max_coins.get().strip() or "20000"))
        except ValueError:
            cap = 20000
        args = ["high-low", "--strategy", strat, "--max-coins", str(cap)]
        if not self.var_hl_auto_nav.get():
            args.append("--no-auto-nav")
        return args

    def _run_args_for_fishing(self) -> list[str]:
        self.save_from_widgets(notify_user=False)
        def _int_or(raw: str, default: int) -> int:
            try:
                return max(0, int(raw.strip() or str(default)))
            except ValueError:
                return default
        def _float_or(raw: str, default: float, lo: float) -> float:
            try:
                return max(lo, float(raw.strip() or str(default)))
            except ValueError:
                return default
        lang = self.var_fish_language.get().strip()
        if lang not in FISHING_LANGUAGE_OPTIONS:
            lang = "auto"
        catches = _int_or(self.var_fish_catches.get(), 0)
        streak = _int_or(self.var_fish_streak.get(), 0)
        max_sec = _float_or(self.var_fish_max_sec.get(), 0.0, 0.0)
        lead = _float_or(self.var_fish_lead.get(), 0.20, 0.0)
        fps = _float_or(self.var_fish_fps.get(), 40.0, 1.0)
        args = [
            "fishing",
            "--language", lang,
            "--fps", f"{fps:g}",
            "--lead", f"{lead:g}",
            "--target-catches", str(catches),
            "--target-streak", str(streak),
            "--max-seconds", f"{max_sec:g}",
            "--stop-hotkey", "none",
        ]
        if self.var_fish_once.get():
            args.append("--once")
        if not self.var_fish_auto_nav.get():
            args.append("--no-auto-nav")
        return args

    def _run_args_for_standalone_play(self) -> list[str]:
        import re

        self.save_from_widgets(notify_user=False)
        pm = STANDALONE_METHOD_LABELS.get(self.var_standalone_play_method.get(), "chart")
        raw_song = self.var_standalone_song.get().strip()
        m_id = re.search(r"\((m\d{4})\)\s*$", raw_song, re.I)
        song_arg = m_id.group(1).lower() if m_id else raw_song

        diff_raw = self.var_standalone_difficulty.get().strip()
        diff_arg = (
            "auto"
            if diff_raw == "自动识别"
            else (diff_raw.lower() if diff_raw.upper() in ("EASY", "NORMAL", "HARD", "EXPERT") else "expert")
        )
        args = ["play", "--play-mode", pm, "-d", diff_arg]
        if song_arg:
            args += ["--song", song_arg]
        elif pm == "chart":
            args.append("--auto-detect")
        if self.var_standalone_loop.get():
            args.append("--loop")
        if self.var_standalone_no_life_guard.get():
            args.append("--no-life-guard")
        else:
            args.append("--life-guard")
        if pm == "chart":
            off_val = parse_chart_offset_ms(getattr(self.cfg.play, "chart_offset_ms", 0.0))
            args += ["--offset", format_chart_offset_ms(0.0 if off_val is None else off_val)]
            _append_chart_humanize_args(args, *(v.get() for v in self.humanize_vars["standalone"]))
        return args

    def _open_native_minigame_ui(self, kind: str, label: str) -> None:
        from .minigames import launch_upstream_minigame_ui

        try:
            launch_upstream_minigame_ui(kind)
            self._append_log("INFO", f"已打开{label}（该原生窗口仅适配 Steam PC 桌面版）")
        except Exception as e:
            messagebox.showerror("启动失败", str(e))

    def _on_main_action_click(self) -> None:
        if self._running or self._is_busy():
            self.stop_current_task()
        else:
            self.start_task_queue()

    def _run_selected_context_task(self) -> None:
        key = self._selected_task
        if key == "start":
            self.start_single_command(["start"], "启动游戏")
        elif key == "daily":
            self.start_single_command(["daily", "--jobs", self._selected_daily_jobs_arg()], "领取奖励")
        elif key in CLEAR_TASK_TO_PREFIX:
            self.start_quick_clear_mode(CLEAR_TASK_TO_PREFIX[key])
        elif key == "score":
            self.start_quick_score_farm()
        elif key == "ap_s":
            self.start_quick_ap_s()
        elif key == "high_low":
            self.start_single_command(self._run_args_for_high_low(), "猜高低")
        elif key == "fishing":
            self.start_single_command(self._run_args_for_fishing(), "自动钓鱼")
        elif key == STANDALONE_PLAY_KEY:
            self.start_single_command(self._run_args_for_standalone_play(), STANDALONE_PLAY_TITLE)

    def start_task_queue(self) -> None:
        self.save_from_widgets(notify_user=False)
        steps = build_task_queue_steps(
            self.task_order,
            {k: bool(v.get()) for k, v in self.queue_vars.items()},
            [k for k, var in self.daily_job_vars.items() if var.get()],
            None,
            self._run_args_for_score_farm() if self.var_q_score.get() else None,
            self._run_args_for_high_low() if self.var_q_high_low.get() else None,
            self._run_args_for_fishing() if self.var_q_fishing.get() else None,
            ap_s_args=self._run_args_for_ap_s() if self.var_q_ap_s.get() else None,
            clear_solo_args=self._run_args_for_clear_solo() if self.var_q_clear_solo.get() else None,
            clear_multi_grade_args=self._run_args_for_clear_multi_grade() if self.var_q_clear_multi_grade.get() else None,
            clear_multi_party_args=self._run_args_for_clear_multi_party() if self.var_q_clear_multi_party.get() else None,
        )

        if not steps:
            messagebox.showwarning("未勾选任务", "请在左侧任务列表中至少勾选一项要执行的任务！")
            return
        self._start_worker_sequence(steps)

    def start_quick_clear_mode(self, prefix: str) -> None:
        task_key = CLEAR_MODE_SPECS[prefix]["task_key"]
        args = self._run_args_for_clear_mode(prefix)
        self.start_single_command(args, TASK_TITLE_MAP[task_key])

    def start_quick_score_farm(self) -> None:
        args = self._run_args_for_score_farm()
        self.start_single_command(args, "目标刷分")

    def start_quick_ap_s(self) -> None:
        args = self._run_args_for_ap_s()
        self.start_single_command(args, "补 AP/S")

    def start_single_command(self, sub_argv: list[str], label: str) -> None:
        self.save_from_widgets(notify_user=False)
        self._start_worker_sequence([(sub_argv, label)])

    def start_single_command_script(self, full_cmd: list[str], label: str) -> None:
        self.start_single_script(full_cmd, label)

    def start_single_script(self, full_cmd: list[str], label: str) -> None:
        if self._is_busy():
            messagebox.showinfo("任务运行中", "当前已有任务正在运行，请先点击「停止任务」。")
            return
        cmd = list(full_cmd)
        if cmd and cmd[0] == sys.executable:
            cmd[0] = _resolve_worker_python()
        self._set_running_ui(True, label)
        self._stop_requested.clear()

        def worker() -> None:
            self._append_log("INFO", f"开始执行：{label}")
            all_ok = False
            proc: subprocess.Popen | None = None
            try:
                sub_env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT),
                    env=sub_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    **hidden_subprocess_kwargs(pipe_stdin=False),
                )
                self._worker_proc = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    if line.strip():
                        self._append_log("INFO", line.rstrip())
                rc = proc.wait()
                if rc == 0:
                    all_ok = True
                    self._append_log("OK", f"✔ {label} 完成")
                else:
                    self._append_log("ERROR", f"✖ {label} 退出码 {rc}")
            except Exception as e:
                self._append_log("ERROR", f"✖ 执行失败：{e}")
            finally:
                self._close_proc_pipes(proc)
                self._worker_proc = None
                try:
                    self.after(0, lambda ok=all_ok: self._on_worker_finished(ok))
                except Exception:
                    pass

        self._worker_thread = threading.Thread(target=worker, daemon=True)
        self._worker_thread.start()

    def _is_busy(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.is_alive()

    def _start_worker_sequence(self, steps: list[tuple[list[str], str]]) -> None:
        if self._is_busy():
            messagebox.showinfo("任务运行中", "当前已有任务正在运行，请先点击「停止任务」。")
            return
        self._stop_requested.clear()
        summary_name = " → ".join(label for _, label in steps)
        self._last_worker_summary = summary_name
        self._set_running_ui(True, summary_name)
        worker_py = _resolve_worker_python()
        # 在 Tkinter 主线程预先读取开关与配置路径，避免子线程访问 Tk Variable
        debug_log = bool(self.var_debug_log.get())
        config_path_str = str(self.config_path)

        def worker() -> None:
            all_ok = True
            for idx, (sub_argv, label) in enumerate(steps, 1):
                if self._stop_requested.is_set():
                    all_ok = False
                    break
                self._append_log("INFO", f"─── [{idx}/{len(steps)}] {label} ───")
                cmd = [
                    worker_py,
                    "-m",
                    "holodreams_auto",
                    "-c",
                    config_path_str,
                    "--json-log",
                    "--stdin-stop",
                ]
                if debug_log:
                    cmd.append("-v")
                cmd.extend(sub_argv)

                proc: subprocess.Popen | None = None
                try:
                    sub_env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(ROOT),
                        env=sub_env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        **hidden_subprocess_kwargs(pipe_stdin=True),
                    )
                    self._worker_proc = proc
                    assert proc.stdout is not None
                    for raw in proc.stdout:
                        line = raw.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                            lvl = str(rec.get("level", "INFO"))
                            msg = str(rec.get("msg", line))
                            self._append_log(lvl, msg)
                        except ValueError:
                            self._append_log("INFO", line)
                    rc = proc.wait()
                    self._worker_proc = None
                    if self._stop_requested.is_set():
                        self._append_log("WARNING", f"已手动停止：{label}")
                        all_ok = False
                        break
                    if rc != 0:
                        self._append_log("ERROR", f"✖ {label} 执行中断（退出码 {rc}）")
                        all_ok = False
                        break
                    self._append_log("OK", f"✔ {label} 已完成")
                except Exception as e:
                    self._append_log("ERROR", f"✖ 启动子进程失败：{e}")
                    all_ok = False
                    break
                finally:
                    self._close_proc_pipes(proc)
                    if self._worker_proc is proc:
                        self._worker_proc = None
            try:
                self.after(0, lambda ok=all_ok: self._on_worker_finished(ok))
            except Exception:
                pass

        self._worker_thread = threading.Thread(target=worker, daemon=True)
        self._worker_thread.start()

    def _refresh_hotkey_button(self) -> None:
        if not hasattr(self, "btn_hotkey_record"):
            return
        if self._recording_hotkey:
            self.btn_hotkey_record.configure(
                text="请按键... (Esc取消)",
                fg_color="#EFF6FF",
                hover_color="#DBEAFE",
                border_color=ACCENT,
                text_color=ACCENT,
            )
            return
        hk = normalize_stop_hotkey(self.var_stop_hotkey.get())
        label = f"{hk}（点击修改）" if hk != "none" else "已关闭（点击录制）"
        self.btn_hotkey_record.configure(
            text=label,
            fg_color=BG_CARD,
            hover_color=BG_ACTIVE_ROW,
            border_color=BORDER_CONTROL,
            text_color=TEXT_PRIMARY if hk != "none" else TEXT_MUTED,
        )

    def _toggle_hotkey_recording(self) -> None:
        if self._recording_hotkey:
            self._cancel_hotkey_recording()
            return
        self._recording_hotkey = True
        if hasattr(self, "_hotkey_watcher"):
            self._hotkey_watcher.set_paused(True)
        self._refresh_hotkey_button()
        try:
            self.focus_force()
            self._hotkey_bind_id = self.bind("<KeyPress>", self._on_hotkey_record_keypress, add="+")
        except Exception:
            self._hotkey_bind_id = None

    def _cancel_hotkey_recording(self) -> None:
        self._recording_hotkey = False
        if self._hotkey_bind_id is not None:
            try:
                self.unbind("<KeyPress>", self._hotkey_bind_id)
            except Exception:
                pass
            self._hotkey_bind_id = None
        if hasattr(self, "_hotkey_watcher"):
            self._hotkey_watcher.set_paused(False)
        self._refresh_hotkey_button()

    def _on_hotkey_record_keypress(self, event: Any) -> str | None:
        if not self._recording_hotkey:
            return None
        keysym = str(getattr(event, "keysym", "") or "")
        state = int(getattr(event, "state", 0) or 0)
        # 单独按 Esc 取消录制，不改动原快捷键（Windows Tk 中 0x0008 是 NumLock，不能当作修饰键）
        mod_mask = (0x0004 | 0x20000 | 0x0001) if os.name == "nt" else (0x0004 | 0x0008 | 0x20000 | 0x0001)
        if keysym == "Escape" and not (state & mod_mask):
            self._cancel_hotkey_recording()
            return "break"
        hk = tk_event_to_hotkey(event)
        if hk is None:
            # 用户只按下了 Ctrl/Alt/Shift 等修饰键，继续等待主键
            return "break"
        self._cancel_hotkey_recording()
        self._set_stop_hotkey(hk, persist=True, log=True)
        return "break"

    def _set_stop_hotkey(self, hotkey: str | None, *, persist: bool = True, log: bool = True) -> str:
        hk = normalize_stop_hotkey(hotkey)
        self.var_stop_hotkey.set(hk)
        self.cfg.device.stop_hotkey = hk
        if hasattr(self, "_hotkey_watcher"):
            self._hotkey_watcher.set_hotkey(hk)
        self._refresh_hotkey_button()
        if self._running and hasattr(self, "btn_main_start"):
            self.btn_main_start.configure(text=f"停止任务 ({hk})" if hk != "none" else "停止任务")
        if persist:
            save_config(self.cfg, self.config_path)
        if log:
            self._append_log("INFO", f"已设置全局停止快捷键为：{hk if hk != 'none' else '关闭'}")
        return hk

    def _schedule_global_stop_hotkey(self) -> None:
        try:
            self.after(0, self._on_global_stop_hotkey)
        except Exception:
            pass

    def _on_global_stop_hotkey(self) -> None:
        if not (self._running or self._is_busy()):
            return
        hk = normalize_stop_hotkey(self.cfg.device.stop_hotkey)
        self._append_log("WARNING", f"已按全局停止快捷键 ({hk})，立即停止任务...")
        self.stop_current_task()

    @staticmethod
    def _close_proc_pipes(proc: subprocess.Popen | None) -> None:
        """安全关闭子进程管道，避免 Windows pythonw 环境下子进程退出后 TextIOWrapper.__del__ 刷死管道报 Errno 22。"""
        if proc is None:
            return
        for name in ("stdin", "stdout", "stderr"):
            st = getattr(proc, name, None)
            if st is None:
                continue
            try:
                st.close()
            except (OSError, ValueError):
                pass

    def stop_current_task(self, *, wait: bool = False) -> None:
        self._stop_requested.set()
        proc = self._worker_proc
        if proc is not None and proc.poll() is None:
            self._append_log("WARNING", "正在发送停止信号...")
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.write("stop\n")
                    proc.stdin.flush()
                    proc.stdin.close()
            except (OSError, ValueError):
                pass
            if wait:
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
                if proc.poll() is None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=1.5)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                if proc.poll() is None:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            else:
                def _escalate() -> None:
                    if proc.poll() is not None:
                        return
                    try:
                        proc.terminate()
                        proc.wait(timeout=2.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                    if proc.poll() is None:
                        try:
                            proc.kill()
                        except OSError:
                            pass

                threading.Timer(2.5, _escalate).start()

    def _on_worker_finished(self, all_ok: bool = True) -> None:
        self._drain_log_queue()
        self._set_running_ui(False, "空闲就绪")
        self._refresh_records_view()
        if all_ok and not self._stop_requested.is_set():
            act = self.var_post_action.get()
            if act == "完成后提示音":
                try:
                    import winsound

                    winsound.MessageBeep(winsound.MB_ICONASTERISK)
                except Exception:
                    self.bell()
            elif act == "完成后弹窗通知":
                from .corner_popup import show_corner_popup

                summary_name = getattr(self, "_last_worker_summary", "")
                msg = (
                    f"已完成：{summary_name}\n全部已勾选任务均已执行完毕。"
                    if summary_name
                    else "已勾选的全部任务均已执行完成！"
                )
                if not show_corner_popup(title="HoloDreams-Auto · 任务完成", message=msg):
                    messagebox.showinfo("HoloDreams-Auto", msg)

    def _set_running_ui(self, running: bool, status_text: str) -> None:
        self._running = running
        if hasattr(self, "btn_run_selected"):
            self.btn_run_selected.configure(state="disabled" if running else "normal")
        if hasattr(self, "opt_profile"):
            self.opt_profile.configure(state="disabled" if running else "normal")
        if hasattr(self, "btn_profile_mgr"):
            self.btn_profile_mgr.configure(state="disabled" if running else "normal")
        if running:
            hk = normalize_stop_hotkey(self.cfg.device.stop_hotkey)
            self.btn_main_start.configure(
                text=f"停止任务 ({hk})" if hk != "none" else "停止任务",
                fg_color=DANGER,
                hover_color=DANGER_HOVER,
                border_width=0,
                text_color="#FFFFFF",
            )
            self.status_badge.configure(text=f"● 运行中：{status_text[:16]}", fg=ACCENT)
        else:
            self.btn_main_start.configure(
                fg_color=ACCENT,
                hover_color=ACCENT_HOVER,
                border_width=0,
                text_color="#FFFFFF",
            )
            self._refresh_start_button_label()
            self.status_badge.configure(text=f"● {status_text}", fg=SUCCESS)

    # ------------------------------------------------------------ 画面预览与诊断工具

    def preview_capture_and_switch(self) -> None:
        self._select_top_tab("tools")
        self.tools_seg.set("画面实时预览")
        self._switch_tools_view("画面实时预览")
        self._run_preview(mode="raw")

    def _run_preview(self, mode: str = "raw") -> None:
        cfg = self.save_from_widgets(notify_user=False)
        self.tools_seg.set("画面实时预览")
        self._switch_tools_view("画面实时预览")
        self.lbl_preview_info.configure(text="正在连接设备并截取画面...")

        def job() -> None:
            try:
                with open_device(cfg) as (source, _):
                    frame, _ = source.grab()
                h, w = frame.shape[:2]
                info_text = f"设备分辨率：{w}×{h}\n平台：{cfg.device.backend}"
                disp = frame.copy()

                if mode == "overlay":
                    disp = overlay_geometry(disp, Geometry(w, h, cfg.geometry), cfg)
                    info_text += "\n已叠加 6 轨分界线、判定线(绿)与视觉采样带(洋红)"
                elif mode == "grid":
                    disp = overlay_grid(disp)
                    info_text += "\n已叠加 1280×720 标准坐标网格"
                elif mode == "ocr":
                    ocr = open_ocr(cfg)
                    items = ocr.read(frame)
                    scr = classify(items)
                    sx, sy = w / 1280.0, h / 720.0
                    for it in items:
                        x0, y0 = round(it.x * sx), round(it.y * sy)
                        x1, y1 = round((it.x + it.w) * sx), round((it.y + it.h) * sy)
                        cv2.rectangle(disp, (x0, y0), (x1, y1), (0, 180, 90), 2)
                    info_text = f"识别画面：{scr} ({scr.name})\n文字框：{len(items)} 处\n分辨率：{w}×{h}"
                    self._append_log("INFO", f"画面识别结果：{scr} ({scr.name})，共 {len(items)} 处文字")
                    for it in items[:25]:
                        self._append_log("DEBUG", f"  ({it.x:4.0f},{it.y:4.0f}) {it.text}")

                out_dir = ROOT / "debug"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f"gui_preview_{mode}.png"
                cv2.imwrite(str(out_path), disp)

                rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                self.after(0, lambda: self._update_preview_widget(pil_img, info_text, out_path))
            except Exception as e:
                self._append_log("ERROR", f"截图/预览失败：{e}")
                self.after(0, lambda err=str(e): self.lbl_preview_info.configure(text=f"连接或截图失败：\n{err}"))

        threading.Thread(target=job, daemon=True).start()

    def _update_preview_widget(self, pil_img: Image.Image, info_text: str, saved_path: Path) -> None:
        box_w = max(480, self.lbl_preview_image.winfo_width() - 20)
        box_h = max(270, self.lbl_preview_image.winfo_height() - 20)
        iw, ih = pil_img.size
        scale = min(box_w / max(1, iw), box_h / max(1, ih))
        disp_w, disp_h = max(1, round(iw * scale)), max(1, round(ih * scale))
        self._preview_ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(disp_w, disp_h))
        self.lbl_preview_image.configure(image=self._preview_ctk_img, text="")
        self.lbl_preview_info.configure(text=f"{info_text}\n\n已保存至：\n{saved_path.name}")

    def _launch_ui_inspector(self) -> None:
        self.save_from_widgets(notify_user=False)
        subprocess.Popen(
            [_resolve_worker_python(), str(ROOT / "tools" / "ui_inspector.py"), "-c", str(self.config_path)],
            cwd=str(ROOT),
            **hidden_subprocess_kwargs(pipe_stdin=False),
        )
        self._append_log("INFO", "已打开交互式坐标拾取窗口 (tools/ui_inspector.py)")

    # ------------------------------------------------------------ 记录与日志

    def _refresh_records_view(self) -> None:
        store = RecordStore(ROOT / "data")
        all_recs = store.history(limit=None)
        recent = all_recs[-30:][::-1]
        fc_count = sum(1 for r in all_recs if r.is_fc)
        ap_count = sum(1 for r in all_recs if r.is_ap)
        summary = f"共 {len(all_recs)} 局  |  FC {fc_count}  |  AP {ap_count}  |  学习偏移 {store.learned_offset_ms:+.1f}ms"
        if hasattr(self, "lbl_records_summary"):
            self.lbl_records_summary.configure(text=f"本地演出记录（{summary}）")
        if hasattr(self, "txt_records"):
            self.txt_records.configure(state="normal")
            self.txt_records.delete("1.0", "end")
            if not recent:
                self.txt_records.insert("end", "暂无演出记录。运行「打歌清体力」后将在此处显示。\n")
            else:
                for r in recent:
                    ev_bits = []
                    if r.event_pt_gained is not None or r.event_pt_total is not None:
                        ev_bits.append(f"Pt+{r.event_pt_gained or 0}/{r.event_pt_total or '?'}")
                    if r.event_badges_gained is not None or r.event_badges_held is not None:
                        ev_bits.append(f"徽章+{r.event_badges_gained or 0}/{r.event_badges_held or '?'}")
                    ev_str = f"  [{' '.join(ev_bits)}]" if ev_bits else ""
                    line = f"[{r.timestamp}] {r.title} [{r.difficulty.upper()}]  {r.counts.summary()}{ev_str}  (offset={r.offset_ms:+.1f}ms)\n"
                    self.txt_records.insert("end", line)
            self.txt_records.configure(state="disabled")

    def _append_log(self, level: str, message: str) -> None:
        lvl = level.upper()
        tag = "info"
        if lvl in ("ERROR", "CRITICAL") or message.startswith("✖"):
            tag = "err"
        elif lvl == "WARNING":
            tag = "warn"
        elif lvl == "DEBUG":
            tag = "debug"
        elif lvl == "OK" or message.startswith("✔") or "已完成" in message or "已领取" in message:
            tag = "ok"
        ts = time.strftime("%H:%M:%S")
        self._log_queue.put((ts, tag, f" {message}\n"))

    def _drain_log_queue(self) -> None:
        max_log_lines = 2000
        inserted = False
        try:
            stick_bottom = float(self.log_box._textbox.yview()[1]) >= 0.97
        except Exception:
            stick_bottom = True
        try:
            while True:
                ts, tag, body = self._log_queue.get_nowait()
                if not inserted:
                    self.log_box.configure(state="normal")
                    inserted = True
                self.log_box._textbox.insert("end", ts, "ts")
                self.log_box._textbox.insert("end", body, tag)
        except queue.Empty:
            pass
        if inserted:
            try:
                line_count = int(self.log_box._textbox.index("end-1c").split(".")[0])
                if line_count > max_log_lines:
                    trim = line_count - max_log_lines
                    self.log_box._textbox.delete("1.0", f"{trim + 1}.0")
            except Exception:
                pass
            if stick_bottom:
                self.log_box.see("end")
            self.log_box.configure(state="disabled")

    def _poll_log_queue(self) -> None:
        self._drain_log_queue()
        self._log_poll_after_id = self.after(80, self._poll_log_queue)

    def _clear_log(self) -> None:
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

    def _copy_log(self) -> None:
        try:
            content = self.log_box._textbox.get("1.0", "end-1c")
            self.clipboard_clear()
            self.clipboard_append(content)
            self.update_idletasks()
            self._show_toast("✔ 日志已复制到剪贴板", kind="ok")
        except Exception:
            pass

    @staticmethod
    def _open_folder(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(path))

    def _chart_cache_dir_path(self) -> Path:
        raw = str(getattr(self.cfg.play, "chart_cache_dir", "data/charts") or "data/charts")
        p = Path(raw)
        return p if p.is_absolute() else (ROOT / p)

    def _format_chart_cache_status(self) -> str:
        cnt = cached_chart_count(self._chart_cache_dir_path())
        return f"本地谱面：已缓存 {cnt} 份"

    def _safe_after(self, fn: Callable[[], None]) -> None:
        if getattr(self, "_destroyed", False):
            return
        try:
            self.after(0, fn)
        except Exception:
            pass

    def _add_chart_offset_row(self, panel: Any) -> None:
        """在所有看谱打歌参数面板中添加方案级共享「看谱判定偏移微调（ms）」步进控件。"""
        def _nudge_offset(delta: float) -> None:
            cur = parse_chart_offset_ms(self.var_chart_offset_ms.get())
            base_val = 0.0 if cur is None else cur
            next_val = max(CHART_OFFSET_MIN_MS, min(CHART_OFFSET_MAX_MS, round(base_val + delta, 1)))
            self.var_chart_offset_ms.set(format_chart_offset_ms(next_val))

        def _build(row: tk.Frame) -> tk.Frame:
            box = self._flat(row, bg=BG_CARD)
            self._outline_btn(box, "-0.5", lambda: _nudge_offset(-0.5), width=46, height=28, font_size=11).pack(
                side="left", padx=(0, 4)
            )
            ctk.CTkEntry(box, width=72, textvariable=self.var_chart_offset_ms, **self._entry_style()).pack(
                side="left", padx=(0, 4)
            )
            self._outline_btn(box, "+0.5", lambda: _nudge_offset(0.5), width=46, height=28, font_size=11).pack(
                side="left"
            )
            return box

        self._form_row(
            panel,
            "看谱判定偏移微调（ms）",
            _build,
            hint="看谱专用（与视觉隔离），负值提前、正值延后，改一处全部看谱模式共用",
        )

    def _add_chart_humanize_rows(self, panel: Any, prefix: str) -> None:
        """在单个功能的看谱打歌参数面板中添加独立「拟人化随机偏移（看谱）」开关与参数行。"""
        var_en, var_cnt, var_min, var_max = self.humanize_vars[prefix]
        wrap = self._flat(panel, bg=BG_CARD)
        wrap.pack(fill="x")

        self._form_row(
            wrap,
            "拟人化随机偏移（看谱）",
            lambda r: ctk.CTkCheckBox(
                r,
                text="每局随机挑 N 颗安全单键加大偏移",
                variable=var_en,
                checkbox_width=18,
                checkbox_height=18,
                border_width=1.5,
                fg_color=ACCENT,
                border_color=BORDER_CONTROL,
                font=self._font(12),
                bg_color=BG_CARD,
            ),
            hint="仅对当前功能生效，与其他模式独立；默认关闭，28~42ms 稳落普通 PERFECT 保 AP",
        )

        detail_wrap = self._flat(wrap, bg=BG_CARD)

        def _build_detail(row: tk.Frame) -> tk.Frame:
            box = self._flat(row, bg=BG_CARD)
            self._label(box, "键数 N", size=11, color=TEXT_SECONDARY, bg=BG_CARD).pack(side="left", padx=(0, 4))
            ctk.CTkEntry(box, width=54, textvariable=var_cnt, **self._entry_style()).pack(
                side="left", padx=(0, 8)
            )
            self._label(box, "幅度(ms)", size=11, color=TEXT_SECONDARY, bg=BG_CARD).pack(side="left", padx=(0, 4))
            ctk.CTkEntry(box, width=54, textvariable=var_min, **self._entry_style()).pack(
                side="left", padx=(0, 3)
            )
            self._label(box, "~", size=11, color=TEXT_SECONDARY, bg=BG_CARD).pack(side="left", padx=(0, 3))
            ctk.CTkEntry(box, width=54, textvariable=var_max, **self._entry_style()).pack(
                side="left"
            )
            return box

        self._form_row(detail_wrap, "随机键数与幅度", _build_detail, hint="范围 0~500 颗 / ±0~120ms（68~85ms 可随机出 GREAT 保 FC）")

        def _sync_visibility(*_args: Any) -> None:
            try:
                if not detail_wrap.winfo_exists():
                    return
                if var_en.get():
                    if not detail_wrap.winfo_ismapped():
                        detail_wrap.pack(fill="x")
                else:
                    detail_wrap.pack_forget()
            except tk.TclError:
                pass

        var_en.trace_add("write", _sync_visibility)
        _sync_visibility()

    def _add_chart_sync_row(self, panel: Any) -> None:
        """在打歌/看谱参数面板中添加「同步全部谱面」按钮与本地缓存数显示。"""
        def _build(row: tk.Frame) -> tk.Frame:
            box = self._flat(row, bg=BG_CARD)
            btn = ctk.CTkButton(
                box,
                text="同步全部谱面",
                width=98,
                height=26,
                corner_radius=5,
                font=self._font(11),
                fg_color=BG_CARD,
                hover_color=BG_HOVER,
                text_color=TEXT_PRIMARY,
                border_width=1,
                border_color=BORDER_CONTROL,
                cursor="hand2",
                command=self._toggle_chart_sync,
            )
            btn.pack(side="left")
            self._chart_sync_buttons.append(btn)
            self._label(
                box,
                textvariable=self.var_chart_cache_status,
                size=11,
                color=TEXT_SECONDARY,
                bg=BG_CARD,
                anchor="w",
            ).pack(side="left", padx=(8, 0))
            return box

        self._form_row(panel, "看谱谱面库", _build)

    def _set_chart_sync_buttons(self, *, text: str, state: str = "normal") -> None:
        for btn in list(self._chart_sync_buttons):
            try:
                if btn.winfo_exists():
                    btn.configure(text=text, state=state)
            except Exception:
                pass

    def _toggle_chart_sync(self) -> None:
        """启动或取消后台全曲库谱面增量同步（严格在主线程预读配置并用 after 刷新 UI）。"""
        if self._chart_sync_thread is not None and self._chart_sync_thread.is_alive():
            self._chart_sync_stop.set()
            self._set_chart_sync_buttons(text="取消中...", state="disabled")
            self.var_chart_cache_status.set("正在取消谱面同步...")
            self._append_log("WARN", "已请求取消谱面库同步，等待当前下载收尾...")
            return

        cache_dir = self._chart_cache_dir_path()
        self._chart_sync_stop.clear()
        self._set_chart_sync_buttons(text="取消同步", state="normal")
        self.var_chart_cache_status.set("正在刷新远端曲目索引...")
        self._append_log("INFO", f"开始增量同步全部公开谱面至 {cache_dir} ...")

        stop_ev = self._chart_sync_stop

        def _worker() -> None:
            t0 = time.monotonic()
            last_ui = [0.0]

            def _progress(done: int, total: int, st: dict[str, int]) -> None:
                now_ts = time.monotonic()
                if done < total and (now_ts - last_ui[0]) < 0.15:
                    return
                last_ui[0] = now_ts
                msg = f"同步中 {done}/{total}（+{st['downloaded']}）"
                self._safe_after(lambda m=msg: self.var_chart_cache_status.set(m))

            try:
                stats = sync_all_charts(
                    cache_dir=cache_dir,
                    refresh_index=True,
                    force=False,
                    max_workers=6,
                    progress_cb=_progress,
                    stop=stop_ev,
                )
                elapsed = time.monotonic() - t0
                cnt, total_bytes = cached_chart_stats(cache_dir)
                total_mb = total_bytes / (1024.0 * 1024.0)
                cancel_part = f"、已取消 {stats['cancelled']}" if stats.get("cancelled") else ""
                level = "WARN" if stop_ev.is_set() or stats.get("failed", 0) > 0 else "OK"
                self._append_log(
                    level,
                    f"谱面同步结束（{elapsed:.1f}s）：新增 {stats['downloaded']}、跳过 {stats['skipped']}、"
                    f"无谱 {stats['missing']}、失败 {stats['failed']}{cancel_part}；"
                    f"本地共缓存 {cnt} 份（{total_mb:.2f} MB）。",
                )
            except (ChartError, OSError, ValueError) as exc:
                self._append_log("ERROR", f"谱面库同步失败：{exc}")
            finally:
                final_text = f"本地谱面：已缓存 {cached_chart_count(cache_dir)} 份"

                def _finish() -> None:
                    self._set_chart_sync_buttons(text="同步全部谱面", state="normal")
                    self.var_chart_cache_status.set(final_text)

                self._safe_after(_finish)

        t = threading.Thread(target=_worker, name="chart-sync", daemon=True)
        self._chart_sync_thread = t
        t.start()

    def destroy(self) -> None:
        self._destroyed = True
        if hasattr(self, "_chart_sync_stop"):
            self._chart_sync_stop.set()
        for aid_attr in ("_log_poll_after_id", "_toast_after_id", "_restore_reveal_id"):
            after_id = getattr(self, aid_attr, None)
            if after_id is not None:
                try:
                    self.after_cancel(after_id)
                except Exception:
                    pass
                setattr(self, aid_attr, None)
        for panel in getattr(self, "_ctx_panels", {}).values():
            if isinstance(panel, _SmoothScrollFrame):
                try:
                    panel.scroll_to_top()
                except Exception:
                    pass
        if getattr(self, "_recording_hotkey", False):
            self._cancel_hotkey_recording()
        if hasattr(self, "_hotkey_watcher"):
            self._hotkey_watcher.stop()
        super().destroy()

    def _on_close(self) -> None:
        if hasattr(self, "_chart_sync_stop"):
            self._chart_sync_stop.set()
        if self._is_busy():
            if not messagebox.askyesno("任务运行中", "当前仍有自动化任务正在运行，确定要停止并关闭窗口吗？"):
                return
            self.stop_current_task(wait=True)
        self.save_from_widgets(notify_user=False)
        self.destroy()


def _is_windows_admin() -> bool:
    """判断当前进程在 Windows 下是否已具备管理员权限（非 Windows 平台返回 True）。"""
    if os.name != "nt":
        return True
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def _relaunch_as_admin(config_path: str = "config.yaml", profile: str | None = None) -> bool:
    """通过 Windows 原生 UAC（ShellExecuteW runas）以管理员身份无黑框重启可视化界面。"""
    if os.name != "nt":
        return False
    cur_exe = Path(sys.executable)
    pyw_exe = cur_exe.with_name("pythonw.exe")
    exe = pyw_exe if pyw_exe.exists() else cur_exe
    entry_is_pyw = bool(sys.argv) and Path(sys.argv[0]).name.lower() == "run_gui.pyw"
    if entry_is_pyw and config_path == "config.yaml" and not profile and (ROOT / "run_gui.pyw").exists():
        args = [str(ROOT / "run_gui.pyw"), "--elevated-retry"]
    else:
        args = ["-m", "holodreams_auto.gui", "--config", str(config_path)]
        if profile:
            args.extend(["--profile", str(profile)])
        args.append("--elevated-retry")
    params = subprocess.list2cmdline(args)
    try:
        rc = ctypes.windll.shell32.ShellExecuteW(None, "runas", str(exe), params, str(ROOT), 1)
        return int(rc) > 32
    except Exception:
        return False


_DEFAULT_TK_APP = HoloDreamsApp


def launch_gui(
    config_path: str = "config.yaml",
    profile: str | None = None,
    *,
    auto_elevate: bool = True,
    legacy: bool = False,
) -> int:
    if (
        os.name == "nt"
        and auto_elevate
        and "--elevated-retry" not in sys.argv
        and "--no-elevate" not in sys.argv
        and os.environ.get("HOLODREAMS_NO_AUTO_ELEVATE") != "1"
        and not _is_windows_admin()
    ):
        if _relaunch_as_admin(config_path=config_path, profile=profile):
            return 0
    _set_windows_app_id()
    use_web = (
        not legacy
        and "--legacy-gui" not in sys.argv
        and os.environ.get("HOLODREAMS_LEGACY_GUI") != "1"
        and HoloDreamsApp is _DEFAULT_TK_APP
    )
    if use_web:
        try:
            from .gui_web import launch_web_gui

            return launch_web_gui(config_path=config_path, profile=profile)
        except ImportError:
            pass
    app = HoloDreamsApp(config_path=config_path, profile=profile)
    app.mainloop()
    return 0


if __name__ == "__main__":
    import argparse

    _p = argparse.ArgumentParser(add_help=False)
    _p.add_argument("--config", default="config.yaml")
    _p.add_argument("--profile", default=None)
    _p.add_argument("--no-elevate", action="store_true")
    _p.add_argument("--legacy-gui", action="store_true")
    _ns, _ = _p.parse_known_args()
    sys.exit(
        launch_gui(
            config_path=_ns.config,
            profile=_ns.profile,
            auto_elevate=not _ns.no_elevate,
            legacy=_ns.legacy_gui,
        )
    )
