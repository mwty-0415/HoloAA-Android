"""Windows PC 桌面端（Steam 版 hololive Dreams，App ID 4282500）窗口截图与前台键鼠输入后端。

支持：
1. 窗口查找与启动：自动匹配 ``UnityWndClass`` 及 ``hololive Dreams`` / ``hololive ドリームス`` 窗口标题，
   排除自身 GUI 与浏览器窗口；未运行时可通过 ``steam://rungameid/4282500`` 或 ``pc_exe_path`` 启动。
2. 客户区高速截图 (:class:`Win32FrameSource`)：优先使用 ``PrintWindow(..., PW_RENDERFULLCONTENT)``，
   必要时置前并回退 ``BitBlt``，返回 BGR ``ndarray``。
3. 前台键鼠模拟 (:class:`Win32Touch`)：
   - 自动将游戏窗口置前，使用真实前台鼠标（``SetCursorPos`` + ``mouse_event``）完成 UI 点击与拖动；
   - 音游 6 轨（``finger 0..5``）使用带硬件扫描码的前台键盘模拟（默认 ``S, D, F, J, K, L``）支持多押与长条。
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.wintypes as wt
import logging
import os
import re
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

try:
    import cv2 as _cv2
except Exception:  # pragma: no cover - 无 OpenCV 极简环境优雅回退
    _cv2 = None  # type: ignore[assignment]

from ..config import DeviceConfig
from .base import hidden_subprocess_kwargs

logger = logging.getLogger(__name__)
_STEAM_APP_ID_RE = re.compile(r"^\d+$")
_SAFE_KILL_IMAGE_TOKENS = ("hololive", "holodreams")

# Win32 常量
PW_CLIENTONLY = 0x00000001
PW_RENDERFULLCONTENT = 0x00000002
SRCCOPY = 0x00CC0020
BI_RGB = 0
DIB_RGB_COLORS = 0
SW_RESTORE = 9
HWND_TOPMOST = -1
HWND_NOTOPMOST = -2
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_SHOWWINDOW = 0x0040

# PC 版常见窗口标题候选
TITLE_CANDIDATES = (
    "hololive Dreams",
    "hololive-Dreams",
    "hololive ドリームス",
    "ホロドリ",
    "hololiveDreams",
)

# 排除本助手自身、浏览器、资源管理器与终端窗口，防止按 "hololive" 模糊匹配时误附着到错误窗口
_EXCLUDED_WINDOW_CLASSES = frozenset(
    {
        "tk",
        "tktoplevel",
        "chrome_widgetwin_1",
        "mozillawindowclass",
        "cabinetwclass",
        "consolewindowclass",
        "cascadia_hosting_window_class",
        "applicationframewindow",
    }
)
_EXCLUDED_TITLE_TOKENS = ("holoaa", "holodreams-auto", "全自动助手")

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
TOKEN_QUERY = 0x0008
TOKEN_ELEVATION = 20
GA_ROOT = 2


# 直接复用 ctypes.wintypes.RECT / POINT，避免 third_party/high_low/auto_bot.py 给全局 user32.GetClientRect 设置 LP_RECT 后发生 ctypes.ArgumentError
_RECT = wt.RECT
_POINT = wt.POINT


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.c_uint32),
        ("biWidth", ctypes.c_int32),
        ("biHeight", ctypes.c_int32),
        ("biPlanes", ctypes.c_uint16),
        ("biBitCount", ctypes.c_uint16),
        ("biCompression", ctypes.c_uint32),
        ("biSizeImage", ctypes.c_uint32),
        ("biXPelsPerMeter", ctypes.c_int32),
        ("biYPelsPerMeter", ctypes.c_int32),
        ("biClrUsed", ctypes.c_uint32),
        ("biClrImportant", ctypes.c_uint32),
    ]


def _configure_win32_types() -> None:
    """为本模块用到的 Win32 API 统一声明 64 位安全的 argtypes / restype。

    防止 64 位 Windows 下句柄值超过 32 位 int 上限（或与 ``third_party/high_low/auto_bot.py`` 共享全局
    ``ctypes.windll`` 时出现 ``HBITMAP``/``HDC`` 溢出 ``OverflowError: int too long to convert`` 或 ``LP_RECT`` 类型冲突）。
    """
    if os.name != "nt":
        return
    u32 = ctypes.windll.user32
    g32 = ctypes.windll.gdi32
    k32 = ctypes.windll.kernel32
    adv = ctypes.windll.advapi32

    g32.CreateCompatibleDC.argtypes = [wt.HDC]
    g32.CreateCompatibleDC.restype = wt.HDC
    g32.CreateCompatibleBitmap.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int]
    g32.CreateCompatibleBitmap.restype = wt.HBITMAP
    g32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
    g32.SelectObject.restype = wt.HGDIOBJ
    g32.GetDIBits.argtypes = [wt.HDC, wt.HBITMAP, wt.UINT, wt.UINT, ctypes.c_void_p, ctypes.c_void_p, wt.UINT]
    g32.GetDIBits.restype = ctypes.c_int
    g32.BitBlt.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.HDC, ctypes.c_int, ctypes.c_int, wt.DWORD]
    g32.BitBlt.restype = wt.BOOL
    g32.DeleteObject.argtypes = [wt.HGDIOBJ]
    g32.DeleteObject.restype = wt.BOOL
    g32.DeleteDC.argtypes = [wt.HDC]
    g32.DeleteDC.restype = wt.BOOL

    u32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
    u32.GetClientRect.restype = wt.BOOL
    u32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
    u32.ClientToScreen.restype = wt.BOOL
    u32.GetDC.argtypes = [wt.HWND]
    u32.GetDC.restype = wt.HDC
    u32.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
    u32.ReleaseDC.restype = ctypes.c_int
    u32.PrintWindow.argtypes = [wt.HWND, wt.HDC, wt.UINT]
    u32.PrintWindow.restype = wt.BOOL
    u32.IsWindow.argtypes = [wt.HWND]
    u32.IsWindow.restype = wt.BOOL
    u32.IsWindowVisible.argtypes = [wt.HWND]
    u32.IsWindowVisible.restype = wt.BOOL
    u32.IsIconic.argtypes = [wt.HWND]
    u32.IsIconic.restype = wt.BOOL
    u32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
    u32.ShowWindow.restype = wt.BOOL
    u32.GetForegroundWindow.argtypes = []
    u32.GetForegroundWindow.restype = wt.HWND
    u32.SetForegroundWindow.argtypes = [wt.HWND]
    u32.SetForegroundWindow.restype = wt.BOOL
    u32.BringWindowToTop.argtypes = [wt.HWND]
    u32.BringWindowToTop.restype = wt.BOOL
    u32.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.UINT]
    u32.SetWindowPos.restype = wt.BOOL
    u32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
    u32.GetWindowThreadProcessId.restype = wt.DWORD
    u32.AttachThreadInput.argtypes = [wt.DWORD, wt.DWORD, wt.BOOL]
    u32.AttachThreadInput.restype = wt.BOOL
    u32.GetAncestor.argtypes = [wt.HWND, wt.UINT]
    u32.GetAncestor.restype = wt.HWND
    u32.WindowFromPoint.argtypes = [wt.POINT]
    u32.WindowFromPoint.restype = wt.HWND
    u32.FindWindowW.argtypes = [wt.LPCWSTR, wt.LPCWSTR]
    u32.FindWindowW.restype = wt.HWND
    u32.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
    u32.GetClassNameW.restype = ctypes.c_int
    u32.GetWindowTextLengthW.argtypes = [wt.HWND]
    u32.GetWindowTextLengthW.restype = ctypes.c_int
    u32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
    u32.GetWindowTextW.restype = ctypes.c_int
    u32.GetCursorInfo.argtypes = [ctypes.c_void_p]
    u32.GetCursorInfo.restype = wt.BOOL
    u32.GetClipCursor.argtypes = [ctypes.POINTER(wt.RECT)]
    u32.GetClipCursor.restype = wt.BOOL
    u32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
    u32.SetCursorPos.restype = wt.BOOL
    u32.GetSystemMetrics.argtypes = [ctypes.c_int]
    u32.GetSystemMetrics.restype = ctypes.c_int
    u32.MapVirtualKeyW.argtypes = [wt.UINT, wt.UINT]
    u32.MapVirtualKeyW.restype = wt.UINT
    u32.SendInput.argtypes = [wt.UINT, ctypes.c_void_p, ctypes.c_int]
    u32.SendInput.restype = wt.UINT
    u32.MonitorFromWindow.argtypes = [wt.HWND, wt.DWORD]
    u32.MonitorFromWindow.restype = wt.HMONITOR
    u32.GetMonitorInfoW.argtypes = [wt.HMONITOR, ctypes.c_void_p]
    u32.GetMonitorInfoW.restype = wt.BOOL
    u32.EnumDisplaySettingsW.argtypes = [wt.LPCWSTR, wt.DWORD, ctypes.c_void_p]
    u32.EnumDisplaySettingsW.restype = wt.BOOL
    u32.EnumDisplayMonitors.argtypes = [wt.HDC, ctypes.c_void_p, ctypes.c_void_p, wt.LPARAM]
    u32.EnumDisplayMonitors.restype = wt.BOOL

    k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    k32.OpenProcess.restype = wt.HANDLE
    k32.CloseHandle.argtypes = [wt.HANDLE]
    k32.CloseHandle.restype = wt.BOOL
    k32.GetCurrentThreadId.argtypes = []
    k32.GetCurrentThreadId.restype = wt.DWORD

    adv.OpenProcessToken.argtypes = [wt.HANDLE, wt.DWORD, ctypes.POINTER(wt.HANDLE)]
    adv.OpenProcessToken.restype = wt.BOOL
    adv.GetTokenInformation.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD)]
    adv.GetTokenInformation.restype = wt.BOOL

    try:
        dwm = ctypes.windll.dwmapi
        dwm.DwmGetCompositionTimingInfo.argtypes = [wt.HWND, ctypes.c_void_p]
        dwm.DwmGetCompositionTimingInfo.restype = ctypes.c_long
    except Exception:
        pass
    try:
        dxgi = ctypes.windll.dxgi
        dxgi.CreateDXGIFactory1.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        dxgi.CreateDXGIFactory1.restype = ctypes.c_long
    except Exception:
        pass
    try:
        d3d11 = ctypes.windll.d3d11
        d3d11.D3D11CreateDevice.argtypes = [
            ctypes.c_void_p,
            wt.UINT,
            wt.HMODULE,
            wt.UINT,
            ctypes.c_void_p,
            wt.UINT,
            wt.UINT,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(wt.UINT),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        d3d11.D3D11CreateDevice.restype = ctypes.c_long
    except Exception:
        pass


_configure_win32_types()


def _enable_dpi_awareness() -> None:
    if os.name != "nt":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _window_title_cfg(cfg: DeviceConfig) -> str:
    return getattr(cfg, "window_title", "") or getattr(cfg, "pc_window_title", "") or "hololive"


def _window_class_cfg(cfg: DeviceConfig) -> str:
    return getattr(cfg, "window_class", "") or getattr(cfg, "pc_window_class", "")


def _is_pid_elevated(pid: int) -> bool | None:
    """检查指定进程是否以 Windows 管理员权限（高完整性级别）运行；无法查询返回 None。"""
    if os.name != "nt" or not pid:
        return None
    k32 = ctypes.windll.kernel32
    adv = ctypes.windll.advapi32
    h_proc = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not h_proc:
        return None
    try:
        h_tok = wt.HANDLE()
        if not adv.OpenProcessToken(h_proc, TOKEN_QUERY, ctypes.byref(h_tok)):
            return None
        try:
            elev = wt.DWORD()
            ret = wt.DWORD()
            if not adv.GetTokenInformation(h_tok, TOKEN_ELEVATION, ctypes.byref(elev), ctypes.sizeof(elev), ctypes.byref(ret)):
                return None
            return bool(elev.value)
        finally:
            k32.CloseHandle(h_tok)
    finally:
        k32.CloseHandle(h_proc)


def is_self_elevated() -> bool:
    """返回当前 Python 进程是否具有管理员权限。"""
    if os.name != "nt":
        return False
    return bool(_is_pid_elevated(os.getpid()))


def get_window_pid(hwnd: int) -> int:
    if os.name != "nt" or not hwnd:
        return 0
    pid = wt.DWORD()
    ctypes.windll.user32.GetWindowThreadProcessId(int(hwnd), ctypes.byref(pid))
    return int(pid.value)


def check_window_elevation(hwnd: int) -> None:
    """若游戏窗口为管理员权限而本程序为普通权限，立即报错提示用户（避免 Windows UIPI 静默拦截截图与点击）。"""
    if os.name != "nt" or not hwnd:
        return
    pid = get_window_pid(hwnd)
    if not pid:
        return
    target_elev = _is_pid_elevated(pid)
    if target_elev is True and not is_self_elevated():
        raise RuntimeError(
            f"检测到 PC 版《hololive Dreams》(PID={pid}) 正在以「管理员权限」运行，而本助手当前为普通权限，"
            "Windows 安全机制 (UIPI) 会拦截全部截图与鼠标点击（会导致画面错抓到遮挡窗口或点击完全无效）。\n"
            "解决方法：请右键「启动可视化界面.bat」选择「以管理员身份运行」（或取消 Steam / 游戏 exe 的管理员权限属性）后重试！"
        )


def _is_candidate_game_window(title: str, class_name: str, pid: int, explicit_cls: str | None) -> bool:
    """过滤掉本助手自身、浏览器、资源管理器等无关窗口，防止模糊标题匹配误抓。"""
    if pid and pid == os.getpid():
        return False
    t_low = title.strip().lower()
    if any(tok in t_low for tok in _EXCLUDED_TITLE_TOKENS):
        return False
    if not explicit_cls and class_name.strip().lower() in _EXCLUDED_WINDOW_CLASSES:
        return False
    return True


def _bring_window_to_front(hwnd: int) -> None:
    if os.name != "nt" or not hwnd:
        return
    user32 = ctypes.windll.user32
    k32 = ctypes.windll.kernel32
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
        time.sleep(0.08)
    fg = int(user32.GetForegroundWindow() or 0)
    if fg == int(hwnd):
        return
    # 借 AttachThreadInput 确保从本助手或其他窗口切焦点到 Steam Unity 游戏窗口时稳定置前
    cur_tid = int(k32.GetCurrentThreadId())
    fg_tid = int(user32.GetWindowThreadProcessId(fg, None)) if fg else 0
    tgt_tid = int(user32.GetWindowThreadProcessId(int(hwnd), None))
    attached_fg = False
    attached_tgt = False
    try:
        if fg_tid and fg_tid != cur_tid:
            attached_fg = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
        if tgt_tid and tgt_tid != cur_tid and tgt_tid != fg_tid:
            attached_tgt = bool(user32.AttachThreadInput(cur_tid, tgt_tid, True))
        user32.BringWindowToTop(int(hwnd))
        user32.SetForegroundWindow(int(hwnd))
        if int(user32.GetForegroundWindow() or 0) != int(hwnd):
            # 若受 Windows 前台焦点锁限制，先临时置顶再取消置顶（64 位下用 wt.HWND 防止 -1/-2 指针截断）
            user32.SetWindowPos(wt.HWND(int(hwnd)), wt.HWND(HWND_TOPMOST), 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
            user32.SetWindowPos(wt.HWND(int(hwnd)), wt.HWND(HWND_NOTOPMOST), 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
            user32.SetForegroundWindow(wt.HWND(int(hwnd)))
    finally:
        if attached_tgt:
            user32.AttachThreadInput(cur_tid, tgt_tid, False)
        if attached_fg:
            user32.AttachThreadInput(cur_tid, fg_tid, False)
    time.sleep(0.08)


def _is_window_occluded(hwnd: int) -> bool:
    """检查目标窗口客户区中心点是否正被其它窗口遮挡。"""
    if os.name != "nt" or not hwnd:
        return False
    user32 = ctypes.windll.user32
    rect = _RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return False
    pt = _POINT((rect.right - rect.left) // 2, (rect.bottom - rect.top) // 2)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return False
    top_hwnd = user32.WindowFromPoint(pt)
    if not top_hwnd:
        return False
    root_top = user32.GetAncestor(top_hwnd, GA_ROOT) or top_hwnd
    root_target = user32.GetAncestor(hwnd, GA_ROOT) or hwnd
    return int(root_top) != int(root_target)


def find_game_hwnd(cfg: DeviceConfig) -> int:
    """查找 PC 版 hololive Dreams 窗口句柄，优先匹配 ``UnityWndClass`` 并排除本助手自身及浏览器窗口，找不到返回 0。"""
    if os.name != "nt":
        return 0
    user32 = ctypes.windll.user32
    cls = _window_class_cfg(cfg) or None
    user_title = _window_title_cfg(cfg)
    titles = [user_title] if user_title else []
    for t in TITLE_CANDIDATES:
        if t not in titles:
            titles.append(t)

    # 1. 精确标题 + UnityWndClass（或用户指定类名）优先匹配
    for try_cls in ([cls] if cls else ["UnityWndClass", None]):
        for title in titles:
            hwnd = user32.FindWindowW(try_cls, title)
            if not hwnd or not user32.IsWindowVisible(hwnd):
                continue
            cbuf = ctypes.create_unicode_buffer(256)
            user32.GetClassNameW(hwnd, cbuf, 256)
            if _is_candidate_game_window(title, cbuf.value, get_window_pid(hwnd), cls):
                return int(hwnd)

    # 2. 枚举全部可见窗口：UnityWndClass 候选优先于普通标题子串候选
    unity_found: list[int] = []
    other_found: list[int] = []
    target_lower = [t.lower() for t in titles if t]

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)
    def _enum_cb(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        raw_title = buf.value.strip()
        text = raw_title.lower()
        if not any(t == text or t in text for t in target_lower):
            return True
        cbuf = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cbuf, 256)
        win_cls = cbuf.value
        if cls and win_cls != cls:
            return True
        if not _is_candidate_game_window(raw_title, win_cls, get_window_pid(hwnd), cls):
            return True
        if win_cls == "UnityWndClass":
            unity_found.append(int(hwnd))
        else:
            other_found.append(int(hwnd))
        return True

    user32.EnumWindows(_enum_cb, 0)
    if unity_found:
        return unity_found[0]
    return other_found[0] if other_found else 0


def pc_app_running(cfg: DeviceConfig) -> bool:
    return find_game_hwnd(cfg) != 0


is_pc_game_running = pc_app_running


def pc_app_in_front(cfg: DeviceConfig) -> bool:
    if os.name != "nt":
        return False
    hwnd = find_game_hwnd(cfg)
    if not hwnd:
        return False
    fg = ctypes.windll.user32.GetForegroundWindow()
    return int(fg) == hwnd


def _get_process_image_name(pid: int) -> str:
    """查询指定 PID 的可执行映像文件名（小写，如 ``hololivedreams.exe``），失败返回空串。"""
    if os.name != "nt" or not pid:
        return ""
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    k32.OpenProcess.restype = wt.HANDLE
    k32.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)]
    k32.QueryFullProcessImageNameW.restype = wt.BOOL
    k32.CloseHandle.argtypes = [wt.HANDLE]
    k32.CloseHandle.restype = wt.BOOL
    h_proc = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not h_proc:
        return ""
    try:
        size = wt.DWORD(512)
        buf = ctypes.create_unicode_buffer(size.value)
        if not k32.QueryFullProcessImageNameW(h_proc, 0, buf, ctypes.byref(size)):
            return ""
        return Path(buf.value).name.lower()
    finally:
        k32.CloseHandle(h_proc)


def _is_safe_to_kill_game_hwnd(hwnd: int, pid: int, cfg: DeviceConfig) -> bool:
    """强杀前双重校验窗口类名与进程映像名，防止模糊标题回退误杀非游戏软件。"""
    if os.name != "nt" or not hwnd or not pid or pid == os.getpid():
        return False
    cbuf = ctypes.create_unicode_buffer(256)
    ctypes.windll.user32.GetClassNameW(int(hwnd), cbuf, 256)
    win_cls = cbuf.value.strip()
    if win_cls == "UnityWndClass":
        return True
    img = _get_process_image_name(pid)
    if not img:
        return False
    if cfg.pc_exe_path:
        expected = Path(cfg.pc_exe_path).name.lower()
        if expected and img == expected:
            return True
    return any(tok in img for tok in _SAFE_KILL_IMAGE_TOKENS)


def start_pc_app(cfg: DeviceConfig) -> bool:
    """PC 版未运行时启动它，最小化时恢复窗口。"""
    if os.name != "nt":
        raise RuntimeError("PC 桌面后端仅支持 Windows")
    hwnd = find_game_hwnd(cfg)
    user32 = ctypes.windll.user32
    if hwnd:
        if user32.IsIconic(hwnd):
            logger.info("PC 窗口最小化中，恢复显示 (hwnd=%#x)", hwnd)
            user32.ShowWindow(hwnd, SW_RESTORE)
            return True
        return False

    if cfg.pc_exe_path:
        logger.info("启动 PC 客户端：%s", cfg.pc_exe_path)
        subprocess.Popen(
            [cfg.pc_exe_path],
            cwd=str(os.path.dirname(cfg.pc_exe_path) or "."),
            stdin=subprocess.DEVNULL,
            close_fds=True,
        )
        return True
    if cfg.steam_app_id:
        app_id = str(cfg.steam_app_id).strip()
        if not _STEAM_APP_ID_RE.fullmatch(app_id):
            raise ValueError(f"无效的 Steam App ID：{cfg.steam_app_id!r}（仅允许纯数字）")
        url = f"steam://rungameid/{app_id}"
        logger.info("经 Steam 启动 hololive Dreams：%s", url)
        os.startfile(url)
        return True
    raise RuntimeError("找不到 hololive Dreams PC 窗口，且未配置 pc_exe_path 或 steam_app_id")


ensure_pc_game_running = start_pc_app


def restart_pc_app(cfg: DeviceConfig, stop: threading.Event | None = None) -> None:
    if os.name != "nt":
        return
    hwnd = find_game_hwnd(cfg)
    if hwnd:
        pid = wt.DWORD()
        ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value:
            if not _is_safe_to_kill_game_hwnd(hwnd, pid.value, cfg):
                logger.warning("拒绝强杀疑似非游戏窗口进程 PID=%d（hwnd=%#x 未通过 UnityWndClass/进程名校验）", pid.value, hwnd)
                return
            logger.warning("终止 PC 客户端进程 PID=%d 并重启", pid.value)
            res = subprocess.run(
                ["taskkill", "/F", "/PID", str(pid.value)],
                capture_output=True,
                timeout=15,
                **hidden_subprocess_kwargs(),
            )
            if res.returncode != 0:
                logger.warning("无法终止 PC 客户端进程 PID=%d（可能权限不足，请以管理员身份运行本助手）", pid.value)
                return
            if stop is not None:
                if stop.wait(2.0):
                    return
            else:
                time.sleep(2.0)
    start_pc_app(cfg)
    # Steam 拉起 Unity 进程需要数秒至二十余秒，等待新窗口出现后再返回，避免紧接着报错“PC 游戏窗口已关闭”
    deadline = time.monotonic() + 35.0
    while time.monotonic() < deadline:
        if stop and stop.is_set():
            return
        if find_game_hwnd(cfg):
            return
        if stop is not None:
            if stop.wait(1.0):
                return
        else:
            time.sleep(1.0)


restart_pc_game = restart_pc_app


def detect_game_viewport(bgr: np.ndarray) -> tuple[int, int, int, int]:
    """自动检测窗口客户区内的 16:9 有效游戏渲染视口 ``(vx, vy, vw, vh)``。

    - 标准 16:9 分辨率（如 1280x720 / 1447x814 / 1600x900 / 1920x1080 / 2560x1440 / 3840x2160）：原样返回 ``(0, 0, w, h)``。
    - 非 16:9 屏幕（如 16:10 笔记本 1920x1200 / 2560x1600 上下黑边，或 21:9 带鱼屏 2560x1080 / 3440x1440 左右黑边）：
      自动检测纯黑信箱边并裁剪出中间 16:9 游戏画面区域，使 OCR、点击与视觉打歌在任意显示器比例下均零偏移。
    """
    h, w = bgr.shape[:2]
    if w <= 0 or h <= 0:
        return (0, 0, max(1, w), max(1, h))
    target_ratio = 16.0 / 9.0
    ratio = w / h
    if abs(ratio - target_ratio) <= 0.025:
        return (0, 0, w, h)
    if ratio < target_ratio:
        # 偏高（如 16:10 / 4:3）：检查上下是否存在黑边
        vh = max(1, min(h, round(w / target_ratio)))
        pad = (h - vh) // 2
        if pad >= 6:
            top_bar = bgr[: max(1, pad - 2), :, :]
            bot_bar = bgr[h - max(1, pad - 2) :, :, :]
            if float(top_bar.mean()) <= 16.0 and float(bot_bar.mean()) <= 16.0 and float(top_bar.std()) <= 14.0:
                return (0, pad, w, vh)
    else:
        # 偏宽（如 21:9 带鱼屏）：检查左右是否存在黑边
        vw = max(1, min(w, round(h * target_ratio)))
        pad = (w - vw) // 2
        if pad >= 6:
            left_bar = bgr[:, : max(1, pad - 2), :]
            right_bar = bgr[:, w - max(1, pad - 2) :, :]
            if float(left_bar.mean()) <= 16.0 and float(right_bar.mean()) <= 16.0 and float(left_bar.std()) <= 14.0:
                return (pad, 0, vw, h)
    return (0, 0, w, h)


# ---------------- DXGI Desktop Duplication & 显示器刷新率诊断（纯 ctypes 零外部依赖） ----------------

_MONITOR_DEFAULTTONEAREST = 2
_MONITORINFOF_PRIMARY = 0x00000001
_ENUM_CURRENT_SETTINGS = 0xFFFFFFFF

_DXGI_ERROR_INVALID_CALL = 0x887A0001
_DXGI_ERROR_ACCESS_LOST = 0x887A0026
_DXGI_ERROR_WAIT_TIMEOUT = 0x887A0027
_DXGI_FORMAT_B8G8R8A8_UNORM = 87
_DXGI_FORMAT_B8G8R8X8_UNORM = 88
_DXGI_SUPPORTED_FORMATS = frozenset({_DXGI_FORMAT_B8G8R8A8_UNORM, _DXGI_FORMAT_B8G8R8X8_UNORM})
_D3D11_SDK_VERSION = 7
_D3D_DRIVER_TYPE_UNKNOWN = 0
_D3D11_USAGE_STAGING = 3
_D3D11_CPU_ACCESS_READ = 0x20000
_D3D11_MAP_READ = 1


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    def __init__(self, text: str) -> None:
        u = uuid.UUID(text)
        super().__init__(
            u.time_low,
            u.time_mid,
            u.time_hi_version,
            (ctypes.c_ubyte * 8)(*u.bytes[8:]),
        )


_IID_IDXGIFactory1 = _GUID("770aae78-f26f-4dba-a829-253c83d1b387")
_IID_IDXGIOutput1 = _GUID("00cddea8-939b-4b83-a340-a685226666cc")
_IID_ID3D11Texture2D = _GUID("6f15aaf2-d208-4e89-9ab4-489535d34f9c")


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wt.DWORD),
        ("rcMonitor", wt.RECT),
        ("rcWork", wt.RECT),
        ("dwFlags", wt.DWORD),
        ("szDevice", wt.WCHAR * 32),
    ]


class _DEVMODEW(ctypes.Structure):
    _fields_ = [
        ("dmDeviceName", wt.WCHAR * 32),
        ("dmSpecVersion", wt.WORD),
        ("dmDriverVersion", wt.WORD),
        ("dmSize", wt.WORD),
        ("dmDriverExtra", wt.WORD),
        ("dmFields", wt.DWORD),
        ("dmPositionX", ctypes.c_long),
        ("dmPositionY", ctypes.c_long),
        ("dmDisplayOrientation", wt.DWORD),
        ("dmDisplayFixedOutput", wt.DWORD),
        ("dmColor", ctypes.c_short),
        ("dmDuplex", ctypes.c_short),
        ("dmYResolution", ctypes.c_short),
        ("dmTTOption", ctypes.c_short),
        ("dmCollate", ctypes.c_short),
        ("dmFormName", wt.WCHAR * 32),
        ("dmLogPixels", wt.WORD),
        ("dmBitsPerPel", wt.DWORD),
        ("dmPelsWidth", wt.DWORD),
        ("dmPelsHeight", wt.DWORD),
        ("dmDisplayFlags", wt.DWORD),
        ("dmDisplayFrequency", wt.DWORD),
        ("dmICMMethod", wt.DWORD),
        ("dmICMIntent", wt.DWORD),
        ("dmMediaType", wt.DWORD),
        ("dmDitherType", wt.DWORD),
        ("dmReserved1", wt.DWORD),
        ("dmReserved2", wt.DWORD),
        ("dmPanningWidth", wt.DWORD),
        ("dmPanningHeight", wt.DWORD),
    ]


class _UNSIGNED_RATIO(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("uiNumerator", wt.UINT), ("uiDenominator", wt.UINT)]


class _DWM_TIMING_INFO(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("cbSize", wt.UINT),
        ("rateRefresh", _UNSIGNED_RATIO),
        ("qpcRefreshPeriod", ctypes.c_uint64),
        ("rateCompose", _UNSIGNED_RATIO),
        ("qpcVBlank", ctypes.c_uint64),
        ("cRefresh", ctypes.c_uint64),
        ("cDXRefresh", wt.UINT),
        ("qpcCompose", ctypes.c_uint64),
        ("cFrame", ctypes.c_uint64),
        ("cDXPresent", wt.UINT),
        ("cRefreshFrame", ctypes.c_uint64),
        ("cFrameSubmitted", ctypes.c_uint64),
        ("cDXPresentSubmitted", wt.UINT),
        ("cFrameConfirmed", ctypes.c_uint64),
        ("cDXPresentConfirmed", wt.UINT),
        ("cRefreshConfirmed", ctypes.c_uint64),
        ("cDXRefreshConfirmed", wt.UINT),
        ("cFramesLate", ctypes.c_uint64),
        ("cFramesOutstanding", wt.UINT),
        ("cFrameDisplayed", ctypes.c_uint64),
        ("qpcFrameDisplayed", ctypes.c_uint64),
        ("cRefreshFrameDisplayed", ctypes.c_uint64),
        ("cFrameComplete", ctypes.c_uint64),
        ("qpcFrameComplete", ctypes.c_uint64),
        ("cFramePending", ctypes.c_uint64),
        ("qpcFramePending", ctypes.c_uint64),
        ("cFramesDisplayed", ctypes.c_uint64),
        ("cFramesComplete", ctypes.c_uint64),
        ("cFramesPending", ctypes.c_uint64),
        ("cFramesAvailable", ctypes.c_uint64),
        ("cFramesDropped", ctypes.c_uint64),
        ("cFramesMissed", ctypes.c_uint64),
        ("cRefreshNextDisplayed", ctypes.c_uint64),
        ("cRefreshNextPresented", ctypes.c_uint64),
        ("cRefreshesDisplayed", ctypes.c_uint64),
        ("cRefreshesPresented", ctypes.c_uint64),
        ("cRefreshStarted", ctypes.c_uint64),
        ("cPixelsReceived", ctypes.c_uint64),
        ("cPixelsDrawn", ctypes.c_uint64),
        ("cBuffersEmpty", ctypes.c_uint64),
    ]


class _DXGI_OUTPUT_DESC(ctypes.Structure):
    _fields_ = [
        ("DeviceName", wt.WCHAR * 32),
        ("DesktopCoordinates", wt.RECT),
        ("AttachedToDesktop", wt.BOOL),
        ("Rotation", wt.UINT),
        ("Monitor", wt.HMONITOR),
    ]


class _DXGI_RATIONAL(ctypes.Structure):
    _fields_ = [("Numerator", wt.UINT), ("Denominator", wt.UINT)]


class _DXGI_MODE_DESC(ctypes.Structure):
    _fields_ = [
        ("Width", wt.UINT),
        ("Height", wt.UINT),
        ("RefreshRate", _DXGI_RATIONAL),
        ("Format", wt.UINT),
        ("ScanlineOrdering", wt.UINT),
        ("Scaling", wt.UINT),
    ]


class _DXGI_OUTDUPL_DESC(ctypes.Structure):
    _fields_ = [
        ("ModeDesc", _DXGI_MODE_DESC),
        ("Rotation", wt.UINT),
        ("DesktopImageInSystemMemory", wt.BOOL),
    ]


class _DXGI_OUTDUPL_POINTER_POSITION(ctypes.Structure):
    _fields_ = [("Position", wt.POINT), ("Visible", wt.BOOL)]


class _DXGI_OUTDUPL_FRAME_INFO(ctypes.Structure):
    _fields_ = [
        ("LastPresentTime", ctypes.c_int64),
        ("LastMouseUpdateTime", ctypes.c_int64),
        ("AccumulatedFrames", wt.UINT),
        ("RectsCoalesced", wt.BOOL),
        ("ProtectedContentMaskedOut", wt.BOOL),
        ("PointerPosition", _DXGI_OUTDUPL_POINTER_POSITION),
        ("TotalMetadataBufferSize", wt.UINT),
        ("PointerShapeBufferSize", wt.UINT),
    ]


class _DXGI_SAMPLE_DESC(ctypes.Structure):
    _fields_ = [("Count", wt.UINT), ("Quality", wt.UINT)]


class _D3D11_TEXTURE2D_DESC(ctypes.Structure):
    _fields_ = [
        ("Width", wt.UINT),
        ("Height", wt.UINT),
        ("MipLevels", wt.UINT),
        ("ArraySize", wt.UINT),
        ("Format", wt.UINT),
        ("SampleDesc", _DXGI_SAMPLE_DESC),
        ("Usage", wt.UINT),
        ("BindFlags", wt.UINT),
        ("CPUAccessFlags", wt.UINT),
        ("MiscFlags", wt.UINT),
    ]


class _D3D11_BOX(ctypes.Structure):
    _fields_ = [
        ("left", wt.UINT),
        ("top", wt.UINT),
        ("front", wt.UINT),
        ("right", wt.UINT),
        ("bottom", wt.UINT),
        ("back", wt.UINT),
    ]


class _D3D11_MAPPED_SUBRESOURCE(ctypes.Structure):
    _fields_ = [
        ("pData", ctypes.c_void_p),
        ("RowPitch", wt.UINT),
        ("DepthPitch", wt.UINT),
    ]


def _bgra_to_bgr(bgra: np.ndarray) -> np.ndarray:
    """将 HxWx4 BGRA 缓冲高效转为连续 HxWx3 BGR（优先 OpenCV SIMD，约比 NumPy 切片快 5-6x）。"""
    if _cv2 is not None:
        return _cv2.cvtColor(bgra, _cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(bgra[:, :, :3])


def _com_method(ptr: ctypes.c_void_p, vtbl_index: int, restype: Any, *argtypes: Any) -> Any:
    vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[vtbl_index])


def _com_release(ptr: ctypes.c_void_p | None) -> None:
    if ptr is not None and ptr.value:
        try:
            _com_method(ptr, 2, wt.ULONG)(ptr)
        except Exception:
            pass
        ptr.value = None


def _enum_supported_hz(device_name: str, width: int, height: int) -> list[int]:
    if os.name != "nt" or not device_name:
        return []
    u32 = ctypes.windll.user32
    freqs: set[int] = set()
    dm = _DEVMODEW()
    dm.dmSize = ctypes.sizeof(_DEVMODEW)
    idx = 0
    while u32.EnumDisplaySettingsW(device_name, idx, ctypes.byref(dm)):
        if int(dm.dmPelsWidth) == width and int(dm.dmPelsHeight) == height and dm.dmDisplayFrequency > 0:
            freqs.add(int(dm.dmDisplayFrequency))
        idx += 1
    return sorted(freqs)


def query_display_refresh_info(hwnd: int = 0) -> dict[str, Any]:
    """查询目标窗口所在显示器、主显示器刷新率以及 DWM 合成帧率（只读诊断，永不抛异常）。"""
    info: dict[str, Any] = {
        "monitor_device": "",
        "monitor_hz": 0,
        "monitor_supported_hz": [],
        "primary_device": "",
        "primary_hz": 0,
        "primary_supported_hz": [],
        "dwm_refresh_hz": 0.0,
        "dwm_compose_hz": 0.0,
    }
    if os.name != "nt":
        return info
    u32 = ctypes.windll.user32
    try:
        if hwnd:
            hmon = int(u32.MonitorFromWindow(int(hwnd), _MONITOR_DEFAULTTONEAREST) or 0)
            if hmon:
                mi = _MONITORINFOEXW()
                mi.cbSize = ctypes.sizeof(_MONITORINFOEXW)
                if u32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                    dev = str(mi.szDevice)
                    info["monitor_device"] = dev
                    dm = _DEVMODEW()
                    dm.dmSize = ctypes.sizeof(_DEVMODEW)
                    if u32.EnumDisplaySettingsW(dev, _ENUM_CURRENT_SETTINGS, ctypes.byref(dm)):
                        info["monitor_hz"] = int(dm.dmDisplayFrequency)
                        info["monitor_supported_hz"] = _enum_supported_hz(
                            dev, int(dm.dmPelsWidth), int(dm.dmPelsHeight)
                        )
    except Exception:
        pass

    try:
        _MON_CB = ctypes.WINFUNCTYPE(ctypes.c_int, wt.HMONITOR, wt.HDC, ctypes.POINTER(wt.RECT), wt.LPARAM)

        def _cb(hmon: int, _hdc: int, _rect: Any, _lparam: int) -> int:
            mi = _MONITORINFOEXW()
            mi.cbSize = ctypes.sizeof(_MONITORINFOEXW)
            if u32.GetMonitorInfoW(hmon, ctypes.byref(mi)) and (mi.dwFlags & _MONITORINFOF_PRIMARY):
                dev = str(mi.szDevice)
                info["primary_device"] = dev
                dm = _DEVMODEW()
                dm.dmSize = ctypes.sizeof(_DEVMODEW)
                if u32.EnumDisplaySettingsW(dev, _ENUM_CURRENT_SETTINGS, ctypes.byref(dm)):
                    info["primary_hz"] = int(dm.dmDisplayFrequency)
                    info["primary_supported_hz"] = _enum_supported_hz(
                        dev, int(dm.dmPelsWidth), int(dm.dmPelsHeight)
                    )
                return 0
            return 1

        u32.EnumDisplayMonitors(0, None, _MON_CB(_cb), 0)
    except Exception:
        pass

    try:
        ti = _DWM_TIMING_INFO()
        ti.cbSize = ctypes.sizeof(_DWM_TIMING_INFO)
        if ctypes.windll.dwmapi.DwmGetCompositionTimingInfo(None, ctypes.byref(ti)) == 0:
            if ti.rateRefresh.uiDenominator:
                info["dwm_refresh_hz"] = round(ti.rateRefresh.uiNumerator / ti.rateRefresh.uiDenominator, 2)
            if ti.rateCompose.uiDenominator:
                info["dwm_compose_hz"] = round(ti.rateCompose.uiNumerator / ti.rateCompose.uiDenominator, 2)
    except Exception:
        pass
    return info


class _DxgiOutputDuplicator:
    """纯 ctypes DXGI Desktop Duplication 局部区域抓帧器（零外部依赖、GPU 局部条带拷贝）。

    - 按 ``HMONITOR`` 精确匹配所属 ``IDXGIAdapter1`` 与 ``IDXGIOutput``（兼容核显+独显混合笔记本与多屏）；
    - 使用 ``CopySubresourceRegion`` 仅回读 ``[y_top, y_bot)`` 条带纹理，带宽比整屏抓帧低 5-8x；
    - 过滤 ``LastPresentTime == 0`` 的纯光标/元数据事件，消除伪重复帧；
    - 拒绝非 BGRA8/BGRX8（如 HDR 16F）及旋转屏输出，确保调用方优雅回退 GDI。
    """

    def __init__(self, monitor_handle: int) -> None:
        if os.name != "nt":
            raise RuntimeError("DXGI Desktop Duplication 仅支持 Windows")
        self.monitor_handle: int = int(monitor_handle)
        self.device_name: str = ""
        self.output_rect: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._lock = threading.Lock()
        self._device = ctypes.c_void_p()
        self._context = ctypes.c_void_p()
        self._dupl = ctypes.c_void_p()
        self._staging = ctypes.c_void_p()
        self._staging_w: int = 0
        self._staging_h: int = 0
        self._last_frame: np.ndarray | None = None
        self._last_rect: tuple[int, int, int, int] | None = None
        self._fn_acquire: Any = None
        self._fn_release_frame: Any = None
        self._fn_create_tex2d: Any = None
        self._fn_copy_sub: Any = None
        self._fn_map: Any = None
        self._fn_unmap: Any = None
        try:
            self._init_output_duplication()
        except Exception:
            self.close()
            raise

    def _init_output_duplication(self) -> None:
        dxgi = ctypes.windll.dxgi
        d3d11 = ctypes.windll.d3d11
        factory = ctypes.c_void_p()
        hr = dxgi.CreateDXGIFactory1(ctypes.byref(_IID_IDXGIFactory1), ctypes.byref(factory))
        if hr != 0 or not factory.value:
            raise RuntimeError(f"CreateDXGIFactory1 失败: {hr & 0xFFFFFFFF:#x}")
        try:
            enum_adapters = _com_method(factory, 12, ctypes.c_long, wt.UINT, ctypes.POINTER(ctypes.c_void_p))
            ai = 0
            while True:
                adapter = ctypes.c_void_p()
                if enum_adapters(factory, ai, ctypes.byref(adapter)) != 0 or not adapter.value:
                    break
                try:
                    enum_outputs = _com_method(adapter, 7, ctypes.c_long, wt.UINT, ctypes.POINTER(ctypes.c_void_p))
                    oi = 0
                    while True:
                        out = ctypes.c_void_p()
                        if enum_outputs(adapter, oi, ctypes.byref(out)) != 0 or not out.value:
                            break
                        try:
                            odesc = _DXGI_OUTPUT_DESC()
                            get_desc = _com_method(out, 7, ctypes.c_long, ctypes.POINTER(_DXGI_OUTPUT_DESC))
                            if (
                                get_desc(out, ctypes.byref(odesc)) == 0
                                and odesc.AttachedToDesktop
                                and int(odesc.Monitor or 0) == self.monitor_handle
                            ):
                                if int(odesc.Rotation) not in (0, 1):
                                    raise RuntimeError(f"显示器存在旋转（rotation={odesc.Rotation}），回退 GDI")
                                r = odesc.DesktopCoordinates
                                self.output_rect = (int(r.left), int(r.top), int(r.right), int(r.bottom))
                                self.device_name = str(odesc.DeviceName)
                                fl = wt.UINT()
                                hr_d = d3d11.D3D11CreateDevice(
                                    adapter,
                                    _D3D_DRIVER_TYPE_UNKNOWN,
                                    None,
                                    0,
                                    None,
                                    0,
                                    _D3D11_SDK_VERSION,
                                    ctypes.byref(self._device),
                                    ctypes.byref(fl),
                                    ctypes.byref(self._context),
                                )
                                if hr_d != 0 or not self._device.value or not self._context.value:
                                    raise RuntimeError(f"D3D11CreateDevice 失败: {hr_d & 0xFFFFFFFF:#x}")
                                out1 = ctypes.c_void_p()
                                qi = _com_method(
                                    out, 0, ctypes.c_long, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)
                                )
                                hr_q = qi(out, ctypes.byref(_IID_IDXGIOutput1), ctypes.byref(out1))
                                if hr_q != 0 or not out1.value:
                                    raise RuntimeError(f"QueryInterface(IDXGIOutput1) 失败: {hr_q & 0xFFFFFFFF:#x}")
                                try:
                                    dup_fn = _com_method(
                                        out1, 22, ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
                                    )
                                    hr_dup = dup_fn(out1, self._device, ctypes.byref(self._dupl))
                                    if hr_dup != 0 or not self._dupl.value:
                                        raise RuntimeError(f"DuplicateOutput 失败: {hr_dup & 0xFFFFFFFF:#x}")
                                finally:
                                    _com_release(out1)

                                dupl_desc = _DXGI_OUTDUPL_DESC()
                                _com_method(self._dupl, 7, None, ctypes.POINTER(_DXGI_OUTDUPL_DESC))(
                                    self._dupl, ctypes.byref(dupl_desc)
                                )
                                fmt = int(dupl_desc.ModeDesc.Format)
                                if fmt not in _DXGI_SUPPORTED_FORMATS:
                                    raise RuntimeError(f"不支持的 DXGI 像素格式 {fmt}（可能开启了 HDR），回退 GDI")

                                self._fn_acquire = _com_method(
                                    self._dupl,
                                    8,
                                    ctypes.c_long,
                                    wt.UINT,
                                    ctypes.POINTER(_DXGI_OUTDUPL_FRAME_INFO),
                                    ctypes.POINTER(ctypes.c_void_p),
                                )
                                self._fn_release_frame = _com_method(self._dupl, 14, ctypes.c_long)
                                self._fn_create_tex2d = _com_method(
                                    self._device,
                                    5,
                                    ctypes.c_long,
                                    ctypes.POINTER(_D3D11_TEXTURE2D_DESC),
                                    ctypes.c_void_p,
                                    ctypes.POINTER(ctypes.c_void_p),
                                )
                                self._fn_copy_sub = _com_method(
                                    self._context,
                                    46,
                                    None,
                                    ctypes.c_void_p,
                                    wt.UINT,
                                    wt.UINT,
                                    wt.UINT,
                                    wt.UINT,
                                    ctypes.c_void_p,
                                    wt.UINT,
                                    ctypes.POINTER(_D3D11_BOX),
                                )
                                self._fn_map = _com_method(
                                    self._context,
                                    14,
                                    ctypes.c_long,
                                    ctypes.c_void_p,
                                    wt.UINT,
                                    wt.UINT,
                                    wt.UINT,
                                    ctypes.POINTER(_D3D11_MAPPED_SUBRESOURCE),
                                )
                                self._fn_unmap = _com_method(self._context, 15, None, ctypes.c_void_p, wt.UINT)
                                return
                        finally:
                            _com_release(out)
                        oi += 1
                finally:
                    _com_release(adapter)
                ai += 1
        finally:
            _com_release(factory)
        raise RuntimeError(f"未在 DXGI 输出列表中找到目标显示器 {self.monitor_handle:#x}")

    def _ensure_staging_locked(self, w: int, h: int) -> bool:
        if self._staging.value and self._staging_w == w and self._staging_h == h:
            return True
        _com_release(self._staging)
        self._staging_w = 0
        self._staging_h = 0
        desc = _D3D11_TEXTURE2D_DESC()
        desc.Width = w
        desc.Height = h
        desc.MipLevels = 1
        desc.ArraySize = 1
        desc.Format = _DXGI_FORMAT_B8G8R8A8_UNORM
        desc.SampleDesc.Count = 1
        desc.SampleDesc.Quality = 0
        desc.Usage = _D3D11_USAGE_STAGING
        desc.BindFlags = 0
        desc.CPUAccessFlags = _D3D11_CPU_ACCESS_READ
        desc.MiscFlags = 0
        hr = self._fn_create_tex2d(self._device, ctypes.byref(desc), None, ctypes.byref(self._staging))
        if hr != 0 or not self._staging.value:
            return False
        self._staging_w = w
        self._staging_h = h
        return True

    def invalidate_cache(self) -> None:
        with self._lock:
            self._last_frame = None
            self._last_rect = None

    def grab_screen_rect(
        self,
        sx: int,
        sy: int,
        w: int,
        h: int,
        *,
        timeout_ms: int = 16,
    ) -> tuple[np.ndarray | None, bool, bool]:
        """抓取屏幕绝对坐标矩形 ``(sx, sy, w, h)``，返回 ``(bgr_or_None, is_new_frame, access_lost)``。"""
        with self._lock:
            if not self._dupl.value or w <= 0 or h <= 0:
                return None, False, True
            ox0, oy0, ox1, oy1 = self.output_rect
            rx = int(sx) - ox0
            ry = int(sy) - oy0
            if rx < 0 or ry < 0 or rx + w > (ox1 - ox0) or ry + h > (oy1 - oy0):
                # 窗口跨显示器或部分超出当前输出边界：由调用方无缝回退 GDI
                return None, False, False

            req_rect = (int(sx), int(sy), int(w), int(h))
            if self._last_rect != req_rect:
                self._last_frame = None
                self._last_rect = None

            if not self._ensure_staging_locked(w, h):
                return None, False, True

            deadline = time.perf_counter() + max(0, int(timeout_ms)) / 1000.0
            while True:
                rem_ms = max(0, int((deadline - time.perf_counter()) * 1000.0))
                info = _DXGI_OUTDUPL_FRAME_INFO()
                res = ctypes.c_void_p()
                hr = self._fn_acquire(self._dupl, rem_ms, ctypes.byref(info), ctypes.byref(res))
                hr_u = hr & 0xFFFFFFFF
                if hr_u == _DXGI_ERROR_WAIT_TIMEOUT:
                    return self._last_frame, False, False
                if hr != 0:
                    access_lost = hr_u in (_DXGI_ERROR_ACCESS_LOST, _DXGI_ERROR_INVALID_CALL) or hr < 0
                    return None, False, access_lost

                # 过滤纯光标/元数据事件，避免无效拷贝与假高帧率
                if info.LastPresentTime == 0:
                    _com_release(res)
                    self._fn_release_frame(self._dupl)
                    if time.perf_counter() >= deadline:
                        return self._last_frame, False, False
                    continue

                try:
                    tex = ctypes.c_void_p()
                    qi = _com_method(res, 0, ctypes.c_long, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))
                    hr_q = qi(res, ctypes.byref(_IID_ID3D11Texture2D), ctypes.byref(tex))
                    if hr_q != 0 or not tex.value:
                        return None, False, True
                    try:
                        box = _D3D11_BOX(rx, ry, 0, rx + w, ry + h, 1)
                        self._fn_copy_sub(self._context, self._staging, 0, 0, 0, 0, tex, 0, ctypes.byref(box))
                    finally:
                        _com_release(tex)
                finally:
                    _com_release(res)
                    self._fn_release_frame(self._dupl)

                mapped = _D3D11_MAPPED_SUBRESOURCE()
                hr_m = self._fn_map(self._context, self._staging, 0, _D3D11_MAP_READ, 0, ctypes.byref(mapped))
                if hr_m != 0 or not mapped.pData:
                    return None, False, True
                try:
                    pitch = int(mapped.RowPitch)
                    if pitch < w * 4:
                        return None, False, True
                    arr_type = ctypes.c_uint8 * (pitch * h)
                    raw = np.ctypeslib.as_array(arr_type.from_address(mapped.pData)).reshape(h, pitch)
                    bgra = raw[:, : w * 4].reshape(h, w, 4)
                    bgr = _bgra_to_bgr(bgra)
                finally:
                    self._fn_unmap(self._context, self._staging, 0)

                self._last_frame = bgr
                self._last_rect = req_rect
                return bgr, True, False

    def close(self) -> None:
        with self._lock:
            _com_release(self._staging)
            _com_release(self._dupl)
            _com_release(self._context)
            _com_release(self._device)
            self._staging_w = 0
            self._staging_h = 0
            self._last_frame = None
            self._last_rect = None
            self._fn_acquire = None
            self._fn_release_frame = None
            self._fn_create_tex2d = None
            self._fn_copy_sub = None
            self._fn_map = None
            self._fn_unmap = None


class Win32FrameSource:
    """Windows PC 桌面窗口截图源（自动适配任意窗口分辨率、DPI 缩放与黑边视口）。"""

    def __init__(self, cfg: DeviceConfig) -> None:
        _enable_dpi_awareness()
        self.cfg = cfg
        self.hwnd: int = 0
        self.size: tuple[int, int] = (1280, 720)
        self.raw_client_size: tuple[int, int] = (1280, 720)
        self.viewport_offset: tuple[int, int] = (0, 0)
        self._strip_dc: int = 0
        self._strip_bmp: int = 0
        self._strip_old_bmp: int = 0
        self._strip_w: int = 0
        self._strip_h: int = 0
        self._strip_buf: np.ndarray | None = None
        self._strip_bmi: _BITMAPINFOHEADER | None = None
        self._cached_origin: tuple[int, int] = (0, 0)
        self._cached_origin_t: float = 0.0
        self._last_grab_mode: str = "printwindow"
        raw_cap = str(getattr(cfg, "pc_capture_backend", "auto") or "auto").strip().lower()
        self._capture_backend: str = raw_cap if raw_cap in ("auto", "dxgi", "gdi") else "auto"
        self._dxgi: _DxgiOutputDuplicator | None = None
        self._dxgi_monitor: int = 0
        self._dxgi_retry_after: float = 0.0
        self._dxgi_fail_count: int = 0
        self._dxgi_lock = threading.Lock()

    def start(self) -> None:
        self.hwnd = find_game_hwnd(self.cfg)
        if not self.hwnd:
            start_pc_app(self.cfg)
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                self.hwnd = find_game_hwnd(self.cfg)
                if self.hwnd:
                    break
                time.sleep(1.0)
        if not self.hwnd:
            raise RuntimeError(
                f"找不到 PC 游戏窗口（标题 {_window_title_cfg(self.cfg)!r}）。请先启动 Steam 版 hololive Dreams 或检查配置。"
            )
        check_window_elevation(self.hwnd)
        self._last_occluded_warn = 0.0
        img = self.capture()
        h, w = img.shape[:2]
        self.size = (w, h)
        cw, ch = self.raw_client_size
        vx, vy = self.viewport_offset
        vp_note = f"，有效16:9视口={w}x{h} (偏移 +{vx},+{vy})" if (vx or vy) else ""
        logger.info(
            "PC Win32 窗口已连接：hwnd=%#x, 客户区=%dx%d%s（自动缩放 %.2fx%.2f 适配 1280x720）",
            self.hwnd,
            cw,
            ch,
            vp_note,
            w / 1280.0,
            h / 720.0,
        )

    def _ensure_hwnd(self) -> int:
        user32 = ctypes.windll.user32
        if not self.hwnd or not user32.IsWindow(self.hwnd):
            self.hwnd = find_game_hwnd(self.cfg)
            if not self.hwnd:
                # 若刚刚执行过重启，短暂轮询等待新窗口创建
                deadline = time.monotonic() + 6.0
                while time.monotonic() < deadline:
                    time.sleep(0.5)
                    self.hwnd = find_game_hwnd(self.cfg)
                    if self.hwnd:
                        break
        if not self.hwnd:
            raise RuntimeError("PC 游戏窗口已关闭")
        if user32.IsIconic(self.hwnd):
            user32.ShowWindow(self.hwnd, SW_RESTORE)
            time.sleep(0.1)
        return self.hwnd

    def client_rect_screen(self) -> tuple[int, int, int, int]:
        """返回窗口客户区在屏幕上的 (left, top, width, height)。"""
        hwnd = self._ensure_hwnd()
        user32 = ctypes.windll.user32
        rect = _RECT()
        user32.GetClientRect(hwnd, ctypes.byref(rect))
        pt = _POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(pt))
        w = max(1, rect.right - rect.left)
        h = max(1, rect.bottom - rect.top)
        return pt.x, pt.y, w, h

    def capture(self) -> np.ndarray:
        hwnd = self._ensure_hwnd()
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32

        rect = _RECT()
        user32.GetClientRect(hwnd, ctypes.byref(rect))
        w = max(1, rect.right - rect.left)
        h = max(1, rect.bottom - rect.top)

        hwnd_dc = user32.GetDC(hwnd)
        if not hwnd_dc:
            raise RuntimeError("GetDC 失败")
        mem_dc = 0
        bmp = 0
        old_bmp = 0
        try:
            mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
            if not mem_dc:
                raise RuntimeError("CreateCompatibleDC 失败")
            bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
            if not bmp:
                raise RuntimeError("CreateCompatibleBitmap 失败")
            old_bmp = gdi32.SelectObject(mem_dc, bmp)
            ok = bool(user32.PrintWindow(hwnd, mem_dc, PW_CLIENTONLY | PW_RENDERFULLCONTENT))
            bmi = _BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.biWidth = w
            bmi.biHeight = -h  # top-down
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = BI_RGB

            buf = np.empty((h, w, 4), dtype=np.uint8)
            if ok:
                gdi32.GetDIBits(mem_dc, bmp, 0, h, buf.ctypes.data_as(ctypes.c_void_p), ctypes.byref(bmi), DIB_RGB_COLORS)
                if not bool(buf[:, :, :3].any()):
                    ok = False

            if not ok:
                if _is_window_occluded(hwnd):
                    now = time.monotonic()
                    if now - getattr(self, "_last_occluded_warn", 0.0) >= 8.0:
                        self._last_occluded_warn = now
                        logger.warning(
                            "PC 游戏窗口正被其他窗口遮挡且 PrintWindow 不可用，正在尝试将游戏窗口置前（请勿用其他窗口遮挡游戏）"
                        )
                    _bring_window_to_front(hwnd)
                gdi32.BitBlt(mem_dc, 0, 0, w, h, hwnd_dc, 0, 0, SRCCOPY)
                gdi32.GetDIBits(mem_dc, bmp, 0, h, buf.ctypes.data_as(ctypes.c_void_p), ctypes.byref(bmi), DIB_RGB_COLORS)

            raw_bgr = _bgra_to_bgr(buf)
            vx, vy, vw, vh = detect_game_viewport(raw_bgr)
            bgr = np.ascontiguousarray(raw_bgr[vy : vy + vh, vx : vx + vw]) if (vx or vy or vw != w or vh != h) else raw_bgr
            prev_size = self.size
            self.raw_client_size = (w, h)
            self.viewport_offset = (vx, vy)
            self.size = (vw, vh)
            if prev_size != (1280, 720) and prev_size != (vw, vh):
                logger.info("检测到游戏窗口分辨率变更：%dx%d -> %dx%d，已自动重算缩放比例", prev_size[0], prev_size[1], vw, vh)
            return bgr
        finally:
            if mem_dc and old_bmp:
                gdi32.SelectObject(mem_dc, old_bmp)
            if bmp:
                gdi32.DeleteObject(bmp)
            if mem_dc:
                gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(hwnd, hwnd_dc)

    def _release_strip_cache(self) -> None:
        if os.name != "nt":
            self._strip_buf = None
            self._strip_w = 0
            self._strip_h = 0
            return
        gdi32 = ctypes.windll.gdi32
        if self._strip_dc and self._strip_old_bmp:
            try:
                gdi32.SelectObject(self._strip_dc, self._strip_old_bmp)
            except Exception:
                pass
            self._strip_old_bmp = 0
        if self._strip_bmp:
            try:
                gdi32.DeleteObject(self._strip_bmp)
            except Exception:
                pass
            self._strip_bmp = 0
        if self._strip_dc:
            try:
                gdi32.DeleteDC(self._strip_dc)
            except Exception:
                pass
            self._strip_dc = 0
        self._strip_buf = None
        self._strip_bmi = None
        self._strip_w = 0
        self._strip_h = 0

    def _ensure_strip_cache(self, src_dc: int, w: int, h: int) -> bool:
        if (
            self._strip_dc
            and self._strip_bmp
            and self._strip_buf is not None
            and self._strip_bmi is not None
            and self._strip_w == w
            and self._strip_h == h
        ):
            return True
        self._release_strip_cache()
        gdi32 = ctypes.windll.gdi32
        mem_dc = gdi32.CreateCompatibleDC(src_dc)
        if not mem_dc:
            return False
        bmp = gdi32.CreateCompatibleBitmap(src_dc, w, h)
        if not bmp:
            gdi32.DeleteDC(mem_dc)
            return False
        old_bmp = gdi32.SelectObject(mem_dc, bmp)
        bmi = _BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.biWidth = w
        bmi.biHeight = -h  # top-down
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = BI_RGB
        self._strip_dc = int(mem_dc)
        self._strip_bmp = int(bmp)
        self._strip_old_bmp = int(old_bmp)
        self._strip_w = w
        self._strip_h = h
        self._strip_buf = np.empty((h, w, 4), dtype=np.uint8)
        self._strip_bmi = bmi
        return True

    def _blt_desktop_rect(self, sx: int, sy: int, w: int, h: int, *, use_cache: bool = True) -> np.ndarray | None:
        """从桌面合成缓冲快速 BitBlt 指定矩形区域（前台未遮挡时 ~1ms，适配 120 FPS 音游与 DXGI 窗口）。"""
        if os.name != "nt" or w <= 0 or h <= 0:
            return None
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        desktop_dc = user32.GetDC(0)
        if not desktop_dc:
            return None
        tmp_dc = 0
        tmp_bmp = 0
        tmp_old = 0
        try:
            if use_cache:
                if not self._ensure_strip_cache(desktop_dc, w, h):
                    return None
                assert self._strip_buf is not None and self._strip_bmi is not None
                mem_dc = self._strip_dc
                bmp = self._strip_bmp
                buf = self._strip_buf
                bmi = self._strip_bmi
            else:
                tmp_dc = int(gdi32.CreateCompatibleDC(desktop_dc) or 0)
                if not tmp_dc:
                    return None
                tmp_bmp = int(gdi32.CreateCompatibleBitmap(desktop_dc, w, h) or 0)
                if not tmp_bmp:
                    return None
                tmp_old = int(gdi32.SelectObject(tmp_dc, tmp_bmp) or 0)
                bmi = _BITMAPINFOHEADER()
                bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
                bmi.biWidth = w
                bmi.biHeight = -h
                bmi.biPlanes = 1
                bmi.biBitCount = 32
                bmi.biCompression = BI_RGB
                buf = np.empty((h, w, 4), dtype=np.uint8)
                mem_dc = tmp_dc
                bmp = tmp_bmp
            ok = bool(gdi32.BitBlt(mem_dc, 0, 0, w, h, desktop_dc, int(sx), int(sy), SRCCOPY))
            if not ok:
                return None
            rows = gdi32.GetDIBits(
                mem_dc,
                bmp,
                0,
                h,
                buf.ctypes.data_as(ctypes.c_void_p),
                ctypes.byref(bmi),
                DIB_RGB_COLORS,
            )
            if rows <= 0 or not bool(buf[:, :, :3].any()):
                return None
            return _bgra_to_bgr(buf)
        finally:
            if tmp_dc and tmp_old:
                gdi32.SelectObject(tmp_dc, tmp_old)
            if tmp_bmp:
                gdi32.DeleteObject(tmp_bmp)
            if tmp_dc:
                gdi32.DeleteDC(tmp_dc)
            user32.ReleaseDC(0, desktop_dc)

    def _release_dxgi(self) -> None:
        with self._dxgi_lock:
            dupl = self._dxgi
            self._dxgi = None
            self._dxgi_monitor = 0
        if dupl is not None:
            try:
                dupl.close()
            except Exception:
                pass

    def _invalidate_dxgi_cache(self) -> None:
        dupl = self._dxgi
        if dupl is not None:
            dupl.invalidate_cache()

    def _ensure_dxgi(self, hwnd: int) -> _DxgiOutputDuplicator | None:
        if os.name != "nt" or self._capture_backend == "gdi" or not hwnd:
            return None
        now_t = time.monotonic()
        if now_t < self._dxgi_retry_after:
            return None
        try:
            hmon = int(ctypes.windll.user32.MonitorFromWindow(int(hwnd), _MONITOR_DEFAULTTONEAREST) or 0)
        except Exception:
            return None
        if not hmon:
            return None
        with self._dxgi_lock:
            if self._dxgi is not None and self._dxgi_monitor == hmon:
                return self._dxgi
            old_dupl = self._dxgi
            self._dxgi = None
            self._dxgi_monitor = 0
        if old_dupl is not None:
            self._cached_origin_t = 0.0
            try:
                old_dupl.close()
            except Exception:
                pass
        try:
            dupl = _DxgiOutputDuplicator(hmon)
        except Exception as exc:
            self._dxgi_fail_count += 1
            backoff_s = min(15.0, 1.0 * (2 ** min(4, self._dxgi_fail_count - 1)))
            self._dxgi_retry_after = time.monotonic() + backoff_s
            if self._dxgi_fail_count == 1:
                logger.info("PC DXGI 桌面复制不可用（%s），将自动回退至 GDI BitBlt", exc)
            else:
                logger.debug("PC DXGI 桌面复制重试失败 #%d（%s），%.1fs 后再试", self._dxgi_fail_count, exc, backoff_s)
            return None
        with self._dxgi_lock:
            self._dxgi = dupl
            self._dxgi_monitor = hmon
            self._dxgi_fail_count = 0
            self._dxgi_retry_after = 0.0
        logger.info("PC DXGI 桌面复制已就绪：显示器=%s 边界=%s", dupl.device_name, dupl.output_rect)
        return dupl

    def _grab_dxgi_rect(
        self,
        sx: int,
        sy: int,
        w: int,
        h: int,
        *,
        timeout_ms: int = 16,
    ) -> tuple[np.ndarray, bool] | None:
        dupl = self._ensure_dxgi(self.hwnd)
        if dupl is None:
            return None
        try:
            img, is_new, access_lost = dupl.grab_screen_rect(sx, sy, w, h, timeout_ms=timeout_ms)
        except Exception as exc:
            logger.debug("PC DXGI 抓帧异常，释放并回退 GDI：%s", exc)
            self._release_dxgi()
            self._dxgi_retry_after = time.monotonic() + 1.0
            return None
        if access_lost:
            logger.debug("PC DXGI 桌面会话丢失（ACCESS_LOST / 分辨率或切屏变更），重建期间暂退 GDI")
            self._release_dxgi()
            self._dxgi_retry_after = time.monotonic() + 1.0
            return None
        if img is None:
            return None
        return img, is_new

    def _refresh_fast_origin(self) -> tuple[int, int] | None:
        """校验游戏窗口处于前台且尺寸未变化，并返回客户区左上角屏幕坐标（缓存 0.5s 减少 Win32 调用）。"""
        if os.name != "nt" or not self.hwnd:
            return None
        user32 = ctypes.windll.user32
        if int(user32.GetForegroundWindow() or 0) != int(self.hwnd):
            self._cached_origin_t = 0.0
            return None
        now_t = time.monotonic()
        if (now_t - self._cached_origin_t) < 0.5 and self._cached_origin_t > 0.0:
            return self._cached_origin
        if user32.IsIconic(self.hwnd):
            self._cached_origin_t = 0.0
            return None
        rect = _RECT()
        if not user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
            self._cached_origin_t = 0.0
            return None
        cw = max(1, rect.right - rect.left)
        ch = max(1, rect.bottom - rect.top)
        if (cw, ch) != self.raw_client_size:
            self._cached_origin_t = 0.0
            return None
        pt = _POINT(0, 0)
        if not user32.ClientToScreen(self.hwnd, ctypes.byref(pt)):
            self._cached_origin_t = 0.0
            return None
        self._cached_origin = (int(pt.x), int(pt.y))
        self._cached_origin_t = now_t
        return self._cached_origin

    def grab_region(self, y_top: int, y_bot: int) -> tuple[np.ndarray, float]:
        """高速抓取视口内 ``[y_top, y_bot)`` 水平条带（优先 DXGI GPU 局部拷贝，失败无缝回退 GDI/PrintWindow）。"""
        vw, vh = self.size
        y0 = max(0, min(max(0, vh - 1), int(y_top)))
        y1 = max(y0 + 1, min(vh, int(y_bot)))
        sh = y1 - y0
        origin = self._refresh_fast_origin()
        if origin is not None:
            left, top = origin
            vx, vy = self.viewport_offset
            dxgi_res = self._grab_dxgi_rect(left + vx, top + vy + y0, vw, sh, timeout_ms=16)
            if dxgi_res is not None:
                strip, is_new = dxgi_res
                self._last_grab_mode = "dxgi_region" if is_new else "dxgi_region_cached"
                return strip, time.perf_counter()
            strip = self._blt_desktop_rect(left + vx, top + vy + y0, vw, sh)
            if strip is not None:
                self._last_grab_mode = "desktop_blt_region"
                return strip, time.perf_counter()
        else:
            self._invalidate_dxgi_cache()
        img = self.capture()
        self._last_grab_mode = "printwindow_fallback"
        ih = img.shape[0]
        fy0 = max(0, min(max(0, ih - 1), int(y_top)))
        fy1 = max(fy0 + 1, min(ih, int(y_bot)))
        return np.ascontiguousarray(img[fy0:fy1, :]), time.perf_counter()

    def grab_rect(self, x: int, y: int, w: int, h: int) -> tuple[np.ndarray, float]:
        """高速抓取视口内任意小矩形区域（如右上角 80x80 暂停键，走独立 GDI 缓冲与主线程 DXGI 零锁竞争）。"""
        vw, vh = self.size
        x0 = max(0, min(max(0, vw - 1), int(x)))
        y0 = max(0, min(max(0, vh - 1), int(y)))
        rw = max(1, min(vw - x0, int(w)))
        rh = max(1, min(vh - y0, int(h)))
        origin = self._refresh_fast_origin()
        if origin is not None:
            left, top = origin
            vx, vy = self.viewport_offset
            patch = self._blt_desktop_rect(left + vx + x0, top + vy + y0, rw, rh, use_cache=False)
            if patch is not None:
                return patch, time.perf_counter()
        img = self.capture()
        ih, iw = img.shape[:2]
        fx0 = max(0, min(max(0, iw - 1), int(x)))
        fy0 = max(0, min(max(0, ih - 1), int(y)))
        return np.ascontiguousarray(img[fy0 : min(ih, fy0 + rh), fx0 : min(iw, fx0 + rw)]), time.perf_counter()

    def grab_foreground(self) -> tuple[np.ndarray, float]:
        """高速抓取完整有效视口（前台优先 DXGI / 桌面 BitBlt，避免 PrintWindow 20ms 卡顿）。"""
        origin = self._refresh_fast_origin()
        if origin is not None:
            left, top = origin
            vx, vy = self.viewport_offset
            vw, vh = self.size
            dxgi_res = self._grab_dxgi_rect(left + vx, top + vy, vw, vh, timeout_ms=16)
            if dxgi_res is not None:
                full, is_new = dxgi_res
                self._last_grab_mode = "dxgi_full" if is_new else "dxgi_full_cached"
                return full, time.perf_counter()
            full = self._blt_desktop_rect(left + vx, top + vy, vw, vh, use_cache=False)
            if full is not None:
                self._last_grab_mode = "desktop_blt_full"
                return full, time.perf_counter()
        else:
            self._invalidate_dxgi_cache()
        img = self.capture()
        self._last_grab_mode = "printwindow_full"
        return img, time.perf_counter()

    def grab(self) -> tuple[np.ndarray, float]:
        img = self.capture()
        return img, time.perf_counter()

    def close(self) -> None:
        self._release_dxgi()
        self._release_strip_cache()
        self.hwnd = 0


def _parse_lane_vks(keys_str: str) -> list[int]:
    vks: list[int] = []
    for k in keys_str.split(","):
        k = k.strip().upper()
        if len(k) == 1 and k.isalnum():
            vks.append(ord(k))
    return vks


INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_uint16),
        ("wScan", ctypes.c_uint16),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_uint32),
        ("wParamL", ctypes.c_uint16),
        ("wParamH", ctypes.c_uint16),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("u", _INPUT_UNION)]


def _send_mouse_move(sx: int, sy: int, *, use_set_cursor_pos: bool = True) -> None:
    """将鼠标移至物理屏幕坐标并注入 SendInput 移动事件（拖拽过程禁用 SetCursorPos 避免吞掉 Unity InputSystem 相对位移 delta）。"""
    if os.name != "nt":
        return
    user32 = ctypes.windll.user32
    if use_set_cursor_pos:
        user32.SetCursorPos(int(sx), int(sy))
    vx = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
    vy = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
    vw = max(1, int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)))
    vh = max(1, int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)))
    nx = int(round((int(sx) - vx) * 65535 / max(1, vw - 1)))
    ny = int(round((int(sy) - vy) * 65535 / max(1, vh - 1)))
    inp = _INPUT(
        type=INPUT_MOUSE,
        u=_INPUT_UNION(
            mi=_MOUSEINPUT(
                dx=max(0, min(65535, nx)),
                dy=max(0, min(65535, ny)),
                mouseData=0,
                dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                time=0,
                dwExtraInfo=0,
            )
        ),
    )
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))


def _send_mouse_relative(dx: int, dy: int) -> None:
    """发送相对鼠标位移（无 MOUSEEVENTF_ABSOLUTE），用于 Steam PC 3D 乐园锁鼠模式下旋转镜头。"""
    if os.name != "nt" or (dx == 0 and dy == 0):
        return
    user32 = ctypes.windll.user32
    inp = _INPUT(
        type=INPUT_MOUSE,
        u=_INPUT_UNION(
            mi=_MOUSEINPUT(
                dx=int(dx),
                dy=int(dy),
                mouseData=0,
                dwFlags=MOUSEEVENTF_MOVE,
                time=0,
                dwExtraInfo=0,
            )
        ),
    )
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))


def _send_mouse_button(down: bool) -> None:
    """发送 SendInput 鼠标左键按下/抬起事件。"""
    if os.name != "nt":
        return
    user32 = ctypes.windll.user32
    flags = MOUSEEVENTF_LEFTDOWN if down else MOUSEEVENTF_LEFTUP
    inp = _INPUT(
        type=INPUT_MOUSE,
        u=_INPUT_UNION(mi=_MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=0)),
    )
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))


def _send_mouse_wheel(delta: int) -> None:
    """发送 SendInput 鼠标滚轮事件（``delta < 0`` 为向下滚/缩小，每格通常为 ±120）。"""
    if os.name != "nt":
        return
    user32 = ctypes.windll.user32
    inp = _INPUT(
        type=INPUT_MOUSE,
        u=_INPUT_UNION(
            mi=_MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=int(delta) & 0xFFFFFFFF,
                dwFlags=MOUSEEVENTF_WHEEL,
                time=0,
                dwExtraInfo=0,
            )
        ),
    )
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))


VK_LCONTROL = 0xA2  # Left Ctrl（Steam PC 版 Holo 成员面板需按住 Ctrl + 滚轮缩放）
VK_LMENU = 0xA4  # Left Alt（Steam PC 版 3D 乐园中按住 Alt 才解锁并显示鼠标指针）
CURSOR_SHOWING = 0x00000001


class _CURSORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wt.DWORD),
        ("flags", wt.DWORD),
        ("hCursor", wt.HANDLE),
        ("ptScreenPos", wt.POINT),
    ]


def _is_cursor_hidden_or_locked() -> bool:
    """检测当前鼠标指针是否被 3D 游戏隐藏或锁定在极小中心区域（仅当 Win32 API 成功返回时判定）。"""
    if os.name != "nt":
        return False
    user32 = ctypes.windll.user32
    try:
        ci = _CURSORINFO()
        ci.cbSize = ctypes.sizeof(_CURSORINFO)
        if user32.GetCursorInfo(ctypes.byref(ci)):
            if (int(ci.flags) & CURSOR_SHOWING) == 0:
                return True
    except Exception:
        pass
    try:
        rc = _RECT()
        if user32.GetClipCursor(ctypes.byref(rc)):
            cw = int(rc.right) - int(rc.left)
            ch = int(rc.bottom) - int(rc.top)
            if 0 <= cw <= 16 and 0 <= ch <= 16:
                return True
    except Exception:
        pass
    return False


_last_send_vk_warn_at: float = -10.0


def _send_vk(vk: int, is_up: bool = False) -> None:
    """发送带硬件扫描码的 SendInput 前台键盘按键事件（兼容 Unity Input System）。"""
    global _last_send_vk_warn_at
    if os.name != "nt":
        return
    user32 = ctypes.windll.user32
    scan = int(user32.MapVirtualKeyW(int(vk), 0)) & 0xFF
    flags = (KEYEVENTF_SCANCODE if scan else 0) | (KEYEVENTF_KEYUP if is_up else 0)
    # 按 Win32 规范，带 KEYEVENTF_SCANCODE 时 wVk 置 0（与 pydirectinput 一致，兼容 Unity Input System）
    w_vk = 0 if scan else int(vk)
    inp = _INPUT(
        type=INPUT_KEYBOARD,
        u=_INPUT_UNION(ki=_KEYBDINPUT(wVk=w_vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)),
    )
    sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
    if not sent:
        err = 0
        try:
            err = int(ctypes.windll.kernel32.GetLastError())
        except Exception:
            pass
        now_t = time.monotonic()
        if now_t - _last_send_vk_warn_at >= 2.0:
            _last_send_vk_warn_at = now_t
            logger.warning("SendInput 键盘事件未被注入（vk=%#x, scan=%#x, up=%s, err=%d）", int(vk), scan, is_up, err)
        else:
            logger.debug("SendInput 键盘事件未被注入（vk=%#x, scan=%#x, up=%s, err=%d）", int(vk), scan, is_up, err)


class Win32Touch:
    """Windows PC 桌面端前台键鼠模拟输入后端（sendinput）。

    - UI 导航点击与滑动（``tap`` / ``swipe`` / ``finger == 9``）：自动将游戏窗口置前，通过 ``SendInput`` 移动真实鼠标并点击；
      当处于 3D 乐园（需要按住 Left Alt 才显示鼠标）或检测到鼠标被隐藏/锁定时，自动按住 Left Alt 解锁鼠标再点击，结束后释放。
    - 音游 6 轨多押（``finger 0..len(lane_keys)-1`` 且已配置 ``pc_lane_keys`` 如 ``S,D,F,J,K,L``）：
      自动置前并通过前台键盘按键模拟（含硬件扫描码）同时触发多轨按键与长条保持。
    """

    def __init__(self, cfg: DeviceConfig, frame_source: Win32FrameSource) -> None:
        self.cfg = cfg
        self.frame_source = frame_source
        self.mode = "sendinput"
        self.lane_vks = _parse_lane_vks(getattr(cfg, "pc_lane_keys", "S,D,F,J,K,L"))
        self._down: dict[int, tuple[int, int]] = {}
        self._held_vk: dict[int, int] = {}
        self._mouse_fingers: set[int] = set()
        self._hold_alt_mode: bool = False
        self._alt_held: bool = False
        self._last_fg_retry_at: float = -10.0
        self._last_fg_warn_at: float = -10.0
        self.keys_sent_count: int = 0
        self.fg_miss_count: int = 0

    @property
    def is_keyboard_lanes(self) -> bool:
        """是否启用 PC 6 轨前台键盘模式（VisionPlayer 启用后严格按轨映射按键，禁止溢出为鼠标点击）。"""
        return len(self.lane_vks) >= 6

    def start(self) -> None:
        pass

    def set_hold_alt(self, enabled: bool) -> None:
        """设置下一次鼠标点击是否需要按住 Left Alt 以显示 3D 乐园鼠标指针。"""
        self._hold_alt_mode = bool(enabled)

    def _release_alt(self) -> None:
        if self._alt_held:
            self._alt_held = False
            _send_vk(VK_LMENU, is_up=True)

    def _hwnd(self) -> int:
        return self.frame_source._ensure_hwnd()

    def _ensure_foreground_fast(self) -> bool:
        """高频按键快路径：若游戏窗口已在前台直接返回 True；失焦时节流尝试置前并在未就绪时跳过注入。"""
        hwnd = int(self.frame_source.hwnd or 0)
        if hwnd and os.name == "nt":
            if int(ctypes.windll.user32.GetForegroundWindow() or 0) == hwnd:
                return True
        hwnd = self._hwnd()
        now_t = time.monotonic()
        if now_t - self._last_fg_retry_at >= 0.5:
            self._last_fg_retry_at = now_t
            _bring_window_to_front(hwnd)
        if os.name == "nt":
            fg_after = int(ctypes.windll.user32.GetForegroundWindow() or 0)
            if fg_after > 1 and hwnd > 1 and fg_after != hwnd:
                self.fg_miss_count += 1
                if now_t - self._last_fg_warn_at >= 2.0:
                    self._last_fg_warn_at = now_t
                    logger.warning("PC 键盘打歌：游戏窗口未获前台焦点（fg=%#x, game=%#x），跳过按键注入", fg_after, hwnd)
                return False
        return True

    def _viewport_offset(self) -> tuple[int, int]:
        vp = getattr(self.frame_source, "viewport_offset", None)
        if isinstance(vp, tuple) and len(vp) == 2:
            return int(vp[0]), int(vp[1])
        return 0, 0

    def down(self, finger: int, x: int, y: int, *, hold_alt: bool | None = None) -> None:
        ix, iy = int(x), int(y)
        self._down[finger] = (ix, iy)
        if 0 <= finger < len(self.lane_vks):
            if not self._ensure_foreground_fast():
                return
            vk = self.lane_vks[finger]
            prev_vk = self._held_vk.get(finger)
            if prev_vk is not None:
                # 若同轨上次按键尚未抬起，先抬起再按下确保 Unity InputSystem 识别为新的 KeyDown
                _send_vk(prev_vk, is_up=True)
            self._held_vk[finger] = vk
            _send_vk(vk, is_up=False)
            self.keys_sent_count += 1
            return
        hwnd = self._hwnd()
        _bring_window_to_front(hwnd)
        need_alt = (self._hold_alt_mode if hold_alt is None else bool(hold_alt)) or _is_cursor_hidden_or_locked()
        if need_alt and not self._alt_held:
            logger.debug("PC 3D 乐园模式：按住 Left Alt 解锁鼠标指针")
            _send_vk(VK_LMENU, is_up=False)
            self._alt_held = True
            # 等待 Unity 3D 乐园收到 Left Alt 后解锁 CursorLockMode 并显示鼠标指针
            time.sleep(0.15)
        left, top, _, _ = self.frame_source.client_rect_screen()
        vx, vy = self._viewport_offset()
        _send_mouse_move(left + vx + ix, top + vy + iy)
        time.sleep(0.04)
        _send_mouse_button(down=True)
        self._mouse_fingers.add(finger)

    def move(self, finger: int, x: int, y: int) -> None:
        ix, iy = int(x), int(y)
        self._down[finger] = (ix, iy)
        if finger not in self._mouse_fingers:
            return
        left, top, _, _ = self.frame_source.client_rect_screen()
        vx, vy = self._viewport_offset()
        # 拖拽期间不调用 SetCursorPos，直接发 SendInput 绝对移动让 Windows 生成真实 WM_MOUSEMOVE + WM_INPUT delta
        _send_mouse_move(left + vx + ix, top + vy + iy, use_set_cursor_pos=False)

    def up(self, finger: int) -> None:
        pos = self._down.pop(finger, None)
        vk = self._held_vk.pop(finger, None)
        used_mouse = finger in self._mouse_fingers
        self._mouse_fingers.discard(finger)
        if vk is not None:
            _send_vk(vk, is_up=True)
        if used_mouse and pos is not None:
            ix, iy = pos
            left, top, _, _ = self.frame_source.client_rect_screen()
            vx, vy = self._viewport_offset()
            _send_mouse_move(left + vx + ix, top + vy + iy, use_set_cursor_pos=False)
            _send_mouse_button(down=False)
        if self._alt_held and not self._mouse_fingers:
            time.sleep(0.035)
            self._release_alt()

    def flush(self) -> None:
        pass

    def release_all(self) -> None:
        for f in list(self._down):
            self.up(f)
        self._release_alt()

    def tap(self, x: int, y: int, hold_s: float = 0.06, *, hold_alt: bool | None = None) -> None:
        self.down(9, x, y, hold_alt=hold_alt)
        try:
            self.flush()
            time.sleep(hold_s)
        finally:
            self.up(9)
            self.flush()

    def hold_keys(self, vks: list[int] | tuple[int, ...], hold_s: float = 0.4) -> None:
        """按住一组前台键盘按键（如 3D 乐园 WASD 移动），结束后保证全部松开。"""
        if not vks:
            return
        hwnd = self._hwnd()
        _bring_window_to_front(hwnd)
        pressed: list[int] = []
        try:
            for vk in vks:
                _send_vk(int(vk), is_up=False)
                pressed.append(int(vk))
            time.sleep(max(0.02, float(hold_s)))
        finally:
            for vk in reversed(pressed):
                _send_vk(vk, is_up=True)

    def move_mouse_relative(
        self,
        dx: int,
        dy: int = 0,
        *,
        steps: int = 10,
        interval_s: float = 0.012,
        ensure_lock: bool = True,
    ) -> None:
        """分步发送相对鼠标位移，用于 3D 乐园平稳旋转视角（校验前台焦点、统一释放 Left Alt 并保护锁鼠状态）。"""
        total_dx, total_dy = int(dx), int(dy)
        if total_dx == 0 and total_dy == 0:
            return
        hwnd = self._hwnd()
        _bring_window_to_front(hwnd)
        if os.name == "nt":
            fg = int(ctypes.windll.user32.GetForegroundWindow() or 0)
            if hwnd > 1 and fg != hwnd:
                _bring_window_to_front(hwnd)
                time.sleep(0.05)
                fg = int(ctypes.windll.user32.GetForegroundWindow() or 0)
            if hwnd > 1 and fg != hwnd:
                self.fg_miss_count += 1
                logger.warning(
                    "PC 3D 视角旋转：游戏窗口未获前台焦点（fg=%#x, game=%#x），跳过相对鼠标注入",
                    fg,
                    hwnd,
                )
                return
        if self._alt_held:
            self._release_alt()
            time.sleep(0.06)
        if ensure_lock and os.name == "nt" and not _is_cursor_hidden_or_locked():
            logger.debug("PC 3D 视角旋转：检测到鼠标尚未进入锁鼠状态，轻点视口上方安全空白区重新锁定")
            rect_fn = getattr(self.frame_source, "client_rect_screen", None)
            if callable(rect_fn):
                left, top, _, _ = rect_fn()
                vx, vy = self._viewport_offset()
                fw, fh = getattr(self.frame_source, "size", (1280, 720))
                safe_x = int(round(left + vx + 640 * (fw / 1280.0)))
                safe_y = int(round(top + vy + 120 * (fh / 720.0)))
                _send_mouse_move(safe_x, safe_y)
                time.sleep(0.02)
                btn_down = False
                try:
                    _send_mouse_button(down=True)
                    btn_down = True
                    time.sleep(0.03)
                finally:
                    if btn_down:
                        _send_mouse_button(down=False)
                time.sleep(0.06)
        n = max(1, int(steps))
        sent_x = 0
        sent_y = 0
        for idx in range(1, n + 1):
            cur_x = int(round(total_dx * idx / n))
            cur_y = int(round(total_dy * idx / n))
            step_x = cur_x - sent_x
            step_y = cur_y - sent_y
            if step_x != 0 or step_y != 0:
                _send_mouse_relative(step_x, step_y)
                sent_x = cur_x
                sent_y = cur_y
            if idx < n and interval_s > 0:
                time.sleep(float(interval_s))

    def wheel(
        self,
        x: int,
        y: int,
        delta: int = -120,
        *,
        steps: int = 1,
        interval_s: float = 0.035,
    ) -> None:
        """将鼠标移至目标客户区坐标并发送纯滚轮滚动（用于 PC 端 Unity 滚动列表：``delta < 0`` 向下翻，``> 0`` 向上翻）。"""
        hwnd = self._hwnd()
        _bring_window_to_front(hwnd)
        left, top, _, _ = self.frame_source.client_rect_screen()
        vx, vy = self._viewport_offset()
        _send_mouse_move(left + vx + int(x), top + vy + int(y))
        time.sleep(0.03)
        n = max(1, int(steps))
        for idx in range(n):
            _send_mouse_wheel(int(delta))
            if idx + 1 < n and interval_s > 0:
                time.sleep(float(interval_s))
        time.sleep(0.04)

    def ctrl_wheel(
        self,
        x: int,
        y: int,
        delta: int = -120,
        *,
        steps: int = 1,
        interval_s: float = 0.035,
    ) -> None:
        """按住 Left Ctrl 并在目标客户区坐标发送鼠标滚轮缩放（``delta < 0`` 缩小，``finally`` 确保释放 Ctrl）。"""
        hwnd = self._hwnd()
        _bring_window_to_front(hwnd)
        left, top, _, _ = self.frame_source.client_rect_screen()
        vx, vy = self._viewport_offset()
        _send_mouse_move(left + vx + int(x), top + vy + int(y))
        time.sleep(0.03)
        ctrl_held = False
        try:
            _send_vk(VK_LCONTROL, is_up=False)
            ctrl_held = True
            time.sleep(0.03)
            for idx in range(max(1, int(steps))):
                _send_mouse_wheel(int(delta))
                if idx + 1 < max(1, int(steps)) and interval_s > 0:
                    time.sleep(float(interval_s))
            time.sleep(0.04)
        finally:
            if ctrl_held:
                _send_vk(VK_LCONTROL, is_up=True)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_s: float = 0.35, steps: int = 16) -> None:
        self.down(9, x1, y1)
        try:
            self.flush()
            step_s = max(0.01, duration_s / max(1, steps))
            for k in range(1, steps + 1):
                time.sleep(step_s)
                nx = round(x1 + (x2 - x1) * k / steps)
                ny = round(y1 + (y2 - y1) * k / steps)
                self.move(9, nx, ny)
                self.flush()
            time.sleep(0.2)
        finally:
            self.up(9)
            self.flush()

    def close(self) -> None:
        self.release_all()


@contextlib.contextmanager
def open_pc_device(cfg: DeviceConfig) -> Iterator[tuple[Win32FrameSource, Win32Touch]]:
    src = Win32FrameSource(cfg)
    src.start()
    touch = Win32Touch(cfg, src)
    touch.start()
    try:
        yield src, touch
    finally:
        touch.close()
        src.close()
