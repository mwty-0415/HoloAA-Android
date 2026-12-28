"""Windows 全局停止快捷键监听（支持用户自定义任意单键或组合键，无第三方依赖）。"""

from __future__ import annotations

import ctypes
import os
import threading
import time
from collections.abc import Callable
from typing import Any

# Win32 修饰键虚拟键码
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12  # Alt

_MODIFIER_ALIASES: dict[str, tuple[str, int]] = {
    "CTRL": ("Ctrl", VK_CONTROL),
    "CONTROL": ("Ctrl", VK_CONTROL),
    "CONTROL_L": ("Ctrl", VK_CONTROL),
    "CONTROL_R": ("Ctrl", VK_CONTROL),
    "ALT": ("Alt", VK_MENU),
    "ALT_L": ("Alt", VK_MENU),
    "ALT_R": ("Alt", VK_MENU),
    "MENU": ("Alt", VK_MENU),
    "SHIFT": ("Shift", VK_SHIFT),
    "SHIFT_L": ("Shift", VK_SHIFT),
    "SHIFT_R": ("Shift", VK_SHIFT),
}
_MODIFIER_ORDER = ("Ctrl", "Alt", "Shift")
_MODIFIER_VK = {"Ctrl": VK_CONTROL, "Alt": VK_MENU, "Shift": VK_SHIFT}

# 主键映射：大写别名 -> (规范显示名, Win32 VK)
_MAIN_KEYS: dict[str, tuple[str, int]] = {}
for _i in range(1, 13):
    _MAIN_KEYS[f"F{_i}"] = (f"F{_i}", 0x6F + _i)
for _c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    _MAIN_KEYS[_c] = (_c, ord(_c))
for _d in "0123456789":
    _MAIN_KEYS[_d] = (_d, ord(_d))
    _MAIN_KEYS[f"NUM{_d}"] = (f"Num{_d}", 0x60 + int(_d))
    _MAIN_KEYS[f"KP_{_d}"] = (f"Num{_d}", 0x60 + int(_d))

_SPECIAL_KEYS: dict[str, tuple[str, int]] = {
    "ESC": ("Esc", 0x1B),
    "ESCAPE": ("Esc", 0x1B),
    "TAB": ("Tab", 0x09),
    "SPACE": ("Space", 0x20),
    "ENTER": ("Enter", 0x0D),
    "RETURN": ("Enter", 0x0D),
    "BACKSPACE": ("Backspace", 0x08),
    "PAUSE": ("Pause", 0x13),
    "BREAK": ("Pause", 0x13),
    "CAPSLOCK": ("CapsLock", 0x14),
    "CAPS_LOCK": ("CapsLock", 0x14),
    "SCROLLLOCK": ("ScrollLock", 0x91),
    "SCROLL_LOCK": ("ScrollLock", 0x91),
    "INSERT": ("Insert", 0x2D),
    "INS": ("Insert", 0x2D),
    "DELETE": ("Delete", 0x2E),
    "DEL": ("Delete", 0x2E),
    "HOME": ("Home", 0x24),
    "END": ("End", 0x23),
    "PAGEUP": ("PageUp", 0x21),
    "PRIOR": ("PageUp", 0x21),
    "PGUP": ("PageUp", 0x21),
    "PAGEDOWN": ("PageDown", 0x22),
    "NEXT": ("PageDown", 0x22),
    "PGDN": ("PageDown", 0x22),
    "UP": ("Up", 0x26),
    "DOWN": ("Down", 0x28),
    "LEFT": ("Left", 0x25),
    "RIGHT": ("Right", 0x27),
    "NUM+": ("Num+", 0x6B),
    "KP_ADD": ("Num+", 0x6B),
    "NUM-": ("Num-", 0x6D),
    "KP_SUBTRACT": ("Num-", 0x6D),
    "NUM*": ("Num*", 0x6A),
    "KP_MULTIPLY": ("Num*", 0x6A),
    "NUM/": ("Num/", 0x6F),
    "KP_DIVIDE": ("Num/", 0x6F),
    "`": ("`", 0xC0),
    "~": ("`", 0xC0),
    "GRAVE": ("`", 0xC0),
    "ASCIITILDE": ("`", 0xC0),
    "-": ("-", 0xBD),
    "MINUS": ("-", 0xBD),
    "=": ("=", 0xBB),
    "EQUAL": ("=", 0xBB),
    "[": ("[", 0xDB),
    "BRACKETLEFT": ("[", 0xDB),
    "]": ("]", 0xDD),
    "BRACKETRIGHT": ("]", 0xDD),
    "\\": ("\\", 0xDC),
    "BACKSLASH": ("\\", 0xDC),
    ";": (";", 0xBA),
    "SEMICOLON": (";", 0xBA),
    "'": ("'", 0xDE),
    "APOSTROPHE": ("'", 0xDE),
    ",": (",", 0xBC),
    "COMMA": (",", 0xBC),
    ".": (".", 0xBE),
    "PERIOD": (".", 0xBE),
    "/": ("/", 0xBF),
    "SLASH": ("/", 0xBF),
}
_MAIN_KEYS.update(_SPECIAL_KEYS)

_DISABLE_TOKENS = frozenset({"NONE", "OFF", "DISABLED", "关闭", "无", "禁用"})

# 常用推荐列表（供文档/下拉或预设参考；实际支持任意自定义单键/组合键）
STOP_HOTKEY_CHOICES: tuple[str, ...] = ("F9", "F10", "F11", "F12", "Pause", "End", "none")

# 仅修饰键自身的 Tk keysym，录制快捷键时忽略，等待用户按下主键
_MODIFIER_KEYSYMS = frozenset(
    {
        "Shift_L",
        "Shift_R",
        "Control_L",
        "Control_R",
        "Alt_L",
        "Alt_R",
        "Super_L",
        "Super_R",
        "Win_L",
        "Win_R",
        "Meta_L",
        "Meta_R",
    }
)


def parse_hotkey(name: str | None) -> tuple[str, tuple[int, ...]] | None:
    """解析快捷键字符串（支持单键如 ``F9`` / ``Home`` 或组合键如 ``Ctrl+Shift+Q``）。

    返回 ``(规范名称, (vk1, ...))``；禁用时返回 ``("none", ())``；无效字符串返回 ``None``。
    """
    raw = str(name or "").strip()
    if not raw or raw.upper() in _DISABLE_TOKENS or raw in _DISABLE_TOKENS:
        return ("none", ())

    # 兼容 "Num+"，避免 "+" 被误当作组合键分隔符拆断
    safe_raw = raw.replace("NUM+", "KP_ADD").replace("Num+", "KP_ADD").replace("num+", "KP_ADD")
    parts = [p.strip() for p in safe_raw.split("+") if p.strip()]
    if not parts:
        return None

    mods: set[str] = set()
    main: tuple[str, int] | None = None
    for idx, tok in enumerate(parts):
        up = tok.upper()
        if idx < len(parts) - 1 and up in _MODIFIER_ALIASES:
            mods.add(_MODIFIER_ALIASES[up][0])
            continue
        if up in _MAIN_KEYS:
            if main is not None:
                return None
            main = _MAIN_KEYS[up]
        elif up in _MODIFIER_ALIASES:
            # 不允许只配修饰键而没有主键
            return None
        else:
            return None

    if main is None:
        return None

    ordered_mods = [m for m in _MODIFIER_ORDER if m in mods]
    label = "+".join([*ordered_mods, main[0]])
    vks = tuple([*(_MODIFIER_VK[m] for m in ordered_mods), main[1]])
    return (label, vks)


def normalize_stop_hotkey(name: str | None, default: str = "F9") -> str:
    """将配置或命令行传入的快捷键名称归一化为标准值（无效时回退 ``default``）。"""
    parsed = parse_hotkey(name)
    if parsed is None:
        return default
    return parsed[0]


def hotkey_vks(name: str | None) -> tuple[int, ...]:
    """返回快捷键对应的 Win32 虚拟键码元组；禁用或无效返回空元组。"""
    parsed = parse_hotkey(name)
    if parsed is None:
        return ()
    return parsed[1]


def hotkey_vk(name: str | None) -> int | None:
    """兼容旧接口：单键快捷键返回其 Win32 虚拟键码，组合键返回主键键码，禁用返回 ``None``。"""
    vks = hotkey_vks(name)
    return vks[-1] if vks else None


def tk_event_to_hotkey(event: Any) -> str | None:
    """将 Tkinter ``<KeyPress>`` 事件转换为规范快捷键字符串（仅按修饰键时返回 ``None``）。"""
    keysym = str(getattr(event, "keysym", "") or "")
    if not keysym or keysym in _MODIFIER_KEYSYMS:
        return None

    state = int(getattr(event, "state", 0) or 0)
    mods: list[str] = []
    if state & 0x0004:  # Control
        mods.append("Ctrl")
    # 注意：Windows Tkinter 中 0x0008 是 NumLock（常亮），Alt 标志位仅是 0x20000；非 Windows (X11) 才用 0x0008
    alt_mask = 0x20000 if os.name == "nt" else (0x20000 | 0x0008)
    if state & alt_mask:
        mods.append("Alt")
    if state & 0x0001:  # Shift
        mods.append("Shift")

    # 优先使用 keysym；在按下 Ctrl+字母 时 Windows Tk 可能把 keysym 变成控制字符，此时回退 keycode
    key_tok = keysym
    if key_tok.upper() not in _MAIN_KEYS:
        kc = int(getattr(event, "keycode", 0) or 0)
        if 0x41 <= kc <= 0x5A or 0x30 <= kc <= 0x39:
            key_tok = chr(kc)
        elif 0x70 <= kc <= 0x7B:
            key_tok = f"F{kc - 0x6F}"
        else:
            for alias, (_lbl, vk) in _SPECIAL_KEYS.items():
                if vk == kc:
                    key_tok = alias
                    break

    candidate = "+".join([*mods, key_tok]) if mods else key_tok
    parsed = parse_hotkey(candidate)
    if parsed is None or parsed[0] == "none":
        return None
    return parsed[0]


def _win32_key_down(vk: int) -> bool:
    if os.name != "nt":
        return False
    try:
        return bool(int(ctypes.windll.user32.GetAsyncKeyState(int(vk))) & 0x8000)
    except Exception:
        return False


class GlobalHotkeyWatcher:
    """后台线程轮询 Win32 ``GetAsyncKeyState`` 实现全局停止快捷键（支持单键与组合键，上升沿触发 + 防抖）。"""

    def __init__(
        self,
        hotkey: str | None,
        on_trigger: Callable[[], None],
        *,
        poll_interval: float = 0.04,
        debounce_s: float = 0.35,
        key_state_fn: Callable[[int], bool] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._hotkey = normalize_stop_hotkey(hotkey)
        self._vks = hotkey_vks(self._hotkey)
        self._on_trigger = on_trigger
        self._poll_interval = max(0.01, float(poll_interval))
        self._debounce_s = max(0.05, float(debounce_s))
        self._key_state_fn = key_state_fn or _win32_key_down
        self._stop = threading.Event()
        self._paused = False
        self._thread: threading.Thread | None = None
        self._was_down = False
        self._last_fire = 0.0

    @property
    def hotkey(self) -> str:
        with self._lock:
            return self._hotkey

    def set_hotkey(self, hotkey: str | None) -> str:
        norm = normalize_stop_hotkey(hotkey)
        vks = hotkey_vks(norm)
        with self._lock:
            self._hotkey = norm
            self._vks = vks
            self._was_down = False
        return norm

    def set_paused(self, paused: bool) -> None:
        """录制新快捷键期间暂停触发，避免录制旧快捷键时误触停止。"""
        with self._lock:
            self._paused = bool(paused)
            self._was_down = False

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if self._key_state_fn is _win32_key_down and os.name != "nt":
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="global-stop-hotkey", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=0.5)
        self._thread = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                vks = self._vks
                paused = self._paused
            if paused or not vks:
                self._was_down = False
                self._stop.wait(0.12)
                continue
            try:
                down = all(bool(self._key_state_fn(vk)) for vk in vks)
            except Exception:
                down = False
            now = time.monotonic()
            if down and not self._was_down and (now - self._last_fire) >= self._debounce_s:
                self._last_fire = now
                self._was_down = True
                try:
                    self._on_trigger()
                except Exception:
                    pass
            elif not down:
                self._was_down = False
            self._stop.wait(self._poll_interval)
