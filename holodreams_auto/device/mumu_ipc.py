"""MuMu 模拟器 12 / 15 (Android 12 / 15) external_renderer_ipc.dll 的 ctypes 封装（高速截图 + 10 点触控）。"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from ctypes import POINTER, byref, c_char_p, c_int, c_ubyte, c_uint, c_wchar_p

import numpy as np

logger = logging.getLogger(__name__)

_SIGS: dict[str, tuple[list, object]] = {
    "nemu_connect": ([c_wchar_p, c_int], c_int),
    "nemu_disconnect": ([c_int], None),
    "nemu_get_display_id": ([c_int, c_char_p, c_int], c_int),
    "nemu_capture_display": ([c_int, c_uint, c_int, POINTER(c_int), POINTER(c_int), POINTER(c_ubyte)], c_int),
    "nemu_input_text": ([c_int, c_int, c_char_p], c_int),
    "nemu_input_event_touch_down": ([c_int, c_int, c_int, c_int], c_int),
    "nemu_input_event_touch_up": ([c_int, c_int], c_int),
    "nemu_input_event_key_down": ([c_int, c_int, c_int], c_int),
    "nemu_input_event_key_up": ([c_int, c_int, c_int], c_int),
    "nemu_input_event_finger_touch_down": ([c_int, c_int, c_int, c_int, c_int], c_int),
    "nemu_input_event_finger_touch_up": ([c_int, c_int, c_int], c_int),
}

DLL_SUBDIRS = (
    r"nx_main\sdk",
    r"nx_device\15.0\shell\sdk",
    r"nx_device\12.0\shell\sdk",
    r"shell\sdk",
)

RET_OK = 0
RET_RPC_EXCEPTION = 1
RET_NO_CONNECTION = 2
RET_BAD_ARG = 3
RET_FAILED = 4

KEY_ESC, KEY_ENTER, KEY_HOME, KEY_BACK = 1, 28, 102, 158


class MuMuIpcError(RuntimeError):
    def __init__(self, func: str, ret: int):
        super().__init__(f"{func} 失败（返回 {ret}）")
        self.func, self.ret = func, ret


def _has_dll(install_dir: str) -> str | None:
    if not install_dir:
        return None
    for sub in DLL_SUBDIRS:
        p = os.path.join(install_dir, sub, "external_renderer_ipc.dll")
        if os.path.isfile(p):
            return p
    return None


def resolve_mumu_dir(install_dir: str = "") -> str:
    """若配置的 mumu_path 下找不到 DLL，则自动扫描各盘符常见 MuMu 12/15 安装路径。"""
    if _has_dll(install_dir):
        return os.path.abspath(install_dir)
    for drive in "CDEFGHIJKLMNOPQRSTUVWXYZ":
        for rel in (
            r"MuMuPlayer",
            r"MuMu Player 12",
            r"MuMuPlayer-12.0",
            r"Program Files\Netease\MuMuPlayer",
            r"Program Files\Netease\MuMuPlayer-12.0",
            r"Program Files\Netease\MuMu Player 12",
        ):
            cand = f"{drive}:\\{rel}"
            if _has_dll(cand):
                logger.info("自动检测到 MuMu 安装目录：%s", cand)
                return cand
    return os.path.abspath(install_dir or r"D:\MuMuPlayer")


def find_dll(install_dir: str) -> str:
    resolved = resolve_mumu_dir(install_dir)
    p = _has_dll(resolved)
    if p:
        return p
    raise FileNotFoundError(f"在 {install_dir} 下找不到 external_renderer_ipc.dll")


_dlls: dict[str, ctypes.CDLL] = {}
_refs: dict[tuple[str, int], tuple[int, int]] = {}
_global_lock = threading.Lock()


def _load_quiet(path: str) -> ctypes.CDLL:
    if os.name != "nt":
        return ctypes.CDLL(path)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetStdHandle.restype = ctypes.c_void_p
    k32.GetStdHandle.argtypes = [ctypes.c_uint32]
    k32.SetStdHandle.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.CreateFileW.argtypes = [
        c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p
    ]
    STD_OUTPUT, STD_ERROR = 0xFFFFFFF5, 0xFFFFFFF4
    nul = k32.CreateFileW("NUL", 0x40000000, 3, None, 3, 0, None)
    if nul in (None, ctypes.c_void_p(-1).value):
        return ctypes.CDLL(path)
    saved = {h: k32.GetStdHandle(h) for h in (STD_OUTPUT, STD_ERROR)}
    try:
        for h in saved:
            k32.SetStdHandle(h, nul)
        return ctypes.CDLL(path)
    finally:
        for h, v in saved.items():
            k32.SetStdHandle(h, v)
        k32.CloseHandle(nul)


def _load_dll(path: str) -> ctypes.CDLL:
    with _global_lock:
        dll = _dlls.get(path)
        if dll is None:
            dll = _load_quiet(path)
            for name, (argtypes, restype) in _SIGS.items():
                fn = getattr(dll, name)
                fn.argtypes = argtypes
                fn.restype = restype
            _dlls[path] = dll
        return dll


class MuMuIpc:
    """一个 MuMu 模拟器实例的 IPC 连接。"""

    def __init__(
        self,
        install_dir: str,
        index: int,
        package: str | None = None,
        app_index: int = 0,
        dll_path: str | None = None,
        single_lock: bool = True,
    ):
        self.install_dir = resolve_mumu_dir(install_dir)
        self.index = int(index)
        self.package = package if package and package != "auto" else None
        self.app_index = int(app_index)
        self.dll_path = dll_path or find_dll(self.install_dir)
        self.dll = _load_dll(self.dll_path)
        self.handle = 0
        self.display_id = 0
        self.width = 0
        self.height = 0
        self._buf = None
        self._cap_lock = threading.RLock()
        self._in_lock = self._cap_lock if single_lock else threading.RLock()

    def connect(self) -> int:
        with self._cap_lock, self._in_lock:
            if self.handle:
                self._disconnect_locked()
            key = (self.install_dir, self.index)
            with _global_lock:
                h, n = _refs.get(key, (0, 0))
                if not h:
                    for attempt in range(3):
                        h = self.dll.nemu_connect(self.install_dir, self.index)
                        if h > 0:
                            break
                        if attempt < 2:
                            time.sleep(1.0)
                    if h <= 0:
                        raise MuMuIpcError(f"nemu_connect({self.install_dir!r}, {self.index})，模拟器实例是否已启动？", h)
                _refs[key] = (h, n + 1)
            self.handle = h
            try:
                self.refresh_display_id()
                self._query_size()
            except Exception:
                self._disconnect_locked()
                raise
            logger.debug("已连接 MuMu 实例 %d（handle %d，display %d，%dx%d）", self.index, h, self.display_id, self.width, self.height)
            return h

    def _disconnect_locked(self) -> None:
        if not self.handle:
            return
        key = (self.install_dir, self.index)
        with _global_lock:
            h, n = _refs.get(key, (0, 0))
            if n <= 1:
                self.dll.nemu_disconnect(self.handle)
                _refs.pop(key, None)
            else:
                _refs[key] = (h, n - 1)
        self.handle = 0
        self._buf = None

    def disconnect(self) -> None:
        with self._cap_lock, self._in_lock:
            self._disconnect_locked()

    def __enter__(self) -> "MuMuIpc":
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.disconnect()

    def refresh_display_id(self) -> int:
        d = -1
        if self.package:
            d = self.dll.nemu_get_display_id(self.handle, self.package.encode("utf-8"), self.app_index)
        if d < 0:
            d = self.dll.nemu_get_display_id(self.handle, b"default", 0)
        self.display_id = d if d >= 0 else 0
        return self.display_id

    def game_display_id(self) -> int:
        if not self.package or not self.handle:
            return -1
        return self.dll.nemu_get_display_id(self.handle, self.package.encode("utf-8"), self.app_index)

    def wait_for_game_display(self, timeout_s: float = 60.0, stop=None, poll_s: float = 0.5) -> bool:
        deadline = time.monotonic() + timeout_s
        while True:
            d = self.game_display_id()
            if d >= 0:
                self.display_id = d
                return True
            if stop is not None and stop.is_set():
                return False
            if time.monotonic() >= deadline:
                return False
            time.sleep(poll_s)

    def _query_size(self) -> tuple[int, int]:
        w, h = c_int(0), c_int(0)
        ret = self.dll.nemu_capture_display(self.handle, self.display_id, 0, byref(w), byref(h), None)
        if ret != RET_OK:
            raise MuMuIpcError("nemu_capture_display(取尺寸)", ret)
        if w.value <= 0 or h.value <= 0:
            raise MuMuIpcError(f"nemu_capture_display 返回无效分辨率 ({w.value}x{h.value})", RET_FAILED)
        self.width, self.height = w.value, h.value
        self._buf = (c_ubyte * (self.width * self.height * 4))()
        return self.width, self.height

    def capture_raw(self) -> np.ndarray:
        with self._cap_lock:
            if not self.handle:
                raise MuMuIpcError("nemu_capture_display", RET_NO_CONNECTION)
            w, h = c_int(0), c_int(0)
            n = len(self._buf)
            ret = self.dll.nemu_capture_display(self.handle, self.display_id, n, byref(w), byref(h), self._buf)
            if ret != RET_OK:
                raise MuMuIpcError("nemu_capture_display", ret)
            if w.value * h.value * 4 != n:
                raise MuMuIpcError("nemu_capture_display(分辨率已变化，需要重连)", RET_FAILED)
            self.width, self.height = w.value, h.value
            return np.frombuffer(self._buf, dtype=np.uint8).reshape(h.value, w.value, 4)

    def screenshot(self) -> np.ndarray:
        raw = self.capture_raw()
        return np.ascontiguousarray(raw[::-1, :, 2::-1])

    def _chk(self, name: str, ret: int) -> None:
        if ret != RET_OK:
            raise MuMuIpcError(name, ret)

    def finger_down(self, finger: int, x: int, y: int) -> None:
        with self._in_lock:
            self._chk(
                "finger_touch_down",
                self.dll.nemu_input_event_finger_touch_down(self.handle, self.display_id, finger, int(x), int(y)),
            )

    finger_move = finger_down

    def finger_up(self, finger: int) -> None:
        with self._in_lock:
            self._chk("finger_touch_up", self.dll.nemu_input_event_finger_touch_up(self.handle, self.display_id, finger))

    def key_down(self, linux_keycode: int) -> None:
        with self._in_lock:
            self._chk("key_down", self.dll.nemu_input_event_key_down(self.handle, self.display_id, linux_keycode))

    def key_up(self, linux_keycode: int) -> None:
        with self._in_lock:
            self._chk("key_up", self.dll.nemu_input_event_key_up(self.handle, self.display_id, linux_keycode))
