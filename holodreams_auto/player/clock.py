"""高精度计时：Windows 下提高定时器分辨率，先睡眠后自旋等待到目标时刻。"""

from __future__ import annotations

import contextlib
import ctypes
import sys
import time

now = time.perf_counter

THREAD_PRIORITY_ERROR_RETURN = 0x7FFFFFFF


@contextlib.contextmanager
def high_resolution_timer(period_ms: int = 1):
    """在上下文内把系统定时器分辨率提高到 ``period_ms``（仅 Windows 生效）。"""
    if sys.platform != "win32":
        yield
        return
    winmm = ctypes.WinDLL("winmm")
    winmm.timeBeginPeriod(period_ms)
    try:
        yield
    finally:
        winmm.timeEndPeriod(period_ms)


@contextlib.contextmanager
def raised_thread_priority():
    """在上下文内把当前线程设为最高优先级（Windows 为 THREAD_PRIORITY_TIME_CRITICAL；Android 本机通过宿主提优），退出时恢复。"""
    if sys.platform != "win32":
        try:
            from ..device.android_local import get_android_local_host

            host = get_android_local_host()
            raise_fn = getattr(host, "set_current_thread_high_priority", None) if host is not None else None
            if callable(raise_fn):
                raise_fn()
        except Exception:
            pass
        yield
        return
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentThread.restype = ctypes.c_void_p
    kernel32.GetThreadPriority.argtypes = [ctypes.c_void_p]
    kernel32.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
    thread = kernel32.GetCurrentThread()
    old = kernel32.GetThreadPriority(thread)
    if old == THREAD_PRIORITY_ERROR_RETURN:
        old = 0
    raised = bool(kernel32.SetThreadPriority(thread, 15))
    try:
        yield
    finally:
        if raised:
            kernel32.SetThreadPriority(thread, old)


def sleep_until(deadline: float, spin_s: float = 0.0015) -> float:
    """等待到 ``perf_counter() >= deadline``，返回实际到达时刻。"""
    while True:
        t = now()
        remaining = deadline - t
        if remaining <= 0:
            return t
        if remaining > spin_s:
            time.sleep(remaining - spin_s)
