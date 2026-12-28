"""设备抽象：截图源（FrameSource）与触控/键鼠输入后端（TouchBackend）协议。

坐标统一为「游戏画面像素」：横屏方向、原点左上，尺寸为 ``FrameSource.size``。
"""

from __future__ import annotations

import os
import subprocess
from typing import Any, Protocol, runtime_checkable

import numpy as np


def hidden_subprocess_kwargs(*, pipe_stdin: bool = False) -> dict[str, Any]:
    """Windows 下避免无控制台父进程（如 pythonw）派生子进程时出现 WinError 6/50 或闪出黑框。"""
    kw: dict[str, Any] = {"stdin": subprocess.PIPE if pipe_stdin else subprocess.DEVNULL}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return kw


@runtime_checkable
class TouchBackend(Protocol):
    def down(self, finger: int, x: int, y: int) -> None: ...

    def move(self, finger: int, x: int, y: int) -> None: ...

    def up(self, finger: int) -> None: ...

    def flush(self) -> None: ...

    def release_all(self) -> None: ...

    def tap(self, x: int, y: int, hold_s: float = 0.06) -> None: ...

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_s: float = 0.35, steps: int = 16) -> None: ...


@runtime_checkable
class FrameSource(Protocol):
    @property
    def size(self) -> tuple[int, int]:
        """(宽, 高)，横屏像素尺寸。"""
        ...

    def grab(self) -> tuple[np.ndarray, float]:
        """返回 (BGR 图像 HxWx3 uint8, 截图完成时的 perf_counter 时刻)。"""
        ...
