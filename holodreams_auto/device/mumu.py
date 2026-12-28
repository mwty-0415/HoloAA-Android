"""基于 MuMu IPC 的高速截图源与触控后端。"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import numpy as np

from ..config import DeviceConfig
from .mumu_ipc import RET_FAILED, MuMuIpc, MuMuIpcError

logger = logging.getLogger(__name__)

RECOVER_S = 10.0
RECOVER_STEP_S = 1.0


class MuMuFrameSource:
    """只返回新渲染的帧（画面静止时每隔 idle_s 返回一帧）。"""

    def __init__(self, ipc: MuMuIpc, idle_s: float = 0.05):
        self.ipc = ipc
        self.idle_s = idle_s
        self._prev: np.ndarray | None = None
        self._prev_roi: np.ndarray | None = None
        self._roi_bounds: tuple[int, int] | None = None
        self._last = 0.0
        self._lock = threading.Lock()

    @property
    def size(self) -> tuple[int, int]:
        return self.ipc.width, self.ipc.height

    def grab(self) -> tuple[np.ndarray, float]:
        with self._lock:
            while True:
                raw = self._capture()
                t = time.perf_counter()
                sig = raw[::8, ::8, :3].copy()
                changed = self._prev is None or not np.array_equal(sig, self._prev)
                if changed or t - self._last >= self.idle_s:
                    self._prev = sig
                    if self._roi_bounds is not None:
                        ry0, ry1 = self._roi_bounds
                        h = raw.shape[0]
                        self._prev_roi = raw[h - ry1 : h - ry0 : 2, ::8, :3].copy()
                    self._last = t
                    return np.ascontiguousarray(raw[::-1, :, 2::-1]), t
                time.sleep(0.001)

    def grab_region(self, y0: int, y1: int) -> tuple[np.ndarray, float]:
        """仅翻转并拷贝顶部坐标 ``[y0, y1)`` 区域，降低视觉打歌帧转换耗时。"""
        with self._lock:
            h = self.ipc.height
            y0c = max(0, min(h - 1, int(y0)))
            y1c = max(y0c + 1, min(h, int(y1)))
            bounds = (y0c, y1c)
            if self._roi_bounds != bounds:
                self._roi_bounds = bounds
                self._prev_roi = None
            while True:
                raw = self._capture()
                t = time.perf_counter()
                rh = raw.shape[0]
                roi_raw = raw[rh - y1c : rh - y0c]
                sig = roi_raw[::2, ::8, :3].copy()
                changed = self._prev_roi is None or not np.array_equal(sig, self._prev_roi)
                if changed or t - self._last >= self.idle_s:
                    self._prev_roi = sig
                    self._prev = raw[::8, ::8, :3].copy()
                    self._last = t
                    return np.ascontiguousarray(roi_raw[::-1, :, 2::-1]), t
                time.sleep(0.001)

    def _capture(self) -> np.ndarray:
        try:
            return self.ipc.capture_raw()
        except MuMuIpcError as e:
            logger.warning("MuMu 截图失败（%s），%.0f 秒内重试", e, RECOVER_S)
        deadline = time.monotonic() + RECOVER_S
        while time.monotonic() < deadline:
            time.sleep(RECOVER_STEP_S)
            d = self.ipc.game_display_id()
            if d >= 0 and d != self.ipc.display_id:
                self.ipc.display_id = d
            try:
                raw = self.ipc.capture_raw()
            except MuMuIpcError:
                continue
            logger.info("MuMu 截图恢复了")
            return raw
        size = self.size
        self.ipc.connect()
        if self.size != size:
            raise MuMuIpcError(f"nemu_capture_display(分辨率从 {size[0]}x{size[1]} 变成了 {self.size[0]}x{self.size[1]})", RET_FAILED)
        raw = self.ipc.capture_raw()
        logger.info("重新连接 MuMu 后截图恢复了")
        return raw


class MuMuTouch:
    """触点编号 0~9 映射为 DLL 的 1~10（内置互斥锁并在 release_all 清空全部 10 个硬件槽位防卡键）。"""

    def __init__(self, ipc: MuMuIpc):
        self.ipc = ipc
        self._down: set[int] = set()
        self._lock = threading.Lock()

    def down(self, finger: int, x: int, y: int) -> None:
        with self._lock:
            self.ipc.finger_down(finger + 1, x, y)
            self._down.add(finger)

    def move(self, finger: int, x: int, y: int) -> None:
        with self._lock:
            self.ipc.finger_down(finger + 1, x, y)

    def up(self, finger: int) -> None:
        with self._lock:
            self.ipc.finger_up(finger + 1)
            self._down.discard(finger)

    def flush(self) -> None:
        pass

    def release_all(self) -> None:
        with self._lock:
            self._down.clear()
            for slot in range(1, 11):
                try:
                    self.ipc.finger_up(slot)
                except Exception:
                    pass

    def tap(self, x: int, y: int, hold_s: float = 0.06) -> None:
        self.down(9, x, y)
        time.sleep(hold_s)
        self.up(9)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_s: float = 0.35, steps: int = 18) -> None:
        self.down(9, x1, y1)
        step_s = max(0.01, duration_s / max(1, steps))
        for k in range(1, steps + 1):
            time.sleep(step_s)
            nx = round(x1 + (x2 - x1) * k / steps)
            ny = round(y1 + (y2 - y1) * k / steps)
            self.move(9, nx, ny)
        time.sleep(0.25)
        self.up(9)


def open_mumu(cfg: DeviceConfig) -> MuMuIpc:
    ipc = MuMuIpc(cfg.mumu_path, cfg.instance, package=cfg.package)
    ipc.connect()
    return ipc


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _get(d: dict, *keys: str):
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def describe_mumu(cfg: DeviceConfig) -> list[str]:
    root = Path(cfg.mumu_path)
    parts = []
    version = _get(_read_json(root / "configs" / "install_config.json"), "product", "version")
    if version:
        parts.append(f"MuMu {version}")
    vm = next(iter(sorted(root.glob(f"vms/*-{cfg.instance}/configs"))), None)
    if vm is not None:
        cpu, mem = (_get(_read_json(vm / "vm_config.json"), "vm", k) for k in ("cpu", "memory"))
        fps = _get(_read_json(vm / "customer_config.json"), "setting", "frame_setting", "desired_framerate")
        parts += [f"{label} {v}{unit}" for label, v, unit in (("CPU", cpu, " 核"), ("内存", mem, " GB"), ("帧率", fps, "")) if v]
    return parts
