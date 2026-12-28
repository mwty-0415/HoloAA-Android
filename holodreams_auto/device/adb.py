"""经 adb 启动 / 重启游戏及通用 ADB 截图/触控后端。"""

from __future__ import annotations

import contextlib
import csv
import logging
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from ..config import ALL_PACKAGES, GLOBAL_PACKAGE, DeviceConfig
from .base import hidden_subprocess_kwargs

logger = logging.getLogger(__name__)

CONNECT_TRIES = 3
CONNECT_RETRY_S = 2.0
ADB_LOG = Path(tempfile.gettempdir()) / "adb.log"
ADB_LOG_TAIL = 16384
PORTS_GONE = re.compile(r"no buffer space|cannot create service socket ?pair", re.I)
SYSTEM_PIDS = ("0", "4")
_PACKAGE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z0-9_]+)+$")
_CONNECT_ERR_RE = re.compile(r"unable to connect|cannot connect|failed to connect", re.I)


def validate_package_name(package: str) -> str:
    """校验 Android 包名格式，杜绝 adb shell 参数/命令注入。"""
    pkg = str(package or "").strip()
    if not _PACKAGE_RE.fullmatch(pkg):
        raise ValueError(f"非法的 Android 包名：{package!r}")
    return pkg


class AdbError(subprocess.SubprocessError):
    """adb 命令失败：消息里带上 adb 的输出和看得出来的原因。"""


def connect(adb: str, serial: str, timeout_s: float) -> None:
    """``adb connect``，失败时隔一会儿重试，都失败时抛 :class:`AdbError`。"""
    if ":" not in serial:
        return
    for attempt in range(1, CONNECT_TRIES + 1):
        try:
            res = subprocess.run(
                [adb, "connect", serial],
                check=True,
                capture_output=True,
                timeout=timeout_s,
                **hidden_subprocess_kwargs(),
            )
            combined = b"".join(x for x in (res.stdout, res.stderr) if isinstance(x, bytes)).decode("utf-8", "replace")
            if _CONNECT_ERR_RE.search(combined):
                raise subprocess.CalledProcessError(1, res.args, output=res.stdout, stderr=res.stderr)
            return
        except subprocess.CalledProcessError as e:
            if attempt == CONNECT_TRIES:
                raise AdbError(f"adb connect {serial} 失败：{_output(e)}{ports_hint()}") from e
            logger.debug("adb connect %s 失败（%s），%.0fs 后重试", serial, _output(e), CONNECT_RETRY_S)
            time.sleep(CONNECT_RETRY_S)


def _output(e: subprocess.CalledProcessError) -> str:
    raw = b"".join(x for x in (e.stdout, e.stderr) if isinstance(x, bytes))
    lines = [s.strip() for s in raw.decode("utf-8", "replace").splitlines() if s.strip()]
    return " / ".join(lines) or f"退出码 {e.returncode}"


def ports_hint() -> str:
    """检查 Windows 临时端口是否耗尽导致 adb 无法启动。"""
    try:
        with ADB_LOG.open("rb") as f:
            f.seek(max(0, f.seek(0, 2) - ADB_LOG_TAIL))
            tail = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    m = PORTS_GONE.search(tail.rsplit("--- adb starting", 1)[-1])
    if not m:
        return ""
    hog = _port_hog()
    who = f"连接最多的是 {hog}，结束它或重启电脑后恢复" if hog else "重启电脑后恢复"
    return f"。本机的网络端口用光了，adb 启动不了（{ADB_LOG} 里有「{m.group(0)}」）：{who}"


def _port_hog() -> str:
    try:
        out = subprocess.run(
            ["netstat", "-ano", "-p", "tcp"], capture_output=True, timeout=15, **hidden_subprocess_kwargs()
        ).stdout
        rows = (line.split() for line in out.decode("ascii", "replace").splitlines())
        counts = Counter(r[-1] for r in rows if len(r) >= 4 and r[0] == "TCP" and r[-1] not in SYSTEM_PIDS)
        if not counts:
            return ""
        pid, n = counts.most_common(1)[0]
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            timeout=15,
            **hidden_subprocess_kwargs(),
        )
        line = out.stdout.decode("oem", "replace").strip()
    except (OSError, subprocess.SubprocessError, LookupError):
        return ""
    name = next(csv.reader([line]))[0] if line.startswith('"') else ""
    return f"{name or '未知进程'}（PID {pid}，{n} 个连接）"


def _which_valid_win_adb() -> str | None:
    """Windows 下仅接受 PATH 中真实非空的 ``.exe`` 可执行文件，避免命中 0 字节无后缀 ``adb`` 文件。"""
    cand = shutil.which("adb.exe")
    if not cand:
        return None
    p = Path(cand)
    try:
        if p.suffix.lower() == ".exe" and p.is_file() and p.stat().st_size > 0:
            return str(p)
    except OSError:
        return None
    return None


def adb_path(cfg: DeviceConfig) -> str:
    if cfg.adb_path:
        return cfg.adb_path
    if os.name != "nt":
        which_adb = shutil.which("adb")
        if which_adb:
            return which_adb
        raise FileNotFoundError("在 PATH 下找不到 adb，请安装 Android Platform-Tools 或配置 device.adb_path")
    backend = str(getattr(cfg, "backend", "") or "").strip().lower()
    if backend == "android":
        win_adb = _which_valid_win_adb()
        if win_adb:
            return win_adb
    from .mumu_ipc import resolve_mumu_dir

    mumu_dir = resolve_mumu_dir(cfg.mumu_path)
    cfg.mumu_path = mumu_dir
    for sub in ("nx_main", "shell", r"nx_device\12.0\shell", r"nx_device\15.0\shell"):
        p = Path(mumu_dir) / sub / "adb.exe"
        try:
            if p.is_file() and p.stat().st_size > 0:
                return str(p)
        except OSError:
            continue
    win_adb = _which_valid_win_adb()
    if win_adb:
        return win_adb
    raise FileNotFoundError(f"在 {cfg.mumu_path} 或 PATH 下找不到 adb.exe，请配置 device.adb_path")


def list_online_devices(adb: str, timeout_s: float = 10.0) -> list[str]:
    """返回当前 ``adb devices`` 中处于 ``device`` 在线状态的序列号列表。"""
    res = subprocess.run(
        [adb, "devices"],
        check=True,
        capture_output=True,
        timeout=timeout_s,
        **hidden_subprocess_kwargs(),
    )
    out = res.stdout.decode("utf-8", "replace")
    devices: list[str] = []
    for line in out.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device":
            devices.append(parts[0])
    return devices


def adb_serial(cfg: DeviceConfig) -> str:
    if cfg.adb_serial:
        return cfg.adb_serial.strip()
    return f"127.0.0.1:{16384 + 32 * cfg.instance}"


def _runner(cfg: DeviceConfig, timeout_s: float):
    adb, serial = adb_path(cfg), adb_serial(cfg)

    def run(*args: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(
            [adb, *args], check=check, capture_output=True, timeout=timeout_s, **hidden_subprocess_kwargs()
        )

    connect(adb, serial, timeout_s)
    return serial, run


MONKEY_NO_APP = 252


def _launch(run, serial: str, package: str) -> None:
    pkg = validate_package_name(package)
    try:
        run("-s", serial, "shell", "monkey", "-p", pkg, "-c", "android.intent.category.LAUNCHER", "1")
    except subprocess.CalledProcessError as e:
        if e.returncode != MONKEY_NO_APP:
            raise
        from ..context import SetupError

        raise SetupError(f"模拟器（{serial}）里没装 {pkg}，启动不了：请确认游戏已安装且区服配置正确") from e


def _running(run, serial: str, package: str) -> bool:
    pkg = validate_package_name(package)
    return bool(run("-s", serial, "shell", "pidof", pkg, check=False).stdout.strip())


def _in_front(run, serial: str, package: str) -> bool:
    pkg = validate_package_name(package)
    out = run("-s", serial, "shell", "dumpsys", "window", check=False).stdout.decode("utf-8", "replace")
    m = re.search(r"mCurrentFocus=Window\{\S+ \S+ ([^\s/}]+)", out)
    return m is None or m.group(1) == pkg


def app_running(cfg: DeviceConfig, timeout_s: float = 15.0) -> bool:
    resolve_package(cfg, timeout_s)
    serial, run = _runner(cfg, timeout_s)
    return _running(run, serial, cfg.package)


def app_in_front(cfg: DeviceConfig, timeout_s: float = 15.0) -> bool:
    resolve_package(cfg, timeout_s)
    serial, run = _runner(cfg, timeout_s)
    return _in_front(run, serial, cfg.package)


def start_app(cfg: DeviceConfig, timeout_s: float = 30.0) -> bool:
    """游戏没在运行时启动它，在后台时切回前台（不重启），返回是否启动或切换了。"""
    resolve_package(cfg, timeout_s)
    serial, run = _runner(cfg, timeout_s)
    if _running(run, serial, cfg.package):
        if _in_front(run, serial, cfg.package):
            return False
        logger.info("游戏在后台，经 adb（%s）切回前台", serial)
    else:
        logger.info("经 adb（%s）启动 %s", serial, cfg.package)
    _launch(run, serial, cfg.package)
    return True


def stop_app(cfg: DeviceConfig, timeout_s: float = 15.0) -> None:
    resolve_package(cfg, timeout_s)
    pkg = validate_package_name(cfg.package)
    serial, run = _runner(cfg, timeout_s)
    run("-s", serial, "shell", "am", "force-stop", pkg, check=False)


def resolve_package(cfg: DeviceConfig, timeout_s: float = 15.0) -> None:
    """自动检测国际服 (game.qualiarts.hololive.dreams.com) 与日服 (game.qualiarts.hololive.dreams.jp)。"""
    if cfg.package == "auto" or not cfg.package:
        cfg.package = GLOBAL_PACKAGE
    cfg.package = validate_package_name(cfg.package)
    if cfg.package not in ALL_PACKAGES:
        return
    other = next(p for p in ALL_PACKAGES if p != cfg.package)
    try:
        serial, run = _runner(cfg, timeout_s)
        out = run("-s", serial, "shell", "pm", "list", "packages", "game.qualiarts.hololive.dreams", check=False).stdout
        installed = set(re.findall(r"^package:(\S+)", out.decode("utf-8", "replace"), re.M))
        if other not in installed:
            return
        if cfg.package in installed:
            if _running(run, serial, cfg.package) or not _running(run, serial, other):
                return
            logger.info("国际服与日服均已安装，正在运行的是 %s，自动切换（原配置 %s）", other, cfg.package)
        else:
            logger.info("模拟器未安装 %s，自动切换到已安装的 %s", cfg.package, other)
    except (OSError, subprocess.SubprocessError) as e:
        logger.debug("检测 hololive Dreams 包名失败：%s", e)
        return
    cfg.package = other


def versions(cfg: DeviceConfig, timeout_s: float = 10.0) -> tuple[str, str]:
    """返回 (Android 版本, 游戏版本)。"""
    resolve_package(cfg, timeout_s)
    pkg = validate_package_name(cfg.package)
    serial, run = _runner(cfg, timeout_s)
    cmd = f"getprop ro.build.version.release; dumpsys package {shlex.quote(pkg)} 2>/dev/null | grep -m1 versionName"
    out = run("-s", serial, "shell", cmd, check=False).stdout.decode("utf-8", "replace")
    lines = out.split()
    m = re.search(r"versionName=(\S+)", out)
    return (lines[0] if lines and "=" not in lines[0] else ""), (m.group(1) if m else "")


def restart_app(cfg: DeviceConfig, timeout_s: float = 30.0) -> None:
    resolve_package(cfg, timeout_s)
    pkg = validate_package_name(cfg.package)
    serial, run = _runner(cfg, timeout_s)
    logger.warning("经 adb（%s）重启 %s", serial, pkg)
    run("-s", serial, "shell", "am", "force-stop", pkg)
    _launch(run, serial, pkg)


class AdbFrameSource:
    """通用 ADB 截图源（``adb exec-out screencap -p``），用于非 MuMu 模拟器或真机回退。"""

    def __init__(self, cfg: DeviceConfig) -> None:
        self.cfg = cfg
        self._adb = adb_path(cfg)
        self._serial = adb_serial(cfg)
        self.size: tuple[int, int] = (1280, 720)

    def start(self) -> None:
        connect(self._adb, self._serial, 15.0)
        img = self.capture()
        h, w = img.shape[:2]
        self.size = (w, h)
        logger.info("ADB 截图源已就绪：%s (%dx%d)", self._serial, w, h)

    def capture(self) -> np.ndarray:
        r = subprocess.run(
            [self._adb, "-s", self._serial, "exec-out", "screencap", "-p"],
            check=True,
            capture_output=True,
            timeout=15.0,
            **hidden_subprocess_kwargs(),
        )
        arr = np.frombuffer(r.stdout, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("ADB screencap 解码失败")
        h, w = img.shape[:2]
        self.size = (w, h)
        return img

    def grab(self) -> tuple[np.ndarray, float]:
        img = self.capture()
        return img, time.perf_counter()

    def close(self) -> None:
        pass


class AdbTouch:
    """通用 ADB 触控后端（基于 ``adb shell input``，适合 UI 导航与日常任务）。"""

    def __init__(self, cfg: DeviceConfig) -> None:
        self.cfg = cfg
        self._adb = adb_path(cfg)
        self._serial = adb_serial(cfg)
        self._down_pos: dict[int, tuple[int, int]] = {}
        self._last_pos: dict[int, tuple[int, int]] = {}

    def start(self) -> None:
        connect(self._adb, self._serial, 15.0)

    def down(self, finger: int, x: int, y: int) -> None:
        self._down_pos[finger] = (int(x), int(y))
        self._last_pos[finger] = (int(x), int(y))

    def move(self, finger: int, x: int, y: int) -> None:
        self._last_pos[finger] = (int(x), int(y))

    def _adb_input(self, *args: str) -> None:
        subprocess.run(
            [self._adb, "-s", self._serial, "shell", "input", *args],
            capture_output=True,
            timeout=10.0,
            **hidden_subprocess_kwargs(),
        )

    def up(self, finger: int) -> None:
        start = self._down_pos.pop(finger, None)
        end = self._last_pos.pop(finger, None)
        if start is None:
            return
        x0, y0 = start
        x1, y1 = end or start
        if abs(x1 - x0) <= 5 and abs(y1 - y0) <= 5:
            self._adb_input("tap", str(x0), str(y0))
        else:
            self._adb_input("swipe", str(x0), str(y0), str(x1), str(y1), "150")

    def flush(self) -> None:
        pass

    def release_all(self) -> None:
        self._down_pos.clear()
        self._last_pos.clear()

    def tap(self, x: int, y: int, hold_s: float = 0.06) -> None:
        ms = max(40, int(round(hold_s * 1000)))
        self._adb_input("swipe", str(int(x)), str(int(y)), str(int(x)), str(int(y)), str(ms))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_s: float = 0.35, steps: int = 16) -> None:
        ms = max(100, int(round(duration_s * 1000)))
        self._adb_input("swipe", str(int(x1)), str(int(y1)), str(int(x2)), str(int(y2)), str(ms))

    def close(self) -> None:
        self.release_all()


@contextlib.contextmanager
def open_adb_device(cfg: DeviceConfig) -> Iterator[tuple[AdbFrameSource, AdbTouch]]:
    resolve_package(cfg)
    src = AdbFrameSource(cfg)
    src.start()
    touch = AdbTouch(cfg)
    touch.start()
    try:
        yield src, touch
    finally:
        touch.close()
        src.close()
