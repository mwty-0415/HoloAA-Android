"""运行上下文组装：打开设备后端（MuMu / PC Win32 / ADB）、初始化 OCR、导航器与演奏会话。"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from .config import Config
from .device import adb
from .device.base import FrameSource, TouchBackend
from .nav.navigator import GameNavigator
from .nav.ocr import MaaOcr, OcrEngine
from .player.session import PlaySession
from .records import RecordStore

logger = logging.getLogger(__name__)


class SetupError(RuntimeError):
    """环境或配置问题（如模拟器未连接、窗口未找到、OCR 模型缺失），消息直接展示给用户。"""


@contextlib.contextmanager
def open_device(cfg: Config) -> Iterator[tuple[FrameSource, TouchBackend]]:
    """根据 ``cfg.device.backend`` 打开 ``(FrameSource, TouchBackend)``：
    - ``mumu``：MuMu 12 / 15 模拟器（``external_renderer_ipc.dll`` 极速内存截图 + IPC 或 minitouch 触控）
    - ``pc``：Steam 桌面版（Windows 窗口截图 + 消息/键鼠/触控注入）
    - ``adb``：通用 Android 模拟器/真机 ADB 截图与触控
    - ``android``：免 Root Android 11–15 高速真机（``scrcpy-server`` H.264 视频流 + 原生 10 指触控）
    - ``android_local``：独立 Android APK 本机桥接（Kotlin/Chaquopy 零 PC 运行）
    """
    backend = cfg.device.backend.strip().lower()
    try:
        if backend == "pc":
            from .device.pc_win32 import open_pc_device

            with open_pc_device(cfg.device) as (source, touch):
                logger.info("已连接 PC 桌面端窗口 (%dx%d，输入模式=%s)", *source.size, cfg.device.pc_input_mode)
                yield source, touch
        elif backend == "android":
            from .device.android_scrcpy import open_android_device

            with open_android_device(cfg.device) as (source, touch):
                logger.info(
                    "已连接免 Root Android 真机 %s (%dx%d，scrcpy 10 指触控)",
                    cfg.device.adb_serial or "默认",
                    *source.size,
                )
                yield source, touch
        elif backend == "android_local":
            from .device.android_local import open_android_local_device

            with open_android_local_device(cfg.device) as (source, touch):
                logger.info("已连接 Android 本机 APK 宿主 (%dx%d，本地 10 指触控)", *source.size)
                yield source, touch
        elif backend == "mumu":
            from .device.minitouch import MinitouchTouch
            from .device.mumu import MuMuFrameSource, MuMuTouch, describe_mumu, open_mumu

            adb.resolve_package(cfg.device)
            ipc = open_mumu(cfg.device)
            try:
                source = MuMuFrameSource(ipc)
                info_parts = describe_mumu(cfg.device)
                logger.info(
                    "已连接 MuMu 模拟器 #%d (%dx%d，触控=%s%s)",
                    cfg.device.instance,
                    *source.size,
                    cfg.device.touch,
                    f"，{' / '.join(info_parts)}" if info_parts else "",
                )
                if cfg.device.touch == "minitouch":
                    touch = MinitouchTouch(cfg.device, source.size, display_id=lambda: ipc.display_id)
                    touch.start()
                    try:
                        yield source, touch
                    finally:
                        touch.close()
                else:
                    touch_mumu = MuMuTouch(ipc)
                    try:
                        yield source, touch_mumu
                    finally:
                        touch_mumu.release_all()
            finally:
                ipc.disconnect()
        elif backend == "adb":
            with adb.open_adb_device(cfg.device) as (source, touch):
                logger.info("已连接通用 ADB 设备 %s (%dx%d)", cfg.device.adb_serial or "默认", *source.size)
                yield source, touch
        else:
            raise SetupError(f"不支持的设备后端：{cfg.device.backend!r}（应为 mumu / pc / adb / android / android_local）")
    except (FileNotFoundError, RuntimeError, OSError) as e:
        raise SetupError(str(e)) from e


def open_ocr(cfg: Config) -> OcrEngine | MaaOcr:
    """加载多语言 OCR 识别器（``android_local`` 优先使用宿主原生 OCR；其余按需加载 MaaFramework / RapidOCR）。"""
    backend = cfg.device.backend.strip().lower()
    if backend == "android_local":
        from .device.android_local import get_android_local_host, open_android_local_ocr

        host = get_android_local_host()
        if host is None:
            raise SetupError("Android 本机宿主未注册，无法初始化本机 OCR")
        if callable(getattr(host, "ocr_read", None)):
            try:
                return open_android_local_ocr(cfg)
            except Exception as e:
                raise SetupError(f"初始化 Android 本机 OCR 失败：{e}") from e
        logger.debug("Android 本机宿主未提供 ocr_read，尝试回退到 MaaOcr / RapidOCR")
    model = cfg.loop.ocr_model.strip()
    try:
        if model:
            try:
                import maa  # noqa: F401
                from .ocr_models import fetch

                fetch("resource/model/ocr", model)
            except Exception as e:
                logger.debug("跳过附加 MaaFramework OCR 模型下载（将使用回退引擎或现有模型）：%s", e)
        return MaaOcr(bundle="resource", model=model)
    except Exception as e:
        raise SetupError(f"初始化 OCR 失败：{e}") from e


def launch_game(cfg: Config) -> bool:
    """若游戏尚未运行则自动启动它（支持 MuMu/ADB 包名、Steam PC 端与 Android 本机宿主启动）。"""
    backend = cfg.device.backend.strip().lower()
    if backend == "pc":
        from .device.pc_win32 import ensure_pc_game_running

        return ensure_pc_game_running(cfg.device)
    if backend == "android_local":
        from .device.android_local import android_local_start_app, get_android_local_host

        if get_android_local_host() is None:
            raise SetupError("Android 本机宿主未注册，无法启动游戏")
        if android_local_start_app(cfg.device):
            time.sleep(3.0)
            return True
        logger.info("游戏已在运行 (%s)", cfg.device.package)
        return False
    adb.resolve_package(cfg.device)
    if adb.start_app(cfg.device):
        time.sleep(3.0)
        return True
    logger.info("游戏已在运行 (%s)", cfg.device.package)
    return False


def game_restarter(cfg: Config, source: FrameSource, stop: threading.Event | None = None) -> Callable[[], None]:
    """返回在游戏卡死或闪退时重启游戏的回调函数。"""

    def restart() -> None:
        backend = cfg.device.backend.strip().lower()
        if backend == "pc":
            from .device.pc_win32 import restart_pc_game

            restart_pc_game(cfg.device, stop=stop)
            return
        if backend == "android_local":
            from .device.android_local import android_local_start_app, android_local_stop_app, get_android_local_host

            if get_android_local_host() is None:
                raise SetupError("Android 本机宿主未注册，无法重启游戏")
            android_local_stop_app(cfg.device)
            if stop and stop.wait(2.0):
                return
            android_local_start_app(cfg.device)
            if stop and stop.wait(5.0):
                return
            return
        adb.resolve_package(cfg.device)
        adb.stop_app(cfg.device)
        if stop and stop.wait(2.0):
            return
        adb.start_app(cfg.device)
        if stop and stop.wait(5.0):
            return
        if hasattr(source, "ipc") and hasattr(source.ipc, "refresh_display_id"):
            source.ipc.refresh_display_id()

    return restart


def make_navigator(
    cfg: Config,
    source: FrameSource,
    touch: TouchBackend,
    ocr: OcrEngine | MaaOcr | None = None,
    stop: threading.Event | None = None,
    store: RecordStore | None = None,
) -> GameNavigator:
    """构建带进程检查与卡死自动重启能力的 :class:`GameNavigator`。"""
    ocr = ocr or open_ocr(cfg)
    backend = cfg.device.backend.strip().lower()
    if backend == "pc":
        from .device.pc_win32 import is_pc_game_running, pc_app_in_front

        app_running = lambda: is_pc_game_running(cfg.device)
        app_in_front = lambda: pc_app_in_front(cfg.device)
    elif backend == "android_local":
        from .device.android_local import android_local_app_in_front, android_local_app_running, get_android_local_host

        if get_android_local_host() is None:
            raise SetupError("Android 本机宿主未注册，无法构建导航器")
        app_running = lambda: android_local_app_running(cfg.device)
        app_in_front = lambda: android_local_app_in_front(cfg.device)
    else:
        if hasattr(source, "ipc") and hasattr(source.ipc, "refresh_display_id"):
            source.ipc.refresh_display_id()
        app_running = lambda: adb.app_running(cfg.device)
        app_in_front = lambda: adb.app_in_front(cfg.device)

    return GameNavigator(
        cfg,
        source,
        touch,
        ocr,
        stop=stop,
        restart_app=game_restarter(cfg, source, stop),
        app_running=app_running,
        store=store,
        app_in_front=app_in_front,
    )


@dataclass
class RunContext:
    cfg: Config
    source: FrameSource
    touch: TouchBackend
    ocr: OcrEngine | MaaOcr
    nav: GameNavigator
    session: PlaySession
    store: RecordStore


@contextlib.contextmanager
def open_context(
    cfg: Config,
    stop: threading.Event | None = None,
) -> Iterator[RunContext]:
    """打开完整运行上下文（设备、OCR、记录库、导航器、演奏会话）。"""
    ocr = open_ocr(cfg)
    store = RecordStore("data")
    with open_device(cfg) as (source, touch):
        nav = make_navigator(cfg, source, touch, ocr=ocr, stop=stop, store=store)
        session = PlaySession(
            cfg,
            source,
            touch,
            learned_offset_ms=store.learned_offset_ms,
            humanizer=nav.humanizer,
        )
        yield RunContext(
            cfg=cfg,
            source=source,
            touch=touch,
            ocr=ocr,
            nav=nav,
            session=session,
            store=store,
        )
