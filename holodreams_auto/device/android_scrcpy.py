"""免 Root Android 11–15 高速真机后端（基于官方 scrcpy-server）。

架构说明：
- 零 Root、零内存读取、零游戏进程注入；仅经 ``adb push`` + ``app_process`` 运行官方签名的 ``scrcpy-server``。
- 视频链路：独立后台线程解析 scrcpy v5.2 流头 + 会话尺寸元包 + Annex-B H.264 帧，由懒导入的 PyAV（``av``）
  以低延迟模式解码，仅原子保留最新一帧，彻底消除帧队列积压。
- 触控链路：经 ``control`` socket 发送原生 32 字节 ``INJECT_TOUCH_EVENT``（``pointer_id = 0..9``），
  支持真 10 指并发 ``DOWN / MOVE / UP``，并自动同步当前横屏视频分辨率（兼容正/反横屏旋转）。
- 退出清理：异常或关闭时在 ``finally`` 内彻底释放全部活跃触点、关闭双 socket、终止远端进程、
  撤销 ``adb forward`` 映射并清理远端临时 ``scrcpy-server.jar``。
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import re
import secrets
import socket
import struct
import subprocess
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import DeviceConfig
from . import adb
from .base import hidden_subprocess_kwargs

logger = logging.getLogger(__name__)

# 固定版本官方 scrcpy-server 元数据（来源：https://github.com/Genymobile/scrcpy/releases/tag/v5.2）
SCRCPY_SERVER_VERSION = "5.2"
SCRCPY_SERVER_FILENAME = f"scrcpy-server-v{SCRCPY_SERVER_VERSION}"
SCRCPY_SERVER_SHA256 = "24c077cb675b72adfa759e9d46a561585201a999fba172e196de85c71aae7e56"
REMOTE_SERVER_PATH = "/data/local/tmp/scrcpy-server.jar"

# scrcpy v5.2 二进制协议常量（对齐 ControlMessageReader.java / Streamer.java / DesktopConnection.java）
CONTROL_MSG_INJECT_TOUCH_EVENT = 2
ACTION_DOWN = 0
ACTION_UP = 1
ACTION_MOVE = 2
PRESSURE_DOWN = 0xFFFF
PRESSURE_UP = 0

DEVICE_NAME_LEN = 64
VIDEO_HEADER_LEN = 4
PACKET_HEADER_LEN = 12
CODEC_ID_H264 = 0x68323634  # b"h264"
PACKET_FLAG_SESSION = 1 << 63
PACKET_FLAG_CONFIG = 1 << 62
PACKET_FLAG_KEY_FRAME = 1 << 61
PTS_MASK = (1 << 61) - 1

# type(u8), action(u8), pointerId(i64), x(i32), y(i32), w(u16), h(u16), pressure(u16), actionBtn(i32), buttons(i32)
TOUCH_EVENT_STRUCT = struct.Struct(">BBqiiHHHii")
_SERIAL_RE = re.compile(r"^[A-Za-z0-9._:\-]+$")


@dataclass(frozen=True)
class PacketHeader:
    """scrcpy v5.2 视频流 12 字节包头解析结果（会话尺寸元包或编码帧元包）。"""

    is_session: bool
    is_client_resize: bool = False
    width: int = 0
    height: int = 0
    is_config: bool = False
    is_keyframe: bool = False
    pts_us: int = 0
    packet_size: int = 0


def default_scrcpy_server_path() -> Path:
    """返回仓库内置固定版本 ``scrcpy-server`` 的默认路径。"""
    return Path(__file__).resolve().parents[2] / "third_party" / "scrcpy" / SCRCPY_SERVER_FILENAME


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def verify_server_binary(path: str | Path, *, expected_sha256: str | None = SCRCPY_SERVER_SHA256) -> str:
    """校验 ``scrcpy-server`` 文件存在且 SHA-256 与预期一致，返回实际十六进制摘要。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"找不到 scrcpy-server 文件：{p}（请确认 third_party/scrcpy/{SCRCPY_SERVER_FILENAME} 完整或配置 device.scrcpy_server_path）"
        )
    actual = compute_file_sha256(p)
    if expected_sha256:
        exp = expected_sha256.strip().lower()
        if actual != exp:
            raise RuntimeError(
                f"scrcpy-server SHA-256 校验失败：{p}\n"
                f"  期望：{exp}\n"
                f"  实际：{actual}\n"
                "文件可能已损坏或版本不匹配，拒绝推送到真机。"
            )
    return actual


def validate_adb_serial(serial: str) -> str:
    s = str(serial or "").strip()
    if not s or not _SERIAL_RE.fullmatch(s):
        raise ValueError(f"非法的 ADB 设备序列号：{serial!r}")
    return s


def encode_inject_touch_event(
    action: int,
    pointer_id: int,
    x: int,
    y: int,
    screen_width: int,
    screen_height: int,
    *,
    pressure: int | None = None,
    action_button: int = 0,
    buttons: int = 0,
) -> bytes:
    """将触控动作编码为 scrcpy 32 字节 ``INJECT_TOUCH_EVENT`` 控制包。"""
    sw = max(1, min(0xFFFF, int(screen_width)))
    sh = max(1, min(0xFFFF, int(screen_height)))
    cx = max(0, min(sw - 1, int(x)))
    cy = max(0, min(sh - 1, int(y)))
    act = int(action) & 0xFF
    if pressure is None:
        p_val = PRESSURE_UP if act == ACTION_UP else PRESSURE_DOWN
    else:
        p_val = max(0, min(0xFFFF, int(pressure)))
    return TOUCH_EVENT_STRUCT.pack(
        CONTROL_MSG_INJECT_TOUCH_EVENT,
        act,
        int(pointer_id),
        cx,
        cy,
        sw,
        sh,
        p_val,
        int(action_button),
        int(buttons),
    )


def decode_inject_touch_event(data: bytes) -> dict[str, int]:
    """解码 32 字节 ``INJECT_TOUCH_EVENT`` 控制包（用于协议校验与单元测试）。"""
    if len(data) != TOUCH_EVENT_STRUCT.size:
        raise ValueError(f"INJECT_TOUCH_EVENT 长度应为 {TOUCH_EVENT_STRUCT.size} 字节，实际 {len(data)}")
    msg_type, action, pointer_id, x, y, sw, sh, pressure, action_btn, buttons = TOUCH_EVENT_STRUCT.unpack(data)
    return {
        "type": msg_type,
        "action": action,
        "pointer_id": pointer_id,
        "x": x,
        "y": y,
        "screen_width": sw,
        "screen_height": sh,
        "pressure": pressure,
        "action_button": action_btn,
        "buttons": buttons,
    }


def parse_device_meta(raw: bytes) -> str:
    if len(raw) != DEVICE_NAME_LEN:
        raise ValueError(f"device_meta 应为 {DEVICE_NAME_LEN} 字节，实际 {len(raw)}")
    return raw.split(b"\x00", 1)[0].decode("utf-8", "replace")


def parse_video_header(raw: bytes) -> int:
    if len(raw) != VIDEO_HEADER_LEN:
        raise ValueError(f"video_header 应为 {VIDEO_HEADER_LEN} 字节，实际 {len(raw)}")
    (codec_id,) = struct.unpack(">I", raw)
    return int(codec_id)


def parse_packet_header(raw: bytes) -> PacketHeader:
    if len(raw) != PACKET_HEADER_LEN:
        raise ValueError(f"packet_header 应为 {PACKET_HEADER_LEN} 字节，实际 {len(raw)}")
    u64, u32 = struct.unpack(">QI", raw)
    if u64 & PACKET_FLAG_SESSION:
        flags_hi, width, height = struct.unpack(">III", raw)
        return PacketHeader(
            is_session=True,
            is_client_resize=bool(flags_hi & 1),
            width=int(width),
            height=int(height),
        )
    return PacketHeader(
        is_session=False,
        is_config=bool(u64 & PACKET_FLAG_CONFIG),
        is_keyframe=bool(u64 & PACKET_FLAG_KEY_FRAME),
        pts_us=int(u64 & PTS_MASK),
        packet_size=int(u32),
    )


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    if n <= 0:
        return b""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv(n - got)
        if not chunk:
            raise EOFError(f"scrcpy socket 在读取 {n} 字节时提前断开（已读 {got} 字节）")
        view[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


def _pick_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def resolve_android_serial(adb_exe: str, cfg: DeviceConfig, timeout_s: float = 15.0) -> str:
    """解析 Android 真机序列号：支持 USB 序列号、无线 ``ip:port``，留空时自动探测唯一在线真机。"""
    raw = str(cfg.adb_serial or "").strip()
    if raw:
        serial = validate_adb_serial(raw)
        if ":" in serial:
            adb.connect(adb_exe, serial, timeout_s)
        return serial

    devices = adb.list_online_devices(adb_exe, timeout_s=timeout_s)
    if not devices:
        raise RuntimeError(
            "未检测到在线的 Android 设备：请用 USB 连接手机并开启「USB 调试」，"
            "或在配置中填写无线调试地址 device.adb_serial（如 192.168.1.23:5555）"
        )
    if len(devices) == 1:
        serial = validate_adb_serial(devices[0])
        cfg.adb_serial = serial
        return serial

    # 多设备时优先挑选唯一非本机模拟器的真机
    non_local = [d for d in devices if not d.startswith("emulator-") and not d.startswith("127.0.0.1:")]
    if len(non_local) == 1:
        serial = validate_adb_serial(non_local[0])
        cfg.adb_serial = serial
        return serial

    raise RuntimeError(
        f"检测到多台在线 ADB 设备：{', '.join(devices)}；"
        "请通过 device.adb_serial 显式指定目标真机序列号或无线 ip:port"
    )


class _PyAvH264Decoder:
    """基于懒导入 PyAV（``av``）的零缓冲低延迟 H.264 解码器。"""

    def __init__(self) -> None:
        try:
            import av  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "免 Root Android 真机后端需要 PyAV (av>=13.0) 进行低延迟 H.264 解码，"
                "请安装依赖：pip install 'av>=13.0'"
            ) from exc
        self._av = av
        self._ctx: Any = None
        self._pending_config: bytes = b""
        self.reset()

    def reset(self) -> None:
        ctx = self._av.codec.CodecContext.create("h264", "r")
        # 禁用多帧流水线线程（FF_THREAD_FRAME），避免解码器额外积压 2~3 帧延迟
        ctx.thread_type = "SLICE"
        ctx.thread_count = 1
        try:
            ctx.flags |= self._av.codec.context.Flags.low_delay
        except Exception:
            pass
        self._ctx = ctx
        self._pending_config = b""

    def decode(self, payload: bytes, *, is_config: bool = False) -> np.ndarray | None:
        if not payload:
            return None
        if is_config:
            self._pending_config += payload
            return None
        if self._pending_config:
            data = self._pending_config + payload
            self._pending_config = b""
        else:
            data = payload
        packet = self._av.Packet(data)
        frames = self._ctx.decode(packet)
        if not frames:
            return None
        # 仅将最新解码帧转为 BGR24，避免中间旧帧浪费转换耗时
        return np.ascontiguousarray(frames[-1].to_ndarray(format="bgr24"))


def build_server_launch_cmd(
    adb_exe: str,
    serial: str,
    scid: int,
    *,
    max_size: int = 1600,
    max_fps: int = 60,
    bit_rate: int = 8_000_000,
    server_version: str = SCRCPY_SERVER_VERSION,
) -> list[str]:
    """构造无 Root ``app_process`` 启动命令（仅列表参数，杜绝命令注入）。"""
    scid_hex = f"{int(scid) & 0x7FFFFFFF:08x}"
    args = [
        adb_exe,
        "-s",
        validate_adb_serial(serial),
        "shell",
        f"CLASSPATH={REMOTE_SERVER_PATH}",
        "app_process",
        "/",
        "com.genymobile.scrcpy.Server",
        str(server_version),
        f"scid={scid_hex}",
        "log_level=warn",
        "audio=false",
        "video=true",
        "video_codec=h264",
        f"max_size={max(0, int(max_size))}",
        f"max_fps={max(0, int(max_fps))}",
        f"video_bit_rate={max(500_000, int(bit_rate))}",
        "tunnel_forward=true",
        "control=true",
        "cleanup=true",
        "clipboard_autosync=false",
        "power_off_on_close=false",
        "send_device_meta=true",
        "send_stream_meta=true",
        "send_frame_meta=true",
        "send_dummy_byte=true",
    ]
    return args


class AndroidScrcpySession:
    """管理单台 Android 真机的 scrcpy-server 生命周期、视频解码线程与控制通道。"""

    def __init__(
        self,
        cfg: DeviceConfig,
        *,
        decoder_factory: Any | None = None,
        connect_timeout_s: float = 10.0,
        first_frame_timeout_s: float = 10.0,
    ) -> None:
        self.cfg = cfg
        self._adb = adb.adb_path(cfg)
        self._serial = resolve_android_serial(self._adb, cfg)
        self._decoder_factory = decoder_factory
        self._connect_timeout_s = max(1.0, float(connect_timeout_s))
        self._first_frame_timeout_s = max(1.0, float(first_frame_timeout_s))

        self.device_name: str = ""
        self._local_port: int | None = None
        self._scid: int = 0
        self._proc: subprocess.Popen | None = None
        self._video_sock: socket.socket | None = None
        self._control_sock: socket.socket | None = None
        self._control_lock = threading.Lock()

        self._frame_lock = threading.Lock()
        self._frame_cv = threading.Condition(self._frame_lock)
        self._latest_frame: np.ndarray | None = None
        self._latest_ts: float = 0.0
        self._frame_seq: int = 0
        self._video_size: tuple[int, int] = (1280, 720)
        self._video_error: Exception | None = None

        self._stop = threading.Event()
        self._video_thread: threading.Thread | None = None
        self._stdout_thread: threading.Thread | None = None
        self._closed = False
        self._pushed_remote = False
        self._forwarded_port: int | None = None
        self._touch_release_cb: Any | None = None

    @property
    def serial(self) -> str:
        return self._serial

    @property
    def video_size(self) -> tuple[int, int]:
        with self._frame_lock:
            return self._video_size

    def set_touch_release_callback(self, cb: Any | None) -> None:
        self._touch_release_cb = cb

    def _resolve_server_path(self) -> tuple[Path, str | None]:
        custom = str(getattr(self.cfg, "scrcpy_server_path", "") or "").strip()
        default_p = default_scrcpy_server_path()
        if not custom:
            return default_p, SCRCPY_SERVER_SHA256
        p = Path(custom)
        try:
            same_as_default = p.resolve() == default_p.resolve()
        except OSError:
            same_as_default = False
        return p, (SCRCPY_SERVER_SHA256 if same_as_default else None)

    def _run_adb(self, *args: str, check: bool = True, timeout_s: float = 15.0) -> subprocess.CompletedProcess:
        return subprocess.run(
            [self._adb, "-s", self._serial, *args],
            check=check,
            capture_output=True,
            timeout=timeout_s,
            **hidden_subprocess_kwargs(),
        )

    def start(self) -> None:
        try:
            decoder = self._decoder_factory() if self._decoder_factory is not None else _PyAvH264Decoder()

            server_path, expected_sha = self._resolve_server_path()
            sha = verify_server_binary(server_path, expected_sha256=expected_sha)
            logger.debug("scrcpy-server 校验通过：%s (sha256=%s...)", server_path.name, sha[:12])

            self._run_adb("push", str(server_path), REMOTE_SERVER_PATH, timeout_s=20.0)
            self._pushed_remote = True

            self._scid = secrets.randbelow(0x7FFFFFFE) + 1
            self._local_port = _pick_free_local_port()
            socket_name = f"scrcpy_{self._scid:08x}"
            self._run_adb("forward", f"tcp:{self._local_port}", f"localabstract:{socket_name}", timeout_s=10.0)
            self._forwarded_port = self._local_port

            cmd = build_server_launch_cmd(
                self._adb,
                self._serial,
                self._scid,
                max_size=int(getattr(self.cfg, "scrcpy_max_size", 1600) or 0),
                max_fps=int(getattr(self.cfg, "scrcpy_max_fps", 60) or 0),
                bit_rate=int(getattr(self.cfg, "scrcpy_bit_rate", 8_000_000) or 8_000_000),
            )
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                **hidden_subprocess_kwargs(),
            )

            self._video_sock, self._control_sock = self._connect_sockets(self._local_port)
            self._start_stdout_drain()
            self.device_name = parse_device_meta(_recv_exact(self._video_sock, DEVICE_NAME_LEN))
            codec_id = parse_video_header(_recv_exact(self._video_sock, VIDEO_HEADER_LEN))
            if codec_id != CODEC_ID_H264:
                raise RuntimeError(
                    f"scrcpy 视频流编解码器异常：期望 H.264 (0x{CODEC_ID_H264:08x})，收到 0x{codec_id:08x}"
                )

            self._video_thread = threading.Thread(
                target=self._video_loop,
                args=(decoder,),
                name=f"scrcpy-video-{self._serial}",
                daemon=True,
            )
            self._video_thread.start()
            self._wait_first_frame()
        except Exception:
            self.close()
            raise

    def _connect_sockets(self, local_port: int) -> tuple[socket.socket, socket.socket]:
        deadline = time.monotonic() + self._connect_timeout_s
        last_err: Exception | None = None
        video_sock: socket.socket | None = None

        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                out = ""
                try:
                    if self._proc.stdout is not None:
                        out = self._proc.stdout.read().decode("utf-8", "replace").strip()
                except Exception:
                    pass
                raise RuntimeError(
                    f"远端 scrcpy-server 提前退出（code={self._proc.returncode}）：{out or '无输出'}"
                )
            s: socket.socket | None = None
            try:
                s = socket.create_connection(("127.0.0.1", local_port), timeout=1.0)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(1.0)
                dummy = _recv_exact(s, 1)
                if len(dummy) == 1:
                    s.settimeout(5.0)
                    video_sock = s
                    break
            except (OSError, EOFError) as exc:
                last_err = exc
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass
                time.sleep(0.05)

        if video_sock is None:
            raise RuntimeError(f"连接 scrcpy 视频通道超时（127.0.0.1:{local_port}）：{last_err}")

        control_sock: socket.socket | None = None
        try:
            control_sock = socket.create_connection(("127.0.0.1", local_port), timeout=3.0)
            control_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            control_sock.settimeout(3.0)
        except Exception:
            try:
                video_sock.close()
            except OSError:
                pass
            if control_sock is not None:
                try:
                    control_sock.close()
                except OSError:
                    pass
            raise
        return video_sock, control_sock

    def _start_stdout_drain(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        self._stdout_thread = threading.Thread(
            target=self._stdout_drain_loop,
            args=(proc.stdout,),
            name=f"scrcpy-stdout-{self._serial}",
            daemon=True,
        )
        self._stdout_thread.start()

    def _stdout_drain_loop(self, stream: Any) -> None:
        try:
            while True:
                raw = stream.readline()
                if not isinstance(raw, (bytes, bytearray)) or not raw:
                    break
                line = raw.decode("utf-8", "replace").rstrip()
                if line:
                    logger.debug("scrcpy-server[%s]: %s", self._serial, line)
        except Exception:
            pass

    def _wait_first_frame(self) -> None:
        deadline = time.monotonic() + self._first_frame_timeout_s
        with self._frame_cv:
            while self._latest_frame is None:
                if self._video_error is not None:
                    raise RuntimeError(f"scrcpy 首帧解码失败：{self._video_error}") from self._video_error
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise RuntimeError("等待 scrcpy 首帧超时（请确认手机已亮屏解锁）")
                self._frame_cv.wait(timeout=min(0.1, rem))

    def _video_loop(self, decoder: Any) -> None:
        sock = self._video_sock
        if sock is None:
            return
        try:
            while not self._stop.is_set():
                try:
                    hdr_bytes = _recv_exact(sock, PACKET_HEADER_LEN)
                except socket.timeout:
                    continue
                hdr = parse_packet_header(hdr_bytes)
                if hdr.is_session:
                    if hdr.width > 0 and hdr.height > 0:
                        with self._frame_lock:
                            prev = self._video_size
                            self._video_size = (hdr.width, hdr.height)
                        if prev != (hdr.width, hdr.height):
                            logger.info("scrcpy 视频会话尺寸更新：%dx%d", hdr.width, hdr.height)
                        decoder.reset()
                    continue

                if hdr.packet_size <= 0:
                    continue
                payload = _recv_exact(sock, hdr.packet_size)
                bgr = decoder.decode(payload, is_config=hdr.is_config)
                if bgr is not None and bgr.size > 0:
                    ts = time.perf_counter()
                    fh, fw = bgr.shape[:2]
                    with self._frame_cv:
                        self._latest_frame = bgr
                        self._latest_ts = ts
                        self._video_size = (fw, fh)
                        self._frame_seq += 1
                        self._frame_cv.notify_all()
        except Exception as exc:
            if not self._stop.is_set():
                logger.warning("scrcpy 视频解码线程退出：%s", exc)
                with self._frame_cv:
                    self._video_error = exc
                    self._frame_cv.notify_all()

    def get_latest_frame(self, *, last_seq: int = -1, wait_s: float = 0.05) -> tuple[np.ndarray, float, int]:
        deadline = time.monotonic() + max(0.0, float(wait_s))
        with self._frame_cv:
            while self._latest_frame is None or (self._frame_seq == last_seq and time.monotonic() < deadline):
                if self._video_error is not None and self._latest_frame is None:
                    raise RuntimeError(f"scrcpy 视频流中断：{self._video_error}") from self._video_error
                if self._stop.is_set():
                    if self._latest_frame is not None:
                        break
                    raise RuntimeError("scrcpy 会话已关闭")
                rem = deadline - time.monotonic()
                if self._latest_frame is not None and rem <= 0:
                    break
                self._frame_cv.wait(timeout=min(0.02, max(0.001, rem if rem > 0 else 0.02)))
            if self._latest_frame is None:
                raise RuntimeError("scrcpy 暂无可用视频帧")
            return self._latest_frame, self._latest_ts, self._frame_seq

    def peek_latest_frame(self) -> tuple[np.ndarray, float]:
        with self._frame_lock:
            if self._latest_frame is None:
                raise RuntimeError("scrcpy 暂无可用视频帧")
            return self._latest_frame, self._latest_ts

    def send_control(self, data: bytes) -> None:
        if not data:
            return
        with self._control_lock:
            sock = self._control_sock
            if sock is None:
                raise RuntimeError("scrcpy 控制通道未连接或已关闭")
            sock.sendall(data)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        with self._frame_cv:
            self._frame_cv.notify_all()

        # 1. 先尽力经控制通道释放全部活跃触点，防卡键
        try:
            cb = self._touch_release_cb
            if callable(cb):
                cb()
        except Exception:
            logger.debug("关闭前释放 scrcpy 触点失败（忽略）", exc_info=True)

        # 2. 关闭控制与视频 socket
        with self._control_lock:
            ctrl_sock = self._control_sock
            self._control_sock = None
        for sock in (ctrl_sock, self._video_sock):
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass
        self._video_sock = None

        # 3. 回收视频解码线程
        if self._video_thread is not None and self._video_thread.is_alive():
            self._video_thread.join(timeout=2.0)
        self._video_thread = None

        # 4. 终止远端 app_process 并关闭管道句柄
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=1.0)
            except Exception:
                pass
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass

        if self._stdout_thread is not None and self._stdout_thread.is_alive():
            self._stdout_thread.join(timeout=1.0)
        self._stdout_thread = None

        # 5. 移除 adb forward 端口映射
        fwd_port = self._forwarded_port
        self._forwarded_port = None
        if fwd_port is not None:
            try:
                self._run_adb("forward", "--remove", f"tcp:{fwd_port}", check=False, timeout_s=5.0)
            except Exception:
                logger.debug("移除 adb forward tcp:%d 失败（忽略）", fwd_port, exc_info=True)

        # 6. 清理远端临时 scrcpy-server.jar
        if self._pushed_remote:
            self._pushed_remote = False
            try:
                self._run_adb("shell", "rm", "-f", REMOTE_SERVER_PATH, check=False, timeout_s=5.0)
            except Exception:
                logger.debug("清理远端 %s 失败（忽略）", REMOTE_SERVER_PATH, exc_info=True)


class AndroidScrcpyFrameSource:
    """实现 :class:`FrameSource` 协议的 scrcpy 零积压高速视频帧源。"""

    def __init__(self, session: AndroidScrcpySession, *, idle_s: float = 0.05) -> None:
        self._session = session
        self._idle_s = max(0.005, float(idle_s))
        self._last_seq = -1

    @property
    def size(self) -> tuple[int, int]:
        return self._session.video_size

    def grab(self) -> tuple[np.ndarray, float]:
        frame, ts, seq = self._session.get_latest_frame(last_seq=self._last_seq, wait_s=self._idle_s)
        self._last_seq = seq
        return frame, ts

    def grab_region(self, y0: int, y1: int) -> tuple[np.ndarray, float]:
        frame, ts = self.grab()
        h = frame.shape[0]
        y0c = max(0, min(h - 1, int(y0)))
        y1c = max(y0c + 1, min(h, int(y1)))
        return frame[y0c:y1c], ts

    def grab_rect(self, x: int, y: int, w: int, h: int) -> tuple[np.ndarray, float]:
        frame, ts = self._session.peek_latest_frame()
        fh, fw = frame.shape[:2]
        x0 = max(0, min(fw - 1, int(x)))
        y0 = max(0, min(fh - 1, int(y)))
        x1 = max(x0 + 1, min(fw, x0 + max(1, int(w))))
        y1 = max(y0 + 1, min(fh, y0 + max(1, int(h))))
        return frame[y0:y1, x0:x1], ts

    def close(self) -> None:
        self._session.close()


class AndroidScrcpyTouch:
    """实现 :class:`TouchBackend` 协议的真 10 指原生触控注入器（``INJECT_TOUCH_EVENT``）。"""

    is_keyboard_lanes: bool = False

    def __init__(self, session: AndroidScrcpySession) -> None:
        self._session = session
        self._lock = threading.Lock()
        self._buf = bytearray()
        self._active: dict[int, tuple[int, int]] = {}
        self._session.set_touch_release_callback(self.release_all)

    def _append_event(self, action: int, finger: int, x: int, y: int) -> None:
        sw, sh = self._session.video_size
        pkt = encode_inject_touch_event(action, int(finger), int(x), int(y), sw, sh)
        self._buf.extend(pkt)

    def down(self, finger: int, x: int, y: int) -> None:
        f = int(finger)
        ix, iy = int(x), int(y)
        with self._lock:
            prev = self._active.pop(f, None)
            if prev is not None:
                self._append_event(ACTION_UP, f, prev[0], prev[1])
            self._append_event(ACTION_DOWN, f, ix, iy)
            self._active[f] = (ix, iy)

    def move(self, finger: int, x: int, y: int) -> None:
        f = int(finger)
        ix, iy = int(x), int(y)
        with self._lock:
            self._append_event(ACTION_MOVE, f, ix, iy)
            self._active[f] = (ix, iy)

    def up(self, finger: int) -> None:
        f = int(finger)
        with self._lock:
            pos = self._active.pop(f, None)
            if pos is None:
                return
            self._append_event(ACTION_UP, f, pos[0], pos[1])

    def flush(self) -> None:
        with self._lock:
            if not self._buf:
                return
            data = bytes(self._buf)
            self._buf.clear()
        self._session.send_control(data)

    def release_all(self) -> None:
        with self._lock:
            if self._active:
                for f, (ix, iy) in sorted(self._active.items()):
                    self._append_event(ACTION_UP, f, ix, iy)
                self._active.clear()
            data = bytes(self._buf)
            self._buf.clear()
        if data:
            self._session.send_control(data)

    def tap(self, x: int, y: int, hold_s: float = 0.06) -> None:
        try:
            self.down(9, x, y)
            self.flush()
            time.sleep(max(0.01, float(hold_s)))
        finally:
            self.up(9)
            self.flush()

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_s: float = 0.35, steps: int = 16) -> None:
        n_steps = max(1, int(steps))
        step_s = max(0.008, float(duration_s) / n_steps)
        try:
            self.down(9, x1, y1)
            self.flush()
            for k in range(1, n_steps + 1):
                time.sleep(step_s)
                nx = round(x1 + (x2 - x1) * k / n_steps)
                ny = round(y1 + (y2 - y1) * k / n_steps)
                self.move(9, nx, ny)
                self.flush()
            time.sleep(0.05)
        finally:
            self.up(9)
            self.flush()

    def close(self) -> None:
        self.release_all()


@contextlib.contextmanager
def open_android_device(cfg: DeviceConfig) -> Iterator[tuple[AndroidScrcpyFrameSource, AndroidScrcpyTouch]]:
    """打开免 Root Android 真机高速投屏与 10 指触控会话，退出时彻底释放所有资源。"""
    session = AndroidScrcpySession(cfg)
    session.start()
    source = AndroidScrcpyFrameSource(session)
    touch = AndroidScrcpyTouch(session)
    try:
        adb.resolve_package(cfg)
        yield source, touch
    finally:
        try:
            touch.release_all()
        except Exception:
            pass
        session.close()
