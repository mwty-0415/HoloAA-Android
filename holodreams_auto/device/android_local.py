"""独立 Android APK（Kotlin / Chaquopy）↔ Python 本机零 PC 桥接层。

面向 ``device.backend == "android_local"`` 场景：
- 由 Kotlin 宿主在启动时通过 :func:`register_android_local_host` 注入屏幕抓取、触控批发射、
  原生 PP-OCR（onnxruntime-android）与 App 生命周期回调；
- Python 核心层通过标准 :class:`FrameSource`、:class:`TouchBackend`、:class:`OcrEngine` 协议
  透明运行打歌、日常、面板优化器等全部业务模块，零 PC 桌面/ADB 依赖。
"""

from __future__ import annotations

import contextlib
import inspect
import json
import logging
import struct
import threading
import time
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from ..nav.lang import localize
from ..result_reader import OcrItem

if TYPE_CHECKING:
    from ..config import Config, DeviceConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 紧凑二进制批触控协议（每条固定 6 字节小端：<BBhh -> op, finger, x, y）
# ---------------------------------------------------------------------------
ANDROID_TOUCH_OP_DOWN = 0
ANDROID_TOUCH_OP_MOVE = 1
ANDROID_TOUCH_OP_UP = 2
_TOUCH_EVENT_STRUCT = struct.Struct("<BBhh")
_MAX_INT16 = 32767
_MAX_FINGERS = 10


def encode_touch_batch(events: list[tuple[int, int, int, int]]) -> bytes:
    """将 ``[(op, finger, x, y), ...]`` 打包为紧凑 6 字节/条小端二进制载荷。"""
    if not events:
        return b""
    buf = bytearray(len(events) * _TOUCH_EVENT_STRUCT.size)
    offset = 0
    for op, finger, x, y in events:
        _TOUCH_EVENT_STRUCT.pack_into(buf, offset, int(op), int(finger), int(x), int(y))
        offset += _TOUCH_EVENT_STRUCT.size
    return bytes(buf)


def decode_touch_batch(payload: bytes | bytearray | memoryview) -> list[tuple[int, int, int, int]]:
    """解包紧凑 6 字节/条小端触控批次载荷，返回 ``[(op, finger, x, y), ...]``。"""
    mv = memoryview(payload)
    nbytes = mv.nbytes
    if nbytes % _TOUCH_EVENT_STRUCT.size != 0:
        raise ValueError(f"触控批次字节长度必须为 {_TOUCH_EVENT_STRUCT.size} 的整数倍，实际={nbytes}")
    out: list[tuple[int, int, int, int]] = []
    for offset in range(0, nbytes, _TOUCH_EVENT_STRUCT.size):
        op, finger, x, y = _TOUCH_EVENT_STRUCT.unpack_from(mv, offset)
        out.append((int(op), int(finger), int(x), int(y)))
    return out


# ---------------------------------------------------------------------------
# 进程级宿主注册表（线程安全 RLock）
# ---------------------------------------------------------------------------
_HOST_LOCK = threading.RLock()
_LOCAL_HOST: Any | None = None


def register_android_local_host(host: Any) -> None:
    """注册 Kotlin / Chaquopy 本机宿主对象（线程安全）。"""
    if host is None:
        raise ValueError("host 不能为空；如需注销请调用 unregister_android_local_host()")
    global _LOCAL_HOST
    with _HOST_LOCK:
        _LOCAL_HOST = host


def unregister_android_local_host() -> None:
    """注销当前已注册的 Android 本机宿主对象。"""
    global _LOCAL_HOST
    with _HOST_LOCK:
        _LOCAL_HOST = None


def get_android_local_host() -> Any | None:
    """获取当前已注册的 Android 本机宿主对象，未注册时返回 ``None``。"""
    with _HOST_LOCK:
        return _LOCAL_HOST


# ---------------------------------------------------------------------------
# 截图源：AndroidLocalSource（实现 FrameSource 协议）
# ---------------------------------------------------------------------------
class AndroidLocalSource:
    """从 Kotlin 宿主（MediaProjection / ImageReader）读取屏幕帧的 :class:`FrameSource`。"""

    def __init__(self, host: Any) -> None:
        if host is None:
            raise ValueError("host 不能为空")
        self._host = host

    @property
    def size(self) -> tuple[int, int]:
        fn = getattr(self._host, "get_frame_size", None)
        if not callable(fn):
            raise RuntimeError("Android 本机宿主缺少 get_frame_size() 方法")
        raw = fn()
        if not isinstance(raw, (tuple, list)) or len(raw) != 2:
            raise RuntimeError(f"Android 本机宿主 get_frame_size() 返回格式非法：{raw!r}")
        w, h = int(raw[0]), int(raw[1])
        if w <= 0 or h <= 0:
            raise RuntimeError(f"Android 本机宿主画面尺寸非法：{w}x{h}")
        return w, h

    @staticmethod
    def _decode_frame_tuple(raw: Any, *, source_name: str = "grab_frame") -> tuple[np.ndarray, float]:
        if not isinstance(raw, (tuple, list)):
            raise RuntimeError(f"Android 本机宿主 {source_name}() 返回非元组：{type(raw).__name__}")

        if len(raw) == 5:
            buf, w_raw, h_raw, fmt_raw, ts_raw = raw
            w, h = int(w_raw), int(h_raw)
            if w <= 0 or h <= 0:
                raise RuntimeError(f"抓取帧尺寸非法：{w}x{h}")
            fmt = str(fmt_raw or "").strip().upper()
            if fmt == "RGBA":
                ch = 4
            elif fmt in ("RGB", "BGR"):
                ch = 3
            else:
                raise RuntimeError(f"不支持的帧像素格式：{fmt_raw!r}（仅支持 RGBA / RGB / BGR）")

            expected = h * w * ch
            if buf is None:
                raise RuntimeError("抓取帧缓冲区为空")

            if isinstance(buf, np.ndarray):
                if buf.dtype != np.uint8:
                    raise RuntimeError(f"抓取帧 ndarray dtype 必须为 uint8，实际={buf.dtype}")
                if buf.ndim == 3:
                    if buf.shape != (h, w, ch):
                        raise RuntimeError(f"抓取帧形状不匹配：期望 {(h, w, ch)}，实际 {buf.shape}")
                    arr = buf
                elif buf.ndim == 1:
                    if buf.size != expected:
                        raise RuntimeError(f"抓取帧字节数不匹配：期望 {expected}，实际 {buf.size}")
                    arr = buf.reshape((h, w, ch))
                else:
                    raise RuntimeError(f"抓取帧维度非法：ndim={buf.ndim}")
            else:
                try:
                    raw_u8 = np.frombuffer(buf, dtype=np.uint8)
                except (TypeError, ValueError) as exc:
                    raise RuntimeError(f"抓取帧缓冲区无法解析为 uint8 字节流：{exc}") from exc
                if raw_u8.size != expected:
                    raise RuntimeError(f"抓取帧字节数不匹配：期望 {expected}，实际 {raw_u8.size}")
                arr = raw_u8.reshape((h, w, ch))

            if fmt == "RGBA":
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            elif fmt == "RGB":
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            else:
                bgr = np.ascontiguousarray(arr.copy())

            ts = float(ts_raw)
            if ts <= 0.0:
                ts = time.perf_counter()
            return np.ascontiguousarray(bgr, dtype=np.uint8), ts

        if len(raw) == 2:
            img_raw, ts_raw = raw
            if not isinstance(img_raw, np.ndarray):
                raise RuntimeError(f"二元组帧首项必须为 np.ndarray，实际={type(img_raw).__name__}")
            if (
                img_raw.ndim != 3
                or img_raw.shape[0] <= 0
                or img_raw.shape[1] <= 0
                or img_raw.shape[2] != 3
                or img_raw.dtype != np.uint8
            ):
                raise RuntimeError(
                    f"二元组帧格式非法：shape={getattr(img_raw, 'shape', None)}, dtype={getattr(img_raw, 'dtype', None)}"
                )
            ts = float(ts_raw)
            if ts <= 0.0:
                ts = time.perf_counter()
            return np.ascontiguousarray(img_raw, dtype=np.uint8), ts

        raise RuntimeError(f"Android 本机宿主 {source_name}() 仅支持 2 元组或 5 元组，实际长度={len(raw)}")

    def grab(self) -> tuple[np.ndarray, float]:
        fn = getattr(self._host, "grab_frame", None)
        if not callable(fn):
            raise RuntimeError("Android 本机宿主缺少 grab_frame() 方法")
        return self._decode_frame_tuple(fn(), source_name="grab_frame")

    def grab_region(self, y0: int, y1: int) -> tuple[np.ndarray, float]:
        fn = getattr(self._host, "grab_region", None)
        if callable(fn):
            return self._decode_frame_tuple(fn(int(y0), int(y1)), source_name="grab_region")
        frame, ts = self.grab()
        h = frame.shape[0]
        y0c = max(0, min(h - 1, int(y0)))
        y1c = max(y0c + 1, min(h, int(y1)))
        return np.ascontiguousarray(frame[y0c:y1c]), ts

    def grab_rect(self, x: int, y: int, w: int, h: int) -> tuple[np.ndarray, float]:
        fn = getattr(self._host, "grab_rect", None)
        if callable(fn):
            return self._decode_frame_tuple(fn(int(x), int(y), int(w), int(h)), source_name="grab_rect")
        frame, ts = self.grab()
        fh, fw = frame.shape[:2]
        x0 = max(0, min(fw - 1, int(x)))
        y0 = max(0, min(fh - 1, int(y)))
        x1 = max(x0 + 1, min(fw, x0 + max(1, int(w))))
        y1 = max(y0 + 1, min(fh, y0 + max(1, int(h))))
        return np.ascontiguousarray(frame[y0:y1, x0:x1]), ts


# ---------------------------------------------------------------------------
# 触控后端：AndroidLocalTouch（实现 TouchBackend 协议，真 10 指批发射）
# ---------------------------------------------------------------------------
class AndroidLocalTouch:
    """面向 Android 本机宿主（Accessibility / Shizuku / InputManager）的真 10 指低 JNI 批发射触控后端。"""

    is_keyboard_lanes: bool = False

    def __init__(self, host: Any, size: tuple[int, int] | None = None) -> None:
        if host is None:
            raise ValueError("host 不能为空")
        self._host = host
        self._lock = threading.RLock()
        self._active: dict[int, tuple[int, int]] = {}
        self._pending: list[tuple[int, int, int, int]] = []
        self._cached_size: tuple[int, int] | None = None
        if size is not None:
            w, h = int(size[0]), int(size[1])
            if w <= 0 or h <= 0:
                raise ValueError(f"触控画面尺寸非法：{w}x{h}")
            self._cached_size = (w, h)

    def _screen_size(self) -> tuple[int, int]:
        fn = getattr(self._host, "get_frame_size", None)
        if callable(fn):
            try:
                raw = fn()
                if isinstance(raw, (tuple, list)) and len(raw) == 2:
                    w, h = int(raw[0]), int(raw[1])
                    if w > 0 and h > 0:
                        self._cached_size = (w, h)
                        return w, h
            except Exception:
                if self._cached_size is not None:
                    return self._cached_size
                raise
        if self._cached_size is not None:
            return self._cached_size
        raise RuntimeError("Android 本机宿主无法获取触控画面尺寸")

    @staticmethod
    def _validate_finger(finger: int) -> int:
        f = int(finger)
        if not (0 <= f < _MAX_FINGERS):
            raise ValueError(f"触控手指编号越界：{f}（合法范围 0..{_MAX_FINGERS - 1}）")
        return f

    def _clamp_xy(self, x: int, y: int) -> tuple[int, int]:
        w, h = self._screen_size()
        max_x = min(w - 1, _MAX_INT16)
        max_y = min(h - 1, _MAX_INT16)
        cx = max(0, min(max_x, int(round(x))))
        cy = max(0, min(max_y, int(round(y))))
        return cx, cy

    def _dispatch_batch(self, batch: list[tuple[int, int, int, int]]) -> None:
        if not batch:
            return
        batch_fn = getattr(self._host, "touch_flush_batch", None)
        if callable(batch_fn):
            payload = encode_touch_batch(batch)
            batch_fn(payload)
            return

        down_fn = getattr(self._host, "touch_down", None)
        move_fn = getattr(self._host, "touch_move", None)
        up_fn = getattr(self._host, "touch_up", None)
        flush_fn = getattr(self._host, "touch_flush", None)
        for op, f, x, y in batch:
            if op == ANDROID_TOUCH_OP_DOWN:
                if callable(down_fn):
                    down_fn(f, x, y)
            elif op == ANDROID_TOUCH_OP_MOVE:
                if callable(move_fn):
                    move_fn(f, x, y)
            elif op == ANDROID_TOUCH_OP_UP:
                if callable(up_fn):
                    up_fn(f)
        if callable(flush_fn):
            flush_fn()

    def down(self, finger: int, x: int, y: int) -> None:
        f = self._validate_finger(finger)
        with self._lock:
            cx, cy = self._clamp_xy(x, y)
            prev = self._active.get(f)
            if prev is not None:
                self._pending.append((ANDROID_TOUCH_OP_UP, f, prev[0], prev[1]))
            self._active[f] = (cx, cy)
            self._pending.append((ANDROID_TOUCH_OP_DOWN, f, cx, cy))

    def move(self, finger: int, x: int, y: int) -> None:
        f = self._validate_finger(finger)
        with self._lock:
            cx, cy = self._clamp_xy(x, y)
            self._active[f] = (cx, cy)
            self._pending.append((ANDROID_TOUCH_OP_MOVE, f, cx, cy))

    def up(self, finger: int) -> None:
        f = self._validate_finger(finger)
        with self._lock:
            pos = self._active.pop(f, None)
            if pos is None:
                return
            self._pending.append((ANDROID_TOUCH_OP_UP, f, pos[0], pos[1]))

    def flush(self) -> None:
        with self._lock:
            if not self._pending:
                return
            batch = list(self._pending)
            self._pending.clear()
            self._dispatch_batch(batch)

    def release_all(self) -> None:
        with self._lock:
            self._pending.clear()
            if not self._active:
                return
            up_batch = [(ANDROID_TOUCH_OP_UP, f, ox, oy) for f, (ox, oy) in sorted(self._active.items())]
            self._active.clear()
            try:
                self._dispatch_batch(up_batch)
            except Exception as exc:
                logger.debug("AndroidLocalTouch.release_all 发送抬手批次异常（已清空状态）：%s", exc)

    def tap(self, x: int, y: int, hold_s: float = 0.06) -> None:
        pressed = False
        try:
            self.down(9, x, y)
            pressed = True
            self.flush()
            if hold_s > 0.0:
                time.sleep(float(hold_s))
        finally:
            if pressed:
                self.up(9)
                self.flush()

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_s: float = 0.35, steps: int = 16) -> None:
        n_steps = max(1, int(steps))
        step_s = max(0.008, float(duration_s) / n_steps) if duration_s > 0.0 else 0.0
        pressed = False
        try:
            self.down(9, x1, y1)
            pressed = True
            self.flush()
            for k in range(1, n_steps + 1):
                if step_s > 0.0:
                    time.sleep(step_s)
                nx = round(x1 + (x2 - x1) * k / n_steps)
                ny = round(y1 + (y2 - y1) * k / n_steps)
                self.move(9, nx, ny)
                self.flush()
        finally:
            if pressed:
                self.up(9)
                self.flush()


# ---------------------------------------------------------------------------
# OCR 桥接：AndroidLocalOcr（实现 OcrEngine 协议 + rec-only 兼容钩子）
# ---------------------------------------------------------------------------
def _ensure_bgr_u8(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.ndim < 2 or image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("OCR 输入图像无效")
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        bgr = image
    return np.ascontiguousarray(bgr, dtype=np.uint8)


class _AndroidLocalRecOnlyShim:
    """兼容 ``board_optimizer._read_digits_from_crop()`` 的 ``ocr._rapid.text_recognizer`` 轻量钩子。"""

    def __init__(self, host: Any, rec_only_fn: Any = None) -> None:
        self._host = host
        self._rec_only_fn = rec_only_fn

    def text_recognizer(self, images: list[np.ndarray] | np.ndarray) -> tuple[list[tuple[str, float]], float]:
        img_list = [images] if isinstance(images, np.ndarray) else list(images)
        if callable(self._rec_only_fn):
            results: list[tuple[str, float]] = []
            for img in img_list:
                try:
                    bgr = _ensure_bgr_u8(img)
                    txt = self._rec_only_fn(bgr)
                    results.append((str(txt or "").strip(), 1.0))
                except Exception as exc:
                    logger.debug("AndroidLocalOcr ORT rec-only 单图识别异常：%s", exc)
            return results, 0.0
        rec_fn = getattr(self._host, "ocr_rec_only", None)
        if not callable(rec_fn):
            return [], 0.0
        results = []
        for img in img_list:
            try:
                bgr = _ensure_bgr_u8(img)
                h, w = bgr.shape[:2]
                txt = rec_fn(bgr.tobytes(), int(w), int(h))
                results.append((str(txt or "").strip(), 1.0))
            except Exception as exc:
                logger.debug("AndroidLocalOcr rec-only 单图识别异常：%s", exc)
        return results, 0.0

    def __call__(self, image: np.ndarray, **_kwargs: Any) -> tuple[list[tuple[str, float]], float]:
        return self.text_recognizer([image])


def _has_ort_ocr_callbacks(host: Any) -> bool:
    return (
        callable(getattr(host, "ort_run_det", None))
        and callable(getattr(host, "ort_run_rec_ctc", None))
        and callable(getattr(host, "ort_ocr_status", None))
    )


class AndroidLocalOcr:
    """通过 Kotlin 原生 onnxruntime-android PP-OCR 回调实现的 :class:`OcrEngine`。

    支持两种宿主契约：
    1. 高层回调 ``host.ocr_read(bgr_bytes, w, h, roi_px)``（向后兼容既有测试与宿主）；
    2. 原生 ORT 低层回调 ``ort_ocr_status / ort_run_det / ort_run_rec_ctc``（自动挂载 :class:`PpOcrOnnxEngine`）。
    """

    def __init__(
        self,
        host: Any,
        design: tuple[int, int] = (1280, 720),
        raw: bool = False,
    ) -> None:
        if host is None:
            raise ValueError("host 不能为空")
        self._host = host
        self.design = (int(design[0]), int(design[1]))
        self._text = (lambda t: t) if raw else localize
        self._ppocr: Any | None = None
        if callable(getattr(host, "ocr_read", None)):
            self._rapid = _AndroidLocalRecOnlyShim(host) if callable(getattr(host, "ocr_rec_only", None)) else None
        elif _has_ort_ocr_callbacks(host):
            from .ppocr_onnx import PpOcrOnnxEngine

            self._ppocr = PpOcrOnnxEngine(host)
            self._rapid = _AndroidLocalRecOnlyShim(host, rec_only_fn=self._ppocr.rec_only)
        else:
            self._rapid = _AndroidLocalRecOnlyShim(host) if callable(getattr(host, "ocr_rec_only", None)) else None

    def read(
        self,
        image: np.ndarray,
        roi: tuple[float, float, float, float] | None = None,
    ) -> list[OcrItem]:
        fn = getattr(self._host, "ocr_read", None)
        use_legacy = callable(fn)
        if not use_legacy and self._ppocr is None:
            if _has_ort_ocr_callbacks(self._host):
                from .ppocr_onnx import PpOcrOnnxEngine

                self._ppocr = PpOcrOnnxEngine(self._host)
                self._rapid = _AndroidLocalRecOnlyShim(self._host, rec_only_fn=self._ppocr.rec_only)
            else:
                raise RuntimeError("Android 本机宿主缺少 ocr_read() 或 ORT OCR 回调")
        bgr = _ensure_bgr_u8(image)
        h, w = bgr.shape[:2]
        sx = float(w) / float(self.design[0])
        sy = float(h) / float(self.design[1])

        roi_px: tuple[int, int, int, int] | None = None
        if roi is not None:
            rx, ry, rw, rh = roi
            ox = max(0, min(w - 1, round(float(rx) * sx)))
            oy = max(0, min(h - 1, round(float(ry) * sy)))
            x2 = max(ox + 1, min(w, round((float(rx) + float(rw)) * sx)))
            y2 = max(oy + 1, min(h, round((float(ry) + float(rh)) * sy)))
            roi_px = (ox, oy, x2 - ox, y2 - oy)

        if use_legacy:
            raw_res = fn(bgr.tobytes(), int(w), int(h), roi_px)
        else:
            raw_res = self._ppocr.read_boxes(bgr, roi_px=roi_px)
        if raw_res is None:
            return []
        if isinstance(raw_res, (str, bytes, bytearray)):
            raw_res = json.loads(raw_res)
        if not isinstance(raw_res, (list, tuple)):
            raise RuntimeError(f"Android 本机宿主 ocr_read() 返回格式非法：{type(raw_res).__name__}")

        items: list[OcrItem] = []
        for entry in raw_res:
            if isinstance(entry, dict):
                bx = float(entry["x"])
                by = float(entry["y"])
                bw = float(entry["w"])
                bh = float(entry["h"])
                raw_txt = str(entry.get("text", "") or "")
            elif isinstance(entry, (tuple, list)) and len(entry) >= 5:
                bx, by, bw, bh = float(entry[0]), float(entry[1]), float(entry[2]), float(entry[3])
                raw_txt = str(entry[4] or "")
            elif all(hasattr(entry, attr) for attr in ("x", "y", "w", "h", "text")):
                bx = float(entry.x)
                by = float(entry.y)
                bw = float(entry.w)
                bh = float(entry.h)
                raw_txt = str(entry.text or "")
            else:
                continue

            text = self._text(raw_txt.strip())
            if not text:
                continue
            items.append(
                OcrItem(
                    x=bx / sx,
                    y=by / sy,
                    w=max(1.0, bw / sx),
                    h=max(1.0, bh / sy),
                    text=text,
                )
            )
        return items

    def read_text(
        self,
        image: np.ndarray,
        roi: tuple[float, float, float, float] | None = None,
    ) -> str:
        items = self.read(image, roi=roi)
        items.sort(key=lambda it: it.x)
        return "".join(it.text for it in items)


# ---------------------------------------------------------------------------
# 上下文管理器与 App 生命周期辅助
# ---------------------------------------------------------------------------
def _require_host() -> Any:
    host = get_android_local_host()
    if host is None:
        raise RuntimeError("Android 本机宿主未注册，请先在独立 APK 启动阶段调用 register_android_local_host()")
    return host


@contextlib.contextmanager
def open_android_local_device(cfg: DeviceConfig) -> Iterator[tuple[AndroidLocalSource, AndroidLocalTouch]]:
    """打开 Android 本机 APK 宿主设备（截图源 + 10 指触控），退出时必释放全部手指。"""
    _ = cfg
    host = _require_host()
    source = AndroidLocalSource(host)
    size = source.size
    touch = AndroidLocalTouch(host, size=size)
    try:
        yield source, touch
    finally:
        touch.release_all()


def open_android_local_ocr(cfg: Config) -> AndroidLocalOcr:
    """打开 Android 本机宿主注入的原生 OCR 引擎（支持 ocr_read 或 ORT 低层回调）。"""
    _ = cfg
    host = _require_host()
    if not (callable(getattr(host, "ocr_read", None)) or _has_ort_ocr_callbacks(host)):
        raise RuntimeError("Android 本机宿主未提供 ocr_read() 或 ORT OCR 回调")
    return AndroidLocalOcr(host)


def _call_optional_lifecycle(fn: Any, package: str, *, default: bool) -> bool:
    if not callable(fn):
        return default
    try:
        sig = inspect.signature(fn)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if has_varargs or len(positional) >= 1:
            return bool(fn(package))
        return bool(fn())
    except (TypeError, ValueError):
        return bool(fn(package))


def android_local_app_running(cfg: DeviceConfig) -> bool:
    """检查目标游戏是否在 Android 本机运行（宿主未实现时保守返回 True）。"""
    host = get_android_local_host()
    if host is None:
        return False
    return _call_optional_lifecycle(getattr(host, "app_running", None), cfg.package, default=True)


def android_local_app_in_front(cfg: DeviceConfig) -> bool:
    """检查目标游戏是否处于 Android 前台（宿主未实现时保守返回 True）。"""
    host = get_android_local_host()
    if host is None:
        return False
    return _call_optional_lifecycle(getattr(host, "app_in_front", None), cfg.package, default=True)


def android_local_start_app(cfg: DeviceConfig) -> bool:
    """请求 Android 本机宿主启动目标游戏（宿主未实现时返回 False）。"""
    host = get_android_local_host()
    if host is None:
        return False
    return _call_optional_lifecycle(getattr(host, "start_app", None), cfg.package, default=False)


def android_local_stop_app(cfg: DeviceConfig) -> bool:
    """请求 Android 本机宿主停止目标游戏（宿主未实现时安全忽略并返回 False）。"""
    host = get_android_local_host()
    if host is None:
        return False
    return _call_optional_lifecycle(getattr(host, "stop_app", None), cfg.package, default=False)
