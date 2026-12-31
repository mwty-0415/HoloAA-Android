"""Self-contained ONNX Runtime inference backend for Collect Cooking (MIT, Python 3.10+ & Android ORT ready).

Supports:
1. Android native ``onnxruntime-android`` via ``AndroidLocalHost.ort_run_float32_model`` (zero desktop deps);
2. PC ``onnxruntime`` (DirectML / CUDA / CPU) as fallback when running outside Android APK.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .gpu_adapters import directml_adapter

MODEL_DIRECTORY = Path(__file__).resolve().parents[2] / "models" / "inference"
_CANCEL_CHECKER: Callable[[], bool] | None = None
_HASH_CHUNK_SIZE = 1024 * 1024


def set_cancel_checker(checker: Callable[[], bool] | None) -> None:
    global _CANCEL_CHECKER
    _CANCEL_CHECKER = checker


def check_cancelled() -> None:
    stop = os.environ.get("COOKING_STOP_FILE")
    if stop and Path(stop).exists():
        raise InterruptedError("Model loading canceled")
    if _CANCEL_CHECKER is not None and _CANCEL_CHECKER():
        raise InterruptedError("Model loading canceled")


def resolve_model_directory() -> Path:
    env_dir = os.environ.get("COOKING_MODEL_DIR", "").strip()
    if env_dir:
        return Path(env_dir).resolve()
    return MODEL_DIRECTORY


def model_path(name: str | Path) -> Path:
    p = Path(name)
    if p.is_file() and p.suffix == ".onnx":
        return p.resolve()
    base = resolve_model_directory()
    stem = p.stem if p.suffix == ".onnx" else p.name
    return (base / f"{stem}.onnx").resolve()


def _sha256_file_py310(path: Path) -> str:
    """Python 3.10 compatible SHA-256 file digest (avoids Python 3.11+ hashlib.file_digest)."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(_HASH_CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _get_android_ort_host() -> Any | None:
    try:
        from ...device.android_local import get_android_local_host

        host = get_android_local_host()
        if host is not None and callable(getattr(host, "ort_run_float32_model", None)):
            return host
    except Exception:
        return None
    return None


def release_android_cooking_models() -> int:
    """Release cached native Android ONNX Runtime sessions for Collect Cooking if present."""
    try:
        from ...device.android_local import get_android_local_host

        host = get_android_local_host()
        fn = getattr(host, "ort_release_cooking_models", None) if host is not None else None
        if callable(fn):
            res = fn()
            return int(res or 0)
    except Exception:
        pass
    return 0


def _to_raw_bytes(buf: Any) -> bytes:
    if isinstance(buf, bytes):
        return buf
    if isinstance(buf, (bytearray, memoryview)):
        return bytes(buf)
    if isinstance(buf, np.ndarray):
        if buf.dtype == np.int8:
            return buf.view(np.uint8).tobytes()
        return buf.tobytes()
    try:
        return bytes(memoryview(buf))
    except TypeError:
        try:
            return np.asarray(buf, dtype=np.int8).view(np.uint8).tobytes()
        except TypeError:
            return np.fromiter(buf, dtype=np.int8).view(np.uint8).tobytes()


_DTYPE_MAP: dict[str, Any] = {
    "float32": np.dtype("<f4"),
    "float": np.dtype("<f4"),
    "int64": np.dtype("<i8"),
    "int32": np.dtype("<i4"),
    "uint8": np.dtype("u1"),
    "int8": np.dtype("i1"),
}


def _decode_android_ort_output(item: Any) -> np.ndarray:
    seq = item if isinstance(item, tuple) else tuple(item)
    if len(seq) == 3:
        raw_shape, raw_bytes, dtype_name = seq
        dt = _DTYPE_MAP.get(str(dtype_name or "float32").strip().lower(), np.dtype("<f4"))
    elif len(seq) == 2:
        raw_shape, raw_bytes = seq
        dt = np.dtype("<f4")
    else:
        raise RuntimeError(f"Android ORT output entry invalid length: {len(seq)}")
    shape = tuple(int(d) for d in raw_shape)
    payload = _to_raw_bytes(raw_bytes)
    arr = np.frombuffer(payload, dtype=dt)
    return arr.reshape(shape).copy()


class InferenceRuntime:
    def __init__(self, backend: str | None = None):
        self.sessions: list[ModelSession] = []
        self.lock = threading.RLock()
        self.backend = "cpu"
        self.reason: str | None = None
        self.dml_device: dict[str, Any] | None = None
        self.failures: list[str] = []
        requested = (backend or os.environ.get("COOKING_INFERENCE_BACKEND", "auto")).strip().lower()
        if requested not in ("auto", "cpu", "directml", "cuda", "android_ort"):
            raise ValueError(f"Invalid inference backend: {requested!r}")
        self.requested = requested
        if _get_android_ort_host() is not None and requested in ("auto", "cpu", "android_ort"):
            self.backend = "android_ort"
            return
        if requested == "auto":
            if not self._try_directml():
                self._try_cuda()
        elif requested == "directml":
            self._try_directml()
        elif requested == "cuda":
            self._try_cuda()

    def _try_directml(self) -> bool:
        try:
            import onnxruntime as ort

            if "DmlExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("DirectML execution provider unavailable")
            self.dml_device = directml_adapter()
            self.backend = "directml"
            return True
        except Exception as error:
            self.dml_device = None
            self.failures.append(f"{type(error).__name__}: {error}")
            self.reason = "; ".join(self.failures)
            self.backend = "cpu"
            return False

    def _try_cuda(self) -> bool:
        try:
            import onnxruntime as ort

            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CUDA execution provider unavailable")
            self.backend = "cuda"
            return True
        except Exception as error:
            self.failures.append(f"{type(error).__name__}: {error}")
            self.reason = "; ".join(self.failures)
            self.backend = "cpu"
            return False

    @property
    def info(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "requested_backend": self.requested,
            "precision": "fp32",
            "gpu": self.dml_device if self.backend == "directml" else None,
            "fallback_reason": self.reason,
        }

    def fallback(self, error: Exception) -> None:
        with self.lock:
            self.backend = "android_ort" if _get_android_ort_host() is not None else "cpu"
            self.dml_device = None
            self.failures.append(f"{type(error).__name__}: {error}")
            self.reason = "; ".join(self.failures)
            for session in self.sessions:
                session.dml = None
                session.cuda = None


def _cpu_threads() -> int:
    raw = os.environ.get("COOKING_CPU_THREADS", "").strip()
    if raw:
        try:
            return max(1, min(16, int(raw)))
        except ValueError:
            pass
    return max(2, min(4, (os.cpu_count() or 4) // 2))


class ModelSession:
    def __init__(self, name: str | Path, runtime: InferenceRuntime | None = None):
        self.path = model_path(name)
        self.runtime = runtime or InferenceRuntime()
        sidecar = self.path.with_suffix(".json")
        if not self.path.is_file() or not sidecar.is_file():
            raise FileNotFoundError(f"Missing cooking model or metadata: {self.path}")
        self.metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        digest = _sha256_file_py310(self.path)
        if digest != self.metadata.get("onnx_sha256"):
            raise ValueError(f"Model SHA-256 mismatch: {self.path.name}")
        self.cpu: Any = None
        self.dml: dict[tuple[int, ...], Any] | None = None
        self.cuda: Any = None
        self.lock = threading.RLock()
        self.precision = "fp32"
        self.runtime.sessions.append(self)
        check_cancelled()

    @property
    def device(self) -> str:
        return self.runtime.backend

    def _android_ort(self, host: Any, array: np.ndarray, outputs: tuple[str, ...] = ("probabilities",)) -> Any:
        contig = np.ascontiguousarray(array, dtype=np.dtype("<f4"))
        shape = [int(d) for d in contig.shape]
        raw_out = host.ort_run_float32_model(
            str(self.path),
            "pixels",
            shape,
            contig.tobytes(),
            list(outputs),
        )
        seq = raw_out if isinstance(raw_out, tuple) else tuple(raw_out)
        if len(seq) != len(outputs):
            raise RuntimeError(f"Android ORT output count mismatch: expected {len(outputs)}, got {len(seq)}")
        decoded = [_decode_android_ort_output(item) for item in seq]
        return decoded[0] if len(outputs) == 1 else dict(zip(outputs, decoded))

    def _cpu(self, array: np.ndarray, outputs: tuple[str, ...] = ("probabilities",)) -> Any:
        if self.cpu is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = _cpu_threads()
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.cpu = ort.InferenceSession(
                str(self.path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        result = self.cpu.run(list(outputs), {"pixels": array})
        return result[0] if len(outputs) == 1 else dict(zip(outputs, result))

    def _cuda(self, array: np.ndarray, outputs: tuple[str, ...] = ("probabilities",)) -> Any:
        if self.cuda is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.cuda = ort.InferenceSession(
                str(self.path),
                sess_options=options,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            if "CUDAExecutionProvider" not in self.cuda.get_providers():
                raise RuntimeError("CUDA session silently selected CPU")
        result = self.cuda.run(list(outputs), {"pixels": array})
        return result[0] if len(outputs) == 1 else dict(zip(outputs, result))

    def _directml(self, array: np.ndarray, outputs: tuple[str, ...] = ("probabilities",)) -> Any:
        count = len(array)
        if self.metadata.get("kind") == "classifier" and count < 32:
            array = np.pad(array, ((0, 32 - count), (0, 0), (0, 0), (0, 0)))
        key = tuple(array.shape)
        if self.dml is None:
            self.dml = {}
        if key not in self.dml:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            overrides = (
                {"batch": 32}
                if self.metadata.get("kind") == "classifier"
                else {"height": int(array.shape[2]), "width": int(array.shape[3])}
            )
            for dim_name, dim_val in overrides.items():
                options.add_free_dimension_override_by_name(dim_name, dim_val)
            dev_id = int((self.runtime.dml_device or {}).get("device", 0))
            sess = ort.InferenceSession(
                str(self.path),
                sess_options=options,
                providers=[("DmlExecutionProvider", {"device_id": dev_id}), "CPUExecutionProvider"],
            )
            if "DmlExecutionProvider" not in sess.get_providers():
                raise RuntimeError("DirectML session silently selected CPU")
            self.dml[key] = sess
        result = [value[:count] for value in self.dml[key].run(list(outputs), {"pixels": array})]
        return result[0] if len(outputs) == 1 else dict(zip(outputs, result))

    def infer(self, array: np.ndarray, outputs: tuple[str, ...] = ("probabilities",)) -> Any:
        array = np.ascontiguousarray(array, dtype=np.float32)
        with self.lock:
            pieces = []
            size = 32 if self.metadata.get("kind") == "classifier" else 1
            android_host = _get_android_ort_host()
            for start in range(0, len(array), size):
                batch = array[start : start + size]
                use_cpu = True
                result: Any = None
                if android_host is not None:
                    result = self._android_ort(android_host, batch, outputs)
                    arrays = result.values() if isinstance(result, dict) else (result,)
                    if not all(np.isfinite(value).all() for value in arrays):
                        raise RuntimeError("Non-finite Android ORT output")
                    use_cpu = False
                elif self.runtime.backend == "directml":
                    try:
                        result = self._directml(batch, outputs)
                        arrays = result.values() if isinstance(result, dict) else (result,)
                        if not all(np.isfinite(value).all() for value in arrays):
                            raise RuntimeError("Non-finite DirectML output")
                        use_cpu = False
                    except Exception as error:
                        self.runtime.fallback(error)
                elif self.runtime.backend == "cuda":
                    try:
                        result = self._cuda(batch, outputs)
                        arrays = result.values() if isinstance(result, dict) else (result,)
                        if not all(np.isfinite(value).all() for value in arrays):
                            raise RuntimeError("Non-finite CUDA output")
                        use_cpu = False
                    except Exception as error:
                        self.runtime.fallback(error)
                if use_cpu:
                    result = self._cpu(batch, outputs)
                    arrays = result.values() if isinstance(result, dict) else (result,)
                    if not all(np.isfinite(value).all() for value in arrays):
                        raise RuntimeError("Non-finite CPU output")
                pieces.append(result)
            if len(pieces) == 1:
                return pieces[0]
            if isinstance(pieces[0], dict):
                return {name: np.concatenate([piece[name] for piece in pieces], axis=0) for name in outputs}
            return np.concatenate(pieces, axis=0)
