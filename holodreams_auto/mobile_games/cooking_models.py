"""移动端拼配厨房（Collect Cooking）ONNX 权重按需下载、SHA-256 校验与模型目录管理（Python 3.10 兼容）。

安全约定：
1. 模型权重不进入 Git / APK / <1MB 热更包，默认缓存于手机端 ``<files_dir>/cooking_models/``；
2. 下载仅允许 HTTPS 与 GitHub Releases 官方白名单域名（``github.com`` / ``*.githubusercontent.com``），逐跳校验重定向；
3. 强制核对压缩包体积与 SHA-256，解压逐项校防路径穿越与符号链接，先写临时文件再 ``os.replace`` 原子落盘；
4. 同时支持标准 ``resnet101`` 与移动端轻快 ``resnet18``。
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from ..context import SetupError

logger = logging.getLogger(__name__)

MOBILE_COOKING_MANIFEST_PATH = Path(__file__).resolve().parent / "kitchen_bot" / "models-manifest.json"
COOKING_RELEASE_VERSION = "1.1.2"
COOKING_MODELS_URL = (
    "https://github.com/harrykuang-dev/"
    f"Hololive-Dreams-Collect-Cooking-Auto/releases/download/v{COOKING_RELEASE_VERSION}/models.zip"
)
COOKING_POINT_MODELS: tuple[str, ...] = ("resnet18", "resnet101")

_ALLOWED_DOWNLOAD_HOSTS: frozenset[str] = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "github-releases.githubusercontent.com",
    }
)
_CHUNK_SIZE = 1024 * 1024
_MAX_REDIRECTS = 5
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
)


class MobileCookingModelError(SetupError):
    """移动端拼配厨房 ONNX 模型下载、校验或加载失败。"""


@dataclass(frozen=True)
class MobileCookingModelStatus:
    """移动端本地拼配厨房 ONNX 模型状态快照。"""

    ready: bool
    model_dir: Path
    point_model: str
    present_files: tuple[str, ...] = field(default_factory=tuple)
    missing_files: tuple[str, ...] = field(default_factory=tuple)
    has_resnet101: bool = False
    has_resnet18: bool = False
    total_bytes: int = 0

    @property
    def total_mb(self) -> float:
        return round(self.total_bytes / (1024 * 1024), 1)

    def summary_text(self) -> str:
        if self.ready:
            avail = []
            if self.has_resnet18:
                avail.append("ResNet18")
            if self.has_resnet101:
                avail.append("ResNet101")
            models_desc = " / ".join(avail) or self.point_model
            return f"已就绪（{models_desc}，{self.total_mb:.1f} MB）"
        return f"未下载或缺少 {len(self.missing_files)} 个权重文件（需按需下载约 237 MB）"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "model_dir": str(self.model_dir),
            "point_model": self.point_model,
            "present_files": list(self.present_files),
            "missing_files": list(self.missing_files),
            "has_resnet101": self.has_resnet101,
            "has_resnet18": self.has_resnet18,
            "total_mb": self.total_mb,
            "summary": self.summary_text(),
        }


def resolve_mobile_cooking_models_dir(model_dir: str | Path | None = None) -> Path:
    if model_dir:
        return Path(model_dir).expanduser().resolve()
    env = os.environ.get("COOKING_MODEL_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    files_env = os.environ.get("HOLOAA_FILES_DIR", "").strip()
    if files_env:
        return (Path(files_env).expanduser().resolve() / "cooking_models").resolve()
    return (Path("data") / "cooking_models").resolve()


def point_model_filename(point_model: str = "resnet18") -> str:
    key = (point_model or "resnet18").strip().lower()
    if key == "resnet18":
        return "point-classifier-resnet18.onnx"
    if key == "resnet101":
        return "point-classifier-resnet101.onnx"
    raise MobileCookingModelError(f"不支持的拼配厨房点位模型：{point_model!r}（可选 resnet18 / resnet101）")


def _validate_host_allowed(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise MobileCookingModelError(f"仅允许通过 HTTPS 下载模型权重，已拒绝协议：{parsed.scheme!r}")
    host = (parsed.hostname or "").lower()
    if not host:
        raise MobileCookingModelError("模型下载地址缺少合法主机名")
    if host in _ALLOWED_DOWNLOAD_HOSTS or host.endswith(".githubusercontent.com"):
        return url
    raise MobileCookingModelError(f"模型下载地址不在官方白名单内，已拦截：{host}")


def _validate_fingerprint(entry: Any, label: str) -> None:
    if not isinstance(entry, dict):
        raise MobileCookingModelError(f"模型清单项格式无效：{label}")
    size = entry.get("bytes")
    digest = entry.get("sha256")
    if type(size) is not int or size <= 0:
        raise MobileCookingModelError(f"模型清单体积字段无效：{label}")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise MobileCookingModelError(f"模型清单 SHA-256 字段无效：{label}")


def _safe_manifest_entry_name(name: Any) -> str:
    if not isinstance(name, str) or not name:
        raise MobileCookingModelError("模型清单包含空路径")
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or "\\" in name
        or any(ch in '<>:"|?*' or ord(ch) < 32 for ch in name)
        or path.as_posix() != name
        or any(part in {".", ".."} or part.endswith((".", " ")) for part in path.parts)
        or len(path.parts) != 3
        or path.parts[:2] != ("models", "inference")
        or path.suffix not in {".onnx", ".json"}
    ):
        raise MobileCookingModelError(f"模型清单路径不安全：{name!r}")
    if any(part.split(".")[0].upper() in _WINDOWS_RESERVED_NAMES for part in path.parts):
        raise MobileCookingModelError(f"模型清单包含保留文件名：{name!r}")
    return name


def load_mobile_cooking_manifest(manifest_path: Path | None = None) -> dict[str, Any]:
    path = manifest_path or MOBILE_COOKING_MANIFEST_PATH
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MobileCookingModelError(f"无法读取拼配厨房模型清单：{path}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict) or not manifest["files"]:
        raise MobileCookingModelError(f"拼配厨房模型清单缺少 files 字段：{path}")
    _validate_fingerprint(
        {"bytes": manifest.get("archive_bytes"), "sha256": manifest.get("archive_sha256")},
        "models.zip",
    )
    seen: set[str] = set()
    for name, expected in manifest["files"].items():
        _safe_manifest_entry_name(name)
        cf = name.casefold()
        if cf in seen:
            raise MobileCookingModelError(f"模型清单存在大小写冲突路径：{name}")
        seen.add(cf)
        _validate_fingerprint(expected, name)
    for name in manifest.get("archive_only", []) or []:
        _safe_manifest_entry_name(name)
        cf = name.casefold()
        if cf in seen:
            raise MobileCookingModelError(f"模型清单存在大小写冲突路径：{name}")
        seen.add(cf)
    return manifest


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(_CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _safe_dest_path(model_dir: Path, filename: str) -> Path:
    root = model_dir.resolve()
    if "/" in filename or "\\" in filename or filename in {".", ".."}:
        raise MobileCookingModelError(f"非法模型文件名：{filename!r}")
    target = (root / filename).resolve()
    if not target.is_relative_to(root):
        raise MobileCookingModelError(f"模型目标路径越界：{filename!r}")
    cur = target
    while cur != root:
        if cur.is_symlink():
            raise MobileCookingModelError(f"拒绝写入符号链接路径：{cur}")
        cur = cur.parent
    return target


def _verify_sidecar_pair(model_dir: Path, stem: str, *, verify_hash: bool = False) -> bool:
    onnx_p = _safe_dest_path(model_dir, f"{stem}.onnx")
    json_p = _safe_dest_path(model_dir, f"{stem}.json")
    if not onnx_p.is_file() or not json_p.is_file():
        return False
    if not verify_hash:
        return onnx_p.stat().st_size > 0 and json_p.stat().st_size > 0
    try:
        meta = json.loads(json_p.read_text(encoding="utf-8"))
        expected = meta.get("onnx_sha256")
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            return False
        return _sha256_file(onnx_p) == expected
    except (OSError, json.JSONDecodeError):
        return False


def check_mobile_cooking_models(
    model_dir: str | Path | None = None,
    *,
    point_model: str = "resnet18",
    verify_hash: bool = False,
    manifest_path: Path | None = None,
) -> MobileCookingModelStatus:
    """检查手机端拼配厨房 ONNX 模型是否完整就绪。"""
    dest = resolve_mobile_cooking_models_dir(model_dir)
    manifest = load_mobile_cooking_manifest(manifest_path)
    pm_key = (point_model or "resnet18").strip().lower()
    if pm_key not in COOKING_POINT_MODELS:
        pm_key = "resnet18"

    present: list[str] = []
    missing: list[str] = []
    total_bytes = 0

    for entry_name, expected in manifest["files"].items():
        fname = PurePosixPath(entry_name).name
        target = _safe_dest_path(dest, fname)
        ok = False
        if target.is_file() and target.stat().st_size == expected["bytes"]:
            ok = (not verify_hash) or (_sha256_file(target) == expected["sha256"])
        if ok:
            present.append(fname)
            total_bytes += target.stat().st_size
        else:
            missing.append(fname)

    has_101 = _verify_sidecar_pair(dest, "point-classifier-resnet101", verify_hash=verify_hash)
    has_18 = _verify_sidecar_pair(dest, "point-classifier-resnet18", verify_hash=verify_hash)
    if has_18:
        for fname in ("point-classifier-resnet18.onnx", "point-classifier-resnet18.json"):
            p = _safe_dest_path(dest, fname)
            if p.is_file():
                present.append(fname)
                total_bytes += p.stat().st_size

    if pm_key == "resnet18":
        required_missing = [f for f in missing if not f.startswith("point-classifier-resnet101.")]
        if not has_18:
            required_missing.extend(["point-classifier-resnet18.onnx", "point-classifier-resnet18.json"])
        ready = len(required_missing) == 0
        missing = required_missing
    else:
        ready = len(missing) == 0 and has_101

    return MobileCookingModelStatus(
        ready=ready,
        model_dir=dest,
        point_model=pm_key,
        present_files=tuple(sorted(set(present))),
        missing_files=tuple(sorted(set(missing))),
        has_resnet101=has_101,
        has_resnet18=has_18,
        total_bytes=total_bytes,
    )


class _StrictHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, max_redirects: int = _MAX_REDIRECTS) -> None:
        super().__init__()
        self._max_redirects = max_redirects
        self._hops = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self._hops += 1
        if self._hops > self._max_redirects:
            raise MobileCookingModelError(f"模型下载重定向次数过多（>{self._max_redirects}）")
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        _validate_host_allowed(resolved)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _atomic_write_from_stream(
    src,
    dest: Path,
    *,
    max_bytes: int,
    expected_bytes: int | None = None,
    expected_sha256: str | None = None,
    label: str = "",
    stop: threading.Event | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".cooking_tmp_", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    digest = hashlib.sha256()
    copied = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while True:
                if stop is not None and stop.is_set():
                    raise InterruptedError("已中止拼配厨房模型下载")
                chunk = src.read(_CHUNK_SIZE)
                if not chunk:
                    break
                copied += len(chunk)
                if copied > max_bytes:
                    raise MobileCookingModelError(f"文件体积超出安全上限（{label or dest.name}：{copied} > {max_bytes}）")
                digest.update(chunk)
                out.write(chunk)
                if progress_cb is not None:
                    progress_cb(copied, expected_bytes or max_bytes)
            out.flush()
            os.fsync(out.fileno())
        hex_digest = digest.hexdigest()
        if expected_bytes is not None and copied != expected_bytes:
            raise MobileCookingModelError(f"文件体积校验失败（{label or dest.name}：期望 {expected_bytes}，实际 {copied}）")
        if expected_sha256 is not None and hex_digest != expected_sha256:
            raise MobileCookingModelError(f"文件 SHA-256 校验失败（{label or dest.name}）")
        os.replace(str(tmp_path), str(dest))
        return copied, hex_digest
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _download_verified_archive(
    url: str,
    dest_zip: Path,
    manifest: dict[str, Any],
    *,
    stop: threading.Event | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    timeout_s: float = 90.0,
) -> None:
    _validate_host_allowed(url)
    expected_bytes = int(manifest["archive_bytes"])
    expected_sha256 = str(manifest["archive_sha256"])
    opener = urllib.request.build_opener(_StrictHttpsRedirectHandler())
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "HoloAA-Android/CollectCooking-ModelDownloader"},
    )
    last_log_mb = -20.0

    def _on_progress(done: int, total: int) -> None:
        nonlocal last_log_mb
        done_mb = done / (1024 * 1024)
        total_mb = max(0.1, total / (1024 * 1024))
        if done_mb - last_log_mb >= 20.0 or done >= total:
            last_log_mb = done_mb
            logger.info(
                "拼配厨房模型下载进度：%.1f / %.1f MB (%.0f%%)",
                done_mb,
                total_mb,
                min(100.0, done * 100.0 / max(1, total)),
            )
        if progress_cb is not None:
            progress_cb(done, total)

    try:
        with opener.open(req, timeout=timeout_s) as resp:
            final_url = resp.geturl()
            _validate_host_allowed(final_url)
            _atomic_write_from_stream(
                resp,
                dest_zip,
                max_bytes=expected_bytes,
                expected_bytes=expected_bytes,
                expected_sha256=expected_sha256,
                label="models.zip",
                stop=stop,
                progress_cb=_on_progress,
            )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise MobileCookingModelError(
            f"下载拼配厨房 ONNX 模型失败（请检查网络/代理是否可访问 GitHub Releases）：{exc}"
        ) from exc


def extract_verified_mobile_cooking_archive(
    archive_path: Path,
    model_dir: Path,
    manifest: dict[str, Any],
    *,
    stop: threading.Event | None = None,
) -> MobileCookingModelStatus:
    """校验并原子解压 ``models.zip`` 至 ``model_dir``（含 ResNet101 与可选 ResNet18）。"""
    expected_bytes = int(manifest["archive_bytes"])
    expected_sha256 = str(manifest["archive_sha256"])
    if not archive_path.is_file() or archive_path.stat().st_size != expected_bytes:
        raise MobileCookingModelError("模型压缩包不存在或大小不匹配")
    if _sha256_file(archive_path) != expected_sha256:
        raise MobileCookingModelError("模型压缩包 SHA-256 校验失败")

    model_dir.mkdir(parents=True, exist_ok=True)
    required_files: dict[str, dict[str, Any]] = dict(manifest["files"])
    optional_names: list[str] = list(manifest.get("archive_only", []) or [])

    with zipfile.ZipFile(archive_path, "r") as zf:
        infos = {info.filename: info for info in zf.infolist() if not info.is_dir()}
        for entry_name, expected in required_files.items():
            if stop is not None and stop.is_set():
                raise InterruptedError("已中止拼配厨房模型解压")
            if entry_name not in infos:
                raise MobileCookingModelError(f"模型压缩包缺少必选文件：{entry_name}")
            info = infos[entry_name]
            fname = PurePosixPath(entry_name).name
            dest = _safe_dest_path(model_dir, fname)
            with zf.open(info, "r") as stream:
                _atomic_write_from_stream(
                    stream,
                    dest,
                    max_bytes=int(expected["bytes"]),
                    expected_bytes=int(expected["bytes"]),
                    expected_sha256=str(expected["sha256"]),
                    label=fname,
                    stop=stop,
                )

        for entry_name in optional_names:
            if stop is not None and stop.is_set():
                raise InterruptedError("已中止拼配厨房模型解压")
            if entry_name not in infos:
                continue
            info = infos[entry_name]
            fname = PurePosixPath(entry_name).name
            dest = _safe_dest_path(model_dir, fname)
            with zf.open(info, "r") as stream:
                _atomic_write_from_stream(
                    stream,
                    dest,
                    max_bytes=max(1, int(info.file_size)),
                    expected_bytes=int(info.file_size),
                    label=fname,
                    stop=stop,
                )

    return check_mobile_cooking_models(model_dir, point_model="resnet18", verify_hash=True)


def download_mobile_cooking_models(
    model_dir: str | Path | None = None,
    *,
    point_model: str = "resnet18",
    force_redownload: bool = False,
    url: str = COOKING_MODELS_URL,
    stop: threading.Event | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> MobileCookingModelStatus:
    """下载/校验移动端拼配厨房 ONNX 模型至 ``<files_dir>/cooking_models/``。"""
    dest = resolve_mobile_cooking_models_dir(model_dir)
    manifest = load_mobile_cooking_manifest()
    if not force_redownload:
        status = check_mobile_cooking_models(dest, point_model=point_model, verify_hash=True)
        if status.ready:
            return status

    dest.mkdir(parents=True, exist_ok=True)
    logger.info(
        "开始从官方 GitHub Releases 下载拼配厨房 ONNX 权重（约 %.1f MB，SHA-256 锁定）→ %s",
        int(manifest["archive_bytes"]) / (1024 * 1024),
        dest,
    )
    tmp_zip = dest / ".models_download.zip"
    try:
        _download_verified_archive(url, tmp_zip, manifest, stop=stop, progress_cb=progress_cb)
        logger.info("模型压缩包 SHA-256 校验通过，正在解压并逐文件校验...")
        extract_verified_mobile_cooking_archive(tmp_zip, dest, manifest, stop=stop)
    finally:
        with contextlib.suppress(OSError):
            tmp_zip.unlink(missing_ok=True)

    final_status = check_mobile_cooking_models(dest, point_model=point_model, verify_hash=True)
    if not final_status.ready:
        raise MobileCookingModelError(f"模型解压后仍不完整：{', '.join(final_status.missing_files)}")
    logger.info("拼配厨房 ONNX 模型已准备就绪：%s", final_status.summary_text())
    return final_status


def ensure_mobile_cooking_models(
    model_dir: str | Path | None = None,
    *,
    point_model: str = "resnet18",
    download: bool = True,
    stop: threading.Event | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> MobileCookingModelStatus:
    dest = resolve_mobile_cooking_models_dir(model_dir)
    status = check_mobile_cooking_models(dest, point_model=point_model, verify_hash=True)
    if status.ready:
        return status
    if not download:
        raise MobileCookingModelError(
            f"未检测到完整的拼配厨房 ONNX 权重（目录：{dest}，缺失：{', '.join(status.missing_files)}）。"
            "请先在「拼配厨房」配置弹窗点击「下载/校验模型」。"
        )
    return download_mobile_cooking_models(dest, point_model=point_model, stop=stop, progress_cb=progress_cb)
