"""界面导航用的 OCR 模型下载与校验（PP-OCRv6 small + ko_kr 模型，来自 MaaCommonAssets）。"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from collections.abc import Callable
from pathlib import Path

COMMIT = "dabcd4681ac990dc4361de26416d986abd80e4aa"
MODEL_URL = f"https://github.com/MaaXYZ/MaaCommonAssets/raw/{COMMIT}/OCR/ppocr_v6/small"
KO_URL = f"https://github.com/MaaXYZ/MaaCommonAssets/raw/{COMMIT}/OCR/ppocr_v3/ko_kr"
DET_SHA256 = "66c0f34caaf432553710fd9973a7134d8cf924db7109310c3d2562dcc39b209d"
MODEL_FILES = ("det.onnx", "rec.onnx", "keys.txt")

FILES = {
    "det.onnx": (f"{MODEL_URL}/det.onnx", DET_SHA256),
    "rec.onnx": (f"{MODEL_URL}/rec.onnx", "7dcf6298d77d2a6eb44c1ebeed990826ca895a9c68d955a3eace00763d052949"),
    "keys.txt": (f"{MODEL_URL}/keys.txt", "b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d"),
    "LICENSE-MaaCommonAssets.txt": (
        f"https://github.com/MaaXYZ/MaaCommonAssets/raw/{COMMIT}/LICENSE",
        "2f8ab70ffd1bd53863a27835be02757a657de693e2a2aef9111dbbfa2c5737f0",
    ),
    "LICENSE-PaddleOCR.txt": (
        "https://github.com/PaddlePaddle/PaddleOCR/raw/v3.7.0/LICENSE",
        "3840c5c0c61c294264d2dd77b8777be6ddd90121ef4e0e64abcd22edea581d6e",
    ),
}

EXTRA = {
    "ko_kr": {
        "ko_kr/det.onnx": (f"{MODEL_URL}/det.onnx", DET_SHA256),
        "ko_kr/rec.onnx": (f"{KO_URL}/rec.onnx", "4266592670045361b50919afb3afefcab344d11f0d79ec231762f737927e87f6"),
        "ko_kr/keys.txt": (f"{KO_URL}/keys.txt", "aa1fdc8ae8f7cd40a0ec4edb472eb0421e11427e6ccfee9915440742c18b0a20"),
    },
}


class FetchError(Exception):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def missing(out: Path, model: str = "") -> list[str]:
    return [f for f in MODEL_FILES if not (out / model / f).is_file()]


def fetch(out: Path, model: str = "", force: bool = False, log: Callable[[str], None] = print) -> None:
    for name, (url, digest) in (EXTRA[model] if model else FILES).items():
        dst = out / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not force and dst.is_file() and sha256(dst) == digest:
            log(f"{name}：已是最新")
            continue
        tmp = dst.with_name(dst.name + ".part")
        same = out / Path(name).name
        if model and FILES.get(same.name, (None, None))[1] == digest and same.is_file() and sha256(same) == digest:
            shutil.copyfile(same, tmp)
            tmp.replace(dst)
            continue
        log(f"{name}：下载中……")
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except OSError as e:
            tmp.unlink(missing_ok=True)
            raise FetchError(f"{name} 下载失败：{e}") from None
        if sha256(tmp) != digest:
            tmp.unlink()
            raise FetchError(f"{name} 校验失败（下载不完整或上游文件变了）")
        tmp.replace(dst)
