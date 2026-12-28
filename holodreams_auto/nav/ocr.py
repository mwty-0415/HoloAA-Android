"""多引擎 OCR 封装：优先使用 MaaFramework ``post_recognition``（PP-OCRv6 + ko_kr），若未安装 MaaFramework 或未下载模型则自动无缝回退到 ``rapidocr-onnxruntime``。"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from ..ocr_models import missing as missing_files
from ..result_reader import OcrItem
from .lang import HANGUL, localize

logger = logging.getLogger(__name__)

_NUMBER = re.compile(r"[\d\s/:,.%+-]*\d[\d\s/:,.%+-]*")
_KANA = re.compile(r"[\u3040-\u30ff]")


def _pick(main: str, extra: str, main_score: float = 0.0, extra_score: float = 0.0) -> str:
    """双模型识别（默认 ppocr_v6 + 韩文模型 ko_kr）时按文本特征挑最优结果。"""
    if _KANA.search(main) or not HANGUL.search(extra):
        return main
    if main_score >= 0.9 and main_score - extra_score >= 0.15:
        return main
    if _NUMBER.fullmatch(main) and len(main.replace(" ", "")) >= len(extra.replace(" ", "")):
        return main
    return extra


class OcrUnavailable(RuntimeError):
    pass


@runtime_checkable
class OcrEngine(Protocol):
    """通用 OCR 引擎协议：供 MaaOcr 与 AndroidLocalOcr（onnxruntime-android）统一实现。"""

    design: tuple[int, int]

    def read(self, image: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> list[OcrItem]: ...

    def read_text(self, image: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> str: ...


def _null_controller():
    from maa.controller import CustomController

    class NullController(CustomController):
        def connect(self) -> bool:
            return True

        def request_uuid(self) -> str:
            return "holodreams-null"

        def start_app(self, intent: str) -> bool:
            return False

        def stop_app(self, intent: str) -> bool:
            return False

        def screencap(self) -> np.ndarray:
            return np.zeros((720, 1280, 3), np.uint8)

        def click(self, x: int, y: int) -> bool:
            return False

        def swipe(self, x1: int, y1: int, x2: int, y2: int, duration: int) -> bool:
            return False

        def touch_down(self, contact: int, x: int, y: int, pressure: int) -> bool:
            return False

        def touch_move(self, contact: int, x: int, y: int, pressure: int) -> bool:
            return False

        def touch_up(self, contact: int) -> bool:
            return False

        def click_key(self, keycode: int) -> bool:
            return False

        def input_text(self, text: str) -> bool:
            return False

        def key_down(self, keycode: int) -> bool:
            return False

        def key_up(self, keycode: int) -> bool:
            return False

    return NullController()


class MaaOcr:
    """``read`` 返回的坐标已换算到 ``design`` 尺寸（默认 1280x720），读到的文字经 :func:`localize` 归一化。

    支持两种后端：
    1. **MaaFramework**（当已安装 ``maa`` 且 ``resource/model/ocr`` 模型就绪时）；
    2. **RapidOCR (rapidocr-onnxruntime)**（开箱即用回退后端，无需额外下载模型即可工作）。
    """

    DEFAULT_MODEL_DIR = Path("resource/model/ocr")

    def __init__(
        self,
        bundle: str | Path = "resource",
        model: str = "",
        design: tuple[int, int] = (1280, 720),
        raw: bool = False,
        model_name: str = "",
    ):
        self.model = model or model_name
        self.design = design
        self._text = (lambda t: t) if raw else localize
        self._rapid = None
        self._tasker = None
        self._clear_ok = True

        # 优先尝试初始化 MaaFramework OCR
        if self._try_init_maa(bundle, self.model):
            return

        # 自动回退到 rapidocr_onnxruntime
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._rapid = RapidOCR(use_angle_cls=False)
            logger.info("已启用 RapidOCR (rapidocr-onnxruntime) 识别引擎")
        except ImportError as e:
            raise OcrUnavailable(
                "未找到可用的 OCR 引擎：请安装 rapidocr-onnxruntime 或 MaaFramework (pip install -r requirements.txt)，"
                "并运行 python tools/fetch_ocr.py 下载模型"
            ) from e

    def _try_init_maa(self, bundle: str | Path, model: str) -> bool:
        try:
            from maa.resource import Resource
            from maa.tasker import Tasker
        except ImportError:
            return False

        for m in {"", model}:
            if missing_files(Path(bundle) / "model" / "ocr", m):
                return False

        self._resource = Resource()
        if not self._resource.post_bundle(Path(bundle)).wait().succeeded:
            return False
        self._controller = _null_controller()
        self._controller.post_connection().wait()
        self._tasker = Tasker()
        if not self._tasker.bind(self._resource, self._controller) or not self._tasker.inited:
            self._tasker = None
            return False
        logger.info("已启用 MaaFramework PP-OCRv6 识别引擎")
        return True

    def _run_maa(self, image: np.ndarray, roi: tuple[int, int, int, int] | None, only_rec: bool):
        results, sx, sy = self._run_maa_model("", image, roi, only_rec)
        if self.model:
            extra = {tuple(r.box): r for r in self._run_maa_model(self.model, image, roi, only_rec)[0]}
            for r in results:
                if e := extra.get(tuple(r.box)):
                    r.text = _pick(r.text, e.text, r.score, e.score)
        return results, sx, sy

    def _run_maa_model(self, model: str, image: np.ndarray, roi: tuple[int, int, int, int] | None, only_rec: bool):
        from maa.pipeline import JOCR, JRecognitionType

        h, w = image.shape[:2]
        sx, sy = w / self.design[0], h / self.design[1]
        param = JOCR(threshold=0.0, model=model, only_rec=only_rec)
        if roi is not None:
            x, y, rw, rh = roi
            param.roi = (round(x * sx), round(y * sy), round(rw * sx), round(rh * sy))
        job = self._tasker.post_recognition(JRecognitionType.OCR, param, np.ascontiguousarray(image)).wait()
        detail = job.get()
        reco = detail.nodes[0].recognition if detail and detail.nodes else None
        results = reco.all_results if reco else []
        self._clear_cache()
        return results, sx, sy

    def _clear_cache(self) -> None:
        if not self._clear_ok or self._tasker is None:
            return
        try:
            self._clear_ok = bool(self._tasker.clear_cache())
        except Exception as e:
            self._clear_ok = False
            logger.debug("清理 OCR 缓存失败：%s", e)

    def read(self, image: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> list[OcrItem]:
        """检测并识别 BGR 截图中的全部文字；``roi`` 为设计尺寸下的 (x, y, w, h)。"""
        if self._tasker is not None:
            results, sx, sy = self._run_maa(image, roi, only_rec=False)
            items = []
            for r in results:
                text = self._text(r.text.strip())
                if not text:
                    continue
                bx, by, bw, bh = r.box
                items.append(OcrItem(bx / sx, by / sy, bw / sx, bh / sy, text))
            return items

        # RapidOCR 路径
        h, w = image.shape[:2]
        sx, sy = w / self.design[0], h / self.design[1]
        ox = oy = 0
        sub = image
        if roi is not None:
            rx, ry, rw, rh = roi
            ox = max(0, min(w - 1, round(rx * sx)))
            oy = max(0, min(h - 1, round(ry * sy)))
            x2 = max(ox + 1, min(w, round((rx + rw) * sx)))
            y2 = max(oy + 1, min(h, round((ry + rh) * sy)))
            sub = image[oy:y2, ox:x2]

        sub_scale = 1.0
        sub_in = sub
        if sub.shape[1] > 1920:
            import cv2

            sub_scale = 1920.0 / float(sub.shape[1])
            sub_in = cv2.resize(
                sub,
                (1920, max(16, round(sub.shape[0] * sub_scale))),
                interpolation=cv2.INTER_AREA,
            )
        try:
            res, _ = self._rapid(sub_in)
        except Exception as e:
            import gc
            import cv2

            gc.collect()
            logger.debug("RapidOCR 首次推理内存不足 (%s)，降采样重试", e)
            try:
                sub_scale = 0.65
                small = cv2.resize(sub, (max(16, round(sub.shape[1] * sub_scale)), max(16, round(sub.shape[0] * sub_scale))))
                res, _ = self._rapid(small)
            except Exception as e2:
                logger.warning("RapidOCR 推理跳过本帧：%s", e2)
                return []
        if not res:
            return []
        items: list[OcrItem] = []
        for entry in res:
            pts, raw_txt, _score = entry[0], str(entry[1]).strip(), entry[2]
            text = self._text(raw_txt)
            if not text:
                continue
            xs = [p[0] / sub_scale for p in pts]
            ys = [p[1] / sub_scale for p in pts]
            bx = (min(xs) + ox) / sx
            by = (min(ys) + oy) / sy
            bw = max(1.0, (max(xs) - min(xs)) / sx)
            bh = max(1.0, (max(ys) - min(ys)) / sy)
            items.append(OcrItem(bx, by, bw, bh, text))
        return items

    def read_text(self, image: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> str:
        """把 ``roi`` 整体当作一行文字识别。"""
        if self._tasker is not None:
            results, _, _ = self._run_maa(image, roi, only_rec=True)
            return self._text(results[0].text.strip()) if results else ""
        items = self.read(image, roi=roi)
        items.sort(key=lambda it: it.x)
        return "".join(it.text for it in items)
