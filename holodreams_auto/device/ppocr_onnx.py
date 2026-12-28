"""纯 Python（numpy + cv2 + 标准库）PP-OCRv6 引擎，对接 Android 原生 ONNX Runtime 回调。

规格严格对齐 ``MaaCommonAssets`` ``ppocr_v6/small``：
- 通道顺序严格为 **BGR**；
- ``det``：``limit_side_len=960``、32 倍数缩放、``(bgr/255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]``；
  纯 ``cv2`` + ``numpy`` 后处理（``prob > 0.30``、``box_score >= 0.55``、``cv2.minAreaRect`` 解析公式 ``dist = area * 1.6 / perimeter`` 外扩，零 ``pyclipper``）；
- ``rec``：固定高度 ``48``、宽度 ``[16, 1024]``、按宽高比排序分批（``batch_size <= 8``）右补 0、``(bgr/255 - 0.5) / 0.5``；
- CTC 贪心解码：``charset = [""] + keys_lines + [" "]``（``index 0`` 为 blank），过滤平均置信度 ``< 0.45``；
- 全部 Kotlin/Chaquopy 返回字节缓冲均通过 :func:`_as_uint8_array` 零拷贝转换，杜绝有符号 ``jarray('b')`` 报错。
"""

from __future__ import annotations

import json
import logging
import math
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

DET_LIMIT_SIDE_LEN = 960
DET_THRESH = 0.30
DET_BOX_THRESH = 0.55
DET_UNCLIP_RATIO = 1.6
DET_MAX_CANDIDATES = 1000
DET_MIN_SIZE = 3.0

REC_IMG_H = 48
REC_MIN_W = 16
REC_MAX_W = 1024
REC_BATCH_SIZE = 8
REC_SCORE_THRESH = 0.45

_DET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_DET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _as_uint8_array(buf: Any) -> np.ndarray:
    """将 bytes / memoryview / ndarray / Chaquopy 有符号 jarray('b') 零拷贝转为 1D uint8 ndarray。"""
    if buf is None:
        return np.empty(0, dtype=np.uint8)
    if isinstance(buf, np.ndarray):
        if buf.dtype == np.uint8:
            return np.ascontiguousarray(buf).reshape(-1)
        if buf.dtype == np.int8:
            return np.ascontiguousarray(buf).view(np.uint8).reshape(-1)
        return np.ascontiguousarray(buf).view(np.uint8).reshape(-1)
    if isinstance(buf, (bytes, bytearray, memoryview)):
        return np.frombuffer(buf, dtype=np.uint8)
    try:
        return np.frombuffer(buf, dtype=np.uint8)
    except (TypeError, ValueError):
        try:
            return np.asarray(buf, dtype=np.int8).view(np.uint8).reshape(-1)
        except TypeError:
            return np.fromiter(buf, dtype=np.int8).view(np.uint8)


def _as_float32_array(buf: Any) -> np.ndarray:
    raw = _as_uint8_array(buf)
    if raw.size % 4 != 0:
        raise ValueError(f"float32 字节长度非法：{raw.size}")
    return np.ascontiguousarray(raw).view("<f4")


def _as_int32_array(buf: Any) -> np.ndarray:
    raw = _as_uint8_array(buf)
    if raw.size % 4 != 0:
        raise ValueError(f"int32 字节长度非法：{raw.size}")
    return np.ascontiguousarray(raw).view("<i4")


def _ensure_bgr_u8(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.ndim < 2 or image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("PP-OCR 输入图像无效")
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        bgr = image
    return np.ascontiguousarray(bgr, dtype=np.uint8)


def _order_points_clockwise(pts: np.ndarray) -> np.ndarray:
    """将 4 个角点按 [top-left, top-right, bottom-right, bottom-left] 顺时针排序。"""
    pts_arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    x_sorted = pts_arr[np.argsort(pts_arr[:, 0]), :]
    left_most = x_sorted[:2, :]
    right_most = x_sorted[2:, :]
    left_most = left_most[np.argsort(left_most[:, 1]), :]
    tl, bl = left_most[0], left_most[1]
    right_most = right_most[np.argsort(right_most[:, 1]), :]
    tr, br = right_most[0], right_most[1]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _box_score_fast(prob_map: np.ndarray, box_pts: np.ndarray) -> float:
    """计算旋转矩形多边形在概率图上的均值分数。"""
    h, w = prob_map.shape[:2]
    pts = np.asarray(box_pts, dtype=np.float32).copy()
    xmin = int(np.clip(np.floor(pts[:, 0].min()), 0, w - 1))
    xmax = int(np.clip(np.ceil(pts[:, 0].max()), 0, w - 1))
    ymin = int(np.clip(np.floor(pts[:, 1].min()), 0, h - 1))
    ymax = int(np.clip(np.ceil(pts[:, 1].max()), 0, h - 1))
    if xmax < xmin or ymax < ymin:
        return 0.0
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    pts[:, 0] -= xmin
    pts[:, 1] -= ymin
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    patch = prob_map[ymin : ymax + 1, xmin : xmax + 1]
    return float(cv2.mean(patch, mask)[0])


def _sort_detected_entries(entries: list[tuple[np.ndarray, tuple[float, float, float, float]]]) -> list[tuple[np.ndarray, tuple[float, float, float, float]]]:
    """按从上到下、同行（Δy <= 10px）从左到右排序检测框。"""
    if len(entries) <= 1:
        return entries
    ordered = sorted(entries, key=lambda item: (item[1][1], item[1][0]))
    for i in range(len(ordered) - 1):
        for j in range(i, -1, -1):
            y_cur = ordered[j + 1][1][1]
            y_prev = ordered[j][1][1]
            if abs(y_cur - y_prev) <= 10.0 and ordered[j + 1][1][0] < ordered[j][1][0]:
                ordered[j], ordered[j + 1] = ordered[j + 1], ordered[j]
            else:
                break
    return ordered


def _warp_text_crop(bgr: np.ndarray, ordered_pts: np.ndarray) -> np.ndarray | None:
    """透视裁剪水平文本条；若为竖长条（h/w >= 1.5）自动旋转 90°。"""
    tl, tr, br, bl = ordered_pts
    crop_w = int(round(max(float(np.linalg.norm(tr - tl)), float(np.linalg.norm(br - bl)))))
    crop_h = int(round(max(float(np.linalg.norm(bl - tl)), float(np.linalg.norm(br - tr)))))
    if crop_w < 3 or crop_h < 3:
        return None
    dst_pts = np.array(
        [[0.0, 0.0], [float(crop_w), 0.0], [float(crop_w), float(crop_h)], [0.0, float(crop_h)]],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(ordered_pts.astype(np.float32), dst_pts)
    crop = cv2.warpPerspective(
        bgr,
        mat,
        (crop_w, crop_h),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_CUBIC,
    )
    if crop.size == 0:
        return None
    if float(crop.shape[0]) / max(1.0, float(crop.shape[1])) >= 1.5:
        crop = np.ascontiguousarray(np.rot90(crop))
    return crop


def _decode_ctc_greedy(
    indices_row: np.ndarray,
    scores_row: np.ndarray,
    charset: list[str],
) -> tuple[str, float]:
    """标准 CTC 贪心解码（index 0 为 blank，合并连续重复索引，返回文本与平均置信度）。"""
    chars: list[str] = []
    confs: list[float] = []
    prev_idx = -1
    n_charset = len(charset)
    for t in range(indices_row.shape[0]):
        idx = int(indices_row[t])
        if idx != 0 and idx != prev_idx:
            if 0 < idx < n_charset:
                chars.append(charset[idx])
                confs.append(float(scores_row[t]))
        prev_idx = idx
    if not chars:
        return "", 0.0
    text = "".join(chars)
    avg_score = sum(confs) / float(len(confs)) if confs else 0.0
    return text, avg_score


class PpOcrOnnxEngine:
    """基于宿主 ORT 回调（``ort_ocr_status`` / ``ort_run_det`` / ``ort_run_rec_ctc``）的纯 Python PP-OCRv6 引擎。"""

    def __init__(
        self,
        host: Any,
        *,
        det_limit_side_len: int = DET_LIMIT_SIDE_LEN,
        det_thresh: float = DET_THRESH,
        det_box_thresh: float = DET_BOX_THRESH,
        unclip_ratio: float = DET_UNCLIP_RATIO,
        rec_score_thresh: float = REC_SCORE_THRESH,
        rec_batch_size: int = REC_BATCH_SIZE,
    ) -> None:
        if host is None:
            raise ValueError("host 不能为空")
        self._host = host
        self._det_limit_side_len = int(det_limit_side_len)
        self._det_thresh = float(det_thresh)
        self._det_box_thresh = float(det_box_thresh)
        self._unclip_ratio = float(unclip_ratio)
        self._rec_score_thresh = float(rec_score_thresh)
        self._rec_batch_size = max(1, int(rec_batch_size))
        self._lock = threading.RLock()
        self._charset: list[str] | None = None
        self._keys_path: str = ""
        self._last_error: str = ""

    def status(self) -> dict[str, Any]:
        fn = getattr(self._host, "ort_ocr_status", None)
        if not callable(fn):
            return {"ready": False, "keys_path": "", "error": "宿主未提供 ort_ocr_status()"}
        try:
            raw = fn()
            data = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else dict(raw)
            return {
                "ready": bool(data.get("ready", False)),
                "keys_path": str(data.get("keys_path", "") or ""),
                "error": str(data.get("error", "") or ""),
            }
        except Exception as exc:
            return {"ready": False, "keys_path": "", "error": str(exc)}

    def _ensure_charset(self) -> list[str] | None:
        with self._lock:
            if self._charset is not None:
                return self._charset
            st = self.status()
            if not st["ready"]:
                self._last_error = st["error"] or "ONNX OCR 未就绪"
                return None
            keys_path = st["keys_path"]
            if not keys_path or not Path(keys_path).is_file():
                self._last_error = f"OCR 字典文件不存在：{keys_path}"
                return None
            try:
                raw_lines = Path(keys_path).read_text(encoding="utf-8").splitlines()
            except OSError as exc:
                self._last_error = f"读取 OCR 字典失败：{exc}"
                return None
            # MaaCommonAssets ppocr_v6/small：1(blank) + 18708(keys) + 1(space) = 18710
            self._charset = [""] + raw_lines + [" "]
            self._keys_path = keys_path
            self._last_error = ""
            return self._charset

    def _det_preprocess(self, bgr: np.ndarray) -> tuple[bytes, int, int]:
        orig_h, orig_w = bgr.shape[:2]
        max_side = max(orig_h, orig_w)
        ratio = float(self._det_limit_side_len) / float(max_side) if max_side > self._det_limit_side_len else 1.0
        resize_h = max(32, int(round(orig_h * ratio / 32.0)) * 32)
        resize_w = max(32, int(round(orig_w * ratio / 32.0)) * 32)
        if (resize_w, resize_h) != (orig_w, orig_h):
            resized = cv2.resize(bgr, (resize_w, resize_h), interpolation=cv2.INTER_LINEAR)
        else:
            resized = bgr
        # 严格保持 BGR 通道顺序，匹配 MaaCommonAssets ppocr_v6/small
        norm = (resized.astype(np.float32) / 255.0 - _DET_MEAN) / _DET_STD
        nchw = np.ascontiguousarray(norm.transpose(2, 0, 1)[None, ...], dtype="<f4")
        return nchw.tobytes(), resize_h, resize_w

    def _det_postprocess(
        self,
        prob_map: np.ndarray,
        bgr: np.ndarray,
    ) -> list[tuple[np.ndarray, tuple[float, float, float, float]]]:
        resize_h, resize_w = prob_map.shape[:2]
        orig_h, orig_w = bgr.shape[:2]
        scale_x = float(orig_w) / float(resize_w)
        scale_y = float(orig_h) / float(resize_h)

        bitmap = (prob_map > self._det_thresh).astype(np.uint8) * 255
        contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        num_cands = min(len(contours), DET_MAX_CANDIDATES)

        entries: list[tuple[np.ndarray, tuple[float, float, float, float]]] = []
        for idx in range(num_cands):
            contour = contours[idx]
            rect = cv2.minAreaRect(contour)
            (cx, cy), (rw, rh), angle = rect
            if min(rw, rh) < DET_MIN_SIZE:
                continue
            raw_pts = cv2.boxPoints(rect)
            score = _box_score_fast(prob_map, raw_pts)
            if score < self._det_box_thresh:
                continue

            # 纯 cv2 解析外扩（unclip），零 pyclipper 依赖
            area = float(rw * rh)
            perimeter = float(2.0 * (rw + rh))
            if perimeter <= 1e-6:
                continue
            dist = area * self._unclip_ratio / perimeter
            exp_rect = ((cx, cy), (rw + 2.0 * dist, rh + 2.0 * dist), angle)
            pts = cv2.boxPoints(exp_rect).astype(np.float32)
            pts[:, 0] = np.clip(pts[:, 0] * scale_x, 0.0, float(orig_w))
            pts[:, 1] = np.clip(pts[:, 1] * scale_y, 0.0, float(orig_h))

            ordered = _order_points_clockwise(pts)
            xmin = float(ordered[:, 0].min())
            ymin = float(ordered[:, 1].min())
            xmax = float(ordered[:, 0].max())
            ymax = float(ordered[:, 1].max())
            bw = xmax - xmin
            bh = ymax - ymin
            if bw < DET_MIN_SIZE or bh < DET_MIN_SIZE:
                continue
            entries.append((ordered, (xmin, ymin, bw, bh)))

        return _sort_detected_entries(entries)

    def _run_rec_crops(self, crops: list[np.ndarray], charset: list[str]) -> list[tuple[str, float]]:
        if not crops:
            return []
        rec_fn = getattr(self._host, "ort_run_rec_ctc", None)
        if not callable(rec_fn):
            return [("", 0.0) for _ in crops]

        # 按宽高比排序以减少批内补 0 浪费，推理完恢复原顺序
        indexed = []
        for orig_i, crop in enumerate(crops):
            ch, cw = crop.shape[:2]
            ratio = float(cw) / max(1.0, float(ch))
            target_w = max(REC_MIN_W, min(REC_MAX_W, int(math.ceil(REC_IMG_H * ratio))))
            indexed.append((ratio, orig_i, crop, target_w))
        indexed.sort(key=lambda item: item[0])

        results: list[tuple[str, float]] = [("", 0.0)] * len(crops)
        bs_limit = self._rec_batch_size

        for start in range(0, len(indexed), bs_limit):
            chunk = indexed[start : start + bs_limit]
            bs = len(chunk)
            max_w = max(item[3] for item in chunk)
            batch_arr = np.zeros((bs, 3, REC_IMG_H, max_w), dtype=np.float32)
            for b_i, (_, _, crop, tw) in enumerate(chunk):
                resized = cv2.resize(crop, (tw, REC_IMG_H), interpolation=cv2.INTER_LINEAR)
                norm = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
                batch_arr[b_i, :, :, :tw] = norm.transpose(2, 0, 1)

            in_bytes = np.ascontiguousarray(batch_arr, dtype="<f4").tobytes()
            raw_out = rec_fn(in_bytes, int(bs), int(REC_IMG_H), int(max_w))
            seq = raw_out if isinstance(raw_out, tuple) else tuple(raw_out)
            if len(seq) != 4:
                raise RuntimeError(f"ort_run_rec_ctc 返回长度非法：{len(seq)}")
            idx_buf, score_buf, out_b_raw, seq_len_raw = seq
            out_b, seq_len = int(out_b_raw), int(seq_len_raw)
            indices = _as_int32_array(idx_buf).reshape((out_b, seq_len))
            scores = _as_float32_array(score_buf).reshape((out_b, seq_len))

            for b_i in range(min(bs, out_b)):
                orig_i = chunk[b_i][1]
                results[orig_i] = _decode_ctc_greedy(indices[b_i], scores[b_i], charset)

        return results

    def read_boxes(
        self,
        bgr: np.ndarray,
        roi_px: tuple[int, int, int, int] | None = None,
    ) -> list[dict[str, Any]]:
        """执行完整 det + rec，返回全图像素坐标下的 ``[{x, y, w, h, text, score}, ...]``。"""
        charset = self._ensure_charset()
        if charset is None:
            return []
        det_fn = getattr(self._host, "ort_run_det", None)
        if not callable(det_fn):
            return []

        img = _ensure_bgr_u8(bgr)
        full_h, full_w = img.shape[:2]
        ox = 0
        oy = 0
        sub = img
        if roi_px is not None:
            rx, ry, rw, rh = roi_px
            ox = max(0, min(full_w - 1, int(rx)))
            oy = max(0, min(full_h - 1, int(ry)))
            x2 = max(ox + 1, min(full_w, ox + max(1, int(rw))))
            y2 = max(oy + 1, min(full_h, oy + max(1, int(rh))))
            sub = np.ascontiguousarray(img[oy:y2, ox:x2])
            if sub.size == 0:
                return []

        in_bytes, res_h, res_w = self._det_preprocess(sub)
        det_out_raw = det_fn(in_bytes, int(res_h), int(res_w))
        prob_map = _as_float32_array(det_out_raw).reshape((res_h, res_w))
        detected = self._det_postprocess(prob_map, sub)
        if not detected:
            return []

        crops: list[np.ndarray] = []
        boxes: list[tuple[float, float, float, float]] = []
        for ordered_pts, bbox in detected:
            crop = _warp_text_crop(sub, ordered_pts)
            if crop is not None:
                crops.append(crop)
                boxes.append(bbox)
        if not crops:
            return []

        rec_out = self._run_rec_crops(crops, charset)
        items: list[dict[str, Any]] = []
        for (bx, by, bw, bh), (text, score) in zip(boxes, rec_out):
            if not text.strip() or score < self._rec_score_thresh:
                continue
            items.append(
                {
                    "x": float(bx + ox),
                    "y": float(by + oy),
                    "w": float(bw),
                    "h": float(bh),
                    "text": text,
                    "score": float(score),
                }
            )
        return items

    def rec_only(self, bgr: np.ndarray) -> str:
        """跳过 det，直接对单行裁剪图执行 rec（供 ``board_optimizer`` 单数字识别复用）。"""
        charset = self._ensure_charset()
        if charset is None:
            return ""
        img = _ensure_bgr_u8(bgr)
        rec_out = self._run_rec_crops([img], charset)
        if not rec_out:
            return ""
        text, score = rec_out[0]
        if not text.strip() or score < self._rec_score_thresh:
            return ""
        return text
