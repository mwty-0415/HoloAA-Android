"""多语言 OCR 与画面分类转储工具：对实时画面或本地图片执行 OCR，输出原始文本、归一化简中文本、画面分类结果，并保存带文本框标注的图像。

用法示例::

    python tools/ocr_dump.py
    python tools/ocr_dump.py --image debug/snap.png --json debug/ocr.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from holodreams_auto.config import apply_override, load_config  # noqa: E402
from holodreams_auto.context import open_device  # noqa: E402
from holodreams_auto.nav.lang import localize  # noqa: E402
from holodreams_auto.nav.ocr import MaaOcr  # noqa: E402
from holodreams_auto.nav.screens import classify  # noqa: E402
from holodreams_auto.result_reader import OcrItem  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="转储当前画面或指定图片的 OCR 识别结果与画面分类")
    ap.add_argument("--image", help="读取本地截图文件而非连接设备")
    ap.add_argument("-c", "--config", default="config.yaml", help="配置文件路径")
    ap.add_argument("--set", action="append", default=[], metavar="K=V", help="覆盖配置项")
    ap.add_argument("--model", default="", help="指定附加 OCR 模型（如 ko_kr）")
    ap.add_argument("--out", default="debug/ocr_annotated.png", help="标注图像输出路径")
    ap.add_argument("--json", default="", help="可选：将 OCR 结果导出为 JSON 文件")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for item in args.set:
        k, sep, v = item.partition("=")
        if sep:
            apply_override(cfg, k.strip(), v)

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            sys.exit(f"无法读取图像：{args.image}")
    else:
        with open_device(cfg) as (source, _):
            frame, _ = source.grab()

    model = args.model or cfg.loop.ocr_model.strip()
    raw_ocr = MaaOcr(bundle="resource", model=model, raw=True)
    raw_items = raw_ocr.read(frame)
    loc_items = [OcrItem(it.x, it.y, it.w, it.h, localize(it.text)) for it in raw_items]
    screen = classify(loc_items)

    print(f"画面识别结果：{screen} ({screen.name})，共检测到 {len(raw_items)} 处文本：")
    print(f"{'设计坐标 (x, y, w, h)':<24} | {'中心点':<12} | {'归一化文本':<22} | 原始识别文本")
    print("-" * 88)

    records = []
    canvas = frame.copy()
    fh, fw = canvas.shape[:2]
    sx, sy = fw / 1280.0, fh / 720.0

    for raw_it, loc_it in zip(raw_items, loc_items):
        cx, cy = round(loc_it.x + loc_it.w / 2), round(loc_it.y + loc_it.h / 2)
        box_str = f"({loc_it.x:4.0f},{loc_it.y:4.0f},{loc_it.w:4.0f},{loc_it.h:3.0f})"
        print(f"{box_str:<24} | ({cx:4d},{cy:4d}) | {loc_it.text:<22} | {raw_it.text}")
        records.append(
            {
                "x": round(loc_it.x, 1),
                "y": round(loc_it.y, 1),
                "w": round(loc_it.w, 1),
                "h": round(loc_it.h, 1),
                "center": [cx, cy],
                "localized": loc_it.text,
                "raw": raw_it.text,
            }
        )
        x0, y0 = round(loc_it.x * sx), round(loc_it.y * sy)
        x1, y1 = round((loc_it.x + loc_it.w) * sx), round((loc_it.y + loc_it.h) * sy)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 255, 0), 2)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    print(f"\n已保存标注图：{out_path}")

    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"screen": screen.name, "screen_label": str(screen), "items": records}
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已导出 JSON：{json_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
