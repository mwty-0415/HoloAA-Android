"""交互式 UI 坐标与 ROI 拾取器：在截图窗口中左键点击或框选矩形，自动换算并打印 1280x720 标准坐标与像素颜色。

用法示例::

    python tools/ui_inspector.py                        # 实时从当前模拟器/PC 窗口截一帧并打开交互窗口
    python tools/ui_inspector.py --image debug/home.png # 打开已有截图文件进行坐标测量

快捷键：
    - 鼠标左键单击：输出 ``BTN_XXX = (x, y)``（1280x720 标准坐标）及 BGR/HSV 像素值
    - 鼠标左键拖拽：输出 ``ROI_XXX: Rect = (x, y, w, h)``（1280x720 标准矩形）
    - 按 ``r``：重新从设备截一帧画面
    - 按 ``g``：切换显示/隐藏 1280x720 坐标网格
    - 按 ``q`` 或 ``ESC``：退出
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from holodreams_auto.commands import overlay_grid  # noqa: E402
from holodreams_auto.config import apply_override, load_config  # noqa: E402
from holodreams_auto.context import open_device  # noqa: E402

DESIGN_W, DESIGN_H = 1280, 720


def to_design(x: int, y: int, w: int, h: int) -> tuple[int, int]:
    return round(x * DESIGN_W / max(1, w)), round(y * DESIGN_H / max(1, h))


def main() -> int:
    ap = argparse.ArgumentParser(description="交互式 1280x720 UI 坐标与 ROI 拾取工具")
    ap.add_argument("--image", help="直接读取本地截图文件（不连接设备）")
    ap.add_argument("-c", "--config", default="config.yaml", help="配置文件路径")
    ap.add_argument("--set", action="append", default=[], metavar="K=V", help="覆盖配置项")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for item in args.set:
        k, sep, v = item.partition("=")
        if sep:
            apply_override(cfg, k.strip(), v)

    def grab_frame() -> np.ndarray:
        if args.image:
            img = cv2.imread(args.image)
            if img is None:
                raise FileNotFoundError(f"无法读取图像：{args.image}")
            return img
        with open_device(cfg) as (source, _):
            frame, _ = source.grab()
            return frame

    base_frame = grab_frame()
    show_grid = True
    drag_start: tuple[int, int] | None = None
    cur_box: tuple[int, int, int, int] | None = None

    win_name = "HoloDreams UI Inspector (Click=Point, Drag=ROI, G=Grid, R=Refresh, Q=Quit)"

    def render() -> np.ndarray:
        canvas = overlay_grid(base_frame) if show_grid else base_frame.copy()
        if cur_box is not None:
            x0, y0, x1, y1 = cur_box
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 255, 0), 2)
        return canvas

    def on_mouse(event: int, x: int, y: int, _flags: int, _param) -> None:
        nonlocal drag_start, cur_box
        fh, fw = base_frame.shape[:2]
        if event == cv2.EVENT_LBUTTONDOWN:
            drag_start = (x, y)
            cur_box = None
        elif event == cv2.EVENT_MOUSEMOVE and drag_start is not None:
            cur_box = (drag_start[0], drag_start[1], x, y)
            cv2.imshow(win_name, render())
        elif event == cv2.EVENT_LBUTTONUP and drag_start is not None:
            x0, y0 = drag_start
            drag_start = None
            if abs(x - x0) <= 5 and abs(y - y0) <= 5:
                dx, dy = to_design(x, y, fw, fh)
                bgr = base_frame[min(fh - 1, max(0, y)), min(fw - 1, max(0, x))].tolist()
                print(f"[点坐标] BTN_SAMPLE = ({dx}, {dy})  # 原始像素=({x}, {y}), BGR={bgr}")
                cur_box = None
            else:
                lx, rx = sorted((x0, x))
                ty, by = sorted((y0, y))
                dlx, dty = to_design(lx, ty, fw, fh)
                drx, dby = to_design(rx, by, fw, fh)
                dw, dh = max(1, drx - dlx), max(1, dby - dty)
                cur_box = (lx, ty, rx, by)
                print(f"[矩形ROI] SAMPLE_ROI: Rect = ({dlx}, {dty}, {dw}, {dh})")
            cv2.imshow(win_name, render())

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1280, 720)
    cv2.setMouseCallback(win_name, on_mouse)
    cv2.imshow(win_name, render())

    print("UI Inspector 已打开：左键单击测点、左键拖拽测 ROI，按 G 切换网格，按 R 重新截图，按 Q/ESC 退出。")
    while True:
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
        if key in (ord("g"), ord("G")):
            show_grid = not show_grid
            cv2.imshow(win_name, render())
        elif key in (ord("r"), ord("R")) and not args.image:
            base_frame = grab_frame()
            cur_box = None
            cv2.imshow(win_name, render())
            print("已刷新截图")

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
