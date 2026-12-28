"""调试与坐标校准工具：支持 MuMu 模拟器 / Steam PC 桌面版 / ADB 截图到 debug/，可选点击、滑动、叠加 1280x720 坐标网格或音轨几何线。

用法示例::

    python tools/snap.py home --grid
    python tools/snap.py live --overlay
    python tools/snap.py after_tap --tap 1080,650 --wait 1.0 --grid
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from holodreams_auto.commands import overlay_geometry, overlay_grid  # noqa: E402
from holodreams_auto.config import apply_override, load_config  # noqa: E402
from holodreams_auto.context import open_device  # noqa: E402
from holodreams_auto.geometry import Geometry  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="截图并可选点击/滑动/叠加校准网格")
    ap.add_argument("name", nargs="?", default="snap", help="输出文件名（保存在 debug/<name>.png）")
    ap.add_argument("-c", "--config", default="config.yaml", help="配置文件路径")
    ap.add_argument("--set", action="append", default=[], metavar="K=V", help="覆盖配置项，如 --set device.backend=pc")
    ap.add_argument("--tap", action="append", default=[], metavar="X,Y", help="按 1280x720 设计坐标点击，可重复")
    ap.add_argument("--swipe", action="append", default=[], metavar="X1,Y1,X2,Y2", help="按 1280x720 设计坐标滑动")
    ap.add_argument("--wait", type=float, default=0.0, help="操作后等待多少秒再截图")
    ap.add_argument("--hold", type=float, default=0.06, help="点击按住时长（秒）")
    ap.add_argument("--grid", action="store_true", help="输出带 1280x720 坐标网格的 debug/<name>_grid.png")
    ap.add_argument("--overlay", action="store_true", help="输出带 6 轨判定线与视觉采样带的 debug/<name>_overlay.png")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for item in args.set:
        k, sep, v = item.partition("=")
        if sep:
            apply_override(cfg, k.strip(), v)

    with open_device(cfg) as (source, touch):
        w, h = source.size
        sx, sy = w / 1280.0, h / 720.0
        for t in args.tap:
            dx, dy = (int(v.strip()) for v in t.split(","))
            touch.tap(round(dx * sx), round(dy * sy), hold_s=args.hold)
            time.sleep(0.5)
        for sw in args.swipe:
            x1, y1, x2, y2 = (int(v.strip()) for v in sw.split(","))
            touch.swipe(round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy))
            time.sleep(0.5)
        if args.wait > 0:
            time.sleep(args.wait)
        frame, _ = source.grab()

    out_dir = Path("debug")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"{args.name}.png"
    cv2.imwrite(str(raw_path), frame)
    print(f"原始截图：{raw_path} ({frame.shape[1]}x{frame.shape[0]})")

    if args.grid:
        grid_img = overlay_grid(frame)
        grid_path = out_dir / f"{args.name}_grid.png"
        cv2.imwrite(str(grid_path), grid_img)
        print(f"坐标网格：{grid_path}")

    if args.overlay:
        fh, fw = frame.shape[:2]
        ov_img = overlay_geometry(frame, Geometry(fw, fh, cfg.geometry), cfg)
        ov_path = out_dir / f"{args.name}_overlay.png"
        cv2.imwrite(str(ov_path), ov_img)
        print(f"几何叠加：{ov_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
