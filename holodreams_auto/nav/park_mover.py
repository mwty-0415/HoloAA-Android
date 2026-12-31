"""3D 主题乐园视觉伺服移动与镜头控制（参考 BetterGI 闭环架构，兼容 Steam PC 与 MuMu/ADB 触控）。

核心组成：
1. 视觉感知：
   - ``detect_gift_icon``：跨语言检测成员头顶高对比度白框 🎁 徽章（holo之家室内专用）。
   - ``estimate_minimap_camera_yaw``：解析室外/电玩城左上角动态小地图蓝白视锥朝向角（闭环转镜头）。
   - ``detect_arcade_palm_tree``：识别夹萝卜机左侧前景棕榈树绿叶占比（扭蛋明猩 3 号机退后地标）。
   - ``is_stuck_motion``：基于左右背景条带 MAD + NCC 的帧间位移卡死检测（排除人物自身与 HUD）。
2. 跨平台 3D 控制原语：
   - ``turn_camera``：PC 走 ``Win32Touch.move_mouse_relative``，模拟器走右半屏安全区水平滑动。
   - ``turn_camera_to_yaw``：结合小地图视锥的在线自适应增益 + 反向自纠闭环转向。
   - ``jump``：PC 按 ``Space``，模拟器点右下跳跃键 ``(1115, 590)``。
3. 闭环状态机：
   - ``walk_holo_home_to_gift``：``SEARCH -> ALIGN -> APPROACH -> UNSTUCK`` 闭环走近 holo之家 礼物成员。
   - ``CapsuleNavController``：扭蛋明猩三机位步进控制器（1 号机直走 -> 2 号机退后转视角对准左机再前进 -> 3 号机夹萝卜机退后到树再向右）。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

from .screens import is_wide_aspect, wide_point, wide_roi

logger = logging.getLogger(__name__)

DESIGN_W = 1280
DESIGN_H = 720
POINTER_FINGER = 9

# 跳跃按钮（1280x720 移动端右下角蓝色上箭头）与 Win32 VK_SPACE
BTN_PARK_JUMP: tuple[int, int] = (1115, 590)
VK_SPACE = 0x20

# 镜头旋转默认灵敏度（闭环控制会在线自校准；MuMu 实机标定 4.0 偏大故回调为 3.2，宽屏手机下调防过冲）
PC_COUNTS_PER_DEG = 5.0
TOUCH_PX_PER_DEG = 3.2
TOUCH_PX_PER_DEG_WIDE = 2.2

# 模拟器右半屏安全拖拽带（避开顶部栏 y<140、左摇杆 x<460、右侧交互条 y∈[380,510] 与右下跳跃键 y>500）
TOUCH_CAM_Y = 260
TOUCH_CAM_X_MIN = 520
TOUCH_CAM_X_MAX = 1140

# 室外/电玩城左上角动态小地图中心与采环半径（1280x720）
MINIMAP_CENTER: tuple[float, float] = (142.0, 129.0)
MINIMAP_CONE_R_MIN = 22.0
MINIMAP_CONE_R_MAX = 56.0

# 夹萝卜机退后到棕榈树的左侧前景 ROI（1280x720）
PALM_TREE_ROI: tuple[int, int, int, int] = (150, 50, 370, 270)

# 背景位移检测双条带（避开中央角色身体 x∈[520,760] 与四周 HUD）
_BG_MOTION_STRIPS: tuple[tuple[int, int, int, int], ...] = (
    (280, 140, 240, 260),
    (760, 140, 360, 260),
)

# 实机提取的 28x28 标准白框 🎁 礼物图标二值掩码（1280x720 原始尺寸约 34x35）
_GIFT_ICON_ASCII: tuple[str, ...] = (
    ".......###........###.......",
    ".....#######....#######.....",
    "....#########..#########....",
    "...####...###..###...####...",
    "...###.....######.....###...",
    "...###.....######.....###...",
    "...###.....######.....###...",
    "...######################...",
    ".##########################.",
    "###########################.",
    "####........####........####",
    "###.........####.........###",
    "###.........####.........###",
    "###.........####.........###",
    "###.........####.........###",
    "###.........####.........###",
    "#########...####..##########",
    "##########..####..##########",
    "##########..####..##########",
    "###.........####.........###",
    "###.........####.........###",
    "###.........####.........###",
    "###.........####.........###",
    "###.........####.........###",
    "###.........####.........###",
    "###########################.",
    ".##########################.",
    "...######################...",
)

_GIFT_MASK_BASE: np.ndarray = np.array(
    [[1.0 if ch == "#" else 0.0 for ch in row] for row in _GIFT_ICON_ASCII],
    dtype=np.float32,
)
_GIFT_TEMPLATES: dict[float, np.ndarray] = {
    scale: cv2.resize(
        _GIFT_MASK_BASE,
        (max(12, round(34 * scale)), max(12, round(35 * scale))),
        interpolation=cv2.INTER_AREA,
    )
    for scale in (0.65, 0.80, 1.00, 1.18, 1.35)
}


@dataclass(frozen=True)
class GiftDetection:
    """1280x720 设计坐标系下的 🎁 礼物徽章检测结果。"""

    x: int
    y: int
    score: float
    scale: float
    dark_frac: float


def _to_design_frame(frame: np.ndarray | None) -> np.ndarray | None:
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
        return None
    h, w = frame.shape[:2]
    if h < 100 or w < 100:
        return None
    if (w, h) == (DESIGN_W, DESIGN_H):
        return frame
    return cv2.resize(frame, (DESIGN_W, DESIGN_H), interpolation=cv2.INTER_AREA)


def _to_height_scaled_frame(frame: np.ndarray | None) -> np.ndarray | None:
    """按高度等比缩放到 ``H=720``（16:9 恒等 ``1280×720``，20:9 得 ``1600×720``，严禁横向压缩成椭圆）。"""
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
        return None
    h, w = frame.shape[:2]
    if h < 100 or w < 100:
        return None
    if h == DESIGN_H:
        return frame
    new_w = max(100, round(w * float(DESIGN_H) / float(h)))
    return cv2.resize(frame, (new_w, DESIGN_H), interpolation=cv2.INTER_AREA)


def _eval_minimap_cone_at(mm: np.ndarray, cx: float, cy: float) -> tuple[float | None, float, int]:
    """在高度归一化（``H=720``）图像左上切片 ``mm`` 中以 ``(cx, cy)`` 为圆心采样视锥，返回 ``(yaw_deg, peak_lift, valid_px)``。"""
    mh, mw = mm.shape[:2]
    yy, xx = np.mgrid[0:mh, 0:mw]
    r = np.hypot(xx - cx, yy - cy)
    ring = (r >= MINIMAP_CONE_R_MIN) & (r <= MINIMAP_CONE_R_MAX)
    bright = (mm[:, :, 0] >= 165.0) & (mm[:, :, 1] >= 150.0) & (mm[:, :, 2] >= 110.0)
    valid = ring & bright
    valid_px = int(valid.sum())
    if valid_px < 600:
        return None, 0.0, valid_px

    bmr = mm[:, :, 0] - mm[:, :, 2]
    ang_deg = np.degrees(np.arctan2(xx - cx, -(yy - cy)))  # (-180, 180], 0=N, +90=E, -90=W

    n_bins = 72  # 5 度一档
    bin_vals = np.full(n_bins, np.nan, dtype=np.float32)
    bin_idx = np.floor(((ang_deg + 180.0) % 360.0) / (360.0 / n_bins)).astype(np.int32)
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)
    for b in range(n_bins):
        m = valid & (bin_idx == b)
        if int(m.sum()) >= 8:
            bin_vals[b] = float(np.mean(bmr[m]))

    finite = np.isfinite(bin_vals)
    if int(finite.sum()) < 36:
        return None, 0.0, valid_px

    baseline = float(np.nanmedian(bin_vals))
    filled = np.where(finite, bin_vals - baseline, 0.0)
    win = 18  # 90 度
    ext = np.concatenate([filled, filled[: win - 1]])
    csum = np.concatenate([[0.0], np.cumsum(ext)])
    win_means = (csum[win:] - csum[:-win]) / float(win)
    best_start = int(np.argmax(win_means))
    peak_lift = float(win_means[best_start])
    if peak_lift < 8.5:
        return None, peak_lift, valid_px

    idxs = (best_start + np.arange(win)) % n_bins
    weights = np.maximum(0.0, filled[idxs] - peak_lift * 0.35)
    if float(weights.sum()) <= 1e-3:
        center_bin = (best_start + (win - 1) / 2.0) % n_bins
        yaw = center_bin * (360.0 / n_bins) - 180.0 + (180.0 / n_bins)
        return angle_diff_deg(yaw, 0.0), peak_lift, valid_px

    centers_rad = np.radians(idxs * (360.0 / n_bins) - 180.0 + (180.0 / n_bins))
    sin_m = float(np.sum(weights * np.sin(centers_rad)))
    cos_m = float(np.sum(weights * np.cos(centers_rad)))
    return math.degrees(math.atan2(sin_m, cos_m)), peak_lift, valid_px


def detect_minimap_center_h720(img_h720: np.ndarray | None) -> tuple[float, float] | None:
    """在高度等比缩放至 ``H=720`` 的画面左上区 ``x∈[90,290], y∈[95,165]`` 自动定位小地图圆盘中心。

    兼容 16:9 标准位 ``(142, 129)``、20:9 左挖孔（如 Redmi K60 ``(212, 129)``）与右挖孔反横屏。
    """
    if img_h720 is None or not isinstance(img_h720, np.ndarray) or img_h720.ndim != 3:
        return None
    h, w = img_h720.shape[:2]
    roi_h = min(h, 240)
    roi_w = min(w, 360)
    if roi_h < 180 or roi_w < 220:
        return None
    sub = img_h720[:roi_h, :roi_w]
    if float(sub.std()) < 8.0:
        return None

    # 1. 优先用小地图明亮圆盘连通域直接定圆心（对左挖孔 212 与标准 142 均一步精准命中）
    bright = ((sub[:, :, 0] >= 155) & (sub[:, :, 1] >= 140) & (sub[:, :, 2] >= 100)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel)
    n_cc, _, stats, centroids = cv2.connectedComponentsWithStats(opened)
    best_disk: tuple[float, float, float] | None = None
    for k in range(1, n_cc):
        x0, y0, cw, ch, area = (int(v) for v in stats[k])
        if area < 3000 or area > 35000:
            continue
        if cw < 70 or cw > 210 or ch < 70 or ch > 210:
            continue
        aspect = cw / max(1.0, float(ch))
        if not (0.72 <= aspect <= 1.38):
            continue
        cx, cy = float(centroids[k][0]), float(centroids[k][1])
        if 90.0 <= cx <= 290.0 and 95.0 <= cy <= 165.0:
            fill_ratio = float(area) / max(1.0, float(cw * ch))
            score = float(area) * fill_ratio
            if best_disk is None or score > best_disk[0]:
                best_disk = (score, cx, cy)
    if best_disk is not None:
        return (best_disk[1], best_disk[2])

    # 2. 兜底：若小地图圆盘与亮背景粘连，则直接在候选中心（优先 16:9 标准位与 K60 挖孔位）扫描环形亮区与视锥对比度
    mm = sub.astype(np.float32)
    candidates: list[tuple[float, float]] = [MINIMAP_CENTER]
    if is_wide_aspect(w, h):
        candidates.extend([(212.0, 129.0), (180.0, 129.0), (242.0, 129.0), (116.0, 129.0)])
        for gx in range(95, 291, 20):
            for gy in (110, 130, 150):
                candidates.append((float(gx), float(gy)))
    else:
        for gx in (122, 142, 162):
            for gy in (115, 129, 145):
                candidates.append((float(gx), float(gy)))

    best_eval: tuple[float, float, float] | None = None
    for cx, cy in candidates:
        if cx + MINIMAP_CONE_R_MAX >= roi_w or cy + MINIMAP_CONE_R_MAX >= roi_h:
            continue
        yaw, lift, vpx = _eval_minimap_cone_at(mm, cx, cy)
        if yaw is not None:
            sc = lift + min(1200, vpx) * 0.002
            if best_eval is None or sc > best_eval[0]:
                best_eval = (sc, cx, cy)
            if not is_wide_aspect(w, h) and (cx, cy) == MINIMAP_CENTER:
                return MINIMAP_CENTER
    if best_eval is not None:
        return (best_eval[1], best_eval[2])
    return None


def angle_diff_deg(target_deg: float, current_deg: float) -> float:
    """计算有符号最小夹角 ``target - current``，归一化到 ``(-180, +180]``。"""
    diff = (float(target_deg) - float(current_deg) + 180.0) % 360.0 - 180.0
    return 180.0 if diff <= -180.0 else diff


def detect_gift_icon(
    frame: np.ndarray | None,
    *,
    min_score: float = 0.48,
    min_dark_frac: float = 0.14,
) -> GiftDetection | None:
    """全屏检测 holo之家 / 乐园成员头顶的白色 🎁 礼物徽章。

    利用「白色高亮度低饱和礼物框 + 内部深色圆角衬底」双重特征，
    可稳定命中屏幕边缘半截图标，且完全免疫蓝色记事本等纯亮色 HUD 图标；
    在 20:9 挖孔屏下自动检测并重定位/扩大左上小地图屏蔽圆，杜绝挖孔小地图产生假 🎁。
    """
    img = _to_design_frame(frame)
    if img is None:
        return None
    orig_h, orig_w = frame.shape[:2] if isinstance(frame, np.ndarray) else (DESIGN_H, DESIGN_W)
    wide = is_wide_aspect(orig_w, orig_h)
    mm_masks: list[tuple[float, float, float, float]] = [(132.0, 128.0, 115.0, 115.0), (232.0, 206.0, 38.0, 38.0)]
    if wide:
        img_h720 = _to_height_scaled_frame(frame)
        w720 = float(img_h720.shape[1]) if img_h720 is not None else float(round(DESIGN_H * orig_w / max(1, orig_h)))
        x_scale = DESIGN_W / max(1.0, w720)
        det_mm = detect_minimap_center_h720(img_h720)
        if det_mm is not None:
            mcx_d = det_mm[0] * x_scale
            mcy_d = det_mm[1]
            mm_masks.append((mcx_d, mcy_d, 118.0 * x_scale, 118.0))
            mm_masks.append(((det_mm[0] + 92.0) * x_scale, mcy_d + 78.0, 42.0 * x_scale, 42.0))
        else:
            # 兜底覆盖 20:9 左挖孔 K60 小地图位 (212, 129) 与标准左位
            mm_masks.append((212.0 * x_scale, 129.0, 122.0 * x_scale, 120.0))
            mm_masks.append(((212.0 + 92.0) * x_scale, 206.0, 42.0 * x_scale, 42.0))

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    white = ((hsv[:, :, 2] >= 195) & (hsv[:, :, 1] <= 65)).astype(np.float32)

    y_top, y_bot = 108, 555
    sub = white[y_top:y_bot, :]
    if float(sub.max()) < 0.5:
        return None

    best: GiftDetection | None = None
    for scale, tpl in _GIFT_TEMPLATES.items():
        th, tw = tpl.shape[:2]
        if sub.shape[0] < th or sub.shape[1] < tw:
            continue
        res = cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)
        mm_h = min(res.shape[0], 265 - y_top)
        mm_w = min(res.shape[1], 340 if wide else 290)
        if mm_h > 0 and mm_w > 0:
            ry, rx = np.mgrid[0:mm_h, 0:mm_w]
            cx_grid = rx + (tw // 2)
            cy_grid = y_top + ry + (th // 2)
            blocked = np.zeros((mm_h, mm_w), dtype=bool)
            for mcx, mcy, rx_r, ry_r in mm_masks:
                blocked |= (((cx_grid - mcx) / max(1.0, rx_r)) ** 2 + ((cy_grid - mcy) / max(1.0, ry_r)) ** 2) <= 1.0
            res[:mm_h, :mm_w][blocked] = -1.0

        work = res
        for _ in range(3):
            _, max_val, _, max_loc = cv2.minMaxLoc(work)
            if max_val < min_score:
                break
            x0, y0 = int(max_loc[0]), y_top + int(max_loc[1])
            patch_v = hsv[y0 : y0 + th, x0 : x0 + tw, 2]
            dark_frac = float((patch_v < 135).mean()) if patch_v.size else 0.0
            if dark_frac >= min_dark_frac:
                cand = GiftDetection(
                    x=x0 + tw // 2,
                    y=y0 + th // 2,
                    score=float(max_val),
                    scale=float(scale),
                    dark_frac=dark_frac,
                )
                if best is None or cand.score > best.score:
                    best = cand
                break
            if work is res:
                work = res.copy()
            ry0 = max(0, max_loc[1] - th // 2)
            ry1 = min(work.shape[0], max_loc[1] + th // 2 + 1)
            rx0 = max(0, max_loc[0] - tw // 2)
            rx1 = min(work.shape[1], max_loc[0] + tw // 2 + 1)
            work[ry0:ry1, rx0:rx1] = -1.0
    return best


def estimate_minimap_camera_yaw(frame: np.ndarray | None) -> float | None:
    """从室外/电玩城左上角动态小地图的蓝白视锥估计当前镜头朝向角（度）。

    角度约定：``0°`` 朝北（小地图正上方），``+90°`` 朝东（右），``-90°`` 朝西（左）。
    按高度等比缩放到 ``H=720``（禁止把 20:9 横压成椭圆），在 ``x∈[90,290], y∈[95,165]`` 自动定位小地图中心。
    若画面无动态小地图或视锥对比度不足（如室内静态小地图/黑屏），返回 ``None``。
    """
    img = _to_height_scaled_frame(frame)
    if img is None:
        return None
    h, w = img.shape[:2]
    roi_h = min(h, 240)
    roi_w = min(w, 360 if is_wide_aspect(w, h) else 260)
    mm = img[:roi_h, :roi_w].astype(np.float32)
    if float(mm.std()) < 8.0:
        return None

    if not is_wide_aspect(w, h):
        # 16:9 优先采用标准圆心 (142, 129)，保持 100% 数学恒等
        yaw, _, _ = _eval_minimap_cone_at(mm, MINIMAP_CENTER[0], MINIMAP_CENTER[1])
        if yaw is not None:
            return yaw
        center_pt = detect_minimap_center_h720(img)
        if center_pt is None:
            return None
        yaw2, _, _ = _eval_minimap_cone_at(mm, center_pt[0], center_pt[1])
        return yaw2

    center_pt = detect_minimap_center_h720(img)
    if center_pt is not None:
        yaw, _, _ = _eval_minimap_cone_at(mm, center_pt[0], center_pt[1])
        if yaw is not None:
            return yaw
    # 若连通域受亮背景影响，尝试标准左位与 K60 左挖孔位
    for cx, cy in ((212.0, 129.0), MINIMAP_CENTER):
        if cx + MINIMAP_CONE_R_MAX < roi_w:
            yaw, _, _ = _eval_minimap_cone_at(mm, cx, cy)
            if yaw is not None:
                return yaw
    return None


def detect_arcade_palm_tree(frame: np.ndarray | None) -> float:
    """检测电玩城「夹萝卜机」退后到棕榈树位置时左侧前景树叶绿色像素占比（实机图 3 约 0.148，其余 < 0.01）。"""
    img = _to_design_frame(frame)
    if img is None:
        return 0.0
    orig_h, orig_w = frame.shape[:2] if isinstance(frame, np.ndarray) else (DESIGN_H, DESIGN_W)
    rx, ry, rw, rh = wide_roi(PALM_TREE_ROI, orig_w, orig_h, anchor="center")
    x, y, w, h = round(rx), round(ry), round(rw), round(rh)
    roi = img[max(0, y) : min(DESIGN_H, y + h), max(0, x) : min(DESIGN_W, x + w)]
    if roi.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    green = ((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 85) & (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 55)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, kernel)
    return float(green.mean())


def estimate_bg_motion(prev_frame: np.ndarray | None, curr_frame: np.ndarray | None) -> tuple[float, float] | None:
    """对比移动前后两帧的左右背景条带，返回 ``(mean_mad, min_ncc)``。

    若任一帧无效或为纯黑/过渡无纹理帧（``std < 3.0``），返回 ``None`` 以避免误判卡死。
    """
    f1 = _to_design_frame(prev_frame)
    f2 = _to_design_frame(curr_frame)
    if f1 is None or f2 is None:
        return None
    mads: list[float] = []
    nccs: list[float] = []
    for x, y, w, h in _BG_MOTION_STRIPS:
        g1 = cv2.cvtColor(f1[y : y + h : 2, x : x + w : 2], cv2.COLOR_BGR2GRAY).astype(np.float32)
        g2 = cv2.cvtColor(f2[y : y + h : 2, x : x + w : 2], cv2.COLOR_BGR2GRAY).astype(np.float32)
        s1, s2 = float(g1.std()), float(g2.std())
        if s1 < 3.0 or s2 < 3.0:
            return None
        mads.append(float(np.abs(g1 - g2).mean()))
        g1z = g1 - float(g1.mean())
        g2z = g2 - float(g2.mean())
        denom = float(np.linalg.norm(g1z) * np.linalg.norm(g2z))
        ncc = float(np.sum(g1z * g2z) / denom) if denom > 1e-6 else 1.0
        nccs.append(ncc)
    return float(np.mean(mads)), float(np.min(nccs))


def is_stuck_motion(
    prev_frame: np.ndarray | None,
    curr_frame: np.ndarray | None,
    *,
    max_mad: float = 6.5,
    min_ncc: float = 0.945,
) -> bool:
    """根据背景帧差与相关性判定刚刚一步移动是否被家具/墙体卡死。"""
    res = estimate_bg_motion(prev_frame, curr_frame)
    if res is None:
        return False
    mean_mad, lowest_ncc = res
    return mean_mad < max_mad and lowest_ncc > min_ncc


def _nav_sleep(nav: Any, seconds: float) -> None:
    sleep_fn = getattr(nav, "_sleep", None)
    if callable(sleep_fn):
        sleep_fn(seconds)


def _walk_step(
    nav: Any,
    dx: int,
    dy: int,
    hold_s: float = 0.4,
    *,
    settle_s: float | None = None,
) -> None:
    """兼容调用 ``nav._walk_step``，支持可选 ``settle_s`` 短停顿并在旧测试替身上自动回退。"""
    if settle_s is not None:
        try:
            nav._walk_step(dx, dy, hold_s, settle_s=settle_s)
            return
        except TypeError:
            pass
    nav._walk_step(dx, dy, hold_s)


def turn_camera(nav: Any, deg: float, *, settle_s: float = 0.25) -> None:
    """在 3D 乐园中水平旋转镜头（``deg > 0`` 向右转 / 顺时针，``deg < 0`` 向左转 / 逆时针）。

    兼容：
    - 若 ``nav`` 自身实现了 ``_turn_camera``（如定制或测试替身），优先调用；
    - Steam PC（``Win32Touch.move_mouse_relative``）：发相对鼠标位移；
    - MuMu / ADB 触控后端：在右半屏安全带执行水平拖拽（``try...finally`` 保证抬指）。
    """
    if abs(deg) < 1.0:
        return
    custom = getattr(nav, "_turn_camera", None)
    if callable(custom):
        custom(float(deg))
        return

    touch = getattr(nav, "touch", None)
    if touch is None:
        return

    move_rel = getattr(touch, "move_mouse_relative", None)
    if callable(move_rel):
        total_counts = int(round(float(deg) * PC_COUNTS_PER_DEG))
        if total_counts != 0:
            steps = max(5, min(24, abs(total_counts) // 12))
            move_rel(total_counts, 0, steps=steps, interval_s=0.012)
        _nav_sleep(nav, settle_s)
        return

    source = getattr(nav, "source", None)
    w, h = getattr(source, "size", (DESIGN_W, DESIGN_H))
    w, h = int(w), int(h)
    wide = is_wide_aspect(w, h)
    # 触控滑动位移按高度等比 h / 720.0（严禁乘 w / 1280.0 放大 1.25×），宽屏下调灵敏度防过冲
    scale_h = h / float(DESIGN_H)
    px_per_deg = TOUCH_PX_PER_DEG_WIDE if wide else TOUCH_PX_PER_DEG
    rem_px = float(deg) * px_per_deg
    cam_x_min = round(w * 0.45) if wide else round(TOUCH_CAM_X_MIN * scale_h)
    cam_x_max = round(w * 0.89) if wide else round(TOUCH_CAM_X_MAX * scale_h)
    y0 = round(TOUCH_CAM_Y * scale_h)
    # 大角度拆成多段安全区拖拽，防止单次划出右半屏安全带
    max_stroke = 280.0
    while abs(rem_px) >= 4.0:
        stroke_d = max(-max_stroke, min(max_stroke, rem_px))
        rem_px -= stroke_d
        stroke_px = stroke_d * scale_h
        if stroke_px < 0:
            x0 = round(w * 0.78) if wide else round(960.0 * scale_h)
            x1 = max(cam_x_min, round(x0 + stroke_px))
        else:
            x0 = round(w * 0.54) if wide else round(680.0 * scale_h)
            x1 = min(cam_x_max, round(x0 + stroke_px))
        steps = max(8, min(18, int(abs(stroke_d) // 16)))
        try:
            touch.down(POINTER_FINGER, x0, y0)
            touch.flush()
            _nav_sleep(nav, 0.03)
            for idx in range(1, steps + 1):
                nx = round(x0 + (x1 - x0) * idx / steps)
                touch.move(POINTER_FINGER, nx, y0)
                touch.flush()
                _nav_sleep(nav, 0.015)
        finally:
            touch.up(POINTER_FINGER)
            touch.flush()
        _nav_sleep(nav, 0.08)
    _nav_sleep(nav, settle_s)


def turn_camera_to_yaw(
    nav: Any,
    target_yaw: float,
    *,
    tol_deg: float = 7.0,
    max_iters: int = 5,
    fallback_deg: float | None = None,
    stop_if: Callable[[], bool] | None = None,
) -> bool:
    """利用室外/电玩城动态小地图视锥进行闭环转向（含在线灵敏度与方向自校准）。

    若提供了 ``stop_if``，每转一次镜头并 ``nav.look()`` 后立即检测，命中即早停返回 ``True``；
    若当前画面无法读取小地图视锥且提供了 ``fallback_deg``，则回退到开环 ``turn_camera``。
    """
    if stop_if is not None and stop_if():
        return True
    yaw = estimate_minimap_camera_yaw(getattr(nav, "_frame", None))
    if yaw is None:
        if fallback_deg is not None:
            turn_camera(nav, fallback_deg)
            nav.look(still_ok=True)
            if stop_if is not None and stop_if():
                return True
        return False

    gain = 1.0
    sign = 1.0
    sign_flipped = False
    for _ in range(max_iters):
        if getattr(nav, "stop", None) is not None and nav.stop.is_set():
            return False
        if stop_if is not None and stop_if():
            return True
        err = angle_diff_deg(target_yaw, yaw)
        if abs(err) <= tol_deg:
            return True
        cmd = max(-65.0, min(65.0, err * gain * sign))
        if abs(cmd) < 6.0:
            cmd = math.copysign(6.0, cmd)
        turn_camera(nav, cmd, settle_s=0.22)
        nav.look(still_ok=True)
        if stop_if is not None and stop_if():
            return True
        new_yaw = estimate_minimap_camera_yaw(getattr(nav, "_frame", None))
        if new_yaw is None:
            return False
        actual = angle_diff_deg(new_yaw, yaw)
        if abs(actual) >= 8.0 and abs(cmd) >= 8.0:
            expected_dir = cmd * sign
            if actual * expected_dir < 0 and not sign_flipped:
                sign = -sign
                sign_flipped = True
                logger.info("乐园转向：检测到镜头水平方向相反，已自动翻转转向极性")
            elif actual * expected_dir > 0:
                ratio = abs(cmd) / max(4.0, abs(actual))
                gain = max(0.35, min(2.4, 0.55 * gain + 0.45 * ratio))
        yaw = new_yaw
    return abs(angle_diff_deg(target_yaw, yaw)) <= tol_deg * 1.4


def jump(nav: Any, *, settle_s: float = 0.28) -> None:
    """在 3D 乐园中跳跃一次（PC 按 Space，移动端按右锚点右下跳跃键）。"""
    custom = getattr(nav, "_jump", None)
    if callable(custom):
        custom()
        return
    touch = getattr(nav, "touch", None)
    if touch is None:
        return
    hold_keys = getattr(touch, "hold_keys", None)
    if callable(hold_keys):
        hold_keys([VK_SPACE], 0.12)
        _nav_sleep(nav, settle_s)
        return
    tap_fn = getattr(nav, "tap", None)
    if callable(tap_fn):
        frame = getattr(nav, "_frame", None)
        if isinstance(frame, np.ndarray) and frame.size > 0:
            sw, sh = int(frame.shape[1]), int(frame.shape[0])
        else:
            source = getattr(nav, "source", None)
            sw, sh = getattr(source, "size", (DESIGN_W, DESIGN_H))
        jump_pt = wide_point(BTN_PARK_JUMP, int(sw), int(sh), anchor="right")
        tap_fn(jump_pt, "乐园·跳跃")
        _nav_sleep(nav, settle_s)


def _run_unstuck_maneuver(
    nav: Any,
    check_pill: Callable[[list[Any]], Any | None],
    attempt: int,
) -> Any | None:
    """BGI 风格家具/墙体脱困动作序列（左右交替绕障 + 跳跃），跳跃与每子步后均立即复查交互气泡。"""
    mode = attempt % 4
    logger.info("holo之家：检测到疑似被家具/墙体阻挡，执行脱困动作 #%d", mode + 1)
    if mode == 0:
        seq = [(0, 70, 0.25), (-85, 0, 0.40), (0, -75, 0.40)]
    elif mode == 1:
        seq = [(0, 70, 0.25), (85, 0, 0.40), (0, -75, 0.40)]
    elif mode == 2:
        jump(nav, settle_s=0.12)
        _, items = nav.look()
        pill = check_pill(items)
        if pill is not None:
            return pill
        seq = [(-65, -65, 0.40)]
    else:
        jump(nav, settle_s=0.12)
        _, items = nav.look()
        pill = check_pill(items)
        if pill is not None:
            return pill
        seq = [(65, -65, 0.40)]

    for dx, dy, hs in seq:
        if getattr(nav, "stop", None) is not None and nav.stop.is_set():
            return None
        nav._walk_step(dx, dy, hs)
        _, items = nav.look()
        pill = check_pill(items)
        if pill is not None:
            return pill
    return None


def walk_holo_home_to_gift(
    nav: Any,
    check_pill: Callable[[list[Any]], Any | None],
    *,
    max_cycles: int = 24,
) -> Any | None:
    """holo之家领礼物闭环状态机（SEARCH -> ALIGN -> APPROACH -> INERTIA -> UNSTUCK）。

    1. 全屏检测成员头顶白色 🎁 礼物徽章（彻底摆脱窄 ROI 与单字名漏检）。
    2. 视野内未见 🎁 时原地同向等步长扫描 360°（先向左扫客厅，无 180° 折返误差，绝不盲冲右墙/楼梯）。
    3. 发现 🎁 后按横向偏移比例转动视角居中（在线自校准转向增益），再短步逼近。
    4. 走近最后 1~2 步若居中 🎁 因近距透视向上移出视野顶部，先往前惯性续走最多 2 步，避免把眼前目标甩丢。
    5. 结合背景条带帧差检测撞桌/卡沙发，自动触发微退 + 左右交替绕障 + 跳跃脱困。
    """
    # 先小角度左探（0°~-63° 精扫偏左客厅），再小幅右探，最后全景扫描；避免首刀猛甩把略偏左的 🎁 甩出视野
    search_sweep = (-18.0, -20.0, -25.0, 80.0, 25.0, -45.0, -45.0, -45.0, -45.0, -45.0)
    search_idx = 0
    cam_gain = 1.0
    cam_sign = 1.0
    sign_flipped = False
    pure_align_streak = 0
    stuck_streak = 0
    unstuck_idx = 0
    close_gift_inertia = 0
    turn_no_resp_streak = 0

    _, items = nav.look()
    pill = check_pill(items)
    if pill is not None:
        return pill

    # 落地首检：若首帧尚未渲染出 🎁 图标，短暂等待 0.45s 复检一次（防传送淡入/图标晚出导致误启动扫描）
    if detect_gift_icon(getattr(nav, "_frame", None)) is None:
        _nav_sleep(nav, 0.45)
        _, items = nav.look()
        pill = check_pill(items)
        if pill is not None:
            return pill

    for _ in range(max_cycles):
        if getattr(nav, "stop", None) is not None and nav.stop.is_set():
            return None

        frame = getattr(nav, "_frame", None)
        gift = detect_gift_icon(frame)

        if gift is None:
            pure_align_streak = 0
            # 近距居中 🎁 刚向上移出视野时，先往前惯性续走最多 2 步，避免立刻转镜头甩丢眼前目标
            if close_gift_inertia > 0:
                close_gift_inertia -= 1
                logger.debug("holo之家：居中 🎁 近距消失于视野，执行惯性续走（剩余 %d 步）", close_gift_inertia)
                before = frame
                _walk_step(nav, 0, -70, 0.38, settle_s=0.15)
                _, items = nav.look()
                pill = check_pill(items)
                if pill is not None:
                    return pill
                if detect_gift_icon(getattr(nav, "_frame", None)) is not None:
                    continue
                if is_stuck_motion(before, getattr(nav, "_frame", None)):
                    close_gift_inertia = 0
                    pill = _run_unstuck_maneuver(nav, check_pill, unstuck_idx)
                    unstuck_idx += 1
                    if pill is not None:
                        return pill
                continue

            if search_idx < len(search_sweep):
                turn_deg = search_sweep[search_idx] * cam_sign
                search_idx += 1
                logger.debug("holo之家：未见礼物图标，原地转视角扫描 %.0f° (%d/%d)", turn_deg, search_idx, len(search_sweep))
                before_turn = frame
                turn_camera(nav, turn_deg, settle_s=0.25)
                _, items = nav.look()
                pill = check_pill(items)
                if pill is not None:
                    return pill
                if is_stuck_motion(before_turn, getattr(nav, "_frame", None)):
                    turn_no_resp_streak += 1
                    if turn_no_resp_streak in (2, 4):
                        logger.warning(
                            "holo之家：镜头转向 %.0f° 后画面几乎无变化（连续 %d 次），请检查 3D 锁鼠状态或转向灵敏度",
                            turn_deg,
                            turn_no_resp_streak,
                        )
                else:
                    turn_no_resp_streak = 0
                continue

            # 扫满一圈仍未见 🎁（可能被大立柱/沙发挡住视线）：前移一小步或绕开再重扫
            search_idx = 0
            before = frame
            nav._walk_step(0, -75, 0.45)
            _, items = nav.look()
            pill = check_pill(items)
            if pill is not None:
                return pill
            if is_stuck_motion(before, getattr(nav, "_frame", None)):
                pill = _run_unstuck_maneuver(nav, check_pill, unstuck_idx)
                unstuck_idx += 1
                if pill is not None:
                    return pill
            continue

        # 发现 🎁 图标！
        search_idx = 0
        turn_no_resp_streak = 0
        err_x = gift.x - (DESIGN_W // 2)

        # 若 🎁 已居中且明显处于近距/偏顶状态，提前预置惯性续走标记
        if abs(err_x) <= 130 and (gift.y <= 230 or gift.scale >= 1.10):
            close_gift_inertia = 2

        # 对中死区区分远近距：远距保持 ±85px 精准对准，中近距放宽至 ±135px 直接纯直走避免反复停顿画龙
        align_tol = 135 if (gift.y >= 210 or gift.scale >= 1.0) else 85

        # 偏差较大且未陷入连续空转：先旋转镜头把 🎁 对准屏幕中线
        if abs(err_x) > align_tol and pure_align_streak < 3:
            raw_deg = max(-38.0, min(38.0, (err_x / 16.0) * cam_gain))
            if abs(raw_deg) < 8.0:
                raw_deg = math.copysign(8.0, raw_deg)
            cmd_deg = raw_deg * cam_sign
            logger.debug("holo之家：锁定 🎁(%d,%d, score=%.2f)，转视角 %.1f° 对中", gift.x, gift.y, gift.score, cmd_deg)
            turn_camera(nav, cmd_deg, settle_s=0.24)
            _, items = nav.look()
            pill = check_pill(items)
            if pill is not None:
                return pill
            pure_align_streak += 1

            after_gift = detect_gift_icon(getattr(nav, "_frame", None))
            if after_gift is not None and abs(raw_deg) >= 9.0:
                # 正常镜头向右转(+raw_deg) 时，画面内目标应向左移(dx < 0)
                expected_dx = -raw_deg * 16.0
                actual_dx = float(after_gift.x - gift.x)
                if actual_dx * expected_dx < 0 and abs(actual_dx) >= 45.0 and not sign_flipped:
                    cam_sign = -cam_sign
                    sign_flipped = True
                    logger.info("holo之家：检测到镜头水平方向相反，已自动翻转转向极性")
                elif (
                    actual_dx * expected_dx > 0
                    and abs(actual_dx) >= 25.0
                    and gift.y < 220
                    and gift.scale < 1.05
                ):
                    # 仅在较远距更新 cam_gain，避免近距大视差污染增益导致左右乒乓
                    ratio = abs(expected_dx) / max(20.0, abs(actual_dx))
                    cam_gain = max(0.45, min(2.2, 0.55 * cam_gain + 0.45 * ratio))
            elif after_gift is None:
                # 转过头把 🎁 甩出画面：先回调一半并收敛增益，仍未见则再补回调另一半回到原朝向就地找回
                close_gift_inertia = 0
                cam_gain = max(0.45, cam_gain * 0.7)
                turn_camera(nav, -cmd_deg * 0.5, settle_s=0.22)
                _, items = nav.look()
                pill = check_pill(items)
                if pill is not None:
                    return pill
                if detect_gift_icon(getattr(nav, "_frame", None)) is None:
                    turn_camera(nav, -cmd_deg * 0.5, settle_s=0.22)
                    _, items = nav.look()
                    pill = check_pill(items)
                    if pill is not None:
                        return pill
            continue

        # 已对中：彻底取消 A/D 斜走，将远/中/近距纯直走拆为 <= 0.40s 短步进，每短步后立刻检交互气泡早停点击
        pure_align_streak = 0
        if abs(err_x) <= 135:
            close_gift_inertia = 2
        else:
            close_gift_inertia = 0
        if gift.y < 195 and gift.scale < 1.0:
            total_hold_s, walk_settle_s = 1.20, 0.12
        elif gift.y < 240 and gift.scale < 1.15:
            total_hold_s, walk_settle_s = 0.80, 0.14
        else:
            total_hold_s, walk_settle_s = 0.40, 0.16
        n_sub = max(1, math.ceil(total_hold_s / 0.40))
        sub_hold_s = min(0.40, total_hold_s / float(n_sub))
        before = frame
        for _sub_i in range(n_sub):
            if getattr(nav, "stop", None) is not None and nav.stop.is_set():
                return None
            _walk_step(nav, 0, -75, sub_hold_s, settle_s=walk_settle_s)
            _, items = nav.look()
            pill = check_pill(items)
            if pill is not None:
                return pill
            if is_stuck_motion(before, getattr(nav, "_frame", None)):
                break
            before = getattr(nav, "_frame", None)

        if is_stuck_motion(frame, getattr(nav, "_frame", None)):
            stuck_streak += 1
            if stuck_streak >= 2:
                close_gift_inertia = 0
                pill = _run_unstuck_maneuver(nav, check_pill, unstuck_idx)
                unstuck_idx += 1
                stuck_streak = 0
                if pill is not None:
                    return pill
        else:
            stuck_streak = 0

    return None


class CapsuleNavController:
    """电玩城「扭蛋明猩」三机位步进寻路控制器。

    - Stage 1（1 号机）：传送扭蛋明猩后直接直走靠近正前方机台（最多 3 步或卡死 2 步 -> ``front_done``）。
    - Stage 2（2 号机）：重新传送回扭蛋明猩标准出生点后，不再原地后退，直接左转视角 25° 对准左旁机台（动态小地图视锥闭环，无小地图则开环）-> 纯直走逼近（最多 5 步 -> ``left_done``）。
    - Stage 3（3 号机，经「夹萝卜机」传送）：直线退后最多 2 步至棕榈树/银色地界线 -> 向右平推寻背侧按钮（第 6 步轻度前探容错）。
    """

    def __init__(self) -> None:
        self.stage: str = "front"
        self.stage_steps: int = 0
        self.total_walk_steps: int = 0
        self.spawn_yaw: float | None = None
        self.turned_left: bool = False
        self.stuck_streak: int = 0
        self.last_frame: np.ndarray | None = None
        self.adjust_toggle: int = 0

    def reset_for_gacha(self, frame: np.ndarray | None) -> None:
        self.stage = "front"
        self.stage_steps = 0
        self.spawn_yaw = estimate_minimap_camera_yaw(frame)
        self.turned_left = False
        self.stuck_streak = 0
        self.last_frame = frame

    def reset_for_left_machine(self, frame: np.ndarray | None) -> None:
        """重新传送回扭蛋明猩标准出生点后启动方案 2（不再原地后退，直接左转 25° 对准 2 号机前进）。"""
        self.stage = "left_turn"
        self.stage_steps = 0
        self.spawn_yaw = estimate_minimap_camera_yaw(frame)
        self.turned_left = False
        self.stuck_streak = 0
        self.last_frame = frame

    def reset_for_claw_backup(self, frame: np.ndarray | None) -> None:
        self.stage = "claw_back"
        self.stage_steps = 0
        self.stuck_streak = 0
        self.last_frame = frame
        self.adjust_toggle = 0

    @property
    def front_stage_exhausted(self) -> bool:
        return self.stage == "front_done"

    @property
    def left_stage_exhausted(self) -> bool:
        return self.stage == "left_done"

    @property
    def gacha_stages_exhausted(self) -> bool:
        return self.stage == "left_done"

    @property
    def claw_stage_exhausted(self) -> bool:
        return self.stage == "claw_done"

    def step(self, nav: Any, *, stop_if: Callable[[], bool] | None = None) -> bool:
        """执行 1 个原子寻路动作（绝不递归连走）；返回 True 表示本轮推进了寻路，False 表示当前阶段策略已耗尽。"""
        curr = getattr(nav, "_frame", None)
        if self.stage == "front":
            if self.spawn_yaw is None:
                self.spawn_yaw = estimate_minimap_camera_yaw(curr)
            if self.stage_steps > 0 and is_stuck_motion(self.last_frame, curr):
                self.stuck_streak += 1
            else:
                self.stuck_streak = 0
            # 正前方走满 3 步或连续 2 步顶到 1 号机底座仍未出按钮 -> 结束方案 1，交由外层重传重置位置后启动方案 2
            if self.stage_steps >= 3 or self.stuck_streak >= 2:
                self.stage = "front_done"
                return False
            self.last_frame = curr
            _walk_step(nav, 0, -75, 0.40)
            self.stage_steps += 1
            self.total_walk_steps += 1
            return True

        if self.stage == "left_turn":
            if self.spawn_yaw is None:
                self.spawn_yaw = estimate_minimap_camera_yaw(curr)
            self.turned_left = True
            # 标准出生点直接向左转视角约 25° 对准旁边 2 号机器（每转一次即检 stop_if 早停）
            if self.spawn_yaw is not None:
                target_yaw = angle_diff_deg(self.spawn_yaw - 25.0, 0.0)
                logger.info("扭蛋明猩：小地图视锥闭环左转 25°（%.1f° -> %.1f°）对准 2 号机", self.spawn_yaw, target_yaw)
                turn_camera_to_yaw(nav, target_yaw, tol_deg=6.5, max_iters=4, fallback_deg=-25.0, stop_if=stop_if)
            else:
                logger.info("扭蛋明猩：左转视角 25° 对准 2 号机")
                turn_camera(nav, -25.0, settle_s=0.25)
                nav.look(still_ok=True)
            self.stage = "left_approach"
            self.stage_steps = 0
            self.stuck_streak = 0
            self.last_frame = getattr(nav, "_frame", None)
            return True

        if self.stage == "left_approach":
            if self.stage_steps > 0 and is_stuck_motion(self.last_frame, curr):
                self.stuck_streak += 1
            else:
                self.stuck_streak = 0
            if self.stage_steps >= 5 or self.stuck_streak >= 3:
                self.stage = "left_done"
                return False
            self.last_frame = curr
            if self.stuck_streak == 2:
                # 稍微被灰箱子挡住时左斜绕一步再继续前进
                _walk_step(nav, -70, -45, 0.40)
            else:
                _walk_step(nav, 0, -75, 0.40)
            self.stage_steps += 1
            self.total_walk_steps += 1
            return True

        if self.stage == "claw_back":
            tree_green = detect_arcade_palm_tree(curr)
            stuck = self.stage_steps > 0 and is_stuck_motion(self.last_frame, curr)
            if stuck:
                self.stuck_streak += 1
            else:
                self.stuck_streak = 0
            # 硬上限严格最多后退 2 步；切换至 claw_right 后立即返回外层检测交互气泡，严禁递归连走两步
            if (self.stage_steps >= 1 and tree_green >= 0.055) or self.stage_steps >= 2 or self.stuck_streak >= 2:
                logger.info(
                    "扭蛋明猩(3号机)：已退后至棕榈树/地界附近（步数=%d, 树叶占比=%.3f），改为向右直行寻按钮",
                    self.stage_steps,
                    tree_green,
                )
                self.stage = "claw_right"
                self.stage_steps = 0
                self.stuck_streak = 0
                self.last_frame = curr
                return True
            self.last_frame = curr
            _walk_step(nav, 0, 80, 0.40)
            self.stage_steps += 1
            self.total_walk_steps += 1
            return True

        if self.stage == "claw_right":
            if self.stage_steps > 0 and is_stuck_motion(self.last_frame, curr):
                self.stuck_streak += 1
            else:
                self.stuck_streak = 0
            if self.stage_steps >= 8 or self.stuck_streak >= 3:
                self.stage = "claw_done"
                return False
            self.last_frame = curr
            if self.stuck_streak == 2:
                # 向右途中擦到灰箱/台阶边缘时微退或微前调一步，下一拍继续向右
                dy_adj = 60 if self.adjust_toggle % 2 == 0 else -55
                self.adjust_toggle += 1
                _walk_step(nav, 35, dy_adj, 0.30)
            elif self.stage_steps == 5:
                # 若纯向右 5 步仍未触发（可能退得略深半步），第 6 步向右前方轻探微调纵深
                _walk_step(nav, 35, -55, 0.30)
            else:
                _walk_step(nav, 85, 0, 0.42)
            self.stage_steps += 1
            self.total_walk_steps += 1
            return True

        return False
