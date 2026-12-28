"""HoloDreams-Auto 宣传片高清封面生成器（1920x1080 16:9，兼顾 B站 / YouTube 移动端小图高辨识度）。

用法：
    python promo/build_cover.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PROMO_DIR = ROOT / "promo"
ASSETS_DIR = PROMO_DIR / "assets"
DATA_DIR = ROOT / "data"
OUT_COVER = PROMO_DIR / "HoloDreams-Auto_Cover.png"
OUT_THUMB_CHECK = PROMO_DIR / "previews" / "cover_mobile_thumb.png"

W, H = 1920, 1080

COL_CYAN = (39, 199, 255)
COL_SKY = (0, 132, 232)
COL_PINK = (255, 88, 168)
COL_GOLD = (255, 214, 68)
COL_EMERALD = (34, 218, 142)
COL_NAVY = (8, 18, 44)


def _font(size: int, kind: str = "zh_bold") -> ImageFont.FreeTypeFont:
    cands = {
        "zh_bold": [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf"],
        "zh": [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"],
        "en_bold": [r"C:\Windows\Fonts\bahnschrift.ttf", r"C:\Windows\Fonts\segoeuib.ttf"],
    }[kind]
    for p in cands:
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.truetype(cands[-1], size)


def _gradient_text_layer(
    size: tuple[int, int],
    pos: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    top_rgb: tuple[int, int, int],
    bot_rgb: tuple[int, int, int],
    stroke_w: int = 12,
    stroke_col: tuple[int, int, int, int] = (7, 16, 42, 255),
    glow_col: tuple[int, int, int] | None = None,
    glow_alpha: int = 130,
    shadow_offset: tuple[int, int] = (0, 10),
) -> Image.Image:
    """绘制带柔光外发光 + 厚描边 + 纵向渐变填充的高冲击力封面大字。"""
    w, h = size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dummy = ImageDraw.Draw(layer)
    bbox = dummy.textbbox(pos, text, font=font, stroke_width=stroke_w)
    x0, y0, x1, y1 = max(0, bbox[0] - 32), max(0, bbox[1] - 32), min(w, bbox[2] + 32), min(h, bbox[3] + 32)

    # 1. 外发光层
    if glow_col is not None:
        gl = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        gd = ImageDraw.Draw(gl)
        gd.text(pos, text, font=font, fill=(*glow_col, glow_alpha), stroke_width=stroke_w + 6, stroke_fill=(*glow_col, glow_alpha))
        gl = gl.filter(ImageFilter.GaussianBlur(18))
        layer.alpha_composite(gl)

    # 2. 硬朗立体投影
    sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh)
    sd.text((pos[0] + shadow_offset[0], pos[1] + shadow_offset[1]), text, font=font, fill=(3, 8, 24, 215), stroke_width=stroke_w + 2, stroke_fill=(3, 8, 24, 215))
    sh = sh.filter(ImageFilter.GaussianBlur(8))
    layer.alpha_composite(sh)

    # 3. 粗描边底
    st = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(st).text(pos, text, font=font, fill=stroke_col, stroke_width=stroke_w, stroke_fill=stroke_col)
    layer.alpha_composite(st)

    # 4. 纵向渐变文字主体
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).text(pos, text, font=font, fill=255)
    tb = dummy.textbbox(pos, text, font=font)
    ty0, ty1 = max(0, tb[1]), max(tb[1] + 1, tb[3])
    grad_arr = np.zeros((h, w, 4), dtype=np.uint8)
    ys = np.clip((np.arange(h, dtype=np.float32) - ty0) / float(ty1 - ty0), 0.0, 1.0)[:, None]
    for c in range(3):
        grad_arr[:, :, c] = np.clip(top_rgb[c] * (1.0 - ys) + bot_rgb[c] * ys, 0, 255).astype(np.uint8)
    grad_arr[:, :, 3] = np.asarray(mask, dtype=np.uint8)
    layer.alpha_composite(Image.fromarray(grad_arr, mode="RGBA"))
    return layer


def _tilted_card(
    img: Image.Image,
    target_w: int,
    target_h: int,
    angle_deg: float,
    border_rgb: tuple[int, int, int],
    border_w: int = 8,
    radius: int = 28,
) -> Image.Image:
    """生成带阴影、白+霓虹双描边的斜角 3D 展示卡片（RGBA）。"""
    pad = 48
    cw, ch = target_w, target_h
    card = Image.new("RGBA", (cw + pad * 2, ch + pad * 2), (0, 0, 0, 0))

    # 投影
    sh = Image.new("RGBA", card.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle(
        (pad + 6, pad + 14, pad + cw + 6, pad + ch + 14),
        radius=radius + 6,
        fill=(3, 10, 28, 185),
    )
    sh = sh.filter(ImageFilter.GaussianBlur(16))
    card.alpha_composite(sh)

    # 霓虹外光边
    gl = Image.new("RGBA", card.size, (0, 0, 0, 0))
    ImageDraw.Draw(gl).rounded_rectangle(
        (pad - 3, pad - 3, pad + cw + 3, pad + ch + 3),
        radius=radius + 3,
        outline=(*border_rgb, 210),
        width=border_w + 4,
    )
    gl = gl.filter(ImageFilter.GaussianBlur(8))
    card.alpha_composite(gl)

    # 裁剪圆角主图
    src = img.convert("RGB")
    src = ImageEnhance.Contrast(src).enhance(1.06)
    src = ImageEnhance.Color(src).enhance(1.10)
    resized = src.resize((cw, ch), Image.Resampling.LANCZOS).convert("RGBA")
    mask = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, cw - 1, ch - 1), radius=radius, fill=255)
    card.paste(resized, (pad, pad), mask)

    # 双层亮框（外霓虹 + 内白边）
    bd = Image.new("RGBA", card.size, (0, 0, 0, 0))
    bdd = ImageDraw.Draw(bd)
    bdd.rounded_rectangle((pad, pad, pad + cw, pad + ch), radius=radius, outline=(*border_rgb, 255), width=border_w)
    bdd.rounded_rectangle((pad + 4, pad + 4, pad + cw - 4, pad + ch - 4), radius=max(6, radius - 4), outline=(255, 255, 255, 200), width=2)
    card.alpha_composite(bd)

    if abs(angle_deg) > 0.01:
        card = card.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    return card


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
    outline: tuple[int, int, int, int],
    text_fill: tuple[int, int, int, int] = (255, 255, 255, 255),
    pad_x: int = 28,
    pad_y: int = 14,
    dot_col: tuple[int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    dot_space = 26 if dot_col is not None else 0
    pw = tw + pad_x * 2 + dot_space
    ph = th + pad_y * 2
    x0, y0, x1, y1 = x, y, x + pw, y + ph
    draw.rounded_rectangle((x0, y0, x1, y1), radius=ph // 2, fill=fill, outline=outline, width=3)
    if dot_col is not None:
        dx = x0 + pad_x + 7
        dy = (y0 + y1) // 2
        draw.ellipse((dx - 8, dy - 8, dx + 8, dy + 8), fill=(*dot_col, 255))
    tx = x0 + pad_x + dot_space - bbox[0]
    ty = y0 + (ph - th) // 2 - bbox[1]
    draw.text((tx, ty), text, font=font, fill=text_fill)
    return (x0, y0, x1, y1)


def build_cover() -> Path:
    # 1. 明亮梦乐园蓝天城堡底图 + 左侧电影暗角渐变（保证左侧大字极高对比度）
    park_raw = Image.open(DATA_DIR / "live_now.png").convert("RGB")
    park = park_raw.crop((0, 0, park_raw.width, int(park_raw.height * 0.84)))
    bg = park.resize((W, H), Image.Resampling.LANCZOS)
    bg = ImageEnhance.Color(bg).enhance(1.18)
    bg = bg.filter(ImageFilter.GaussianBlur(2.6))

    bg_arr = np.asarray(bg, dtype=np.float32)
    xs = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]

    # 左侧深空蓝渐变遮罩（x=0 处 84% 压暗，x=0.68 处降至 34% 透出明亮城堡与偶像）
    left_dark = np.clip(0.84 - 0.56 * np.clip(xs / 0.72, 0.0, 1.0) ** 1.15, 0.28, 0.86)
    # 顶部与底部轻微电影暗边
    edge_dark = 0.14 * np.clip((ys - 0.78) / 0.22, 0.0, 1.0) + 0.10 * np.clip((0.12 - ys) / 0.12, 0.0, 1.0)
    dark = np.clip(left_dark + edge_dark, 0.0, 0.90)[:, :, None]

    navy_grad = np.zeros((H, W, 3), dtype=np.float32)
    navy_grad[:, :, 0] = 6.0 + 18.0 * ys
    navy_grad[:, :, 1] = 14.0 + 22.0 * (1.0 - xs)
    navy_grad[:, :, 2] = 40.0 + 44.0 * (1.0 - xs * 0.4)
    comp = bg_arr * (1.0 - dark) + navy_grad * dark

    # 右中放射青/粉偶像光晕（增加舞台氛围感）
    r_cyan = np.hypot((xs - 0.72) * 1.4, ys - 0.48)
    r_pink = np.hypot((xs - 0.46) * 1.3, ys - 0.80)
    comp += np.exp(-r_cyan * r_cyan * 5.2)[:, :, None] * np.array([20.0, 125.0, 185.0]) * 0.48
    comp += np.exp(-r_pink * r_pink * 6.5)[:, :, None] * np.array([185.0, 48.0, 130.0]) * 0.34

    canvas = Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    # 2. 动感斜向光束与 6 轨音游透视霓虹光带（贯穿画面中后景）
    fx = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fxd = ImageDraw.Draw(fx)

    # 动感速度线（右向发散，增强视觉张力）
    origin_x, origin_y = 1360, 520
    for i in range(28):
        ang = -math.pi * 0.95 + i * (math.pi * 1.9 / 28.0)
        r0 = 260 + (i % 3) * 90
        r1 = 1550
        p0 = (origin_x + math.cos(ang) * r0, origin_y + math.sin(ang) * r0)
        p1 = (origin_x + math.cos(ang) * r1, origin_y + math.sin(ang) * r1)
        col = COL_CYAN if i % 2 == 0 else COL_PINK
        fxd.line((p0, p1), fill=(*col, 32 if i % 3 else 52), width=3 if i % 3 else 5)

    # 装饰性背景音游跑道光带（左下向右上微倾）
    for lane in range(7):
        x_bot = 820 + lane * 140
        x_top = 1140 + lane * 68
        fxd.line((x_top, 40, x_bot, H), fill=(39, 199, 255, 58 if lane in (0, 6) else 26), width=3 if lane in (0, 6) else 2)

    # 漂浮三角与星芒
    rng_pts = [
        (98, 92, 16, COL_CYAN), (860, 118, 22, COL_PINK), (1055, 220, 14, COL_GOLD),
        (930, 880, 18, COL_CYAN), (1835, 195, 20, COL_PINK), (1820, 845, 16, COL_GOLD),
        (520, 82, 13, COL_CYAN), (1260, 74, 15, COL_EMERALD), (760, 995, 14, COL_PINK),
    ]
    for sx, sy, sr, scol in rng_pts:
        fxd.line((sx - sr, sy, sx + sr, sy), fill=(*scol, 210), width=3)
        fxd.line((sx, sy - sr, sx, sy + sr), fill=(*scol, 210), width=3)
        fxd.ellipse((sx - 4, sy - 4, sx + 4, sy + 4), fill=(255, 255, 255, 240))
    canvas.alpha_composite(fx)

    # 3. 右侧多层 3D 倾斜实机视觉拼贴（主视觉重心！）
    img_unit = Image.open(DATA_DIR / "live_probe_unit_confirm.png")
    img_aps = Image.open(ASSETS_DIR / "aps_sss_done.png")
    img_cover = Image.open(DATA_DIR / "live_probe_song_select.png")
    img_map = Image.open(ASSETS_DIR / "map_high_low.jpg")

    # 底层右上卡：星街 GHOST 选曲页（S+2 视觉氛围）
    c_top = _tilted_card(img_cover, 560, 315, angle_deg=-6.5, border_rgb=COL_PINK, border_w=6, radius=24)
    canvas.alpha_composite(c_top, (1285, 54))

    # 底层右下卡：电玩巨蛋城 MAP 自动寻路
    c_bot = _tilted_card(img_map, 480, 270, angle_deg=5.5, border_rgb=COL_GOLD, border_w=6, radius=22)
    canvas.alpha_composite(c_bot, (1335, 675))

    # 主 C 位大图卡：樱巫女 + 星街编队确认（带高亮青边，极具二次元吸引力！）
    c_main = _tilted_card(img_unit, 745, 420, angle_deg=-2.5, border_rgb=COL_CYAN, border_w=8, radius=28)
    canvas.alpha_composite(c_main, (1015, 255))

    # 前景左下叠卡：真实 AP 4彩虹点 + S+ 局部放大特写卡！
    # 精准裁出 Shiny Smily Story 列表白卡 + 4彩虹点 + S+ 徽章高光区域
    aps_crop = img_aps.crop((20, 295, 895, 515))
    c_aps = _tilted_card(aps_crop, 530, 146, angle_deg=3.0, border_rgb=COL_EMERALD, border_w=7, radius=22)
    canvas.alpha_composite(c_aps, (1048, 724))

    # 4. 前景悬浮高亮角标（ALL PERFECT / S+ 标章 & 右上角开源免费丝带）
    ui = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ui)

    # 右上角醒目徽章（避开右下角播放器时长区！）
    _draw_pill(
        d,
        1520,
        46,
        "开源免费 · 全自动",
        _font(32, "zh_bold"),
        fill=(235, 46, 128, 245),
        outline=(255, 215, 238, 255),
        pad_x=32,
        pad_y=14,
    )

    # 悬浮在 AP/S 特写卡片正上缘的发光徽章（不遮挡上方编队确认按钮）
    _draw_pill(
        d,
        1078,
        698,
        "AP + S+ 自动识别补打",
        _font(25, "zh_bold"),
        fill=(10, 152, 98, 248),
        outline=(175, 255, 224, 255),
        pad_x=20,
        pad_y=9,
    )

    # 5. 左侧高冲击力主标题区（移动端缩略图 0.5 秒一眼看清！）
    # 顶部官方彗星 Icon + 品牌身份胶囊
    icon = Image.open(ROOT / "resource" / "image" / "app_icon.png").convert("RGBA").resize((84, 84), Image.Resampling.LANCZOS)
    ic_mask = Image.new("L", (84, 84), 0)
    ImageDraw.Draw(ic_mask).rounded_rectangle((0, 0, 83, 83), radius=20, fill=255)
    # 图标柔和青光
    d.ellipse((62, 62, 184, 184), fill=(39, 199, 255, 85))
    ui.paste(icon, (82, 82), ic_mask)
    d.rounded_rectangle((82, 82, 166, 166), radius=20, outline=(255, 255, 255, 235), width=4)

    _draw_pill(
        d,
        186,
        92,
        "《hololive Dreams》 全自动助手",
        _font(34, "zh_bold"),
        fill=(8, 26, 62, 228),
        outline=(39, 199, 255, 240),
        text_fill=(135, 234, 255, 255),
        pad_x=28,
        pad_y=13,
    )

    canvas.alpha_composite(ui)

    # 巨幅两行视觉主标题（粗描边 + 渐变 + 外发光）
    t1 = _gradient_text_layer(
        (W, H),
        (76, 206),
        "一键全自动挂机",
        _font(126, "zh_bold"),
        top_rgb=(255, 255, 255),
        bot_rgb=(155, 234, 255),
        stroke_w=14,
        stroke_col=(6, 18, 52, 255),
        glow_col=COL_CYAN,
        glow_alpha=135,
    )
    canvas.alpha_composite(t1)

    t2 = _gradient_text_layer(
        (W, H),
        (76, 368),
        "补AP/S · 清体力",
        _font(118, "zh_bold"),
        top_rgb=(255, 246, 168),
        bot_rgb=(255, 146, 62),
        stroke_w=14,
        stroke_col=(46, 12, 34, 255),
        glow_col=COL_GOLD,
        glow_alpha=120,
    )
    canvas.alpha_composite(t2)

    # 项目英文名 + 霓虹双色分割条
    sub = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sub)
    sd.rounded_rectangle((82, 540, 440, 550), radius=5, fill=(*COL_CYAN, 255))
    sd.rounded_rectangle((440, 540, 820, 550), radius=5, fill=(*COL_PINK, 255))

    f_brand = _font(54, "en_bold")
    sd.text((84, 574), "HoloDreams-Auto", font=f_brand, fill=(4, 12, 32, 220))
    sd.text((82, 570), "HoloDreams-Auto", font=f_brand, fill=(255, 255, 255, 255))
    f_pv = _font(34, "zh_bold")
    sd.text((538, 591), "v0.1  PV 宣传片", font=f_pv, fill=(4, 12, 32, 225))
    sd.text((536, 588), "v0.1  PV 宣传片", font=f_pv, fill=(145, 232, 255, 255))

    # 2x2 高对比大胶囊卖点标签（小图同样清晰！）
    f_tag = _font(36, "zh_bold")
    r1_a = _draw_pill(sd, 82, 672, "6轨视觉打歌", f_tag, fill=(10, 30, 68, 235), outline=(*COL_CYAN, 250), dot_col=COL_CYAN, pad_x=26, pad_y=15)
    _draw_pill(sd, r1_a[2] + 22, 672, "六大日常一键领", f_tag, fill=(10, 30, 68, 235), outline=(*COL_PINK, 250), dot_col=COL_PINK, pad_x=26, pad_y=15)

    r2_a = _draw_pill(sd, 82, 774, "猜高低 / 钓鱼寻路", f_tag, fill=(10, 30, 68, 235), outline=(*COL_GOLD, 250), dot_col=COL_GOLD, pad_x=26, pad_y=15)
    _draw_pill(sd, r2_a[2] + 22, 774, "0 钻石安全护栏", f_tag, fill=(8, 44, 38, 238), outline=(*COL_EMERALD, 255), dot_col=COL_EMERALD, pad_x=26, pad_y=15)

    # 底部左侧平台支持条（严格避开右下角平台时长角标与右侧斜卡）
    _draw_pill(
        sd,
        82,
        904,
        "MuMu 模拟器 12/15  ·  Steam PC 桌面版  ·  中繁日英韩 五语言 OCR",
        _font(26, "zh_bold"),
        fill=(6, 18, 44, 228),
        outline=(110, 178, 245, 195),
        text_fill=(226, 242, 255, 255),
        pad_x=22,
        pad_y=14,
    )

    # 极细外框暗线提升封面精致度
    sd.rectangle((0, 0, W - 1, H - 1), outline=(39, 199, 255, 110), width=4)
    canvas.alpha_composite(sub)

    out_rgb = canvas.convert("RGB")
    OUT_COVER.parent.mkdir(parents=True, exist_ok=True)
    out_rgb.save(OUT_COVER, optimize=True)

    # 同步输出一张 360x202 模拟手机端信息流缩略图用于核验可读性
    OUT_THUMB_CHECK.parent.mkdir(parents=True, exist_ok=True)
    out_rgb.resize((360, 202), Image.Resampling.LANCZOS).save(OUT_THUMB_CHECK)
    print(f"封面已生成：{OUT_COVER} ({OUT_COVER.stat().st_size / 1024:.1f} KB)")
    return OUT_COVER


if __name__ == "__main__":
    build_cover()
