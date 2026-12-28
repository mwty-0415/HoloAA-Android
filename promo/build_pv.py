"""HoloDreams-Auto 官方功能宣传片生成器（1920x1080 30fps · 128 BPM 节拍同步 · 自研合成偶像电子 BGM）。

用法：
    python promo/build_pv.py                 # 完整渲染 promo/HoloDreams-Auto_PV.mp4（并输出 8 张关键帧预览）
    python promo/build_pv.py --preview-only  # 仅快速渲染 8 张场景关键帧用于版面核验
"""

from __future__ import annotations

import argparse
import math
import subprocess
import time
import wave
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
PROMO_DIR = ROOT / "promo"
ASSETS_DIR = PROMO_DIR / "assets"
DATA_DIR = ROOT / "data"
OUT_VIDEO = PROMO_DIR / "HoloDreams-Auto_PV.mp4"
OUT_AUDIO = PROMO_DIR / "bgm_temp.wav"
PREVIEW_DIR = PROMO_DIR / "previews"

W, H = 1920, 1080
FPS = 30
BPM = 128.0
BEAT_S = 60.0 / BPM          # 0.46875s
BAR_S = 4.0 * BEAT_S         # 1.875s
TOTAL_BARS = 28
DURATION_S = TOTAL_BARS * BAR_S  # 52.50s
TOTAL_FRAMES = round(DURATION_S * FPS)  # 1575

# 场景时间边界（精确对齐 128 BPM 小节线）
SCENE_BARS = [
    (0, 4),    # S1: Title Reveal (0.00 - 7.50s)
    (4, 8),    # S2: One-Click Daily (7.50 - 15.00s)
    (8, 11),   # S3: Zero-Diamond Safety Guard (15.00 - 20.625s)
    (11, 15),  # S4: 6-Lane Real-Time Vision Rhythm & AutoTune (20.625 - 28.125s)
    (15, 19),  # S5: Smart AP / S Auto Completion (28.125 - 35.625s)
    (19, 22),  # S6: Park Minigames Auto-Pathfinding (35.625 - 41.25s)
    (22, 25),  # S7: MAA-Style Desktop GUI (41.25 - 46.875s)
    (25, 28),  # S8: Grand Finale Outro (46.875 - 52.50s)
]
SCENE_TIMES = [(a * BAR_S, b * BAR_S) for a, b in SCENE_BARS]

# hololive 视觉配色 (RGB)
COL_NAVY_TOP = (8, 16, 40)
COL_NAVY_BOT = (16, 36, 76)
COL_CYAN = (39, 199, 255)
COL_SKY = (0, 120, 212)
COL_PINK = (255, 92, 168)
COL_GOLD = (255, 213, 79)
COL_EMERALD = (34, 211, 138)
COL_RED = (244, 63, 94)
COL_PURPLE = (168, 120, 255)
COL_WHITE = (255, 255, 255)
COL_TEXT_DIM = (196, 214, 240)

# ------------------------------------------------------------ 字体缓存

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def _font_path(kind: str) -> str:
    cands = {
        "zh_bold": [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf"],
        "zh": [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"],
        "en_bold": [r"C:\Windows\Fonts\bahnschrift.ttf", r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\msyhbd.ttc"],
    }[kind]
    for p in cands:
        if Path(p).is_file():
            return p
    return cands[-1]


def get_font(size: int, kind: str = "zh_bold") -> ImageFont.FreeTypeFont:
    key = (kind, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(_font_path(kind), size)
    return _FONT_CACHE[key]


# ------------------------------------------------------------ 缓动与辅助数学

def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def ease_out_cubic(x: float) -> float:
    x = clamp(x)
    return 1.0 - (1.0 - x) ** 3


def ease_in_out_cubic(x: float) -> float:
    x = clamp(x)
    return 4.0 * x * x * x if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def ease_out_back(x: float, s: float = 1.55) -> float:
    x = clamp(x)
    t = x - 1.0
    return 1.0 + (s + 1.0) * (t ** 3) + s * (t ** 2)


def beat_pulse(t: float, decay: float = 5.5) -> float:
    """每个 128 BPM 拍点返回 1->0 的快速律动脉冲。"""
    phase = (t % BEAT_S) / BEAT_S
    return math.exp(-phase * decay)


# ------------------------------------------------------------ 自研偶像电子 BGM + SFX 合成

def _midi_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def _lowpass(buf: np.ndarray, cutoff_hz: float, sr: int, order: int = 2) -> np.ndarray:
    nyq = 0.5 * sr
    wn = min(0.95, max(0.002, cutoff_hz / nyq))
    b, a = signal.butter(order, wn, btype="low")
    return signal.lfilter(b, a, buf)


def _highpass(buf: np.ndarray, cutoff_hz: float, sr: int, order: int = 2) -> np.ndarray:
    nyq = 0.5 * sr
    wn = min(0.95, max(0.002, cutoff_hz / nyq))
    b, a = signal.butter(order, wn, btype="high")
    return signal.lfilter(b, a, buf)


def _saw_osc(phase: np.ndarray) -> np.ndarray:
    return 2.0 * ((phase / (2.0 * np.pi)) % 1.0) - 1.0


def synthesize_bgm(out_wav: Path) -> None:
    """合成 52.5s、48kHz 立体声 Hololive 风格偶像 Future-Bass / Synthpop 原创 BGM 与节拍 SFX。"""
    sr = 48000
    n_samples = int(round(DURATION_S * sr))
    t_arr = np.arange(n_samples, dtype=np.float64) / sr
    rng = np.random.default_rng(42069)

    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)

    def add_mono(sig: np.ndarray, start_s: float, gain: float = 1.0, pan: float = 0.0) -> None:
        i0 = int(round(start_s * sr))
        if i0 >= n_samples:
            return
        i1 = min(n_samples, i0 + len(sig))
        if i1 <= i0:
            return
        seg = sig[: i1 - i0] * gain
        gl = math.sqrt(0.5 * (1.0 - pan))
        gr = math.sqrt(0.5 * (1.0 + pan))
        left[i0:i1] += seg * gl
        right[i0:i1] += seg * gr

    # F Major 王道进行 (Royal Road: BbMaj7 -> C7 -> Am7 -> Dm7)
    chords = [
        [58, 62, 65, 69],  # BbMaj7
        [60, 64, 67, 70],  # C7
        [57, 60, 64, 67],  # Am7
        [62, 65, 69, 72],  # Dm7
    ]
    bass_roots = [46, 48, 45, 50]  # Bb2, C3, A2, D3

    # 1. 预制单拍打击乐采样
    # Kick（punchy EDM 4-on-the-floor）
    k_len = int(0.26 * sr)
    tk = np.arange(k_len) / sr
    k_freq = 48.0 + 135.0 * np.exp(-tk * 34.0)
    k_phase = 2.0 * np.pi * np.cumsum(k_freq) / sr
    kick = np.sin(k_phase) * np.exp(-tk * 11.5)
    kick += 0.35 * np.sin(2.0 * np.pi * 1900.0 * tk) * np.exp(-tk * 120.0)
    kick *= np.minimum(1.0, tk / 0.002)

    # Snare / Clap
    s_len = int(0.19 * sr)
    ts = np.arange(s_len) / sr
    snare_noise = _highpass(_lowpass(rng.standard_normal(s_len), 6800, sr), 900, sr)
    snare = snare_noise * np.exp(-ts * 19.0) * 0.75 + np.sin(2.0 * np.pi * 195.0 * ts) * np.exp(-ts * 28.0) * 0.45

    # Closed Hi-Hat
    h_len = int(0.055 * sr)
    th = np.arange(h_len) / sr
    hat = _highpass(rng.standard_normal(h_len), 7500, sr) * np.exp(-th * 65.0) * 0.32

    # Open Hi-Hat
    oh_len = int(0.16 * sr)
    toh = np.arange(oh_len) / sr
    ohat = _highpass(rng.standard_normal(oh_len), 6800, sr) * np.exp(-toh * 18.0) * 0.28

    # 2. 侧链包络（在有鼓点的小节让和弦/贝斯随底鼓呼吸）
    sidechain = np.ones(n_samples, dtype=np.float64)
    for bar in range(TOTAL_BARS):
        if 4 <= bar < 26:
            for beat in range(4):
                bt = (bar * 4 + beat) * BEAT_S
                add_mono(kick, bt, gain=0.68 if 11 <= bar < 20 else 0.58)
                i0 = int(round(bt * sr))
                sc_len = min(int(0.24 * sr), n_samples - i0)
                if sc_len > 0:
                    tsc = np.arange(sc_len) / sr
                    duck = 1.0 - 0.52 * np.exp(-tsc * 14.0)
                    sidechain[i0 : i0 + sc_len] *= duck
                if beat in (1, 3):
                    add_mono(snare, bt, gain=0.38 if 11 <= bar < 20 else 0.30, pan=0.05)
                # 16 分音符律动踩镲
                for sub in range(4):
                    ht = bt + sub * (BEAT_S / 4.0)
                    if sub == 2:
                        add_mono(ohat if (beat in (1, 3) and 11 <= bar < 20) else hat, ht, gain=0.42, pan=-0.22)
                    elif sub in (1, 3) and bar >= 8:
                        add_mono(hat, ht, gain=0.22, pan=0.25)

    # 3. 温暖 Supersaw 和弦垫 + 立体声扩散
    pad_l = np.zeros(n_samples, dtype=np.float64)
    pad_r = np.zeros(n_samples, dtype=np.float64)
    for bar in range(TOTAL_BARS):
        chord = chords[bar % 4]
        if bar >= 26:
            chord = [53, 57, 60, 65, 69]  # FMaj9 收尾大主和弦
        st = bar * BAR_S
        dur = BAR_S * (2.0 if bar == 26 else 1.0)
        if bar == 27:
            continue
        i0 = int(round(st * sr))
        ns = min(int(round(dur * sr)), n_samples - i0)
        if ns <= 0:
            continue
        tb = np.arange(ns) / sr
        env = np.minimum(1.0, tb / 0.04) * np.minimum(1.0, (dur - tb) / (0.65 if bar == 26 else 0.08))
        env = np.clip(env, 0.0, 1.0)
        cl = np.zeros(ns, dtype=np.float64)
        cr = np.zeros(ns, dtype=np.float64)
        for m in chord:
            f = _midi_hz(m)
            for det_c, wl, wr in ((-9.0, 0.7, 0.3), (-3.0, 0.55, 0.45), (3.5, 0.45, 0.55), (9.5, 0.3, 0.7)):
                fd = f * (2.0 ** (det_c / 1200.0))
                w = _saw_osc(2.0 * np.pi * fd * tb + rng.uniform(0, 6.28))
                cl += w * wl
                cr += w * wr
        cutoff = 4200.0 if 11 <= bar < 20 else (2600.0 if 4 <= bar < 26 else 1800.0)
        cl = _lowpass(cl, cutoff, sr) * env
        cr = _lowpass(cr, cutoff, sr) * env
        gain = 0.075 if 11 <= bar < 20 else (0.055 if bar >= 4 else 0.042)
        pad_l[i0 : i0 + ns] += cl * gain
        pad_r[i0 : i0 + ns] += cr * gain

    left += pad_l * sidechain
    right += pad_r * sidechain

    # 4. 弹跳八度合成贝斯（Bars 4..25）
    bass_buf = np.zeros(n_samples, dtype=np.float64)
    for bar in range(4, 26):
        root = bass_roots[bar % 4]
        for step in range(8):
            st = bar * BAR_S + step * (BEAT_S / 2.0)
            note = root + (12 if step % 2 == 1 else 0)
            f = _midi_hz(note)
            ns = int(0.21 * sr)
            i0 = int(round(st * sr))
            if i0 >= n_samples:
                continue
            ns = min(ns, n_samples - i0)
            tb = np.arange(ns) / sr
            bwave = 0.65 * np.sin(2.0 * np.pi * f * tb) + 0.35 * _saw_osc(2.0 * np.pi * f * tb)
            bwave = _lowpass(bwave, 620.0, sr)
            benv = np.minimum(1.0, tb / 0.005) * np.exp(-tb * 9.5)
            bass_buf[i0 : i0 + ns] += bwave * benv * 0.34
    bass_buf *= sidechain
    left += bass_buf
    right += bass_buf

    # 5. 闪亮星光琶音 + 明亮主旋律（全曲贯穿，高潮区更富层次）
    def synth_bell(midi_note: float, dur_s: float = 0.32, bright: float = 1.0) -> np.ndarray:
        ns = int(round(dur_s * sr))
        tb = np.arange(ns) / sr
        f = _midi_hz(midi_note)
        sig = (
            0.65 * np.sin(2.0 * np.pi * f * tb)
            + 0.25 * bright * np.sin(2.0 * np.pi * 2.0 * f * tb) * np.exp(-tb * 7.0)
            + 0.14 * bright * np.sin(2.0 * np.pi * 3.0 * f * tb) * np.exp(-tb * 14.0)
        )
        env = np.minimum(1.0, tb / 0.004) * np.exp(-tb * (6.2 / max(0.3, dur_s)))
        return sig * env

    # 16分星光琶音
    arp_patterns = [
        [70, 74, 77, 81, 77, 74, 81, 86],
        [72, 76, 79, 84, 79, 76, 82, 84],
        [69, 72, 76, 81, 76, 72, 79, 81],
        [74, 77, 81, 86, 81, 77, 84, 81],
    ]
    for bar in range(TOTAL_BARS):
        if bar == 27:
            continue
        pat = arp_patterns[bar % 4]
        for step in range(8):
            st = bar * BAR_S + step * (BEAT_S / 2.0)
            pan = -0.38 if step % 2 == 0 else 0.38
            g = 0.11 if bar < 4 else (0.14 if 11 <= bar < 20 else 0.10)
            add_mono(synth_bell(pat[step], 0.34, bright=1.1), st, gain=g, pan=pan)

    # 副歌 / 亮点主旋律（富有青春偶像活力的 4 小节乐句）
    melody_phrase = [
        # (bar_offset_beats, midi, dur_beats)
        (0.0, 81, 0.75), (0.75, 82, 0.75), (1.5, 84, 1.0), (2.5, 86, 0.5), (3.0, 84, 1.0),
        (4.0, 79, 0.75), (4.75, 81, 0.75), (5.5, 82, 1.0), (6.5, 84, 0.5), (7.0, 81, 1.0),
        (8.0, 76, 0.75), (8.75, 79, 0.75), (9.5, 81, 1.0), (10.5, 84, 0.5), (11.0, 82, 1.0),
        (12.0, 81, 0.75), (12.75, 79, 0.75), (13.5, 77, 1.0), (14.5, 81, 0.5), (15.0, 86, 1.0),
    ]
    for phrase_start_bar in (4, 8, 11, 15, 19, 22):
        oct_shift = 0 if phrase_start_bar not in (11, 15) else 0
        bright = 1.4 if phrase_start_bar in (11, 15) else 0.95
        g_mel = 0.165 if phrase_start_bar in (11, 15) else 0.12
        for b_off, m_note, b_dur in melody_phrase:
            abs_bar = phrase_start_bar + b_off / 4.0
            if abs_bar >= 26.0:
                continue
            st = phrase_start_bar * BAR_S + b_off * BEAT_S
            dur = b_dur * BEAT_S
            ns = int(round((dur + 0.08) * sr))
            tb = np.arange(ns) / sr
            f = _midi_hz(m_note + oct_shift)
            lead = (
                0.55 * _saw_osc(2.0 * np.pi * f * tb)
                + 0.45 * np.sin(2.0 * np.pi * f * tb)
                + 0.18 * np.sin(2.0 * np.pi * 2.0 * f * tb)
            )
            lead = _lowpass(lead, 4600.0 * bright, sr)
            lenv = np.minimum(1.0, tb / 0.012) * np.minimum(1.0, np.maximum(0.0, (dur + 0.06 - tb) / 0.07))
            add_mono(lead * lenv, st, gain=g_mel, pan=0.06 * math.sin(st * 1.5))

    # 6. 转场上升 Sweeper + 切镜晶莹提示音 + Scene 4 音游打击 PERFECT 音效
    for _, (s_start, _) in enumerate(SCENE_TIMES[1:], start=1):
        # 切镜前 0.55s 轻柔上升白噪
        r_len = int(0.55 * sr)
        tr = np.arange(r_len) / sr
        riser = _highpass(_lowpass(rng.standard_normal(r_len), 5200, sr), 1200, sr)
        riser *= (tr / 0.55) ** 2.2 * 0.16
        add_mono(riser, max(0.0, s_start - 0.55), gain=1.0, pan=0.0)
        # 切镜瞬间清脆星光和弦铃
        add_mono(synth_bell(89, 0.45, bright=1.3), s_start, gain=0.14, pan=-0.2)
        add_mono(synth_bell(93, 0.50, bright=1.3), s_start + 0.025, gain=0.12, pan=0.2)

    # Scene 4 (Bars 11-15) 视觉打歌音符判定线同步 PERFECT 轻快打击音
    s4_start, s4_end = SCENE_TIMES[3]
    for step in range(32):
        ht = s4_start + step * (BEAT_S / 2.0)
        if ht < s4_end - 0.25:
            p_note = 93 if step % 4 == 0 else (89 if step % 2 == 0 else 86)
            pan = -0.35 + 0.7 * ((step * 37) % 6) / 5.0
            add_mono(synth_bell(p_note, 0.11, bright=1.4), ht, gain=0.085, pan=pan)

    # 尾声晶莹星光收尾（Bar 26.5）
    end_chime_t = 26.0 * BAR_S
    for idx, m in enumerate((77, 81, 84, 89, 93)):
        add_mono(synth_bell(m, 1.8, bright=1.1), end_chime_t + idx * 0.06, gain=0.11, pan=-0.35 + idx * 0.175)

    # 开头淡入 + 结尾自然淡出 + 软限幅母带处理
    fade_in = np.minimum(1.0, t_arr / 0.35)
    fade_out = np.clip((DURATION_S - t_arr) / 1.4, 0.0, 1.0) ** 1.5
    env_master = fade_in * fade_out
    left = np.tanh(left * env_master * 1.12) * 0.88
    right = np.tanh(right * env_master * 1.12) * 0.88

    stereo = np.stack([left, right], axis=1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ------------------------------------------------------------ 图形与合成工具

def make_gradient_bg(top_rgb: tuple[int, int, int], bot_rgb: tuple[int, int, int]) -> Image.Image:
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    arr = np.zeros((H, W, 3), dtype=np.uint8)
    for c in range(3):
        arr[:, :, c] = np.clip(top_rgb[c] * (1.0 - y) + bot_rgb[c] * y, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def ken_burns(img: Image.Image, target_w: int, target_h: int, progress: float, zoom_from: float = 1.0, zoom_to: float = 1.08, pan_x: float = 0.0, pan_y: float = 0.0) -> Image.Image:
    """流畅 Ken Burns 缓动缩放平移裁剪。"""
    iw, ih = img.size
    z = zoom_from + (zoom_to - zoom_from) * progress
    aspect_t = target_w / target_h
    aspect_i = iw / ih
    if aspect_i > aspect_t:
        crop_h = ih / z
        crop_w = crop_h * aspect_t
    else:
        crop_w = iw / z
        crop_h = crop_w / aspect_t
    cx = iw * (0.5 + pan_x * (progress - 0.5))
    cy = ih * (0.5 + pan_y * (progress - 0.5))
    x0 = clamp(cx - crop_w / 2.0, 0.0, iw - crop_w)
    y0 = clamp(cy - crop_h / 2.0, 0.0, ih - crop_h)
    cropped = img.crop((x0, y0, x0 + crop_w, y0 + crop_h))
    return cropped.resize((target_w, target_h), Image.Resampling.BILINEAR)


def draw_rounded_card(
    canvas: Image.Image,
    img: Image.Image,
    box: tuple[int, int, int, int],
    radius: int = 24,
    border_col: tuple[int, int, int, int] = (39, 199, 255, 210),
    border_w: int = 3,
    shadow_alpha: int = 135,
) -> None:
    """将画面嵌入带柔光阴影与霓虹描边的圆角玻璃卡片。"""
    x0, y0, x1, y1 = box
    cw, ch = x1 - x0, y1 - y0
    if cw <= 4 or ch <= 4:
        return
    # 柔和阴影
    sh = Image.new("RGBA", (cw + 40, ch + 40), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh)
    sd.rounded_rectangle((16, 20, cw + 24, ch + 28), radius=radius + 4, fill=(4, 10, 26, shadow_alpha))
    sh = sh.filter(ImageFilter.GaussianBlur(10))
    canvas.paste(sh, (x0 - 20, y0 - 16), sh)

    # 圆角蒙版
    resized = img.resize((cw, ch), Image.Resampling.BILINEAR).convert("RGBA")
    mask = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, cw - 1, ch - 1), radius=radius, fill=255)
    canvas.paste(resized, (x0, y0), mask)

    # 玻璃高亮细框
    ov = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle((1, 1, cw - 2, ch - 2), radius=radius, outline=border_col, width=border_w)
    canvas.paste(ov, (x0, y0), ov)


def draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
    text_fill: tuple[int, int, int, int] = (255, 255, 255, 255),
    outline: tuple[int, int, int, int] | None = None,
    pad_x: int = 22,
    pad_y: int = 10,
    align_center: bool = False,
) -> tuple[int, int, int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pw, ph = tw + pad_x * 2, th + pad_y * 2
    x0 = x - pw // 2 if align_center else x
    y0 = y - ph // 2 if align_center else y
    x1, y1 = x0 + pw, y0 + ph
    draw.rounded_rectangle((x0, y0, x1, y1), radius=ph // 2, fill=fill, outline=outline, width=2 if outline else 0)
    tx = x0 + pad_x - bbox[0]
    ty = y0 + (ph - th) // 2 - bbox[1]
    draw.text((tx, ty), text, font=font, fill=text_fill)
    return (x0, y0, x1, y1)


def draw_text_shadow(
    draw: ImageDraw.ImageDraw,
    pos: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int] = (255, 255, 255, 255),
    shadow: tuple[int, int, int, int] = (4, 12, 32, 180),
    offset: tuple[int, int] = (0, 4),
    anchor: str | None = None,
) -> None:
    sx, sy = pos[0] + offset[0], pos[1] + offset[1]
    kw = {"anchor": anchor} if anchor else {}
    draw.text((sx, sy), text, font=font, fill=shadow, **kw)
    draw.text(pos, text, font=font, fill=fill, **kw)


def draw_starfield(draw: ImageDraw.ImageDraw, t: float, pulse: float, count: int = 42) -> None:
    """绘制轻盈的 hololive 风格漂浮星光与青/粉三角散景。"""
    for i in range(count):
        seed = (i + 1) * 1.6180339
        x = ((seed * 733.1 + t * (16 + (i % 5) * 9)) % (W + 120)) - 60
        y = ((seed * 419.7 - t * (12 + (i % 4) * 7)) % (H + 120)) - 60
        r = 3 + (i % 4) * 2 + int(pulse * 2.2)
        tw = 0.45 + 0.55 * math.sin(t * 3.0 + i * 1.9)
        a = int(55 + 115 * tw)
        col = COL_CYAN if i % 3 == 0 else (COL_PINK if i % 3 == 1 else COL_WHITE)
        if i % 4 == 0:
            # 镂空旋转小三角（hololive 标志元素）
            ang = t * 0.7 + i
            pts = [
                (x + math.cos(ang + k * 2.094) * (r * 2.3), y + math.sin(ang + k * 2.094) * (r * 2.3))
                for k in range(3)
            ]
            draw.polygon(pts, outline=(*col, a))
        else:
            # 四角星芒
            draw.line((x - r * 1.5, y, x + r * 1.5, y), fill=(*col, a), width=2)
            draw.line((x, y - r * 1.5, x, y + r * 1.5), fill=(*col, a), width=2)
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(255, 255, 255, min(255, a + 40)))


def draw_equalizer(draw: ImageDraw.ImageDraw, t: float, pulse: float) -> None:
    """底部低调透明的节拍响应频谱条。"""
    bars = 28
    bw = 10
    gap = 12
    total_w = bars * bw + (bars - 1) * gap
    x0 = (W - total_w) // 2
    base_y = H - 22
    for i in range(bars):
        wave_v = 0.35 + 0.65 * abs(math.sin(t * 7.5 + i * 0.55))
        center_w = 1.0 - abs(i - bars / 2.0) / (bars / 2.0) * 0.45
        bh = int((8 + 30 * pulse * wave_v) * center_w)
        ratio = i / max(1, bars - 1)
        col = (
            int(COL_CYAN[0] * (1 - ratio) + COL_PINK[0] * ratio),
            int(COL_CYAN[1] * (1 - ratio) + COL_PINK[1] * ratio),
            int(COL_CYAN[2] * (1 - ratio) + COL_PINK[2] * ratio),
            125,
        )
        bx = x0 + i * (bw + gap)
        draw.rounded_rectangle((bx, base_y - bh, bx + bw, base_y), radius=4, fill=col)


def draw_top_header(draw: ImageDraw.ImageDraw, badge: str, title: str, subtitle: str, enter: float) -> None:
    """统一精致的顶部章节点题区。"""
    e = ease_out_cubic(enter)
    dy = int((1.0 - e) * -28)
    alpha = int(255 * e)
    f_badge = get_font(22, "en_bold")
    f_title = get_font(54, "zh_bold")
    f_sub = get_font(24, "zh")

    draw_pill(
        draw,
        84,
        52 + dy,
        badge,
        f_badge,
        fill=(39, 199, 255, int(42 * e)),
        text_fill=(130, 230, 255, alpha),
        outline=(39, 199, 255, int(200 * e)),
        pad_x=18,
        pad_y=7,
    )
    draw_text_shadow(draw, (84, 108 + dy), title, f_title, fill=(255, 255, 255, alpha))
    draw_text_shadow(draw, (86, 178 + dy), subtitle, f_sub, fill=(198, 220, 248, alpha), offset=(0, 2))


# ------------------------------------------------------------ 8 大场景渲染器

class PromoRenderer:
    def __init__(self) -> None:
        self.bg_base = make_gradient_bg(COL_NAVY_TOP, COL_NAVY_BOT)
        self.icon_raw = Image.open(ROOT / "resource" / "image" / "app_icon.png").convert("RGBA")
        park_raw = load_rgb(DATA_DIR / "live_now.png")
        # 裁掉底部「数据加载中 100.0%」进度条，仅保留纯净蓝天与梦乐园城堡
        park_clean = park_raw.crop((0, 0, park_raw.width, int(park_raw.height * 0.85)))
        self.imgs = {
            "park_castle": park_clean,
            "login": load_rgb(DATA_DIR / "live_login_00.png"),
            "home": load_rgb(DATA_DIR / "live_home_01.png"),
            "missions": load_rgb(DATA_DIR / "live_probe_missions.png"),
            "event": load_rgb(DATA_DIR / "probe3_event.png"),
            "shop": load_rgb(DATA_DIR / "probe3_shop_packs.png"),
            "lb_recover": load_rgb(DATA_DIR / "live_probe_lb_recover.png"),
            "live_entry": load_rgb(DATA_DIR / "live_probe_live_entry.png"),
            "unit_confirm": load_rgb(DATA_DIR / "live_probe_unit_confirm.png"),
            "song_cover": load_rgb(DATA_DIR / "live_probe_song_select.png"),
            "aps_done": load_rgb(ASSETS_DIR / "aps_sss_done.png"),
            "aps_need": load_rgb(ASSETS_DIR / "aps_yumemiru_hard.png"),
            "aps_filter": load_rgb(ASSETS_DIR / "aps_filter_active.png"),
            "aps_fc": load_rgb(ASSETS_DIR / "aps_virtualove_fc.png"),
            "map_hl": load_rgb(ASSETS_DIR / "map_high_low.jpg"),
            "map_fish": load_rgb(ASSETS_DIR / "map_fishing.jpg"),
        }
        # 预生成场景 4 的固定 6 轨音符编排（精确对齐 128 BPM 拍点！）
        self.demo_notes = [
            # (hit_local_t, lane_0_to_5, kind, hold_dur)
            (0.46875 * k, (k * 2 + (k // 4)) % 6,
             "hold" if k % 7 == 3 else ("flick" if k % 5 == 2 else ("gold" if k % 4 == 0 else "tap")),
             0.55 if k % 7 == 3 else 0.0)
            for k in range(1, 20)
        ]
        # 追加若干双押提升观赏性
        for k in (2, 6, 10, 14):
            self.demo_notes.append((0.46875 * k, (k + 3) % 6, "tap", 0.0))

    def _darken_backdrop(self, img: Image.Image, progress: float, darkness: float = 0.68, blur: float = 4.0) -> Image.Image:
        bg = ken_burns(img, W, H, progress, zoom_from=1.03, zoom_to=1.10)
        if blur > 0:
            bg = bg.filter(ImageFilter.GaussianBlur(blur))
        arr = np.asarray(bg, dtype=np.float32)
        # 融合深蓝星夜电影色调
        tint = np.array([10.0, 22.0, 52.0], dtype=np.float32)
        mixed = arr * (1.0 - darkness) + tint * darkness
        return Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8), mode="RGB")

    # ---------- Scene 1: 开场 Title Reveal ----------
    def render_scene_1(self, lt: float, dur: float, t: float) -> Image.Image:
        p = clamp(lt / dur)
        pulse = beat_pulse(t)
        canvas = self._darken_backdrop(self.imgs["park_castle"], p, darkness=0.58, blur=2.2)
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        # 中央微光星环
        ring_e = ease_out_cubic(lt / 1.4)
        for idx, (rr, col, a) in enumerate(((260, COL_CYAN, 75), (360, COL_PINK, 48), (470, COL_CYAN, 28))):
            rad = int(rr * ring_e + pulse * (14 - idx * 3))
            d.ellipse((W // 2 - rad, 340 - rad, W // 2 + rad, 340 + rad), outline=(*col, int(a * ring_e)), width=3)

        draw_starfield(d, t, pulse, count=48)

        # 彗星划过轨迹（0.0 - 1.0s）
        comet_p = ease_out_cubic(lt / 0.85)
        if lt < 1.35:
            cx = int(280 + (W // 2 - 280) * comet_p)
            cy = int(520 + (268 - 520) * comet_p)
            tail_a = int(200 * clamp(1.0 - (lt - 0.55) / 0.8))
            for k in range(18):
                frac = k / 18.0
                tx = int(cx - (cx - 220) * frac * 0.55)
                ty = int(cy - (cy - 540) * frac * 0.55)
                tr = max(2, int(28 * (1.0 - frac)))
                d.ellipse((tx - tr, ty - tr, tx + tr, ty + tr), fill=(39, 199, 255, int(tail_a * (1.0 - frac))))

        # 居中官方彗星图标
        icon_s = ease_out_back((lt - 0.35) / 0.75)
        if icon_s > 0.01:
            sz = max(8, int(164 * icon_s + pulse * 6))
            ic = self.icon_raw.resize((sz, sz), Image.Resampling.LANCZOS)
            mask = Image.new("L", (sz, sz), 0)
            ImageDraw.Draw(mask).rounded_rectangle((0, 0, sz - 1, sz - 1), radius=int(sz * 0.24), fill=255)
            # 图标柔和光晕
            glow_r = int(sz * 0.72)
            d.ellipse(
                (W // 2 - glow_r, 258 - glow_r, W // 2 + glow_r, 258 + glow_r),
                fill=(39, 199, 255, int(55 + 35 * pulse)),
            )
            ov.paste(ic, (W // 2 - sz // 2, 258 - sz // 2), mask)
            d.rounded_rectangle(
                (W // 2 - sz // 2, 258 - sz // 2, W // 2 + sz // 2, 258 + sz // 2),
                radius=int(sz * 0.24),
                outline=(255, 255, 255, 220),
                width=4,
            )

        # 顶目标签
        e_tag = ease_out_cubic((lt - 0.85) / 0.55)
        if e_tag > 0.02:
            draw_pill(
                d,
                W // 2,
                396 + int((1 - e_tag) * 18),
                "《hololive Dreams》 全自动开源助手",
                get_font(28, "zh_bold"),
                fill=(10, 26, 58, int(205 * e_tag)),
                text_fill=(115, 232, 255, int(255 * e_tag)),
                outline=(39, 199, 255, int(230 * e_tag)),
                pad_x=28,
                pad_y=10,
                align_center=True,
            )

        # 主标题 HoloDreams-Auto
        e_tit = ease_out_cubic((lt - 1.15) / 0.65)
        if e_tit > 0.02:
            ty = 492 + int((1 - e_tit) * 26)
            f_hero = get_font(114, "en_bold")
            draw_text_shadow(
                d,
                (W // 2, ty),
                "HoloDreams-Auto",
                f_hero,
                fill=(255, 255, 255, int(255 * e_tit)),
                shadow=(0, 80, 180, int(190 * e_tit)),
                offset=(0, 6),
                anchor="mm",
            )
            # 霓虹双色下划线
            bar_w = int(680 * ease_out_cubic((lt - 1.55) / 0.55))
            if bar_w > 6:
                d.rounded_rectangle((W // 2 - bar_w // 2, 560, W // 2, 568), radius=4, fill=(*COL_CYAN, 240))
                d.rounded_rectangle((W // 2, 560, W // 2 + bar_w // 2, 568), radius=4, fill=(*COL_PINK, 240))

        # 副标题卖点行
        e_sub = ease_out_cubic((lt - 1.85) / 0.65)
        if e_sub > 0.02:
            draw_text_shadow(
                d,
                (W // 2, 628 + int((1 - e_sub) * 18)),
                "一键日常领取  ·  实时视觉打歌  ·  智能补 AP/S  ·  小游戏自动寻路",
                get_font(36, "zh_bold"),
                fill=(235, 245, 255, int(255 * e_sub)),
                anchor="mm",
            )

        # 平台标签胶囊组
        pills = [
            ("MuMu 模拟器 12 / 15", COL_CYAN),
            ("Steam PC 桌面版", COL_PINK),
            ("中 / 繁 / 日 / 英 / 韩 五语言 OCR", COL_GOLD),
            ("红蓝钻石 0 消耗护栏", COL_EMERALD),
        ]
        f_p = get_font(24, "zh_bold")
        widths = [d.textbbox((0, 0), txt, font=f_p)[2] + 44 for txt, _ in pills]
        gap = 20
        cur_x = (W - (sum(widths) + gap * (len(pills) - 1))) // 2
        for idx, ((txt, col), pw) in enumerate(zip(pills, widths)):
            ep = ease_out_back((lt - (2.45 + idx * 0.22)) / 0.55)
            if ep > 0.02:
                py = 735 + int((1 - ep) * 24)
                draw_pill(
                    d,
                    cur_x + pw // 2,
                    py,
                    txt,
                    f_p,
                    fill=(10, 24, 52, int(215 * clamp(ep))),
                    text_fill=(255, 255, 255, int(255 * clamp(ep))),
                    outline=(*col, int(225 * clamp(ep))),
                    pad_x=22,
                    pad_y=12,
                    align_center=True,
                )
            cur_x += pw + gap

        # 底部轻量提示
        e_ft = ease_out_cubic((lt - 3.6) / 0.7)
        if e_ft > 0.02:
            draw_text_shadow(
                d,
                (W // 2, 855),
                "内置原生 MAA 风格可视化窗口  ·  全天候稳定挂机体验",
                get_font(24, "zh"),
                fill=(170, 206, 242, int(225 * e_ft)),
                anchor="mm",
            )

        draw_equalizer(d, t, pulse)
        canvas.paste(ov, (0, 0), ov)
        return canvas

    # ---------- Scene 2: 一键日常 全程托管 ----------
    def render_scene_2(self, lt: float, dur: float, t: float) -> Image.Image:
        p = clamp(lt / dur)
        pulse = beat_pulse(t)
        canvas = self.bg_base.copy()
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        draw_starfield(d, t, pulse, count=28)

        draw_top_header(
            d,
            "01  AUTO DAILY PIPELINE",
            "一键日常 · 六大模块全自动托管",
            "从启动登录、换日重登到乐园派遣、任务通行证、活动任务与礼物箱，一键收齐不遗漏",
            lt / 0.65,
        )

        # 右侧实机轮播大图卡片 (4张实机截图按每小节平滑切换)
        slides = [
            ("login", "自动过标题画面 & 每日登录奖励", COL_PINK),
            ("home", "乐园「通知」· Holowork 自动派遣 / 大转盘", COL_CYAN),
            ("missions", "每日 / 每周 / 成就任务 & 免费通行证一键领", COL_GOLD),
            ("event", "活动任务奖励自动采集 · 礼物箱收尾清空", COL_EMERALD),
        ]
        seg_dur = dur / len(slides)
        idx = min(len(slides) - 1, int(lt / seg_dur))
        seg_lt = lt - idx * seg_dur
        seg_p = clamp(seg_lt / seg_dur)
        img_key, cap_txt, accent = slides[idx]

        card_box = (820, 245, 1840, 825)
        shot = ken_burns(self.imgs[img_key], card_box[2] - card_box[0], card_box[3] - card_box[1], seg_p, 1.0, 1.05)
        # 切换时叠加柔和交叉淡入
        if idx > 0 and seg_lt < 0.30:
            prev_shot = ken_burns(self.imgs[slides[idx - 1][0]], shot.width, shot.height, 1.0, 1.0, 1.05)
            shot = Image.blend(prev_shot, shot, ease_out_cubic(seg_lt / 0.30))
        draw_rounded_card(canvas, shot, card_box, radius=24, border_col=(*accent, 235), border_w=4)

        # 右下角图注标签
        draw_pill(
            d,
            1330,
            872,
            cap_txt,
            get_font(26, "zh_bold"),
            fill=(10, 26, 56, 225),
            text_fill=(255, 255, 255, 255),
            outline=(*accent, 230),
            pad_x=28,
            pad_y=11,
            align_center=True,
        )

        # 左侧清单卡片（随轮播进度逐项高亮打勾）
        items = [
            ("01", "自动启动 & 异常自愈", "过下载/公告/断线重试/04:00 换日重登"),
            ("02", "乐园通知与 Holowork", "领奖后「统一设置 → 推荐设置」自动再派遣"),
            ("03", "任务 · 成就 · 免费通行证", "自动切换全部页签，仅领免费进度奖励"),
            ("04", "活动任务 · 周免礼包 · 礼物", "周一 03:00 刷新周免礼包，收尾清空礼物箱"),
        ]
        f_num = get_font(24, "en_bold")
        f_it = get_font(28, "zh_bold")
        f_desc = get_font(20, "zh")

        for i, (num, head, desc) in enumerate(items):
            ep = ease_out_cubic((lt - (0.20 + i * 0.16)) / 0.50)
            if ep <= 0.01:
                continue
            active = i == idx
            done = i < idx
            ix0 = 84 - int((1 - ep) * 40)
            iy0 = 250 + i * 150
            ix1, iy1 = ix0 + 690, iy0 + 128
            bg_c = (20, 56, 108, 225) if active else (14, 30, 62, 185)
            bd_c = (*COL_CYAN, 245) if active else ((*COL_EMERALD, 190) if done else (80, 120, 175, 110))
            d.rounded_rectangle((ix0, iy0, ix1, iy1), radius=18, fill=bg_c, outline=bd_c, width=3 if active else 2)

            # 序号/勾标圆徽章
            bx, by = ix0 + 46, iy0 + 64
            badge_col = COL_EMERALD if done else (COL_CYAN if active else (60, 90, 140))
            d.ellipse((bx - 24, by - 24, bx + 24, by + 24), fill=(*badge_col, 240))
            d.text((bx, by), "OK" if done else num, font=f_num, fill=(8, 18, 36, 255) if (done or active) else (220, 235, 255, 255), anchor="mm")

            d.text((ix0 + 88, iy0 + 24), head, font=f_it, fill=(255, 255, 255, 255))
            d.text((ix0 + 88, iy0 + 70), desc, font=f_desc, fill=(192, 218, 245, 240))

        draw_equalizer(d, t, pulse)
        canvas.paste(ov, (0, 0), ov)
        return canvas

    # ---------- Scene 3: 红蓝钻石 零消耗安全护栏 ----------
    def render_scene_3(self, lt: float, dur: float, t: float) -> Image.Image:
        p = clamp(lt / dur)
        pulse = beat_pulse(t)
        canvas = self.bg_base.copy()
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        draw_starfield(d, t, pulse, count=26)

        draw_top_header(
            d,
            "02  ZERO-DIAMOND SAFETY GUARD",
            "红蓝钻石零消耗 · 多重绝对安全护栏",
            "每一笔商店领取与体力补充均经过严格 OCR + 颜色 + 余额核验，绝不触碰任何付费或钻石按钮",
            lt / 0.55,
        )

        # 左卡：商店超值套装（红叉锁定 600/1200 钻石，绿框锁定免费礼包）
        e_l = ease_out_cubic((lt - 0.25) / 0.6)
        l_box = (84, 248 + int((1 - e_l) * 35), 932, 725 + int((1 - e_l) * 35))
        l_img = self.imgs["shop"].resize((l_box[2] - l_box[0], l_box[3] - l_box[1]), Image.Resampling.BILINEAR)
        draw_rounded_card(canvas, l_img, l_box, radius=20, border_col=(*COL_EMERALD, 230), border_w=3)

        # 在左卡绘制实时识别安全标框（按 1280x720 比例映射到 l_box）
        def map_pt(box: tuple[int, int, int, int], gx: float, gy: float) -> tuple[int, int]:
            return (int(box[0] + gx * (box[2] - box[0]) / 1280.0), int(box[1] + gy * (box[3] - box[1]) / 720.0))

        scan_e = ease_out_cubic((lt - 0.85) / 0.65)
        if scan_e > 0.05:
            # 600 & 1200 钻石商品红框拦截
            for rx0, ry0, rx1, ry1, lbl in ((320, 145, 610, 480, "600 钻石 · 拦截"), (622, 145, 912, 480, "1200 钻石 · 拦截")):
                p0, p1 = map_pt(l_box, rx0, ry0), map_pt(l_box, rx1, ry1)
                d.rounded_rectangle((*p0, *p1), radius=12, fill=(244, 63, 94, int(58 * scan_e)), outline=(*COL_RED, int(245 * scan_e)), width=4)
                d.line((p0[0] + 24, p0[1] + 24, p1[0] - 24, p1[1] - 24), fill=(*COL_RED, int(230 * scan_e)), width=6)
                d.line((p1[0] - 24, p0[1] + 24, p0[0] + 24, p1[1] - 24), fill=(*COL_RED, int(230 * scan_e)), width=6)
                draw_pill(d, (p0[0] + p1[0]) // 2, p1[1] - 26, lbl, get_font(18, "zh_bold"), fill=(220, 38, 68, int(235 * scan_e)), pad_x=12, pad_y=5, align_center=True)
            # 免费礼包绿框放行
            g0, g1 = map_pt(l_box, 926, 145), map_pt(l_box, 1218, 480)
            d.rounded_rectangle((*g0, *g1), radius=12, fill=(34, 211, 138, int(45 * scan_e)), outline=(*COL_EMERALD, int(255 * scan_e)), width=5)
            draw_pill(d, (g0[0] + g1[0]) // 2, g1[1] - 26, "仅认「免费」放行", get_font(19, "zh_bold"), fill=(16, 165, 105, int(240 * scan_e)), pad_x=14, pad_y=6, align_center=True)

        # 右卡：恢复演出能量（绿框锁定「用道具」，红叉封锁「用钻石」）
        e_r = ease_out_cubic((lt - 0.50) / 0.6)
        r_box = (988, 248 + int((1 - e_r) * 35), 1836, 725 + int((1 - e_r) * 35))
        r_img = self.imgs["lb_recover"].resize((r_box[2] - r_box[0], r_box[3] - r_box[1]), Image.Resampling.BILINEAR)
        draw_rounded_card(canvas, r_img, r_box, radius=20, border_col=(*COL_CYAN, 230), border_w=3)

        scan_r = ease_out_cubic((lt - 1.25) / 0.65)
        if scan_r > 0.05:
            # 绿框锁定「用道具」页签
            p0, p1 = map_pt(r_box, 705, 92), map_pt(r_box, 960, 165)
            d.rounded_rectangle((*p0, *p1), radius=10, fill=(34, 211, 138, int(52 * scan_r)), outline=(*COL_EMERALD, int(255 * scan_r)), width=4)
            draw_pill(d, (p0[0] + p1[0]) // 2, p0[1] - 22, "仅用恢复饮料", get_font(19, "zh_bold"), fill=(16, 165, 105, int(240 * scan_r)), pad_x=14, pad_y=5, align_center=True)
            # 红叉封锁「用钻石」页签
            b0, b1 = map_pt(r_box, 975, 92), map_pt(r_box, 1185, 165)
            d.rounded_rectangle((*b0, *b1), radius=10, fill=(244, 63, 94, int(75 * scan_r)), outline=(*COL_RED, int(250 * scan_r)), width=4)
            d.line((b0[0] + 10, b0[1] + 10, b1[0] - 10, b1[1] - 10), fill=(*COL_RED, int(245 * scan_r)), width=5)
            d.line((b1[0] - 10, b0[1] + 10, b0[0] + 10, b1[1] - 10), fill=(*COL_RED, int(245 * scan_r)), width=5)
            draw_pill(d, (b0[0] + b1[0]) // 2, b0[1] - 22, "绝不触碰钻石", get_font(19, "zh_bold"), fill=(220, 38, 68, int(240 * scan_r)), pad_x=14, pad_y=5, align_center=True)

        # 底部三大护栏承诺卡
        cards = [
            ("价格区强校验", "只点击「免费」且未售罄项", COL_EMERALD),
            ("购买前后双核余额", "确认顶栏红钻余额零减少", COL_CYAN),
            ("黑名单弹窗拦截", "含钻石/付费/扭蛋立即取消", COL_GOLD),
        ]
        for i, (t1, t2, col) in enumerate(cards):
            ec = ease_out_cubic((lt - (1.7 + i * 0.25)) / 0.55)
            if ec <= 0.02:
                continue
            cx0 = 84 + i * 596
            cy0 = 785 + int((1 - ec) * 24)
            d.rounded_rectangle((cx0, cy0, cx0 + 560, cy0 + 132), radius=18, fill=(12, 30, 62, int(220 * ec)), outline=(*col, int(225 * ec)), width=3)
            d.text((cx0 + 30, cy0 + 22), t1, font=get_font(30, "zh_bold"), fill=(*col, int(255 * ec)))
            d.text((cx0 + 30, cy0 + 72), t2, font=get_font(23, "zh"), fill=(225, 238, 255, int(245 * ec)))

        draw_equalizer(d, t, pulse)
        canvas.paste(ov, (0, 0), ov)
        return canvas

    # ---------- Scene 4: 6轨实时视觉打歌 & AutoTune（核心大招秀！） ----------
    def render_scene_4(self, lt: float, dur: float, t: float) -> Image.Image:
        p = clamp(lt / dur)
        pulse = beat_pulse(t)
        # 柔暗背景叠加编队确认/演出入口实机底图
        bg_key = "live_entry" if lt < dur * 0.45 else "unit_confirm"
        canvas = self._darken_backdrop(self.imgs[bg_key], p, darkness=0.72, blur=5.0)
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        draw_starfield(d, t, pulse, count=24)

        draw_top_header(
            d,
            "03  REAL-TIME 6-LANE VISION ENGINE",
            "6 轨实时视觉自动打歌 · 无需谱面",
            "毫秒级内存抓帧识别 Tap / 重音 / 滑键 / 绿条长押，结算自动读取 FAST/SLOW 校准 offset",
            lt / 0.55,
        )

        # 中央 3D 透视 6 轨音游跑道（严格按项目 geometry.py 透视梯形还原）
        cx = 660
        top_y, bot_y = 260, 965
        judge_y = 855
        scan_y = 790
        top_half_w = 142.0
        bot_half_w = 485.0

        def lane_x(u: float, y: float) -> float:
            frac = (y - top_y) / (bot_y - top_y)
            half = top_half_w + (bot_half_w - top_half_w) * frac
            return cx + ((u / 6.0) * 2.0 - 1.0) * half

        # 跑道玻璃底板
        poly_bg = [
            (lane_x(0, top_y), top_y),
            (lane_x(6, top_y), top_y),
            (lane_x(6, bot_y), bot_y),
            (lane_x(0, bot_y), bot_y),
        ]
        d.polygon(poly_bg, fill=(6, 16, 38, 222), outline=(39, 199, 255, 200))

        # 6 条轨道分界线
        for u in range(7):
            w_line = 3 if u in (0, 6) else 2
            col_l = (39, 199, 255, 220) if u in (0, 6) else (120, 175, 240, 115)
            d.line((lane_x(u, top_y), top_y, lane_x(u, bot_y), bot_y), fill=col_l, width=w_line)

        # 洋红色实时视觉采样带（项目特色核心可视化！）
        sy0, sy1 = scan_y - 11, scan_y + 11
        d.polygon(
            [(lane_x(0, sy0), sy0), (lane_x(6, sy0), sy0), (lane_x(6, sy1), sy1), (lane_x(0, sy1), sy1)],
            fill=(255, 50, 210, 58),
            outline=(255, 80, 225, 235),
        )
        draw_pill(
            d,
            int(lane_x(0, scan_y)) - 118,
            scan_y,
            "视觉采样带",
            get_font(20, "zh_bold"),
            fill=(96, 16, 86, 225),
            text_fill=(255, 168, 244, 255),
            outline=(255, 80, 225, 235),
            pad_x=16,
            pad_y=6,
            align_center=True,
        )

        # 翠绿判定线 + 6 个圆环判定点
        d.line((lane_x(0, judge_y), judge_y, lane_x(6, judge_y), judge_y), fill=(34, 240, 155, 250), width=5)
        for lane in range(6):
            jx = int(lane_x(lane + 0.5, judge_y))
            d.ellipse((jx - 20, judge_y - 10, jx + 20, judge_y + 10), outline=(210, 255, 240, 170), width=2)

        # 渲染下落音符与命中光束！
        approach_s = 1.25
        hit_count = 0
        for hit_t, lane, kind, hdur in self.demo_notes:
            dt = hit_t - lt
            if dt <= 0:
                hit_count += 1
            # 绿条长押带
            if kind == "hold" and hdur > 0:
                t_head = hit_t
                t_tail = hit_t + hdur
                if t_tail > lt - 0.1 and t_head < lt + approach_s:
                    f_head = clamp(1.0 - (t_head - lt) / approach_s)
                    f_tail = clamp(1.0 - (t_tail - lt) / approach_s)
                    yh = top_y + (judge_y - top_y) * (f_head ** 1.65)
                    yt = top_y + (judge_y - top_y) * (f_tail ** 1.65)
                    if yh > yt + 4:
                        d.polygon(
                            [
                                (lane_x(lane + 0.14, yt), yt),
                                (lane_x(lane + 0.86, yt), yt),
                                (lane_x(lane + 0.86, yh), yh),
                                (lane_x(lane + 0.14, yh), yh),
                            ],
                            fill=(34, 225, 145, 155),
                            outline=(140, 255, 200, 235),
                        )

            # 下落音符本体
            if -0.05 <= dt <= approach_s:
                prog = clamp(1.0 - dt / approach_s)
                ny = top_y + (judge_y - top_y) * (prog ** 1.65)
                x_l = lane_x(lane + 0.08, ny)
                x_r = lane_x(lane + 0.92, ny)
                nh = max(6, int(7 + 16 * prog))
                if kind == "tap":
                    ncol, edge = (45, 210, 255, 248), (220, 250, 255, 255)
                elif kind == "gold":
                    ncol, edge = (255, 214, 64, 250), (255, 250, 200, 255)
                elif kind == "flick":
                    ncol, edge = (255, 76, 175, 250), (255, 215, 240, 255)
                else:
                    ncol, edge = (42, 232, 150, 248), (215, 255, 235, 255)
                d.rounded_rectangle((x_l, ny - nh // 2, x_r, ny + nh // 2), radius=max(4, nh // 2), fill=ncol, outline=edge, width=2)
                if kind == "flick":
                    mx = (x_l + x_r) / 2.0
                    d.polygon([(mx, ny - nh - 12), (mx - 14, ny - nh // 2), (mx + 14, ny - nh // 2)], fill=(255, 120, 205, 245))

            # 判定瞬间光束与扩散环！
            if -0.28 <= dt <= 0.04:
                fade = clamp(1.0 - abs(dt) / 0.28)
                beam_col = COL_PINK if kind == "flick" else (COL_GOLD if kind == "gold" else (COL_EMERALD if kind == "hold" else COL_CYAN))
                d.polygon(
                    [
                        (lane_x(lane + 0.12, top_y + 120), top_y + 120),
                        (lane_x(lane + 0.88, top_y + 120), top_y + 120),
                        (lane_x(lane + 0.95, judge_y), judge_y),
                        (lane_x(lane + 0.05, judge_y), judge_y),
                    ],
                    fill=(*beam_col, int(92 * fade)),
                )
                jx = int(lane_x(lane + 0.5, judge_y))
                rr = int(28 + (1.0 - fade) * 44)
                d.ellipse((jx - rr, judge_y - rr // 2, jx + rr, judge_y + rr // 2), outline=(255, 255, 255, int(230 * fade)), width=4)

        # 跑道上方跳动的 COMBO + PERFECT HUD
        combo = 128 + hit_count * 12
        draw_text_shadow(d, (cx, 355), f"{combo}", get_font(86, "en_bold"), fill=(255, 255, 255, 245), shadow=(0, 120, 220, 185), anchor="mm")
        draw_text_shadow(d, (cx, 412), "ALL PERFECT", get_font(28, "en_bold"), fill=(*COL_CYAN, 245), anchor="mm")

        # 右侧 3 张科技参数卡片 + 小实机缩略图
        rx0 = 1320
        # 缩略图展示 SOLO / MULTI
        thumb_box = (rx0, 250, 1840, 542)
        thumb_key = "live_entry" if lt < dur * 0.5 else "unit_confirm"
        draw_rounded_card(canvas, ken_burns(self.imgs[thumb_key], 520, 292, p, 1.0, 1.05), thumb_box, radius=18, border_col=(*COL_CYAN, 215), border_w=3)
        draw_pill(
            d,
            rx0 + 260,
            564,
            "支持 个人演出 (SOLO) & 共同演出 (GRADE)",
            get_font(20, "zh_bold"),
            fill=(10, 28, 60, 230),
            outline=(*COL_CYAN, 210),
            pad_x=18,
            pad_y=7,
            align_center=True,
        )

        # AutoTune 实时偏移校准仪表卡
        at_y = 610
        d.rounded_rectangle((rx0, at_y, 1840, at_y + 178), radius=18, fill=(10, 26, 56, 225), outline=(*COL_EMERALD, 220), width=3)
        d.text((rx0 + 24, at_y + 18), "AutoTune 自适应判定校准", font=get_font(26, "zh_bold"), fill=(*COL_EMERALD, 255))
        learned = 2.4 * ease_out_cubic(p)
        d.text((rx0 + 24, at_y + 62), f"FAST / SLOW 分析  →  offset_ms  +{learned:.1f} ms", font=get_font(22, "zh_bold"), fill=(235, 246, 255, 255))
        # 校准进度滑槽
        d.rounded_rectangle((rx0 + 24, at_y + 118, 1810, at_y + 136), radius=9, fill=(26, 52, 92, 230))
        knob_x = int(rx0 + 24 + (1810 - rx0 - 24) * (0.45 + 0.25 * math.sin(p * 3.14)))
        d.rounded_rectangle((rx0 + 24, at_y + 118, knob_x, at_y + 136), radius=9, fill=(*COL_CYAN, 235))
        d.ellipse((knob_x - 13, at_y + 114, knob_x + 13, at_y + 140), fill=(255, 255, 255, 255))

        # 底部灵活停机条件卡
        d.rounded_rectangle((rx0, 810, 1840, 965), radius=18, fill=(12, 28, 60, 220), outline=(*COL_PINK, 210), width=2)
        d.text((rx0 + 24, 826), "多维度智能停机 & 省心清体力", font=get_font(24, "zh_bold"), fill=(*COL_PINK, 255))
        d.text((rx0 + 24, 868), "· 清空演出能量自动停（余量不足不降挡）", font=get_font(20, "zh"), fill=(220, 235, 252, 245))
        d.text((rx0 + 24, 904), "· 目标活动Pt / 徽章 / 目标刷分达标即停", font=get_font(20, "zh"), fill=(220, 235, 252, 245))

        draw_equalizer(d, t, pulse)
        canvas.paste(ov, (0, 0), ov)
        return canvas

    # ---------- Scene 5: 全新重磅功能 · 智能补 AP / S ----------
    def render_scene_5(self, lt: float, dur: float, t: float) -> Image.Image:
        p = clamp(lt / dur)
        pulse = beat_pulse(t)
        canvas = self.bg_base.copy()
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        draw_starfield(d, t, pulse, count=30)

        draw_top_header(
            d,
            "04  NEW FEATURE · SMART AP / S COMPLETION",
            "全新「补 AP / S」· 缺完美或缺 S 自动进曲补打",
            "列表视图像素级识别 4 难度彩虹 AP 圆点与 S/S+ 评级徽章，支持游戏内筛选加速与默认 0 体力",
            lt / 0.55,
        )

        # 三段真实 MuMu 实机识别演示！
        stage_dur = dur / 3.0
        stage = min(2, int(lt / stage_dur))
        st_lt = lt - stage * stage_dur
        st_p = clamp(st_lt / stage_dur)

        main_box = (84, 246, 1268, 912)
        stage_keys = ("aps_done", "aps_need", "aps_filter")
        shot = self.imgs[stage_keys[stage]].resize((main_box[2] - main_box[0], main_box[3] - main_box[1]), Image.Resampling.BILINEAR)
        if stage > 0 and st_lt < 0.25:
            prev = self.imgs[stage_keys[stage - 1]].resize(shot.size, Image.Resampling.BILINEAR)
            shot = Image.blend(prev, shot, ease_out_cubic(st_lt / 0.25))
        border_c = COL_EMERALD if stage == 0 else (COL_PINK if stage == 1 else COL_CYAN)
        draw_rounded_card(canvas, shot, main_box, radius=22, border_col=(*border_c, 240), border_w=4)

        def mpt(gx: float, gy: float) -> tuple[int, int]:
            return (
                int(main_box[0] + gx * (main_box[2] - main_box[0]) / 1280.0),
                int(main_box[1] + gy * (main_box[3] - main_box[1]) / 720.0),
            )

        re_a = int(255 * ease_out_cubic(st_lt / 0.45))
        if stage == 0:
            # 标出 4 个彩虹 AP 点与 S+ 徽章 -> 已达标跳过
            p0, p1 = mpt(90, 412), mpt(208, 446)
            d.rounded_rectangle((*p0, *p1), radius=10, outline=(*COL_EMERALD, re_a), width=4)
            draw_pill(d, (p0[0] + p1[0]) // 2, p1[1] + 24, "4 难度均已 AP (彩虹)", get_font(20, "zh_bold"), fill=(10, 150, 96, re_a), pad_x=14, pad_y=6, align_center=True)
            s0, s1 = mpt(686, 322), mpt(805, 442)
            d.rounded_rectangle((*s0, *s1), radius=14, outline=(*COL_EMERALD, re_a), width=4)
            draw_pill(d, (s0[0] + s1[0]) // 2, s0[1] - 24, "已获 S+ 评级", get_font(20, "zh_bold"), fill=(10, 150, 96, re_a), pad_x=14, pad_y=6, align_center=True)
            draw_pill(d, (main_box[0] + main_box[2]) // 2, main_box[1] + 54, "识别结果：AP=是 · Rank=S  ->  自动跳过！", get_font(26, "zh_bold"), fill=(10, 145, 92, int(238 * ease_out_cubic(st_lt / 0.5))), outline=(180, 255, 225, re_a), pad_x=26, pad_y=10, align_center=True)
        elif stage == 1:
            # 标出 HARD 黄点与 A 评级 -> 命中补打！
            p0, p1 = mpt(146, 412), mpt(178, 446)
            d.rounded_rectangle((*p0, *p1), radius=10, outline=(*COL_GOLD, re_a), width=5)
            draw_pill(d, (p0[0] + p1[0]) // 2 + 24, p1[1] + 24, "HARD 仅通关 (缺 AP)", get_font(20, "zh_bold"), fill=(205, 130, 10, re_a), pad_x=14, pad_y=6, align_center=True)
            s0, s1 = mpt(686, 322), mpt(805, 442)
            d.rounded_rectangle((*s0, *s1), radius=14, outline=(*COL_PINK, re_a), width=5)
            draw_pill(d, (s0[0] + s1[0]) // 2, s0[1] - 24, "当前 A 评级 (缺 S)", get_font(20, "zh_bold"), fill=(220, 42, 118, re_a), pad_x=14, pad_y=6, align_center=True)
            draw_pill(d, (main_box[0] + main_box[2]) // 2, main_box[1] + 54, "命中目标：缺 AP 且 缺 S  ->  自动进入补打！", get_font(26, "zh_bold"), fill=(215, 40, 112, int(238 * ease_out_cubic(st_lt / 0.5))), outline=(255, 195, 225, re_a), pad_x=26, pad_y=10, align_center=True)
        else:
            # 标出内置筛选芯片 未达成AP / 未获得S评分 与 27 首徽章
            c0, c1 = mpt(815, 410), mpt(1205, 472)
            d.rounded_rectangle((*c0, *c1), radius=14, outline=(*COL_CYAN, re_a), width=5)
            draw_pill(d, (c0[0] + c1[0]) // 2, c0[1] - 26, "自动勾选「未达成AP + 未获得S」", get_font(20, "zh_bold"), fill=(0, 125, 215, re_a), pad_x=16, pad_y=6, align_center=True)
            b0, b1 = mpt(30, 550), mpt(175, 695)
            d.ellipse((*b0, *b1), outline=(*COL_GOLD, re_a), width=5)
            draw_pill(d, b1[0] + 135, (b0[1] + b1[1]) // 2, "237 首 -> 27 首 秒速过滤", get_font(21, "zh_bold"), fill=(18, 42, 84, re_a), outline=(*COL_GOLD, re_a), pad_x=16, pad_y=8, align_center=True)
            draw_pill(d, (main_box[0] + main_box[2]) // 2, main_box[1] + 54, "支持游戏内筛选加速 · 任务结束自动还原", get_font(26, "zh_bold"), fill=(0, 116, 206, int(238 * ease_out_cubic(st_lt / 0.5))), outline=(170, 235, 255, re_a), pad_x=26, pad_y=10, align_center=True)

        # 右侧 4 项核心能力卡片
        feats = [
            ("三种补打模式", "补 AP+S / 仅补 AP / 仅补 S 自由切换", COL_CYAN),
            ("单难度 & 全难度", "支持单选难度或 EASY~EXPERT 全扫", COL_PINK),
            ("单曲重试防卡死", "可设单曲最大尝试次数，超限自动下一首", COL_GOLD),
            ("默认 0 体力配置", "独立参数面板，不与清体力/刷分互相干扰", COL_EMERALD),
        ]
        rx0 = 1312
        for i, (ft, fd, col) in enumerate(feats):
            ef = ease_out_cubic((lt - (0.20 + i * 0.18)) / 0.50)
            if ef <= 0.02:
                continue
            fy = 248 + i * 168 + int((1 - ef) * 20)
            hi = (i == stage) or (stage == 2 and i == 3)
            d.rounded_rectangle(
                (rx0, fy, 1838, fy + 144),
                radius=18,
                fill=(18, 48, 96, 228) if hi else (12, 28, 58, 195),
                outline=(*col, 240 if hi else 155),
                width=3 if hi else 2,
            )
            d.rounded_rectangle((rx0 + 18, fy + 24, rx0 + 26, fy + 120), radius=4, fill=(*col, 255))
            d.text((rx0 + 44, fy + 24), ft, font=get_font(28, "zh_bold"), fill=(255, 255, 255, 255))
            d.text((rx0 + 44, fy + 74), fd, font=get_font(20, "zh"), fill=(198, 222, 248, 245))

        draw_equalizer(d, t, pulse)
        canvas.paste(ov, (0, 0), ov)
        return canvas

    # ---------- Scene 6: 乐园小游戏自动寻路 & 挂机 ----------
    def render_scene_6(self, lt: float, dur: float, t: float) -> Image.Image:
        p = clamp(lt / dur)
        pulse = beat_pulse(t)
        canvas = self.bg_base.copy()
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        draw_starfield(d, t, pulse, count=26)

        draw_top_header(
            d,
            "05  AUTO PATHFINDING MINIGAMES",
            "猜高低 & 自动钓鱼 · 不在界面自动寻路直达",
            "任意游戏界面启动均可自动打开 MAP 切换区域、缩放定位传送并走近交互，MuMu / Steam PC 双兼容",
            lt / 0.55,
        )

        # 左卡：猜高低（电玩巨蛋城 -> 强欲之牌）
        e1 = ease_out_cubic((lt - 0.2) / 0.55)
        b1 = (84, 248 + int((1 - e1) * 30), 932, 725 + int((1 - e1) * 30))
        draw_rounded_card(canvas, ken_burns(self.imgs["map_hl"], b1[2] - b1[0], b1[3] - b1[1], p, 1.0, 1.04), b1, radius=20, border_col=(*COL_GOLD, 235), border_w=3)
        # 动态 GPS 定位脉冲环（落在「强欲之牌」点位上）
        hl_px = int(b1[0] + (b1[2] - b1[0]) * 0.61)
        hl_py = int(b1[1] + (b1[3] - b1[1]) * 0.49)
        ring = int(20 + ((lt * 36) % 42))
        d.ellipse((hl_px - ring, hl_py - ring, hl_px + ring, hl_py + ring), outline=(*COL_GOLD, int(230 * (1.0 - (ring - 20) / 42.0))), width=4)

        d.rounded_rectangle((84, 752, 932, 956), radius=18, fill=(12, 28, 58, 220), outline=(*COL_GOLD, 215), width=2)
        d.text((112, 772), "猜高低（High & Low）", font=get_font(32, "zh_bold"), fill=(*COL_GOLD, 255))
        d.text((112, 822), "· MAP 自动导航：电玩巨蛋城 -> 游玩区域 -> 强欲之牌", font=get_font(22, "zh"), fill=(228, 240, 255, 250))
        d.text((112, 860), "· 多帧预判记牌 · 稳健 / 三阶段翻倍策略 · 代币上限自动停", font=get_font(22, "zh"), fill=(228, 240, 255, 250))
        d.text((112, 898), "· 识别每日上限 NPC 对话自动安全退出", font=get_font(22, "zh"), fill=(175, 208, 242, 240))

        # 右卡：自动钓鱼（汽水泡泡海湾 -> 菈米的冰天雪堡）
        e2 = ease_out_cubic((lt - 0.45) / 0.55)
        b2 = (988, 248 + int((1 - e2) * 30), 1836, 725 + int((1 - e2) * 30))
        draw_rounded_card(canvas, ken_burns(self.imgs["map_fish"], b2[2] - b2[0], b2[3] - b2[1], p, 1.0, 1.04), b2, radius=20, border_col=(*COL_CYAN, 235), border_w=3)
        fs_px = int(b2[0] + (b2[2] - b2[0]) * 0.50)
        fs_py = int(b2[1] + (b2[3] - b2[1]) * 0.50)
        ring2 = int(20 + (((lt + 0.5) * 36) % 42))
        d.ellipse((fs_px - ring2, fs_py - ring2, fs_px + ring2, fs_py + ring2), outline=(*COL_CYAN, int(230 * (1.0 - (ring2 - 20) / 42.0))), width=4)

        d.rounded_rectangle((988, 752, 1836, 956), radius=18, fill=(12, 28, 58, 220), outline=(*COL_CYAN, 215), width=2)
        d.text((1016, 772), "自动钓鱼（Auto Fishing）", font=get_font(32, "zh_bold"), fill=(*COL_CYAN, 255))
        d.text((1016, 822), "· MAP 自动导航：汽水泡泡海湾 -> 菈米的冰天雪堡钓场", font=get_font(22, "zh"), fill=(228, 240, 255, 250))
        d.text((1016, 860), "· 40 FPS 实时视觉咬钩检测与拉扯刹车控条", font=get_font(22, "zh"), fill=(228, 240, 255, 250))
        d.text((1016, 898), "· 支持目标钓获数 / 连胜数 / 时长定时停止", font=get_font(22, "zh"), fill=(175, 208, 242, 240))

        draw_equalizer(d, t, pulse)
        canvas.paste(ov, (0, 0), ov)
        return canvas

    # ---------- Scene 7: MAA 风格原生桌面 GUI 动画演示 ----------
    def render_scene_7(self, lt: float, dur: float, t: float) -> Image.Image:
        p = clamp(lt / dur)
        pulse = beat_pulse(t)
        canvas = self.bg_base.copy()
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        draw_starfield(d, t, pulse, count=22)

        draw_top_header(
            d,
            "06  NATIVE DESKTOP WORKBENCH",
            "MAA 风格极简桌面端 · 双击即用零命令行门槛",
            "左侧任务队列自由拖动排序 · 中栏各任务参数完全独立持久化 · 右栏彩色分级实时运行日志",
            lt / 0.55,
        )

        # 矢量级高清还原 CustomTkinter 桌面主窗口（含全部 7 项任务 + 新「补 AP/S」面板）
        ew = ease_out_cubic((lt - 0.15) / 0.65)
        wx0, wy0 = 130, 240 + int((1 - ew) * 32)
        wx1, wy1 = 1790, 965 + int((1 - ew) * 32)
        # 窗体投影
        d.rounded_rectangle((wx0 + 10, wy0 + 16, wx1 + 10, wy1 + 16), radius=18, fill=(2, 8, 24, 155))
        # 浅色 MAA 主窗口底板
        d.rounded_rectangle((wx0, wy0, wx1, wy1), radius=16, fill=(247, 248, 250, 255), outline=(39, 199, 255, 210), width=3)

        # 标题栏 + 顶栏导航
        d.rounded_rectangle((wx0 + 2, wy0 + 2, wx1 - 2, wy0 + 46), radius=14, fill=(255, 255, 255, 255))
        d.rectangle((wx0 + 2, wy0 + 34, wx1 - 2, wy0 + 92), fill=(255, 255, 255, 255))
        d.line((wx0 + 2, wy0 + 92, wx1 - 2, wy0 + 92), fill=(226, 230, 236, 255), width=2)

        # 窗口图标 & 标题
        sm_ic = self.icon_raw.resize((24, 24), Image.Resampling.LANCZOS)
        ov.paste(sm_ic, (wx0 + 18, wy0 + 12), sm_ic)
        d.text((wx0 + 50, wy0 + 13), "HoloDreams-Auto v0.1.0 — hololive Dreams 全自动助手", font=get_font(18, "zh_bold"), fill=(31, 41, 55, 255))
        # 顶栏标签
        for ti, tlbl in enumerate(("一键日常", "小工具", "设置")):
            tx = wx0 + 36 + ti * 130
            col = (0, 120, 212, 255) if ti == 0 else (75, 85, 99, 255)
            d.text((tx, wy0 + 54), tlbl, font=get_font(20, "zh_bold" if ti == 0 else "zh"), fill=col)
            if ti == 0:
                d.rectangle((tx - 8, wy0 + 88, tx + 92, wy0 + 92), fill=(0, 120, 212, 255))
        # 右上状态徽章
        d.text((wx1 - 390, wy0 + 56), "● 运行中  ·  MuMu 模拟器 (12/15)", font=get_font(18, "zh_bold"), fill=(5, 150, 105, 255))

        # 三栏布局卡片
        c1 = (wx0 + 22, wy0 + 110, wx0 + 360, wy1 - 22)
        c2 = (wx0 + 382, wy0 + 110, wx0 + 1018, wy1 - 22)
        c3 = (wx0 + 1040, wy0 + 110, wx1 - 22, wy1 - 22)
        for cb in (c1, c2, c3):
            d.rounded_rectangle(cb, radius=10, fill=(255, 255, 255, 255), outline=(226, 230, 236, 255), width=2)

        # 左栏：7 项任务列表（随时间平滑切换高亮到「补 AP/S」）
        tasks = [
            ("启动游戏", True),
            ("领取奖励", True),
            ("打歌清体力", True),
            ("目标刷分", False),
            ("补 AP/S", True),
            ("猜高低", True),
            ("自动钓鱼", True),
        ]
        sel_idx = 1 if lt < dur * 0.25 else (2 if lt < dur * 0.45 else 4)
        for i, (tname, checked) in enumerate(tasks):
            ry0 = c1[1] + 18 + i * 56
            ry1 = ry0 + 46
            is_sel = i == sel_idx
            if is_sel:
                d.rounded_rectangle((c1[0] + 12, ry0, c1[2] - 12, ry1), radius=8, fill=(240, 246, 255, 255))
            d.text((c1[0] + 24, ry0 + 11), "::", font=get_font(18, "en_bold"), fill=(156, 163, 175, 255))
            bx, by = c1[0] + 54, ry0 + 12
            if checked:
                d.rounded_rectangle((bx, by, bx + 22, by + 22), radius=5, fill=(0, 120, 212, 255))
                d.line([(bx + 5, by + 11), (bx + 9, by + 16), (bx + 17, by + 6)], fill=(255, 255, 255, 255), width=3)
            else:
                d.rounded_rectangle((bx, by, bx + 22, by + 22), radius=5, outline=(209, 213, 219, 255), width=2)
            d.text((c1[0] + 92, ry0 + 10), tname, font=get_font(20, "zh_bold" if is_sel else "zh"), fill=(0, 120, 212, 255) if is_sel else (31, 41, 55, 255))
            if tname == "补 AP/S":
                draw_pill(d, c1[2] - 58, ry0 + 23, "NEW", get_font(13, "en_bold"), fill=(255, 92, 168, 240), pad_x=8, pad_y=3, align_center=True)

        # 左栏底部「开始运行」主按钮
        d.rounded_rectangle((c1[0] + 16, c1[3] - 68, c1[2] - 16, c1[3] - 16), radius=10, fill=(0, 120, 212, 255))
        d.text(((c1[0] + c1[2]) // 2, c1[3] - 42), "开始运行", font=get_font(22, "zh_bold"), fill=(255, 255, 255, 255), anchor="mm")

        # 中栏：展示「补 AP/S」独立设置面板
        panel_title = tasks[sel_idx][0]
        d.text((c2[0] + 24, c2[1] + 18), panel_title, font=get_font(24, "zh_bold"), fill=(31, 41, 55, 255))
        d.rounded_rectangle((c2[2] - 164, c2[1] + 14, c2[2] - 20, c2[1] + 50), radius=8, outline=(209, 213, 219, 255), width=2)
        d.text((c2[2] - 92, c2[1] + 32), "单独运行此项", font=get_font(16, "zh"), fill=(31, 41, 55, 255), anchor="mm")
        d.line((c2[0], c2[1] + 62, c2[2], c2[1] + 62), fill=(226, 230, 236, 255), width=2)

        d.rounded_rectangle((c2[0] + 22, c2[1] + 78, c2[2] - 22, c2[1] + 168), radius=8, fill=(243, 244, 246, 255), outline=(226, 230, 236, 255), width=1)
        d.text((c2[0] + 38, c2[1] + 92), "自动识别选曲列表 4 难度 AP 彩虹圆点与 S/S+ 徽章，", font=get_font(17, "zh"), fill=(75, 85, 99, 255))
        d.text((c2[0] + 38, c2[1] + 124), "缺 AP 或缺 S 自动补打；配置与清体力/刷分完全独立。", font=get_font(17, "zh"), fill=(75, 85, 99, 255))

        rows = [
            ("补打目标", "补 AP + S（两者都要）"),
            ("目标难度", "全难度 (EASY~EXPERT)"),
            ("游戏内筛选加速", "已开启 · 未达成AP / 未获得S"),
            ("单曲最多尝试次数", "2"),
            ("单局演出能量消耗", "0（默认不扣体力）"),
            ("执行方式", "实时视觉自动打歌"),
        ]
        for ri, (rk, rv) in enumerate(rows):
            ry = c2[1] + 190 + ri * 62
            d.text((c2[0] + 26, ry + 10), rk, font=get_font(19, "zh"), fill=(31, 41, 55, 255))
            d.rounded_rectangle((c2[2] - 290, ry + 2, c2[2] - 24, ry + 42), radius=8, fill=(255, 255, 255, 255), outline=(209, 213, 219, 255), width=2)
            d.text((c2[2] - 274, ry + 10), rv, font=get_font(17, "zh_bold" if ri == 0 else "zh"), fill=(0, 120, 212, 255) if ri in (0, 2) else (31, 41, 55, 255))

        # 右栏：实时滚动彩色运行日志
        d.text((c3[0] + 22, c3[1] + 18), "运行日志", font=get_font(22, "zh_bold"), fill=(31, 41, 55, 255))
        d.line((c3[0], c3[1] + 62, c3[2], c3[1] + 62), fill=(226, 230, 236, 255), width=2)

        logs = [
            ("20:41:02", False, "已连接 MuMu 模拟器 #0 (1280x720, 60FPS)", (31, 41, 55)),
            ("20:41:05", True, "乐园通知 Holowork 领奖并重新派遣完成", (5, 150, 105)),
            ("20:41:14", True, "商店每周免费礼包确认 0 钻石安全领取", (5, 150, 105)),
            ("20:41:28", False, "已启用游戏内筛选（未达成AP=开, 未获S=开）", (0, 120, 212)),
            ("20:41:30", False, "跳过已达标：《Virtualove》[EXPERT] AP+S", (107, 114, 128)),
            ("20:41:32", False, "命中待补打：《Neko Kaburi-Na》缺 S (当前 A)", (217, 119, 6)),
            ("20:43:15", False, "结算：PERFECT=512 GREAT=0  SCORE=1,482,610", (5, 150, 105)),
            ("20:43:18", False, "AutoTune：微调 offset_ms -> +2.0ms", (0, 120, 212)),
            ("20:43:24", True, "补 AP/S 扫描完成！已自动还原筛选", (5, 150, 105)),
            ("20:44:01", False, "MAP 自动寻路 -> 电玩巨蛋城「猜高低」已进入", (31, 41, 55)),
            ("20:46:20", True, "全部勾选任务已完成，发送推送通知", (5, 150, 105)),
        ]
        vis_logs = min(len(logs), int(3 + p * (len(logs) - 2)))
        f_ts = get_font(15, "en_bold")
        f_lg = get_font(16, "zh")
        for li in range(vis_logs):
            ts_txt, is_ok, msg, col = logs[li]
            ly = c3[1] + 80 + li * 44
            if ly + 30 > c3[3]:
                break
            d.text((c3[0] + 18, ly), ts_txt, font=f_ts, fill=(156, 163, 175, 255))
            tx_log = c3[0] + 102
            if is_ok:
                d.ellipse((tx_log, ly + 2, tx_log + 18, ly + 20), fill=(5, 150, 105, 255))
                d.line([(tx_log + 4, ly + 11), (tx_log + 8, ly + 15), (tx_log + 14, ly + 7)], fill=(255, 255, 255, 255), width=2)
                tx_log += 26
            d.text((tx_log, ly - 1), msg, font=f_lg, fill=(*col, 255))

        draw_equalizer(d, t, pulse)
        canvas.paste(ov, (0, 0), ov)
        return canvas

    # ---------- Scene 8: 终幕定格 Grand Finale ----------
    def render_scene_8(self, lt: float, dur: float, t: float) -> Image.Image:
        p = clamp(lt / dur)
        pulse = beat_pulse(t)
        canvas = self._darken_backdrop(self.imgs["song_cover"], p, darkness=0.70, blur=5.5)
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        # 放射星光环
        for rr, col, a in ((240, COL_CYAN, 95), (370, COL_PINK, 65), (520, COL_CYAN, 38)):
            rad = int(rr + pulse * 14 + p * 26)
            d.ellipse((W // 2 - rad, 360 - rad, W // 2 + rad, 360 + rad), outline=(*col, a), width=3)

        draw_starfield(d, t, pulse, count=54)

        # 中心图标 + Logo
        e0 = ease_out_back(lt / 0.75)
        sz = max(10, int(172 * e0 + pulse * 5))
        ic = self.icon_raw.resize((sz, sz), Image.Resampling.LANCZOS)
        mask = Image.new("L", (sz, sz), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, sz - 1, sz - 1), radius=int(sz * 0.24), fill=255)
        ov.paste(ic, (W // 2 - sz // 2, 260 - sz // 2), mask)
        d.rounded_rectangle((W // 2 - sz // 2, 260 - sz // 2, W // 2 + sz // 2, 260 + sz // 2), radius=int(sz * 0.24), outline=(255, 255, 255, 235), width=4)

        e1 = ease_out_cubic((lt - 0.35) / 0.6)
        if e1 > 0.02:
            draw_text_shadow(
                d,
                (W // 2, 438 + int((1 - e1) * 20)),
                "HoloDreams-Auto",
                get_font(112, "en_bold"),
                fill=(255, 255, 255, int(255 * e1)),
                shadow=(0, 96, 200, int(190 * e1)),
                offset=(0, 6),
                anchor="mm",
            )
            draw_text_shadow(
                d,
                (W // 2, 535 + int((1 - e1) * 16)),
                "把重复留给自动化，把热爱留给演出与偶像",
                get_font(38, "zh_bold"),
                fill=(185, 235, 255, int(255 * e1)),
                anchor="mm",
            )

        # 四大总览胶囊
        summary_pills = [
            ("一键日常", COL_CYAN),
            ("视觉打歌 & 刷分", COL_PINK),
            ("智能补 AP / S", COL_GOLD),
            ("猜高低 & 钓鱼寻路", COL_EMERALD),
        ]
        f_sp = get_font(26, "zh_bold")
        ws = [d.textbbox((0, 0), s, font=f_sp)[2] + 48 for s, _ in summary_pills]
        gx = (W - (sum(ws) + 22 * (len(summary_pills) - 1))) // 2
        for i, ((txt, col), pw) in enumerate(zip(summary_pills, ws)):
            ep = ease_out_back((lt - (0.85 + i * 0.16)) / 0.5)
            if ep > 0.02:
                draw_pill(
                    d,
                    gx + pw // 2,
                    655 + int((1 - ep) * 18),
                    txt,
                    f_sp,
                    fill=(10, 26, 56, int(220 * clamp(ep))),
                    outline=(*col, int(235 * clamp(ep))),
                    pad_x=24,
                    pad_y=12,
                    align_center=True,
                )
            gx += pw + 22

        # CTA 行动引导按钮
        e_cta = ease_out_cubic((lt - 1.55) / 0.6)
        if e_cta > 0.02:
            draw_pill(
                d,
                W // 2,
                790 + int((1 - e_cta) * 20),
                "双击「启动可视化界面.bat」  ·  开启全自动梦乐园之旅",
                get_font(32, "zh_bold"),
                fill=(0, 120, 212, int(235 * e_cta)),
                text_fill=(255, 255, 255, int(255 * e_cta)),
                outline=(140, 232, 255, int(245 * e_cta)),
                pad_x=42,
                pad_y=18,
                align_center=True,
            )
            draw_text_shadow(
                d,
                (W // 2, 882),
                "MuMu 模拟器 12 / 15  ·  Steam PC 桌面版  ·  5 语言 OCR  ·  红蓝钻石 0 消耗安全护栏",
                get_font(22, "zh"),
                fill=(186, 212, 240, int(220 * e_cta)),
                anchor="mm",
            )

        canvas.paste(ov, (0, 0), ov)

        # 结尾 0.9s 温柔黑星淡出
        if lt > dur - 0.95:
            fade = clamp((dur - lt) / 0.95)
            arr = (np.asarray(canvas, dtype=np.float32) * fade).astype(np.uint8)
            return Image.fromarray(arr, mode="RGB")
        return canvas

    def render_scene(self, scene_idx: int, lt: float, dur: float, t: float) -> Image.Image:
        fn = (
            self.render_scene_1,
            self.render_scene_2,
            self.render_scene_3,
            self.render_scene_4,
            self.render_scene_5,
            self.render_scene_6,
            self.render_scene_7,
            self.render_scene_8,
        )[scene_idx]
        return fn(lt, dur, t)

    def render_frame(self, t: float) -> Image.Image:
        # 定位当前所属场景
        scene_idx = len(SCENE_TIMES) - 1
        for i, (s0, s1) in enumerate(SCENE_TIMES):
            if s0 <= t < s1:
                scene_idx = i
                break
        s0, s1 = SCENE_TIMES[scene_idx]
        lt = t - s0
        dur = s1 - s0
        cur = self.render_scene(scene_idx, lt, dur, t)

        # 切镜柔光交叉淡入（0.32s）+ 节拍星光闪耀
        trans_s = 0.32
        if scene_idx > 0 and lt < trans_s:
            p0, p1 = SCENE_TIMES[scene_idx - 1]
            prev = self.render_scene(scene_idx - 1, p1 - p0, p1 - p0, t)
            alpha = ease_in_out_cubic(lt / trans_s)
            cur = Image.blend(prev, cur, alpha)
            flash = math.sin(math.pi * (lt / trans_s)) * 0.14
            if flash > 0.01:
                arr = np.asarray(cur, dtype=np.float32)
                arr = np.clip(arr + 255.0 * flash * np.array([0.45, 0.85, 1.0]), 0, 255).astype(np.uint8)
                cur = Image.fromarray(arr, mode="RGB")

        # 开场前 0.35s 顺滑淡入
        if t < 0.35:
            arr = (np.asarray(cur, dtype=np.float32) * ease_out_cubic(t / 0.35)).astype(np.uint8)
            cur = Image.fromarray(arr, mode="RGB")
        return cur


def save_previews(renderer: PromoRenderer) -> list[Path]:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    # 每幕取代表性高光时刻截图
    sample_fracs = (0.62, 0.56, 0.65, 0.58, 0.52, 0.60, 0.72, 0.55)
    for idx, ((s0, s1), frac) in enumerate(zip(SCENE_TIMES, sample_fracs), start=1):
        t = s0 + (s1 - s0) * frac
        img = renderer.render_frame(t)
        p = PREVIEW_DIR / f"scene_{idx:02d}.png"
        img.save(p)
        saved.append(p)
    return saved


def build_video() -> None:
    t0 = time.perf_counter()
    print(f"[1/3] 合成原创 128 BPM 偶像电子 BGM ({DURATION_S:.2f}s, 48kHz 立体声)...")
    synthesize_bgm(OUT_AUDIO)
    print(f"      BGM 合成完成：{OUT_AUDIO} ({OUT_AUDIO.stat().st_size / 1024 / 1024:.2f} MB)")

    print("[2/3] 初始化渲染管线并保存 8 幕关键帧预览...")
    renderer = PromoRenderer()
    save_previews(renderer)

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    OUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}",
        "-r", str(FPS),
        "-i", "-",
        "-i", str(OUT_AUDIO),
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "17",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(OUT_VIDEO),
    ]
    print(f"[3/3] 渲染并编码 1080p MP4（共 {TOTAL_FRAMES} 帧，目标：{OUT_VIDEO}）...")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fi in range(TOTAL_FRAMES):
            frame = renderer.render_frame(fi / FPS)
            proc.stdin.write(frame.tobytes())
            if (fi + 1) % 150 == 0 or fi + 1 == TOTAL_FRAMES:
                elapsed = time.perf_counter() - t0
                pct = (fi + 1) * 100.0 / TOTAL_FRAMES
                print(f"      进度：{fi + 1}/{TOTAL_FRAMES} 帧 ({pct:5.1f}%)  耗时 {elapsed:.1f}s", flush=True)
    finally:
        proc.stdin.close()
    _, stderr = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg 编码失败 (code={proc.returncode}):\n{stderr.decode('utf-8', 'replace')[-1500:]}")

    # 清理临时 wav，仅保留成品 MP4 与预览图
    try:
        OUT_AUDIO.unlink(missing_ok=True)
    except OSError:
        pass
    size_mb = OUT_VIDEO.stat().st_size / (1024 * 1024)
    print(f"完成！宣传片已生成：{OUT_VIDEO} ({size_mb:.2f} MB，总耗时 {time.perf_counter() - t0:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description="生成 HoloDreams-Auto 1080p 官方宣传片")
    ap.add_argument("--preview-only", action="store_true", help="仅生成 8 幕关键帧 PNG 用于快速检查排版")
    args = ap.parse_args()
    if args.preview_only:
        renderer = PromoRenderer()
        paths = save_previews(renderer)
        print("Saved previews:", len(paths))
    else:
        build_video()


if __name__ == "__main__":
    main()
