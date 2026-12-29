"""配置管理：全部参数集中在这里，支持以 config.yaml 或命令行 --set KEY=VALUE 覆盖默认值。"""

from __future__ import annotations

import dataclasses
import logging
import os
import re
import tempfile
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

import yaml

from .geometry import GeometryParams

logger = logging.getLogger(__name__)

# 《hololive Dreams》Android 包名（国际服与日服）及 Steam App ID
GLOBAL_PACKAGE = "game.qualiarts.hololive.dreams.com"
JP_PACKAGE = "game.qualiarts.hololive.dreams.jp"
ALL_PACKAGES = (GLOBAL_PACKAGE, JP_PACKAGE)
STEAM_APP_ID = "4282500"

# 游戏内难度与模式
DIFFICULTIES = ("easy", "normal", "hard", "expert")
AP_S_TARGETS = ("both", "ap", "s")
PLAY_METHODS = ("vision", "chart", "auto_ticket")
LIVE_MODES = ("solo", "multi_grade", "multi_party")
SONG_MODES = ("current", "random", "list")
BACKENDS = ("mumu", "pc", "adb", "android")
TOUCH_MODES = ("mumu", "minitouch", "adb")
PC_INPUT_MODES = ("sendinput",)
PC_CAPTURE_BACKENDS = ("auto", "dxgi", "gdi")

# hololive Dreams 每日固定重置时间：05:00 JST = 04:00 UTC+8（北京时间）
DAILY_RESET_HOUR_UTC8 = 4
# 商店每周免费礼包固定刷新时间：每周一 03:00 UTC+8（北京时间）
WEEKLY_SHOP_RESET_WEEKDAY = 0  # Monday
WEEKLY_SHOP_RESET_HOUR_UTC8 = 3
LB_MAX_COST = 10  # hololive Dreams 演出能量上限为 10，每 45 分钟恢复 1 点
LB_RECOVER_MINUTES = 45


@dataclass
class DeviceConfig:
    """设备后端配置：支持 MuMu 模拟器（12 / 15）、PC 桌面端（Steam）、通用 ADB 与免 Root Android 真机（scrcpy）。"""

    backend: str = "mumu"  # mumu / pc / adb / android
    touch: str = "mumu"  # 模拟器触控：mumu（MuMu IPC，推荐）/ minitouch / adb
    mumu_path: str = r"D:\MuMuPlayer"
    instance: int = 0  # MuMu 多开器实例编号
    adb_path: str = ""  # 留空自动查找 MuMu 自带 adb 或系统 PATH adb
    adb_serial: str = ""  # 留空时 MuMu 按 127.0.0.1:(16384 + 32 * instance) 推算，Android 自动检测唯一 USB/无线设备
    package: str = "auto"  # auto 自动检测国际服或日服，也可显式填 GLOBAL_PACKAGE 或 JP_PACKAGE
    # 免 Root Android 真机（scrcpy-server）配置：
    scrcpy_server_path: str = ""  # 留空使用内置 third_party/scrcpy/scrcpy-server-v5.2 并校验 SHA-256
    scrcpy_max_size: int = 1600  # 视频长边像素上限（0 表示原生分辨率；1600 在 20:9 手机上正好 1600x720）
    scrcpy_max_fps: int = 60  # 视频流目标帧率上限（60 / 90 / 120）
    scrcpy_bit_rate: int = 8_000_000  # H.264 视频流码率（bps）
    # PC 桌面端（Steam）配置：
    window_title: str = "hololive"  # 匹配窗口标题（"hololive Dreams" / "hololive ドリームス"）
    window_class: str = ""  # 可选：UnityWndClass 等窗口类名
    steam_app_id: str = STEAM_APP_ID
    pc_exe_path: str = ""  # 可选：直接启动的游戏 exe 路径
    pc_input_mode: str = "sendinput"  # 前台键鼠模拟（Steam PC Unity 窗口必需）
    pc_capture_backend: str = "auto"  # PC 端高速抓帧后端：auto（优先 DXGI 桌面复制，自动回退 GDI）/ dxgi / gdi
    # PC 端音游轨道对应的键盘按键（从左到右 6 轨默认 S D F J K L，为空则使用鼠标/触控点击）
    pc_lane_keys: str = "S,D,F,J,K,L"
    # 全局停止快捷键（游戏前台运行中随时按此键立即停止任务：F9 / F10 / F11 / F12 / Pause / End / none）
    stop_hotkey: str = "F9"


@dataclass
class VisionParams:
    """无需谱面文件的实时视觉下落音符检测器参数。"""

    lanes: int = 6  # 轨道数
    lookahead_top: float = 0.24  # 检测窗口上沿相对判定线的比例
    lookahead_bottom: float = 0.045  # 检测窗口下沿相对判定线的比例
    scan_y_offset: float = -0.055  # 采样线相对判定线的屏高偏移（负值表示在判定线上方提前检测）
    scan_band_px: int = 6  # 采样带高度（像素，720p 基准）
    lead_ms: float = 22.0  # 检测到音符后提前/延后触发的补偿（毫秒）
    diff_threshold: float = 38.0  # 触发区相对于轨道基线的亮度/颜色差分阈值
    brightness_diff: float = 38.0  # 同 diff_threshold
    min_brightness: int = 135  # 音符像素最低亮度（过滤暗色背景干扰）
    hold_sustain_threshold: float = 22.0  # 长条保持按住的最小差异阈值
    hold_release_diff: float = 22.0  # 同 hold_sustain_threshold
    flick_red_dominance: float = 28.0  # 粉色/红色滑键 R 通道超出 G 通道的最小阈值
    cooldown_ms: float = 35.0  # 同一轨道两次触发的最短间隔（毫秒）
    min_gap_ms: float = 35.0  # 同 cooldown_ms
    max_hold_ms: float = 8000.0  # 单次长条最长按住时间（防止背景常亮卡死触点）
    tap_hold_ms: float = 25.0  # 单点音符按住时长（毫秒）
    flick_yellow_hue: tuple[int, int] = (16, 40)  # 黄色 Accent/Flick 音符的 HSV 色相范围


VisionPlayParams = VisionParams


@dataclass
class TouchParams:
    """触控动作与滑键参数。"""

    tap_hold_ms: float = 25.0
    flick_distance: float = 0.11
    flick_duration_ms: float = 38.0
    flick_steps: int = 4
    flick_lead_ms: float = 24.0
    flick_neighbor_shift: float = 1.0
    slide_sample_ms: float = 8.0
    slide_release_ms: float = 0.0
    handover_release_ms: float = 20.0
    head_flick_return_ms: float = 80.0
    trace_lead_ms: float = 25.0
    trace_hold_ms: float = 50.0
    finger_gap_ms: float = 20.0
    claim_guard_ms: float = 25.0
    max_fingers: int = 10
    # 10 指 12 小格触屏看谱编译参数
    chart_tap_hold_ms: float = 35.0
    chart_flick_distance: float = 0.18
    chart_flick_duration_ms: float = 42.0
    tap_flick_lead_ms: float = 14.0
    end_flick_lead_ms: float = 12.0
    chart_slide_sample_ms: float = 12.0
    chart_slide_release_ms: float = 15.0
    # 拟人化参数
    jitter_ms: float = 0.0
    great_ratio: float = 0.0
    great_ratio_max: float = 0.0
    position_jitter: float = 0.0


@dataclass
class HumanizeConfig:
    enabled: bool = False
    rest_every_plays: int = 8
    rest_min_s: float = 30.0
    rest_max_s: float = 90.0
    rare_rest_chance: float = 0.12
    long_rest_minutes: float = 75.0
    long_rest_min_s: float = 600.0
    long_rest_max_s: float = 1800.0

    def validate(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("自然操作开关应为 true 或 false")
        if type(self.rest_every_plays) is not int or not 0 <= self.rest_every_plays <= 1000:
            raise ValueError("自然操作休息间隔应为 0~1000 局的整数")
        if not 0 <= self.rest_min_s <= self.rest_max_s <= 3600:
            raise ValueError("自然操作短休息范围应满足 0 ≤ 最短 ≤ 最长 ≤ 3600 秒")


@dataclass
class AutoTuneParams:
    """根据每局结算的 FAST / SLOW 比例自动微调 ``offset_ms``。"""

    enabled: bool = True
    step_ms: float = 1.0
    gain_ms: float = 8.0
    max_step_ms: float = 3.0
    clamp_ms: float = 30.0
    deadband: float = 0.10
    min_samples: int = 10


AutoTuneConfig = AutoTuneParams


@dataclass
class PlayConfig:
    mode: str = "vision"  # vision（实时视觉打歌）/ chart（看谱打歌，无谱自动回退视觉）
    offset_ms: float = 0.0
    chart_offset_ms: float = 0.0  # 看谱模式专用时间偏移（天然 0.0ms 居中，与视觉 AutoTune 隔离）
    chart_humanize_enabled: bool = False  # 看谱拟人化随机偏移总开关（默认关闭；关闭时零行为变化）
    chart_humanize_count: int = 8  # 每局随机偏移的安全单键数 N（0..500）
    chart_humanize_min_ms: float = 28.0  # 额外偏移下限（ms，0..120）
    chart_humanize_max_ms: float = 42.0  # 额外偏移上限（ms，0..120）
    chart_cache_dir: str = "data/charts"  # 公开 .sus 谱面与曲目索引本地缓存目录
    chart_auto_download: bool = True  # 本地无缓存时是否自动从官方白名单 CDN 拉取谱面
    guard_lost_s: float = 2.0
    guard_abort_s: float = 10.0
    guard_life_zero_s: float = 1.5
    vision: VisionParams = field(default_factory=VisionParams)
    touch: TouchParams = field(default_factory=TouchParams)
    humanize: HumanizeConfig = field(default_factory=HumanizeConfig)
    autotune: AutoTuneParams = field(default_factory=AutoTuneParams)


@dataclass
class GameConfig:
    difficulty: str = "expert"  # easy / normal / hard / expert
    live_mode: str = "solo"  # solo / multi_grade / multi_party
    note_speed: float = 10.0
    # 每局消耗的演出能量（0~10），null 为不改游戏内设置
    lb_cost: int | None = None
    lb_auto: bool = False
    lb_refill: bool = False  # 能量不足时用「用道具」下的恢复饮料补充，绝不用红色/蓝色钻石
    lb_refill_limit: int = 0
    # 打歌/清体力执行方式：vision（实时视觉打歌）/ chart（看谱打歌，无谱自动回退视觉）/ auto_ticket（游戏内置 AUTO）
    play_method: str = "vision"

    @property
    def lb_spends(self) -> bool:
        return self.lb_auto or bool(self.lb_cost)


@dataclass
class LoopConfig:
    song: str | None = None  # 指定曲目名称/ID，None 为保持当前曲目或随机
    song_mode: str = "current"  # current / random / list
    song_list: str = ""
    multi_pickup: bool = True  # 共同演出选曲时是否点击 Pickup 加成曲；关闭后按 song_mode / 指定曲名选曲
    multi_reselect_leader: bool = True  # 共同演出难度页是否切换其他领队再切回原领队，规避游戏内领队加成失效 Bug
    difficulty: str = "expert"
    random_each: bool = False
    runs: int = 0  # 0 为不限局数
    clear_boost: bool = False  # 打到演出能量清空为止
    auto_live: bool = False  # 开启游戏内置 AUTO（消耗自动券）
    max_errors: int = 5
    play_retries: int = 2
    ocr_model: str = ""
    target_event_pt: int = 0
    target_event_badges: int = 0
    target_score: int = 0
    ap_s_target: str = ""  # ""=常规打歌；both=补AP+S / ap=仅补AP / s=仅补S
    ap_s_difficulties: str = "expert"  # easy/normal/hard/expert/all 或逗号分隔
    ap_s_max_retries: int = 2  # 单曲单难度最多尝试次数（防止打不过/练度不够死循环）
    ap_s_use_filter: bool = True  # 开启游戏内「筛选 → 未达成AP / 未获得S评分」加速跳过已达标曲目


@dataclass
class NotifyConfig:
    channel: str = ""  # ntfy / serverchan / bark / webhook
    target: str = ""
    events: str = "done,error,maintenance"


@dataclass
class Config:
    device: DeviceConfig = field(default_factory=DeviceConfig)
    game: GameConfig = field(default_factory=GameConfig)
    geometry: GeometryParams = field(default_factory=GeometryParams)
    play: PlayConfig = field(default_factory=PlayConfig)
    autotune: AutoTuneParams = field(default_factory=AutoTuneParams)
    loop: LoopConfig = field(default_factory=LoopConfig)
    notify: NotifyConfig = field(default_factory=NotifyConfig)


def _build(cls: type, data: dict[str, Any], path: str) -> Any:
    hints = get_type_hints(cls)
    kwargs = {}
    for key, value in data.items():
        f = next((f for f in dataclasses.fields(cls) if f.name == key), None)
        if f is None:
            logger.warning("未知配置项 %s.%s，已忽略", path, key)
            continue
        hint = hints[key]
        if dataclasses.is_dataclass(hint):
            if not isinstance(value, dict):
                raise ValueError(f"配置项 {path}.{key} 应为映射")
            kwargs[key] = _build(hint, value, f"{path}.{key}")
        elif hint is float and isinstance(value, int):
            kwargs[key] = float(value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


_TRUE = ("true", "yes", "on", "1")
_FALSE = ("false", "no", "off", "0")


def parse_int_number(raw: Any, *, default: int | None = None) -> int:
    """解析整数输入，兼容千分位逗号/全角逗号/空格/下划线（如 ``2,963,619``）。"""
    if isinstance(raw, bool):
        raise ValueError(f"无效整数：{raw!r}")
    if raw is None:
        if default is not None:
            return default
        raise ValueError("缺少整数值")
    if isinstance(raw, int):
        return raw
    text = str(raw).strip()
    if not text:
        if default is not None:
            return default
        raise ValueError("空字符串不是有效整数")
    cleaned = re.sub(r"[,，_\s]+", "", text)
    if not re.fullmatch(r"[+-]?\d+", cleaned):
        raise ValueError(f"无效整数：{raw!r}")
    return int(cleaned)


def _coerce(hint: Any, raw: str, key: str) -> Any:
    args = typing.get_args(hint)
    if type(None) in args:
        if raw.strip().lower() in ("", "null", "none"):
            return None
        (hint,) = [a for a in args if a is not type(None)]
    try:
        if hint is bool:
            low = raw.strip().lower()
            if low in _TRUE or low in _FALSE:
                return low in _TRUE
            raise ValueError(raw)
        if hint is int:
            return parse_int_number(raw)
        if hint in (float, str):
            return hint(raw.strip() if hint is not str else raw)
    except ValueError:
        raise ValueError(f"配置项 {key} 的值无效：{raw!r}（应为 {hint.__name__}）") from None
    raise ValueError(f"配置项 {key} 不能从命令行修改")


def apply_override(config: Config, key: str, raw: str) -> None:
    obj: Any = config
    parts = key.split(".")
    for i, name in enumerate(parts):
        if not dataclasses.is_dataclass(obj) or name not in {f.name for f in dataclasses.fields(obj)}:
            raise ValueError(f"未知配置项：{key}")
        if i < len(parts) - 1:
            obj = getattr(obj, name)
    hint = get_type_hints(type(obj))[parts[-1]]
    if dataclasses.is_dataclass(hint):
        raise ValueError(f"配置项 {key} 是一个节，请指定到具体字段")
    val = _coerce(hint, raw, key)
    try:
        setattr(obj, parts[-1], val)
    except dataclasses.FrozenInstanceError:
        parent: Any = config
        for name in parts[:-2]:
            parent = getattr(parent, name)
        setattr(parent, parts[-2], dataclasses.replace(obj, **{parts[-1]: val}))


def sync_config_aliases(cfg: Config) -> None:
    """保持关联配置字段一致（如 ``game.play_method`` 与 ``play.mode`` / ``loop.auto_live``）。"""
    # Steam PC 版 Unity 窗口不响应后台 PostMessage，旧配置中的 post/touch 统一迁移为 sendinput
    if str(cfg.device.pc_input_mode or "").strip().lower() not in PC_INPUT_MODES:
        cfg.device.pc_input_mode = "sendinput"
    cap_backend = str(getattr(cfg.device, "pc_capture_backend", "auto") or "auto").strip().lower()
    cfg.device.pc_capture_backend = cap_backend if cap_backend in PC_CAPTURE_BACKENDS else "auto"
    cfg.device.scrcpy_max_size = max(0, int(getattr(cfg.device, "scrcpy_max_size", 1600) or 0))
    cfg.device.scrcpy_max_fps = max(0, int(getattr(cfg.device, "scrcpy_max_fps", 60) or 0))
    cfg.device.scrcpy_bit_rate = max(500_000, int(getattr(cfg.device, "scrcpy_bit_rate", 8_000_000) or 8_000_000))

    from .hotkey import normalize_stop_hotkey

    cfg.device.stop_hotkey = normalize_stop_hotkey(cfg.device.stop_hotkey)

    if cfg.game.live_mode not in LIVE_MODES:
        cfg.game.live_mode = "solo"

    raw_pm = str(cfg.game.play_method or "").strip().lower()
    raw_play_mode = str(cfg.play.mode or "").strip().lower()
    if raw_pm == "auto_ticket":
        cfg.game.play_method = "auto_ticket"
        cfg.loop.auto_live = True
        cfg.play.mode = "vision"
    elif raw_pm == "chart" or (raw_pm in ("", "vision") and raw_play_mode == "chart" and not cfg.loop.auto_live):
        cfg.game.play_method = "chart"
        cfg.loop.auto_live = False
        cfg.play.mode = "chart"
    else:
        cfg.game.play_method = "vision"
        cfg.loop.auto_live = False
        cfg.play.mode = "vision"

    cfg.play.chart_auto_download = bool(cfg.play.chart_auto_download)
    cfg.play.chart_cache_dir = str(cfg.play.chart_cache_dir or "data/charts").strip() or "data/charts"
    cfg.play.chart_humanize_enabled = bool(getattr(cfg.play, "chart_humanize_enabled", False))
    try:
        cfg.play.chart_humanize_count = max(0, min(500, int(getattr(cfg.play, "chart_humanize_count", 8) or 0)))
    except (TypeError, ValueError):
        cfg.play.chart_humanize_count = 8
    try:
        h_min = float(getattr(cfg.play, "chart_humanize_min_ms", 28.0))
    except (TypeError, ValueError):
        h_min = 28.0
    try:
        h_max = float(getattr(cfg.play, "chart_humanize_max_ms", 42.0))
    except (TypeError, ValueError):
        h_max = 42.0
    import math

    h_min = max(0.0, min(120.0, h_min if math.isfinite(h_min) else 28.0))
    h_max = max(0.0, min(120.0, h_max if math.isfinite(h_max) else 42.0))
    if h_min > h_max:
        h_min, h_max = h_max, h_min
    cfg.play.chart_humanize_min_ms = h_min
    cfg.play.chart_humanize_max_ms = h_max

    # 保持顶层 cfg.autotune 与 cfg.play.autotune 双向同步（优先采用被修改的非默认项，之后共享同一对象）
    default_at = AutoTuneParams()
    if cfg.autotune != default_at and cfg.play.autotune == default_at:
        cfg.play.autotune = dataclasses.replace(cfg.autotune)
    cfg.autotune = cfg.play.autotune

    cfg.loop.target_event_pt = max(0, parse_int_number(cfg.loop.target_event_pt, default=0))
    cfg.loop.target_event_badges = max(0, parse_int_number(cfg.loop.target_event_badges, default=0))
    cfg.loop.target_score = max(0, parse_int_number(cfg.loop.target_score, default=0))
    cfg.loop.ap_s_max_retries = max(1, int(cfg.loop.ap_s_max_retries or 2))
    raw_ap_s = str(cfg.loop.ap_s_target or "").strip().lower()
    cfg.loop.ap_s_target = raw_ap_s if raw_ap_s in AP_S_TARGETS else ""

    cfg.loop.multi_pickup = bool(cfg.loop.multi_pickup)
    cfg.loop.multi_reselect_leader = bool(cfg.loop.multi_reselect_leader)

    if cfg.loop.song_mode == "random":
        cfg.loop.random_each = True
    else:
        cfg.loop.random_each = False
        if cfg.loop.song_mode == "list" and cfg.loop.song_list.strip() and not cfg.loop.song:
            songs = parse_song_list(cfg.loop.song_list)
            cfg.loop.song = songs[0] if songs else None

    if cfg.game.difficulty:
        cfg.loop.difficulty = cfg.game.difficulty


_SONG_SPLIT_RE = re.compile(r"[,，;；\r\n]+")


def parse_song_list(raw: str | None) -> list[str]:
    """将用户输入的指定曲名或歌单字符串拆分为非空曲名列表（支持中英文逗号、分号、换行及书名号包裹）。"""
    if not raw:
        return []
    out: list[str] = []
    for part in _SONG_SPLIT_RE.split(str(raw)):
        cleaned = part.strip().strip("《》「」『』\"'")
        if cleaned:
            out.append(cleaned)
    return out


def parse_ap_s_difficulties(raw: str | None) -> tuple[str, ...]:
    """解析补 AP/S 目标难度（支持 ``easy/normal/hard/expert``、``all``/``全部``/``全难度`` 或逗号分隔列表）。"""
    text = str(raw or "").strip().lower()
    if not text:
        return ("expert",)
    if text in ("all", "全部", "全难度"):
        return DIFFICULTIES
    out: list[str] = []
    for part in text.split(","):
        d = part.strip().lower()
        if not d:
            continue
        if d in ("all", "全部", "全难度"):
            return DIFFICULTIES
        if d not in DIFFICULTIES:
            raise ValueError(f"补 AP/S 难度应为 {'/'.join(DIFFICULTIES)} 或 all：{d!r}")
        if d not in out:
            out.append(d)
    if not out:
        return ("expert",)
    return tuple(out)


def load_config(path: str | Path | None) -> Config:
    if path is None or not Path(path).exists():
        if path is not None and str(path) != "config.yaml":
            logger.info("配置文件 %s 不存在，使用默认配置", path)
        return Config()
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = _build(Config, data, "config")
    sync_config_aliases(cfg)
    return cfg


def config_to_dict(config: Config) -> dict[str, Any]:
    return dataclasses.asdict(config)


def save_config(config: Config, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = yaml.safe_dump(config_to_dict(config), allow_unicode=True, sort_keys=False)
    fd, tmp_name = tempfile.mkstemp(prefix=".cfg_", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        os.replace(tmp_name, p)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
