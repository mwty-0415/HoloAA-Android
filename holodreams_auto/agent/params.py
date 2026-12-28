"""界面选项 / 控制器信息 → 子进程的命令行参数（``python -m holodreams_auto agent-run``）。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..config import AP_S_TARGETS, DIFFICULTIES, GLOBAL_PACKAGE, JP_PACKAGE, LB_MAX_COST, LIVE_MODES, PLAY_METHODS, SONG_MODES, TOUCH_MODES, parse_ap_s_difficulties, parse_int_number
from ..device.mumu_ipc import find_dll
from ..notify import CHANNELS as NOTIFY_CHANNELS

PARAM_NODE = "HoloDreamsParam"
TASKS = {
    "start": "启动游戏",
    "daily": "领取奖励",
    "repeat": "重复刷歌",
    "clear_boost": "清体力",
    "score_farm": "刷分",
    "ap_s": "补 AP/S",
    "high_low": "猜高低",
    "fishing": "自动钓鱼",
    "records": "查看统计记录",
    "notify_test": "推送测试",
}
LOCAL_TASKS = {"records", "notify_test"}
RUN_TASKS = ("repeat", "clear_boost", "score_farm")
DAILY_JOBS = ("park", "capsule", "missions", "pass", "event", "shop", "gifts")
NOTIFY_EVENTS = {"all": "done,error,maintenance", "problems": "error,maintenance"}

MUMU_BASE_PORT = 16384
MUMU_PORT_STEP = 32

GAME_LANGUAGES = {
    "default": ("", "auto"),
    "zh_cn": ("", GLOBAL_PACKAGE),
    "zh_tw": ("", GLOBAL_PACKAGE),
    "en": ("", GLOBAL_PACKAGE),
    "ja": ("", JP_PACKAGE),
    "ko": ("ko_kr", GLOBAL_PACKAGE),
}


class ParamError(ValueError):
    """界面传来的参数有问题，消息直接显示给用户。"""


def _mumu_config(info: Mapping[str, Any]) -> Mapping[str, Any] | None:
    config = info.get("config")
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except ValueError:
            return None
    if not isinstance(config, Mapping):
        return None
    mumu = (config.get("extras") or {}).get("mumu")
    return mumu if isinstance(mumu, Mapping) else None


def _mumu_root(adb_path: str) -> str | None:
    if not adb_path:
        return None
    for parent in Path(adb_path).parents:
        try:
            find_dll(str(parent))
        except FileNotFoundError:
            continue
        return str(parent)
    return None


def _mumu_index(serial: str) -> int | None:
    host, sep, port = serial.rpartition(":")
    if not sep or not port.isdigit() or host not in ("127.0.0.1", "localhost"):
        return None
    offset = int(port) - MUMU_BASE_PORT
    if offset < 0 or offset % MUMU_PORT_STEP:
        return None
    return offset // MUMU_PORT_STEP


def device_from_controller(info: Mapping[str, Any]) -> dict[str, str]:
    """界面连接的控制器（``Controller.info``）→ ``device.*`` 配置，支持 MuMu 模拟器（Adb）与 Steam PC 端（Win32）。"""
    ctype = str(info.get("type", "")).strip().lower()
    if ctype == "win32":
        return {"device.backend": "pc"}
    if ctype != "adb":
        raise ParamError(f"不支持的控制器类型：{ctype or '未知'}（请选择 MuMu 模拟器或 Steam PC 桌面版）")
    adb_path = str(info.get("adb_path") or "")
    serial = str(info.get("adb_serial") or "")
    if not serial:
        raise ParamError("没有连接模拟器，请先在界面里选择并连接 MuMu 模拟器")

    mumu = _mumu_config(info) or {}
    root = str(mumu["path"]) if mumu.get("path") else _mumu_root(adb_path)
    index = mumu.get("index")
    index = _mumu_index(serial) if index is None or index == "" else int(index)
    if root is None or index is None:
        # 回退到通用 ADB 后端
        return {
            "device.backend": "adb",
            "device.adb_path": adb_path,
            "device.adb_serial": serial,
        }
    return {
        "device.backend": "mumu",
        "device.mumu_path": root,
        "device.instance": str(index),
        "device.adb_path": adb_path,
        "device.adb_serial": serial,
    }


def _get(attach: Mapping[str, Any], key: str, default: Any = None) -> Any:
    if key in attach:
        return attach[key]
    if default is not None:
        return default
    raise ParamError(f"缺少参数 {key}（{PARAM_NODE}.attach）")


def _choice(attach: Mapping[str, Any], key: str, choices: tuple[str, ...], default: str | None = None) -> str:
    value = str(_get(attach, key, default)).strip().lower()
    if value not in choices:
        raise ParamError(f"参数 {key} 应为 {'/'.join(choices)}：{value}")
    return value


def _int(attach: Mapping[str, Any], key: str, lo: int, hi: int | None = None, default: int | None = None) -> int:
    raw = _get(attach, key, default)
    try:
        value = parse_int_number(raw)
    except ValueError:
        raise ParamError(f"参数 {key} 应为整数：{raw!r}") from None
    if value < lo or (hi is not None and value > hi):
        raise ParamError(f"参数 {key} 应在 {lo}~{hi if hi is not None else '∞'}：{value}")
    return value


def _bool(attach: Mapping[str, Any], key: str, default: bool | None = None) -> bool:
    raw = _get(attach, key, default)
    if isinstance(raw, bool):
        return raw
    low = str(raw).strip().lower()
    if low in ("true", "yes", "1"):
        return True
    if low in ("false", "no", "0"):
        return False
    raise ParamError(f"参数 {key} 应为 true/false：{raw!r}")


def flag(attach: Mapping[str, Any], key: str, default: bool = False) -> bool:
    return _bool(attach, key, default) if key in attach else default


def _lb_cost(attach: Mapping[str, Any], key: str = "lb_cost", lo: int = 0, default: str = "keep") -> dict[str, str]:
    raw = str(_get(attach, key, default)).strip().lower()
    if raw == "auto":
        return {"game.lb_cost": "null", "game.lb_auto": "true"}
    if raw == "keep":
        return {"game.lb_cost": "null", "game.lb_auto": "false"}
    return {"game.lb_cost": str(_int(attach, key, lo, LB_MAX_COST)), "game.lb_auto": "false"}


def _lb_refill(attach: Mapping[str, Any]) -> dict[str, str]:
    if not flag(attach, "lb_refill"):
        return {"game.lb_refill": "false"}
    return {"game.lb_refill": "true", "game.lb_refill_limit": str(_int(attach, "lb_refill_count", 0, default=0))}


def run_settings(task: str, attach: Mapping[str, Any]) -> dict[str, str]:
    if task not in RUN_TASKS:
        raise ParamError(f"未知运行任务：{task}")
    play_method = _choice(attach, "play_method", PLAY_METHODS, default="vision")
    if flag(attach, "auto_live"):
        play_method = "auto_ticket"
    sets: dict[str, str] = {
        "device.touch": _choice(attach, "touch", TOUCH_MODES, default="mumu"),
        "game.difficulty": _choice(attach, "difficulty", DIFFICULTIES, default="expert"),
        "game.live_mode": _choice(attach, "live_mode", LIVE_MODES, default="solo"),
        "game.play_method": play_method,
        "play.mode": "chart" if play_method == "chart" else "vision",
        "loop.song_mode": _choice(attach, "song_mode", SONG_MODES, default="current"),
        "loop.multi_pickup": "false" if str(_get(attach, "multi_pickup", "true")).strip().lower() in ("false", "0", "no", "off") else "true",
        "loop.runs": str(_int(attach, "max_plays", 0, default=0)),
        "loop.target_event_pt": str(_int(attach, "target_event_pt", 0, default=0)),
        "loop.target_event_badges": str(_int(attach, "target_event_badges", 0, default=0)),
        "loop.target_score": str(_int(attach, "target_score", 0, default=0)),
        "loop.auto_live": "true" if play_method == "auto_ticket" else "false",
    }
    if sets["loop.song_mode"] == "list":
        songs = str(_get(attach, "song_list", "")).strip()
        if not songs:
            raise ParamError("选曲方式为歌单时要填写歌单")
        sets["loop.song_list"] = songs
    if task == "repeat":
        sets.update(_lb_cost(attach, "lb_cost", 0))
        sets["loop.clear_boost"] = "false"
    elif task == "score_farm":
        sets.update(_lb_cost(attach, "score_lb_cost", 0, default="0"))
        sets["loop.clear_boost"] = "false"
    else:
        sets.update(_lb_cost(attach, "clear_lb_cost", 1))
        sets["loop.clear_boost"] = "true"
    sets.update(_lb_refill(attach))
    return sets


def _daily_jobs(attach: Mapping[str, Any]) -> str:
    jobs = [job for job in DAILY_JOBS if flag(attach, f"daily_{job}", default=True)]
    if not jobs:
        raise ParamError("领取日常至少要勾选一项")
    return ",".join(jobs)


def _game_language(attach: Mapping[str, Any]) -> dict[str, str]:
    if "game_language" not in attach:
        return {}
    model, package = GAME_LANGUAGES[_choice(attach, "game_language", tuple(GAME_LANGUAGES), default="default")]
    return {
        **({"loop.ocr_model": model} if model else {}),
        **({"device.package": package} if package else {}),
    }


def _notify(attach: Mapping[str, Any]) -> dict[str, str]:
    if "notify_channel" not in attach:
        return {}
    channel = _choice(attach, "notify_channel", ("off", *NOTIFY_CHANNELS), default="off")
    if channel == "off":
        return {"notify.channel": ""}
    return {
        "notify.channel": channel,
        "notify.target": str(_get(attach, "notify_target", "")).strip(),
        "notify.events": NOTIFY_EVENTS[_choice(attach, "notify_events", tuple(NOTIFY_EVENTS), default="all")],
    }


def _set_args(sets: Mapping[str, str]) -> list[str]:
    args: list[str] = []
    for key, value in sets.items():
        args += ["--set", f"{key}={value}"]
    return args


def global_args(attach: Mapping[str, Any]) -> list[str]:
    return ["--json-log", "--stdin-stop", *(["-v"] if flag(attach, "debug_log") else [])]


def worker_args(task: str, attach: Mapping[str, Any], device: Mapping[str, str]) -> list[str]:
    if task == "records":
        return ["records"]
    if task == "notify_test":
        return [*_set_args(_notify(attach)), "notify-test"]
    language = _game_language(attach)
    touch_mode = _choice(attach, "touch", TOUCH_MODES, default="mumu")
    if task == "start":
        sets = {**device, "device.touch": touch_mode}
        tail = ["start"]
    elif task == "daily":
        sets = {**device, "device.touch": touch_mode}
        tail = ["daily", "--jobs", _daily_jobs(attach)]
    elif task == "high_low":
        sets = {**device, "device.touch": touch_mode}
        strategy = _choice(attach, "high_low_strategy", ("legacy", "phased"), default="legacy")
        max_coins = _int(attach, "high_low_max_coins", 0, default=20000)
        tail = ["high-low", "--strategy", strategy, "--max-coins", str(max_coins)]
    elif task == "fishing":
        sets = {**device, "device.touch": touch_mode}
        catches = _int(attach, "fishing_target_catches", 0, default=0)
        tail = ["fishing", "--target-catches", str(catches), "--stop-hotkey", "none"]
    elif task == "ap_s":
        sets = {**device, "device.touch": touch_mode}
        target = _choice(attach, "ap_s_target", AP_S_TARGETS, default="both")
        raw_diff = str(_get(attach, "ap_s_difficulty", "expert")).strip().lower()
        try:
            diffs = parse_ap_s_difficulties(raw_diff)
        except ValueError as e:
            raise ParamError(str(e)) from None
        retries = _int(attach, "ap_s_retries", 1, 20, default=2)
        max_plays = _int(attach, "ap_s_max_plays", 0, default=0)
        play_method = _choice(attach, "ap_s_play_method", PLAY_METHODS, default="vision")
        lb_raw = str(_get(attach, "ap_s_lb_cost", "0")).strip().lower()
        tail = [
            "ap-s",
            "--target",
            target,
            "-d",
            ",".join(diffs),
            "--retries",
            str(retries),
            "-n",
            str(max_plays),
            "--play-mode",
            play_method,
        ]
        if lb_raw == "auto":
            tail.append("--lb-auto")
        elif lb_raw == "keep":
            tail.append("--lb-keep")
        else:
            tail += ["--lb-cost", str(_int(attach, "ap_s_lb_cost", 0, LB_MAX_COST, default=0))]
        if not flag(attach, "ap_s_use_filter", default=True):
            tail.append("--no-game-filter")
    else:
        sets = {**device, **run_settings(task, attach)}
        tail = ["run"]
    sets.update(language)
    sets.update(_notify(attach))
    return _set_args(sets) + tail


def agent_argv(payload: Any) -> tuple[str, list[str]]:
    if not isinstance(payload, Mapping):
        raise ParamError("任务参数格式不对")
    task = str(payload.get("task", ""))
    if task not in TASKS:
        raise ParamError(f"未知任务：{task}")
    attach = payload.get("attach") or {}
    controller = payload.get("controller") or {}
    if not isinstance(attach, Mapping) or not isinstance(controller, Mapping):
        raise ParamError("任务参数格式不对")
    device = {} if task in LOCAL_TASKS else device_from_controller(controller)
    return task, [*global_args(attach), *worker_args(task, attach, device)]
