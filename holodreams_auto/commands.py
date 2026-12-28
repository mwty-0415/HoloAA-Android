"""需要连接设备的命令（截图、界面识别、启动游戏、一键日常、连续打歌/清体力、单曲视觉打歌）。"""

from __future__ import annotations

import argparse
import logging
import math
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .config import (
    AP_S_TARGETS,
    DIFFICULTIES,
    LB_MAX_COST,
    LIVE_MODES,
    PLAY_METHODS,
    SONG_MODES,
    Config,
    parse_ap_s_difficulties,
    parse_int_number,
    sync_config_aliases,
)
from .context import SetupError, launch_game, make_navigator, open_context, open_device, open_ocr
from .geometry import Geometry
from .records import RecordStore

logger = logging.getLogger("holodreams_auto")

MAX_GREAT_RATIO = 0.2
MAX_JITTER_MS = 20.0
NATURAL_GREAT_RATIO = (0.01, 0.05)
NATURAL_JITTER_MS = 8.0


def _parse_int_arg(text: str) -> int:
    try:
        return parse_int_number(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"无效整数：{text!r}（支持如 2,963,619）") from None


def _parse_point(text: str) -> tuple[int, int]:
    x, y = (int(v.strip()) for v in text.split(","))
    return x, y


def _tap_all(touch, points: list[tuple[int, int]], gap_s: float) -> None:
    for i, (x, y) in enumerate(points):
        if i:
            time.sleep(gap_s)
        touch.tap(x, y)


def overlay_geometry(frame: np.ndarray, geo: Geometry, cfg: Config) -> np.ndarray:
    """在截图上叠加判定线、消失线、6 条音轨边界以及视觉模式的采样带，方便核对几何参数。"""
    out = frame.copy()
    h, w = out.shape[:2]
    jy = round(geo.judge_y)
    hy = round(geo.horizon_y)

    # 消失线（青色）与判定线（绿色）
    if 0 <= hy < h:
        cv2.line(out, (0, hy), (w - 1, hy), (255, 255, 0), 1)
    cv2.line(out, (0, jy), (w - 1, jy), (0, 255, 0), 2)

    # 6 条轨道的分界线（从 top 到判定线）
    lanes = cfg.geometry.lanes
    top_y = round(0.02 * h)
    for idx in range(lanes + 1):
        unit = idx * (24.0 / lanes)
        x_bot = round(geo.x_at(unit))
        x_top = round(geo.x_at(unit, top_y))
        cv2.line(out, (x_top, top_y), (x_bot, jy), (0, 200, 255), 1)

    # 实时视觉检测采样带（洋红色框）
    vp = cfg.play.vision
    scan_center_y = round(geo.judge_y + vp.scan_y_offset * h)
    band_half = max(2, round(vp.scan_band_px * h / 720 / 2))
    y0 = max(0, scan_center_y - band_half)
    y1 = min(h - 1, scan_center_y + band_half)
    x_left = round(geo.x_at(0.0, scan_center_y))
    x_right = round(geo.x_at(24.0, scan_center_y))
    cv2.rectangle(out, (x_left, y0), (x_right, y1), (255, 0, 255), 2)
    cv2.putText(
        out,
        f"JudgeY={jy} ScanY={scan_center_y}",
        (max(10, x_left), max(20, y0 - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 0, 255),
        2,
    )
    return out


def overlay_grid(frame: np.ndarray, step: int = 100) -> np.ndarray:
    """在截图上叠加 1280x720 坐标网格，方便校准按钮与 ROI 坐标。"""
    out = frame.copy()
    h, w = out.shape[:2]
    sx, sy = w / 1280.0, h / 720.0
    for dx in range(0, 1281, step):
        px = round(dx * sx)
        cv2.line(out, (px, 0), (px, h - 1), (180, 180, 180), 1)
        cv2.putText(out, str(dx), (px + 3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    for dy in range(0, 721, step):
        py = round(dy * sy)
        cv2.line(out, (0, py), (w - 1, py), (180, 180, 180), 1)
        cv2.putText(out, str(dy), (4, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return out


def cmd_screenshot(cfg: Config, args) -> int:
    with open_device(cfg) as (source, _):
        frame, _ = source.grab()
    if args.overlay:
        h, w = frame.shape[:2]
        frame = overlay_geometry(frame, Geometry(w, h, cfg.geometry), cfg)
    if getattr(args, "grid", False):
        frame = overlay_grid(frame)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame)
    print(out)
    return 0


def cmd_look(cfg: Config, args) -> int:
    """识别当前画面（调试导航与多语言 OCR 用）。"""
    from .nav.screens import LEVEL_ROI, Screen, note_speed, parse_level, unit_confirm_song

    ocr = open_ocr(cfg)
    with open_device(cfg) as (source, touch):
        nav = make_navigator(cfg, source, touch, ocr=ocr, stop=args.stop)
        screen, items = nav.look(blocking_ok=True)
        if args.save:
            print(nav.save_debug("look"))
        frame = nav._frame
    print(f"画面：{screen}（{screen.name}）")
    if screen is Screen.UNIT_CONFIRM and frame is not None:
        title, diff = unit_confirm_song(items)
        lv = parse_level(ocr.read_text(frame, LEVEL_ROI))
        print(f"曲名：{title!r}，难度：{diff}，等级：{lv}")
    elif screen is Screen.LIVE_OPTIONS:
        print(f"节奏图示速度：{note_speed(items)}")
    if args.verbose_ocr:
        for it in items:
            print(f"  ({it.x:4.0f},{it.y:4.0f},{it.w:4.0f},{it.h:3.0f}) {it.text}")
    return 0


def cmd_start(cfg: Config, args) -> int:
    """游戏没在运行时启动它，然后等到进入游戏（标题画面、数据下载、登录奖励、公告都会处理掉）。"""
    from .runner import NavigationError

    launch_game(cfg)
    with open_device(cfg) as (source, touch):
        nav = make_navigator(cfg, source, touch, stop=args.stop)
        try:
            screen = nav.ensure_in_game(args.timeout)
        except NavigationError as e:
            if args.stop.is_set():
                logger.info("已停止")
                return 130
            logger.error("%s", e)
            return 1
    logger.info("已进入游戏（%s）", screen)
    return 0


def _daily_jobs(text: str) -> list[str]:
    from .nav.daily import DAILY_JOBS

    jobs = [j.strip() for j in text.split(",") if j.strip()]
    bad = [j for j in jobs if j not in DAILY_JOBS]
    if bad or not jobs:
        raise argparse.ArgumentTypeError(f"应为 {','.join(DAILY_JOBS)} 中的若干项（逗号分隔）")
    return jobs


def cmd_daily(cfg: Config, args) -> int:
    """领取日常奖励（游戏没在运行时先启动），最后停在主界面。"""
    from .nav.daily import DAILY_JOBS
    from .runner import NavigationError

    jobs = args.jobs or list(DAILY_JOBS)
    store = RecordStore("data")
    launch_game(cfg)
    with open_device(cfg) as (source, touch):
        nav = make_navigator(cfg, source, touch, stop=args.stop, store=store)
        try:
            nav.go_home(timeout_s=180.0)
            failed = nav.run_daily(jobs)
        except NavigationError as e:
            if args.stop.is_set():
                logger.info("已停止")
                return 130
            logger.error("%s", e)
            return 1
    if failed:
        logger.error("日常领取有项目出错：%s", "、".join(failed))
        return 1
    logger.info("日常领取完成")
    return 0


def check_run_config(cfg: Config) -> None:
    """连续打歌/清体力前校验配置。"""
    sync_config_aliases(cfg)
    if cfg.game.difficulty not in DIFFICULTIES:
        raise SetupError(f"难度应为 {'/'.join(DIFFICULTIES)}：{cfg.game.difficulty}")
    if cfg.game.live_mode not in LIVE_MODES:
        raise SetupError(f"演出模式应为 {'/'.join(LIVE_MODES)}：{cfg.game.live_mode}")
    if cfg.loop.song_mode not in SONG_MODES:
        raise SetupError(f"选曲方式应为 {'/'.join(SONG_MODES)}：{cfg.loop.song_mode}")
    if cfg.game.play_method not in PLAY_METHODS:
        raise SetupError(f"执行方式应为 {'/'.join(PLAY_METHODS)}：{cfg.game.play_method}")
    if cfg.game.lb_cost is not None and cfg.game.lb_cost not in range(LB_MAX_COST + 1):
        raise SetupError(f"每局 LB 消耗应为 0~{LB_MAX_COST}：{cfg.game.lb_cost}")
    if cfg.loop.clear_boost and cfg.game.live_mode != "multi_party" and cfg.game.lb_cost == 0 and not cfg.game.lb_auto:
        raise SetupError(
            f"清体力不能将单局消耗固定为 0（请设为 1~{LB_MAX_COST}、自动或保持游戏设置）"
        )
    if cfg.game.lb_refill_limit < 0:
        raise SetupError(f"用道具补充 LB 的上限应为 0（不限）或正整数：{cfg.game.lb_refill_limit}")
    if cfg.loop.target_event_pt < 0:
        raise SetupError(f"目标累计活动Pt应为 0（不限）或正整数：{cfg.loop.target_event_pt}")
    if cfg.loop.target_event_badges < 0:
        raise SetupError(f"目标持有活动徽章应为 0（不限）或正整数：{cfg.loop.target_event_badges}")
    if cfg.loop.target_score < 0:
        raise SetupError(f"目标单局分数应为 0（不限）或正整数：{cfg.loop.target_score}")
    touch = cfg.play.touch
    if not 0 <= touch.great_ratio <= MAX_GREAT_RATIO:
        raise SetupError(f"故意打 GREAT 的比例应在 0~{MAX_GREAT_RATIO}：{touch.great_ratio}")
    if not 0 <= touch.jitter_ms <= MAX_JITTER_MS:
        raise SetupError(f"时机随机偏移应在 0~{MAX_JITTER_MS:g}ms：{touch.jitter_ms}")
    if not 0 <= touch.position_jitter <= 1:
        raise SetupError(f"触控位置随机应在 0~1：{touch.position_jitter}")
    try:
        cfg.play.humanize.validate()
    except ValueError as e:
        raise SetupError(str(e)) from None


def natural_defaults(cfg: Config) -> None:
    touch = cfg.play.touch
    if cfg.play.humanize.enabled is not True:
        return
    if touch.great_ratio <= 0:
        touch.great_ratio, touch.great_ratio_max = NATURAL_GREAT_RATIO
    touch.jitter_ms = max(touch.jitter_ms, NATURAL_JITTER_MS)


def _add_chart_humanize_arguments(sp: argparse.ArgumentParser) -> None:
    """为支持看谱打歌的子命令注册统一的拟人化随机偏移覆盖参数。"""
    sp.add_argument(
        "--humanize-count",
        type=int,
        default=None,
        help="看谱拟人化：每局随机偏移的安全单键数 N（0..500；0 强制关闭，>0 强制启用）",
    )
    sp.add_argument(
        "--humanize-min-ms",
        type=float,
        default=None,
        help="看谱拟人化：额外随机偏移下限（ms，0..120）",
    )
    sp.add_argument(
        "--humanize-max-ms",
        type=float,
        default=None,
        help="看谱拟人化：额外随机偏移上限（ms，0..120）",
    )


def _apply_chart_humanize_args(cfg: Config, args) -> None:
    """将 CLI 传入的 --humanize-* 参数覆写到 cfg.play（未传时保持 config.yaml 默认值）。"""
    raw_cnt = getattr(args, "humanize_count", None)
    raw_min = getattr(args, "humanize_min_ms", None)
    raw_max = getattr(args, "humanize_max_ms", None)
    if raw_cnt is None and raw_min is None and raw_max is None:
        return
    if raw_cnt is not None:
        h_cnt = max(0, min(500, int(raw_cnt)))
        cfg.play.chart_humanize_count = h_cnt
        cfg.play.chart_humanize_enabled = h_cnt > 0
    if raw_min is not None:
        val = float(raw_min)
        if math.isfinite(val):
            cfg.play.chart_humanize_min_ms = max(0.0, min(120.0, val))
    if raw_max is not None:
        val = float(raw_max)
        if math.isfinite(val):
            cfg.play.chart_humanize_max_ms = max(0.0, min(120.0, val))
    if cfg.play.chart_humanize_min_ms > cfg.play.chart_humanize_max_ms:
        cfg.play.chart_humanize_min_ms, cfg.play.chart_humanize_max_ms = (
            cfg.play.chart_humanize_max_ms,
            cfg.play.chart_humanize_min_ms,
        )


def drop_refill_without_cost(cfg: Config) -> None:
    if cfg.game.lb_refill and cfg.game.lb_cost == 0 and not cfg.game.lb_auto:
        logger.info("每局消耗设为 0，不用道具补充演出能量")
        cfg.game.lb_refill = False


def cmd_run(cfg: Config, args) -> int:
    """全自动循环：从当前画面导航到个人演出，执行实时视觉打歌 / 内置 AUTO 清体力。"""
    from .runner import NavigationError, Runner

    if args.difficulty:
        cfg.game.difficulty = args.difficulty
        cfg.loop.difficulty = args.difficulty
    if args.live_mode:
        cfg.game.live_mode = args.live_mode
    if args.mode:
        cfg.loop.song_mode = args.mode
    if args.song is not None:
        cfg.loop.song = args.song
        cfg.loop.song_list = args.song
        if not args.mode and cfg.loop.song_mode == "random" and args.song.strip():
            cfg.loop.song_mode = "list"
    if getattr(args, "multi_pickup", None) is not None:
        cfg.loop.multi_pickup = bool(args.multi_pickup)
    if getattr(args, "multi_reselect_leader", None) is not None:
        cfg.loop.multi_reselect_leader = bool(args.multi_reselect_leader)
    if args.max_plays is not None:
        cfg.loop.runs = args.max_plays
    if args.target_pt is not None:
        cfg.loop.target_event_pt = args.target_pt
    if args.target_badges is not None:
        cfg.loop.target_event_badges = args.target_badges
    if args.target_score is not None:
        cfg.loop.target_score = args.target_score
    if args.lb_cost is not None:
        cfg.game.lb_cost = args.lb_cost
    if args.lb_auto:
        cfg.game.lb_auto = True
    if args.auto_live:
        cfg.loop.auto_live = True
        cfg.game.play_method = "auto_ticket"
        cfg.play.mode = "vision"
    if args.play_mode:
        cfg.game.play_method = args.play_mode
        cfg.loop.auto_live = args.play_mode == "auto_ticket"
        cfg.play.mode = "chart" if args.play_mode == "chart" else "vision"
    if getattr(args, "chart_offset", None) is not None:
        cfg.play.chart_offset_ms = max(-200.0, min(200.0, float(args.chart_offset)))
    _apply_chart_humanize_args(cfg, args)
    if args.lb_refill is not None:
        cfg.game.lb_refill = True
        cfg.game.lb_refill_limit = args.lb_refill
    if args.until_lb_empty:
        cfg.loop.clear_boost = True
    elif args.no_until_lb_empty:
        cfg.loop.clear_boost = False
    if cfg.game.live_mode == "multi_party":
        # 组排模式：在房间内持续循环直到手动停止，不因演出能量清零自动退出房间
        cfg.loop.clear_boost = False
    elif cfg.game.live_mode == "solo":
        cfg.loop.multi_pickup = False
        cfg.loop.multi_reselect_leader = False

    natural_defaults(cfg)
    check_run_config(cfg)
    drop_refill_without_cost(cfg)

    stop = args.stop
    launch_game(cfg)
    with open_context(cfg, stop) as ctx:
        runner = Runner(cfg, ctx.nav, ctx.session, ctx.store, stop=stop)
        try:
            completed = runner.run()
        except KeyboardInterrupt:
            stop.set()
            logger.info("已中断")
            return 130
        except NavigationError as e:
            if stop.is_set():
                logger.info("已停止")
                return 130
            logger.error("%s", e)
            return 1
        finally:
            args.notified = bool(getattr(runner, "notified", False))
    args.summary = f"已完成 {completed} 局演出"
    return 0


def cmd_ap_s(cfg: Config, args) -> int:
    """补 AP / S 模式：在个人演出选曲列表识别曲目是否达成完美 (AP) 与 S 评级，未达成则进入补打。"""
    from .runner import NavigationError, Runner

    try:
        diffs = parse_ap_s_difficulties(args.difficulty)
    except ValueError as e:
        raise SetupError(str(e)) from None

    if args.retries < 1:
        raise SetupError(f"单曲最多尝试次数应为正整数：{args.retries}")

    cfg.game.live_mode = "solo"
    cfg.game.difficulty = diffs[0]
    cfg.loop.difficulty = diffs[0]
    cfg.loop.clear_boost = False
    cfg.loop.target_event_pt = 0
    cfg.loop.target_event_badges = 0
    cfg.loop.target_score = 0
    cfg.loop.ap_s_target = args.target
    cfg.loop.ap_s_difficulties = ",".join(diffs)
    cfg.loop.ap_s_max_retries = args.retries
    cfg.loop.ap_s_use_filter = bool(args.game_filter)
    cfg.loop.runs = max(0, int(args.max_plays or 0))

    if args.lb_auto:
        cfg.game.lb_auto = True
        cfg.game.lb_cost = None
    elif args.lb_keep:
        cfg.game.lb_auto = False
        cfg.game.lb_cost = None
    else:
        cfg.game.lb_auto = False
        cfg.game.lb_cost = 0 if args.lb_cost is None else int(args.lb_cost)

    play_mode = args.play_mode or "vision"
    cfg.game.play_method = play_mode
    cfg.loop.auto_live = play_mode == "auto_ticket"
    cfg.play.mode = "chart" if play_mode == "chart" else "vision"
    if getattr(args, "chart_offset", None) is not None:
        cfg.play.chart_offset_ms = max(-200.0, min(200.0, float(args.chart_offset)))
    _apply_chart_humanize_args(cfg, args)

    natural_defaults(cfg)
    check_run_config(cfg)
    drop_refill_without_cost(cfg)

    stop = args.stop
    launch_game(cfg)
    with open_context(cfg, stop) as ctx:
        runner = Runner(cfg, ctx.nav, ctx.session, ctx.store, stop=stop)
        try:
            completed = runner.run_ap_s()
        except KeyboardInterrupt:
            stop.set()
            logger.info("补 AP/S 已中断")
            return 130
        except NavigationError as e:
            if stop.is_set():
                logger.info("已停止")
                return 130
            logger.error("%s", e)
            return 1
        finally:
            args.notified = bool(getattr(runner, "notified", False))
    args.summary = runner.last_ap_s_summary or f"补 AP/S 结束，共完成 {completed} 局"
    return 0


_STANDALONE_OCR_NOISE_EXACT = frozenset(
    {
        "大家一起玩节奏游戏",
        "大家一起玩",
        "节奏游戏",
        "分数比拼",
        "技术比拼",
        "悠闲技术比拼",
        "错漏比拼",
        "生存比拼",
        "选择模式",
        "模式选择",
        "匹配中",
        "正在匹配",
        "等待其他玩家",
        "等待玩家",
        "等待房主",
        "多人等候室",
        "共同演出",
        "个人演出",
        "编队确认",
        "乐曲选择",
        "演出首页",
        "开始演出",
        "自动演出",
        "消耗lb",
        "合计加成",
        "活动获得加成",
        "演出前选项设置",
        "节奏图示速度",
        "小队总分",
        "评定值",
        "筛选",
        "搜索",
        "随机选曲",
        "系统生成",
        "pickup",
        "livestart",
        "multimode",
        "solomode",
        "grademode",
        "private",
        "free",
        "waiting",
        "loading",
        "nowloading",
        "connecting",
        "perfect",
        "great",
        "good",
        "bad",
        "miss",
        "combo",
        "score",
        "rank",
        "clear",
        "fullcombo",
        "allperfect",
        "result",
        "next",
        "retry",
        "cancel",
        "confirm",
        "ok",
        "决定",
        "确定",
        "取消",
        "返回",
        "准备",
        "准备完成",
        "开始",
        "结束",
    }
)

_STANDALONE_OCR_NOISE_SUBSTR = (
    "大家一起玩节奏游戏",
    "悠闲技术比拼",
    "分数比拼",
    "技术比拼",
    "错漏比拼",
    "生存比拼",
    "选择模式",
    "等待其他玩家",
    "匹配中",
    "正在匹配",
    "多人等候室",
    "合计加成",
    "活动获得加成",
    "节奏图示速度",
    "演出前选项设置",
    "nowloading",
    "searchingforplayers",
)

_STANDALONE_SINGLE_CHAR_BLOCK = frozenset("门月日几凡上下左右中开关是否好新全无选定退回大小高中低人房队曲")


def _clean_ocr_compact(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", str(text or "")).lower()


def _is_standalone_noise_text(text: str) -> bool:
    raw = str(text or "").strip()
    if not raw:
        return True
    comp = _clean_ocr_compact(raw)
    if not comp:
        return True
    if comp in _STANDALONE_OCR_NOISE_EXACT:
        return True
    if any(sub in comp for sub in _STANDALONE_OCR_NOISE_SUBSTR):
        return True
    if re.fullmatch(r"[\d/:.,%+xX×-]+", raw):
        return True
    if re.fullmatch(r"(?:lv\.?|level)\s*\d+", raw, re.I):
        return True
    if len(comp) == 1 and comp in _STANDALONE_SINGLE_CHAR_BLOCK:
        return True
    if comp.isascii() and len(comp) < 3:
        return True
    return False


def _detect_song_and_difficulty_from_ocr(
    items: list,
    *,
    cache_dir: str | Path,
    explicit_difficulty: str | None = None,
    default_difficulty: str = "expert",
    auto_fetch: bool = False,
) -> tuple[str, dict, str, str] | None:
    """从任意界面（含「大家一起玩节奏游戏」等非标准比拼准备页）的全屏 OCR 文本中提取高置信度曲目与难度。

    返回 ``(music_id, info, matched_title, resolved_difficulty)``，未唯一高置信命中时返回 ``None``。
    """
    from .nav.screens import parse_difficulty, parse_level, unit_confirm_song
    from .player.chart import resolve_song

    if not items:
        return None

    exp_diff = str(explicit_difficulty or "").strip().lower()
    if exp_diff in DIFFICULTIES:
        target_diff = exp_diff
    else:
        _, uc_diff = unit_confirm_song(items)
        found_diffs: list[str] = []
        for it in items:
            d = parse_difficulty(it.text)
            if d and d not in found_diffs:
                found_diffs.append(d)
        if len(found_diffs) == 1:
            target_diff = found_diffs[0]
        elif uc_diff in DIFFICULTIES and len(found_diffs) <= 2:
            target_diff = uc_diff
        else:
            target_diff = default_difficulty if default_difficulty in DIFFICULTIES else "expert"

    candidates: list[str] = []
    seen_cands: set[str] = set()

    def _add_cand(txt: str) -> None:
        t = str(txt or "").strip()
        if not t or _is_standalone_noise_text(t):
            return
        if parse_difficulty(t) is not None and _clean_ocr_compact(t) in DIFFICULTIES:
            return
        if parse_level(t) is not None:
            return
        key = _clean_ocr_compact(t)
        if key and key not in seen_cands:
            seen_cands.add(key)
            candidates.append(t)

    uc_title, _ = unit_confirm_song(items)
    if uc_title:
        _add_cand(uc_title)

    # 扫描画面全部 OCR 文本行并支持同行相邻片段拼接（兼容非标准界面任意位置的曲名）
    sorted_items = sorted(items, key=lambda it: (round(it.cy / 16.0), it.x))
    lines: list[list] = []
    for it in sorted_items:
        if lines and abs(it.cy - lines[-1][0].cy) <= 18.0:
            lines[-1].append(it)
        else:
            lines.append([it])

    for line in lines:
        line_sorted = sorted(line, key=lambda it: it.x)
        if len(line_sorted) >= 2:
            joined_parts = [it.text.strip() for it in line_sorted if not _is_standalone_noise_text(it.text)]
            if len(joined_parts) >= 2:
                _add_cand(" ".join(joined_parts))
        for it in line_sorted:
            _add_cand(it.text)

    for cand in candidates:
        hit = resolve_song(cand, target_diff, cache_dir=cache_dir, auto_fetch=auto_fetch)
        if hit is not None:
            music_id, info = hit
            titles = info.get("titles") or {}
            matched_title = titles.get("chs") or titles.get("eng") or titles.get("jpn") or music_id
            return music_id, info, matched_title, target_diff
    return None


def _sleep_interruptible(stop: threading.Event | None, seconds: float, step: float = 0.08) -> bool:
    """可中断休眠；若期间收到 stop 信号返回 True。"""
    deadline = time.monotonic() + max(0.0, seconds)
    while time.monotonic() < deadline:
        if stop is not None and stop.is_set():
            return True
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        time.sleep(min(step, rem))
    return bool(stop is not None and stop.is_set())


def _log_standalone_outcome(outcome, round_idx: int) -> None:
    if outcome.chart_stats is not None:
        cs = outcome.chart_stats
        sync_s = cs.sync_summary or {}
        mean_sgn = float(sync_s.get("signed_mean_ms", 0.0))
        med_sgn = float(sync_s.get("signed_median_ms", 0.0))
        msg = (
            f"第 {round_idx} 局看谱打歌完成：共处理 {cs.frames} 帧（{cs.fps:.1f} FPS），"
            f"发送动作 {cs.actions_sent} 次（跳过 {cs.actions_skipped_late}），"
            f"对拍 p50={sync_s.get('abs_err_p50_ms', 0.0)}ms / p95={sync_s.get('abs_err_p95_ms', 0.0)}ms，"
            f"均值偏置 {mean_sgn:+.2f}ms / 中位 {med_sgn:+.2f}ms"
        )
        logger.info("%s", msg)
        print(msg)
    elif outcome.vision_stats is not None:
        vs = outcome.vision_stats
        msg = (
            f"第 {round_idx} 局视觉打歌完成：共处理 {vs.frames} 帧（{vs.fps:.1f} FPS），"
            f"触发单点 {vs.taps} 次、滑键 {vs.flicks} 次、长条保持 {vs.hold_ticks} 帧"
        )
        logger.info("%s", msg)
        print(msg)


def cmd_play(cfg: Config, args) -> int:
    """独立打歌（仅打歌 / 测上限）：绝不点击任何菜单，被动检测演奏 HUD 后看谱或视觉打歌，支持自动识曲与连续待命。"""
    from .player.chart import ChartError, load_chart, resolve_song
    from .player.guard import life_fill, pause_visible
    from .player.session import PlaySession

    raw_mode = getattr(args, "play_mode", None)
    if raw_mode:
        cfg.game.play_method = raw_mode
        cfg.play.mode = "chart" if raw_mode == "chart" else "vision"
        cfg.loop.auto_live = False
    elif cfg.game.play_method == "chart" or cfg.play.mode == "chart":
        cfg.game.play_method = "chart"
        cfg.play.mode = "chart"
    else:
        cfg.play.mode = "vision"

    if args.offset is not None:
        if cfg.play.mode == "chart":
            cfg.play.chart_offset_ms = args.offset
        else:
            cfg.play.offset_ms = args.offset

    _apply_chart_humanize_args(cfg, args)

    raw_song_arg = getattr(args, "song", None)
    fixed_song = str(raw_song_arg).strip() if raw_song_arg is not None and str(raw_song_arg).strip() else None
    raw_diff_arg = getattr(args, "difficulty", None)
    explicit_diff = (
        str(raw_diff_arg).strip().lower()
        if raw_diff_arg is not None and str(raw_diff_arg).strip().lower() in DIFFICULTIES
        else None
    )
    default_diff = (
        explicit_diff
        or (cfg.game.difficulty if cfg.game.difficulty in DIFFICULTIES else "expert")
    )
    loop_mode = bool(getattr(args, "loop", False))
    raw_auto_detect = getattr(args, "auto_detect", None)
    auto_detect = (
        (cfg.play.mode == "chart" and fixed_song is None)
        if raw_auto_detect is None
        else bool(raw_auto_detect)
    )
    raw_life_guard = getattr(args, "life_guard", None)
    use_life_guard = False if raw_life_guard is None else bool(raw_life_guard)

    cache_dir = str(getattr(cfg.play, "chart_cache_dir", "data/charts") or "data/charts")
    auto_dl = bool(getattr(cfg.play, "chart_auto_download", True))
    stop = args.stop

    def _preload_song_chart(song_query: str, target_diff: str) -> tuple[str, str, str, object | None]:
        """解析曲目并预加载 .sus 谱面，避免开歌瞬间临时读盘编译拖慢首拍锁定。"""
        hit = resolve_song(song_query, target_diff, cache_dir=cache_dir, auto_fetch=auto_dl)
        if hit is None:
            return song_query, song_query, target_diff, None
        mid, info = hit
        titles = info.get("titles") or {}
        m_title = titles.get("chs") or titles.get("eng") or titles.get("jpn") or mid
        try:
            ch = load_chart(mid, target_diff, cache_dir=cache_dir, auto_fetch=auto_dl)
            return mid, m_title, target_diff, ch
        except (ChartError, OSError, ValueError) as exc:
            logger.warning("⚠️ [独立打歌] 预加载谱面 %s [%s] 失败（%s），将自动回退视觉", mid, target_diff.upper(), exc)
            return mid, m_title, target_diff, None

    ocr = None
    if auto_detect and cfg.play.mode == "chart":
        try:
            ocr = open_ocr(cfg)
        except Exception as exc:
            logger.warning("⚠️ [独立打歌] 初始化自动识曲 OCR 失败（%s），未指定曲目时将自动回退视觉打歌", exc)
            ocr = None

    completed_rounds = 0
    with open_device(cfg) as (source, touch):
        session = PlaySession(cfg, source, touch)
        _tap_all(touch, [_parse_point(p) for p in args.tap], args.tap_gap)
        grab_fg_fn = getattr(source, "grab_foreground", None)
        has_fg_grab = callable(grab_fg_fn)

        def _grab_full():
            res = grab_fg_fn() if has_fg_grab else source.grab()
            if isinstance(res, tuple) and len(res) >= 2:
                return res[0]
            return res

        fixed_mid: str | None = None
        fixed_title: str | None = fixed_song
        fixed_chart = None
        if fixed_song and cfg.play.mode == "chart":
            fixed_mid, fixed_title, _, fixed_chart = _preload_song_chart(fixed_song, default_diff)
            if fixed_chart is not None:
                logger.info(
                    "🎵 [独立打歌·固定曲目] 已预加载：《%s》[%s] (%s, %d notes)",
                    fixed_title,
                    default_diff.upper(),
                    fixed_mid,
                    fixed_chart.computed_note_count,
                )

        use_passive_wait = loop_mode or auto_detect
        if not use_passive_wait:
            try:
                outcome = session.play(
                    stop=stop,
                    song_name=fixed_title or cfg.loop.song,
                    difficulty=default_diff,
                    check_life_zero=use_life_guard,
                    preloaded_chart=fixed_chart,
                )
                completed_rounds += 1
                _log_standalone_outcome(outcome, completed_rounds)
            except KeyboardInterrupt:
                stop.set()
                raise
            finally:
                try:
                    touch.release_all()
                except Exception:
                    pass
            args.summary = f"独立打歌完成 {completed_rounds} 局"
            return 0

        logger.info(
            "🎮 [独立打歌] 待命中（模式=%s，连续待命=%s，自动识曲=%s，血条守卫=%s，绝不点击任何菜单；按停止热键随时退出）",
            "看谱" if cfg.play.mode == "chart" else "实时视觉",
            "开启" if loop_mode else "单局",
            "开启" if auto_detect else "关闭",
            "开启" if use_life_guard else "关闭",
        )

        try:
            while not stop.is_set():
                cur_mid: str | None = fixed_mid
                cur_song: str | None = fixed_title
                cur_diff: str = default_diff
                cur_chart = fixed_chart

                pause_tpl = session.guard_template if session.guard_template is not None else session.pause_template
                if pause_tpl is not None:
                    pause_streak = 0
                    last_ocr_t = -1e9
                    while not stop.is_set():
                        full = _grab_full()
                        if full is not None and full.size > 0 and pause_visible(full, pause_tpl):
                            pause_streak += 1
                            hud_ready = (life_fill(full) > 0.15) or ((not use_life_guard) and pause_streak >= 2)
                            if hud_ready:
                                break
                            if _sleep_interruptible(stop, 0.06, step=0.03):
                                break
                            continue
                        pause_streak = 0

                        now_m = time.monotonic()
                        if (
                            auto_detect
                            and fixed_song is None
                            and cfg.play.mode == "chart"
                            and ocr is not None
                            and full is not None
                            and full.size > 0
                            and (now_m - last_ocr_t) >= 0.60
                        ):
                            last_ocr_t = now_m
                            try:
                                items = ocr.read(full)
                                hit = _detect_song_and_difficulty_from_ocr(
                                    items,
                                    cache_dir=cache_dir,
                                    explicit_difficulty=explicit_diff,
                                    default_difficulty=default_diff,
                                    auto_fetch=False,
                                )
                            except Exception:
                                logger.debug("独立打歌自动识曲 OCR 跳过本帧", exc_info=True)
                                hit = None
                            if hit is not None:
                                det_mid, _det_info, det_title, det_diff = hit
                                if det_mid != cur_mid or det_diff != cur_diff or cur_chart is None:
                                    pre_ch = None
                                    try:
                                        pre_ch = load_chart(
                                            det_mid,
                                            det_diff,
                                            cache_dir=cache_dir,
                                            auto_fetch=auto_dl,
                                        )
                                    except (ChartError, OSError, ValueError) as exc:
                                        logger.debug("独立打歌预加载 %s [%s] 失败：%s", det_mid, det_diff, exc)
                                    cur_mid = det_mid
                                    cur_song = det_title
                                    cur_diff = det_diff
                                    cur_chart = pre_ch
                                    if pre_ch is not None:
                                        logger.info(
                                            "🎵 [独立打歌·识曲锁定] 已识别：《%s》[%s] (%s, %d notes)",
                                            det_title,
                                            det_diff.upper(),
                                            det_mid,
                                            pre_ch.computed_note_count,
                                        )
                                    else:
                                        logger.info(
                                            "🎵 [独立打歌·识曲锁定] 已识别：《%s》[%s] (%s)",
                                            det_title,
                                            det_diff.upper(),
                                            det_mid,
                                        )

                        if _sleep_interruptible(stop, 0.12, step=0.06):
                            break
                elif auto_detect and fixed_song is None and cfg.play.mode == "chart" and ocr is not None:
                    full = _grab_full()
                    if full is not None and full.size > 0:
                        try:
                            hit = _detect_song_and_difficulty_from_ocr(
                                ocr.read(full),
                                cache_dir=cache_dir,
                                explicit_difficulty=explicit_diff,
                                default_difficulty=default_diff,
                                auto_fetch=False,
                            )
                        except Exception:
                            hit = None
                        if hit is not None:
                            det_mid, _det_info, det_title, det_diff = hit
                            cur_mid, cur_song, cur_diff = det_mid, det_title, det_diff
                            try:
                                cur_chart = load_chart(det_mid, det_diff, cache_dir=cache_dir, auto_fetch=auto_dl)
                            except (ChartError, OSError, ValueError):
                                cur_chart = None
                            if cur_chart is not None:
                                logger.info(
                                    "🎵 [独立打歌·识曲锁定] 已识别：《%s》[%s] (%s, %d notes)",
                                    det_title,
                                    det_diff.upper(),
                                    det_mid,
                                    cur_chart.computed_note_count,
                                )

                if stop.is_set():
                    break

                if cfg.play.mode == "chart" and (cur_chart is not None or cur_song):
                    outcome = session.play(
                        stop=stop,
                        song_name=cur_song,
                        difficulty=cur_diff,
                        check_life_zero=use_life_guard,
                        preloaded_chart=cur_chart,
                    )
                else:
                    if cfg.play.mode == "chart":
                        logger.info("🎵 [独立打歌] 开歌前未识别出曲目，本局无缝回退实时视觉打歌")
                    outcome = session.play_vision(stop=stop)

                completed_rounds += 1
                _log_standalone_outcome(outcome, completed_rounds)
                try:
                    touch.release_all()
                except Exception:
                    pass

                if not loop_mode or stop.is_set():
                    break

                logger.info("🔄 [独立打歌] 本局已结束，等待离开旧演奏画面并继续待命下一局...")
                if _sleep_interruptible(stop, 1.5, step=0.10):
                    break
                if pause_tpl is not None:
                    clear_since: float | None = None
                    while not stop.is_set():
                        full = _grab_full()
                        still_in_play = full is not None and full.size > 0 and pause_visible(full, pause_tpl)
                        if still_in_play:
                            clear_since = None
                        else:
                            now_c = time.monotonic()
                            clear_since = clear_since or now_c
                            if (now_c - clear_since) >= 0.45:
                                break
                        if _sleep_interruptible(stop, 0.15, step=0.08):
                            break
        except KeyboardInterrupt:
            stop.set()
            raise
        finally:
            try:
                touch.release_all()
            except Exception:
                pass

    args.summary = f"独立打歌完成 {completed_rounds} 局"
    return 0


def cmd_chart_sync(cfg: Config, args) -> int:
    """一键增量同步/预下载公开 .sus 谱面到本地缓存目录。"""
    from .player.chart import ChartError, cached_chart_stats, sync_all_charts

    raw_diffs = [s.strip().lower() for s in str(getattr(args, "difficulties", "") or "").split(",") if s.strip()]
    if not raw_diffs:
        raw_diffs = list(DIFFICULTIES)
    bad = [d for d in raw_diffs if d not in DIFFICULTIES]
    if bad:
        raise SetupError(f"不支持的难度：{', '.join(bad)}（可选 {'/'.join(DIFFICULTIES)}）")

    workers = max(1, min(16, int(getattr(args, "workers", 6) or 6)))
    cache_dir = str(getattr(cfg.play, "chart_cache_dir", "data/charts") or "data/charts")
    refresh = bool(getattr(args, "refresh", True))
    force = bool(getattr(args, "force", False))
    stop = getattr(args, "stop", None)

    print(
        f"开始同步公开谱面库：目录={cache_dir}，难度={','.join(raw_diffs)}，"
        f"刷新索引={'是' if refresh else '否'}，强制覆盖={'是' if force else '否'}，并发={workers}"
    )
    t0 = time.monotonic()
    last_printed = [0]

    def _on_progress(done: int, total: int, st: dict[str, int]) -> None:
        if total <= 0:
            return
        if done == total or done == st.get("skipped", 0) or (done - last_printed[0]) >= 25:
            last_printed[0] = done
            print(
                f"  进度 {done}/{total} | 新增={st['downloaded']} 跳过={st['skipped']} "
                f"无谱={st['missing']} 失败={st['failed']}"
                + (f" 取消={st['cancelled']}" if st.get("cancelled") else ""),
                flush=True,
            )

    try:
        stats = sync_all_charts(
            cache_dir=cache_dir,
            difficulties=raw_diffs,
            refresh_index=refresh,
            force=force,
            max_workers=workers,
            progress_cb=_on_progress,
            stop=stop,
        )
    except KeyboardInterrupt:
        if stop is not None:
            stop.set()
        print("已收到中断信号，停止谱面同步。")
        return 130
    except ChartError as exc:
        logger.error("谱面同步失败：%s", exc)
        return 1

    elapsed = time.monotonic() - t0
    cached_cnt, total_bytes = cached_chart_stats(cache_dir)
    total_mb = total_bytes / (1024.0 * 1024.0)
    summary = (
        f"谱面同步完成（{elapsed:.1f}s）：曲库 {stats['songs']} 首 / 目标 {stats['total']} 份，"
        f"本次下载 {stats['downloaded']}、跳过已缓存 {stats['skipped']}、"
        f"远端缺失 {stats['missing']}、失败 {stats['failed']}"
        + (f"、已取消 {stats['cancelled']}" if stats.get("cancelled") else "")
        + f"；本地共缓存 {cached_cnt} 份（{total_mb:.2f} MB）"
    )
    print(summary)
    args.summary = summary
    return 0


def cmd_high_low(cfg: Config, args) -> int:
    """运行小游戏「猜高低（High & Low）」。"""
    from .minigames import launch_upstream_minigame_ui, run_high_low

    if getattr(args, "native_ui", False):
        launch_upstream_minigame_ui("high_low")
        args.summary = "已打开猜高低原版窗口（仅 Steam PC）"
        return 0

    try:
        coins = run_high_low(
            cfg,
            stop=args.stop,
            strategy=args.strategy,
            max_coins=args.max_coins,
            auto_nav=args.auto_nav,
        )
    except KeyboardInterrupt:
        args.stop.set()
        logger.info("猜高低已中断")
        return 130
    args.summary = f"猜高低结束（今日累计代币 {coins}）"
    return 0


def cmd_fishing(cfg: Config, args) -> int:
    """运行小游戏「自动钓鱼（Fishing）」。"""
    from .minigames import launch_upstream_minigame_ui, run_fishing

    if getattr(args, "native_ui", False):
        launch_upstream_minigame_ui("fishing")
        args.summary = "已打开自动钓鱼原版窗口（仅 Steam PC）"
        return 0

    try:
        catches = run_fishing(
            cfg,
            stop=args.stop,
            language=args.language,
            fps=args.fps,
            lead=args.lead,
            target_catches=args.target_catches,
            target_streak=args.target_streak,
            max_seconds=args.max_seconds,
            once=args.once,
            stop_hotkey=args.stop_hotkey,
            auto_nav=args.auto_nav,
            debug_dir=args.debug_dir or "",
        )
    except KeyboardInterrupt:
        args.stop.set()
        logger.info("自动钓鱼已中断")
        return 130
    args.summary = f"自动钓鱼结束（本次确认钓获 {catches} 条）"
    return 0


def cmd_board_parse(cfg: Config, args) -> int:
    """解析一张或多张 holodori.best 面板截图，输出明文 JSON 方案与可选可视化核对图。"""
    import cv2

    from .board_optimizer import (
        BoardPlan,
        compute_reset_roots,
        compute_unlock_targets,
        parse_holodori_board_screenshot,
        render_board_plan_preview,
        save_board_plan_json,
    )

    ocr = open_ocr(cfg)
    members = []
    preview_dir = Path(args.preview_dir) if getattr(args, "preview_dir", "") else None
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
    for idx, img_path in enumerate(args.images, 1):
        m_plan = parse_holodori_board_screenshot(img_path, member=args.member or "", ocr=ocr)
        roots = compute_reset_roots(m_plan.reset_nodes, kept_nodes=m_plan.target_unlocked or None)
        leaves = compute_unlock_targets(m_plan.unlock_nodes, fast_path=True, kept_nodes=m_plan.target_unlocked or None)
        logger.info(
            "[%d/%d] %s：需重置 %d 格（%d 次分支重置），需解锁 %d 格（%d 次路径解锁）",
            idx,
            len(args.images),
            m_plan.member or Path(img_path).stem,
            len(m_plan.reset_nodes),
            len(roots),
            len(m_plan.unlock_nodes),
            len(leaves),
        )
        members.append(m_plan)
        if preview_dir is not None:
            vis = render_board_plan_preview(img_path, m_plan)
            safe_name = (m_plan.member or Path(img_path).stem).replace("'", "").replace("/", "_")
            out_img = preview_dir / f"{idx:02d}_{safe_name}_preview.png"
            ok, encoded = cv2.imencode(".png", vis)
            if ok:
                out_img.write_bytes(encoded.tobytes())
    plan = BoardPlan(members=members)
    out_json = save_board_plan_json(plan, args.output)
    args.summary = f"已解析 {len(members)} 位成员面板并保存至 {out_json}"
    return 0


def cmd_board_apply(cfg: Config, args) -> int:
    """按 JSON 方案或截图在游戏内「Holo 成员面板」自动执行分支重置与路径解锁。"""
    from .board_optimizer import (
        BoardPlan,
        load_board_plan_json,
        parse_holodori_board_screenshot,
        run_board_plan,
    )

    if args.plan:
        plan = load_board_plan_json(args.plan)
    elif args.images:
        ocr = open_ocr(cfg)
        plan = BoardPlan(
            members=[parse_holodori_board_screenshot(p, member=args.member or "", ocr=ocr) for p in args.images]
        )
    else:
        raise SetupError("请通过 --plan 指定 JSON 方案或通过 --image 指定 holodori.best 面板截图")
    if not plan.members:
        raise SetupError("面板方案为空，未包含任何成员")
    reconcile = bool(getattr(args, "reconcile", False))
    report_path = getattr(args, "report", "data/board_audit_report.json") or "data/board_audit_report.json"
    try:
        summary = run_board_plan(
            cfg,
            plan,
            fast_path=not getattr(args, "step_by_step", False),
            dry_run=bool(getattr(args, "dry_run", False)),
            reconcile=reconcile,
            equip_connect_cards=not getattr(args, "no_equip_connect", False),
            skip_if_matched=bool(getattr(args, "skip_if_matched", False)),
            report_path=report_path,
            stop=args.stop,
        )
    except KeyboardInterrupt:
        args.stop.set()
        logger.info("自动调面板已中断")
        return 130
    mode_tag = "[干跑] " if getattr(args, "dry_run", False) else ""
    if reconcile:
        sm = summary.get("summary", {})
        args.summary = (
            f"{mode_tag}全盘校对完成：{len(summary.get('members', {}))} 位成员"
            f"（多开 {sm.get('total_extra_in_game', 0)} 格 / 漏开 {sm.get('total_missing_in_game', 0)} 格，"
            f"重置 {sm.get('resets_clicked', 0)} 次 / 解锁 {sm.get('unlocks_clicked', 0)} 次，报告：{report_path}）"
        )
        return 0
    total_r = sum(v.get("resets", 0) for v in summary.values())
    total_u = sum(v.get("unlocks", 0) for v in summary.values())
    total_c = sum(v.get("connect_cards", 0) for v in summary.values())
    checked_pts = [v for v in summary.values() if v.get("points_match") is not None]
    matched_pts = sum(1 for v in checked_pts if v.get("points_match") is True)
    pts_str = f"，点数校验一致 {matched_pts}/{len(checked_pts)}" if checked_pts else ""
    conn_str = f"，连结卡 {total_c} 张" if total_c else ""
    args.summary = f"{mode_tag}自动调面板完成：{len(summary)} 位成员（重置 {total_r} 次，解锁 {total_u} 次{conn_str}{pts_str}）"
    return 0


def register(sub) -> None:
    sp = sub.add_parser("screenshot", help="截图（可叠加判定线/轨道线/视觉采样带或 1280x720 坐标网格）")
    sp.add_argument("-o", "--output", default="debug/screenshot.png")
    sp.add_argument("--overlay", action="store_true", help="叠加音轨几何参数与视觉采样带示意")
    sp.add_argument("--grid", action="store_true", help="叠加 1280x720 坐标网格")
    sp.set_defaults(func=cmd_screenshot)

    sp = sub.add_parser("look", help="识别当前画面与多语言 OCR 结果（调试导航）")
    sp.add_argument("--save", action="store_true", help="保存截图到 debug/nav")
    sp.add_argument("--ocr", dest="verbose_ocr", action="store_true", help="列出全部 OCR 结果与坐标")
    sp.set_defaults(func=cmd_look)

    sp = sub.add_parser("start", help="启动游戏并等到进入主界面/乐园")
    sp.add_argument("--timeout", type=float, default=180.0, help="多久没进入游戏就报错（秒）")
    sp.set_defaults(func=cmd_start)

    sp = sub.add_parser(
        "daily",
        help="一键领取日常奖励（乐园通知与礼物、任务、通行证、活动任务、商店每周免费礼包、礼物）",
    )
    sp.add_argument(
        "--jobs",
        type=_daily_jobs,
        help="只做指定的几项（逗号分隔）：park 乐园通知与礼物、missions 任务、pass 通行证、"
        "event 活动任务、shop 商店每周免费礼包(周一03:00刷新)、gifts 礼物",
    )
    sp.set_defaults(func=cmd_daily)

    sp = sub.add_parser("run", help="全自动连续打歌 / 清体力")
    sp.add_argument("-d", "--difficulty", choices=DIFFICULTIES, help="覆盖 game.difficulty (easy/normal/hard/expert)")
    sp.add_argument(
        "--live-mode",
        choices=LIVE_MODES,
        help="演出模式：solo 个人演出 / multi_grade 共同演出(GRADE 野排) / multi_party 共同演出(组排房间循环)",
    )
    sp.add_argument("--mode", choices=SONG_MODES, help="选曲方式：current 当前曲目 / random 随机选曲 / list 按歌单")
    sp.add_argument("--song", help="指定曲目名称或逗号分隔歌单")
    mp_grp = sp.add_mutually_exclusive_group()
    mp_grp.add_argument(
        "--multi-pickup",
        dest="multi_pickup",
        action="store_true",
        default=None,
        help="共同演出选曲时点击 Pickup 加成曲（默认开启）",
    )
    mp_grp.add_argument(
        "--no-multi-pickup",
        dest="multi_pickup",
        action="store_false",
        help="共同演出选曲时不点 Pickup，改为按 --mode / --song 选曲",
    )
    ml_grp = sp.add_mutually_exclusive_group()
    ml_grp.add_argument(
        "--multi-reselect-leader",
        dest="multi_reselect_leader",
        action="store_true",
        default=None,
        help="共同演出难度页切换其他领队再切回原领队（规避领队加成 Bug，默认开启）",
    )
    ml_grp.add_argument(
        "--no-multi-reselect-leader",
        dest="multi_reselect_leader",
        action="store_false",
        help="共同演出难度页不自动重切领队",
    )
    sp.add_argument("-n", "--max-plays", type=int, help="最多打几局（0 为不限）")
    sp.add_argument("--target-pt", type=_parse_int_arg, metavar="N", help="累计活动Pt达到 N 后停止（0 为不限）")
    sp.add_argument("--target-badges", type=_parse_int_arg, metavar="N", help="持有活动徽章达到 N 后停止（0 为不限）")
    sp.add_argument("--target-score", type=_parse_int_arg, metavar="N", help="单局结算得分达到 N 及以上后停止刷分，支持 2,963,619 格式（0 为不限）")
    sp.add_argument(
        "--lb-cost",
        type=int,
        choices=range(LB_MAX_COST + 1),
        help=f"每局消耗的演出能量（0~{LB_MAX_COST}）",
    )
    sp.add_argument("--lb-auto", action="store_true", help="按当前持有演出能量自动选择消耗")
    sp.add_argument("--auto-live", action="store_true", help="在编队确认页打开游戏内置 AUTO（消耗自动券）")
    sp.add_argument(
        "--play-mode",
        choices=PLAY_METHODS,
        help="打歌模式：vision 实时视觉检测 / chart 看谱打歌（优先公开谱面 AP，无谱自动回退视觉） / auto_ticket 游戏内置 AUTO",
    )
    sp.add_argument(
        "--chart-offset",
        type=float,
        default=None,
        help="覆盖看谱模式判定偏移微调（ms，仅作用于看谱模式，不影响视觉 offset_ms）",
    )
    _add_chart_humanize_arguments(sp)
    sp.add_argument("--lb-refill", type=int, metavar="N", help="能量不足时用「用道具」恢复饮料补充，最多补充 N 点（0 为直到饮料用完，绝不用红色/蓝色钻石）")
    sp.add_argument("--until-lb-empty", action="store_true", help="打到演出能量用完为止（清体力）")
    sp.add_argument("--no-until-lb-empty", action="store_true", help="关闭清体力按能量停机（用于按目标分数刷分）")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("ap-s", help="自动扫描曲目列表，识别未达成完美 (AP) 或 S 评级的曲目并补打")
    sp.add_argument(
        "--target",
        choices=AP_S_TARGETS,
        default="both",
        help="补打目标：both 补 AP+S（默认）/ ap 仅补完美 AP / s 仅补 S 评级",
    )
    sp.add_argument(
        "-d",
        "--difficulty",
        default="expert",
        help="目标难度：easy/normal/hard/expert/all 或逗号分隔（如 hard,expert；默认 expert）",
    )
    sp.add_argument("--retries", type=int, default=2, metavar="N", help="单曲单难度最多尝试次数（默认 2）")
    sp.add_argument("-n", "--max-plays", type=int, default=0, help="本次最多补打局数（0 为扫完全部曲目）")
    sp.add_argument(
        "--lb-cost",
        type=int,
        choices=range(LB_MAX_COST + 1),
        default=None,
        help=f"单局消耗演出能量（0~{LB_MAX_COST}，默认 0 不扣体力）",
    )
    sp.add_argument("--lb-auto", action="store_true", help="按当前持有演出能量自动选择消耗")
    sp.add_argument("--lb-keep", action="store_true", help="保持游戏内当前演出能量消耗设置不变")
    sp.add_argument(
        "--play-mode",
        choices=PLAY_METHODS,
        default="vision",
        help="打歌方式：vision 实时视觉打歌 / chart 看谱打歌（优先 AP，无谱自动回退视觉） / auto_ticket 游戏内置 AUTO",
    )
    sp.add_argument(
        "--chart-offset",
        type=float,
        default=None,
        help="覆盖看谱模式判定偏移微调（ms，仅作用于看谱模式，不影响视觉 offset_ms）",
    )
    _add_chart_humanize_arguments(sp)
    sp.add_argument("--no-game-filter", dest="game_filter", action="store_false", help="关闭游戏内「未达成AP / 未获得S评分」筛选加速，直接逐首扫描")
    sp.set_defaults(func=cmd_ap_s, game_filter=True)

    sp = sub.add_parser("play", help="独立打歌（仅打歌/测上限）：绝不点菜单，支持视觉/看谱、自动识曲与连续多局待命")
    sp.add_argument("--play-mode", choices=("vision", "chart"), help="打歌模式：vision 实时视觉 / chart 看谱打歌（无谱自动回退视觉）")
    sp.add_argument("--song", help="看谱模式指定曲名或 music_id（如 KaienSpectacle / m0369；留空配合 --auto-detect 自动识曲）")
    sp.add_argument(
        "-d",
        "--difficulty",
        choices=(*DIFFICULTIES, "auto"),
        help="目标难度（easy/normal/hard/expert/auto；auto 为自动识别）",
    )
    sp.add_argument("--loop", action="store_true", help="连续多局待命：打完一局自动复位守候下一局，直到按停止热键或收到停止信号")
    sp.add_argument(
        "--auto-detect",
        dest="auto_detect",
        action="store_true",
        default=None,
        help="等待演奏前定时轻量 OCR 自动识曲并预加载谱面（chart 模式且 --song 留空时默认开启）",
    )
    sp.add_argument("--no-auto-detect", dest="auto_detect", action="store_false", help="关闭开歌前自动识曲")
    sp.add_argument(
        "--no-life-guard",
        dest="life_guard",
        action="store_false",
        default=None,
        help="禁用血条归零(No Life)提前退出守卫并兼容非标准血条界面（独立打歌默认关闭血条守卫）",
    )
    sp.add_argument("--life-guard", dest="life_guard", action="store_true", help="启用单人血条归零(No Life)提前退出守卫")
    sp.add_argument("--tap", action="append", default=[], metavar="X,Y", help="开始前依次点击的坐标，可重复")
    sp.add_argument("--tap-gap", type=float, default=0.8, help="多次点击之间的间隔（秒）")
    sp.add_argument("--offset", type=float, help="覆盖偏移量（视觉模式改 play.offset_ms，看谱模式改 play.chart_offset_ms）")
    _add_chart_humanize_arguments(sp)
    sp.set_defaults(func=cmd_play)

    sp = sub.add_parser("chart-sync", help="一键增量同步/预下载全部公开 .sus 谱面到本地缓存（供看谱打歌离线使用）")
    sp.add_argument("--force", action="store_true", help="强制重新下载所有谱面（覆盖本地已有缓存）")
    sp.add_argument("--no-refresh", dest="refresh", action="store_false", help="跳过刷新远端曲目索引，直接使用本地 song_index.json")
    sp.add_argument("--difficulties", default="easy,normal,hard,expert", help="逗号分隔的目标难度列表（默认 easy,normal,hard,expert）")
    sp.add_argument("--workers", type=int, default=6, help="并发下载线程数（1~16，默认 6）")
    sp.set_defaults(func=cmd_chart_sync, refresh=True)

    from .minigames import FISHING_LANGUAGES, HIGH_LOW_STRATEGIES

    sp = sub.add_parser("high-low", help="运行小游戏「猜高低（High & Low）」自动记牌/翻倍")
    sp.add_argument("--strategy", choices=HIGH_LOW_STRATEGIES, default="legacy", help="策略模式：legacy 稳健 / phased 三阶段翻倍")
    sp.add_argument("--max-coins", type=int, default=20000, metavar="N", help="今日累计代币达到 N 后停止（默认 20000）")
    sp.add_argument("--no-auto-nav", dest="auto_nav", action="store_false", help="关闭自动寻路（仅当已位于猜高低界面时使用）")
    sp.add_argument("--native-ui", action="store_true", help="打开上游原版独立桌面窗口（仅 Steam PC 版）")
    sp.set_defaults(func=cmd_high_low)

    sp = sub.add_parser("fishing", help="运行小游戏「自动钓鱼（Fishing）」视觉拉扯与自动结算")
    sp.add_argument("--language", choices=FISHING_LANGUAGES, default="auto", help="游戏语言标识（默认 auto）")
    sp.add_argument("--fps", type=float, default=40.0, help="识别帧率（默认 40）")
    sp.add_argument("--lead", type=float, default=0.20, help="滑块刹车提前量（秒，默认 0.20）")
    sp.add_argument("--target-catches", type=int, default=0, metavar="N", help="确认钓获达到 N 条后停止（0 为不限）")
    sp.add_argument("--target-streak", type=int, default=0, metavar="N", help="连续成功达到 N 局后停止（0 为不限）")
    sp.add_argument("--max-seconds", type=float, default=0.0, metavar="S", help="最长运行时长（秒，0 为不限）")
    sp.add_argument("--once", action="store_true", help="完成一轮拉扯后停止")
    sp.add_argument("--stop-hotkey", default="F9", help="停止热键（例如 F9、Esc；none 为禁用热键）")
    sp.add_argument("--no-auto-nav", dest="auto_nav", action="store_false", help="关闭自动寻路（仅当已位于钓鱼界面时使用）")
    sp.add_argument("--debug-dir", default="", help="可选：保存钓鱼诊断图与轨迹到指定目录")
    sp.add_argument("--native-ui", action="store_true", help="打开上游原版独立桌面窗口（仅 Steam PC 版）")
    sp.set_defaults(func=cmd_fishing)

    sp = sub.add_parser("board-parse", help="解析 holodori.best 面板规划截图并导出 JSON 方案与可视化预览图")
    sp.add_argument("images", nargs="+", help="一张或多张 holodori.best 缩放展开后的成员面板截图")
    sp.add_argument("-o", "--output", default="data/board_plan.json", help="输出明文 JSON 方案路径")
    sp.add_argument("--member", default="", help="可选：手动指定成员名（单张图且水印未识别时使用）")
    sp.add_argument("--preview-dir", default="debug/board_preview", help="可选：保存叠加识别圆环的核对预览图目录")
    sp.set_defaults(func=cmd_board_parse)

    sp = sub.add_parser("board-apply", help="按 JSON 方案或截图在游戏内「Holo 成员面板」自动重置与解锁格子")
    sp.add_argument("--plan", default="", help="由 board-parse 或 GUI 导出的面板 JSON 方案路径")
    sp.add_argument("--image", dest="images", action="append", default=[], help="也可直接传一张或多张 holodori.best 截图")
    sp.add_argument("--member", default="", help="配合 --image 可选覆盖成员名")
    sp.add_argument("--step-by-step", action="store_true", help="逐格精确解锁（默认开启快速路径批量解锁）")
    sp.add_argument("--dry-run", action="store_true", help="干跑校验模式：仅移动镜头并打开节点详情核对，不花金币/材料")
    sp.add_argument("--no-equip-connect", action="store_true", help="仅调整面板格子，不自动填入连结卡")
    sp.add_argument("--skip-if-matched", action="store_true", help="当角色实机剩余点数与解锁数已与网页预期完全一致时，直接跳过该成员格子操作")
    sp.add_argument("--reconcile", action="store_true", help="全盘视觉扫描校对：识别角色全部已激活格，比对 JSON 生成差异报告并自动修复")
    sp.add_argument("--report", default="data/board_audit_report.json", help="配合 --reconcile 输出差异报告的 JSON 路径")
    sp.set_defaults(func=cmd_board_apply)
