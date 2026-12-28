"""看谱打歌（ChartPlayer + VisualSync）实机测试、谱面检查与离线录像对拍校验工具。

用法示例（实机打歌请在管理员终端运行，以匹配 Steam 版窗口权限）：
1. 检查曲目谱面（自动下载并原子缓存到 data/charts/）：
   python tools/chart_play_lab.py inspect --song KaienSpectacle --difficulty hard

2. 用 125 FPS 录像离线校验首拍锁定与全曲对拍误差：
   python tools/chart_play_lab.py verify --song KaienSpectacle --difficulty hard --npz debug/pc_song_r12b_kaien10.npz

3. 实机运行看谱打歌（启动命令后在游戏内开歌，HUD 出现自动接管、首拍自动锁定、结束后自动保存结算图）：
   python tools/chart_play_lab.py play --song KaienSpectacle --difficulty hard --speed 10.0 --offset-ms 0.0
"""

from __future__ import annotations

import argparse
import bisect
import json
import logging
import os
import sys
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from holodreams_auto.config import Config, load_config
from holodreams_auto.geometry import Geometry
from holodreams_auto.player.chart import (
    Chart,
    ChartPlan,
    NUM_PC_KEYS,
    NUM_TOUCH_FINGERS,
    TouchChartPlan,
    compile_6key_plan,
    compile_chart_to_touch,
    keys_for_span,
    load_chart,
    refresh_song_index,
)
from holodreams_auto.player.chart_player import ChartPlayer, verify_offline_recording
from holodreams_auto.player.guard import load_template


def _save_png_atomic(path: Path, bgr) -> None:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(buf.tobytes())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def cmd_inspect(args: argparse.Namespace) -> int:
    if args.refresh_index:
        idx = refresh_song_index(cache_dir=args.cache_dir)
        print(f"已刷新曲目索引：共 {idx['count']} 首")
    ch = load_chart(args.song, args.difficulty, cache_dir=args.cache_dir, force_refresh=args.force_refresh)
    plan = compile_6key_plan(ch)
    out = {
        "music_id": ch.music_id,
        "difficulty": ch.difficulty,
        "score_level": ch.score_level,
        "duration_s": round(ch.duration_s, 3),
        "bpms": [(round(b.beat, 3), b.bpm, round(b.time_s, 3)) for b in ch.bpms],
        "speeds": [(round(s.beat, 3), s.multiplier, round(s.time_s, 3)) for s in ch.speeds],
        "header_fc_note_count": ch.header_fc_count,
        "computed_note_count": ch.computed_note_count,
        "exact_match": ch.header_fc_count == ch.computed_note_count,
        "breakdown": {
            "normal": ch.normal_count,
            "flick": ch.flick_count,
            "long_start": ch.long_start_count,
            "long_end": ch.long_end_count,
            "long_flick_end": ch.long_flick_end_count,
            "long_relay": ch.long_relay_count,
            "long_continue": ch.computed_continue_count,
        },
        "plan_stats": plan.stats,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    ch = load_chart(args.song, args.difficulty, cache_dir=args.cache_dir, force_refresh=args.force_refresh)
    rep = verify_offline_recording(args.npz, ch, avi_path=args.avi)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


def cmd_play(args: argparse.Namespace) -> int:
    from holodreams_auto.device.pc_win32 import open_pc_device
    from holodreams_auto.hotkey import GlobalHotkeyWatcher

    cfg = load_config(args.config) if Path(args.config).exists() else Config()
    cfg.device.backend = "pc"
    ch = load_chart(args.song, args.difficulty, cache_dir=args.cache_dir, force_refresh=args.force_refresh)
    plan = compile_6key_plan(ch, tap_hold_s=max(0.016, float(cfg.play.touch.tap_hold_ms) / 1000.0))

    stop_ev = threading.Event()
    hk = GlobalHotkeyWatcher(cfg.device.stop_hotkey, stop_ev.set)
    hk.start()

    try:
        with open_pc_device(cfg.device) as (src, touch):
            w, h = src.size
            geo = Geometry(w, h, cfg.geometry)
            player = ChartPlayer(
                ch,
                geo,
                cfg.play.vision,
                cfg.play.touch,
                touch,
                offset_ms=float(args.offset_ms),
                note_speed=float(args.speed),
                record_only=bool(args.dry_run),
                plan=plan,
            )
            tpl = None if args.no_guard else load_template()
            mode_txt = "干跑对拍（不发键）" if args.dry_run else "看谱实打（ChartPlayer）"
            print(
                f"[准备就绪] 模式={mode_txt} 曲目={ch.music_id}({args.song}) {args.difficulty.upper()} "
                f"音符={ch.total_note_count} 分辨率={w}x{h} 流速={args.speed:.1f} "
                f"offset={args.offset_ms:+.1f}ms 停止热键={cfg.device.stop_hotkey}"
            )
            if tpl is not None:
                print("请在 PC 端开始该歌曲，检测到演奏 HUD 后会自动锁定首拍并开始演奏；结束后自动保存结算图...")
            else:
                print("已跳过 HUD 检测，立即进入首拍等待...")

            try:
                stats = player.run(
                    src,
                    stop=stop_ev,
                    max_duration_s=float(args.duration),
                    idle_timeout_s=float(args.idle_timeout),
                    pause_template=tpl,
                    guard_lost_s=float(args.guard_lost),
                )
            except KeyboardInterrupt:
                stop_ev.set()
                print("\n收到 Ctrl+C，已安全释放全部按键并退出。")
                return 130

            print(
                json.dumps(
                    {
                        "frames": stats.frames,
                        "fps": round(stats.fps, 1),
                        "actions_sent": stats.actions_sent,
                        "actions_skipped_late": stats.actions_skipped_late,
                        "keys_sent": int(getattr(touch, "keys_sent_count", 0)),
                        "fg_miss": int(getattr(touch, "fg_miss_count", 0)),
                        "max_late_ms": round(stats.max_late_ms, 2),
                        "mean_late_ms": round(stats.mean_late_ms, 2),
                        "sync": stats.sync_summary,
                        "plan_stats": stats.plan_stats,
                        "first_obs": [
                            {
                                "t_arr": round(o.t_arrive - (player.sync.state.lock_t0_initial or o.t_arrive), 4),
                                "t_det": round(o.t_detect - (player.sync.state.lock_t0_initial or o.t_detect), 4),
                                "lane": o.lane,
                                "interp": o.interpolated,
                                "v": round(o.v_local, 3),
                                "score": round(o.score, 1),
                                "hold": o.is_hold,
                            }
                            for o in player.sync.observations[:25]
                        ],
                        "first_matches": [
                            {
                                "phase": m.phase,
                                "lane": m.lane,
                                "t_chart": round(m.t_chart, 3),
                                "err_ms": round(m.err_ms, 2),
                                "adj_ms": round(m.applied_adj_ms, 2),
                            }
                            for m in player.sync.matches[:20]
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                flush=True,
            )

            if not stop_ev.is_set() and args.result_out and stats.frames > 60:
                print("演奏已结束，等待 6.5 秒抓取结算截图...", flush=True)
                time.sleep(6.5)
                try:
                    res_img, _ = src.grab_foreground()
                    out_p = Path(args.result_out)
                    _save_png_atomic(out_p, res_img)
                    print(f"[结算图] 已保存到 {out_p}")
                except Exception as exc:
                    print(f"[结算图] 抓取失败：{exc}")
    finally:
        hk.stop()
    return 0


BENCHMARK_AP_CHARTS: tuple[tuple[str, str, str], ...] = (
    ("m0303", "expert", "六兆年 EX 30"),
    ("m0321", "expert", "KINGWORLD EX 30"),
    ("m0300", "expert", "yumeiro wonder EX 29"),
    ("m0417", "expert", "Bloom Again EX 27"),
    ("m0727", "expert", "VOICE EX 26"),
    ("m0075", "expert", "BIBBIDIBA EX 25"),
    ("m0009", "expert", "Stellar Stellar EX 25"),
    ("m0369", "hard", "KaienSpectacle HARD 22"),
    ("m0553", "expert", "Heart&Peace EX 26"),
    ("m0339", "expert", "Yakou Tsuushinn EX 26"),
)


def audit_chart_invariants(chart: Chart, plan: ChartPlan, *, step_s: float = 0.015) -> dict[str, object]:
    """对编译终态 ``plan.actions`` 执行 4 项物理不变量与抢判/丢键回归校验。

    - **A（长条全程覆盖）**：长条 ``[t_start+5ms, t_end-5ms]`` 逐 15ms 仿真，最大无键断档 ``>= 25ms``；
    - **B（尾滑精准释放 & 0 腰斩）**：``is_flick_end`` 提前 ``>20ms`` 释放（腰斩）以及尾滑终点 ``±12ms`` 无有效释放；
    - **C（真音符 0 丢失 / 0 偏移 >5ms）**：所有 ``TAP/FLICK/HOLD_START`` 在 ``±5ms`` 内必有对应真 ``KeyDown``；
    - **D（键状态 & 安全帧门限）**：``down/up`` 严格交替、按下 ``>=10ms``、抬键间隔 ``>=9ms``。
    """
    # --- D: 构建每键实际持按区间并校验 down/up 交替、hold>=10ms、gap>=9ms ---
    key_intervals: list[list[tuple[float, float, str, str, bool]]] = [[] for _ in range(NUM_PC_KEYS)]
    key_downs_real: list[list[float]] = [[] for _ in range(NUM_PC_KEYS)]
    key_ups: list[list[tuple[float, float, bool]]] = [[] for _ in range(NUM_PC_KEYS)]  # (t_up, t_on, is_fe)
    down_open: dict[int, tuple[float, str]] = {}
    last_up: dict[int, float] = {}

    d_conflicts = 0
    d_short_holds = 0
    d_short_gaps = 0
    b_early_chops: list[tuple[int, float, float, float]] = []

    for a in plan.actions:
        k = a.key
        if a.op == "down":
            if k in down_open:
                d_conflicts += 1
            if k in last_up and (a.time_s - last_up[k]) * 1000.0 < 8.9:
                d_short_gaps += 1
            down_open[k] = (a.time_s, a.reason)
            if a.reason != "slide_switch":
                key_downs_real[k].append(a.time_s)
        else:
            if k not in down_open:
                d_conflicts += 1
            else:
                t_on, d_reason = down_open.pop(k)
                if (a.time_s - t_on) * 1000.0 < 9.9:
                    d_short_holds += 1
                key_intervals[k].append((t_on, a.time_s, d_reason, a.reason, bool(a.is_flick_end)))
                key_ups[k].append((a.time_s, t_on, bool(a.is_flick_end)))
                if a.is_flick_end and (a.note_time_s - a.time_s) > 0.020 + 1e-6:
                    b_early_chops.append((k, a.time_s, a.note_time_s, (a.note_time_s - a.time_s) * 1000.0))
            last_up[k] = a.time_s
    if down_open:
        d_conflicts += len(down_open)

    iv_starts = [[iv[0] for iv in lst] for lst in key_intervals]

    def _is_held_at(k: int, t: float) -> bool:
        lst = key_intervals[k]
        if not lst:
            return False
        idx = bisect.bisect_right(iv_starts[k], t + 1e-4) - 1
        if idx >= 0:
            t0, t1 = lst[idx][0], lst[idx][1]
            if t0 - 1e-4 <= t <= t1 + 1e-4:
                return True
        if idx + 1 < len(lst):
            t0, t1 = lst[idx + 1][0], lst[idx + 1][1]
            if t0 - 1e-4 <= t <= t1 + 1e-4:
                return True
        return False

    # --- A: 长条全程 15ms 仿真覆盖校验（最大无键断档 >= 25ms） ---
    a_gaps: list[tuple[int, float, float, float]] = []
    for si, s in enumerate(chart.slides):
        t_lo = s.start_time_s + 0.005
        t_hi = s.end_time_s - 0.005
        if t_hi <= t_lo + 1e-6:
            continue
        last_relay_active_t = max(
            (p.time_s for p in s.points if p.kind == "relay_active"),
            default=-1e9,
        )
        ts: list[float] = []
        t_cur = t_lo
        while t_cur <= t_hi + 1e-6:
            ts.append(min(t_cur, t_hi))
            t_cur += step_s
        if ts[-1] < t_hi - 1e-5:
            ts.append(t_hi)
        uncov_start: float | None = None
        max_gap = 0.0
        for t in ts:
            l12, r12 = s.span_at_beat(chart.time_to_beat(t))
            ks = keys_for_span(l12, r12)
            covered = any(_is_held_at(k, t) for k in ks)
            if (
                not covered
                and (not s.has_flick_end)
                and (s.end_time_s - t) <= 0.30 + 1e-6
                and t > last_relay_active_t + 1e-6
            ):
                # 无尾滑且末尾 <=0.30s 无 relay_active 的滑条尾部采样点：
                # 若被前键以 <=0.5 子轨贴边容差持续覆盖，视为合法覆盖（对齐规则 3 末端零换轨豁免）
                covered = any(
                    _is_held_at(k, t) and max(0.0, l12 - (2 * k + 2), (2 * k) - r12) <= 0.5 + 1e-6
                    for k in range(NUM_PC_KEYS)
                )
            if covered:
                if uncov_start is not None:
                    # 从上一个未覆盖段首点到当前已覆盖点估算断档时长
                    gap = t - uncov_start
                    if gap > max_gap:
                        max_gap = gap
                    uncov_start = None
            else:
                if uncov_start is None:
                    uncov_start = t
        if uncov_start is not None:
            gap = (t_hi - uncov_start) + step_s * 0.5
            if gap > max_gap:
                max_gap = gap
        if max_gap >= 0.025 - 1e-6:
            a_gaps.append((si, s.start_time_s, s.end_time_s, round(max_gap * 1000.0, 1)))

    # --- B2: 尾滑终点 ±12ms 有效释放校验 ---
    b_missing_releases: list[tuple[int, float, tuple[int, ...]]] = []
    for si, s in enumerate(chart.slides):
        if not s.has_flick_end:
            continue
        t_end = s.end_time_s
        end_ks = keys_for_span(float(s.end.lane), float(s.end.right))
        ok_rel = False
        for k in end_ks:
            for t_u, t_on, _fe in key_ups[k]:
                if abs(t_u - t_end) <= 0.012 + 1e-6 and t_on <= t_end - 0.005 + 1e-6:
                    ok_rel = True
                    break
            if ok_rel:
                break
        if not ok_rel:
            b_missing_releases.append((si, t_end, end_ks))

    # --- C: 真音符 0 丢失 / 0 偏移 >5ms ---
    c_missing_or_shifted: list[tuple[float, str, tuple[int, ...]]] = []
    for tp in chart.taps:
        if tp.is_damage:
            continue
        ek = keys_for_span(float(tp.lane), float(tp.right))
        found = False
        for k in ek:
            ds = key_downs_real[k]
            idx = bisect.bisect_left(ds, tp.time_s - 0.005)
            if idx < len(ds) and abs(ds[idx] - tp.time_s) <= 0.005 + 1e-6:
                found = True
                break
        if not found:
            c_missing_or_shifted.append((tp.time_s, "flick" if tp.is_flick else "tap", ek))
    for s in chart.slides:
        ek = keys_for_span(float(s.start.lane), float(s.start.right))
        found = False
        for k in ek:
            ds = key_downs_real[k]
            idx = bisect.bisect_left(ds, s.start_time_s - 0.005)
            if idx < len(ds) and abs(ds[idx] - s.start_time_s) <= 0.005 + 1e-6:
                found = True
                break
        if not found:
            c_missing_or_shifted.append((s.start_time_s, "hold_start", ek))

    # --- 抢判回归指标（sw_0_22_adj 与 sw_0_215_ex） ---
    future_hits: list[tuple[float, tuple[int, ...], tuple[int, ...]]] = []
    for tp in chart.taps:
        if tp.is_damage:
            continue
        l12, r12 = float(tp.lane), float(tp.right)
        ek = keys_for_span(l12, r12)
        nk10 = tuple(k for k in keys_for_span(max(0.0, l12 - 1.0), min(12.0, r12 + 1.0)) if k not in ek)
        future_hits.append((tp.time_s, ek, nk10))
    for s in chart.slides:
        l12, r12 = float(s.start.lane), float(s.start.right)
        ek = keys_for_span(l12, r12)
        nk10 = tuple(k for k in keys_for_span(max(0.0, l12 - 1.0), min(12.0, r12 + 1.0)) if k not in ek)
        future_hits.append((s.start_time_s, ek, nk10))
    future_hits.sort(key=lambda x: x[0])
    fh_times = [x[0] for x in future_hits]

    sw_0_22_adj = 0
    sw_0_215_ex = 0
    for a in plan.actions:
        if a.op != "down" or a.reason != "slide_switch":
            continue
        j = bisect.bisect_right(fh_times, a.time_s + 0.002)
        h_adj22 = False
        h_ex215 = False
        while j < len(future_hits):
            ht, ek, nk10 = future_hits[j]
            dt = ht - a.time_s
            if dt > 0.215 + 1e-6:
                break
            if dt <= 0.022 + 1e-6 and a.key in nk10:
                h_adj22 = True
            if a.key in ek:
                h_ex215 = True
            j += 1
        sw_0_22_adj += int(h_adj22)
        sw_0_215_ex += int(h_ex215)

    return {
        "a_gaps": a_gaps,
        "b_early_chops": b_early_chops,
        "b_missing_releases": b_missing_releases,
        "c_missing_or_shifted": c_missing_or_shifted,
        "d_conflicts": d_conflicts,
        "d_short_holds": d_short_holds,
        "d_short_gaps": d_short_gaps,
        "merged_real_notes": int(plan.stats.get("merged_real_notes", 0)),
        "sw_0_22_adj": sw_0_22_adj,
        "sw_0_215_ex": sw_0_215_ex,
    }


def cmd_audit_all(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache_dir)
    files = sorted(cache_dir.glob("*.sus"))
    if not files:
        print(f"未在 {cache_dir} 中找到任何 .sus 谱面文件")
        return 1

    t0 = time.perf_counter()
    totals: dict[str, int] = defaultdict(int)
    chart_hits: dict[str, int] = defaultdict(int)
    details_a: list[tuple[str, list[tuple[int, float, float, float]]]] = []
    details_b_chop: list[tuple[str, list[tuple[int, float, float, float]]]] = []
    details_b_miss: list[tuple[str, list[tuple[int, float, tuple[int, ...]]]]] = []
    details_c: list[tuple[str, list[tuple[float, str, tuple[int, ...]]]]] = []
    bench_map = {f"{m}_{d}": lbl for m, d, lbl in BENCHMARK_AP_CHARTS}
    bench_res: dict[str, tuple[str, dict[str, object], dict[str, int]]] = {}

    for p in files:
        mid, diff = p.stem.rsplit("_", 1)
        ch = load_chart(mid, diff, cache_dir=cache_dir, auto_fetch=False)
        plan = compile_6key_plan(ch)
        res = audit_chart_invariants(ch, plan)

        counts = {
            "A_slide_gaps": len(res["a_gaps"]),  # type: ignore[arg-type]
            "B_flick_early_chop": len(res["b_early_chops"]),  # type: ignore[arg-type]
            "B_flick_missing_rel": len(res["b_missing_releases"]),  # type: ignore[arg-type]
            "C_note_drop_or_shift": len(res["c_missing_or_shifted"]),  # type: ignore[arg-type]
            "D_conflicts": int(res["d_conflicts"]),  # type: ignore[arg-type]
            "D_short_holds": int(res["d_short_holds"]),  # type: ignore[arg-type]
            "D_short_gaps": int(res["d_short_gaps"]),  # type: ignore[arg-type]
            "merged_real_notes": int(res["merged_real_notes"]),  # type: ignore[arg-type]
            "sw_0_22_adj": int(res["sw_0_22_adj"]),  # type: ignore[arg-type]
            "sw_0_215_ex": int(res["sw_0_215_ex"]),  # type: ignore[arg-type]
        }
        for k, v in counts.items():
            totals[k] += v
            if v > 0:
                chart_hits[k] += 1
        if res["a_gaps"]:
            details_a.append((p.stem, res["a_gaps"]))  # type: ignore[arg-type]
        if res["b_early_chops"]:
            details_b_chop.append((p.stem, res["b_early_chops"]))  # type: ignore[arg-type]
        if res["b_missing_releases"]:
            details_b_miss.append((p.stem, res["b_missing_releases"]))  # type: ignore[arg-type]
        if res["c_missing_or_shifted"]:
            details_c.append((p.stem, res["c_missing_or_shifted"]))  # type: ignore[arg-type]
        if p.stem in bench_map:
            bench_res[p.stem] = (bench_map[p.stem], res, plan.stats)

    elapsed = time.perf_counter() - t0
    print(f"=== 全库 {len(files)} 张谱面终态物理不变量体检 ({elapsed:.1f}s) ===")
    for k in (
        "A_slide_gaps",
        "B_flick_early_chop",
        "B_flick_missing_rel",
        "C_note_drop_or_shift",
        "D_conflicts",
        "D_short_holds",
        "D_short_gaps",
        "merged_real_notes",
        "sw_0_22_adj",
        "sw_0_215_ex",
    ):
        print(f"  {k:22s}: {totals[k]:5d} 处 / {chart_hits[k]:4d} 谱")

    if details_a:
        print(f"\n[A 长条断档 >=25ms Top {min(len(details_a), args.limit)}]")
        for stem, gs in details_a[: args.limit]:
            print(f"  {stem}: {gs[:4]}")
    if details_b_chop:
        print(f"\n[B1 尾滑提前腰斩 >20ms Top {min(len(details_b_chop), args.limit)}]")
        for stem, cs in details_b_chop[: args.limit]:
            print(f"  {stem}: {cs[:4]}")
    if details_b_miss:
        print(f"\n[B2 尾滑终点 ±12ms 无释放 Top {min(len(details_b_miss), args.limit)}]")
        for stem, ms in details_b_miss[: args.limit]:
            print(f"  {stem}: {ms[:4]}")
    if details_c:
        print(f"\n[C 真音符丢失/偏移 >5ms Top {min(len(details_c), args.limit)}]")
        for stem, cs in details_c[: args.limit]:
            print(f"  {stem}: {cs[:4]}")

    print("\n=== 标杆与重点曲目核验 ===")
    for m, d, lbl in BENCHMARK_AP_CHARTS:
        stem = f"{m}_{d}"
        if stem not in bench_res:
            continue
        _l, r, st = bench_res[stem]
        print(
            f"  {lbl:24s} ({stem}) | act={st['total_actions']:4d} sw={st['slide_switches']:3d} "
            f"A={len(r['a_gaps'])} B={len(r['b_early_chops'])}/{len(r['b_missing_releases'])} "  # type: ignore[arg-type]
            f"C={len(r['c_missing_or_shifted'])} D={r['d_conflicts']}/{r['d_short_holds']}/{r['d_short_gaps']} "  # type: ignore[arg-type]
            f"sw_ex215={r['sw_0_215_ex']} sw_adj22={r['sw_0_22_adj']}"
        )

    bad = (
        totals["D_conflicts"]
        + totals["D_short_holds"]
        + totals["D_short_gaps"]
        + totals["merged_real_notes"]
        + totals["B_flick_early_chop"]
        + totals["C_note_drop_or_shift"]
    )
    return 0 if (not args.strict or bad == 0) else 2


def audit_touch_invariants(
    chart: Chart,
    plan: TouchChartPlan,
    *,
    max_fingers: int = NUM_TOUCH_FINGERS,
    min_cooldown_s: float = 0.015,
    max_slide_gap_s: float = 0.016,
) -> dict[str, object]:
    """对单张谱面的 10 指 12 小格触屏编译结果执行全量物理不变量校验。"""
    same_finger_overlaps = 0
    unbalanced_events = 0
    over_max_fingers = 0
    short_cooldowns = 0
    out_of_bounds = 0
    non_monotonic = 0
    peak_fingers = 0

    active: dict[int, float] = {}
    last_up: dict[int, float] = {}
    per_finger_events: dict[int, list[Any]] = defaultdict(list)
    by_note_id: dict[int, list[Any]] = defaultdict(list)

    prev_t = -1e9
    for ev in plan.events:
        if ev.time_s + 1e-9 < prev_t:
            non_monotonic += 1
        prev_t = ev.time_s
        if not (0 <= ev.finger < max_fingers) or not (-1e-6 <= ev.sublane <= 12.0 + 1e-6):
            out_of_bounds += 1
        per_finger_events[ev.finger].append(ev)
        by_note_id[ev.note_id].append(ev)

        if ev.op == "down":
            if ev.finger in active:
                same_finger_overlaps += 1
            elif ev.finger in last_up:
                cd = ev.time_s - last_up[ev.finger]
                if cd < min_cooldown_s - 1e-4:
                    short_cooldowns += 1
            active[ev.finger] = ev.time_s
            if len(active) > peak_fingers:
                peak_fingers = len(active)
            if len(active) > max_fingers:
                over_max_fingers += 1
        elif ev.op == "move":
            if ev.finger not in active:
                unbalanced_events += 1
        elif ev.op == "up":
            if ev.finger not in active:
                unbalanced_events += 1
            else:
                active.pop(ev.finger, None)
                last_up[ev.finger] = ev.time_s
        else:
            unbalanced_events += 1

    unbalanced_events += len(active)

    # 校验每个 Tap / Flick / Slide / 尾滑 0 遗漏与合法动作序列
    tap_assign_by_idx: dict[int, dict[str, Any]] = {}
    slide_assign_by_idx: dict[int, dict[str, Any]] = {}
    for a in plan.note_assignments:
        if "tap_index" in a:
            tap_assign_by_idx[int(a["tap_index"])] = a
        elif "slide_index" in a:
            slide_assign_by_idx[int(a["slide_index"])] = a

    missed_taps = 0
    missed_flicks = 0
    missed_slides = 0
    missed_slide_flicks = 0
    invalid_flick_seqs = 0
    slide_sample_gap_gt16ms = 0
    slide_track_out_of_span = 0

    def _check_flick_sequence(evs: list[Any], *, move_reason: str, up_reason: str) -> bool:
        mvs = [e for e in evs if e.op == "move" and e.reason == move_reason]
        ups = [e for e in evs if e.op == "up" and e.reason == up_reason]
        if len(mvs) < 3 or len(ups) != 1:
            return False
        prev_y = 0.0
        prev_mt = -1e9
        for mv in mvs:
            if mv.y_offset >= prev_y - 1e-6 or mv.time_s <= prev_mt + 1e-6:
                return False
            prev_y = mv.y_offset
            prev_mt = mv.time_s
        up_ev = ups[0]
        return up_ev.time_s > prev_mt + 1e-6 and up_ev.y_offset <= -0.04 and abs(up_ev.y_offset - prev_y) <= 1e-6

    for t_idx, tap in enumerate(chart.taps):
        if tap.is_damage:
            continue
        assign = tap_assign_by_idx.get(t_idx)
        if assign is None:
            if tap.is_flick:
                missed_flicks += 1
            else:
                missed_taps += 1
            continue
        nid = int(assign["note_id"])
        evs = by_note_id.get(nid, [])
        downs = [e for e in evs if e.op == "down"]
        ups = [e for e in evs if e.op == "up"]
        if len(downs) != 1 or len(ups) != 1 or abs(downs[0].sublane - tap.center) > 1e-4:
            if tap.is_flick:
                missed_flicks += 1
            else:
                missed_taps += 1
            continue
        if tap.is_flick and not _check_flick_sequence(evs, move_reason="flick_move", up_reason="flick_up"):
            invalid_flick_seqs += 1

    for s_idx, slide in enumerate(chart.slides):
        assign = slide_assign_by_idx.get(s_idx)
        if assign is None:
            missed_slides += 1
            if slide.has_flick_end:
                missed_slide_flicks += 1
            continue
        nid = int(assign["note_id"])
        evs = by_note_id.get(nid, [])
        downs = [e for e in evs if e.op == "down"]
        ups = [e for e in evs if e.op == "up"]
        if len(downs) != 1 or len(ups) != 1:
            missed_slides += 1
            if slide.has_flick_end:
                missed_slide_flicks += 1
            continue
        if downs[0].time_s > slide.start_time_s + 0.0025 or ups[0].time_s < slide.end_time_s - 0.0025:
            missed_slides += 1
            continue

        # 检查弯条/长条采样间隔 <= 16ms（直长条零位移瘦身允许 <= 0.145s 保活，但逐 16ms 校验持按点仍在滑轨内）
        # 且每个轨迹点落在长条宽度内
        track_evs = [
            e
            for e in evs
            if e.reason in ("slide_start", "slide_move")
            and slide.start_time_s - 1e-4 <= e.time_s <= slide.end_time_s + 1e-4
        ]
        is_single_slide = int(assign.get("coalesced_group_size", 1)) == 1
        for i in range(len(track_evs) - 1):
            t_a, t_b = track_evs[i].time_s, track_evs[i + 1].time_s
            dt = t_b - t_a
            if dt > max_slide_gap_s + 1e-4:
                straight_ok = dt <= 0.145 + 1e-4
                if straight_ok:
                    held_sub = track_evs[i].sublane
                    tp = t_a + max_slide_gap_s
                    while tp < t_b - 1e-4:
                        l12, r12 = slide.span_at_beat(chart.time_to_beat(tp))
                        if held_sub < l12 - 0.05 or held_sub > r12 + 0.05:
                            straight_ok = False
                            break
                        if is_single_slide and (t_b - tp) >= max_slide_gap_s - 1e-4:
                            if abs(0.5 * (l12 + r12) - held_sub) > 0.05:
                                straight_ok = False
                                break
                        tp += max_slide_gap_s
                if not straight_ok:
                    slide_sample_gap_gt16ms += 1
                    break
        for te in track_evs:
            l12, r12 = slide.span_at_beat(chart.time_to_beat(te.time_s))
            if te.sublane < l12 - 0.05 or te.sublane > r12 + 0.05:
                slide_track_out_of_span += 1
                break
        if track_evs:
            last_te = track_evs[-1]
            t_chk_end = slide.end_time_s - (0.015 if slide.has_flick_end else 0.0)
            tp = last_te.time_s + max_slide_gap_s
            while tp <= t_chk_end - 1e-4:
                l12, r12 = slide.span_at_beat(chart.time_to_beat(tp))
                if last_te.sublane < l12 - 0.05 or last_te.sublane > r12 + 0.05:
                    slide_track_out_of_span += 1
                    break
                tp += max_slide_gap_s

        if slide.has_flick_end:
            if not _check_flick_sequence(evs, move_reason="slide_flick_move", up_reason="slide_flick_up"):
                invalid_flick_seqs += 1
                missed_slide_flicks += 1

    return {
        "same_finger_overlaps": same_finger_overlaps,
        "over_max_fingers": over_max_fingers,
        "peak_fingers": peak_fingers,
        "short_cooldowns": short_cooldowns,
        "unbalanced_events": unbalanced_events,
        "out_of_bounds": out_of_bounds,
        "non_monotonic": non_monotonic,
        "missed_taps": missed_taps,
        "missed_flicks": missed_flicks,
        "missed_slides": missed_slides,
        "missed_slide_flicks": missed_slide_flicks,
        "invalid_flick_seqs": invalid_flick_seqs,
        "slide_sample_gap_gt16ms": slide_sample_gap_gt16ms,
        "slide_track_out_of_span": slide_track_out_of_span,
    }


def cmd_audit_touch_all(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache_dir)
    files = sorted(cache_dir.glob("*.sus"))
    if not files:
        print(f"未在 {cache_dir} 中找到任何 .sus 谱面文件")
        return 1

    t0 = time.perf_counter()
    totals: dict[str, int] = defaultdict(int)
    chart_hits: dict[str, int] = defaultdict(int)
    global_peak_fingers = 0
    global_peak_chart = ""
    failures: list[tuple[str, dict[str, int]]] = []

    check_keys = (
        "same_finger_overlaps",
        "over_max_fingers",
        "short_cooldowns",
        "unbalanced_events",
        "out_of_bounds",
        "non_monotonic",
        "missed_taps",
        "missed_flicks",
        "missed_slides",
        "missed_slide_flicks",
        "invalid_flick_seqs",
        "slide_sample_gap_gt16ms",
        "slide_track_out_of_span",
    )

    for p in files:
        mid, diff = p.stem.rsplit("_", 1)
        ch = load_chart(mid, diff, cache_dir=cache_dir, auto_fetch=False)
        plan = compile_chart_to_touch(ch)
        res = audit_touch_invariants(ch, plan)
        pk = int(res["peak_fingers"])  # type: ignore[arg-type]
        if pk > global_peak_fingers:
            global_peak_fingers = pk
            global_peak_chart = p.stem
        bad_map: dict[str, int] = {}
        for k in check_keys:
            v = int(res[k])  # type: ignore[arg-type]
            totals[k] += v
            if v > 0:
                chart_hits[k] += 1
                bad_map[k] = v
        if bad_map:
            failures.append((p.stem, bad_map))

    elapsed = time.perf_counter() - t0
    print(f"=== 全库 {len(files)} 张谱面 10 指 12 小格触屏编译门禁体检 ({elapsed:.1f}s) ===")
    print(f"  global_peak_fingers    : {global_peak_fingers:5d} / {NUM_TOUCH_FINGERS} ({global_peak_chart})")
    for k in check_keys:
        print(f"  {k:24s}: {totals[k]:5d} 处 / {chart_hits[k]:4d} 谱")
    if failures:
        print(f"\n[违例谱面 Top {min(len(failures), args.limit)}]")
        for stem, bmap in failures[: args.limit]:
            print(f"  {stem}: {bmap}")

    total_bad = sum(totals[k] for k in check_keys)
    return 0 if (not args.strict or total_bad == 0) else 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HoloDreams-Auto 看谱打歌实验室工具（inspect / verify / play）")
    p.add_argument("--cache-dir", default="data/charts", help="本地谱面缓存目录（默认 data/charts）")
    p.add_argument("--force-refresh", action="store_true", help="强制从官方 CDN 重新拉取 .sus")
    p.add_argument("--verbose", action="store_true", help="输出 DEBUG 日志")

    sub = p.add_subparsers(dest="cmd", required=True)

    sp_i = sub.add_parser("inspect", help="下载/解析谱面并输出音符明细与 6 键编译统计")
    sp_i.add_argument("--song", required=True, help="曲目 ID（如 m0369）或曲名（如 KaienSpectacle）")
    sp_i.add_argument("--difficulty", required=True, choices=["easy", "normal", "hard", "expert", "master"])
    sp_i.add_argument("--refresh-index", action="store_true", help="同步刷新本地曲目索引 song_index.json")

    sp_v = sub.add_parser("verify", help="用 125 FPS 录像离线校验 VisualSync 首拍锁定与全曲误差")
    sp_v.add_argument("--song", required=True, help="曲目 ID 或曲名")
    sp_v.add_argument("--difficulty", required=True, choices=["easy", "normal", "hard", "expert", "master"])
    sp_v.add_argument("--npz", required=True, help="125 FPS 录像元数据 .npz 路径")
    sp_v.add_argument("--avi", default=None, help="可选，显式指定配套 .avi 路径")

    sp_p = sub.add_parser("play", help="实机运行看谱打歌（PC Steam 6 键）")
    sp_p.add_argument("--song", required=True, help="曲目 ID 或曲名（如 KaienSpectacle）")
    sp_p.add_argument("--difficulty", required=True, choices=["easy", "normal", "hard", "expert", "master"])
    sp_p.add_argument("--speed", type=float, default=10.0, help="游戏内流速（默认 10.0）")
    sp_p.add_argument("--offset-ms", type=float, default=0.0, help="全局按键时机微调（ms，正值更晚，负值更早）")
    sp_p.add_argument("--config", default="config.yaml", help="配置文件路径（默认 config.yaml）")
    sp_p.add_argument("--duration", type=float, default=240.0, help="最长运行秒数")
    sp_p.add_argument("--idle-timeout", type=float, default=25.0, help="无音符超时秒数")
    sp_p.add_argument("--guard-lost", type=float, default=2.0, help="暂停图标消失判定结束秒数")
    sp_p.add_argument("--no-guard", action="store_true", help="跳过演奏 HUD 守卫检测")
    sp_p.add_argument("--dry-run", action="store_true", help="仅视觉对拍不发送实际按键")
    sp_p.add_argument("--result-out", default="debug/chart_play_result.png", help="结束后保存结算截图路径")

    sp_a = sub.add_parser("audit-all", help="对全库 .sus 谱面执行终态物理不变量 A/B/C/D 与标杆回归门禁校验")
    sp_a.add_argument("--limit", type=int, default=15, help="每类违例最多展示谱面数（默认 15）")
    sp_a.add_argument("--strict", action="store_true", help="存在关键违例时返回非零退出码")

    sp_t = sub.add_parser("audit-touch-all", help="对全库 .sus 谱面执行 10 指 12 小格触屏编译器不变量门禁校验")
    sp_t.add_argument("--limit", type=int, default=15, help="违例谱面最多展示数（默认 15）")
    sp_t.add_argument("--strict", action="store_true", help="存在任意违例时返回非零退出码")

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname).1s %(name)s: %(message)s",
    )
    if args.cmd == "inspect":
        return cmd_inspect(args)
    if args.cmd == "verify":
        return cmd_verify(args)
    if args.cmd == "play":
        return cmd_play(args)
    if args.cmd == "audit-all":
        return cmd_audit_all(args)
    if args.cmd == "audit-touch-all":
        return cmd_audit_touch_all(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
