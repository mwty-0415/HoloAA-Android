"""PC 端 120 FPS 音游自动打歌研究与诊断工具（bench / record / replay / suite）。

用法（请在管理员终端运行，以匹配 Steam 版 hololive Dreams 的窗口权限）：
1. 测速 + 校验 16:9 轨道几何对齐：
   python tools/pc_rhythm_lab.py bench

2. 实战自动打歌并录制判定带与结算画面（先运行命令，再进歌即可自动开录）：
   python tools/pc_rhythm_lab.py record --play --speed 9.0

   仅录像不按键（自己手打或看 Auto-Live 采样本）：
   python tools/pc_rhythm_lab.py record --speed 9.0

3. 离线回放与量化诊断（支持导出 JSON 报告与异常拼图）：
   python tools/pc_rhythm_lab.py replay debug/pc_song_r10a.npz --report-json out.json --dump-anomalies out_anoms

4. 多录像一键回归评测与基线对比：
   python tools/pc_rhythm_lab.py suite --report-json baseline.json
   python tools/pc_rhythm_lab.py suite --baseline baseline.json
"""

from __future__ import annotations

import argparse
import copy
import heapq
import json
import logging
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from holodreams_auto.config import Config, TouchParams, load_config
from holodreams_auto.geometry import Geometry
from holodreams_auto.player import vision as _vision_mod
from holodreams_auto.player.clock import high_resolution_timer, now, raised_thread_priority
from holodreams_auto.player.guard import load_template, pause_score, pause_visible
from holodreams_auto.player.vision import NUM_LANES, VisionPlayer, VisionStats, _LaneAnalysis

logger = logging.getLogger("pc_rhythm_lab")

CANONICAL_EVENT_KINDS: tuple[str, ...] = (
    "tap",
    "flick",
    "hold_start",
    "slide_move",
    "hold_end",
    "hold_flick",
    "reschedule",
)
TRIGGER_EVENT_KINDS: frozenset[str] = frozenset({"tap", "flick", "hold_start"})
_EVENT_KIND_ALIASES: dict[str, str] = {
    "hold_release": "hold_end",
    "hold_flick_end": "hold_flick",
}
DEFAULT_SUITE_SAMPLES: tuple[str, ...] = (
    "debug/pc_song_r9j.npz",
    "debug/pc_song_r10a.npz",
    "debug/pc_song_r10a_kaien10.npz",
    "debug/pc_song_r10a_kaien9.npz",
)
_SIM_CLOCK_BASE: float = 1000.0


def _normalize_event_kind(kind: str) -> str:
    k = str(kind or "").strip()
    return _EVENT_KIND_ALIASES.get(k, k)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(data)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _save_png(path: Path, bgr: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", bgr)
    if ok:
        _atomic_write_bytes(path, buf.tobytes())


def _save_json_atomic(path: Path, payload: Any) -> None:
    raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    _atomic_write_bytes(path, raw)


def _save_text_atomic(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def draw_rhythm_overlay(frame: np.ndarray, geo: Geometry, player: VisionPlayer, lane_keys: str = "S,D,F,J,K,L") -> np.ndarray:
    """在 16:9 实机帧上绘制判定线、前瞻带、6 轨道透视边界与键位标签。"""
    vis = frame.copy()
    h, w = vis.shape[:2]
    jy = int(round(geo.judge_y))
    cv2.line(vis, (0, jy), (w - 1, jy), (0, 0, 255), 2)
    cv2.line(vis, (0, player.y_top), (w - 1, player.y_top), (0, 255, 255), 1)
    cv2.line(vis, (0, player.y_mid), (w - 1, player.y_mid), (255, 200, 0), 1)
    cv2.line(vis, (0, player.y_bot), (w - 1, player.y_bot), (0, 255, 255), 2)

    trig_y = player.y_top + player._trig_idx()
    cv2.line(vis, (player._x0, trig_y), (player._x1, trig_y), (255, 0, 255), 1)

    keys = [k.strip() for k in lane_keys.split(",") if k.strip()]
    for lane in range(NUM_LANES):
        bx0, bx1 = geo.lane_bounds(lane, NUM_LANES, y=geo.judge_y, shrink=0.0)
        tx0, tx1 = geo.lane_bounds(lane, NUM_LANES, y=float(player.y_top), shrink=0.0)
        pts = np.array([[tx0, player.y_top], [tx1, player.y_top], [bx1, jy], [bx0, jy]], dtype=np.int32)
        cv2.polylines(vis, [pts], True, (0, 220, 0), 1)
        hx0, hx1 = player.lane_cols_head[lane]
        cv2.rectangle(vis, (hx0, trig_y), (hx1, player.y_bot), (255, 160, 0), 1)
        lbl = keys[lane] if lane < len(keys) else str(lane)
        cx = int(round(geo.lane_x(lane, NUM_LANES, y=geo.judge_y)))
        cv2.putText(vis, f"{lane}:{lbl}", (cx - 22, min(h - 10, jy + 32)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(
        vis,
        f"{w}x{h} speed={player.note_speed:.1f} y_top={player.y_top} trig={trig_y} y_bot={player.y_bot} judge={jy}",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    return vis


def _pct_stats(dts_ms: list[float]) -> str:
    if not dts_ms:
        return "n=0"
    arr = np.asarray(dts_ms, dtype=np.float64)
    fps = 1000.0 / float(arr.mean()) if arr.mean() > 0 else 0.0
    return (
        f"n={len(arr)} avg={arr.mean():.2f}ms ({fps:.1f} FPS) "
        f"p50={np.percentile(arr, 50):.2f}ms p95={np.percentile(arr, 95):.2f}ms p99={np.percentile(arr, 99):.2f}ms"
    )


def _bench_capture_loop(grab_fn: Any, dur_s: float, *, src: Any = None, after_fn: Any = None) -> dict[str, Any]:
    """统计总帧率、相邻帧像素去重后的真实画面更新 FPS、p50/p95/p99 帧间隔与进程 CPU 占用。"""
    call_dts: list[float] = []
    uniq_dts: list[float] = []
    modes: dict[str, int] = {}
    prev_sample: np.ndarray | None = None
    last_uniq_t: float | None = None
    last_shape: tuple[int, ...] = ()
    total = 0
    unique = 0
    t_start = now()
    cpu_start = time.process_time()
    prev_t = t_start
    t_end = t_start + dur_s
    while now() < t_end:
        img = grab_fn()
        if after_fn is not None:
            after_fn(img)
        t_after = now()
        if total > 0:
            call_dts.append((t_after - prev_t) * 1000.0)
        prev_t = t_after
        total += 1
        last_shape = tuple(img.shape)
        if src is not None:
            m = getattr(src, "_last_grab_mode", "unknown")
            modes[m] = modes.get(m, 0) + 1
        sample = img[::4, ::4, :]
        if prev_sample is None or not np.array_equal(sample, prev_sample):
            unique += 1
            if last_uniq_t is not None:
                uniq_dts.append((t_after - last_uniq_t) * 1000.0)
            last_uniq_t = t_after
            prev_sample = sample.copy()
    wall = max(1e-6, now() - t_start)
    cpu_pct = (time.process_time() - cpu_start) / wall * 100.0
    dup_pct = (1.0 - unique / max(1, total)) * 100.0
    return {
        "total": total,
        "total_fps": total / wall,
        "unique": unique,
        "unique_fps": unique / wall,
        "dup_pct": dup_pct,
        "cpu_pct": cpu_pct,
        "call_dts": call_dts,
        "uniq_dts": uniq_dts,
        "modes": modes,
        "shape": last_shape,
    }


def _format_bench_summary(res: dict[str, Any]) -> str:
    return (
        f"total={res['total']} ({res['total_fps']:.1f} FPS) | "
        f"去重真实={res['unique']} ({res['unique_fps']:.1f} FPS, 重复={res['dup_pct']:.1f}%) | "
        f"CPU={res['cpu_pct']:.1f}%\n"
        f"    调用间隔: {_pct_stats(res['call_dts'])}\n"
        f"    新帧间隔: {_pct_stats(res['uniq_dts'])} modes={res['modes']}"
    )


def cmd_bench(cfg: Config, args: argparse.Namespace) -> int:
    from holodreams_auto.device.pc_win32 import (
        _bring_window_to_front,
        _is_pid_elevated,
        get_window_pid,
        is_self_elevated,
        open_pc_device,
        query_display_refresh_info,
    )

    cfg.device.backend = "pc"
    cap_arg = str(getattr(args, "capture", "auto") or "auto").strip().lower()
    if cap_arg in ("auto", "dxgi", "gdi"):
        cfg.device.pc_capture_backend = cap_arg
    with open_pc_device(cfg.device) as (src, touch):
        hwnd = src.hwnd
        pid = get_window_pid(hwnd)
        disp = query_display_refresh_info(hwnd)
        print(
            f"[PC窗口] hwnd={hwnd:#x} pid={pid} self_admin={is_self_elevated()} game_admin={_is_pid_elevated(pid)} "
            f"raw_client={src.raw_client_size} viewport={src.size} offset={src.viewport_offset} "
            f"capture={cfg.device.pc_capture_backend} kb_lanes={touch.is_keyboard_lanes} keys={cfg.device.pc_lane_keys}"
        )
        print(
            f"[显示刷新] 游戏屏={disp['monitor_device']}@{disp['monitor_hz']}Hz (支持={disp['monitor_supported_hz']}) | "
            f"主屏={disp['primary_device']}@{disp['primary_hz']}Hz (支持={disp['primary_supported_hz']}) | "
            f"DWM合成={disp['dwm_compose_hz']}Hz"
        )
        max_primary_hz = max(disp["primary_supported_hz"] or [0])
        if 0 < disp["dwm_compose_hz"] < 100.0 and max_primary_hz >= 120:
            print(
                f"[刷新率提示] 当前 DWM 合成帧率仅 {disp['dwm_compose_hz']}Hz（主屏 {disp['primary_device']} 当前为 "
                f"{disp['primary_hz']}Hz，硬件最高支持 {max_primary_hz}Hz）；在 Windows 显示设置将主屏调至 120Hz+ 即可解锁 120+ FPS 抓帧。"
            )
        if not args.no_front:
            _bring_window_to_front(hwnd)
            time.sleep(0.2)

        w, h = src.size
        geo = Geometry(w, h, cfg.geometry)
        player = VisionPlayer(
            geo,
            cfg.play.vision,
            cfg.play.touch,
            backend=None,
            record_only=True,
            offset_ms=cfg.play.offset_ms,
            note_speed=args.speed,
        )
        print(
            f"[几何参数] {w}x{h} (ratio={w/h:.4f}) y_top={player.y_top} y_mid={player.y_mid} y_bot={player.y_bot} "
            f"judge_y={geo.judge_y:.1f} sub={player._sub_w}x{player._sub_h} stride={player._fast_stride}"
        )

        frame, _ = src.grab_foreground()
        tpl = load_template()
        if tpl is not None:
            ps = pause_score(frame, tpl)
            print(f"[暂停模板] pause_score={ps:.3f} visible={ps >= 0.85}")
        overlay = draw_rhythm_overlay(frame, geo, player, cfg.device.pc_lane_keys)
        out_png = Path(args.overlay)
        _save_png(out_png, overlay)
        print(f"[叠加图] 已保存到 {out_png}")

        dur = max(1.0, float(args.seconds))

        if cap_arg == "compare":
            # 对比 GDI BitBlt 与 DXGI Desktop Duplication
            src._release_dxgi()
            src._capture_backend = "gdi"
            res_gdi = _bench_capture_loop(lambda: src.grab_region(player.y_top, player.y_bot)[0], dur, src=src)
            print(f"[对比 GDI] grab_region({player.y_top}..{player.y_bot}, shape={res_gdi['shape']}): {_format_bench_summary(res_gdi)}")

            src._capture_backend = "dxgi"
            src._dxgi_retry_after = 0.0
            src._dxgi_fail_count = 0
            if not args.no_front:
                _bring_window_to_front(hwnd)
                time.sleep(0.15)
            # 预热一帧建立 DXGI 输出复制会话
            src.grab_region(player.y_top, player.y_bot)
            res_dxgi = _bench_capture_loop(lambda: src.grab_region(player.y_top, player.y_bot)[0], dur, src=src)
            print(f"[对比 DXGI] grab_region({player.y_top}..{player.y_bot}, shape={res_dxgi['shape']}): {_format_bench_summary(res_dxgi)}")
            return 0

        # 1. grab_region（带去重真实 FPS 与 CPU 统计）
        src.grab_region(player.y_top, player.y_bot)
        res1 = _bench_capture_loop(lambda: src.grab_region(player.y_top, player.y_bot)[0], dur, src=src)
        print(f"[测速 1] grab_region({player.y_top}..{player.y_bot}, shape={res1['shape']}): {_format_bench_summary(res1)}")

        # 2. grab_region + VisionPlayer._analyze_crop_detailed
        player.reset()
        res2 = _bench_capture_loop(
            lambda: src.grab_region(player.y_top, player.y_bot)[0],
            dur,
            src=src,
            after_fn=player._analyze_crop_detailed,
        )
        print(f"[测速 2] grab_region + 视觉分析全链路: {_format_bench_summary(res2)}")

        # 3. grab_foreground
        res3 = _bench_capture_loop(lambda: src.grab_foreground()[0], min(2.0, dur), src=src)
        print(f"[测速 3] grab_foreground(完整视口): {_format_bench_summary(res3)}")

        # 4. PrintWindow capture
        res4 = _bench_capture_loop(src.capture, min(2.0, dur))
        print(f"[测速 4] PrintWindow capture(完整视口): {_format_bench_summary(res4)}")
    return 0


def _pack_metrics(metrics: list[_LaneAnalysis]) -> np.ndarray:
    arr = np.zeros((NUM_LANES, 5), dtype=np.float32)
    for i, m in enumerate(metrics[:NUM_LANES]):
        flags = (
            (1 if m.head_ok else 0)
            | (2 if m.is_flick else 0)
            | (4 if m.hold_rib_ok else 0)
            | (8 if m.hold_tail_ok else 0)
            | (16 if m.tail_flick else 0)
            | (32 if m.is_beam else 0)
            | (64 if m.is_accent else 0)
            | (128 if m.bot_unclipped else 0)
        )
        arr[i, 0] = m.head_score
        arr[i, 1] = m.rib_score
        arr[i, 2] = m.bar_center_y
        arr[i, 3] = m.bar_bot_y
        arr[i, 4] = float(flags)
    return arr


def cmd_record(cfg: Config, args: argparse.Namespace) -> int:
    from holodreams_auto.device.pc_win32 import open_pc_device
    from holodreams_auto.hotkey import GlobalHotkeyWatcher

    cfg.device.backend = "pc"
    if args.lead_ms is not None:
        cfg.play.vision.lead_ms = float(args.lead_ms)
    out_meta = Path(args.out)
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    out_avi = out_meta.with_suffix(".avi")
    out_gameplay_png = out_meta.with_name(out_meta.stem + "_gameplay.png")
    out_result_png = out_meta.with_name(out_meta.stem + "_result.png")

    stop_ev = threading.Event()
    hk = GlobalHotkeyWatcher(cfg.device.stop_hotkey, stop_ev.set)
    hk.start()

    try:
        with open_pc_device(cfg.device) as (src, touch):
            w, h = src.size
            geo = Geometry(w, h, cfg.geometry)
            writer: cv2.VideoWriter | None = None
            timestamps: list[float] = []
            metrics_list: list[np.ndarray] = []
            events_all: list[dict[str, Any]] = []
            first_t: list[float] = []
            saved_gameplay = [False]

            def _on_trace(sub: np.ndarray, t: float, metrics: list[_LaneAnalysis], evs: list[dict[str, Any]]) -> None:
                nonlocal writer
                if not first_t:
                    first_t.append(t)
                    print("[已触发] 检测到演奏画面，开始高速采样" + ("与自动按键！" if args.play else "！"))
                rel_t = t - first_t[0]
                if writer is None and not args.no_video:
                    sh, sw = sub.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                    writer = cv2.VideoWriter(str(out_avi), fourcc, 60.0, (sw, sh))
                if writer is not None:
                    writer.write(np.ascontiguousarray(sub))
                timestamps.append(rel_t)
                metrics_list.append(_pack_metrics(metrics))
                for ev in evs:
                    ev_copy = dict(ev)
                    ev_copy["rel_t"] = round(rel_t, 5)
                    events_all.append(ev_copy)

            player = VisionPlayer(
                geo,
                cfg.play.vision,
                cfg.play.touch,
                backend=touch if args.play else None,
                record_only=not args.play,
                offset_ms=float(args.offset),
                note_speed=float(args.speed),
                trace_hook=_on_trace,
            )
            tpl = None if args.no_guard else load_template()
            mode_txt = "实打 + 录像" if args.play else "仅录像（不按键）"
            print(
                f"[准备就绪] 模式={mode_txt} 分辨率={w}x{h} 流速={args.speed:.1f} offset={args.offset:+.1f}ms "
                f"停止热键={cfg.device.stop_hotkey}"
            )
            if tpl is not None:
                print("请在 PC 端开始一首歌曲，检测到演奏 HUD 后会自动开始；结束后自动保存结算图并退出...")
            else:
                print("已跳过 HUD 检测，立即开始录制...")

            # 启动一个后台轻量监听：进入演奏约 4 秒后保存 1 张全屏叠加图供对齐检查
            def _grab_gameplay_once() -> None:
                while not stop_ev.is_set() and not saved_gameplay[0]:
                    if len(events_all) >= 3:
                        try:
                            f_full, _ = src.grab_foreground()
                            _save_png(out_gameplay_png, draw_rhythm_overlay(f_full, geo, player, cfg.device.pc_lane_keys))
                            saved_gameplay[0] = True
                        except Exception:
                            pass
                        return
                    time.sleep(0.2)

            snap_th = threading.Thread(target=_grab_gameplay_once, daemon=True)
            snap_th.start()

            try:
                stats = player.run(
                    src,
                    stop=stop_ev,
                    max_duration_s=float(args.duration),
                    idle_timeout_s=float(args.idle_timeout),
                    record_only=not args.play,
                    pause_template=tpl,
                    guard_lost_s=float(args.guard_lost),
                )
            except KeyboardInterrupt:
                stop_ev.set()
                stats = player.last_stats
            finally:
                if writer is not None:
                    writer.release()

            # 演奏结束后等待结算画面稳定并抓一张结算图（方便核对 Perfect/Great/Good/Bad/Miss）
            if not stop_ev.is_set() and tpl is not None and stats.frames > 60:
                print("演奏已结束，等待 3.5 秒抓取结算截图...")
                time.sleep(3.5)
                try:
                    res_img, _ = src.grab_foreground()
                    _save_png(out_result_png, res_img)
                    print(f"[结算图] 已保存到 {out_result_png}")
                except Exception as exc:
                    print(f"[结算图] 抓取失败：{exc}")

            ts_arr = np.asarray(timestamps, dtype=np.float64)
            dts_ms = (np.diff(ts_arr) * 1000.0).tolist() if ts_arr.size >= 2 else []
            meta = {
                "width": w,
                "height": h,
                "note_speed": float(args.speed),
                "offset_ms": float(args.offset),
                "lead_ms": float(cfg.play.vision.lead_ms),
                "play_enabled": bool(args.play),
                "y_top": player.y_top,
                "y_mid": player.y_mid,
                "y_bot": player.y_bot,
                "x0": player._x0,
                "x1": player._x1,
                "sub_w": player._sub_w,
                "sub_h": player._sub_h,
                "fast_stride": player._fast_stride,
                "est_v_px_ms_final": player._est_v_px_ms,
                "init_v_px_ms": player._init_v_px_ms,
                "frames": stats.frames,
                "fps": stats.fps,
                "taps": stats.taps,
                "flicks": stats.flicks,
                "holds": stats.holds,
                "keys_sent": int(getattr(touch, "keys_sent_count", 0)) if args.play else 0,
                "fg_miss": int(getattr(touch, "fg_miss_count", 0)) if args.play else 0,
                "video": str(out_avi) if not args.no_video else "",
                "gameplay_png": str(out_gameplay_png) if saved_gameplay[0] else "",
                "result_png": str(out_result_png) if out_result_png.exists() else "",
            }
            np.savez_compressed(
                out_meta,
                timestamps=ts_arr,
                metrics=np.stack(metrics_list, axis=0) if metrics_list else np.zeros((0, NUM_LANES, 5), dtype=np.float32),
                events_json=np.array(json.dumps(events_all, ensure_ascii=False)),
                meta_json=np.array(json.dumps(meta, ensure_ascii=False)),
            )
            play_extra = (
                f" keys_sent={meta['keys_sent']} fg_miss={meta['fg_miss']}" if args.play else ""
            )
            print(
                f"[录制完成] 帧数={stats.frames} ({stats.fps:.1f} FPS) taps={stats.taps} flicks={stats.flicks} holds={stats.holds}{play_extra}\n"
                f"  帧间隔统计: {_pct_stats(dts_ms)}\n"
                f"  终值流速估算: {player._est_v_px_ms:.4f} px/ms (初值 {player._init_v_px_ms:.4f})\n"
                f"  元数据: {out_meta}" + (f" | 条带录像: {out_avi}" if not args.no_video else "")
            )
    finally:
        hk.stop()
    return 0


class _ReplayKbBackend:
    """离线回放用的虚拟 PC 键盘后端（is_keyboard_lanes=True），记录仿真执行的按键流。"""

    is_keyboard_lanes = True

    def __init__(self) -> None:
        self.ops: list[tuple[str, int, int, int]] = []

    def down(self, finger: int, x: int = 0, y: int = 0) -> None:
        self.ops.append(("down", int(finger), int(x), int(y)))

    def move(self, finger: int, x: int = 0, y: int = 0) -> None:
        self.ops.append(("move", int(finger), int(x), int(y)))

    def up(self, finger: int) -> None:
        self.ops.append(("up", int(finger), 0, 0))

    def flush(self) -> None:
        pass

    def release_all(self) -> None:
        pass


class _OfflineTouchWorkerSim:
    """无后台线程的确定性 `_TouchWorker` 离线仿真器。

    精确镜像 `holodreams_auto.player.vision._TouchWorker` 的 PC 键盘模式调度堆逻辑，
    统计：
    - 强拉早抬 `> 3ms` 次数（`_prepare_kb_retrigger` 提前拉起待执行 `up` 或强切活跃长按）
    - 交棒冲刷次数（`_flush_kb_handover_before` 在斜滑 45ms 重叠到期前提前冲刷原轨）
    - 改期成功/拒绝次数、原地升级长按次数、仿真按键时序。
    """

    def __init__(
        self,
        backend: Any,
        touch_params: TouchParams,
        *,
        clock_base: float = _SIM_CLOCK_BASE,
        on_upgrade_hold: Callable[[int, int, float], None] | None = None,
    ) -> None:
        self.backend = backend
        self.tp = touch_params
        self._kb_mode = bool(getattr(backend, "is_keyboard_lanes", False))
        self.max_fingers = NUM_LANES if self._kb_mode else max(NUM_LANES, int(touch_params.max_fingers))
        self._clock_base = float(clock_base)
        self._cur_t = self._clock_base
        self._on_upgrade_hold = on_upgrade_hold

        self._heap: list[tuple[float, int, str, int, int, int, int]] = []
        self._seq = 0
        self._next_token = 1
        self._finger_token: dict[int, int] = {}
        self._finger_busy_until: dict[int, float] = {}
        self._held_fingers: set[int] = set()
        self._pending_tap_fingers: set[int] = set()
        self._finger_tap_at: dict[int, float] = {}
        self._superseded_tap_toks: set[int] = set()
        self._cancelled_toks: set[int] = set()
        self._kb_handover_prev: dict[int, tuple[int, int, float, float]] = {}

        # 仿真诊断指标
        self.retrigger_count: int = 0
        self.forced_early_up_gt3ms: int = 0
        self.forced_early_up_events: list[dict[str, Any]] = []
        self.handover_flush_count: int = 0
        self.handover_flush_events: list[dict[str, Any]] = []
        self.reschedule_applied: int = 0
        self.reschedule_rejected: int = 0
        self.upgrade_hold_count: int = 0
        self.executed_downs: int = 0
        self.executed_ups: int = 0
        self.executed_ops: list[tuple[float, str, int]] = []

    def advance_to(self, sim_t: float) -> None:
        self._cur_t = float(sim_t)
        self._drain_until(self._cur_t + 0.0008)

    def drain_all(self) -> None:
        if self._heap:
            self._cur_t = max(self._cur_t, max(item[0] for item in self._heap) + 0.001)
            self._drain_until(self._cur_t + 0.001)

    def _drain_until(self, cutoff_t: float) -> None:
        while self._heap and self._heap[0][0] <= cutoff_t:
            at, _seq, op, finger, x, y, tok = heapq.heappop(self._heap)
            if tok in self._cancelled_toks:
                continue
            if op == "up":
                if tok in self._superseded_tap_toks:
                    self._superseded_tap_toks.discard(tok)
                    continue
                self._pending_tap_fingers.discard(finger)
                self.executed_ups += 1
                self.backend.up(finger)
            elif op == "down":
                self.executed_downs += 1
                self.backend.down(finger, x, y)
            elif op == "move":
                self.backend.move(finger, x, y)
            self.executed_ops.append((at - self._clock_base, op, finger))

    def _push(self, at: float, op: str, finger: int, x: int, y: int, tok: int) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (at, self._seq, op, finger, x, y, tok))

    def _alloc_finger(self, preferred_lane: int, start_at: float) -> int:
        if self._kb_mode:
            return max(0, min(NUM_LANES - 1, int(preferred_lane)))
        if (
            preferred_lane not in self._held_fingers
            and self._finger_busy_until.get(preferred_lane, -1.0) <= start_at
        ):
            return preferred_lane
        for f in range(NUM_LANES, self.max_fingers):
            if f not in self._held_fingers and self._finger_busy_until.get(f, -1.0) <= start_at:
                return f
        for f in range(self.max_fingers):
            if f not in self._held_fingers and self._finger_busy_until.get(f, -1.0) <= start_at:
                return f
        candidates = [f for f in range(self.max_fingers) if f not in self._held_fingers]
        if candidates:
            return min(candidates, key=lambda f: self._finger_busy_until.get(f, -1.0))
        return preferred_lane

    def _prepare_kb_retrigger(self, finger: int, start_at: float) -> float:
        busy_until = self._finger_busy_until.get(finger, -1.0)
        if busy_until <= start_at and finger not in self._held_fingers and finger not in self._pending_tap_fingers:
            return start_at
        self.retrigger_count += 1
        old_tok = self._finger_token.get(finger, -1)
        was_held = finger in self._held_fingers
        orig_up_at: float | None = None
        if old_tok >= 0:
            for item in self._heap:
                if (
                    item[2] == "up"
                    and item[3] == finger
                    and item[6] == old_tok
                    and old_tok not in self._cancelled_toks
                    and old_tok not in self._superseded_tap_toks
                ):
                    if orig_up_at is None or item[0] > orig_up_at:
                        orig_up_at = item[0]
            self._superseded_tap_toks.add(old_tok)
        self._pending_tap_fingers.discard(finger)
        self._held_fingers.discard(finger)
        gap_s = 0.011
        cur_t = self._cur_t
        if start_at >= cur_t + gap_s:
            up_at = start_at - gap_s
            eff_start = start_at
        else:
            up_at = cur_t
            eff_start = cur_t + gap_s
        if orig_up_at is not None:
            pull_ms = (orig_up_at - up_at) * 1000.0
            if pull_ms > 3.0:
                self.forced_early_up_gt3ms += 1
                self.forced_early_up_events.append(
                    {
                        "lane": finger,
                        "t": round(cur_t - self._clock_base, 5),
                        "orig_up_t": round(orig_up_at - self._clock_base, 5),
                        "forced_up_t": round(up_at - self._clock_base, 5),
                        "pull_ms": round(pull_ms, 2),
                        "reason": "retrigger_pending_up",
                    }
                )
        elif was_held:
            self.forced_early_up_gt3ms += 1
            self.forced_early_up_events.append(
                {
                    "lane": finger,
                    "t": round(cur_t - self._clock_base, 5),
                    "orig_up_t": None,
                    "forced_up_t": round(up_at - self._clock_base, 5),
                    "pull_ms": None,
                    "reason": "retrigger_active_hold",
                }
            )
        rel_tok = self._next_token
        self._next_token += 1
        self._push(up_at, "up", finger, 0, 0, rel_tok)
        return eff_start

    def _flush_kb_handover_before(self, finger: int, before_at: float) -> float:
        prev = self._kb_handover_prev.pop(finger, None)
        if not self._kb_mode or prev is None:
            return before_at
        old_f, old_tok, down_at, old_rel_at = prev
        if old_rel_at < before_at or self._finger_token.get(old_f) != old_tok:
            return before_at
        self.handover_flush_count += 1
        self._superseded_tap_toks.add(old_tok)
        early_up_at = min(before_at - 0.004, max(down_at + 0.004, (down_at + before_at) * 0.5))
        if early_up_at <= down_at:
            early_up_at = down_at + 0.002
        eff_before = max(before_at, early_up_at + 0.002)
        self.handover_flush_events.append(
            {
                "lane": finger,
                "old_lane": old_f,
                "t": round(self._cur_t - self._clock_base, 5),
                "old_rel_t": round(old_rel_at - self._clock_base, 5),
                "early_up_t": round(early_up_at - self._clock_base, 5),
                "pull_ms": round((old_rel_at - early_up_at) * 1000.0, 2),
            }
        )
        early_tok = self._next_token
        self._next_token += 1
        self._finger_token[old_f] = early_tok
        self._finger_busy_until[old_f] = early_up_at + 0.002
        self._push(early_up_at, "up", old_f, 0, 0, early_tok)
        return eff_before

    def schedule_tap(self, lane: int, tx: int, ty: int, start_at: float, hold_s: float) -> int:
        finger = self._alloc_finger(lane, start_at)
        if self._kb_mode:
            start_at = self._prepare_kb_retrigger(finger, start_at)
        tok = self._next_token
        self._next_token += 1
        self._finger_token[finger] = tok
        self._pending_tap_fingers.add(finger)
        self._finger_tap_at[finger] = start_at
        self._finger_busy_until[finger] = max(self._finger_busy_until.get(finger, -1.0), start_at + hold_s + 0.002)
        self._push(start_at, "down", finger, tx, ty, tok)
        self._push(start_at + hold_s, "up", finger, 0, 0, tok)
        return finger

    def reschedule_pending_down(self, finger: int, new_start_at: float, hold_s: float | None = None) -> bool:
        if finger < 0:
            self.reschedule_rejected += 1
            return False
        old_tok = self._finger_token.get(finger, -1)
        if old_tok < 0 or old_tok in self._cancelled_toks:
            self.reschedule_rejected += 1
            return False
        found_item: tuple[float, int, str, int, int, int, int] | None = None
        for item in self._heap:
            if item[2] == "down" and item[3] == finger and item[6] == old_tok:
                found_item = item
                break
        if found_item is None:
            self.reschedule_rejected += 1
            return False
        old_at, _seq, _op, _f, tx, ty, _tok = found_item
        eff_start = max(self._cur_t, new_start_at)
        if self._kb_mode and eff_start < old_at:
            latest_prev_up = -1.0
            for item in self._heap:
                it_at, _s, it_op, it_f, _x, _y, it_tok = item
                if (
                    it_f == finger
                    and it_op == "up"
                    and it_tok != old_tok
                    and it_tok not in self._cancelled_toks
                    and it_tok not in self._superseded_tap_toks
                ):
                    if it_at > latest_prev_up:
                        latest_prev_up = it_at
            if latest_prev_up >= 0.0:
                eff_start = min(old_at, max(eff_start, latest_prev_up + 0.008))
        if abs(eff_start - old_at) < 0.0025:
            self.reschedule_rejected += 1
            return False
        self._cancelled_toks.add(old_tok)
        new_tok = self._next_token
        self._next_token += 1
        self._finger_token[finger] = new_tok
        self._push(eff_start, "down", finger, tx, ty, new_tok)
        if hold_s is not None:
            self._pending_tap_fingers.add(finger)
            self._finger_tap_at[finger] = eff_start
            self._finger_busy_until[finger] = eff_start + hold_s + 0.002
            self._push(eff_start + hold_s, "up", finger, 0, 0, new_tok)
        else:
            self._held_fingers.add(finger)
            self._finger_busy_until[finger] = float("inf")
        self.reschedule_applied += 1
        return True

    def _push_flick_tail(
        self,
        finger: int,
        tx: int,
        ty: int,
        start_at: float,
        dy: int,
        duration_s: float,
        steps: int,
        tok: int,
    ) -> None:
        steps = max(2, steps)
        dur = max(0.032, duration_s)
        settle_s = 0.004
        self._finger_busy_until[finger] = max(
            self._finger_busy_until.get(finger, -1.0), start_at + dur + settle_s + 0.002
        )
        move_span = dur - settle_s
        for i in range(1, steps + 1):
            cur_y = max(0, int(round(ty - dy * (i / steps))))
            t_step = start_at + move_span * (i / steps)
            self._push(t_step, "move", finger, tx, cur_y, tok)
        self._push(start_at + dur, "up", finger, 0, 0, tok)

    def schedule_flick(
        self,
        lane: int,
        tx: int,
        ty: int,
        start_at: float,
        dy: int,
        duration_s: float,
        steps: int,
    ) -> int:
        if self._kb_mode:
            return self.schedule_tap(lane, tx, ty, start_at, max(0.016, self.tp.tap_hold_ms / 1000.0))
        finger = self._alloc_finger(lane, start_at)
        tok = self._next_token
        self._next_token += 1
        self._finger_token[finger] = tok
        self._push(start_at, "down", finger, tx, ty, tok)
        self._push_flick_tail(finger, tx, ty, start_at, dy, duration_s, steps, tok)
        return finger

    def upgrade_flick(
        self,
        finger: int,
        lane: int,
        tx: int,
        ty: int,
        start_at: float,
        dy: int,
        duration_s: float,
        steps: int,
    ) -> int:
        if self._kb_mode:
            if finger == lane and finger in self._pending_tap_fingers:
                return finger
            return self.schedule_tap(lane, tx, ty, start_at, max(0.016, self.tp.tap_hold_ms / 1000.0))
        if finger >= 0 and finger in self._pending_tap_fingers:
            old_tok = self._finger_token.get(finger, -1)
            if old_tok >= 0:
                self._superseded_tap_toks.add(old_tok)
                self._pending_tap_fingers.discard(finger)
                tap_at = max(self._cur_t, self._finger_tap_at.pop(finger, start_at))
                new_tok = self._next_token
                self._next_token += 1
                self._finger_token[finger] = new_tok
                self._push_flick_tail(finger, tx, ty, tap_at, dy, duration_s, steps, new_tok)
                return finger
        f = self._alloc_finger(lane, start_at)
        tok = self._next_token
        self._next_token += 1
        self._finger_token[f] = tok
        self._push(start_at, "down", f, tx, ty, tok)
        self._push_flick_tail(f, tx, ty, start_at, dy, duration_s, steps, tok)
        return f

    def start_hold(self, lane: int, tx: int, ty: int, start_at: float) -> int:
        finger = self._alloc_finger(lane, start_at)
        if self._kb_mode:
            start_at = self._prepare_kb_retrigger(finger, start_at)
        tok = self._next_token
        self._next_token += 1
        self._finger_token[finger] = tok
        self._held_fingers.add(finger)
        self._finger_busy_until[finger] = float("inf")
        self._push(start_at, "down", finger, tx, ty, tok)
        return finger

    def move_hold(self, finger: int, tx: int, ty: int, at: float, target_lane: int | None = None) -> int:
        if finger < 0:
            return finger
        tok = self._finger_token.get(finger, -1)
        if tok < 0 or finger not in self._held_fingers:
            return finger
        if self._kb_mode and target_lane is not None:
            new_f = max(0, min(NUM_LANES - 1, int(target_lane)))
            if new_f == finger:
                return finger
            down_at = self._prepare_kb_retrigger(new_f, at)
            down_at = self._flush_kb_handover_before(finger, down_at)
            new_tok = self._next_token
            self._next_token += 1
            self._finger_token[new_f] = new_tok
            self._held_fingers.add(new_f)
            self._finger_busy_until[new_f] = float("inf")
            self._push(down_at, "down", new_f, tx, ty, new_tok)
            self._held_fingers.discard(finger)
            rel_at = down_at + 0.045
            self._finger_busy_until[finger] = rel_at + 0.002
            self._push(rel_at, "up", finger, 0, 0, tok)
            self._kb_handover_prev[new_f] = (finger, tok, down_at, rel_at)
            return new_f
        self._push(at, "move", finger, tx, ty, tok)
        return finger

    def upgrade_hold(self, finger: int, lane: int, tx: int, ty: int, at: float) -> int:
        self.upgrade_hold_count += 1
        if self._on_upgrade_hold is not None:
            self._on_upgrade_hold(lane, finger, at - self._clock_base)
        if finger >= 0 and finger in self._pending_tap_fingers:
            tok = self._finger_token.get(finger, -1)
            if tok >= 0:
                self._superseded_tap_toks.add(tok)
                self._pending_tap_fingers.discard(finger)
                self._held_fingers.add(finger)
                self._finger_busy_until[finger] = float("inf")
                return finger
        f = self._alloc_finger(lane, at)
        if self._kb_mode:
            at = self._prepare_kb_retrigger(f, at)
        tok = self._next_token
        self._next_token += 1
        self._finger_token[f] = tok
        self._held_fingers.add(f)
        self._finger_busy_until[f] = float("inf")
        self._push(at, "down", f, tx, ty, tok)
        return f

    def release_hold(self, finger: int, at: float) -> None:
        if finger < 0:
            return
        tok = self._finger_token.get(finger, -1)
        eff_at = self._flush_kb_handover_before(finger, at)
        self._held_fingers.discard(finger)
        self._finger_busy_until[finger] = eff_at + 0.002
        if tok >= 0:
            self._push(eff_at, "up", finger, 0, 0, tok)

    def flick_release_hold(
        self,
        finger: int,
        tx: int,
        ty: int,
        at: float,
        dy: int,
        duration_s: float,
        steps: int,
    ) -> None:
        if finger < 0:
            return
        if self._kb_mode:
            self.release_hold(finger, at)
            return
        steps = max(2, steps)
        dur = max(0.032, duration_s)
        settle_s = 0.004
        move_span = dur - settle_s
        tok = self._finger_token.get(finger, -1)
        if tok < 0:
            return
        self._held_fingers.discard(finger)
        self._finger_busy_until[finger] = at + dur + settle_s + 0.002
        for i in range(1, steps + 1):
            cur_y = max(0, int(round(ty - dy * (i / steps))))
            t_step = at + move_span * (i / steps)
            self._push(t_step, "move", finger, tx, cur_y, tok)
        self._push(at + dur, "up", finger, 0, 0, tok)

    def cancel_all(self) -> None:
        for item in self._heap:
            self._cancelled_toks.add(item[6])
        self._heap.clear()
        self._held_fingers.clear()
        self._pending_tap_fingers.clear()
        self._finger_tap_at.clear()
        self._superseded_tap_toks.clear()
        self._kb_handover_prev.clear()
        self._finger_busy_until.clear()

    def close(self) -> None:
        self.cancel_all()

    def summary(self) -> dict[str, Any]:
        pulls = [float(ev["pull_ms"]) for ev in self.forced_early_up_events if ev.get("pull_ms") is not None]
        return {
            "forced_early_up_gt3ms": self.forced_early_up_gt3ms,
            "forced_early_up_max_ms": round(max(pulls), 2) if pulls else 0.0,
            "handover_flush_count": self.handover_flush_count,
            "retrigger_count": self.retrigger_count,
            "reschedule_applied": self.reschedule_applied,
            "reschedule_rejected": self.reschedule_rejected,
            "upgrade_hold_count": self.upgrade_hold_count,
            "executed_downs": self.executed_downs,
            "executed_ups": self.executed_ups,
            "forced_early_up_events": self.forced_early_up_events[:50],
            "handover_flush_events": self.handover_flush_events[:50],
        }


def _quantiles_dict(vals: list[float], *, include_abs: bool = False) -> dict[str, float | None]:
    if not vals:
        out: dict[str, float | None] = {
            "min": None,
            "p10": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "max": None,
            "mean": None,
        }
        if include_abs:
            out.update({"abs_p50": None, "abs_p90": None, "abs_p95": None, "abs_max": None})
        return out
    arr = np.asarray(vals, dtype=np.float64)
    out = {
        "min": round(float(arr.min()), 2),
        "p10": round(float(np.percentile(arr, 10)), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": round(float(arr.max()), 2),
        "mean": round(float(arr.mean()), 2),
    }
    if include_abs:
        a = np.abs(arr)
        out.update(
            {
                "abs_p50": round(float(np.percentile(a, 50)), 2),
                "abs_p90": round(float(np.percentile(a, 90)), 2),
                "abs_p95": round(float(np.percentile(a, 95)), 2),
                "abs_max": round(float(a.max()), 2),
            }
        )
    return out


def _analyze_replay_trace(
    trace_records: list[dict[str, Any]],
    v_samples: list[float],
    *,
    init_v_px_ms: float,
    final_v_px_ms: float,
    worker_sim: _OfflineTouchWorkerSim | None = None,
    upgrade_hold_records: list[tuple[int, int, float]] | None = None,
) -> dict[str, Any]:
    """根据离线回放采集的事件流计算完整量化诊断指标与异常列表。"""
    event_counts: dict[str, int] = {k: 0 for k in CANONICAL_EVENT_KINDS}
    by_lane = [0] * NUM_LANES
    by_lane_triggers = [0] * NUM_LANES
    resched_deltas: list[float] = []
    large_resched_anomalies: list[dict[str, Any]] = []

    # 跟踪触发时间线（含 reschedule 原地更新后的最终 sched_t）与长条生命周期
    trigger_timeline: list[dict[str, Any]] = []
    last_trigger_idx_by_lane: dict[int, int] = {}
    last_tap_by_lane: dict[int, dict[str, Any]] = {}
    active_holds: dict[int, dict[str, Any]] = {}
    short_holds_details: list[dict[str, Any]] = []
    total_hold_releases = 0
    hold_raw_durs: list[float] = []
    hold_sched_durs: list[float] = []
    short_hold_raw_count = 0
    short_hold_sched_count = 0

    # 按 frame_idx 建立 upgrade_hold 查找表（同帧由 _step_crop 触发）
    upgrades_by_frame: dict[int, list[tuple[int, float]]] = {}
    for u_frame, u_lane, u_sched_t in (upgrade_hold_records or []):
        upgrades_by_frame.setdefault(int(u_frame), []).append((int(u_lane), float(u_sched_t)))
    applied_upgrade_frames: set[int] = set()

    def _apply_upgrades_up_to(frame_idx: int) -> None:
        for uf in sorted(k for k in upgrades_by_frame if k <= frame_idx and k not in applied_upgrade_frames):
            applied_upgrade_frames.add(uf)
            for u_lane, u_sched_t in upgrades_by_frame[uf]:
                if u_lane not in active_holds:
                    prev_tap = last_tap_by_lane.get(u_lane)
                    if prev_tap is not None:
                        active_holds[u_lane] = {
                            "start_t": float(prev_tap["t"]),
                            "down_sched_t": float(prev_tap["sched_t"]),
                            "start_frame": int(prev_tap["frame_idx"]),
                            "source": "upgrade_hold",
                        }
                    else:
                        active_holds[u_lane] = {
                            "start_t": u_sched_t,
                            "down_sched_t": u_sched_t,
                            "start_frame": uf,
                            "source": "upgrade_hold",
                        }

    bar_row0_count = 0
    total_triggers = 0

    for rec in trace_records:
        frame_idx = int(rec.get("frame_idx", 0))
        _apply_upgrades_up_to(frame_idx)

        k = _normalize_event_kind(str(rec.get("kind", "")))
        event_counts[k] = event_counts.get(k, 0) + 1
        ln = int(rec.get("lane", -1))
        t_ev = float(rec.get("t", 0.0))
        delay_s = float(rec.get("delay_s", 0.0))
        sched_t = t_ev + delay_s

        if 0 <= ln < NUM_LANES:
            by_lane[ln] += 1

        if k in TRIGGER_EVENT_KINDS:
            total_triggers += 1
            if 0 <= ln < NUM_LANES:
                by_lane_triggers[ln] += 1
            br = int(rec.get("bar_row", -1))
            if br == 0:
                bar_row0_count += 1
            entry = {
                "lane": ln,
                "kind": k,
                "t": round(t_ev, 5),
                "sched_t": round(sched_t, 5),
                "delay_ms": round(delay_s * 1000.0, 2),
                "frame_idx": frame_idx,
                "bar_row": br,
            }
            idx_in_tl = len(trigger_timeline)
            trigger_timeline.append(entry)
            if 0 <= ln < NUM_LANES:
                last_trigger_idx_by_lane[ln] = idx_in_tl
                if k == "tap":
                    last_tap_by_lane[ln] = entry
                elif k == "hold_start":
                    active_holds[ln] = {
                        "start_t": t_ev,
                        "down_sched_t": sched_t,
                        "start_frame": frame_idx,
                        "source": "hold_start",
                    }
        elif k == "reschedule":
            delta_ms = float(rec.get("delta_ms", 0.0))
            resched_deltas.append(delta_ms)
            if 0 <= ln < NUM_LANES and ln in last_trigger_idx_by_lane:
                tl_item = trigger_timeline[last_trigger_idx_by_lane[ln]]
                tl_item["sched_t"] = round(sched_t, 5)
            if ln in active_holds:
                active_holds[ln]["down_sched_t"] = sched_t
            if abs(delta_ms) >= 12.0:
                large_resched_anomalies.append(
                    {
                        "type": "large_reschedule",
                        "lane": ln,
                        "frame_idx": frame_idx,
                        "t": round(t_ev, 5),
                        "delta_ms": round(delta_ms, 2),
                        "detail": f"reschedule delta={delta_ms:+.1f}ms",
                    }
                )
        elif k == "slide_move":
            from_ln = int(rec.get("from_lane", -1))
            if 0 <= from_ln < NUM_LANES and from_ln in active_holds and 0 <= ln < NUM_LANES:
                active_holds[ln] = active_holds.pop(from_ln)
        elif k in ("hold_end", "hold_flick"):
            total_hold_releases += 1
            hinfo = active_holds.pop(ln, None)
            if hinfo is not None:
                raw_dur_ms = (t_ev - float(hinfo["start_t"])) * 1000.0
                sched_dur_ms = (sched_t - float(hinfo["down_sched_t"])) * 1000.0
                hold_raw_durs.append(raw_dur_ms)
                hold_sched_durs.append(sched_dur_ms)
                is_raw_short = raw_dur_ms < 55.0 - 1e-3
                is_sched_short = sched_dur_ms < 55.0 - 1e-3
                if is_raw_short:
                    short_hold_raw_count += 1
                if is_sched_short:
                    short_hold_sched_count += 1
                if is_raw_short or is_sched_short:
                    short_holds_details.append(
                        {
                            "type": "short_hold_55ms",
                            "lane": ln,
                            "frame_idx": frame_idx,
                            "start_frame": int(hinfo["start_frame"]),
                            "t": round(t_ev, 5),
                            "start_t": round(float(hinfo["start_t"]), 5),
                            "raw_dur_ms": round(raw_dur_ms, 2),
                            "sched_dur_ms": round(sched_dur_ms, 2),
                            "kind": k,
                            "source": str(hinfo.get("source", "hold_start")),
                            "detail": f"{k} raw={raw_dur_ms:.1f}ms sched={sched_dur_ms:.1f}ms",
                        }
                    )

    # 扫描同轨短间隔冲突（< 60ms，按最终生效的 sched_t 判断）与高密连发（< 115ms）
    last_hit_by_lane: dict[int, dict[str, Any]] = {}
    conflict_details: list[dict[str, Any]] = []
    fast_retaps_115 = 0
    for item in trigger_timeline:
        ln = int(item["lane"])
        if not (0 <= ln < NUM_LANES):
            continue
        prev = last_hit_by_lane.get(ln)
        if prev is not None:
            sched_gap_ms = (float(item["sched_t"]) - float(prev["sched_t"])) * 1000.0
            raw_gap_ms = (float(item["t"]) - float(prev["t"])) * 1000.0
            if raw_gap_ms < 115.0:
                fast_retaps_115 += 1
            if sched_gap_ms < 60.0 or raw_gap_ms < 60.0:
                conflict_details.append(
                    {
                        "type": "conflict_60ms",
                        "lane": ln,
                        "frame_idx": int(item["frame_idx"]),
                        "prev_frame_idx": int(prev["frame_idx"]),
                        "t": float(item["t"]),
                        "prev_t": float(prev["t"]),
                        "sched_t": float(item["sched_t"]),
                        "prev_sched_t": float(prev["sched_t"]),
                        "gap_ms": round(sched_gap_ms, 2),
                        "raw_gap_ms": round(raw_gap_ms, 2),
                        "kind": str(item["kind"]),
                        "prev_kind": str(prev["kind"]),
                        "detail": (
                            f"{prev['kind']}->{item['kind']} "
                            f"sched_gap={sched_gap_ms:.1f}ms raw_gap={raw_gap_ms:.1f}ms"
                        ),
                    }
                )
        last_hit_by_lane[ln] = item

    bar_row0_rate = (bar_row0_count / total_triggers) if total_triggers > 0 else 0.0
    v_arr = np.asarray(v_samples, dtype=np.float64) if v_samples else np.asarray([], dtype=np.float64)
    velocity_info = {
        "init": round(float(init_v_px_ms), 5),
        "final": round(float(final_v_px_ms), 5),
        "count": int(v_arr.size),
        "min": round(float(v_arr.min()), 5) if v_arr.size else None,
        "p50": round(float(np.percentile(v_arr, 50)), 5) if v_arr.size else None,
        "max": round(float(v_arr.max()), 5) if v_arr.size else None,
    }

    all_anomalies = sorted(
        conflict_details + short_holds_details + large_resched_anomalies,
        key=lambda x: (int(x.get("frame_idx", 0)), str(x.get("type", ""))),
    )

    return {
        "event_counts": event_counts,
        "total_triggers": total_triggers,
        "total_events": len(trace_records),
        "by_lane": by_lane,
        "by_lane_triggers": by_lane_triggers,
        "bar_row0": {
            "count": bar_row0_count,
            "total_triggers": total_triggers,
            "rate": round(bar_row0_rate, 6),
            "rate_pct": round(bar_row0_rate * 100.0, 2),
        },
        "reschedule": {
            "count": len(resched_deltas),
            "large_ge12ms_count": len(large_resched_anomalies),
            "delta_ms": _quantiles_dict(resched_deltas, include_abs=True),
        },
        "conflicts": {
            "same_lane_lt60ms": len(conflict_details),
            "fast_retaps_lt115ms": fast_retaps_115,
            "details": conflict_details,
        },
        "short_holds": {
            "lt55ms_count": len(short_holds_details),
            "raw_lt55ms_count": short_hold_raw_count,
            "sched_lt55ms_count": short_hold_sched_count,
            "total_releases": total_hold_releases,
            "min_raw_dur_ms": round(min(hold_raw_durs), 2) if hold_raw_durs else None,
            "min_sched_dur_ms": round(min(hold_sched_durs), 2) if hold_sched_durs else None,
            "details": short_holds_details,
        },
        "velocity_px_ms": velocity_info,
        "worker_sim": worker_sim.summary() if worker_sim is not None else {
            "forced_early_up_gt3ms": 0,
            "forced_early_up_max_ms": 0.0,
            "handover_flush_count": 0,
            "retrigger_count": 0,
            "reschedule_applied": 0,
            "reschedule_rejected": 0,
            "upgrade_hold_count": 0,
            "executed_downs": 0,
            "executed_ups": 0,
            "forced_early_up_events": [],
            "handover_flush_events": [],
        },
        "anomalies_list": all_anomalies,
        "trigger_timeline": trigger_timeline,
    }


def _render_anomaly_collage(
    song_name: str,
    anomaly: dict[str, Any],
    frame_slots: list[tuple[int, np.ndarray | None, float | None, list[str]]],
    *,
    head_bounds_sub: list[tuple[int, int]],
    trig_row_sub: int,
) -> np.ndarray:
    """将异常前后帧拼图并标注轨道、触发线、目标轨高亮框与事件文本。"""
    sample_frame = next((fr for _idx, fr, _t, _evs in frame_slots if fr is not None), None)
    if sample_frame is None:
        return np.zeros((160, 640, 3), dtype=np.uint8)

    sh, sw = sample_frame.shape[:2]
    scale = 2 if sw <= 640 else 1
    dw, dh = sw * scale, sh * scale
    header_h = 46
    slot_label_h = 24
    pad_x = 8
    canvas_w = dw + pad_x * 2
    canvas_h = header_h + len(frame_slots) * (slot_label_h + dh + 6) + 8
    canvas = np.full((canvas_h, canvas_w, 3), (24, 24, 28), dtype=np.uint8)

    atype = str(anomaly.get("type", "anomaly"))
    lane = int(anomaly.get("lane", -1))
    f0 = int(anomaly.get("frame_idx", 0))
    t0 = float(anomaly.get("t", 0.0))
    detail = str(anomaly.get("detail", ""))

    color_map = {
        "conflict_60ms": (60, 70, 255),      # BGR 红
        "short_hold_55ms": (0, 175, 255),    # BGR 橙
        "large_reschedule": (0, 235, 235),   # BGR 黄
    }
    hi_color = color_map.get(atype, (255, 220, 80))

    cv2.rectangle(canvas, (0, 0), (canvas_w - 1, header_h - 1), (36, 36, 44), -1)
    title_1 = f"[{atype.upper()}] {song_name} | L{lane} | f={f0} | t={t0:.3f}s"
    cv2.putText(canvas, title_1, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, hi_color, 1, cv2.LINE_AA)
    cv2.putText(canvas, detail[:110], (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (230, 230, 235), 1, cv2.LINE_AA)

    y_cursor = header_h + 4
    trig_y = max(0, min(dh - 1, int(round(trig_row_sub * scale))))
    for f_idx, fr, t_val, ev_tags in frame_slots:
        rel_f = f_idx - f0
        is_center = rel_f == 0
        if t_val is None:
            dt_str = "n/a"
        else:
            dt_ms = (t_val - t0) * 1000.0
            dt_str = "+0.0ms" if (is_center or abs(dt_ms) < 0.05) else f"{dt_ms:+.1f}ms"
        ev_str = " ".join(ev_tags[:5])
        lbl = f"f{rel_f:+d} (#{f_idx}, dt={dt_str})" + (f" | {ev_str}" if ev_str else "")
        lbl_bg = (52, 42, 42) if is_center else (32, 32, 38)
        cv2.rectangle(canvas, (pad_x, y_cursor), (pad_x + dw - 1, y_cursor + slot_label_h - 1), lbl_bg, -1)
        cv2.putText(
            canvas,
            lbl[:120],
            (pad_x + 6, y_cursor + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            hi_color if is_center else (210, 210, 215),
            1,
            cv2.LINE_AA,
        )
        y_img = y_cursor + slot_label_h
        if fr is not None:
            vis = cv2.resize(fr, (dw, dh), interpolation=cv2.INTER_NEAREST)
        else:
            vis = np.zeros((dh, dw, 3), dtype=np.uint8)

        # 绘制触发线与 6 轨分界、目标轨高亮框
        cv2.line(vis, (0, trig_y), (dw - 1, trig_y), (220, 0, 220), 1)
        for ln_i, (hx0, hx1) in enumerate(head_bounds_sub[:NUM_LANES]):
            x0 = max(0, min(dw - 1, int(hx0 * scale)))
            x1 = max(0, min(dw - 1, int(hx1 * scale)))
            is_target = ln_i == lane
            col = hi_color if is_target else (90, 170, 90)
            thick = 2 if is_target else 1
            cv2.rectangle(vis, (x0, 0), (x1, dh - 1), col, thick)
            cv2.putText(vis, f"L{ln_i}", (x0 + 3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

        canvas[y_img : y_img + dh, pad_x : pad_x + dw] = vis
        if is_center:
            cv2.rectangle(canvas, (pad_x - 1, y_img - 1), (pad_x + dw, y_img + dh), hi_color, 2)
        y_cursor = y_img + dh + 6

    return canvas


def dump_anomaly_collages(
    avi_path: Path,
    timestamps: np.ndarray,
    song_name: str,
    anomalies: list[dict[str, Any]],
    events_by_frame: dict[int, list[str]],
    *,
    out_dir: Path,
    head_bounds_sub: list[tuple[int, int]],
    trig_row_sub: int,
    max_anomalies: int = 60,
    window: int = 2,
) -> list[str]:
    """单遍顺序扫描 `.avi` 提取异常前后帧，输出标注拼图与索引 JSON。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = anomalies[: max(0, int(max_anomalies))]
    if not selected or not avi_path.exists():
        _save_json_atomic(out_dir / "anomalies_index.json", {"song": song_name, "total": len(anomalies), "dumped": []})
        return []

    total_frames = int(len(timestamps))
    needed_frames: set[int] = set()
    for an in selected:
        f0 = int(an.get("frame_idx", 0))
        for df in range(-window, window + 1):
            fi = f0 + df
            if 0 <= fi < total_frames:
                needed_frames.add(fi)

    frame_cache: dict[int, np.ndarray] = {}
    max_needed = max(needed_frames) if needed_frames else -1
    cap = cv2.VideoCapture(str(avi_path))
    idx = 0
    while idx <= max_needed:
        ok, fr = cap.read()
        if not ok:
            break
        if idx in needed_frames:
            frame_cache[idx] = fr.copy()
        idx += 1
    cap.release()

    dumped_files: list[str] = []
    index_entries: list[dict[str, Any]] = []
    for seq_i, an in enumerate(selected, start=1):
        f0 = int(an.get("frame_idx", 0))
        slots: list[tuple[int, np.ndarray | None, float | None, list[str]]] = []
        for df in range(-window, window + 1):
            fi = f0 + df
            fr = frame_cache.get(fi)
            tv = float(timestamps[fi]) if 0 <= fi < total_frames else None
            slots.append((fi, fr, tv, events_by_frame.get(fi, [])))
        collage = _render_anomaly_collage(
            song_name,
            an,
            slots,
            head_bounds_sub=head_bounds_sub,
            trig_row_sub=trig_row_sub,
        )
        fname = f"{seq_i:03d}_{an.get('type', 'anom')}_L{an.get('lane', -1)}_f{f0}.png"
        out_png = out_dir / fname
        _save_png(out_png, collage)
        dumped_files.append(fname)
        entry = dict(an)
        entry["image"] = fname
        index_entries.append(entry)

    _save_json_atomic(
        out_dir / "anomalies_index.json",
        {"song": song_name, "total": len(anomalies), "dumped_count": len(index_entries), "dumped": index_entries},
    )
    return dumped_files


def run_offline_replay(
    cfg: Config,
    meta_path: Path,
    *,
    video_path: str = "",
    speed: float | None = None,
    offset_ms: float | None = None,
    lead_ms: float | None = None,
    diff_th: float | None = None,
    dump_anomalies_dir: Path | None = None,
    max_anomalies: int = 60,
) -> dict[str, Any]:
    """对单份 `.npz` (+ `.avi`) 录像执行完整离线回放、`_TouchWorker` 仿真与量化指标汇总。"""
    meta_path = Path(meta_path)
    cfg_run = copy.deepcopy(cfg)
    data = np.load(meta_path, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    timestamps = np.asarray(data["timestamps"], dtype=np.float64)
    rec_events = json.loads(str(data["events_json"]))

    w = int(meta["width"])
    h = int(meta["height"])
    eff_speed = float(speed) if speed is not None else float(meta["note_speed"])
    eff_offset = float(offset_ms) if offset_ms is not None else float(meta["offset_ms"])
    if lead_ms is not None:
        cfg_run.play.vision.lead_ms = float(lead_ms)
    if diff_th is not None:
        cfg_run.play.vision.diff_threshold = float(diff_th)

    dts_ms = (np.diff(timestamps) * 1000.0).tolist() if timestamps.size >= 2 else []
    duration_s = float(timestamps[-1] - timestamps[0]) if timestamps.size >= 2 else 0.0
    real_fps = (float(timestamps.size) / duration_s) if duration_s > 1e-6 else 0.0
    dt_arr = np.asarray(dts_ms, dtype=np.float64) if dts_ms else np.asarray([], dtype=np.float64)
    frame_dt_summary = {
        "avg": round(float(dt_arr.mean()), 2) if dt_arr.size else 0.0,
        "p50": round(float(np.percentile(dt_arr, 50)), 2) if dt_arr.size else 0.0,
        "p95": round(float(np.percentile(dt_arr, 95)), 2) if dt_arr.size else 0.0,
        "p99": round(float(np.percentile(dt_arr, 99)), 2) if dt_arr.size else 0.0,
    }

    avi_path = Path(video_path) if video_path else Path(meta.get("video", ""))
    if not avi_path.exists():
        avi_path = meta_path.with_suffix(".avi")
    if not avi_path.exists() and meta.get("video"):
        cand_rel = ROOT / str(meta["video"])
        if cand_rel.exists():
            avi_path = cand_rel

    if not avi_path.exists():
        # 无配套视频时退化为对录制事件做诊断统计
        trace_records = [dict(ev, frame_idx=0, bar_row=-1) for ev in rec_events]
        v_samples = [float(ev["v_px_ms"]) for ev in rec_events if "v_px_ms" in ev]
        diag = _analyze_replay_trace(
            trace_records,
            v_samples,
            init_v_px_ms=float(meta.get("init_v_px_ms", 0.0)),
            final_v_px_ms=float(meta.get("est_v_px_ms_final", 0.0)),
        )
        anomalies_list = diag.pop("anomalies_list")
        return {
            "schema_version": 1,
            "name": meta_path.stem,
            "meta_path": str(meta_path),
            "video_path": "",
            "has_video": False,
            "params": {
                "width": w,
                "height": h,
                "native_speed": float(meta["note_speed"]),
                "speed": eff_speed,
                "offset_ms": eff_offset,
                "lead_ms": float(cfg_run.play.vision.lead_ms),
                "diff_threshold": float(cfg_run.play.vision.diff_threshold),
            },
            "recording": {
                "frames": int(timestamps.size),
                "duration_s": round(duration_s, 3),
                "fps": round(real_fps, 2),
                "frame_dt_ms": frame_dt_summary,
                "recorded_events": len(rec_events),
            },
            "replay_frames": 0,
            **diag,
            "anomalies": {
                "total": len(anomalies_list),
                "by_type": {
                    "conflict_60ms": diag["conflicts"]["same_lane_lt60ms"],
                    "short_hold_55ms": diag["short_holds"]["lt55ms_count"],
                    "large_reschedule": diag["reschedule"]["large_ge12ms_count"],
                },
                "dumped_dir": "",
                "dumped_files": [],
            },
        }

    geo = Geometry(w, h, cfg_run.geometry)
    kb_backend = _ReplayKbBackend()
    trace_records: list[dict[str, Any]] = []
    v_samples: list[float] = []
    events_by_frame: dict[int, list[str]] = {}
    upgrade_hold_records: list[tuple[int, int, float]] = []
    cur_frame_idx = [0]

    def _on_upgrade_hold(lane: int, _finger: int, sched_rel_t: float) -> None:
        upgrade_hold_records.append((cur_frame_idx[0], int(lane), float(sched_rel_t)))

    sim_worker = _OfflineTouchWorkerSim(
        kb_backend,
        cfg_run.play.touch,
        clock_base=_SIM_CLOCK_BASE,
        on_upgrade_hold=_on_upgrade_hold,
    )

    def _on_replay(sub: np.ndarray, t: float, metrics: list[_LaneAnalysis], evs: list[dict[str, Any]]) -> None:
        fi = cur_frame_idx[0]
        for ev in evs:
            rec = dict(ev)
            rec["frame_idx"] = fi
            ln = int(ev.get("lane", -1))
            if 0 <= ln < len(metrics):
                m = metrics[ln]
                rec["bar_row"] = int(m.bar_row)
                rec["unclipped"] = bool(m.unclipped)
                rec["bot_unclipped"] = bool(m.bot_unclipped)
            trace_records.append(rec)
            if "v_px_ms" in ev:
                v_samples.append(float(ev["v_px_ms"]))
            nk = _normalize_event_kind(str(ev.get("kind", "")))
            tag = f"L{ln}:{nk}"
            if nk == "reschedule":
                tag += f"({float(ev.get('delta_ms', 0.0)):+.1f}ms)"
            events_by_frame.setdefault(fi, []).append(tag)

    player = VisionPlayer(
        geo,
        cfg_run.play.vision,
        cfg_run.play.touch,
        backend=kb_backend,  # type: ignore[arg-type]
        record_only=False,
        offset_ms=eff_offset,
        note_speed=eff_speed,
        trace_hook=_on_replay,
    )

    cap = cv2.VideoCapture(str(avi_path))
    stats = VisionStats()
    full_buf = np.zeros((player._roi_h, w, 3), dtype=np.uint8)
    orig_now = _vision_mod.now
    cur_sim_now = [_SIM_CLOCK_BASE]
    _vision_mod.now = lambda: cur_sim_now[0]
    try:
        idx = 0
        while idx < len(timestamps):
            ok, sub = cap.read()
            if not ok:
                break
            t_frame = float(timestamps[idx])
            cur_frame_idx[0] = idx
            cur_sim_now[0] = _SIM_CLOCK_BASE + t_frame
            sim_worker.advance_to(cur_sim_now[0])
            up = cv2.resize(sub, (player._xw, player._roi_h), interpolation=cv2.INTER_NEAREST)
            full_buf[:, player._x0 : player._x1] = up
            player._step_crop(full_buf, t_frame, stats, record_only=False, worker=sim_worker)  # type: ignore[arg-type]
            idx += 1
        sim_worker.drain_all()
    finally:
        _vision_mod.now = orig_now
        cap.release()

    diag = _analyze_replay_trace(
        trace_records,
        v_samples,
        init_v_px_ms=player._init_v_px_ms,
        final_v_px_ms=player._est_v_px_ms,
        worker_sim=sim_worker,
        upgrade_hold_records=upgrade_hold_records,
    )
    anomalies_list = diag.pop("anomalies_list")

    dumped_files: list[str] = []
    if dump_anomalies_dir is not None:
        dumped_files = dump_anomaly_collages(
            avi_path,
            timestamps,
            meta_path.stem,
            anomalies_list,
            events_by_frame,
            out_dir=Path(dump_anomalies_dir),
            head_bounds_sub=player._head_bounds_sub,
            trig_row_sub=int(round(player._trig_idx() * player._sub_h / max(1, player._roi_h))),
            max_anomalies=max_anomalies,
        )

    return {
        "schema_version": 1,
        "name": meta_path.stem,
        "meta_path": str(meta_path),
        "video_path": str(avi_path),
        "has_video": True,
        "params": {
            "width": w,
            "height": h,
            "native_speed": float(meta["note_speed"]),
            "speed": eff_speed,
            "offset_ms": eff_offset,
            "lead_ms": float(cfg_run.play.vision.lead_ms),
            "diff_threshold": float(cfg_run.play.vision.diff_threshold),
        },
        "recording": {
            "frames": int(timestamps.size),
            "duration_s": round(duration_s, 3),
            "fps": round(real_fps, 2),
            "frame_dt_ms": frame_dt_summary,
            "recorded_events": len(rec_events),
        },
        "replay_frames": stats.frames,
        **diag,
        "anomalies": {
            "total": len(anomalies_list),
            "by_type": {
                "conflict_60ms": diag["conflicts"]["same_lane_lt60ms"],
                "short_hold_55ms": diag["short_holds"]["lt55ms_count"],
                "large_reschedule": diag["reschedule"]["large_ge12ms_count"],
            },
            "dumped_dir": str(dump_anomalies_dir) if dump_anomalies_dir is not None else "",
            "dumped_files": dumped_files,
        },
    }


def _format_replay_report(report: dict[str, Any]) -> str:
    p = report["params"]
    rec = report["recording"]
    ec = report["event_counts"]
    br = report["bar_row0"]
    rs = report["reschedule"]
    rs_q = rs["delta_ms"]
    cf = report["conflicts"]
    sh = report["short_holds"]
    vel = report["velocity_px_ms"]
    ws = report["worker_sim"]
    an = report["anomalies"]

    if vel["count"] > 0:
        v_str = f"min={vel['min']:.4f} p50={vel['p50']:.4f} max={vel['max']:.4f}"
    else:
        v_str = "无样本"

    if rs["count"] > 0:
        rs_str = (
            f"n={rs['count']} (|d|>=12ms:{rs['large_ge12ms_count']}) "
            f"delta[min={rs_q['min']:+.1f} p50={rs_q['p50']:+.1f} p95={rs_q['p95']:+.1f} max={rs_q['max']:+.1f}ms, "
            f"|p95|={rs_q['abs_p95']:.1f}ms]"
        )
    else:
        rs_str = "n=0"

    lines = [
        f"[样本信息] {report['meta_path']} ({p['width']}x{p['height']}, native_speed={p['native_speed']}, "
        f"frames={rec['frames']}, fps={rec['fps']:.1f}, dur={rec['duration_s']:.1f}s, rec_events={rec['recorded_events']})",
        f"[离线回放] speed={p['speed']:.1f} offset={p['offset_ms']:+.1f}ms lead={p['lead_ms']:.1f}ms "
        f"frames={report['replay_frames']} triggers={report['total_triggers']}",
        f"  事件分类: tap={ec.get('tap', 0)} flick={ec.get('flick', 0)} hold_start={ec.get('hold_start', 0)} "
        f"slide_move={ec.get('slide_move', 0)} hold_end={ec.get('hold_end', 0)} "
        f"hold_flick={ec.get('hold_flick', 0)} reschedule={ec.get('reschedule', 0)}",
        f"  分轨触发: {report['by_lane_triggers']} | 分轨总事件: {report['by_lane']}",
        f"  bar_row==0 截断率: {br['count']}/{br['total_triggers']} ({br['rate_pct']:.2f}%)",
        f"  改期统计: {rs_str}",
        f"  异常指标: 同轨<60ms冲突={cf['same_lane_lt60ms']} (高密<115ms={cf['fast_retaps_lt115ms']}) | "
        f"极短长条<55ms={sh['lt55ms_count']}/{sh['total_releases']} "
        f"(raw={sh['raw_lt55ms_count']}, sched={sh['sched_lt55ms_count']})",
        f"  在线测速(px/ms): {v_str} (init={vel['init']:.4f}, final={vel['final']:.4f})",
        f"  _TouchWorker 仿真: 强拉早抬>3ms={ws['forced_early_up_gt3ms']} (max={ws['forced_early_up_max_ms']:.1f}ms) | "
        f"交棒冲刷={ws['handover_flush_count']} | 重触发={ws['retrigger_count']} | "
        f"改期生效/拒={ws['reschedule_applied']}/{ws['reschedule_rejected']} | "
        f"按键Down/Up={ws['executed_downs']}/{ws['executed_ups']}",
    ]
    if an.get("dumped_dir"):
        lines.append(
            f"  异常拼图: 已导出 {len(an.get('dumped_files', []))}/{an['total']} 张 -> {an['dumped_dir']}"
        )
    return "\n".join(lines)


def cmd_replay(cfg: Config, args: argparse.Namespace) -> int:
    dump_dir = Path(args.dump_anomalies) if getattr(args, "dump_anomalies", "") else None
    report = run_offline_replay(
        cfg,
        Path(args.meta),
        video_path=str(getattr(args, "video", "") or ""),
        speed=args.speed,
        offset_ms=args.offset,
        lead_ms=args.lead_ms,
        diff_th=args.diff_th,
        dump_anomalies_dir=dump_dir,
        max_anomalies=int(getattr(args, "max_anomalies", 60)),
    )
    print(_format_replay_report(report))
    if getattr(args, "report_json", ""):
        out_json = Path(args.report_json)
        _save_json_atomic(out_json, report)
        print(f"[报告已导出] {out_json}")
    return 0


def load_baseline_map(baseline_path: Path) -> dict[str, dict[str, Any]]:
    """从单份 suite/replay JSON 或目录加载基线报告映射（name -> case_report）。"""
    p = Path(baseline_path)
    out: dict[str, dict[str, Any]] = {}
    if not p.exists():
        raise FileNotFoundError(f"基线路径不存在: {p}")

    def _ingest_json(jpath: Path) -> None:
        raw = json.loads(jpath.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("cases"), list):
            for case in raw["cases"]:
                if isinstance(case, dict) and case.get("name"):
                    out[str(case["name"])] = case
        elif isinstance(raw, dict) and "event_counts" in raw:
            key = str(raw.get("name") or jpath.stem)
            out[key] = raw

    if p.is_dir():
        for jf in sorted(p.glob("*.json")):
            if jf.name == "anomalies_index.json":
                continue
            try:
                _ingest_json(jf)
            except Exception:
                logger.warning("跳过无法解析的基线 JSON: %s", jf)
    else:
        _ingest_json(p)
    return out


def match_trigger_timelines(
    cur_timeline: list[dict[str, Any]],
    base_timeline: list[dict[str, Any]],
    *,
    shift_threshold_ms: float = 10.0,
    match_window_ms: float = 80.0,
) -> dict[str, Any]:
    """按轨道做最近邻 1-to-1 触发事件匹配，统计与基线偏移 > shift_threshold_ms 的事件数。"""
    window_s = max(0.001, float(match_window_ms) / 1000.0)
    cur_by_lane: dict[int, list[float]] = {ln: [] for ln in range(NUM_LANES)}
    base_by_lane: dict[int, list[float]] = {ln: [] for ln in range(NUM_LANES)}

    for ev in cur_timeline:
        ln = int(ev.get("lane", -1))
        if 0 <= ln < NUM_LANES:
            cur_by_lane[ln].append(float(ev.get("sched_t", ev.get("t", 0.0))))
    for ev in base_timeline:
        ln = int(ev.get("lane", -1))
        if 0 <= ln < NUM_LANES:
            base_by_lane[ln].append(float(ev.get("sched_t", ev.get("t", 0.0))))

    signed_shifts_ms: list[float] = []
    matched = 0
    added = 0
    removed = 0

    for ln in range(NUM_LANES):
        c_ts = sorted(cur_by_lane[ln])
        b_ts = sorted(base_by_lane[ln])
        pairs: list[tuple[float, int, int, float]] = []
        j_start = 0
        for i, ct in enumerate(c_ts):
            while j_start < len(b_ts) and b_ts[j_start] < ct - window_s:
                j_start += 1
            j = j_start
            while j < len(b_ts) and b_ts[j] <= ct + window_s:
                diff = ct - b_ts[j]
                pairs.append((abs(diff), i, j, diff))
                j += 1
        pairs.sort(key=lambda x: x[0])
        used_c: set[int] = set()
        used_b: set[int] = set()
        for _ad, i, j, diff in pairs:
            if i in used_c or j in used_b:
                continue
            used_c.add(i)
            used_b.add(j)
            matched += 1
            signed_shifts_ms.append(diff * 1000.0)
        added += len(c_ts) - len(used_c)
        removed += len(b_ts) - len(used_b)

    abs_shifts = [abs(x) for x in signed_shifts_ms]
    shifted_gt = sum(1 for x in abs_shifts if x > float(shift_threshold_ms))
    return {
        "threshold_ms": float(shift_threshold_ms),
        "match_window_ms": float(match_window_ms),
        "matched": matched,
        "added": added,
        "removed": removed,
        "shifted_gt_threshold": shifted_gt,
        "max_abs_shift_ms": round(max(abs_shifts), 2) if abs_shifts else 0.0,
        "p95_abs_shift_ms": round(float(np.percentile(abs_shifts, 95)), 2) if abs_shifts else 0.0,
        "mean_shift_ms": round(float(np.mean(signed_shifts_ms)), 2) if signed_shifts_ms else 0.0,
    }


def compare_case_to_baseline(
    cur_report: dict[str, Any],
    base_report: dict[str, Any],
    *,
    shift_threshold_ms: float = 10.0,
) -> dict[str, Any]:
    """计算单曲当前报告与基线报告的量化差异。"""
    cur_trig = int(cur_report.get("total_triggers", 0))
    base_trig = int(base_report.get("total_triggers", 0))
    cur_conf = int(cur_report.get("conflicts", {}).get("same_lane_lt60ms", 0))
    base_conf = int(base_report.get("conflicts", {}).get("same_lane_lt60ms", 0))
    cur_sh = int(cur_report.get("short_holds", {}).get("lt55ms_count", 0))
    base_sh = int(base_report.get("short_holds", {}).get("lt55ms_count", 0))
    cur_br = float(cur_report.get("bar_row0", {}).get("rate_pct", 0.0))
    base_br = float(base_report.get("bar_row0", {}).get("rate_pct", 0.0))
    cur_rs = int(cur_report.get("reschedule", {}).get("count", 0))
    base_rs = int(base_report.get("reschedule", {}).get("count", 0))
    cur_eu = int(cur_report.get("worker_sim", {}).get("forced_early_up_gt3ms", 0))
    base_eu = int(base_report.get("worker_sim", {}).get("forced_early_up_gt3ms", 0))
    cur_ho = int(cur_report.get("worker_sim", {}).get("handover_flush_count", 0))
    base_ho = int(base_report.get("worker_sim", {}).get("handover_flush_count", 0))

    cur_ec = cur_report.get("event_counts", {})
    base_ec = base_report.get("event_counts", {})
    ec_delta = {k: int(cur_ec.get(k, 0)) - int(base_ec.get(k, 0)) for k in CANONICAL_EVENT_KINDS}

    timing = match_trigger_timelines(
        cur_report.get("trigger_timeline", []),
        base_report.get("trigger_timeline", []),
        shift_threshold_ms=shift_threshold_ms,
    )
    return {
        "triggers_cur": cur_trig,
        "triggers_base": base_trig,
        "triggers_delta": cur_trig - base_trig,
        "event_counts_delta": ec_delta,
        "conflicts_cur": cur_conf,
        "conflicts_base": base_conf,
        "conflicts_delta": cur_conf - base_conf,
        "short_holds_cur": cur_sh,
        "short_holds_base": base_sh,
        "short_holds_delta": cur_sh - base_sh,
        "bar_row0_rate_pct_cur": round(cur_br, 2),
        "bar_row0_rate_pct_base": round(base_br, 2),
        "bar_row0_rate_pp_delta": round(cur_br - base_br, 2),
        "reschedule_cur": cur_rs,
        "reschedule_base": base_rs,
        "reschedule_delta": cur_rs - base_rs,
        "worker_early_up_cur": cur_eu,
        "worker_early_up_base": base_eu,
        "worker_early_up_delta": cur_eu - base_eu,
        "worker_handover_cur": cur_ho,
        "worker_handover_base": base_ho,
        "worker_handover_delta": cur_ho - base_ho,
        "timing": timing,
    }


def _fmt_signed_int(val: int) -> str:
    return f"{val:+d}" if val != 0 else "0"


def _fmt_signed_float(val: float, suffix: str = "") -> str:
    if abs(val) < 1e-9:
        return f"0.00{suffix}"
    return f"{val:+.2f}{suffix}"


def render_suite_markdown(suite_report: dict[str, Any]) -> str:
    """渲染批量回归的 Markdown 汇总表或与基线的差异对比表。"""
    cases: list[dict[str, Any]] = list(suite_report.get("cases", []))
    diffs: dict[str, dict[str, Any]] = dict(suite_report.get("baseline_diff", {}))
    has_baseline = bool(suite_report.get("baseline_path")) and bool(diffs)

    if not has_baseline:
        lines = [
            "| 录像 | FPS | 流速 | 触发总数 (T/F/H) | 滑/松/尾滑 | `bar_row==0` 截断率 | 改期 (次 / p50 / p95 / max) | 同轨<60ms冲突 | 极短长条<55ms | Worker 早抬>3ms / 交棒 | 在线测速 `v_px_ms` (min/p50/max) |",
            "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|",
        ]
        tot_t = tot_f = tot_h = tot_s = tot_he = tot_hf = tot_rs = 0
        tot_br0 = tot_trig = tot_cf = tot_sh = tot_eu = tot_ho = 0
        for c in cases:
            ec = c["event_counts"]
            rec = c["recording"]
            p = c["params"]
            br = c["bar_row0"]
            rs = c["reschedule"]
            rq = rs["delta_ms"]
            cf = c["conflicts"]["same_lane_lt60ms"]
            sh = c["short_holds"]["lt55ms_count"]
            ws = c["worker_sim"]
            vel = c["velocity_px_ms"]

            t_cnt, f_cnt, h_cnt = ec.get("tap", 0), ec.get("flick", 0), ec.get("hold_start", 0)
            s_cnt, he_cnt, hf_cnt = ec.get("slide_move", 0), ec.get("hold_end", 0), ec.get("hold_flick", 0)
            tot_t += t_cnt
            tot_f += f_cnt
            tot_h += h_cnt
            tot_s += s_cnt
            tot_he += he_cnt
            tot_hf += hf_cnt
            tot_rs += rs["count"]
            tot_br0 += br["count"]
            tot_trig += c["total_triggers"]
            tot_cf += cf
            tot_sh += sh
            tot_eu += ws["forced_early_up_gt3ms"]
            tot_ho += ws["handover_flush_count"]

            rs_cell = (
                f"{rs['count']} ({rq['p50']:+.1f}/{rq['p95']:+.1f}/{rq['max']:+.1f}ms)"
                if rs["count"] > 0
                else "0"
            )
            vel_cell = (
                f"{vel['min']:.3f}/{vel['p50']:.3f}/{vel['max']:.3f}"
                if vel["count"] > 0
                else "n/a"
            )
            lines.append(
                f"| `{c['name']}` | {rec['fps']:.1f} | {p['speed']:.1f} | "
                f"{c['total_triggers']} ({t_cnt}/{f_cnt}/{h_cnt}) | {s_cnt}/{he_cnt}/{hf_cnt} | "
                f"{br['rate_pct']:.2f}% ({br['count']}/{br['total_triggers']}) | {rs_cell} | "
                f"{cf} | {sh} | {ws['forced_early_up_gt3ms']} / {ws['handover_flush_count']} | {vel_cell} |"
            )
        tot_br_pct = (tot_br0 / tot_trig * 100.0) if tot_trig > 0 else 0.0
        lines.append(
            f"| **合计 ({len(cases)} 曲)** | - | - | **{tot_trig}** ({tot_t}/{tot_f}/{tot_h}) | "
            f"{tot_s}/{tot_he}/{tot_hf} | **{tot_br_pct:.2f}%** ({tot_br0}/{tot_trig}) | "
            f"**{tot_rs}** | **{tot_cf}** | **{tot_sh}** | **{tot_eu} / {tot_ho}** | - |"
        )
        return "\n".join(lines)

    thr = float(suite_report.get("shift_threshold_ms", 10.0))
    lines = [
        f"| 录像 | 触发数 (Δ) | 同轨<60ms冲突 (Δ) | 极短长条<55ms (Δ) | `bar_row==0` 截断率 (Δpp) | 改期数 (Δ) | Worker 早抬/交棒 (Δ) | 偏移>{thr:g}ms 事件数 (新增/缺/max) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    sum_trig = sum_trig_d = sum_cf = sum_cf_d = sum_sh = sum_sh_d = 0
    sum_rs = sum_rs_d = sum_eu = sum_eu_d = sum_ho = sum_ho_d = 0
    sum_shift = sum_add = sum_rem = 0
    max_shift_all = 0.0

    for c in cases:
        name = str(c["name"])
        d = diffs.get(name)
        if d is None:
            lines.append(
                f"| `{name}` | {c['total_triggers']} (NEW) | {c['conflicts']['same_lane_lt60ms']} | "
                f"{c['short_holds']['lt55ms_count']} | {c['bar_row0']['rate_pct']:.2f}% | "
                f"{c['reschedule']['count']} | {c['worker_sim']['forced_early_up_gt3ms']}/{c['worker_sim']['handover_flush_count']} | 无基线 |"
            )
            continue
        tm = d["timing"]
        sum_trig += d["triggers_cur"]
        sum_trig_d += d["triggers_delta"]
        sum_cf += d["conflicts_cur"]
        sum_cf_d += d["conflicts_delta"]
        sum_sh += d["short_holds_cur"]
        sum_sh_d += d["short_holds_delta"]
        sum_rs += d["reschedule_cur"]
        sum_rs_d += d["reschedule_delta"]
        sum_eu += d["worker_early_up_cur"]
        sum_eu_d += d["worker_early_up_delta"]
        sum_ho += d["worker_handover_cur"]
        sum_ho_d += d["worker_handover_delta"]
        sum_shift += tm["shifted_gt_threshold"]
        sum_add += tm["added"]
        sum_rem += tm["removed"]
        max_shift_all = max(max_shift_all, float(tm["max_abs_shift_ms"]))
        lines.append(
            f"| `{name}` | {d['triggers_cur']} ({_fmt_signed_int(d['triggers_delta'])}) | "
            f"{d['conflicts_cur']} ({_fmt_signed_int(d['conflicts_delta'])}) | "
            f"{d['short_holds_cur']} ({_fmt_signed_int(d['short_holds_delta'])}) | "
            f"{d['bar_row0_rate_pct_cur']:.2f}% ({_fmt_signed_float(d['bar_row0_rate_pp_delta'], 'pp')}) | "
            f"{d['reschedule_cur']} ({_fmt_signed_int(d['reschedule_delta'])}) | "
            f"{d['worker_early_up_cur']}/{d['worker_handover_cur']} "
            f"({_fmt_signed_int(d['worker_early_up_delta'])}/{_fmt_signed_int(d['worker_handover_delta'])}) | "
            f"**{tm['shifted_gt_threshold']}** (+{tm['added']}/-{tm['removed']}, max={tm['max_abs_shift_ms']:.1f}ms) |"
        )
    lines.append(
        f"| **合计 ({len(cases)} 曲)** | **{sum_trig}** ({_fmt_signed_int(sum_trig_d)}) | "
        f"**{sum_cf}** ({_fmt_signed_int(sum_cf_d)}) | **{sum_sh}** ({_fmt_signed_int(sum_sh_d)}) | - | "
        f"**{sum_rs}** ({_fmt_signed_int(sum_rs_d)}) | "
        f"**{sum_eu}/{sum_ho}** ({_fmt_signed_int(sum_eu_d)}/{_fmt_signed_int(sum_ho_d)}) | "
        f"**{sum_shift}** (+{sum_add}/-{sum_rem}, max={max_shift_all:.1f}ms) |"
    )
    return "\n".join(lines)


def _resolve_suite_inputs(inputs: list[str]) -> list[Path]:
    resolved: list[Path] = []
    seen: set[Path] = set()
    if not inputs:
        candidates = [ROOT / p for p in DEFAULT_SUITE_SAMPLES]
        for p in candidates:
            if p.exists():
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    resolved.append(p)
        return resolved

    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.glob("*.npz")):
                rp = child.resolve()
                if rp not in seen:
                    seen.add(rp)
                    resolved.append(child)
        elif p.exists():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                resolved.append(p)
        else:
            raise FileNotFoundError(f"未找到录像样本: {raw}")
    return resolved


def run_suite(
    cfg: Config,
    meta_paths: list[Path],
    *,
    baseline_path: Path | None = None,
    speed: float | None = None,
    offset_ms: float | None = None,
    lead_ms: float | None = None,
    diff_th: float | None = None,
    dump_anomalies_dir: Path | None = None,
    save_dir: Path | None = None,
    max_anomalies: int = 60,
    shift_threshold_ms: float = 10.0,
) -> dict[str, Any]:
    """批量运行多份录像回归评测，并可选与基线对比生成差异结构。"""
    baseline_map = load_baseline_map(baseline_path) if baseline_path is not None else {}
    cases: list[dict[str, Any]] = []
    baseline_diff: dict[str, dict[str, Any]] = {}

    for mp in meta_paths:
        per_dump = (Path(dump_anomalies_dir) / mp.stem) if dump_anomalies_dir is not None else None
        rep = run_offline_replay(
            cfg,
            mp,
            speed=speed,
            offset_ms=offset_ms,
            lead_ms=lead_ms,
            diff_th=diff_th,
            dump_anomalies_dir=per_dump,
            max_anomalies=max_anomalies,
        )
        cases.append(rep)
        if save_dir is not None:
            _save_json_atomic(Path(save_dir) / f"{mp.stem}.json", rep)
        if mp.stem in baseline_map:
            baseline_diff[mp.stem] = compare_case_to_baseline(
                rep, baseline_map[mp.stem], shift_threshold_ms=shift_threshold_ms
            )

    agg_events: dict[str, int] = {k: 0 for k in CANONICAL_EVENT_KINDS}
    total_triggers = 0
    total_bar_row0 = 0
    total_conflicts = 0
    total_short_holds = 0
    total_early_up = 0
    total_handover = 0
    for c in cases:
        for k in CANONICAL_EVENT_KINDS:
            agg_events[k] += int(c["event_counts"].get(k, 0))
        total_triggers += int(c["total_triggers"])
        total_bar_row0 += int(c["bar_row0"]["count"])
        total_conflicts += int(c["conflicts"]["same_lane_lt60ms"])
        total_short_holds += int(c["short_holds"]["lt55ms_count"])
        total_early_up += int(c["worker_sim"]["forced_early_up_gt3ms"])
        total_handover += int(c["worker_sim"]["handover_flush_count"])

    return {
        "schema_version": 1,
        "case_count": len(cases),
        "baseline_path": str(baseline_path) if baseline_path is not None else "",
        "shift_threshold_ms": float(shift_threshold_ms),
        "aggregate": {
            "event_counts": agg_events,
            "total_triggers": total_triggers,
            "bar_row0_count": total_bar_row0,
            "bar_row0_rate_pct": round((total_bar_row0 / total_triggers * 100.0) if total_triggers > 0 else 0.0, 2),
            "conflicts_lt60ms": total_conflicts,
            "short_holds_lt55ms": total_short_holds,
            "worker_forced_early_up_gt3ms": total_early_up,
            "worker_handover_flush_count": total_handover,
        },
        "cases": cases,
        "baseline_diff": baseline_diff,
    }


def cmd_suite(cfg: Config, args: argparse.Namespace) -> int:
    meta_paths = _resolve_suite_inputs(list(args.inputs or []))
    if not meta_paths:
        print("未找到任何可用的 .npz 录像样本。")
        return 1

    baseline_path = Path(args.baseline) if getattr(args, "baseline", "") else None
    dump_dir = Path(args.dump_anomalies) if getattr(args, "dump_anomalies", "") else None
    save_dir = Path(args.save_dir) if getattr(args, "save_dir", "") else None

    suite_report = run_suite(
        cfg,
        meta_paths,
        baseline_path=baseline_path,
        speed=args.speed,
        offset_ms=args.offset,
        lead_ms=args.lead_ms,
        diff_th=args.diff_th,
        dump_anomalies_dir=dump_dir,
        save_dir=save_dir,
        max_anomalies=int(args.max_anomalies),
        shift_threshold_ms=float(args.shift_threshold_ms),
    )

    md = render_suite_markdown(suite_report)
    print(md)
    if getattr(args, "report_json", ""):
        out_json = Path(args.report_json)
        _save_json_atomic(out_json, suite_report)
        print(f"\n[汇总报告已导出] {out_json}")
    if getattr(args, "markdown_out", ""):
        out_md = Path(args.markdown_out)
        _save_text_atomic(out_md, md + "\n")
        print(f"[Markdown 已导出] {out_md}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PC 端 120 FPS 自动打歌研究工具")
    parser.add_argument("-c", "--config", default="config.yaml", help="配置文件路径")
    parser.add_argument("-v", "--verbose", action="store_true", help="输出调试日志")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bench = sub.add_parser("bench", help="测速 PC 抓帧链路并生成 16:9 几何叠加图")
    p_bench.add_argument("--seconds", type=float, default=3.0, help="每项基准持续秒数")
    p_bench.add_argument("--speed", type=float, default=9.0, help="叠加图预览流速")
    p_bench.add_argument("--overlay", default="debug/pc_rhythm_overlay.png", help="叠加图输出路径")
    p_bench.add_argument("--no-front", action="store_true", help="不自动置前游戏窗口")
    p_bench.add_argument(
        "--capture",
        choices=("auto", "dxgi", "gdi", "compare"),
        default="auto",
        help="指定测速抓帧后端：auto / dxgi / gdi / compare（GDI vs DXGI 对比）",
    )
    p_bench.set_defaults(func=cmd_bench)

    p_rec = sub.add_parser("record", help="录制（并可选实打）一首歌的判定带与结算图")
    p_rec.add_argument("--play", action="store_true", help="开启实打（发送 S,D,F,J,K,L 按键）；默认仅录像不按键")
    p_rec.add_argument("--speed", type=float, default=9.0, help="游戏内音符流速设置（建议 9.0）")
    p_rec.add_argument("--lead-ms", type=float, default=None, help="可选：覆盖 vision.lead_ms（PC 建议 30.0）")
    p_rec.add_argument("--offset", type=float, default=0.0, help="判定偏移补偿（ms，正值延后、负值提前）")
    p_rec.add_argument("--duration", type=float, default=210.0, help="最大录制时长（秒）")
    p_rec.add_argument("--idle-timeout", type=float, default=18.0, help="无新音符自动停止超时（秒）")
    p_rec.add_argument("--guard-lost", type=float, default=2.0, help="暂停键消失判定结束时长（秒）")
    p_rec.add_argument("--no-guard", action="store_true", help="跳过暂停键检测，立即开录")
    p_rec.add_argument("--no-video", action="store_true", help="不写 .avi 视频，只存元数据")
    p_rec.add_argument("--out", default="debug/pc_song_meta.npz", help="元数据输出路径")
    p_rec.set_defaults(func=cmd_record)

    p_rep = sub.add_parser("replay", help="离线回放录制样本并输出量化诊断指标")
    p_rep.add_argument("meta", help="record 生成的 .npz 路径")
    p_rep.add_argument("--video", default="", help="可选：显式指定 .avi 路径")
    p_rep.add_argument("--speed", type=float, default=None, help="覆盖流速")
    p_rep.add_argument("--offset", type=float, default=None, help="覆盖 offset_ms")
    p_rep.add_argument("--lead-ms", type=float, default=None, help="覆盖 vision.lead_ms")
    p_rep.add_argument("--diff-th", type=float, default=None, help="覆盖 vision.diff_threshold")
    p_rep.add_argument("--report-json", default="", help="可选：导出完整 JSON 诊断报告路径")
    p_rep.add_argument("--dump-anomalies", default="", help="可选：导出异常前后帧拼图目录")
    p_rep.add_argument("--max-anomalies", type=int, default=60, help="最多导出异常拼图张数（默认 60）")
    p_rep.set_defaults(func=cmd_replay)

    p_suite = sub.add_parser("suite", help="多录像一键离线回归评测与基线对比")
    p_suite.add_argument("inputs", nargs="*", help=".npz 路径或目录（默认使用 4 份标准回归录像）")
    p_suite.add_argument("--baseline", default="", help="可选：基线 JSON 或目录路径，输出 Markdown 差异对比表")
    p_suite.add_argument("--report-json", default="", help="可选：导出批量回归汇总 JSON 路径")
    p_suite.add_argument("--save-dir", default="", help="可选：逐曲保存单曲 JSON 报告的目录")
    p_suite.add_argument("--markdown-out", default="", help="可选：将 Markdown 汇总表写入文件")
    p_suite.add_argument("--dump-anomalies", default="", help="可选：按曲目子目录导出异常拼图")
    p_suite.add_argument("--max-anomalies", type=int, default=60, help="单曲最多导出异常拼图张数（默认 60）")
    p_suite.add_argument("--shift-threshold-ms", type=float, default=10.0, help="基线对比时机偏移阈值 ms（默认 10.0）")
    p_suite.add_argument("--speed", type=float, default=None, help="可选：统一覆盖流速")
    p_suite.add_argument("--offset", type=float, default=None, help="可选：统一覆盖 offset_ms")
    p_suite.add_argument("--lead-ms", type=float, default=None, help="可选：覆盖 vision.lead_ms")
    p_suite.add_argument("--diff-th", type=float, default=None, help="可选：覆盖 vision.diff_threshold")
    p_suite.set_defaults(func=cmd_suite)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname).1s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    return int(args.func(cfg, args))


if __name__ == "__main__":
    raise SystemExit(main())
