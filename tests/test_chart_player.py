"""看谱打歌子系统单元测试（chart.py / chart_sync.py / chart_player.py）。"""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from holodreams_auto.config import Config, PLAY_METHODS, TouchParams, VisionPlayParams, sync_config_aliases
from holodreams_auto.geometry import Geometry
from holodreams_auto.player.chart import (
    Chart,
    ChartError,
    ChartPlan,
    KeyAction,
    NUM_PC_KEYS,
    SlideNote,
    SlidePoint,
    TapNote,
    BpmPoint,
    SpeedPoint,
    _http_get_limited,
    _parse_holodori_cells,
    CHART_ALLOWED_HOSTS,
    cached_chart_count,
    cached_chart_stats,
    compile_6key_plan,
    compile_chart_to_touch,
    core_keys_for_span,
    fetch_holodori_sus,
    keys_for_span,
    parse_holodori_sus,
    resolve_song,
    sync_all_charts,
    validate_chart_id,
)
from holodreams_auto.player.chart_player import ChartPlayStats, ChartPlayer, _ChartDispatchWorker
from holodreams_auto.player.chart_sync import ObservedNote, VisualSync
from holodreams_auto.player.session import ExecStats, PlayOutcome, PlaySession
from holodreams_auto.player.vision import _LaneAnalysis


SAMPLE_SUS = """#VISION_SUS_FORMAT_VERSION 2
#MUSIC_ID m9999
#SCORE_LEVEL 22
#MEASURE_COUNT 6
#FULL_COMBO_NOTE_COUNT 14
#BASEBPM 120
#00002:4
#BPM01:120
#BPM02:240
#00008:01
#00208:02
#00112:14000000
#00116:00001400
#00156:00001400
#001320:14000000
#001320:0x0324
#002381:14000000
#002381:00002400
#00258:00001400
"""


class TestChartParserAndSecurity(unittest.TestCase):
    def test_validate_chart_id_and_security_guards(self) -> None:
        self.assertEqual(validate_chart_id("m0369", "HARD"), ("m0369", "hard"))
        for bad_mid in ("", "../m0369", "m0369;rm", "abc123", "m12"):
            with self.assertRaises(ChartError):
                validate_chart_id(bad_mid, "hard")
        with self.assertRaises(ChartError):
            validate_chart_id("m0369", "ultra")

        # 拒绝非 HTTPS / 非白名单主机
        with self.assertRaises(ChartError):
            _http_get_limited("http://cdn.holodori.dev/a.sus", allowed_hosts=CHART_ALLOWED_HOSTS, max_bytes=1024)
        with self.assertRaises(ChartError):
            _http_get_limited("https://evil.example.com/a.sus", allowed_hosts=CHART_ALLOWED_HOSTS, max_bytes=1024)

        # 超体积上限与禁止重定向校验
        fake_resp = mock.MagicMock()
        fake_resp.status_code = 200
        fake_resp.iter_content.return_value = [b"x" * 600, b"y" * 600]
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.__exit__.return_value = False
        with mock.patch("holodreams_auto.player.chart.requests.get", return_value=fake_resp) as mget:
            with self.assertRaises(ChartError):
                _http_get_limited(
                    "https://cdn.holodori.dev/assets/resources/chart_m0369_hard.sus/chart_m0369_hard.sus",
                    allowed_hosts=CHART_ALLOWED_HOSTS,
                    max_bytes=1000,
                )
            _, kwargs = mget.call_args
            self.assertIs(kwargs.get("allow_redirects"), False)

    def test_fetch_holodori_sus_atomic_cache_hit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_resp = mock.MagicMock()
            fake_resp.status_code = 200
            fake_resp.iter_content.return_value = [SAMPLE_SUS.encode("utf-8")]
            fake_resp.__enter__.return_value = fake_resp
            fake_resp.__exit__.return_value = False
            with mock.patch("holodreams_auto.player.chart.requests.get", return_value=fake_resp) as mget:
                txt1, p1 = fetch_holodori_sus("m9999", "hard", cache_dir=td)
                self.assertTrue(p1.exists())
                self.assertIn("#MUSIC_ID m9999", txt1)
                self.assertEqual(mget.call_count, 1)
                # 二次读取命中本地缓存，不再发起网络请求
                txt2, p2 = fetch_holodori_sus("m9999", "hard", cache_dir=td)
                self.assertEqual(p1, p2)
                self.assertEqual(txt1, txt2)
                self.assertEqual(mget.call_count, 1)

    def test_rle_compressed_cells_and_bpm_change_parsing(self) -> None:
        cells, total = _parse_holodori_cells("0x05340x0a")
        self.assertEqual(cells, [(5, 3, 4)])
        self.assertEqual(total, 5 + 1 + 10)

        ch = parse_holodori_sus(SAMPLE_SUS, music_id="m9999", difficulty="hard")
        # 2 个 BPM 段：0拍起 120 BPM，第 2 小节（8拍）起 240 BPM
        self.assertEqual(len(ch.bpms), 2)
        self.assertAlmostEqual(ch.beat_to_time(4.0), 2.0, places=5)   # 4 拍 @ 120 BPM = 2.0s
        self.assertAlmostEqual(ch.beat_to_time(8.0), 4.0, places=5)   # 8 拍 @ 120 BPM = 4.0s
        self.assertAlmostEqual(ch.beat_to_time(10.0), 4.5, places=5)  # +2 拍 @ 240 BPM = +0.5s
        # 1 颗 flick（位于 measure 1 pos=2/4 -> beat 6.0），1 颗合并进 long_start 的 tap 不重复计数
        self.assertEqual(ch.flick_count, 1)
        self.assertEqual(ch.normal_count, 0)
        self.assertEqual(ch.long_start_count, 2)
        self.assertEqual(ch.long_end_count, 1)
        self.assertEqual(ch.long_flick_end_count, 1)

    def test_cached_real_charts_exact_note_counts(self) -> None:
        # 若本地已缓存真实谱面，断言总音符数与官方 header 完全一致
        expected = [
            ("data/charts/m0369_hard.sus", "m0369", "hard", 717),
            ("data/charts/m0075_expert.sus", "m0075", "expert", 806),
            ("data/charts/m0009_expert.sus", "m0009", "expert", 1119),
        ]
        for path_s, mid, diff, fc in expected:
            p = Path(path_s)
            if not p.exists():
                continue
            ch = parse_holodori_sus(p.read_text(encoding="utf-8"), music_id=mid, difficulty=diff)
            self.assertEqual(ch.header_fc_count, fc)
            self.assertEqual(ch.computed_note_count, fc)

    def test_v4_24_sublane_parsing_half_sublane_normalization_and_sync(self) -> None:
        from tools.chart_play_lab import audit_chart_invariants, audit_touch_invariants

        v4_sus = """#VISION_SUS_FORMAT_VERSION 4.0.0
#VISION_SUS_NOTE_OWNERSHIP_VERSION 1
#VISION_SUS_LONG_NOTE_ATTRIBUTES_VERSION 1
#CREATE_APP_VERSION "1.3.100"
#MUSIC_ID m9998
#SCORE_LEVEL 24
#MEASURE_COUNT 5
#BASEBPM 120
#00002:4
#BPM01:120
#00008:01
#VISION_LAYER_BEGIN 1 "前面レイヤー"
#VISION_LAYER_END
#VISION_LAYER_BEGIN 2 "基本レイヤー（デフォルト）"
#COLOR0001:5ECFC8FF
#0016m00001:14
#00113:13000000
#0011k:00160000
#0011m:00001400
#0015m:00001400
#00112:0000001o
#0011q:11000000
#0011p:00120000
#VISION_NOTE_OWNER L 0
#0025k:66000000
#0023k0:16000000
#002390:00003500
#0023m0:00000024
#0025m:00000014
#VISION_LONG_NOTE_ATTRIBUTES 0 2 3/4 m 4 2 1 0 1
#0031p:11000000
#VISION_LAYER_END
"""
        ch = parse_holodori_sus(v4_sus, music_id="m9998", difficulty="expert")
        self.assertEqual(ch.sus_version, 4)
        self.assertEqual(ch.headers.get("VISION_SUS_FORMAT_VERSION"), "4.0.0")

        # 5 颗有效 Tap/Flick（1 奇数半子轨 + 2 右半屏 + 1 全屏宽 + 1 最右边界半子轨）；越界 'q'/超宽 'p'+2 与 ghost 均被过滤
        self.assertEqual(len(ch.taps), 5)
        t_odd, t_k, t_m, t_full, t_edge = ch.taps

        # 奇数 24 子轨：lane=1('3'), width=3('3') -> [0.5, 2.0)，保留 float 半子轨
        self.assertIsInstance(t_odd.lane, float)
        self.assertIsInstance(t_odd.width, float)
        self.assertAlmostEqual(t_odd.lane, 0.5, places=6)
        self.assertAlmostEqual(t_odd.width, 1.5, places=6)
        self.assertAlmostEqual(t_odd.right, 2.0, places=6)
        self.assertEqual(t_odd.covered_keys(), (0,))

        # 右半屏 lane='k'(18), width='6'(6) -> 整除保 int: [9, 12) -> keys (4, 5)
        self.assertIsInstance(t_k.lane, int)
        self.assertIsInstance(t_k.width, int)
        self.assertEqual((t_k.lane, t_k.width), (9, 3))
        self.assertEqual(t_k.covered_keys(), (4, 5))

        # 右半屏 flick lane='m'(20), width='4'(4) -> [10, 12) -> keys (5,)，同坐标 ch1+ch5 合并为 1 颗 flick
        self.assertTrue(t_m.is_flick)
        self.assertEqual((t_m.lane, t_m.width), (10, 2))
        self.assertEqual(t_m.covered_keys(), (5,))

        # 全屏宽 lane='2'(0), width='o'(24) -> [0, 12) -> 6 键全覆盖
        self.assertEqual((t_full.lane, t_full.width), (0, 12))
        self.assertEqual(t_full.covered_keys(), (0, 1, 2, 3, 4, 5))

        # 最右边界半子轨 lane='p'(23), width='1'(1) -> [11.5, 12.0) -> keys (5,)
        self.assertIsInstance(t_edge.lane, float)
        self.assertIsInstance(t_edge.width, float)
        self.assertAlmostEqual(t_edge.lane, 11.5, places=6)
        self.assertAlmostEqual(t_edge.width, 0.5, places=6)
        self.assertEqual(t_edge.covered_keys(), (5,))

        # 长条：ch5 v==6 + #VISION_NOTE_OWNER 施加 ease="out"，奇数中继 [3.5, 6.0)，#VISION_LONG_NOTE_ATTRIBUTES 回填终点 crit=1
        self.assertEqual(len(ch.slides), 1)
        sl = ch.slides[0]
        self.assertEqual(len(sl.points), 3)
        self.assertEqual((sl.start.lane, sl.start.width), (9, 3))
        self.assertEqual(sl.start.ease, "out")
        self.assertFalse(sl.start.is_critical)
        self.assertAlmostEqual(sl.points[1].lane, 3.5, places=6)
        self.assertAlmostEqual(sl.points[1].width, 2.5, places=6)
        self.assertEqual(sl.points[1].kind, "relay_active")
        self.assertEqual((sl.end.lane, sl.end.width), (10, 2))
        self.assertEqual(sl.end.kind, "flick_end")
        self.assertTrue(sl.end.is_critical)

        # 6 键编译、触控编译与物理不变量全项 0 违规
        plan = compile_6key_plan(ch)
        inv = audit_chart_invariants(ch, plan)
        self.assertEqual(len(inv["a_gaps"]), 0)  # type: ignore[arg-type]
        self.assertEqual(len(inv["b_early_chops"]), 0)  # type: ignore[arg-type]
        self.assertEqual(len(inv["b_missing_releases"]), 0)  # type: ignore[arg-type]
        self.assertEqual(len(inv["c_missing_or_shifted"]), 0)  # type: ignore[arg-type]
        self.assertEqual(inv["d_conflicts"], 0)
        self.assertEqual(inv["d_short_holds"], 0)
        self.assertEqual(inv["d_short_gaps"], 0)
        self.assertEqual(inv["merged_real_notes"], 0)
        self.assertEqual(inv["sw_0_22_adj"], 0)

        tplan = compile_chart_to_touch(ch)
        tinv = audit_touch_invariants(ch, tplan)
        for bad_k in (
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
        ):
            self.assertEqual(tinv[bad_k], 0, f"touch invariant failed: {bad_k}={tinv[bad_k]}")

        # VisualSync 兼容归一化后的半子轨与右半屏音符并精确锁定 t0
        judge_y, y_mid, y_bot, v_px_ms = 668.0, 573.0, 638.0, 1.68
        sync = VisualSync(ch, judge_y=judge_y, y_mid=y_mid, y_bot=y_bot, init_v_px_ms=v_px_ms, height_px=829)
        true_t0 = 3.0
        onsets = ch.onset_notes()
        t_cur = 4.0
        while t_cur <= 9.5:
            metrics = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
            for t_note, l12, w12, _kind in onsets:
                dt_cross = (true_t0 + t_note - sync.dt_ref_s) - t_cur
                bot_y = sync.y_ref - dt_cross * (v_px_ms * 1000.0)
                if y_mid + 4.0 <= bot_y <= y_bot - 1.0:
                    for k in keys_for_span(float(l12), float(l12 + w12)):
                        metrics[k] = _LaneAnalysis(
                            head_score=210.0,
                            head_ok=True,
                            bar_center_y=bot_y - 12.0,
                            bar_bot_y=bot_y,
                            unclipped=True,
                        )
            sync.feed_frame(t_cur, metrics)
            t_cur += 0.008
        self.assertTrue(sync.state.locked)
        self.assertTrue(sync.state.confirmed)
        self.assertLess(abs(sync.state.t0 - true_t0) * 1000.0, 3.0)

        # v2 格式仍严格执行 12 子轨上限（拒绝 lane='k' 与 width='o'）
        v2_sus = v4_sus.replace("#VISION_SUS_FORMAT_VERSION 4.0.0", "#VISION_SUS_FORMAT_VERSION 2")
        ch_v2 = parse_holodori_sus(v2_sus, music_id="m9998", difficulty="expert")
        self.assertEqual(ch_v2.sus_version, 2)
        self.assertEqual(len(ch_v2.taps), 1)  # 仅 lane='3'(1), width='3'(3) 在 12 子轨内有效
        self.assertEqual((ch_v2.taps[0].lane, ch_v2.taps[0].width), (1, 3))
        self.assertEqual(len(ch_v2.slides), 0)

    def test_cached_m0382_v4_charts_exact_counts_first_beat_and_invariants(self) -> None:
        from tools.chart_play_lab import audit_chart_invariants

        easy_path = Path("data/charts/m0382_easy.sus")
        if easy_path.exists():
            ch_easy = parse_holodori_sus(easy_path.read_text(encoding="utf-8"), music_id="m0382", difficulty="easy")
            self.assertEqual(ch_easy.sus_version, 4)
            self.assertEqual(ch_easy.header_fc_count, 227)
            self.assertEqual(ch_easy.computed_note_count, 227)
            self.assertEqual(ch_easy.normal_count, 93)
            self.assertEqual(ch_easy.long_start_count, 22)
            self.assertEqual(ch_easy.long_relay_count, 2)
            self.assertEqual(ch_easy.computed_continue_count, 88)
            easy_onsets = ch_easy.onset_notes()
            first_t_e = easy_onsets[0][0]
            first_keys_e = [
                keys_for_span(float(l12), float(l12 + w12))
                for t_s, l12, w12, _k in easy_onsets
                if abs(t_s - first_t_e) <= 1e-6
            ]
            self.assertEqual(first_keys_e, [(3, 4, 5)])
            inv_e = audit_chart_invariants(ch_easy, compile_6key_plan(ch_easy))
            self.assertEqual(len(inv_e["a_gaps"]), 0)  # type: ignore[arg-type]
            self.assertEqual(len(inv_e["b_early_chops"]), 0)  # type: ignore[arg-type]
            self.assertEqual(len(inv_e["b_missing_releases"]), 0)  # type: ignore[arg-type]
            self.assertEqual(len(inv_e["c_missing_or_shifted"]), 0)  # type: ignore[arg-type]
            self.assertEqual(inv_e["d_conflicts"], 0)
            self.assertEqual(inv_e["d_short_holds"], 0)
            self.assertEqual(inv_e["d_short_gaps"], 0)
            self.assertEqual(inv_e["merged_real_notes"], 0)
            self.assertEqual(inv_e["sw_0_22_adj"], 0)

        ex_path = Path("data/charts/m0382_expert.sus")
        if ex_path.exists():
            ch_ex = parse_holodori_sus(ex_path.read_text(encoding="utf-8"), music_id="m0382", difficulty="expert")
            self.assertEqual(ch_ex.sus_version, 4)
            self.assertEqual(ch_ex.header_fc_count, 926)
            self.assertEqual(ch_ex.computed_note_count, 926)
            self.assertEqual(ch_ex.normal_count + ch_ex.flick_count, 406)
            self.assertEqual(ch_ex.long_start_count, 116)
            self.assertEqual(ch_ex.long_relay_count, 89)
            self.assertEqual(ch_ex.computed_continue_count, 199)
            ex_onsets = ch_ex.onset_notes()
            first_t_x = ex_onsets[0][0]
            first_keys_x = [
                keys_for_span(float(l12), float(l12 + w12))
                for t_s, l12, w12, _k in ex_onsets
                if abs(t_s - first_t_x) <= 1e-6
            ]
            self.assertEqual(first_keys_x, [(0,), (4, 5)])
            inv_x = audit_chart_invariants(ch_ex, compile_6key_plan(ch_ex))
            self.assertEqual(len(inv_x["a_gaps"]), 0)  # type: ignore[arg-type]
            self.assertEqual(len(inv_x["b_early_chops"]), 0)  # type: ignore[arg-type]
            self.assertEqual(len(inv_x["b_missing_releases"]), 0)  # type: ignore[arg-type]
            self.assertEqual(len(inv_x["c_missing_or_shifted"]), 0)  # type: ignore[arg-type]
            self.assertEqual(inv_x["d_conflicts"], 0)
            self.assertEqual(inv_x["d_short_holds"], 0)
            self.assertEqual(inv_x["d_short_gaps"], 0)
            self.assertEqual(inv_x["merged_real_notes"], 0)
            self.assertEqual(inv_x["sw_0_22_adj"], 0)


class TestSixKeyCompiler(unittest.TestCase):
    def _make_chart(self, taps: list[TapNote], slides: list[SlideNote]) -> Chart:
        return Chart(
            music_id="m0001",
            difficulty="expert",
            score_level=25,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps,
            slides=slides,
        )

    def _assert_key_invariants(self, actions) -> None:
        state = [False] * NUM_PC_KEYS
        last_up = [-1.0] * NUM_PC_KEYS
        for a in actions:
            if a.op == "down":
                self.assertFalse(state[a.key], f"键 {a.key} 出现重复 down：{a}")
                if last_up[a.key] >= 0:
                    self.assertGreaterEqual(a.time_s - last_up[a.key], 0.0035, f"同键抬按间隔过短：{a}")
                state[a.key] = True
            else:
                self.assertTrue(state[a.key], f"键 {a.key} 未按下却 up：{a}")
                state[a.key] = False
                last_up[a.key] = a.time_s
        self.assertFalse(any(state), "演奏结束后仍有未释放按键")

    def test_wide_tap_dedup_and_adjacent_chord_distinct_keys(self) -> None:
        ch = self._make_chart(
            taps=[
                # 宽单键（覆盖子轨 0..6 -> 键 0,1,2）应仅映射为 1 个键
                TapNote(beat=2.0, time_s=1.0, lane=0, width=6),
                # 同时相邻双押：左 [0..4) 键 0,1，右 [3..6) 键 1,2 -> 必须分配 2 个不同键
                TapNote(beat=4.0, time_s=2.0, lane=0, width=4),
                TapNote(beat=4.0, time_s=2.0, lane=3, width=3),
            ],
            slides=[],
        )
        plan = compile_6key_plan(ch)
        self._assert_key_invariants(plan.actions)
        at_1s = [k for t, k, _ in plan.tap_assignments if abs(t - 1.0) < 1e-6]
        self.assertEqual(len(at_1s), 1)
        at_2s = [k for t, k, _ in plan.tap_assignments if abs(t - 2.0) < 1e-6]
        self.assertEqual(len(at_2s), 2)
        self.assertEqual(len(set(at_2s)), 2)

    def test_zigzag_hold_zero_switches(self) -> None:
        # 复刻 KaienSpectacle m47 锯齿长条：[7..9] <-> [9..12] <-> [8..10]（公共覆盖键 = 4）
        pts = [
            SlidePoint(beat=4.0, time_s=2.00, lane=7, width=2, kind="start"),
            SlidePoint(beat=4.25, time_s=2.125, lane=9, width=3, kind="relay_inactive"),
            SlidePoint(beat=4.50, time_s=2.25, lane=8, width=2, kind="relay_inactive"),
            SlidePoint(beat=4.75, time_s=2.375, lane=9, width=2, kind="relay_inactive"),
            SlidePoint(beat=5.00, time_s=2.50, lane=7, width=2, kind="relay_inactive"),
            SlidePoint(beat=5.25, time_s=2.625, lane=9, width=3, kind="relay_inactive"),
            SlidePoint(beat=5.50, time_s=2.75, lane=8, width=2, kind="end"),
        ]
        ch = self._make_chart(taps=[], slides=[SlideNote(channel=0, is_critical=False, points=pts)])
        plan = compile_6key_plan(ch)
        self._assert_key_invariants(plan.actions)
        self.assertEqual(plan.stats["slide_switches"], 0)
        self.assertEqual(len(plan.slide_segments), 1)
        self.assertEqual(plan.slide_segments[0][1], 4)  # 始终稳按 K 键（索引 4）

    def test_crossing_x_slides_and_normal_vs_flick_tail(self) -> None:
        # 复刻 Stellar Stellar 大 X 交叉双长条 + 同键紧随单键的 11ms 提前抬键 + 尾滑精确抬键
        s_left_to_right = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=2.0, time_s=1.0, lane=0, width=4, kind="start"),
                SlidePoint(beat=6.0, time_s=3.0, lane=8, width=4, kind="end"),
            ],
        )
        s_right_to_left = SlideNote(
            channel=1,
            is_critical=True,
            points=[
                SlidePoint(beat=2.0, time_s=1.0, lane=8, width=4, kind="start"),
                SlidePoint(beat=6.0, time_s=3.0, lane=0, width=4, kind="flick_end"),
            ],
        )
        # 普通长条在 3.0s 结束，3.020s 同一区域立刻接一颗单键（比 +35ms 尾余量更早）
        next_tap = TapNote(beat=6.04, time_s=3.020, lane=8, width=4)
        ch = self._make_chart(taps=[next_tap], slides=[s_left_to_right, s_right_to_left])
        plan = compile_6key_plan(ch, normal_hold_tail_margin_s=0.035, same_key_gap_s=0.011)
        self._assert_key_invariants(plan.actions)

        # 校验尾滑在精确 3.000s 抬键（绝不拖尾）
        flick_ups = [a for a in plan.actions if a.op == "up" and a.is_flick_end]
        self.assertEqual(len(flick_ups), 1)
        self.assertAlmostEqual(flick_ups[0].time_s, 3.0, places=4)

        # 校验同键下一单键到来前至少提前 11ms 抬起
        tap_downs = [a for a in plan.actions if a.op == "down" and a.reason == "tap"]
        self.assertEqual(len(tap_downs), 1)
        td = tap_downs[0]
        prev_ups = [a for a in plan.actions if a.op == "up" and a.key == td.key and a.time_s <= td.time_s]
        if prev_ups:
            self.assertGreaterEqual(td.time_s - prev_ups[-1].time_s, 0.0109)

    def test_ease_jump_inserts_intermediate_bridge_key(self) -> None:
        # 复刻 Kaien m051 S90：88ms 内 ease="in" 从 5..7 (F) 急弯跨到 0..2 (S)，必须经过中间过渡键 D (key=1)
        s = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=4.0, time_s=2.000, lane=5, width=2, kind="start", ease="in"),
                SlidePoint(beat=4.25, time_s=2.088, lane=0, width=2, kind="relay_active"),
                SlidePoint(beat=5.0, time_s=2.500, lane=0, width=12, kind="end"),
            ],
        )
        ch = self._make_chart(taps=[], slides=[s])
        plan = compile_6key_plan(ch)
        self._assert_key_invariants(plan.actions)
        keys_used = {a.key for a in plan.actions if a.op == "down"}
        self.assertIn(2, keys_used)
        self.assertIn(1, keys_used)  # 中间过渡键 D
        self.assertIn(0, keys_used)

    def test_concurrent_dual_slides_strong_isolation(self) -> None:
        # 复刻 BIBBIDIBA m050 双长条同时汇入 8..12 宽区（覆盖键 4/5），两条长条必须各自独占物理键
        s1 = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=2.0, time_s=1.000, lane=3, width=3, kind="start"),
                SlidePoint(beat=2.333, time_s=1.167, lane=8, width=4, kind="relay_active"),
                SlidePoint(beat=2.5, time_s=1.250, lane=7, width=3, kind="end"),
            ],
        )
        s2 = SlideNote(
            channel=1,
            is_critical=False,
            points=[
                SlidePoint(beat=2.0, time_s=1.000, lane=7, width=3, kind="start"),
                SlidePoint(beat=2.333, time_s=1.167, lane=8, width=4, kind="relay_active"),
                SlidePoint(beat=2.5, time_s=1.250, lane=3, width=3, kind="end"),
            ],
        )
        ch = self._make_chart(taps=[], slides=[s1, s2])
        plan = compile_6key_plan(ch)
        self._assert_key_invariants(plan.actions)
        # 在 t=1.167s 时，8..12 覆盖的键 4 与键 5 应被同时占用（不被单键合并）
        held_at_mid = set()
        for a in plan.actions:
            if a.time_s > 1.167:
                break
            if a.op == "down":
                held_at_mid.add(a.key)
            else:
                held_at_mid.discard(a.key)
        self.assertTrue({4, 5}.issubset(held_at_mid), f"双长条在 1.167s 应同时占键 4 与 5，实际={held_at_mid}")

    def test_high_speed_same_key_jack_auto_shrinks_tap_hold(self) -> None:
        # 30 级极高速同键纵连（间隔 30ms < tap_hold 25ms + gap 11ms），应自动收缩前键按下时长至 >=12ms 且保留 >=11ms 抬键间隔
        taps = [
            TapNote(beat=2.0, time_s=1.000, lane=4, width=2),
            TapNote(beat=2.06, time_s=1.030, lane=4, width=2),
            TapNote(beat=2.12, time_s=1.060, lane=4, width=2),
        ]
        ch = self._make_chart(taps=taps, slides=[])
        plan = compile_6key_plan(ch, tap_hold_s=0.025, same_key_gap_s=0.011)
        self._assert_key_invariants(plan.actions)
        k2 = [a for a in plan.actions if a.key == 2]
        self.assertEqual(len(k2), 6)
        # 检查第 1 颗按下时长 >= 12ms 且距第 2 颗按下 >= 11ms
        self.assertGreaterEqual(k2[1].time_s - k2[0].time_s, 0.0119)
        self.assertGreaterEqual(k2[2].time_s - k2[1].time_s, 0.0109)
        self.assertAlmostEqual(k2[2].time_s, 1.030, places=5)

    def test_ch1_v3_ignored_geometry_relay_interpolates_without_bogus_switch(self) -> None:
        # 复刻 KaienSpectacle m051 S90：起点 5..6 (ease=in) 展开到终点 0..11，
        # 中间 ch3 relay (lane='2' 占位) 同坐标配 ch1 v==3（Ignored Step），
        # 应保留全部连击/中继物量计数，同时几何插值忽略 lane=0 占位实现单键零换键直按。
        sus = """
#VISION_SUS_FORMAT_VERSION 2
#BASEBPM 120
#BPM01: 120
#00008: 01
#001370:12
#00157:22
#001320:00320000
#00112:00320000
#001320:00003400
#00112:00003400
#001320:00000038
#00112:00000038
#002320:2c
""".strip()
        ch = parse_holodori_sus(sus, music_id="m0369", difficulty="hard")
        self.assertEqual(len(ch.slides), 1)
        sl = ch.slides[0]
        # 3 个 ch1 v==3 中继均保留 relay_active 计数，并标记 ignored_geometry=True
        relays = [p for p in sl.points if p.kind == "relay_active"]
        self.assertEqual(len(relays), 3)
        self.assertTrue(all(p.ignored_geometry for p in relays))
        self.assertEqual(ch.long_relay_count, 3)
        # 在 1/4 进度（beat 5.0，对应第一个占位 lane=0..1 的中继），真实轨迹按 ease=in 插值仍居中覆盖 key 2/3
        l12, r12 = sl.span_at_beat(5.0)
        self.assertGreater(l12, 4.0)
        self.assertLess(r12, 8.0)
        plan = compile_6key_plan(ch)
        self._assert_key_invariants(plan.actions)
        self.assertEqual(plan.stats["slide_switches"], 0)
        self.assertEqual(plan.stats["bridge_keys_added"], 0)
        # 仅 1 个按下 + 1 个抬起，全程稳按 key 2 或 key 3
        self.assertEqual(len(plan.actions), 2)
        self.assertIn(plan.actions[0].key, (2, 3))

    def test_slide_switch_cohits_overlapping_wide_tap_without_duplicate_down(self) -> None:
        # 复刻六兆年 m078/m086/m091：短斜滑 0..5 -> 7..12 经过中点 t=1.0805s 宽 Tap 3..9，
        # 紧跟 +80.5ms（t=1.161s）有 Tap 0..6。换轨必须与 t=1.0805s 宽 Tap 合二为一（1 键两用），
        # 严禁重复发第二个多余 KeyDown 抢吃下一拍出 BAD FAST。
        # _make_chart 默认 120 BPM（0.5s/beat），保持 beat 与 time_s 严格一致
        sl = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=2.0, time_s=1.000, lane=0, width=5, kind="start"),
                SlidePoint(beat=2.322, time_s=1.161, lane=7, width=5, kind="end"),
            ],
        )
        taps = [
            TapNote(beat=2.0, time_s=1.000, lane=6, width=6),
            TapNote(beat=2.161, time_s=1.0805, lane=3, width=6),
            TapNote(beat=2.322, time_s=1.161, lane=0, width=6),
        ]
        ch = self._make_chart(taps=taps, slides=[sl])
        plan = compile_6key_plan(ch)
        self._assert_key_invariants(plan.actions)
        self.assertGreaterEqual(plan.stats["slide_tap_merges"], 1)
        # 在 t=1.0805s 附近（±25ms）只能有 1 次 KeyDown（即共击键），绝不发出第二个多余 KeyDown
        mid_downs = [a for a in plan.actions if a.op == "down" and abs(a.time_s - 1.0805) <= 0.025]
        self.assertEqual(len(mid_downs), 1, f"中点共击不应重复按下：{mid_downs}")
        self.assertEqual(mid_downs[0].reason, "slide_switch_tap")
        self.assertAlmostEqual(mid_downs[0].time_s, 1.0805, places=4)

    def test_slide_switch_avoids_danger_presteal_window_before_wide_tap(self) -> None:
        # 复刻六兆年 m103 S83：斜滑 0..4 -> 2..6 -> 6..10 -> 8..12 跨越 t=1.161s 宽 Tap 3..9，
        # 严禁在 t_tap - 160ms .. t_tap - 20ms 危险抢判区内提前按下覆盖 Tap 3..9 的滑轨键。
        sl = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=2.0, time_s=1.000, lane=0, width=4, kind="start"),
                SlidePoint(beat=2.161, time_s=1.0805, lane=2, width=4, kind="relay_active"),
                SlidePoint(beat=2.483, time_s=1.2415, lane=6, width=4, kind="relay_active"),
                SlidePoint(beat=2.644, time_s=1.322, lane=8, width=4, kind="end"),
            ],
        )
        taps = [TapNote(beat=2.322, time_s=1.161, lane=3, width=6)]
        ch = self._make_chart(taps=taps, slides=[sl])
        plan = compile_6key_plan(ch)
        self._assert_key_invariants(plan.actions)
        tap_keys = set(keys_for_span(3.0, 9.0))
        danger_downs = [
            a
            for a in plan.actions
            if a.op == "down"
            and a.reason == "slide_switch"
            and a.key in tap_keys
            and 0.020 < (1.161 - a.time_s) <= 0.160
        ]
        self.assertEqual(danger_downs, [], f"不应在 Tap 前 20~160ms 危险区抢判按下：{danger_downs}")

    def test_core_anchor_forbids_grazing_start_end_on_cross_screen_slide(self) -> None:
        # 复刻六兆年 m043/m078 跨半屏短斜滑 [7,12) -> [0,5)：
        # 起手与终点均存在核心覆盖键（K/L 与 S/D），绝不可仅用擦边键 J(3)/F(2) 顶替起终点，
        # 且起点旧键脱离区间后须及时释放，不拖到终点+35ms 同抬；同时零换键锯齿条不受影响。
        sl = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=2.0, time_s=1.000, lane=7, width=5, kind="start"),
                SlidePoint(beat=2.322, time_s=1.161, lane=0, width=5, kind="end"),
            ],
        )
        taps = [
            TapNote(beat=2.0, time_s=1.000, lane=0, width=6),
            TapNote(beat=2.161, time_s=1.0805, lane=3, width=6),
            TapNote(beat=2.322, time_s=1.161, lane=6, width=6),
        ]
        ch = self._make_chart(taps=taps, slides=[sl])
        plan = compile_6key_plan(ch)
        self._assert_key_invariants(plan.actions)

        s_segs = [seg for seg in plan.slide_segments if seg[0] == 0]
        self.assertGreaterEqual(len(s_segs), 2)
        start_k, start_off = s_segs[0][1], s_segs[0][3]
        end_k = s_segs[-1][1]
        self.assertIn(start_k, core_keys_for_span(7.0, 12.0), f"起点应踩核心键 K/L，实际={start_k}")
        self.assertIn(end_k, core_keys_for_span(0.0, 5.0), f"终点应踩核心键 S/D，实际={end_k}")
        # 起点旧键应于终点前及时抬起，不拖至 1.161+0.035=1.196 与终点同抬
        self.assertLess(start_off, 1.150, f"起点旧键不应滞留至终点同抬：{start_off}")
        # 中点 Tap 1.0805 应被单次 slide_switch_tap 精准共击
        mid_downs = [a for a in plan.actions if a.op == "down" and abs(a.time_s - 1.0805) <= 0.025]
        self.assertEqual(len(mid_downs), 1)
        self.assertEqual(mid_downs[0].reason, "slide_switch_tap")

    def test_step_teleport_slide_with_stacked_wide_tap_no_presteal_bridge(self) -> None:
        # 复刻六兆年 m066 S49：阶梯瞬移绿条（dt=2.7ms 分离跳变）在 0.25 拍网格上正好叠有宽蓝键，
        # 严禁插入提前 15ms 落在宽蓝键判定箱内的中间过渡键（如 K/J 抢吃），每拍只在 t_tap 发出唯一一次按下。
        # BPM=120 => 0.5s/beat，0.5 beat = 0.25s；在 beat=2.25 (1.125s) 和 2.50 (1.250s) 放置 2.7ms 阶梯瞬移 + 宽蓝键
        sl = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=2.000, time_s=1.0000, lane=6, width=2, kind="start"),
                SlidePoint(beat=2.2473, time_s=1.12365, lane=6, width=2, kind="relay_inactive"),
                SlidePoint(beat=2.2527, time_s=1.12635, lane=10, width=2, kind="relay_inactive"),
                SlidePoint(beat=2.4973, time_s=1.24865, lane=10, width=2, kind="relay_inactive"),
                SlidePoint(beat=2.5027, time_s=1.25135, lane=4, width=2, kind="relay_inactive"),
                SlidePoint(beat=2.750, time_s=1.3750, lane=4, width=2, kind="end"),
            ],
        )
        taps = [
            TapNote(beat=2.250, time_s=1.1250, lane=6, width=6),
            TapNote(beat=2.500, time_s=1.2500, lane=4, width=8),
            TapNote(beat=2.750, time_s=1.3750, lane=0, width=4),
        ]
        ch = self._make_chart(taps=taps, slides=[sl])
        plan = compile_6key_plan(ch)
        self._assert_key_invariants(plan.actions)

        # 每个阶梯瞬移拍点（1.1250 / 1.2500）±25ms 内仅允许 1 次 KeyDown，且精确落在 t_tap 与目标键（L=5 / F=2）
        for t_tap, expected_k in ((1.1250, 5), (1.2500, 2)):
            near_downs = [a for a in plan.actions if a.op == "down" and abs(a.time_s - t_tap) <= 0.025]
            self.assertEqual(len(near_downs), 1, f"t={t_tap} 不应出现提前 15ms 抢吃过渡键：{near_downs}")
            self.assertEqual(near_downs[0].key, expected_k)
            self.assertAlmostEqual(near_downs[0].time_s, t_tap, places=4)
            self.assertEqual(near_downs[0].reason, "slide_switch_tap")

    def test_no_gratuitous_switch_in_last_60ms_of_slide(self) -> None:
        # 复刻六兆年 108 combo（19.983..20.628s）：长条末尾 [0,3)->[3,6) 原键 D(1) 在终点仍有有效覆盖，
        # 严禁仅为了末端核心键 F(2) 在最后 60ms 内多加一次 slide_switch down 抢吃 161ms 后的同轨蓝键 [3,6)！
        sl = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=2.00, time_s=1.000, lane=6, width=3, kind="start", ease="out"),
                SlidePoint(beat=2.48, time_s=1.240, lane=9, width=3, kind="relay_inactive", ease="in"),
                SlidePoint(beat=2.64, time_s=1.320, lane=4, width=4, kind="relay_inactive", ease="out"),
                SlidePoint(beat=2.80, time_s=1.400, lane=0, width=3, kind="relay_inactive", ease="in"),
                SlidePoint(beat=3.28, time_s=1.640, lane=3, width=3, kind="end", ease="linear"),
            ],
        )
        taps = [
            TapNote(beat=2.64, time_s=1.320, lane=3, width=6),
            TapNote(beat=3.28, time_s=1.640, lane=6, width=3),
            TapNote(beat=3.60, time_s=1.800, lane=3, width=3),  # 距终点 +160ms，落入 BAD FAST 215ms 窗
        ]
        ch = self._make_chart(taps=taps, slides=[sl])
        plan = compile_6key_plan(ch)
        self._assert_key_invariants(plan.actions)

        # 最后 60ms（1.580..1.640s）内不允许出现任何无贴条单键的额外 slide_switch down
        late_switches = [
            a
            for a in plan.actions
            if a.op == "down" and a.reason == "slide_switch" and 1.580 <= a.time_s <= 1.645
        ]
        self.assertEqual(late_switches, [], f"末端 60ms 内不应凭空补按：{late_switches}")
        # 也不允许提前 22~215ms 抢吃 1.800s 的 [3,6) 蓝键
        steals = [
            a
            for a in plan.actions
            if a.op == "down"
            and a.reason == "slide_switch"
            and a.key in keys_for_span(3.0, 6.0)
            and 0.022 < (1.800 - a.time_s) <= 0.215
        ]
        self.assertEqual(steals, [], f"不应提前 22~215ms 抢吃后续蓝键：{steals}")

    def test_pre_steal_215ms_adjacent_sublane_and_one_step_cross_screen_slides(self) -> None:
        # 复刻视频 2 图三（无中键 m043/m051）、图二（有中键 m078）及镜像（m086）：
        # 短跨屏斜滑 [7,12)->[0,5) 须跳过紧贴右上黄键 [6,12) ±1 子轨左沿的 F(2) 一步直达 D(1)；
        # 镜像 [0,5)->[7,12) 须跳过紧贴左上黄键 [0,6) ±1 子轨右沿的 J(3) 一步直达 K(4)！
        for name, l_start, l_end, top_tap_l, exp_start_k, exp_end_k, forbidden_k, has_mid_tap in (
            ("m043_no_mid", 7, 0, 6, 4, 1, 2, False),
            ("m078_with_mid", 7, 0, 6, 4, 1, 2, True),
            ("m051_mirror_no_mid", 0, 7, 0, 1, 4, 3, False),
            ("m086_mirror_with_mid", 0, 7, 0, 1, 4, 3, True),
        ):
            with self.subTest(case=name):
                pts = [SlidePoint(beat=2.0, time_s=1.000, lane=l_start, width=5, kind="start")]
                if not has_mid_tap:
                    pts.append(SlidePoint(beat=2.161, time_s=1.0805, lane=4, width=5, kind="relay_active"))
                pts.append(SlidePoint(beat=2.322, time_s=1.161, lane=l_end, width=5, kind="end"))
                sl = SlideNote(channel=0, is_critical=False, points=pts)
                taps = [
                    TapNote(beat=2.0, time_s=1.000, lane=0 if l_start == 7 else 6, width=6),
                    TapNote(beat=2.322, time_s=1.161, lane=top_tap_l, width=6),
                    TapNote(beat=2.645, time_s=1.3225, lane=0 if l_start == 7 else 6, width=6),
                ]
                if has_mid_tap:
                    taps.append(TapNote(beat=2.161, time_s=1.0805, lane=3, width=6))
                ch = self._make_chart(taps=taps, slides=[sl])
                plan = compile_6key_plan(ch)
                self._assert_key_invariants(plan.actions)

                s_segs = [seg for seg in plan.slide_segments if seg[0] == 0]
                self.assertEqual(
                    [seg[1] for seg in s_segs],
                    [exp_start_k, exp_end_k],
                    f"{name} 应一步直达 {exp_start_k}->{exp_end_k}，实际={s_segs}",
                )
                # 严禁在滑轨途中按下紧贴顶部黄键 ±1 子轨的雷区中键 F(2)/J(3)
                bad_mid = [
                    a
                    for a in plan.actions
                    if a.op == "down" and a.key == forbidden_k and 1.000 < a.time_s < 1.161
                ]
                self.assertEqual(bad_mid, [], f"{name} 不应踩雷区邻轨键 {forbidden_k}：{bad_mid}")
                if has_mid_tap:
                    mid_downs = [a for a in plan.actions if a.op == "down" and abs(a.time_s - 1.0805) <= 0.010]
                    self.assertEqual(len(mid_downs), 1)
                    self.assertEqual(mid_downs[0].key, exp_end_k)
                    self.assertEqual(mid_downs[0].reason, "slide_switch_tap")

    def test_common_all_dense_slide_and_dual_start_zero_switches(self) -> None:
        # 复刻 Bloom Again S25（长时加密采样 [0..5) -> [3..6)，公共键 D/F）与 Kaien S57/S58 双长条同时起手，
        # 验证节点几何代价归一化与同时起手优先 common_all 后换键次数均为 0
        s_bloom = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=4.0, time_s=2.0, lane=0, width=5, kind="start"),
                SlidePoint(beat=6.0, time_s=3.0, lane=3, width=3, kind="end"),
            ],
        )
        s_dual_l = SlideNote(
            channel=1,
            is_critical=False,
            points=[
                SlidePoint(beat=10.0, time_s=5.0, lane=2, width=4, kind="start"),
                SlidePoint(beat=12.0, time_s=6.0, lane=0, width=4, kind="end"),
            ],
        )
        s_dual_r = SlideNote(
            channel=2,
            is_critical=False,
            points=[
                SlidePoint(beat=10.0, time_s=5.0, lane=6, width=4, kind="start"),
                SlidePoint(beat=12.0, time_s=6.0, lane=8, width=4, kind="end"),
            ],
        )
        ch = Chart(
            music_id="m0417",
            difficulty="expert",
            score_level=27,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=[],
            slides=[s_bloom, s_dual_l, s_dual_r],
        )
        plan = compile_6key_plan(ch)
        self.assertEqual(plan.stats["slide_switches"], 0, f"全部具备公共键的长条应 0 换键，实际={plan.slide_segments}")
        for si in (0, 1, 2):
            segs = [seg for seg in plan.slide_segments if seg[0] == si]
            self.assertEqual(len(segs), 1)

    def test_slide_switch_avoids_0_22ms_blind_spot_and_215_235ms_outer_edge(self) -> None:
        # (1) 复刻 yumeiro S31 0..22ms ±1 邻键盲区：长条经过 [6..10) TAP（nk=['F','L']）附近时，
        #     严禁提前 15ms 切到 F(2) 撞进 0..22ms 盲区抢判；
        # (2) 复刻 Bloom Again S115 215..235ms 外沿：长条 [0..4)->[4..7) 在 108.9637 TAP [6..9)（nk=['F']）前，
        #     严禁在提前 215..235ms 内切到 F(2)
        s_yumeiro = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=2.0, time_s=1.000, lane=8, width=4, kind="start"),
                SlidePoint(beat=3.8, time_s=1.900, lane=3, width=4, kind="relay_active"),
                SlidePoint(beat=5.0, time_s=2.500, lane=0, width=4, kind="end"),
            ],
        )
        tap_adj = TapNote(beat=3.5, time_s=1.750, lane=6, width=4)  # ek=[J,K], nk=[F,L]

        s_bloom = SlideNote(
            channel=1,
            is_critical=False,
            points=[
                SlidePoint(beat=10.0, time_s=5.000, lane=0, width=4, kind="start"),
                SlidePoint(beat=10.933, time_s=5.4664, lane=4, width=3, kind="end"),
            ],
        )
        tap_outer = TapNote(beat=10.622, time_s=5.3109, lane=6, width=3)  # ek=[J,K], nk=[F]

        ch = Chart(
            music_id="m0417",
            difficulty="expert",
            score_level=27,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=[tap_adj, tap_outer],
            slides=[s_yumeiro, s_bloom],
        )
        plan = compile_6key_plan(ch)
        for a in plan.actions:
            if a.op == "down" and a.reason == "slide_switch" and a.key == 2:  # F(2)
                dt1 = tap_adj.time_s - a.time_s
                self.assertFalse(0.002 < dt1 <= 0.235, f"不应在 {dt1*1000:.1f}ms 前切 F 抢吃 ±1 邻轨 Tap")
                dt2 = tap_outer.time_s - a.time_s
                self.assertFalse(0.002 < dt2 <= 0.235, f"不应在 {dt2*1000:.1f}ms 前切 F 抢吃 215..235ms 外沿 Tap")

    def test_fast_flick_and_right_wide_notes_choose_safe_outer_key_without_grazing(self) -> None:
        # 复刻 yumeiro wonder #114（126.849..127.714）：
        # - 127.137 FLK [8..12) 在 127.281 TAP [4..8) 前应选外侧安全键 L(5) 而非内侧雷区键 K(4)；
        # - 127.425 FLK [6..12) 在 127.570 TAP [4..8) 前应选外侧安全键 L(5)；
        # - 单核心键音符 [3..7) 严禁因未来偏置退化到擦边键 D(1)（ov=1.0），仍应稳选 F(2)（ov=2.0）
        taps = [
            TapNote(beat=2.0, time_s=1.0409, lane=3, width=4, is_flick=True),
            TapNote(beat=2.096, time_s=1.0890, lane=5, width=4, is_flick=True),
            TapNote(beat=2.192, time_s=1.1371, lane=8, width=4, is_flick=True),
            TapNote(beat=2.480, time_s=1.2813, lane=4, width=4),
            TapNote(beat=2.768, time_s=1.4255, lane=6, width=6, is_flick=True),
            TapNote(beat=3.056, time_s=1.5697, lane=4, width=4),
        ]
        ch = Chart(
            music_id="m0300",
            difficulty="expert",
            score_level=29,
            measure_count=10,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps,
            slides=[],
        )
        plan = compile_6key_plan(ch)
        by_t = {round(t_s, 4): k for t_s, k, _ in plan.tap_assignments}
        self.assertEqual(by_t[1.0409], 2, "单核心键 [3..7) 不应退化到擦边键 D(1)")
        self.assertEqual(by_t[1.1371], 5, "右侧宽滑键 [8..12) 在 [4..8) Tap 前应选安全外侧键 L(5)")
        self.assertEqual(by_t[1.4255], 5, "右侧宽滑键 [6..12) 在 [4..8) Tap 前应选安全外侧键 L(5)")

    def test_staggered_10ms_real_notes_never_merge_while_art_fan_holds_still_merge(self) -> None:
        # (1) 复刻 VOICE [EX 26] 10ms 间隔 3 连阶梯滑键：近 25ms 实键避让应分到 3 个独立物理键，0 吞键；
        # (2) 强制单键 10ms 连续两颗独立真音符（width=2 同轨）：严禁 Step 3 合并吞掉后者，仍保留 2 次独立 KeyDown；
        # (3) 复刻 SUPERNOVA 同毫秒（0ms 差）扇形叠放艺术长条：仍合法合并为单次按下，无 <10ms 短按或 <9ms 短间隔
        taps = [
            TapNote(beat=2.00, time_s=1.000, lane=4, width=6, is_flick=True),
            TapNote(beat=2.02, time_s=1.010, lane=6, width=5, is_flick=True),
            TapNote(beat=2.04, time_s=1.020, lane=8, width=4, is_flick=True),
            # 强制单键（仅覆盖 S(0)）的 10ms 独立双真音符
            TapNote(beat=6.00, time_s=3.000, lane=0, width=2, is_flick=True),
            TapNote(beat=6.02, time_s=3.010, lane=0, width=2, is_flick=True),
        ]
        # 4 条同毫秒叠放的艺术扇形长条起手（[0..4)）
        art_slides = [
            SlideNote(
                channel=i,
                is_critical=False,
                points=[
                    SlidePoint(beat=10.0, time_s=5.000, lane=0, width=4, kind="start"),
                    SlidePoint(beat=11.0, time_s=5.500, lane=0, width=4, kind="end"),
                ],
            )
            for i in range(4)
        ]
        ch = Chart(
            music_id="m0727",
            difficulty="expert",
            score_level=26,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps,
            slides=art_slides,
        )
        plan = compile_6key_plan(ch)
        self.assertEqual(plan.stats["merged_real_notes"], 0)
        # VOICE 3 连阶梯：3 个不同键、3 次独立 down
        voice_downs = [a for a in plan.actions if a.op == "down" and 0.995 <= a.time_s <= 1.030]
        self.assertEqual(len(voice_downs), 3)
        self.assertEqual(len({a.key for a in voice_downs}), 3, f"VOICE 10ms 阶梯应分 3 个不同键：{voice_downs}")
        # 强制单键 10ms 双真音符：绝不可合并吞掉，必须保留 2 次独立 down 且间隔 >= 9ms、按下 >= 10ms
        jack_downs = [a for a in plan.actions if a.op == "down" and a.key == 0 and 2.995 <= a.time_s <= 3.040]
        self.assertEqual(len(jack_downs), 2, f"独立真音符绝不可被合并吞掉：{jack_downs}")
        # 全程无 <10ms 按下或 <9ms 抬键间隔（含 SUPERNOVA 同毫秒 4 叠艺术长条）
        down_t: dict[int, float] = {}
        up_t: dict[int, float] = {}
        for a in plan.actions:
            if a.op == "down":
                if a.key in up_t:
                    self.assertGreaterEqual((a.time_s - up_t[a.key]) * 1000.0, 8.9)
                down_t[a.key] = a.time_s
            else:
                self.assertIn(a.key, down_t)
                self.assertGreaterEqual((a.time_s - down_t[a.key]) * 1000.0, 9.9)
                up_t[a.key] = a.time_s

    def test_odd_sublane_boundary_1_2_nk_and_thin_overlap_guard_on_bloom_s106(self) -> None:
        # 复刻 Bloom Again [EX 27] S106 (99.7927 [1..4) ease="in" -> 100.1036 [4..7)) + S107 (100.1036 [7..10)):
        # (1) 奇数边界 l12=7.0 须经 ±1.2 子轨扩展将左侧相邻键 F(2)=[4,6) 纳入 nk，
        #     使 S106 绝不在距 S107 (0.002, 0.235] 内切到 F(2) 抢吃 S107；
        # (2) 提前切入 F(2)（初始重叠仅 ~0.11 子轨）时，旧键 D(1) 须持续覆护直至 F(2) 重叠 >= 1.0 再松手，
        #     绝不在 F(2) 极薄时过早抬起漏接中继，同时在 100.2591 D(1) 单键前提前安全释放
        # 使用 120 BPM（0.5s/拍）严格对齐 beat 与 time_s：S106 2.0000..2.3109, S107 2.3109..2.6218, D tap 2.4664
        s106 = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=4.0, time_s=2.0000, lane=1, width=3, kind="start", ease="in"),
                SlidePoint(beat=4.6218, time_s=2.3109, lane=4, width=3, kind="end"),
            ],
        )
        s107 = SlideNote(
            channel=1,
            is_critical=False,
            points=[
                SlidePoint(beat=4.6218, time_s=2.3109, lane=7, width=3, kind="start", ease="out"),
                SlidePoint(beat=5.2436, time_s=2.6218, lane=4, width=3, kind="end"),
            ],
        )
        tap_d_after = TapNote(beat=4.9328, time_s=2.4664, lane=1, width=4)
        ch = Chart(
            music_id="m0417",
            difficulty="expert",
            score_level=27,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=[tap_d_after],
            slides=[s106, s107],
        )
        plan = compile_6key_plan(ch)
        f_switches = [a for a in plan.actions if a.op == "down" and a.key == 2 and a.reason == "slide_switch"]
        self.assertEqual(len(f_switches), 1, f"S106 应仅产生 1 次 F(2) 换轨：{f_switches}")
        dt_before_s107 = s107.start_time_s - f_switches[0].time_s
        self.assertGreater(dt_before_s107, 0.235, f"S106 F(2) 换轨应距 S107 > 235ms，实际={dt_before_s107*1000:.1f}ms")
        # D(1) 旧键应持续覆护至 F(2) 重叠 >= 1.0（>= 2.18s），且在 2.4664 D 单键前释放
        d_ups = [a for a in plan.actions if a.op == "up" and a.key == 1 and 2.00 <= a.time_s <= 2.46]
        self.assertEqual(len(d_ups), 1)
        self.assertGreaterEqual(d_ups[0].time_s, 2.18, f"旧键 D(1) 过早释放（F 重叠尚不足 1.0）：{d_ups[0]}")
        self.assertLessEqual(d_ups[0].time_s, tap_d_after.time_s - 0.011)

    def test_kingworld_s94_required_tail_switch_and_tiered_presteal_priority(self) -> None:
        # 复刻 KINGWORLD S94（2.000 [0..4) -> 2.250 [8..12)）+ 2.3125 TAP [6..9) + 2.4375 TAP [8..12) 外沿：
        # (1) 旧键 J(3) 盖不到终点 [8..12)，最后 60ms 内换到 L(5) 属必需换键，tail_pen 必须为 0；
        # (2) 0..215ms 精确键 ek (240.0) 严格高于外沿 215..235ms (35.0) 与 nk12 (55.0)，绝不选 K(4) 直撞 2.3125 TAP！
        s94 = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=4.0, time_s=2.000, lane=0, width=4, kind="start"),
                SlidePoint(beat=4.5, time_s=2.250, lane=8, width=4, kind="end"),
            ],
        )
        tap_ek = TapNote(beat=4.625, time_s=2.3125, lane=6, width=3)    # ek=[J,K], nk12=[F]
        tap_outer = TapNote(beat=4.875, time_s=2.4375, lane=8, width=4)  # 距 2.21s 恰为 227.5ms (215..235ms 外沿)
        ch = Chart(
            music_id="m0321",
            difficulty="expert",
            score_level=30,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=[tap_ek, tap_outer],
            slides=[s94],
        )
        plan = compile_6key_plan(ch)
        k_bad = [
            a
            for a in plan.actions
            if a.op == "down" and a.reason == "slide_switch" and a.key == 4 and 0.002 < (tap_ek.time_s - a.time_s) <= 0.215
        ]
        self.assertEqual(k_bad, [], f"S94 不应选 K(4) 在 0..215ms 内直撞 2.3125 TAP：{k_bad}")
        l_ok = [a for a in plan.actions if a.op == "down" and a.reason == "slide_switch" and a.key == 5]
        self.assertTrue(bool(l_ok), f"S94 应切至安全终点键 L(5)：{plan.actions}")

    def test_invariants_flick_end_absorb_tail_inherit_delay_cohit_narrow_and_short_fe(self) -> None:
        from tools.chart_play_lab import audit_chart_invariants

        # (1) Heart&Peace S0 形态：尾滑大长条 F(2) (1.0..5.0s) 中途被交叉滑条的 slide_switch / 桥接键经过，
        #     必须无缝吸收、绝不提前腰斩且无断档！
        s_long_fe = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=2.0, time_s=1.0, lane=4, width=2, kind="start"),
                SlidePoint(beat=10.0, time_s=5.0, lane=4, width=2, kind="flick_end"),
            ],
        )
        s_cross = SlideNote(
            channel=1,
            is_critical=False,
            points=[
                SlidePoint(beat=4.0, time_s=2.0, lane=0, width=2, kind="start"),
                SlidePoint(beat=4.5, time_s=2.25, lane=8, width=2, kind="end"),
            ],
        )
        ch1 = Chart(
            music_id="m0553",
            difficulty="expert",
            score_level=26,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=[],
            slides=[s_long_fe, s_cross],
        )
        pl1 = compile_6key_plan(ch1)
        inv1 = audit_chart_invariants(ch1, pl1)
        self.assertEqual(inv1["a_gaps"], [])
        self.assertEqual(inv1["b_early_chops"], [])
        self.assertEqual(inv1["b_missing_releases"], [])
        self.assertEqual(inv1["d_conflicts"], 0)
        f_acts = [a for a in pl1.actions if a.key == 2]
        self.assertEqual(len(f_acts), 2, f"F(2) 尾滑长条应全程保持 1 对 down/up，实际={f_acts}")
        self.assertAlmostEqual(f_acts[1].time_s, 5.0, places=3)
        self.assertTrue(f_acts[1].is_flick_end)

        # (2) 同键真音符打断活跃尾滑长条：必须保留剩余尾巴并清掉旧段假 is_flick_end，0 断档、0 腰斩
        tap_mid = TapNote(beat=5.0, time_s=2.5, lane=4, width=2)  # 强制落到 F(2)
        ch2 = Chart(
            music_id="m0553",
            difficulty="expert",
            score_level=26,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=[tap_mid],
            slides=[s_long_fe],
        )
        pl2 = compile_6key_plan(ch2)
        inv2 = audit_chart_invariants(ch2, pl2)
        self.assertEqual(inv2["a_gaps"], [])
        self.assertEqual(inv2["b_early_chops"], [])
        self.assertEqual(inv2["b_missing_releases"], [])
        self.assertEqual(inv2["c_missing_or_shifted"], [])
        self.assertEqual(inv2["d_conflicts"], 0)

        # (3) Round and Round S49 形态：滑轨中途离开 D(1) 后又在 Tap 时刻摆回 D(1)，
        #     延迟共击兜底必须校验 [t0, tt] 全程连续覆盖，绝不可在中间挖坑断档！
        s_bend = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=2.0, time_s=1.00, lane=2, width=2, kind="start"),
                SlidePoint(beat=2.2, time_s=1.10, lane=4, width=2, kind="relay_active"),
                SlidePoint(beat=2.5, time_s=1.25, lane=4, width=2, kind="relay_active"),
                SlidePoint(beat=2.6, time_s=1.30, lane=3, width=3, kind="end"),
            ],
        )
        tap_bend = TapNote(beat=2.6, time_s=1.30, lane=4, width=2)
        ch3 = Chart(
            music_id="m0014",
            difficulty="expert",
            score_level=26,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=[tap_bend],
            slides=[s_bend],
        )
        pl3 = compile_6key_plan(ch3)
        inv3 = audit_chart_invariants(ch3, pl3)
        self.assertEqual(inv3["a_gaps"], [], f"延迟共击不应在 [t0, tt] 挖出断档：{inv3}")
        self.assertEqual(inv3["c_missing_or_shifted"], [])

        # (4) Mogu Mogu S83 形态：窄斜滑跨键（keys_for_span(p0) != keys_for_span(p1) 且 shift12 < 2.0）
        #     须按 <=15ms 加密采样，0 断档！
        s_narrow = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=2.0, time_s=1.00, lane=1, width=2, kind="start"),
                SlidePoint(beat=2.42, time_s=1.21, lane=2, width=2, kind="relay_active"),
                SlidePoint(beat=2.84, time_s=1.42, lane=4, width=2, kind="end"),
            ],
        )
        ch4 = Chart(
            music_id="m0017",
            difficulty="expert",
            score_level=25,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=[],
            slides=[s_narrow],
        )
        pl4 = compile_6key_plan(ch4)
        inv4 = audit_chart_invariants(ch4, pl4)
        self.assertEqual(inv4["a_gaps"], [], f"窄斜滑跨键加密采样不应断档：{inv4}")

        # (5) Lethal Dose 19.800s 形态：尾滑终点同毫秒出现宽 Tap，严禁将其合并拉偏真实音符按下时刻 >2ms
        s_short_fe = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=2.0, time_s=1.00, lane=0, width=2, kind="start"),
                SlidePoint(beat=4.0, time_s=2.00, lane=4, width=2, kind="flick_end"),
            ],
        )
        tap_end_same_ms = TapNote(beat=4.0, time_s=2.00, lane=0, width=8)
        ch5 = Chart(
            music_id="m0350",
            difficulty="expert",
            score_level=29,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=[tap_end_same_ms],
            slides=[s_short_fe],
        )
        pl5 = compile_6key_plan(ch5)
        inv5 = audit_chart_invariants(ch5, pl5)
        self.assertEqual(inv5["c_missing_or_shifted"], [], f"尾滑终点同毫秒 Tap 绝不可被拉偏 >5ms：{inv5}")
        self.assertEqual(inv5["b_early_chops"], [])
        self.assertEqual(inv5["b_missing_releases"], [])
        self.assertEqual(inv5["d_conflicts"], 0)

    def test_three_presteal_rules_stacked_cohit_boomerang_and_short_tail_edge(self) -> None:
        """规则 1/2/3 回归：大 X 共击豁免、回旋镖同键续按防重按、无尾滑末端贴边零换轨（含负向保护与 m0349 实谱验证）。"""
        from tools.chart_play_lab import audit_chart_invariants

        # (1) 规则 1：大 X 交叉共击豁免（91.20..92.40 [0..4)->[8..12) 交错右向左 150ms 阶梯单键）
        s_xcross = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=4.0, time_s=2.00, lane=0, width=4, kind="start"),
                SlidePoint(beat=6.4, time_s=3.20, lane=8, width=4, kind="end"),
            ],
        )
        taps_xcross = [
            TapNote(beat=4.0 + i * 0.3, time_s=2.00 + i * 0.15, lane=max(0, 8 - i), width=4)
            for i in range(9)
        ]
        ch_r1 = Chart(
            music_id="m0349_r1",
            difficulty="expert",
            score_level=29,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps_xcross,
            slides=[s_xcross],
        )
        pl_r1 = compile_6key_plan(ch_r1)
        inv_r1 = audit_chart_invariants(ch_r1, pl_r1)
        self.assertEqual(inv_r1["a_gaps"], [])
        self.assertEqual(inv_r1["d_conflicts"], 0)
        # 不应在 2.05..2.30s 空档区提前切 F(2) 抢判 2.15s TAP [7..11)
        early_f_sw = [
            a for a in pl_r1.actions
            if a.op == "down" and a.reason == "slide_switch" and a.key == 2 and 2.02 < a.time_s < 2.25
        ]
        self.assertEqual(early_f_sw, [], f"大 X 交叉应优先共击而非倒退抢判：{early_f_sw}")

        # (2) 规则 2：回旋镖短长条同键续按防重按（[5..9)->[0..4)->[5..9)，100ms 后紧跟 TAP [3..6)）
        s_boom = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=4.0, time_s=2.000, lane=5, width=4, kind="start", ease="out"),
                SlidePoint(beat=4.225, time_s=2.1125, lane=0, width=4, kind="relay_inactive", ease="in"),
                SlidePoint(beat=4.45, time_s=2.225, lane=5, width=4, kind="end"),
            ],
        )
        taps_boom = [
            TapNote(beat=4.45, time_s=2.225, lane=9, width=3),
            TapNote(beat=4.60, time_s=2.300, lane=3, width=3),
        ]
        ch_r2 = Chart(
            music_id="m0349_r2",
            difficulty="expert",
            score_level=29,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps_boom,
            slides=[s_boom],
        )
        pl_r2 = compile_6key_plan(ch_r2)
        inv_r2 = audit_chart_invariants(ch_r2, pl_r2)
        self.assertEqual(inv_r2["a_gaps"], [])
        self.assertEqual(inv_r2["d_conflicts"], 0)
        j_downs = [a for a in pl_r2.actions if a.op == "down" and a.key == 3 and 2.05 < a.time_s < 2.29]
        self.assertEqual(j_downs, [], f"回旋镖长条应持续按住 J(3) 绝不重按抢判：{j_downs}")

        # (3) 规则 3 正向：连续两条 150ms 无尾滑贴边斜条 S29/S30（[3..6)->[6..9)）均全程稳按 F(2) 零切 J(3)
        s29 = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=4.0, time_s=2.00, lane=3, width=3, kind="start"),
                SlidePoint(beat=4.3, time_s=2.15, lane=6, width=3, kind="end"),
            ],
        )
        s30 = SlideNote(
            channel=1,
            is_critical=False,
            points=[
                SlidePoint(beat=4.3, time_s=2.15, lane=3, width=3, kind="start"),
                SlidePoint(beat=4.6, time_s=2.30, lane=6, width=3, kind="end"),
            ],
        )
        s31 = SlideNote(
            channel=2,
            is_critical=False,
            points=[
                SlidePoint(beat=4.6, time_s=2.30, lane=9, width=3, kind="start"),
                SlidePoint(beat=4.9, time_s=2.45, lane=9, width=3, kind="end"),
            ],
        )
        ch_r3 = Chart(
            music_id="m0349_r3",
            difficulty="expert",
            score_level=29,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=[],
            slides=[s29, s30, s31],
        )
        pl_r3 = compile_6key_plan(ch_r3)
        inv_r3 = audit_chart_invariants(ch_r3, pl_r3)
        self.assertEqual(inv_r3["a_gaps"], [])
        self.assertEqual(inv_r3["d_conflicts"], 0)
        j_sw_r3 = [a for a in pl_r3.actions if a.op == "down" and a.key == 3]
        self.assertEqual(j_sw_r3, [], f"连续短贴边无尾滑斜条不应中途切 J(3) 抢判：{j_sw_r3}")

        # (4) 规则 3 负向保护：带 flick_end、或带 relay_active、或边缘间隙 >0.5 子轨绝不误豁免
        s_neg_fe = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=4.0, time_s=2.00, lane=3, width=3, kind="start"),
                SlidePoint(beat=4.3, time_s=2.15, lane=6, width=3, kind="flick_end"),
            ],
        )
        ch_neg_fe = Chart(
            music_id="m_neg_fe",
            difficulty="expert",
            score_level=28,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=[TapNote(beat=4.3, time_s=2.15, lane=3, width=3)],
            slides=[s_neg_fe],
        )
        pl_neg_fe = compile_6key_plan(ch_neg_fe)
        fe_ups = [a for a in pl_neg_fe.actions if a.op == "up" and a.is_flick_end]
        self.assertEqual(len(fe_ups), 1)
        self.assertIn(fe_ups[0].key, (3, 4), "带尾滑终点必须真实切到覆盖 [6..9) 的键")

        s_neg_gap = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=4.0, time_s=2.00, lane=2, width=3, kind="start"),
                SlidePoint(beat=4.3, time_s=2.15, lane=7, width=3, kind="end"),
            ],
        )
        ch_neg_gap = Chart(
            music_id="m_neg_gap",
            difficulty="expert",
            score_level=28,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=[TapNote(beat=4.3, time_s=2.15, lane=3, width=3)],
            slides=[s_neg_gap],
        )
        pl_neg_gap = compile_6key_plan(ch_neg_gap)
        end_keys_gap = {a.key for a in pl_neg_gap.actions if a.op == "up" and a.reason == "hold_end" and a.time_s >= 2.15}
        self.assertTrue(end_keys_gap & {3, 4}, f"边缘间隙 >0.5 子轨绝不可跳过末端换轨：{end_keys_gap}")

        # (5) 真实缓存谱面 Grave of Halo [EX 29] (m0349) 端到端校验（如本地已缓存）
        m0349_path = Path("data/charts/m0349_expert.sus")
        if m0349_path.is_file():
            ch_real = parse_holodori_sus(m0349_path.read_text("utf-8"), music_id="m0349", difficulty="expert")
            pl_real = compile_6key_plan(ch_real)
            inv_real = audit_chart_invariants(ch_real, pl_real)
            self.assertEqual(inv_real["a_gaps"], [])
            self.assertEqual(inv_real["b_early_chops"], [])
            self.assertEqual(inv_real["d_conflicts"], 0)
            hits_real = [
                (
                    tp.time_s,
                    set(keys_for_span(float(tp.lane), float(tp.right))),
                    set(keys_for_span(max(0.0, float(tp.lane) - 1.2), min(12.0, float(tp.right) + 1.2))),
                )
                for tp in ch_real.taps
                if not tp.is_damage
            ] + [
                (
                    s.start_time_s,
                    set(keys_for_span(float(s.start.lane), float(s.start.right))),
                    set(keys_for_span(max(0.0, float(s.start.lane) - 1.2), min(12.0, float(s.start.right) + 1.2))),
                )
                for s in ch_real.slides
            ]
            steals_real = [
                (a.time_s, a.key)
                for a in pl_real.actions
                if a.op == "down"
                and a.reason == "slide_switch"
                and any(22.0 <= (ht - a.time_s) * 1000.0 <= 180.0 and (a.key in ek or a.key in nk) for ht, ek, nk in hits_real)
            ]
            self.assertEqual(steals_real, [], f"Grave of Halo m0349 全部 22..180ms 换轨抢判应归零：{steals_real}")


class TestVisualSyncAndChartPlayer(unittest.TestCase):
    def _synth_chart(self) -> Chart:
        taps = [TapNote(beat=float(2 * (i + 1)), time_s=1.0 + i * 0.8, lane=(i % 6) * 2, width=2) for i in range(20)]
        return Chart(
            music_id="m0002",
            difficulty="hard",
            score_level=20,
            measure_count=30,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps,
            slides=[],
        )

    def test_visual_sync_first_beat_lock_and_pll_drift_tracking(self) -> None:
        ch = self._synth_chart()
        judge_y = 668.0
        y_mid = 573.0
        y_bot = 638.0
        v_px_ms = 1.68
        sync = VisualSync(
            ch,
            judge_y=judge_y,
            y_mid=y_mid,
            y_bot=y_bot,
            init_v_px_ms=v_px_ms,
            height_px=829,
        )
        # 按 125 FPS（8ms/帧）合成完整下落过程，并注入真实长曲级缓慢时钟漂移（+0.25ms/note，累计 +5ms）
        true_t0_base = 5.0
        t = 4.5
        while t <= 23.0:
            metrics = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
            for idx, tp in enumerate(ch.taps):
                drift_s = idx * 0.00025  # 累计 +4.75ms 漂移
                t_arrive_true = true_t0_base + drift_s + tp.time_s
                # 反向推算底沿 bar_bot_y：在 t_arrive_true - dt_ref_s 时刻穿过 y_ref
                dt_to_cross = (t_arrive_true - sync.dt_ref_s) - t
                bot_y = sync.y_ref - dt_to_cross * (v_px_ms * 1000.0)
                if y_mid + 4.0 <= bot_y <= y_bot - 1.0:
                    lane = tp.lane // 2
                    metrics[lane] = _LaneAnalysis(
                        head_score=210.0,
                        head_ok=True,
                        bar_center_y=bot_y - 12.0,
                        bar_bot_y=bot_y,
                        unclipped=True,
                    )
            sync.feed_frame(t, metrics)
            t += 0.008

        self.assertTrue(sync.state.locked)
        self.assertTrue(sync.state.confirmed)
        # 首拍锁定误差应 <= 1.5ms（合成零噪声下亚帧插值接近 0.0ms）
        self.assertLess(abs(sync.state.lock_t0_initial - true_t0_base) * 1000.0, 2.0)
        # PLL 应正向追踪到末段的漂移且单次步长不超 1.5ms
        self.assertGreater(sync.state.t0, sync.state.lock_t0_initial)
        for m in sync.matches:
            self.assertLessEqual(abs(m.applied_adj_ms), 1.51)
        summ = sync.summary()
        self.assertLess(float(summ["abs_err_p50_ms"]), 1.5)

    def test_visual_sync_false_lock_auto_reset(self) -> None:
        ch = self._synth_chart()
        sync = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829)
        # 在 t=1.000s 注入一次落在第 1 颗音符轨道（lane 0）的虚假过线闪光，触发预锁
        m1 = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
        m1[0] = _LaneAnalysis(head_score=200.0, head_ok=True, bar_center_y=590.0, bar_bot_y=sync.y_ref - 6.0)
        sync.feed_frame(1.000, m1)
        m2 = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
        m2[0] = _LaneAnalysis(head_score=200.0, head_ok=True, bar_center_y=605.0, bar_bot_y=sync.y_ref + 7.0)
        sync.feed_frame(1.008, m2)
        self.assertTrue(sync.state.locked)
        self.assertFalse(sync.state.confirmed)

        # 随后无第 2 音符确认，推进时间越过第 2 簇 +0.25s，应自动回退解锁
        empty = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
        sync.feed_frame(2.50, empty)
        self.assertFalse(sync.state.locked)
        self.assertEqual(sync.state.false_locks_reset, 1)

    def test_visual_sync_half_speed_intro_lock(self) -> None:
        # 复刻六兆年 EXPERT 30 的 0.5x #NMS 慢速开头，验证 VisualSync 自动按 1/0.5 倍换算 dt_ref 且锁定误差 < 2ms
        taps = [TapNote(beat=float(i + 2), time_s=1.0 + i * 0.6, lane=(i % 6) * 2, width=2) for i in range(6)]
        ch = Chart(
            music_id="m0303",
            difficulty="expert",
            score_level=30,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=100.0,
            bpms=[BpmPoint(beat=0.0, bpm=100.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=0.5, time_s=0.0), SpeedPoint(beat=10.0, multiplier=1.0, time_s=6.0)],
            taps=taps,
            slides=[],
        )
        v_nom = 1.68
        sync = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=v_nom, height_px=829)
        true_t0 = 4.0
        t = 3.5
        while t <= 9.0:
            metrics = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
            for tp in ch.taps:
                v_eff = v_nom * 0.5
                dt_ref_eff = sync.dt_ref_s / 0.5
                dt_to_cross = (true_t0 + tp.time_s - dt_ref_eff) - t
                bot_y = sync.y_ref - dt_to_cross * (v_eff * 1000.0)
                if 577.0 <= bot_y <= 637.0:
                    metrics[tp.lane // 2] = _LaneAnalysis(
                        head_score=200.0,
                        head_ok=True,
                        bar_center_y=bot_y - 12.0,
                        bar_bot_y=bot_y,
                        unclipped=True,
                    )
            sync.feed_frame(t, metrics)
            t += 0.008
        self.assertTrue(sync.state.locked)
        self.assertTrue(sync.state.confirmed)
        self.assertLess(abs(sync.state.lock_t0_initial - true_t0) * 1000.0, 2.0)

    def test_visual_sync_warmup_fallback_prelock_and_fast_preempt_heal(self) -> None:
        ch = self._synth_chart()  # notes at 1.0(L0), 1.8(L1), 2.6(L2), ...
        sync = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829, warmup_s=0.20)

        # 1) 刚进入 HUD 后 200ms 基线预热期内的高光闪光噪点绝不触发假预锁
        sync.mark_armed(1.000)
        for tf, by in ((1.050, sync.y_ref - 6.0), (1.058, sync.y_ref + 6.0)):
            m = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
            m[0] = _LaneAnalysis(head_score=240.0, head_ok=True, bar_center_y=by - 10.0, bar_bot_y=by)
            sync.feed_frame(tf, m)
        self.assertFalse(sync.state.locked, "预热期 200ms 内的开场闪光不应触发预锁")

        # 2) 高置信度非插值保底首拍（interpolated=False, samples>=2, score>=175）应允许安全预锁，
        #    并在第 2 颗亚帧插值音符到来时被精校替换
        sync.reset()
        true_t0 = 5.0
        t_first_cross = true_t0 + 1.0 - sync.dt_ref_s
        # 在 y_ref 上方 12px -> 4px 下落两帧后突然单帧消失（不跨 y_ref，走 _build_fallback_obs）
        for dt_f, dy in ((-0.008, -12.0), (0.0, -4.0)):
            m = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
            by = sync.y_ref + dy
            m[0] = _LaneAnalysis(head_score=210.0, head_ok=True, bar_center_y=by - 10.0, bar_bot_y=by)
            sync.feed_frame(t_first_cross + dt_f, m)
        sync.feed_frame(t_first_cross + 0.008, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])
        self.assertTrue(sync.state.locked, "高置信度保底首拍应触发预锁避免漏开头键")
        self.assertGreater(sync.state.first_lock_lead_ms, 0.0)

        # 3) 误预锁后在超时前收到强多点冲突簇（>=2 个不同早期簇一致），不等超时立即抢占纠偏 t0
        # 构造前两簇间隔 0.4s 的短间隔谱面：假预锁 t0_wrong ≈ 0.05（second_t+0.12 ≈ 1.57），
        # 真实曲目 t0_real = 0.25 在 1.20s 和 1.60s... 更紧凑地设 t0_real = 0.12（1.07s 与 1.47s 均早于超时 1.57s）
        taps_fast = [TapNote(beat=float(i + 2), time_s=1.0 + i * 0.4, lane=(i % 6) * 2, width=2) for i in range(6)]
        ch_fast = Chart(
            music_id="m0003",
            difficulty="hard",
            score_level=20,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=150.0,
            bpms=[BpmPoint(beat=0.0, bpm=150.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps_fast,
            slides=[],
        )
        sync2 = VisualSync(ch_fast, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829)
        for tf, by in ((1.000, sync2.y_ref - 6.0), (1.008, sync2.y_ref + 7.0)):
            m = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
            m[0] = _LaneAnalysis(head_score=200.0, head_ok=True, bar_center_y=by - 10.0, bar_bot_y=by)
            sync2.feed_frame(tf, m)
        sync2.feed_frame(1.016, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])
        self.assertTrue(sync2.state.locked)
        self.assertFalse(sync2.state.confirmed)

        # 真实曲目从 t0_real = 0.12 开始（簇 0 过线 1.07s、簇 1 过线 1.47s，均早于假预锁超时 1.57s）
        t0_real = 0.12
        for ct, lane in ((1.0, 0), (1.4, 1)):
            tc = t0_real + ct - sync2.dt_ref_s
            for dt_f, dy in ((-0.004, -6.7), (0.004, 6.7)):
                m = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
                by = sync2.y_ref + dy
                m[lane] = _LaneAnalysis(head_score=220.0, head_ok=True, bar_center_y=by - 10.0, bar_bot_y=by)
                sync2.feed_frame(tc + dt_f, m)
            sync2.feed_frame(tc + 0.012, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])
        self.assertTrue(sync2.state.confirmed, "强多点冲突簇应不等超时立即抢占纠偏并确认锁定")
        self.assertEqual(sync2.state.false_locks_reset, 1)
        self.assertLess(abs(sync2.state.t0 - t0_real) * 1000.0, 3.0)
        self.assertIn("first_lock_lead_ms", sync2.summary())

    def test_we_are_gamers_opening_hold_does_not_false_kill_provisional_lock(self) -> None:
        # 复刻 We are GAMERS!!!!：首音符为展开宽长条（1.3636..2.10s），第 2 簇在 2.7273s（间隔 1.36s > 0.85s），
        # 长条滑行自身在 1.50..2.10s 产生多条观测绝不可触发误杀回退！
        sl = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=2.7272, time_s=1.3636, lane=5, width=2, kind="start"),
                SlidePoint(beat=3.196, time_s=1.598, lane=0, width=12, kind="relay_inactive"),
                SlidePoint(beat=4.200, time_s=2.100, lane=0, width=12, kind="end"),
            ],
        )
        taps = [
            TapNote(beat=5.4546, time_s=2.7273, lane=2, width=8, is_flick=True),
            TapNote(beat=9.5454, time_s=4.7727, lane=6, width=3),
        ]
        ch = Chart(
            music_id="m0342",
            difficulty="expert",
            score_level=26,
            measure_count=20,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps,
            slides=[sl],
        )
        sync = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829)
        t0_true = 3.0

        def _cross(t_chart: float, lane: int, *, is_hold: bool = False) -> None:
            tc = t0_true + t_chart - sync.dt_ref_s
            for dt_f, dy in ((-0.004, -6.7), (0.004, 6.7)):
                m = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
                by = sync.y_ref + dy
                m[lane] = _LaneAnalysis(
                    head_score=220.0, head_ok=True, bar_center_y=by - 10.0, bar_bot_y=by, is_green_head=is_hold
                )
                sync.feed_frame(tc + dt_f, m)
            sync.feed_frame(tc + 0.012, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])

        # 1) 首颗长条起手预锁（lane 2 或 3 均在 [5,7) 内）
        _cross(1.3636, 2, is_hold=True)
        self.assertTrue(sync.state.locked)
        self.assertFalse(sync.state.confirmed)

        # 2) 长条展开期间（1.55 / 1.75 / 1.95s）外侧轨道出现多条长条残影/高光观测，绝不误杀预锁
        for t_glow, glane in ((1.55, 0), (1.75, 5), (1.95, 1), (2.05, 4)):
            _cross(t_glow, glane, is_hold=False)
        self.assertTrue(sync.state.locked, "活跃长条期间观测不应误杀正常预锁")
        self.assertEqual(sync.state.false_locks_reset, 0)

        # 3) 第 2 簇（2.7273）与第 3 簇（4.7727）正常确认锁定
        _cross(2.7273, 2)
        _cross(4.7727, 3)
        self.assertTrue(sync.state.confirmed)
        self.assertEqual(sync.state.false_locks_reset, 0)
        self.assertLess(abs(sync.state.t0 - t0_true) * 1000.0, 2.0)

    def test_kingworld_periodic_trill_no_wrong_phase_and_lost_sync_recovery(self) -> None:
        # 复刻 KINGWORLD [EX 30]：0.500..0.9375s 16Hz J-F 周期交互 + 1.000s 全屏破缺和弦，
        # 验证周期段打平时不永久错锁相位、破缺和弦到达后精确确认，以及 Lost-Sync Recovery & 指针重定位
        taps = [
            TapNote(beat=1.0 + i * 0.125, time_s=0.5 + i * 0.0625, lane=6 if i % 2 == 0 else 4, width=2)
            for i in range(8)
        ]
        # 1.000s 破缺和弦 + 后续多轨非周期音符（用于验证 Lost-Sync Recovery）
        taps.append(TapNote(beat=2.0, time_s=1.0, lane=0, width=8, is_flick=True))
        taps.append(TapNote(beat=2.0, time_s=1.0, lane=8, width=4))
        for i in range(16):
            taps.append(
                TapNote(
                    beat=4.0 + i * 0.7,
                    time_s=2.0 + i * 0.35 + (0.04 if i % 3 == 0 else 0.0),
                    lane=((i * 2 + (i // 3)) % 6) * 2,
                    width=2,
                )
            )
        ch = Chart(
            music_id="m0321",
            difficulty="expert",
            score_level=30,
            measure_count=30,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps,
            slides=[],
        )
        sync = VisualSync(
            ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829, provisional_lock=False
        )
        t0_true = 4.0

        def _feed_obs(s_obj: VisualSync, t_chart: float, lane: int, t0_ref: float) -> None:
            tc = t0_ref + t_chart - s_obj.dt_ref_s
            for dt_f, dy in ((-0.004, -6.7), (0.004, 6.7)):
                m = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
                by = s_obj.y_ref + dy
                m[lane] = _LaneAnalysis(head_score=220.0, head_ok=True, bar_center_y=by - 10.0, bar_bot_y=by)
                s_obj.feed_frame(tc + dt_f, m)
            s_obj.feed_frame(tc + 0.012, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])

        # 1) 仅喂周期段同轨点 [0, 6]（0.500 J 与 0.875 J）与周期交互点，多相位打平时绝不盲锁 confirmed
        _feed_obs(sync, 0.500, 3, t0_true)
        _feed_obs(sync, 0.5625, 2, t0_true)
        _feed_obs(sync, 0.625, 3, t0_true)
        self.assertFalse(sync.state.confirmed, "纯周期交互段多相位打平时不应永久错锁 confirmed")

        # 2) 1.000s 破缺和弦（lane 0 & lane 5）到达，立即打破相位对称并唯一精确锁定 t0_true
        _feed_obs(sync, 1.000, 0, t0_true)
        self.assertTrue(sync.state.confirmed)
        self.assertLess(abs(sync.state.t0 - t0_true) * 1000.0, 2.0)

        # 3) Lost-Sync Recovery：强行将已确认的 t0 偏移 +0.50s，喂入后续 12 颗真实多轨观测应自动拉回 t0_true
        sync.state.t0 = t0_true + 0.50
        for tp in ch.taps[10:22]:
            _feed_obs(sync, tp.time_s, tp.lane // 2, t0_true)
        self.assertGreaterEqual(sync.state.lost_sync_recoveries, 1)
        self.assertLess(abs(sync.state.t0 - t0_true) * 1000.0, 3.0)

        # 4) 验证 _ChartDispatchWorker 在 |Δt0| >= 45ms 大跳变时释放残留按键并精确重定位 _next_idx
        ops: list[tuple[str, int]] = []

        class _MockKb:
            is_keyboard_lanes = True

            def down(self, f: int, x: int, y: int) -> None:
                ops.append(("down", f))

            def move(self, f: int, x: int, y: int) -> None:
                pass

            def up(self, f: int) -> None:
                ops.append(("up", f))

            def release_all(self) -> None:
                ops.append(("release_all", -1))

        plan = compile_6key_plan(ch)
        worker = _ChartDispatchWorker(
            plan, _MockKb(), [100, 200, 300, 400, 500, 600], 600, frame_height=720  # type: ignore[arg-type]
        )
        try:
            from holodreams_auto.player.clock import now as clk_now

            t_now = clk_now()
            # 初始锁定在一个较早的错误 t0（导致 _next_idx 跳过前面一些音符）
            worker.update_clock(locked=True, t0=t_now - 2.0)
            idx_before = worker._next_idx
            self.assertGreater(idx_before, 0)
            # 抢占纠偏到正确的较晚 t0（|Δt0| = 1.5s >= 0.045s），指针必须回调至开头未过期音符
            worker.update_clock(locked=True, t0=t_now - 0.5)
            self.assertLess(worker._next_idx, idx_before)
        finally:
            worker.stop_and_join()

    def test_nms_zero_and_extreme_speed_freezes_pll_velocity_and_recovery(self) -> None:
        # 复刻 #NMS = 0.0 骤停与 9999.0 瞬移谱面：变速冻结区（非 1.0x 或距跳变 ±1.2s）内严禁拉歪 PLL 与 v_px_ms
        taps = [TapNote(beat=float(i + 2), time_s=1.0 + i * 0.5, lane=(i % 6) * 2, width=2) for i in range(24)]
        ch = Chart(
            music_id="m0350",
            difficulty="expert",
            score_level=29,
            measure_count=30,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[
                SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0),
                SpeedPoint(beat=10.0, multiplier=0.0, time_s=5.0),
                SpeedPoint(beat=13.0, multiplier=9999.0, time_s=6.5),
                SpeedPoint(beat=13.2, multiplier=1.0, time_s=6.6),
            ],
            taps=taps,
            slides=[],
        )
        sync = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829)
        t0_true = 2.0
        sync.state.locked = True
        sync.state.confirmed = True
        sync.state.t0 = t0_true
        sync.state.lock_t0_initial = t0_true
        v_before = sync.v_px_ms

        # 在 chart_t ∈ [4.0, 7.5]（覆盖 5.0 骤停前 1.0s、0.0 骤停、9999x 瞬移及 6.6 后 0.9s）注入 15ms 抖动观测
        for tp in taps:
            if 4.0 <= tp.time_s <= 7.5:
                tc = t0_true + tp.time_s + 0.015 - sync.dt_ref_s
                for dt_f, dy in ((-0.005, -6.0), (0.005, 6.0)):
                    m = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
                    by = sync.y_ref + dy
                    m[tp.lane // 2] = _LaneAnalysis(head_score=220.0, head_ok=True, bar_center_y=by - 10.0, bar_bot_y=by)
                    sync.feed_frame(tc + dt_f, m)
                sync.feed_frame(tc + 0.015, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])

        self.assertEqual(sync.state.pll_updates, 0, "#NMS 骤停/瞬移冻结区内不应执行 PLL 更新")
        self.assertAlmostEqual(sync.state.t0, t0_true, places=6)
        self.assertAlmostEqual(sync.v_px_ms, v_before, places=6)
        self.assertEqual(sync.state.lost_sync_recoveries, 0)

    def test_high_bpm_confirm_beyond_early8_and_block_midsong_preempt(self) -> None:
        # 复刻 KINGWORLD [EX 30] 240 BPM：前 8 簇仅覆盖 0.500..0.9375s（0.43s），
        # 验证：(1) 仅在前 8 簇命中 2 颗、第 3 颗在 1.25s（第 8 簇之后）到达时立即晋升 confirmed=True 并开启 PLL；
        #       (2) 越过全部 18 个早期簇后仍可通过全谱索引确认；
        #       (3) 第 76 秒曲中段与开局簇同节奏的失配观测绝不可触发 +72s 跳回第 0 秒误抢占！
        taps: list[TapNote] = [
            TapNote(beat=1.0 + i * 0.125, time_s=0.500 + i * 0.0625, lane=6 if i % 2 == 0 else 4, width=2)
            for i in range(8)
        ]
        # clusters 8..17 覆盖 1.000..2.125s（含 1.25s lane 2）
        for idx, (ts, ln) in enumerate(
            [
                (1.000, 0),
                (1.125, 6),
                (1.250, 4),
                (1.375, 0),
                (1.500, 2),
                (1.625, 4),
                (1.750, 8),
                (1.875, 10),
                (2.000, 2),
                (2.125, 6),
            ]
        ):
            taps.append(TapNote(beat=2.0 + idx * 0.25, time_s=ts, lane=ln, width=2))
        # 越过全部 18 个早期簇后的全谱孤立音符（5.0s..7.0s）
        for idx in range(6):
            taps.append(TapNote(beat=10.0 + idx, time_s=5.0 + idx * 0.4, lane=((idx + 1) % 6) * 2, width=2))
        ch = Chart(
            music_id="m0321",
            difficulty="expert",
            score_level=30,
            measure_count=120,
            wave_offset_s=0.0,
            base_bpm=240.0,
            bpms=[BpmPoint(beat=0.0, bpm=240.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps,
            slides=[],
        )

        def _cross(s_obj: VisualSync, t_arrive_abs: float, lane: int) -> None:
            tc = t_arrive_abs - s_obj.dt_ref_s
            for dt_f, dy in ((-0.004, -6.7), (0.004, 6.7)):
                m = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
                by = s_obj.y_ref + dy
                m[lane] = _LaneAnalysis(head_score=220.0, head_ok=True, bar_center_y=by - 10.0, bar_bot_y=by)
                s_obj.feed_frame(tc + dt_f, m)
            s_obj.feed_frame(tc + 0.012, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])

        # (1) 仅在前 0.43s 命中 2 颗（0.500 J、0.625 J），第 3 颗在 1.250s（第 8 簇之后）到达 -> 立即 confirmed=True 且 PLL 生效
        sync1 = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829)
        t0_true = 10.0
        _cross(sync1, t0_true + 0.500, 3)
        _cross(sync1, t0_true + 0.625, 3)
        self.assertTrue(sync1.state.locked)
        self.assertFalse(sync1.state.confirmed)
        _cross(sync1, t0_true + 1.250, 2)
        self.assertTrue(sync1.state.confirmed, "第 3 颗音符在 1.25s（第 8 簇之后）到达应立即晋升 confirmed=True")
        self.assertEqual(sync1.state.false_locks_reset, 0)
        # 后续孤立音符注入 +4ms 漂移，验证正常进入 PLL 追踪
        for idx in range(5):
            tp = taps[18 + idx]
            _cross(sync1, t0_true + tp.time_s + 0.004, tp.lane // 2)
        self.assertGreaterEqual(sync1.state.pll_updates, 2, "确认后应正常开启 PLL 漂移追踪")

        # (2) 越过全部 18 个早期簇后，第 3 颗在 5.0s 到达仍通过全谱 _lane_onset_times 立即确认
        sync2 = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829)
        _cross(sync2, t0_true + 0.500, 3)
        _cross(sync2, t0_true + 0.625, 3)
        self.assertFalse(sync2.state.confirmed)
        _cross(sync2, t0_true + 5.000, 1)
        self.assertTrue(sync2.state.confirmed, "越过全部早期簇后应通过全谱轨道索引立即确认")
        self.assertEqual(sync2.state.false_locks_reset, 0)

        # (3) 第 76 秒曲中段喂入与开局 clusters=[0, 4, 8, 11] 完全同偏移/同轨的失配观测，绝不可触发 +72s 抢占跳回第 0 秒！
        sync3 = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829)
        _cross(sync3, t0_true + 0.500, 3)
        _cross(sync3, t0_true + 0.625, 3)
        self.assertFalse(sync3.state.confirmed)
        fake_t0_mid = t0_true + 72.6
        for cid in (0, 4, 8, 11):
            ct, ckeys, _ = sync3._early_clusters[cid]
            _cross(sync3, fake_t0_mid + ct, min(ckeys))
        self.assertEqual(sync3.state.false_locks_reset, 0, "曲中段观测绝不可触发开局多簇误抢占")
        self.assertLess(abs(sync3.state.t0 - t0_true), 0.01, "t0 绝不可向后跳 +72.6s")

    def test_high_bpm_narrow_opening_timeout_window_and_post_reset_no_periodic_relock(self) -> None:
        # 复刻 KINGWORLD [EX 30] 240 BPM（second_t - first_t = 62.5ms）：
        # (1) 第 1 颗 0.500s 精准预锁，第 2~6 颗窄键 0.5625..0.8125s 视觉全部漏检，直到 1.000s 宽滑键+双押才到达；
        #     验证绝不在 t=0.72s 误回退，在 1.000s 处平滑确认锁定（false_locks_reset==0, |err|<5ms）；
        # (2) 歌曲已开演后若触发回退（近 0.45s 内已有真实音符流），紧接着第 7 颗 0.875s 同轨 J 落下时，
        #     绝不单点复锁成慢 +0.375s，而是等破缺音符由多点一致直接锁准真 t0；
        # (3) 若仅是开场空轨提前 1.5s 的孤立闪光误预锁，回退后下一颗真第 1 颗仍允许正常单点预锁。
        taps: list[TapNote] = [
            TapNote(beat=1.0 + i * 0.125, time_s=0.500 + i * 0.0625, lane=6 if i % 2 == 0 else 4, width=2)
            for i in range(8)
        ]
        # 1.000s 8 宽粉滑键 + 4 宽单键破缺双押 + 后续单键
        taps.append(TapNote(beat=2.0, time_s=1.000, lane=0, width=8, is_flick=True))
        taps.append(TapNote(beat=2.0, time_s=1.000, lane=8, width=4))
        taps.append(TapNote(beat=2.25, time_s=1.125, lane=6, width=4))
        taps.append(TapNote(beat=2.50, time_s=1.250, lane=4, width=4))
        ch = Chart(
            music_id="m0321",
            difficulty="expert",
            score_level=30,
            measure_count=40,
            wave_offset_s=0.0,
            base_bpm=240.0,
            bpms=[BpmPoint(beat=0.0, bpm=240.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps,
            slides=[],
        )

        def _cross(s_obj: VisualSync, t_arrive_abs: float, lanes: tuple[int, ...]) -> None:
            tc = t_arrive_abs - s_obj.dt_ref_s
            for dt_f, dy in ((-0.004, -6.7), (0.004, 6.7)):
                m = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
                by = s_obj.y_ref + dy
                for ln in lanes:
                    m[ln] = _LaneAnalysis(head_score=220.0, head_ok=True, bar_center_y=by - 10.0, bar_bot_y=by)
                s_obj.feed_frame(tc + dt_f, m)
            s_obj.feed_frame(tc + 0.012, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])

        # (1) 第 2~6 颗窄键全漏检，推进空帧过 0.72s / 0.90s，绝不误杀预锁，1.000s 双押平滑确认
        sync1 = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829)
        t0_true = 10.0
        _cross(sync1, t0_true + 0.500, (3,))
        self.assertTrue(sync1.state.locked)
        self.assertFalse(sync1.state.confirmed)
        for t_empty in (0.65, 0.72, 0.80, 0.90):
            sync1.feed_frame(t0_true + t_empty, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])
        self.assertTrue(sync1.state.locked, "240 BPM 极速开局在 t=0.72..0.90s 绝不可误回退正确预锁")
        self.assertEqual(sync1.state.false_locks_reset, 0)
        # 1.000s 宽滑键 + 双押同时被捕获（lane 0 与 lane 5），立即确认锁定
        _cross(sync1, t0_true + 1.000, (0, 5))
        self.assertTrue(sync1.state.confirmed, "1.000s 宽双押到达后应立即平滑确认锁定")
        self.assertEqual(sync1.state.false_locks_reset, 0)
        self.assertLess(abs(sync1.state.t0 - t0_true) * 1000.0, 5.0)

        # (2) 歌曲已开演后发生超时回退（近 0.45s 内已有真实下落音符），第 7 颗 0.875s J 绝不可再被单点锁慢 +0.375s
        sync2 = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829)
        # 提前 0.35s 的轻微误预锁（timeout_t ≈ t0_true + 0.15 + 0.65 = t0_true + 0.80s）
        _cross(sync2, t0_true + 0.150, (3,))
        self.assertTrue(sync2.state.locked)
        # 歌曲已开演，0.6875s 出现真实音符（与误预锁冲突，但单点不足以多点抢占）
        _cross(sync2, t0_true + 0.6875, (2,))
        # t = t0_true + 0.82s 超过误预锁超时底线，且距 0.6875s 仅 ~0.18s <= 0.45s -> 触发回退并临时禁用单点预锁
        sync2.feed_frame(t0_true + 0.820, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])
        self.assertFalse(sync2.state.locked)
        self.assertEqual(sync2.state.false_locks_reset, 1)
        # 紧接着第 7 颗 0.875s 同轨 J 落下：绝不可单点复锁成 t0_true + 0.375！
        _cross(sync2, t0_true + 0.875, (3,))
        self.assertFalse(
            sync2.state.locked and abs(sync2.state.t0 - (t0_true + 0.375)) < 0.05,
            "歌曲已开演回退后，绝不可把第 7 颗 0.875s 周期键单点误锁成慢 +0.375s",
        )
        # 随后 1.000s 破缺双押到达，应由 _find_multi_cluster_lock 直接锁准真 t0_true
        _cross(sync2, t0_true + 1.000, (0, 5))
        self.assertTrue(sync2.state.confirmed)
        self.assertLess(abs(sync2.state.t0 - t0_true) * 1000.0, 5.0)

        # (3) 开场空轨提前 1.5s 的孤立闪光误预锁：回退后无近期音符流，真第 1 颗仍允许正常单点预锁
        sync3 = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829)
        _cross(sync3, t0_true - 1.500, (3,))
        self.assertTrue(sync3.state.locked)
        sync3.feed_frame(t0_true - 0.700, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])
        self.assertFalse(sync3.state.locked)
        self.assertEqual(sync3.state.false_locks_reset, 1)
        _cross(sync3, t0_true + 0.500, (3,))
        self.assertTrue(sync3.state.locked, "空轨孤立闪光回退后，真第 1 颗音符仍应允许单点预锁")
        self.assertLess(abs(sync3.state.t0 - t0_true) * 1000.0, 5.0)

    def test_single_char_titles_and_supernova_safe_timings_and_relay_counts(self) -> None:
        # 1) 单字日文官方曲名（'唱' / 'ぽ'）精确匹配，绝不误匹配单字母或子串
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            songs = {
                "m0042": {"music_id": "m0042", "titles": {"jpn": "ぽ", "eng": "Po"}, "difficulties": {"expert": {"level": 24}}},
                "m0086": {"music_id": "m0086", "titles": {"jpn": "唱", "chs": "唱"}, "difficulties": {"expert": {"level": 26}}},
                "m0900": {"music_id": "m0900", "titles": {"chs": "唱歌"}, "difficulties": {"expert": {"level": 20}}},
            }
            (cache / "song_index.json").write_text(
                json.dumps({"version": 1, "count": 3, "songs": songs}, ensure_ascii=False), encoding="utf-8"
            )
            h_po = resolve_song("ぽ", "expert", cache_dir=cache, auto_fetch=False)
            h_show = resolve_song("唱", "expert", cache_dir=cache, auto_fetch=False)
            self.assertIsNotNone(h_po)
            self.assertIsNotNone(h_show)
            assert h_po is not None and h_show is not None
            self.assertEqual(h_po[0], "m0042")
            self.assertEqual(h_show[0], "m0086")
            self.assertIsNone(resolve_song("歌", "expert", cache_dir=cache, auto_fetch=False))
            self.assertIsNone(resolve_song("a", "expert", cache_dir=cache, auto_fetch=False))
            self.assertIsNone(resolve_song("门", "expert", cache_dir=cache, auto_fetch=False))

        # 2) 若本机存在 SUPERNOVA / TAKO / m0341 / m0549 缓存谱面，校验无 <9ms 间隔、<10ms 按下与精确物量
        charts_dir = Path(__file__).resolve().parents[1] / "data" / "charts"
        for mid in ("m0184", "m0408", "m0350"):
            if (charts_dir / f"{mid}_expert.sus").exists():
                from holodreams_auto.player.chart import load_chart

                ch = load_chart(mid, "expert", cache_dir=charts_dir, auto_fetch=False)
                plan = compile_6key_plan(ch)
                down_t: dict[int, float] = {}
                up_t: dict[int, float] = {}
                for a in plan.actions:
                    if a.op == "down":
                        if a.key in up_t:
                            self.assertGreaterEqual((a.time_s - up_t[a.key]) * 1000.0, 8.9, f"{mid} 存在过短抬键间隔")
                        down_t[a.key] = a.time_s
                    else:
                        self.assertIn(a.key, down_t)
                        self.assertGreaterEqual((a.time_s - down_t[a.key]) * 1000.0, 9.9, f"{mid} 存在过短按下时长")
                        up_t[a.key] = a.time_s

        for mid in ("m0341", "m0549"):
            if (charts_dir / f"{mid}_expert.sus").exists():
                from holodreams_auto.player.chart import load_chart

                ch = load_chart(mid, "expert", cache_dir=charts_dir, auto_fetch=False)
                self.assertEqual(ch.computed_note_count, ch.header_fc_count, f"{mid} 物量应与官方严格一致")

    def test_chart_player_clean_stop_and_release(self) -> None:
        ch = self._synth_chart()
        geo = Geometry(1280, 720)
        events: list[tuple[str, int]] = []

        class _MockSource:
            size = (1280, 720)

            def grab(self) -> tuple[np.ndarray, float]:
                import time
                return np.zeros((720, 1280, 3), dtype=np.uint8), time.perf_counter()

            def grab_region(self, y_top: int, y_bot: int) -> tuple[np.ndarray, float]:
                import time
                return np.zeros((y_bot - y_top, 1280, 3), dtype=np.uint8), time.perf_counter()

        class _MockTouch:
            is_keyboard_lanes = True

            def down(self, f: int, x: int, y: int) -> None:
                events.append(("down", f))

            def move(self, f: int, x: int, y: int) -> None:
                pass

            def up(self, f: int) -> None:
                events.append(("up", f))

            def release_all(self) -> None:
                events.append(("release_all", -1))

        stop = threading.Event()
        timer = threading.Timer(0.12, stop.set)
        timer.start()
        try:
            player = ChartPlayer(
                ch,
                geo,
                VisionPlayParams(),
                TouchParams(),
                _MockTouch(),  # type: ignore[arg-type]
                note_speed=10.0,
            )
            with self.assertLogs("holodreams_auto.player.chart_player", level="DEBUG") as cm_log:
                stats = player.run(_MockSource(), stop=stop, max_duration_s=2.0, idle_timeout_s=2.0)
            self.assertGreater(stats.frames, 0)
            self.assertTrue(any(e[0] == "release_all" for e in events))
            info_lines = [rec.getMessage() for rec in cm_log.records if rec.levelname == "INFO"]
            debug_lines = [rec.getMessage() for rec in cm_log.records if rec.levelname == "DEBUG"]
            self.assertTrue(
                any("看谱演奏完成：" in msg and "sync={" not in msg for msg in info_lines),
                f"INFO 应输出清爽单行中文摘要且不含原始 sync 字典：{info_lines}",
            )
            self.assertTrue(
                any("ChartPlayer 同步明细：" in msg for msg in debug_lines),
                f"DEBUG 应保留完整 sync_summary 明细：{debug_lines}",
            )
        finally:
            timer.cancel()

    def test_touch_backend_tail_flick_uses_flick_distance(self) -> None:
        moves: list[tuple[int, int, int]] = []
        ops: list[tuple[str, int]] = []

        class _TouchOnlyBackend:
            is_keyboard_lanes = False

            def down(self, f: int, x: int, y: int) -> None:
                ops.append(("down", f))

            def move(self, f: int, x: int, y: int) -> None:
                moves.append((f, x, y))

            def up(self, f: int) -> None:
                ops.append(("up", f))

            def release_all(self) -> None:
                ops.append(("release_all", -1))

        plan = ChartPlan(music_id="m0001", difficulty="hard", actions=[], tap_assignments=[], slide_segments=[])
        tp = TouchParams(flick_distance=0.12)
        worker = _ChartDispatchWorker(
            plan,
            _TouchOnlyBackend(),  # type: ignore[arg-type]
            lane_touch_x=[100, 200, 300, 400, 500, 600],
            touch_y=600,
            touch_params=tp,
            frame_height=1000,
        )
        try:
            worker._execute_action(KeyAction(time_s=1.0, key=2, op="down", reason="hold_start", note_time_s=1.0))
            worker._execute_action(
                KeyAction(time_s=1.5, key=2, op="up", reason="hold_flick_end", note_time_s=1.5, is_flick_end=True)
            )
        finally:
            worker.stop_and_join()

        self.assertEqual([o for o in ops if o[0] in ("down", "up")], [("down", 2), ("up", 2)])
        self.assertEqual(len(moves), 3)
        # 0.12 * 1000 = 120px，分 3 步从 y=600 划至 560, 520, 480
        self.assertEqual([m[2] for m in moves], [560, 520, 480])


class TestChartIntegration(unittest.TestCase):
    """看谱模式全链路集成测试（模糊曲名解析 / 无缝回退 / Runner 透传与 AutoTune 隔离 / CLI-GUI-Agent）。"""

    @staticmethod
    def _write_sample_index(cache_dir: Path) -> None:
        index = {
            "m0009": {
                "titles": {"eng": "Stellar Stellar", "jpn": "Stellar Stellar", "chs": "Stellar Stellar"},
                "difficulties": {"easy": 7, "normal": 13, "hard": 19, "expert": 25},
            },
            "m0075": {
                "titles": {"eng": "BIBBIDIBA", "jpn": "ビビデバ", "chs": "BIBBIDIBA"},
                "difficulties": {"easy": 8, "normal": 14, "hard": 20, "expert": 25},
            },
            "m0303": {
                "titles": {
                    "eng": "A Tale of Six Trillion Years and a Night",
                    "jpn": "六兆年と一夜物語",
                    "chs": "六兆年与一夜物语",
                },
                "difficulties": {"easy": 9, "normal": 16, "hard": 23, "expert": 30},
            },
            "m0369": {
                "titles": {"eng": "KaienSpectacle", "jpn": "怪宴スペクタクル", "chs": "怪宴奇观"},
                "difficulties": {"easy": 8, "normal": 15, "hard": 22},
            },
            "m0501": {
                "titles": {"eng": "Love Story", "jpn": "Love Story", "chs": "Love Story"},
                "difficulties": {"hard": 18, "expert": 24},
            },
            "m0502": {
                "titles": {"eng": "Love Song", "jpn": "Love Song", "chs": "Love Song"},
                "difficulties": {"hard": 18, "expert": 24},
            },
        }
        cache_dir.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "count": len(index), "songs": index}
        (cache_dir / "song_index.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def test_resolve_song_fuzzy_and_ambiguity_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            self._write_sample_index(cache)

            # 精确 / 全角标点 / OCR 空格粘连 / 单字拼写误识 / 跑马灯截断 / 中日别名 / 直传 music_id
            cases = [
                ("Stellar Stellar", "expert", "m0009"),
                ("StellarStellar", "expert", "m0009"),
                ("ＢＩＢＢＩＤＩＢＡ！", "expert", "m0075"),
                ("ビビデバ", "expert", "m0075"),
                ("KaienSpectac1e", "hard", "m0369"),
                ("怪宴スペクタクル", "hard", "m0369"),
                ("ale of Six Trillion Years", "expert", "m0303"),
                ("六兆年", "expert", "m0303"),
                ("m0303", "expert", "m0303"),
            ]
            for query, diff, expected_id in cases:
                hit = resolve_song(query, diff, cache_dir=cache, auto_fetch=False)
                self.assertIsNotNone(hit, f"应命中 {expected_id}: {query}")
                assert hit is not None
                self.assertEqual(hit[0], expected_id, f"曲目匹配错误: {query}")

            # 难度不存在应返回 None（m0369 在样例中无 expert）
            self.assertIsNone(resolve_song("KaienSpectacle", "expert", cache_dir=cache, auto_fetch=False))
            # 占位词 / 极短串 / 未知曲名 / 多候选歧义必须拒绝返回 None（宁回退视觉绝不打错谱）
            for bad in ("", "未知曲目", "unknown", "a", "TotallyNonExistentSongXYZ", "Love"):
                self.assertIsNone(
                    resolve_song(bad, "hard", cache_dir=cache, auto_fetch=False),
                    f"低置信或歧义串不应命中: {bad!r}",
                )

    def test_play_session_chart_success_and_seamless_vision_fallback(self) -> None:
        class _DummySource:
            size = (1280, 720)
            resolution = (1280, 720)

        class _DummyTouch:
            is_keyboard_lanes = True

            def release_all(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            self._write_sample_index(cache)
            chart = parse_holodori_sus(SAMPLE_SUS, music_id="m0369", difficulty="hard")

            cfg = Config()
            cfg.game.play_method = "chart"
            cfg.play.mode = "chart"
            cfg.play.offset_ms = 22.0
            cfg.play.chart_offset_ms = -1.5
            cfg.play.chart_cache_dir = str(cache)
            cfg.play.chart_auto_download = False
            sync_config_aliases(cfg)

            sess = PlaySession(cfg, _DummySource(), _DummyTouch(), learned_offset_ms=14.0)  # type: ignore[arg-type]

            # 1) 曲名命中且谱面加载成功：走 ChartPlayer，且使用独立的 chart_offset_ms（不吃视觉 offset/learned）
            captured: dict[str, object] = {}

            class _FakeChartPlayer:
                def __init__(self, ch, geo, vp, tp, touch, *, offset_ms=0.0, note_speed=10.0) -> None:
                    captured["music_id"] = ch.music_id
                    captured["offset_ms"] = offset_ms
                    captured["note_speed"] = note_speed

                def run(self, source, **kwargs) -> ChartPlayStats:
                    return ChartPlayStats(
                        frames=120,
                        fps=120.0,
                        actions_sent=28,
                        actions_skipped_late=0,
                        sync_summary={"locked": True, "t0": 0.5},
                    )

            with (
                mock.patch("holodreams_auto.player.session.load_chart", return_value=chart),
                mock.patch("holodreams_auto.player.session.ChartPlayer", _FakeChartPlayer),
                mock.patch.object(sess, "play_vision") as mock_vision,
            ):
                out = sess.play(song_name="KaienSpectac1e", difficulty="hard")
                self.assertEqual(out.actual_method, "chart")
                self.assertAlmostEqual(out.offset_ms, -1.5, places=3)
                self.assertIsNotNone(out.chart_stats)
                self.assertEqual(out.stats.sent, 28)
                self.assertEqual(captured["offset_ms"], -1.5)
                mock_vision.assert_not_called()

            # 2) 曲名未命中（如 OCR 读出 未知曲目）：自动无缝降级回退 play_vision，绝不抛异常
            vision_outcome = PlayOutcome(stats=ExecStats(sent=11), offset_ms=36.0, actual_method="vision")
            with mock.patch.object(sess, "play_vision", return_value=vision_outcome) as mock_vision:
                out2 = sess.play(song_name="未知曲目", difficulty="hard")
                self.assertEqual(out2.actual_method, "vision")
                mock_vision.assert_called_once()

            # 3) 曲名命中但离线/网络加载谱面抛出 ChartError：自动无缝降级回退 play_vision
            with (
                mock.patch("holodreams_auto.player.session.load_chart", side_effect=ChartError("offline")),
                mock.patch.object(sess, "play_vision", return_value=vision_outcome) as mock_vision,
            ):
                out3 = sess.play(song_name="KaienSpectacle", difficulty="hard")
                self.assertEqual(out3.actual_method, "vision")
                mock_vision.assert_called_once()

    def test_runner_forwards_song_and_isolates_autotune_for_chart(self) -> None:
        from holodreams_auto.records import RecordStore
        from holodreams_auto.result_reader import ResultCounts
        from holodreams_auto.runner import Runner

        with tempfile.TemporaryDirectory() as td:
            store = RecordStore(Path(td))
            store.learned_offset_ms = 12.0

            cfg = Config()
            cfg.game.play_method = "chart"
            cfg.play.mode = "chart"
            cfg.play.autotune.enabled = True
            cfg.play.autotune.min_samples = 5
            cfg.loop.auto_live = False
            sync_config_aliases(cfg)

            class _FakeNav:
                last_auto_live = False
                last_event_rewards = None

                def start_live(self, **kwargs):
                    return (("KaienSpectacle", "hard", 22), 0)

                def read_result(self):
                    return ResultCounts(
                        counts={"perfect": 700, "great": 17, "good": 0, "bad": 0, "miss": 0},
                        fast={"perfect": 0, "great": 17},
                        slow={"perfect": 0, "great": 0},
                    )

                def leave_result(self):
                    pass

            play_calls: list[tuple[str | None, str | None]] = []
            outcomes = [
                PlayOutcome(stats=ExecStats(sent=50), offset_ms=0.0, actual_method="chart"),
                PlayOutcome(stats=ExecStats(sent=40), offset_ms=12.0, actual_method="vision"),
            ]

            class _FakeSession:
                learned_offset_ms = 12.0
                offset_ms = 12.0

                def play(self, stop=None, *, song_name=None, difficulty=None):
                    play_calls.append((song_name, difficulty))
                    return outcomes.pop(0)

            nav = _FakeNav()
            sess = _FakeSession()
            runner = Runner(cfg, nav, sess, store)  # type: ignore[arg-type]

            # 第 1 局：看谱成功 -> 透传曲名/难度，记录 method="chart"，且不污染视觉 learned_offset_ms
            _, c1, _ = runner._execute_live(
                song="KaienSpectacle",
                difficulty="hard",
                random_each=False,
                live_mode="solo",
            )
            self.assertEqual(c1.counts["perfect"], 700)
            self.assertEqual(play_calls[0], ("KaienSpectacle", "hard"))
            self.assertEqual(sess.learned_offset_ms, 12.0)
            self.assertEqual(store.learned_offset_ms, 12.0)
            self.assertEqual(store.history(limit=5)[-1].method, "chart")
            self.assertEqual(store.history(limit=5)[-1].offset_ms, 0.0)

            # 第 2 局：无谱降级纯视觉 -> AutoTune 正常介入更新 learned_offset_ms，记录 method="vision"
            runner._execute_live(
                song="UnknownSong",
                difficulty="hard",
                random_each=False,
                live_mode="solo",
            )
            self.assertNotEqual(sess.learned_offset_ms, 12.0)
            self.assertEqual(store.learned_offset_ms, sess.learned_offset_ms)
            self.assertEqual(store.history(limit=5)[-1].method, "vision")

    def test_config_cli_gui_and_agent_chart_mode(self) -> None:
        from holodreams_auto.agent import params as agent_params
        from holodreams_auto.cli import build_parser
        from holodreams_auto.gui import HoloDreamsApp, PLAY_METHOD_LABELS

        # 1) Config 双向同步与向后兼容
        self.assertIn("chart", PLAY_METHODS)
        cfg = Config()
        cfg.game.play_method = "chart"
        cfg.loop.auto_live = True
        sync_config_aliases(cfg)
        self.assertEqual(cfg.game.play_method, "chart")
        self.assertEqual(cfg.play.mode, "chart")
        self.assertFalse(cfg.loop.auto_live)
        self.assertEqual(cfg.play.chart_offset_ms, 0.0)
        self.assertTrue(cfg.play.chart_auto_download)

        # 2) CLI parser 支持 run / ap-s / play 的 --play-mode chart
        parser = build_parser()
        a_run = parser.parse_args(["run", "--play-mode", "chart", "--song", "KaienSpectacle", "-d", "hard"])
        self.assertEqual(a_run.play_mode, "chart")
        a_aps = parser.parse_args(["ap-s", "--play-mode", "chart", "-d", "expert"])
        self.assertEqual(a_aps.play_mode, "chart")
        a_play = parser.parse_args(["play", "--play-mode", "chart", "--song", "m0369", "-d", "hard"])
        self.assertEqual(a_play.play_mode, "chart")
        self.assertEqual(a_play.song, "m0369")

        # 3) GUI 选项与命令行组装支持 chart（不附带 --auto-live）
        self.assertIn("chart", PLAY_METHOD_LABELS.values())
        gui_args = HoloDreamsApp._assemble_live_args(
            difficulty="hard",
            live_mode="solo",
            song_mode="list",
            song="KaienSpectacle",
            play_method="chart",
            runs=1,
            target_pt=0,
            target_badges=0,
            target_score=0,
            lb_auto=False,
            lb_cost=0,
        )
        self.assertIn("--play-mode", gui_args)
        self.assertEqual(gui_args[gui_args.index("--play-mode") + 1], "chart")
        self.assertNotIn("--auto-live", gui_args)

        # 4) Agent params 与 MFAAvalonia tasks/settings.json 完整对齐 chart
        rs = agent_params.run_settings("repeat", {"play_method": "chart"})
        self.assertEqual(rs["game.play_method"], "chart")
        self.assertEqual(rs["play.mode"], "chart")
        self.assertEqual(rs["loop.auto_live"], "false")

        wa = agent_params.worker_args("ap_s", {"ap_s_play_method": "chart"}, {})
        self.assertIn("--play-mode", wa)
        self.assertEqual(wa[wa.index("--play-mode") + 1], "chart")

        settings_path = Path(__file__).resolve().parents[1] / "tasks" / "settings.json"
        settings_data = json.loads(settings_path.read_text(encoding="utf-8"))
        options = settings_data["option"]
        for opt_key, attach_key in (("PlayMethod", "play_method"), ("ApSPlayMethod", "ap_s_play_method")):
            values = [
                c["pipeline_override"]["HoloDreamsParam"]["attach"].get(attach_key)
                for c in options[opt_key]["cases"]
            ]
            self.assertIn("chart", values, f"tasks/settings.json 缺少 {opt_key} chart 选项")

        # 5) chart-sync CLI 参数解析
        a_sync = parser.parse_args(["chart-sync", "--force", "--no-refresh", "--difficulties", "hard,expert", "--workers", "4"])
        self.assertEqual(a_sync.command, "chart-sync")
        self.assertTrue(a_sync.force)
        self.assertFalse(a_sync.refresh)
        self.assertEqual(a_sync.difficulties, "hard,expert")
        self.assertEqual(a_sync.workers, 4)

    def test_sync_all_charts_incremental_skip_and_stop_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            self._write_sample_index(cache)
            # 预写 2 份缓存文件用于验证增量跳过
            (cache / "m0009_hard.sus").write_text(SAMPLE_SUS, encoding="utf-8")
            (cache / "m0009_expert.sus").write_text(SAMPLE_SUS, encoding="utf-8")
            self.assertEqual(cached_chart_count(cache), 2)

            fetched: list[tuple[str, str]] = []

            def _fake_fetch(mid: str, diff: str, *, cache_dir, force_refresh=False, timeout_s=12.0):
                fetched.append((mid, diff))
                if mid == "m0502" and diff == "expert":
                    raise ChartError("下载失败 (HTTP 404)：/chart_m0502_expert.sus")
                out_file = Path(cache_dir) / f"{mid}_{diff}.sus"
                out_file.write_text(SAMPLE_SUS, encoding="utf-8")
                return SAMPLE_SUS, out_file

            progress_events: list[tuple[int, int]] = []
            with mock.patch("holodreams_auto.player.chart.fetch_holodori_sus", side_effect=_fake_fetch):
                st1 = sync_all_charts(
                    cache_dir=cache,
                    difficulties=("hard", "expert"),
                    refresh_index=False,
                    force=False,
                    max_workers=2,
                    progress_cb=lambda done, total, st: progress_events.append((done, total)),
                )
            # sample index 中 6 首歌共 11 份 hard/expert（m0369 只有 hard）
            self.assertEqual(st1["songs"], 6)
            self.assertEqual(st1["total"], 11)
            self.assertEqual(st1["skipped"], 2)
            self.assertEqual(st1["missing"], 1)
            self.assertEqual(st1["downloaded"], 8)
            self.assertEqual(st1["failed"], 0)
            self.assertEqual(st1["cancelled"], 0)
            self.assertEqual(cached_chart_count(cache), 10)
            self.assertGreater(cached_chart_stats(cache)[1], 0)
            self.assertTrue(progress_events and progress_events[-1][0] == 11)

            # 第二次增量同步：已缓存 10 份全跳过，仅尝试缺失的 1 份
            fetched.clear()
            with mock.patch("holodreams_auto.player.chart.fetch_holodori_sus", side_effect=_fake_fetch):
                st2 = sync_all_charts(
                    cache_dir=cache,
                    difficulties=("hard", "expert"),
                    refresh_index=False,
                    force=False,
                    max_workers=2,
                )
            self.assertEqual(st2["skipped"], 10)
            self.assertEqual(st2["downloaded"], 0)
            self.assertEqual(st2["missing"], 1)
            self.assertEqual(fetched, [("m0502", "expert")])

            # 第三次带 stop 中途取消（force=True，首个任务触发 stop 后剩余被取消）
            stop_ev = threading.Event()

            def _slow_cancel_fetch(mid: str, diff: str, *, cache_dir, force_refresh=False, timeout_s=12.0):
                stop_ev.set()
                out_file = Path(cache_dir) / f"{mid}_{diff}.sus"
                out_file.write_text(SAMPLE_SUS, encoding="utf-8")
                return SAMPLE_SUS, out_file

            with mock.patch("holodreams_auto.player.chart.fetch_holodori_sus", side_effect=_slow_cancel_fetch):
                st3 = sync_all_charts(
                    cache_dir=cache,
                    difficulties=("hard", "expert"),
                    refresh_index=False,
                    force=True,
                    max_workers=1,
                    stop=stop_ev,
                )
            self.assertGreater(st3["cancelled"], 0)
            self.assertEqual(st3["downloaded"] + st3["cancelled"], 11)

    def test_play_session_missing_song_refreshes_index_with_cooldown_and_fallbacks(self) -> None:
        class _DummySource:
            size = (1280, 720)
            resolution = (1280, 720)

        class _DummyTouch:
            is_keyboard_lanes = True

            def release_all(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            self._write_sample_index(cache)
            chart = parse_holodori_sus(SAMPLE_SUS, music_id="m0999", difficulty="expert")

            cfg = Config()
            cfg.game.play_method = "chart"
            cfg.play.mode = "chart"
            cfg.play.chart_cache_dir = str(cache)
            cfg.play.chart_auto_download = True
            sync_config_aliases(cfg)

            sess = PlaySession(cfg, _DummySource(), _DummyTouch())  # type: ignore[arg-type]

            refresh_calls = 0

            def _fake_refresh(*, cache_dir, timeout_s=20.0):
                nonlocal refresh_calls
                refresh_calls += 1
                idx_file = Path(cache_dir) / "song_index.json"
                data = json.loads(idx_file.read_text(encoding="utf-8"))
                data["songs"]["m0999"] = {
                    "titles": {"eng": "Brand New Song", "jpn": "新曲テスト", "chs": "全新上架曲"},
                    "difficulties": {"expert": 26},
                }
                data["count"] = len(data["songs"])
                idx_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                return data

            class _FakeChartPlayer:
                def __init__(self, ch, geo, vp, tp, touch, *, offset_ms=0.0, note_speed=10.0) -> None:
                    self.music_id = ch.music_id

                def run(self, source, **kwargs) -> ChartPlayStats:
                    return ChartPlayStats(frames=60, fps=120.0, actions_sent=12)

            # 1) 本地旧索引不含新歌 -> 触发一次远端索引刷新 -> 二次匹配成功并走看谱模式
            with (
                mock.patch("holodreams_auto.player.session.refresh_song_index", side_effect=_fake_refresh),
                mock.patch("holodreams_auto.player.session.load_chart", return_value=chart),
                mock.patch("holodreams_auto.player.session.ChartPlayer", _FakeChartPlayer),
                mock.patch.object(sess, "play_vision") as mock_vision,
            ):
                out1 = sess.play(song_name="Brand New Song", difficulty="expert")
                self.assertEqual(refresh_calls, 1)
                self.assertEqual(out1.actual_method, "chart")
                mock_vision.assert_not_called()

            # 2) 冷却期内再次遇到未收录曲 -> 节流不重复刷新远端索引，直接无缝回退纯视觉
            vision_outcome = PlayOutcome(stats=ExecStats(sent=9), offset_ms=0.0, actual_method="vision")
            with (
                mock.patch("holodreams_auto.player.session.refresh_song_index", side_effect=_fake_refresh),
                mock.patch.object(sess, "play_vision", return_value=vision_outcome) as mock_vision,
            ):
                out2 = sess.play(song_name="Still Unlisted Song", difficulty="expert")
                self.assertEqual(refresh_calls, 1)
                self.assertEqual(out2.actual_method, "vision")
                mock_vision.assert_called_once()

            # 3) 冷却过后刷新远端索引遇网络异常 -> 不抛异常，100% 无缝回退纯视觉
            sess._last_index_refresh_ts = -1e9
            with (
                mock.patch("holodreams_auto.player.session.refresh_song_index", side_effect=ChartError("network down")),
                mock.patch.object(sess, "play_vision", return_value=vision_outcome) as mock_vision,
            ):
                out3 = sess.play(song_name="Offline Song", difficulty="expert")
                self.assertEqual(out3.actual_method, "vision")
                mock_vision.assert_called_once()

    def test_play_session_real_load_chart_and_auto_fetch_paths(self) -> None:
        """不 mock load_chart / fetch_holodori_sus / ChartPlayer，端到端走通真实签名与离线/缓存路径。"""
        frame_black = np.zeros((720, 1280, 3), dtype=np.uint8)

        class _RealishSource:
            size = (1280, 720)
            resolution = (1280, 720)

            def grab(self) -> np.ndarray:
                return frame_black

        class _RealishTouch:
            is_keyboard_lanes = True

            def down(self, f: int, x: int, y: int) -> None:
                pass

            def move(self, f: int, x: int, y: int) -> None:
                pass

            def up(self, f: int) -> None:
                pass

            def release_all(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            self._write_sample_index(cache)
            # 仅写入 m0369_hard.sus，不写 m0075_expert.sus
            (cache / "m0369_hard.sus").write_text(SAMPLE_SUS, encoding="utf-8")

            cfg = Config()
            cfg.game.play_method = "chart"
            cfg.play.mode = "chart"
            cfg.play.chart_cache_dir = str(cache)
            cfg.play.chart_auto_download = False
            cfg.play.guard_lost_s = 0.0
            sync_config_aliases(cfg)

            sess = PlaySession(cfg, _RealishSource(), _RealishTouch())  # type: ignore[arg-type]

            # 1) auto_fetch=False 且本地已有缓存：真实 load_chart + 真实 ChartPlayer 正常跑通（立即 stop 退出）
            stop1 = threading.Event()
            timer1 = threading.Timer(0.08, stop1.set)
            timer1.start()
            try:
                with mock.patch("holodreams_auto.player.chart._http_get_limited") as mock_http:
                    out1 = sess.play(stop=stop1, song_name="KaienSpectacle", difficulty="hard", max_duration_s=1.0)
                    mock_http.assert_not_called()
            finally:
                timer1.cancel()
            self.assertEqual(out1.actual_method, "chart")
            self.assertIsNotNone(out1.chart_stats)
            assert out1.chart_stats is not None
            self.assertGreater(out1.chart_stats.frames, 0)

            # 2) auto_fetch=False 且本地缺少 m0075_expert.sus：不发网络请求，load_chart 抛 ChartError -> 无缝回退纯视觉
            vision_outcome = PlayOutcome(stats=ExecStats(sent=5), offset_ms=0.0, actual_method="vision")
            with (
                mock.patch("holodreams_auto.player.chart._http_get_limited") as mock_http,
                mock.patch.object(sess, "play_vision", return_value=vision_outcome) as mock_vision,
            ):
                out2 = sess.play(song_name="BIBBIDIBA", difficulty="expert")
                mock_http.assert_not_called()
                mock_vision.assert_called_once()
                self.assertEqual(out2.actual_method, "vision")

            # 3) auto_fetch=True 且本地缺少 m0075_expert.sus：真实 load_chart 触发白名单下载并原子写入缓存后开打
            cfg.play.chart_auto_download = True
            stop3 = threading.Event()
            timer3 = threading.Timer(0.08, stop3.set)
            timer3.start()
            try:
                with mock.patch(
                    "holodreams_auto.player.chart._http_get_limited",
                    return_value=SAMPLE_SUS.encode("utf-8"),
                ) as mock_http:
                    out3 = sess.play(stop=stop3, song_name="BIBBIDIBA", difficulty="expert", max_duration_s=1.0)
                    mock_http.assert_called_once()
            finally:
                timer3.cancel()
            self.assertEqual(out3.actual_method, "chart")
            self.assertTrue((cache / "m0075_expert.sus").exists())

    def test_resolve_song_official_priority_over_m9999_and_glued_note_prefix(self) -> None:
        """同名正式曲优先于内部教程号段 m9999，且支持无空格粘连音符图标噪点前缀（如 门Homenobi / 门You & alzu）。"""
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            songs = {
                "m0001": {
                    "music_id": "m0001",
                    "titles": {
                        "eng": "Shiny Smily Story (2022 ver.)",
                        "chs": "Shiny Smily Story (2022 ver.)",
                        "jpn": "Shiny Smily Story (2022 ver.)",
                    },
                    "difficulties": {"expert": {"level": 22, "fc_count": 664}},
                },
                "m9999": {
                    "music_id": "m9999",
                    "titles": {
                        "eng": "Shiny Smily Story (2022 ver.)",
                        "chs": "Shiny Smily Story (2022 ver.)",
                        "jpn": "Shiny Smily Story (2022 ver.)",
                    },
                    "difficulties": {"expert": {"level": 22, "fc_count": 267}},
                },
                "m0311": {
                    "music_id": "m0311",
                    "titles": {"eng": "Homenobi", "chs": "Homenobi", "jpn": "Homenobi"},
                    "difficulties": {"expert": {"level": 23, "fc_count": 880}},
                },
                "m0524": {
                    "music_id": "m0524",
                    "titles": {"eng": "You & aIzu", "chs": "You & aIzu", "jpn": "You ＆ 合図"},
                    "difficulties": {"expert": {"level": 25, "fc_count": 1240}},
                },
            }
            payload = {"version": 1, "count": len(songs), "songs": songs}
            (cache / "song_index.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

            # 1) 同名正式曲 m0001 优先于教程号段 m9999
            hit_sss = resolve_song("Shiny Smily Story (2022 ver.)", "expert", cache_dir=cache, auto_fetch=False)
            self.assertIsNotNone(hit_sss)
            assert hit_sss is not None
            self.assertEqual(hit_sss[0], "m0001")

            # 2) 显式传入 m9999 仍保留精确 ID 解析能力
            hit_tut = resolve_song("m9999", "expert", cache_dir=cache, auto_fetch=False)
            self.assertIsNotNone(hit_tut)
            assert hit_tut is not None
            self.assertEqual(hit_tut[0], "m9999")

            # 3) 音符图标误识前缀（无空格粘连 & 单字符空格）均唯一命中
            for q in ("门Homenobi", "门 Homenobi", "♪Homenobi"):
                hit_hm = resolve_song(q, "expert", cache_dir=cache, auto_fetch=False)
                self.assertIsNotNone(hit_hm, f"应命中 m0311: {q}")
                assert hit_hm is not None
                self.assertEqual(hit_hm[0], "m0311")

            hit_ya = resolve_song("门You & alzu", "expert", level=25, cache_dir=cache, auto_fetch=False)
            self.assertIsNotNone(hit_ya)
            assert hit_ya is not None
            self.assertEqual(hit_ya[0], "m0524")

            # 4) 模糊匹配但等级不符时安全拒判
            self.assertIsNone(resolve_song("门You & alzu", "expert", level=15, cache_dir=cache, auto_fetch=False))

        # 若本机存在真实 251 首曲目索引，再直跑一遍真实全库校验
        real_idx = Path(__file__).resolve().parents[1] / "data" / "charts" / "song_index.json"
        if real_idx.exists():
            real_cache = real_idx.parent
            h1 = resolve_song("Shiny Smily Story (2022 ver.)", "expert", cache_dir=real_cache, auto_fetch=False)
            self.assertIsNotNone(h1)
            assert h1 is not None
            self.assertEqual(h1[0], "m0001")

            h2 = resolve_song("m9999", "expert", cache_dir=real_cache, auto_fetch=False)
            self.assertIsNotNone(h2)
            assert h2 is not None
            self.assertEqual(h2[0], "m9999")

            h3 = resolve_song("门Homenobi", "expert", cache_dir=real_cache, auto_fetch=False)
            self.assertIsNotNone(h3)
            assert h3 is not None
            self.assertEqual(h3[0], "m0311")

            h4 = resolve_song("门You & alzu", "expert", level=25, cache_dir=real_cache, auto_fetch=False)
            self.assertIsNotNone(h4)
            assert h4 is not None
            self.assertEqual(h4[0], "m0524")

    @staticmethod
    def _make_pause_template() -> np.ndarray:
        tpl = np.full((32, 32, 3), 240, dtype=np.uint8)
        tpl[9:23, 10:14] = (35, 35, 35)
        tpl[9:23, 18:22] = (35, 35, 35)
        return tpl

    @staticmethod
    def _stamp_hud(
        frame: np.ndarray,
        tpl: np.ndarray,
        *,
        life_ratio: float = 1.0,
        show_pause: bool = True,
    ) -> np.ndarray:
        from holodreams_auto.player.guard import LIFE_BAR, PAUSE_POS

        out = frame.copy()
        if show_pause:
            px, py = PAUSE_POS
            th, tw = tpl.shape[:2]
            out[py : py + th, px : px + tw] = tpl
        lx, ly, lw, lh = LIFE_BAR
        out[ly : ly + lh, lx : lx + lw] = 0
        lit_w = max(0, min(lw, int(round(lw * life_ratio))))
        if lit_w > 0:
            out[ly : ly + lh, lx : lx + lit_w] = (80, 240, 120)
        return out

    def test_chart_player_multi_disables_life_zero_guard(self) -> None:
        """多人共同演出（check_life_zero=False）下血条持续全黑 3s 绝不触发 No Life 提前停手，且能正常打完全曲。"""
        from holodreams_auto.player.guard import LIFE_BAR, pause_roi_rect

        taps = [
            TapNote(beat=1.0, time_s=0.15, lane=0, width=2),
            TapNote(beat=2.0, time_s=0.35, lane=4, width=2),
        ]
        ch = Chart(
            music_id="m9101",
            difficulty="expert",
            score_level=24,
            measure_count=4,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps,
            slides=[],
        )
        geo = Geometry(1280, 720)
        tpl = self._make_pause_template()
        p_roi = pause_roi_rect(1280, 720, tpl)
        full_hud = self._stamp_hud(np.zeros((720, 1280, 3), dtype=np.uint8), tpl, life_ratio=0.0)
        pause_patch = full_hud[p_roi[1] : p_roi[1] + p_roi[3], p_roi[0] : p_roi[0] + p_roi[2]].copy()

        life_queries = 0
        guard_polls = 0
        virtual_guard_t = 100.0
        ops: list[tuple[str, int]] = []

        class _MultiSource:
            size = (1280, 720)

            def grab(self) -> tuple[np.ndarray, float]:
                import time

                return full_hud, time.perf_counter()

            def grab_region(self, y_top: int, y_bot: int) -> tuple[np.ndarray, float]:
                import time

                time.sleep(0.01)
                return np.zeros((y_bot - y_top, 1280, 3), dtype=np.uint8), time.perf_counter()

            def grab_rect(self, x: int, y: int, w: int, h: int) -> tuple[np.ndarray, float]:
                nonlocal life_queries, guard_polls, virtual_guard_t
                if (x, y, w, h) == LIFE_BAR:
                    life_queries += 1
                    return np.zeros((h, w, 3), dtype=np.uint8), virtual_guard_t
                guard_polls += 1
                virtual_guard_t += 1.0  # 每次轮询推进 1.0s，确保跨越 >3s
                return pause_patch, virtual_guard_t

        class _MockTouch:
            is_keyboard_lanes = True

            def down(self, f: int, x: int, y: int) -> None:
                ops.append(("down", f))

            def move(self, f: int, x: int, y: int) -> None:
                pass

            def up(self, f: int) -> None:
                ops.append(("up", f))

            def release_all(self) -> None:
                ops.append(("release_all", -1))

        player = ChartPlayer(ch, geo, VisionPlayParams(), TouchParams(), _MockTouch(), note_speed=10.0)  # type: ignore[arg-type]

        # 注入即时锁定（在开始后立即锁定 t0），确保在经历 >3s 虚拟黑血轮询期间跑完全曲正常结束
        import time as _time

        orig_feed = player.sync.feed_frame
        locked_once = False

        def _fake_feed(t_f: float, metrics):
            nonlocal locked_once
            if not locked_once:
                locked_once = True
                player.sync.state.locked = True
                player.sync.state.confirmed = True
                player.sync.state.t0 = t_f + 0.05
                player.sync.state.lock_t0_initial = player.sync.state.t0
                return [
                    ObservedNote(
                        t_arrive=t_f + 0.20,
                        t_cross=t_f + 0.15,
                        t_detect=t_f,
                        lane=0,
                        y_bot_obs=player.sync.y_ref,
                        samples=2,
                        interpolated=True,
                        v_local=1.5,
                        score=220.0,
                    )
                ]
            return orig_feed(t_f, metrics)

        player.sync.feed_frame = _fake_feed  # type: ignore[method-assign]
        t0_wall = _time.perf_counter()
        with self.assertLogs("holodreams_auto.player.chart_player", level="INFO") as cm:
            stats = player.run(
                _MultiSource(),
                max_duration_s=5.0,
                idle_timeout_s=5.0,
                pause_template=tpl,
                guard_lost_s=1.0,
                check_life_zero=False,
            )
        elapsed_wall = _time.perf_counter() - t0_wall
        self.assertGreater(stats.actions_sent, 0, "多人模式应正常发送谱面按键打完全曲")
        self.assertEqual(life_queries, 0, "多人模式 check_life_zero=False 不应检查血条 ROI")
        self.assertGreaterEqual(guard_polls, 2)
        self.assertGreater(elapsed_wall, 1.5, "应等待谱面完成 +1.5s 收尾而非被血条误杀")
        msgs = [r.getMessage() for r in cm.records]
        self.assertFalse(any("生命值归零" in m for m in msgs), f"多人模式绝不可误报生命值归零：{msgs}")
        self.assertTrue(any("谱面全部执行完成" in m for m in msgs), f"应正常完曲退出：{msgs}")

    def test_chart_player_solo_life_zero_gradual_drop_and_sudden_blackout_guard(self) -> None:
        """单人模式（check_life_zero=True）：满血突变归零 2s 不误杀；先降入低血 (<0.4) 再归零 >=1.5s 必须安全退出。"""
        from holodreams_auto.player.guard import LIFE_BAR, pause_roi_rect

        ch = parse_holodori_sus(SAMPLE_SUS, music_id="m9103", difficulty="hard")
        geo = Geometry(1280, 720)
        tpl = self._make_pause_template()
        p_roi = pause_roi_rect(1280, 720, tpl)
        full_hud = self._stamp_hud(np.zeros((720, 1280, 3), dtype=np.uint8), tpl, life_ratio=1.0)
        pause_patch = full_hud[p_roi[1] : p_roi[1] + p_roi[3], p_roi[0] : p_roi[0] + p_roi[2]].copy()

        def _life_patch(ratio: float) -> np.ndarray:
            lx, ly, lw, lh = LIFE_BAR
            arr = np.zeros((lh, lw, 3), dtype=np.uint8)
            lit = max(0, min(lw, int(round(lw * ratio))))
            if lit > 0:
                arr[:, :lit] = (80, 240, 120)
            return arr

        class _MockTouch:
            is_keyboard_lanes = True

            def down(self, f: int, x: int, y: int) -> None:
                pass

            def move(self, f: int, x: int, y: int) -> None:
                pass

            def up(self, f: int) -> None:
                pass

            def release_all(self) -> None:
                pass

        # 1) 满血 (1.0) 直接跳 0.0 持续 2.4s（虚拟时间 4 次轮询 × 0.8s） -> 绝不可判死
        life_seq_a = [1.0, 0.0, 0.0, 0.0, 0.0]
        idx_a = 0
        t_a = 10.0
        stop_a = threading.Event()

        class _SuddenBlackoutSource:
            size = (1280, 720)

            def grab(self) -> tuple[np.ndarray, float]:
                import time

                return full_hud, time.perf_counter()

            def grab_region(self, y_top: int, y_bot: int) -> tuple[np.ndarray, float]:
                import time

                time.sleep(0.01)
                return np.zeros((y_bot - y_top, 1280, 3), dtype=np.uint8), time.perf_counter()

            def grab_rect(self, x: int, y: int, w: int, h: int) -> tuple[np.ndarray, float]:
                nonlocal idx_a, t_a
                if (x, y, w, h) == LIFE_BAR:
                    ratio = life_seq_a[min(idx_a, len(life_seq_a) - 1)]
                    idx_a += 1
                    if idx_a >= len(life_seq_a):
                        stop_a.set()
                    return _life_patch(ratio), t_a
                t_a += 0.8
                return pause_patch, t_a

        player_a = ChartPlayer(ch, geo, VisionPlayParams(), TouchParams(), _MockTouch(), note_speed=10.0)  # type: ignore[arg-type]
        with self.assertLogs("holodreams_auto.player.chart_player", level="INFO") as cm_a:
            player_a.run(
                _SuddenBlackoutSource(),
                stop=stop_a,
                max_duration_s=5.0,
                idle_timeout_s=5.0,
                pause_template=tpl,
                guard_lost_s=1.0,
                check_life_zero=True,
            )
        msgs_a = [r.getMessage() for r in cm_a.records]
        self.assertFalse(any("生命值归零" in m for m in msgs_a), f"满血突变归零绝不可误杀：{msgs_a}")
        self.assertTrue(any("收到停止信号" in m for m in msgs_a), f"应运行至外部停止信号：{msgs_a}")

        # 2) 先掉到低血 (0.25 < LIFE_LOW=0.4)，再归零 0.0 持续 >=1.5s -> 必须触发生命值归零安全退出
        life_seq_b = [1.0, 0.25, 0.0, 0.0, 0.0, 0.0]
        idx_b = 0
        t_b = 20.0

        class _GradualDeathSource:
            size = (1280, 720)

            def grab(self) -> tuple[np.ndarray, float]:
                import time

                return full_hud, time.perf_counter()

            def grab_region(self, y_top: int, y_bot: int) -> tuple[np.ndarray, float]:
                import time

                time.sleep(0.01)
                return np.zeros((y_bot - y_top, 1280, 3), dtype=np.uint8), time.perf_counter()

            def grab_rect(self, x: int, y: int, w: int, h: int) -> tuple[np.ndarray, float]:
                nonlocal idx_b, t_b
                if (x, y, w, h) == LIFE_BAR:
                    ratio = life_seq_b[min(idx_b, len(life_seq_b) - 1)]
                    idx_b += 1
                    return _life_patch(ratio), t_b
                t_b += 0.8
                return pause_patch, t_b

        player_b = ChartPlayer(ch, geo, VisionPlayParams(), TouchParams(), _MockTouch(), note_speed=10.0)  # type: ignore[arg-type]
        with self.assertLogs("holodreams_auto.player.chart_player", level="WARNING") as cm_b:
            player_b.run(
                _GradualDeathSource(),
                max_duration_s=6.0,
                idle_timeout_s=6.0,
                pause_template=tpl,
                guard_lost_s=1.0,
                check_life_zero=True,
            )
        msgs_b = [r.getMessage() for r in cm_b.records]
        self.assertTrue(any("生命值归零" in m for m in msgs_b), f"低血渐降归零 >=1.5s 必须触发 No Life 退出：{msgs_b}")

    def test_runner_and_session_forward_live_mode_to_chart_player(self) -> None:
        """Runner -> PlaySession -> ChartPlayer 透传 live_mode：solo 启用 check_life_zero，多人禁用。"""
        from holodreams_auto.records import RecordStore
        from holodreams_auto.result_reader import ResultCounts
        from holodreams_auto.runner import Runner

        class _DummySource:
            size = (1280, 720)
            resolution = (1280, 720)

        class _DummyTouch:
            is_keyboard_lanes = True

            def release_all(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            self._write_sample_index(cache)
            chart = parse_holodori_sus(SAMPLE_SUS, music_id="m0369", difficulty="hard")

            cfg = Config()
            cfg.game.play_method = "chart"
            cfg.play.mode = "chart"
            cfg.play.chart_cache_dir = str(cache)
            cfg.play.chart_auto_download = False
            cfg.loop.auto_live = False
            sync_config_aliases(cfg)

            sess = PlaySession(cfg, _DummySource(), _DummyTouch())  # type: ignore[arg-type]
            store = RecordStore(Path(td) / "rec")

            class _FakeNav:
                last_auto_live = False
                last_event_rewards = None

                def start_live(self, **kwargs):
                    return (("KaienSpectacle", "hard", 22), 0)

                def read_result(self):
                    return ResultCounts(counts={"perfect": 100, "great": 0, "good": 0, "bad": 0, "miss": 0})

                def leave_result(self):
                    pass

            seen_flags: list[bool] = []

            class _CaptureChartPlayer:
                def __init__(self, *args, **kwargs) -> None:
                    pass

                def run(self, source, **kwargs) -> ChartPlayStats:
                    seen_flags.append(bool(kwargs.get("check_life_zero")))
                    return ChartPlayStats(frames=30, fps=60.0, actions_sent=10, sync_summary={"locked": True})

            runner = Runner(cfg, _FakeNav(), sess, store)  # type: ignore[arg-type]
            with (
                mock.patch("holodreams_auto.player.session.load_chart", return_value=chart),
                mock.patch("holodreams_auto.player.session.ChartPlayer", _CaptureChartPlayer),
            ):
                for mode in ("solo", "multi_grade", "multi_party"):
                    runner._execute_live(song="KaienSpectacle", difficulty="hard", random_each=False, live_mode=mode)
                # 直接调用 PlaySession.play 不传 live_mode 仍向后兼容默认 solo (True)
                sess.play(song_name="KaienSpectacle", difficulty="hard")

            self.assertEqual(seen_flags, [True, False, False, True])

    def test_chart_player_idle_timeout_waits_before_first_obs_and_reseeds_baseline(self) -> None:
        """多人长加载超过 idle_timeout_s 不误退且能刷新暗场基线；见音符后静默超 idle_timeout_s 仍正常退出。"""
        taps = [TapNote(beat=1.0, time_s=0.10, lane=0, width=2)]
        ch = Chart(
            music_id="m9102",
            difficulty="expert",
            score_level=20,
            measure_count=2,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps,
            slides=[],
        )
        geo = Geometry(1280, 720)

        class _MockTouch:
            is_keyboard_lanes = True

            def down(self, f: int, x: int, y: int) -> None:
                pass

            def move(self, f: int, x: int, y: int) -> None:
                pass

            def up(self, f: int) -> None:
                pass

            def release_all(self) -> None:
                pass

        # 1) 长空等 0.60s > idle_timeout_s=0.25s（且开头 2 帧暗场 10 -> 切 70 亮空轨），验证不误退 + 基线刷新 + 后续正常锁拍完曲
        import time as _time

        t_wall_start = _time.perf_counter()
        frame_idx = 0
        baseline_after_wait: list[float] = []

        class _LongLoadSource:
            size = (1280, 720)

            def grab(self) -> tuple[np.ndarray, float]:
                return np.full((720, 1280, 3), 70, dtype=np.uint8), _time.perf_counter()

            def grab_region(self, y_top: int, y_bot: int) -> tuple[np.ndarray, float]:
                nonlocal frame_idx
                frame_idx += 1
                _time.sleep(0.015)
                val = 10 if frame_idx <= 2 else 70
                return np.full((y_bot - y_top, 1280, 3), val, dtype=np.uint8), _time.perf_counter()

        player1 = ChartPlayer(ch, geo, VisionPlayParams(), TouchParams(), _MockTouch(), note_speed=10.0)  # type: ignore[arg-type]
        orig_feed1 = player1.sync.feed_frame
        injected_lock = False

        def _delayed_note_feed(t_f: float, metrics):
            nonlocal injected_lock
            if (not injected_lock) and (t_f - t_wall_start) >= 0.60:
                if player1.sensor._baseline is not None:
                    baseline_after_wait.append(float(player1.sensor._baseline.mean()))
                injected_lock = True
                player1.sync.state.locked = True
                player1.sync.state.confirmed = True
                player1.sync.state.t0 = t_f
                player1.sync.state.lock_t0_initial = t_f
                return [
                    ObservedNote(
                        t_arrive=t_f + 0.10,
                        t_cross=t_f + 0.05,
                        t_detect=t_f,
                        lane=0,
                        y_bot_obs=player1.sync.y_ref,
                        samples=2,
                        interpolated=True,
                        v_local=1.5,
                        score=220.0,
                    )
                ]
            return orig_feed1(t_f, metrics)

        player1.sync.feed_frame = _delayed_note_feed  # type: ignore[method-assign]
        with self.assertLogs("holodreams_auto.player.chart_player", level="INFO") as cm1:
            stats1 = player1.run(
                _LongLoadSource(),
                max_duration_s=4.5,
                idle_timeout_s=0.25,
                check_life_zero=False,
            )
        msgs1 = [r.getMessage() for r in cm1.records]
        self.assertTrue(injected_lock, "未见音符前等待 0.60s (>idle_timeout_s=0.25s) 绝不可提前超时退出")
        self.assertGreater(stats1.actions_sent, 0)
        self.assertTrue(any("谱面全部执行完成" in m for m in msgs1), f"应在长加载后正常锁拍完曲：{msgs1}")
        self.assertTrue(baseline_after_wait and abs(baseline_after_wait[0] - 70.0) < 5.0, f"空等期暗场基线应被自动刷新至 ~70：{baseline_after_wait}")

        # 2) 见过音符（但未锁定）后再静默 >= idle_timeout_s=0.25s，仍应正常超时退出
        class _IdleAfterObsSource:
            size = (1280, 720)

            def grab(self) -> tuple[np.ndarray, float]:
                return np.zeros((720, 1280, 3), dtype=np.uint8), _time.perf_counter()

            def grab_region(self, y_top: int, y_bot: int) -> tuple[np.ndarray, float]:
                _time.sleep(0.015)
                return np.zeros((y_bot - y_top, 1280, 3), dtype=np.uint8), _time.perf_counter()

        player2 = ChartPlayer(ch, geo, VisionPlayParams(), TouchParams(), _MockTouch(), note_speed=10.0)  # type: ignore[arg-type]
        obs_once = False

        def _one_obs_no_lock(t_f: float, metrics):
            nonlocal obs_once
            if not obs_once:
                obs_once = True
                return [
                    ObservedNote(
                        t_arrive=t_f + 0.10,
                        t_cross=t_f + 0.05,
                        t_detect=t_f,
                        lane=5,  # 非首拍轨，不触发锁定
                        y_bot_obs=player2.sync.y_ref,
                        samples=2,
                        interpolated=True,
                        v_local=1.5,
                        score=200.0,
                    )
                ]
            return []

        player2.sync.feed_frame = _one_obs_no_lock  # type: ignore[method-assign]
        with self.assertLogs("holodreams_auto.player.chart_player", level="INFO") as cm2:
            player2.run(_IdleAfterObsSource(), max_duration_s=3.0, idle_timeout_s=0.25, check_life_zero=False)
        msgs2 = [r.getMessage() for r in cm2.records]
        self.assertTrue(any("未检测到音符，结束等待" in m for m in msgs2), f"见过音符后再静默超限应正常退出：{msgs2}")

    def test_cherry_pop_periodic_same_lane_opening_recovers_and_records_diag(self) -> None:
        """Cherry Pop 样式同轨等距开局（1.25/1.5625/1.875s 同在 [4,5]，2.50s [0,1,4,5] 破缺）：漏首拍后可纠偏回真 t0 并记录诊断。"""
        taps = [
            TapNote(beat=4.0, time_s=1.250, lane=8, width=4),    # [4, 5]
            TapNote(beat=5.0, time_s=1.5625, lane=8, width=4),   # [4, 5]
            TapNote(beat=6.0, time_s=1.875, lane=8, width=4),    # [4, 5]
            TapNote(beat=8.0, time_s=2.500, lane=0, width=4),    # [0, 1] 破缺
            TapNote(beat=8.0, time_s=2.500, lane=8, width=4),    # [4, 5]
            TapNote(beat=10.0, time_s=3.125, lane=4, width=4),   # [2, 3]
        ]
        ch = Chart(
            music_id="m0187",
            difficulty="expert",
            score_level=28,
            measure_count=40,
            wave_offset_s=0.0,
            base_bpm=192.0,
            bpms=[BpmPoint(beat=0.0, bpm=192.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps,
            slides=[],
        )

        def _cross(s_obj: VisualSync, t_arrive_abs: float, lanes: tuple[int, ...]) -> None:
            tc = t_arrive_abs - s_obj.dt_ref_s
            for dt_f, dy in ((-0.004, -6.7), (0.004, 6.7)):
                m = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
                by = s_obj.y_ref + dy
                for ln in lanes:
                    m[ln] = _LaneAnalysis(head_score=220.0, head_ok=True, bar_center_y=by - 10.0, bar_bot_y=by)
                s_obj.feed_frame(tc + dt_f, m)
            s_obj.feed_frame(tc + 0.012, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])

        # 场景 A：漏掉第 1 颗 (1.250s)，第 2 颗 (1.5625s) 触发慢 +312.5ms 预锁，第 3 颗 (1.875s) 命中同轨等距周期，
        # 验证不会在错误相位 confirmed，随后第 4 颗 (2.500s) 破缺音符到达立即抢占纠偏回真 t0_true
        sync_a = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829, warmup_s=0.20)
        sync_a.mark_armed(1.000)
        t0_true = 10.0
        _cross(sync_a, t0_true + 1.5625, (4, 5))
        self.assertTrue(sync_a.state.locked)
        self.assertAlmostEqual(sync_a.state.t0, t0_true + 0.3125, delta=0.015)

        _cross(sync_a, t0_true + 1.875, (4, 5))
        self.assertFalse(sync_a.state.confirmed, "同轨等距周期相位打平时绝不可草率确认错误相位")

        _cross(sync_a, t0_true + 2.500, (0, 1, 4, 5))
        self.assertTrue(sync_a.state.confirmed, "破缺音符到达后应立即抢占纠偏并确认")
        self.assertGreaterEqual(sync_a.state.false_locks_reset, 1)
        self.assertLess(abs(sync_a.state.t0 - t0_true) * 1000.0, 3.0)

        summ = sync_a.summary()
        self.assertGreater(float(summ["armed_to_first_obs_s"]), 10.0)
        diag = summ["opening_obs_diag"]
        self.assertIsInstance(diag, list)
        self.assertEqual(len(diag), 8)  # 2 + 2 + 4 = 8 条诊断记录封顶
        self.assertIn("dt_armed_s", diag[0])
        self.assertIn("lane", diag[0])
        self.assertIn("score", diag[0])
        self.assertIn("interpolated", diag[0])
        self.assertIn("y_bot_obs", diag[0])

        # 场景 B：漏掉第 1 颗与第 3 颗，第 2 颗预锁后超时回退，回退应保留最近 2.0s 观测并在第 4 颗破缺到达时精确重锁
        sync_b = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829, warmup_s=0.20)
        sync_b.mark_armed(1.000)
        _cross(sync_b, t0_true + 1.5625, (4,))
        self.assertTrue(sync_b.state.locked)
        # 推进空帧触发超时回退（timeout_t ≈ 10.3125 + 1.250 + 0.65 = 12.2125）
        sync_b.feed_frame(t0_true + 2.250, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])
        self.assertFalse(sync_b.state.locked)
        self.assertEqual(sync_b.state.false_locks_reset, 1)
        # 2.500s 破缺音符到达时，因跳过第 0 簇仅凑齐 2 簇 {1, 3}，按防 2 点误锁门槛继续稳健等待；
        # 紧接着 3.125s 第 5 簇到达，结合回退保留的 1.5625s 观测凑齐 3 簇 {1, 3, 4} 立即锁准 t0_true
        _cross(sync_b, t0_true + 2.500, (0, 1))
        self.assertFalse(sync_b.state.confirmed, "跳过第 0 簇仅 2 簇时不应草率永久锁死")
        _cross(sync_b, t0_true + 3.125, (2, 3))
        self.assertTrue(sync_b.state.confirmed)
        self.assertLess(abs(sync_b.state.t0 - t0_true) * 1000.0, 3.0)

    def test_visual_sync_high_refresh_dup_frames_subframe_interp_and_static_ui_guard(self) -> None:
        """高刷抓帧（180->120 / 165->60 FPS）重复帧不毁轨不吞音符且 100% 亚帧插值；真静止 UI (>=60ms) 仍可靠拦截。"""
        # HoloHawk EASY 样式开局：间隔 1.6s 的 4 宽音符
        taps = [
            TapNote(beat=4.0, time_s=1.6, lane=8, width=4),    # [4, 5]
            TapNote(beat=8.0, time_s=3.2, lane=0, width=4),    # [0, 1]
            TapNote(beat=12.0, time_s=4.8, lane=6, width=4),   # [3, 4]
            TapNote(beat=16.0, time_s=6.4, lane=2, width=4),   # [1, 2]
            TapNote(beat=20.0, time_s=8.0, lane=8, width=4),   # [4, 5]
        ]
        ch = Chart(
            music_id="m0344",
            difficulty="easy",
            score_level=10,
            measure_count=30,
            wave_offset_s=0.0,
            base_bpm=150.0,
            bpms=[BpmPoint(beat=0.0, bpm=150.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps,
            slides=[],
        )

        def _simulate_capture(game_fps: float, capture_fps: float) -> VisualSync:
            v_px_ms = 1.68
            sync = VisualSync(
                ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=v_px_ms, height_px=829, warmup_s=0.0
            )
            t0_true = 5.0
            game_dt = 1.0 / game_fps
            cap_dt = 1.0 / capture_fps
            prev_game_idx = -1
            last_fresh_t = 0.0
            t = t0_true + 1.40
            while t <= t0_true + 8.30:
                game_idx = int(t / game_dt)
                is_dup = game_idx == prev_game_idx
                if not is_dup:
                    prev_game_idx = game_idx
                    last_fresh_t = t
                t_render = last_fresh_t
                metrics = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
                for tp in taps:
                    t_arrive = t0_true + tp.time_s
                    dt_to_cross = (t_arrive - sync.dt_ref_s) - t_render
                    bot_y = sync.y_ref - dt_to_cross * (v_px_ms * 1000.0)
                    if 573.0 + 3.0 <= bot_y <= 638.0 - 1.0:
                        for ln in keys_for_span(float(tp.lane), float(tp.lane + tp.width)):
                            metrics[ln] = _LaneAnalysis(
                                head_score=220.0,
                                head_ok=True,
                                static_head=is_dup,
                                bar_center_y=bot_y - 10.0,
                                bar_bot_y=bot_y,
                                unclipped=True,
                            )
                sync.feed_frame(t, metrics)
                t += cap_dt
            return sync

        # 子场景 A：180 FPS 抓 120 FPS 游戏渲染
        sync_180 = _simulate_capture(game_fps=120.0, capture_fps=180.0)
        self.assertEqual(len(sync_180.observations), 10, "180->120 FPS 应零漏检全部 10 条轨道观测")
        self.assertTrue(all(ob.interpolated for ob in sync_180.observations), "180->120 FPS 应 100% 亚帧线性插值")
        self.assertTrue(sync_180.state.locked and sync_180.state.confirmed)
        self.assertLess(abs(sync_180.state.t0 - 5.0) * 1000.0, 2.0)

        # 子场景 B：165 FPS 抓 60 FPS 游戏渲染（1 新帧 + 2 重复帧）
        sync_165 = _simulate_capture(game_fps=60.0, capture_fps=165.0)
        self.assertEqual(len(sync_165.observations), 10, "165->60 FPS 应零漏检全部 10 条轨道观测")
        self.assertTrue(all(ob.interpolated for ob in sync_165.observations), "165->60 FPS 应 100% 亚帧线性插值")
        self.assertTrue(sync_165.state.locked and sync_165.state.confirmed)
        self.assertLess(abs(sync_165.state.t0 - 5.0) * 1000.0, 2.0)

        # 子场景 C：真静止 UI（持续 >= 60ms 一动不动的 static_head=True 亮块）必须可靠拦截
        sync_ui = VisualSync(
            ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829, warmup_s=0.0
        )
        t_ui = 2.0
        for step_i in range(14):  # 0..78ms
            m_ui = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
            m_ui[4] = _LaneAnalysis(
                head_score=240.0,
                head_ok=True,
                static_head=(step_i > 0),
                bar_center_y=sync_ui.y_ref - 12.0,
                bar_bot_y=sync_ui.y_ref - 2.0,
            )
            sync_ui.feed_frame(t_ui + step_i * 0.006, m_ui)
        sync_ui.feed_frame(t_ui + 0.090, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])
        self.assertEqual(sync_ui.state.total_observations, 0, "持续静止 >=60ms 的亮 UI 绝不可产出观测")
        self.assertFalse(sync_ui.state.locked)

    def test_chart_player_pure_empty_static_head_never_reseeds_idle_baseline(self) -> None:
        """纯空轨（head_ok=False, static_head=True）空等 1s 绝不误刷基线；暗场跳亮（mean_diff>=12）仍正常刷新。"""
        import time as _time

        taps = [TapNote(beat=1.0, time_s=0.20, lane=0, width=2)]
        ch = Chart(
            music_id="m9105",
            difficulty="easy",
            score_level=10,
            measure_count=2,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps,
            slides=[],
        )
        geo = Geometry(1280, 720)

        class _MockTouch:
            is_keyboard_lanes = True

            def down(self, f: int, x: int, y: int) -> None:
                pass

            def move(self, f: int, x: int, y: int) -> None:
                pass

            def up(self, f: int) -> None:
                pass

            def release_all(self) -> None:
                pass

        # 1) 纯空轨恒定灰幕空等 0.9s：所有轨道 head_ok=False 且 static_head=True -> reseed 调用次数必须为 0
        class _EmptyConstSource:
            size = (1280, 720)

            def grab(self) -> tuple[np.ndarray, float]:
                return np.full((720, 1280, 3), 24, dtype=np.uint8), _time.perf_counter()

            def grab_region(self, y_top: int, y_bot: int) -> tuple[np.ndarray, float]:
                _time.sleep(0.015)
                return np.full((y_bot - y_top, 1280, 3), 24, dtype=np.uint8), _time.perf_counter()

        player1 = ChartPlayer(ch, geo, VisionPlayParams(), TouchParams(), _MockTouch(), note_speed=10.0)  # type: ignore[arg-type]
        reseed_cnt1 = 0
        orig_reseed1 = player1.sensor.reseed_idle_baseline

        def _spy_reseed1() -> bool:
            nonlocal reseed_cnt1
            reseed_cnt1 += 1
            return orig_reseed1()

        player1.sensor.reseed_idle_baseline = _spy_reseed1  # type: ignore[method-assign]
        stop1 = threading.Event()
        timer1 = threading.Timer(0.90, stop1.set)
        timer1.start()
        try:
            player1.run(_EmptyConstSource(), stop=stop1, max_duration_s=3.0, idle_timeout_s=3.0, check_life_zero=False)
        finally:
            timer1.cancel()
        self.assertEqual(reseed_cnt1, 0, "纯空轨 head_ok=False, static_head=True 空等期绝不可误刷基线")

        # 2) 真实暗场跳亮（10 -> 70，mean_diff >= 12）：仍应正常刷新基线至 ~70
        frame_i = 0

        class _ShiftSource:
            size = (1280, 720)

            def grab(self) -> tuple[np.ndarray, float]:
                return np.full((720, 1280, 3), 70, dtype=np.uint8), _time.perf_counter()

            def grab_region(self, y_top: int, y_bot: int) -> tuple[np.ndarray, float]:
                nonlocal frame_i
                frame_i += 1
                _time.sleep(0.015)
                v = 10 if frame_i <= 2 else 70
                return np.full((y_bot - y_top, 1280, 3), v, dtype=np.uint8), _time.perf_counter()

        player2 = ChartPlayer(ch, geo, VisionPlayParams(), TouchParams(), _MockTouch(), note_speed=10.0)  # type: ignore[arg-type]
        reseed_cnt2 = 0
        orig_reseed2 = player2.sensor.reseed_idle_baseline

        def _spy_reseed2() -> bool:
            nonlocal reseed_cnt2
            reseed_cnt2 += 1
            return orig_reseed2()

        player2.sensor.reseed_idle_baseline = _spy_reseed2  # type: ignore[method-assign]
        stop2 = threading.Event()
        timer2 = threading.Timer(0.70, stop2.set)
        timer2.start()
        try:
            player2.run(_ShiftSource(), stop=stop2, max_duration_s=3.0, idle_timeout_s=3.0, check_life_zero=False)
        finally:
            timer2.cancel()
        self.assertGreaterEqual(reseed_cnt2, 1, "真实暗场跳变 mean_diff>=12 仍应正常刷新基线")
        self.assertIsNotNone(player2.sensor._baseline)
        assert player2.sensor._baseline is not None
        self.assertLess(abs(float(player2.sensor._baseline.mean()) - 70.0), 5.0)

    def test_holohawk_ex_1957_two_point_noise_cannot_skip_cluster0_and_locks_true_t0(self) -> None:
        """HoloHawk EX 19:57 事故回归：1 颗低分噪声 + 1 颗首拍绝不再撞出 clusters[9,11] 提前 -2.15s 锁死，而是精准锁回真 t0。"""
        # 构造与 m0344_expert 前 13 簇严格一致的谱面（若本机存在真实 m0344_expert.sus 也一并验证）
        synth_taps = [
            TapNote(beat=4.0, time_s=1.6, lane=8, width=4),    # c0: [4,5]
            TapNote(beat=5.0, time_s=2.0, lane=0, width=4),    # c1: [0,1]
            TapNote(beat=6.0, time_s=2.4, lane=8, width=4),    # c2: [4,5]
            TapNote(beat=6.5, time_s=2.6, lane=8, width=4),    # c3: [4,5]
            TapNote(beat=7.0, time_s=2.8, lane=0, width=4),    # c4: [0,1]
            TapNote(beat=7.25, time_s=2.9, lane=6, width=4),   # c5: [3,4]
            TapNote(beat=7.5, time_s=3.0, lane=2, width=4),    # c6: [1,2]
            TapNote(beat=7.75, time_s=3.1, lane=8, width=4),   # c7: [4,5]
            TapNote(beat=8.0, time_s=3.2, lane=0, width=4),    # c8: [0,1]
            TapNote(beat=8.75, time_s=3.5, lane=6, width=4),   # c9: [3,4]  <-- 旧版被噪声 lane 3 撞中
            TapNote(beat=9.0, time_s=3.6, lane=0, width=4),    # c10: [0,1]
            TapNote(beat=9.5, time_s=3.8, lane=8, width=4),    # c11: [4,5] <-- 旧版被首拍 lane 5 撞中
            TapNote(beat=10.0, time_s=4.0, lane=0, width=4),   # c12: [0,1]
        ]
        synth_ch = Chart(
            music_id="m0344",
            difficulty="expert",
            score_level=25,
            measure_count=94,
            wave_offset_s=0.0,
            base_bpm=150.0,
            bpms=[BpmPoint(beat=0.0, bpm=150.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=synth_taps,
            slides=[],
        )

        charts_to_test: list[Chart] = [synth_ch]
        real_sus = Path(__file__).resolve().parents[1] / "data" / "charts" / "m0344_expert.sus"
        if real_sus.exists():
            from holodreams_auto.player.chart import load_chart

            charts_to_test.append(load_chart("m0344", "expert", cache_dir=real_sus.parent, auto_fetch=False))

        for ch in charts_to_test:
            sync = VisualSync(
                ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829, warmup_s=0.20
            )
            armed_at = 100.0
            sync.mark_armed(armed_at)
            # 19:57 日志真实开局序列（t_cross ≈ armed_at + dt_armed_s）
            t0_true = armed_at + 6.6485 + sync.dt_ref_s - 1.600

            def _emit_at(dt_armed: float, lanes: tuple[int, ...], score: float) -> None:
                tc = armed_at + dt_armed
                for dt_f, dy in ((-0.004, -6.7), (0.004, 6.7)):
                    m = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
                    by = sync.y_ref + dy
                    for ln in lanes:
                        m[ln] = _LaneAnalysis(head_score=score, head_ok=True, bar_center_y=by - 10.0, bar_bot_y=by)
                    sync.feed_frame(tc + dt_f, m)
                sync.feed_frame(tc + 0.012, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])

            # 1) 噪声 lane 3 @ 6.3641 + 首拍 lane 5 @ 6.6485：绝不可跳过第 0 簇锁死在 -2.15s！
            _emit_at(6.3641, (3,), 138.0)
            _emit_at(6.6485, (5,), 194.0)
            self.assertFalse(
                sync.state.confirmed and abs(sync.state.t0 - t0_true) > 0.1,
                f"前 2 颗（噪声+首拍）绝不可提前 -2.15s 永久锁死：t0={sync.state.t0:.4f}, true={t0_true:.4f}",
            )
            self.assertTrue(sync.state.locked)
            self.assertGreater(sync.state.first_lock_lead_ms, 0.0)
            self.assertLess(abs(sync.state.t0 - t0_true) * 1000.0, 5.0)

            # 2) 后续真实音符流到达，平滑确认锁定真 t0
            _emit_at(7.0460, (0,), 193.0)
            _emit_at(7.8484, (1,), 211.0)
            _emit_at(8.1415, (4,), 211.0)
            _emit_at(8.2406, (0, 1), 237.0)
            self.assertTrue(sync.state.confirmed)
            self.assertLess(abs(sync.state.t0 - t0_true) * 1000.0, 5.0)

    def test_wide_note_half_overlap_blocks_provisional_lock_and_4s_lost_sync_recovery(self) -> None:
        """HoloHawk EASY 宽键半边互斥校验（[3,4] 绝不误锁 [4,5]）+ Lost-Sync Recovery 支持 ±4.0s（如 3.2s 周期错锁）自愈。"""
        taps = [
            TapNote(beat=4.0, time_s=1.6, lane=8, width=4),   # c0: [4, 5]
            TapNote(beat=8.0, time_s=3.2, lane=0, width=4),   # c1: [0, 1]
            TapNote(beat=12.0, time_s=4.8, lane=6, width=4),  # c2: [3, 4] <-- 半边重叠 lane 4
            TapNote(beat=16.0, time_s=6.4, lane=2, width=4),  # c3: [1, 2]
        ]
        # 追加非周期多轨音符供 ±4.0s Lost-Sync Recovery 验证
        for i in range(14):
            taps.append(
                TapNote(
                    beat=20.0 + i * 1.1,
                    time_s=8.0 + i * 0.43 + (0.05 if i % 3 == 0 else 0.0),
                    lane=((i * 2 + (i // 2)) % 6) * 2,
                    width=2,
                )
            )
        ch = Chart(
            music_id="m0344",
            difficulty="easy",
            score_level=10,
            measure_count=40,
            wave_offset_s=0.0,
            base_bpm=150.0,
            bpms=[BpmPoint(beat=0.0, bpm=150.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps,
            slides=[],
        )

        def _cross(s_obj: VisualSync, t_arrive_abs: float, lanes: tuple[int, ...]) -> None:
            tc = t_arrive_abs - s_obj.dt_ref_s
            for dt_f, dy in ((-0.004, -6.7), (0.004, 6.7)):
                m = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
                by = s_obj.y_ref + dy
                for ln in lanes:
                    m[ln] = _LaneAnalysis(head_score=220.0, head_ok=True, bar_center_y=by - 10.0, bar_bot_y=by)
                s_obj.feed_frame(tc + dt_f, m)
            s_obj.feed_frame(tc + 0.012, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])

        # 1) 同帧检出宽键 [3, 4]（半边 lane 4 落在 first_keys={4,5}，另一半 lane 3 不在）：绝不可触发首拍预锁
        sync1 = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829)
        t0_true = 10.0
        _cross(sync1, t0_true + 4.8, (3, 4))
        self.assertFalse(sync1.state.locked, "同帧检出 [3, 4] 时，lane 3 与首拍 [4, 5] 冲突，绝不可误预锁")

        # 2) lane 3 与 lane 4 仅相差 8ms（<=15ms 窗口内）到达，同样禁止单点误预锁
        sync2 = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829)
        _cross(sync2, t0_true + 4.800, (3,))
        _cross(sync2, t0_true + 4.808, (4,))
        self.assertFalse(sync2.state.locked, "±15ms 内伴随 lane 3 到达时，lane 4 绝不可误触发首拍 [4, 5] 预锁")

        # 3) Lost-Sync Recovery 支持 ±4.0s（复现 +3.2s 周期错锁自动拉回 t0_true）
        sync3 = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829)
        sync3.state.locked = True
        sync3.state.confirmed = True
        sync3.state.t0 = t0_true + 3.20
        sync3.state.lock_t0_initial = t0_true + 3.20
        for tp in taps[4:16]:
            _cross(sync3, t0_true + tp.time_s, (tp.lane // 2,))
        self.assertGreaterEqual(sync3.state.lost_sync_recoveries, 1, "3.2s 错锁应由 ±4.0s Lost-Sync Recovery 自动拉回")
        self.assertLess(abs(sync3.state.t0 - t0_true) * 1000.0, 4.0)

    def test_prereq_life_empty_exact_boundary_and_batch_lanes_hold_filter(self) -> None:
        """前置收口验证：(1) lf == LIFE_EMPTY 精确边界在低血后仍正确判死；(2) batch_lanes 仅过滤非长条观测且保留 obs.lane。"""
        from holodreams_auto.player.guard import LIFE_BAR, LIFE_EMPTY, pause_roi_rect

        # 1) lf == LIFE_EMPTY (0.02)：用宽度 100 的模拟 life_img 让 2 列亮起 -> lf == 0.02 精确命中边界
        ch = parse_holodori_sus(SAMPLE_SUS, music_id="m9109", difficulty="hard")
        geo = Geometry(1280, 720)
        tpl = self._make_pause_template()
        p_roi = pause_roi_rect(1280, 720, tpl)
        full_hud = self._stamp_hud(np.zeros((720, 1280, 3), dtype=np.uint8), tpl, life_ratio=1.0)
        pause_patch = full_hud[p_roi[1] : p_roi[1] + p_roi[3], p_roi[0] : p_roi[0] + p_roi[2]].copy()

        def _exact_life_img(lit_cols: int, total_cols: int = 100) -> np.ndarray:
            arr = np.zeros((6, total_cols, 3), dtype=np.uint8)
            if lit_cols > 0:
                arr[:, :lit_cols] = (80, 240, 120)
            return arr

        # 序列：100%(100) -> 25%(25 < LIFE_LOW) -> 精确 2%(2 == LIFE_EMPTY) 持续 >= 1.5s
        seq_cols = [100, 25, 2, 2, 2, 2]
        idx_c = 0
        t_c = 30.0

        class _ExactBoundarySource:
            size = (1280, 720)

            def grab(self) -> tuple[np.ndarray, float]:
                import time

                return full_hud, time.perf_counter()

            def grab_region(self, y_top: int, y_bot: int) -> tuple[np.ndarray, float]:
                import time

                time.sleep(0.01)
                return np.zeros((y_bot - y_top, 1280, 3), dtype=np.uint8), time.perf_counter()

            def grab_rect(self, x: int, y: int, w: int, h: int) -> tuple[np.ndarray, float]:
                nonlocal idx_c, t_c
                if (x, y, w, h) == LIFE_BAR:
                    cols = seq_cols[min(idx_c, len(seq_cols) - 1)]
                    idx_c += 1
                    img = _exact_life_img(cols, 100)
                    if cols == 2:
                        assert abs(float((img.mean(axis=0).max(axis=1) > 150).mean()) - LIFE_EMPTY) < 1e-9
                    return img, t_c
                t_c += 0.8
                return pause_patch, t_c

        class _NoopTouch:
            is_keyboard_lanes = True

            def down(self, f: int, x: int, y: int) -> None:
                pass

            def move(self, f: int, x: int, y: int) -> None:
                pass

            def up(self, f: int) -> None:
                pass

            def release_all(self) -> None:
                pass

        player = ChartPlayer(ch, geo, VisionPlayParams(), TouchParams(), _NoopTouch(), note_speed=10.0)  # type: ignore[arg-type]
        with self.assertLogs("holodreams_auto.player.chart_player", level="WARNING") as cm:
            player.run(
                _ExactBoundarySource(),
                max_duration_s=5.0,
                idle_timeout_s=5.0,
                pause_template=tpl,
                guard_lost_s=1.0,
                check_life_zero=True,
            )
        self.assertTrue(
            any("生命值归零" in r.getMessage() for r in cm.records),
            "lf == LIFE_EMPTY 精确边界在低血渐降后应正确触发 No Life 退出",
        )

        # 2) batch_lanes 仅纳入非长条观测（并保留 obs.lane 自身）：同帧 lane 3 为长条残影(is_hold=True) 不应阻断 lane 4 首拍预锁
        taps = [
            TapNote(beat=4.0, time_s=1.6, lane=8, width=4),  # first_keys = {4, 5}
            TapNote(beat=8.0, time_s=3.2, lane=0, width=4),
        ]
        ch2 = Chart(
            music_id="m9110",
            difficulty="easy",
            score_level=10,
            measure_count=10,
            wave_offset_s=0.0,
            base_bpm=150.0,
            bpms=[BpmPoint(beat=0.0, bpm=150.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps,
            slides=[],
        )
        sync = VisualSync(ch2, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829)
        t_cross = 10.0 + 1.6 - sync.dt_ref_s
        for dt_f, dy in ((-0.004, -6.7), (0.004, 6.7)):
            m = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
            by = sync.y_ref + dy
            m[3] = _LaneAnalysis(
                head_score=220.0, head_ok=True, bar_center_y=by - 10.0, bar_bot_y=by, is_green_head=True
            )
            m[4] = _LaneAnalysis(
                head_score=220.0, head_ok=True, bar_center_y=by - 10.0, bar_bot_y=by, is_green_head=False
            )
            sync.feed_frame(t_cross + dt_f, m)
        sync.feed_frame(t_cross + 0.012, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])
        self.assertTrue(sync.state.locked, "同帧 lane 3 若为 is_hold=True 不应阻断 lane 4 触发首拍预锁")

    def test_standalone_play_loop_auto_detect_vision_fallback_and_no_life_guard(self) -> None:
        """独立打歌：CLI 参数、非标准界面抗干扰自动识曲 + 预加载、--loop 连续待命与无识别回退视觉、check_life_zero=False 透传。"""
        from holodreams_auto.cli import build_parser
        from holodreams_auto.commands import _detect_song_and_difficulty_from_ocr, cmd_play
        from holodreams_auto.result_reader import OcrItem

        # 1) CLI 解析支持 --loop / --auto-detect / --no-life-guard / -d auto / --offset
        parser = build_parser()
        ns = parser.parse_args(
            ["play", "--play-mode", "chart", "-d", "auto", "--loop", "--auto-detect", "--no-life-guard", "--offset", "0.5"]
        )
        self.assertEqual(ns.command, "play")
        self.assertEqual(ns.play_mode, "chart")
        self.assertEqual(ns.difficulty, "auto")
        self.assertTrue(ns.loop)
        self.assertTrue(ns.auto_detect)
        self.assertFalse(ns.life_guard)
        self.assertAlmostEqual(ns.offset, 0.5)

        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            self._write_sample_index(cache)
            (cache / "m0369_hard.sus").write_text(SAMPLE_SUS, encoding="utf-8")

            # 2) 非标准「大家一起玩节奏游戏」界面 OCR 抗干扰过滤 + 正确识别曲目与难度
            battle_items = [
                OcrItem(120, 40, 260, 30, "大家一起玩节奏游戏"),
                OcrItem(420, 90, 180, 28, "悠闲技术比拼"),
                OcrItem(520, 160, 140, 26, "等待其他玩家"),
                OcrItem(360, 240, 220, 30, "KaienSpectacle"),
                OcrItem(600, 240, 80, 26, "HARD"),
            ]
            hit = _detect_song_and_difficulty_from_ocr(battle_items, cache_dir=cache, explicit_difficulty=None)
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertEqual(hit[0], "m0369")
            self.assertEqual(hit[3], "hard")

            # 纯干扰词返回 None（绝不误匹配）
            noise_only = [
                OcrItem(120, 40, 260, 30, "大家一起玩节奏游戏"),
                OcrItem(420, 90, 180, 28, "分数比拼"),
                OcrItem(420, 130, 180, 28, "生存比拼"),
                OcrItem(420, 170, 180, 28, "错漏比拼"),
                OcrItem(520, 220, 140, 26, "匹配中"),
            ]
            self.assertIsNone(_detect_song_and_difficulty_from_ocr(noise_only, cache_dir=cache))

            # 3) PlaySession.play 显式透传 check_life_zero=False（即使 live_mode='solo'）
            class _DummySrc:
                size = (1280, 720)
                resolution = (1280, 720)

            class _DummyTch:
                is_keyboard_lanes = True

                def release_all(self) -> None:
                    pass

            cfg_s = Config()
            cfg_s.game.play_method = "chart"
            cfg_s.play.mode = "chart"
            cfg_s.play.chart_cache_dir = str(cache)
            cfg_s.play.chart_auto_download = False
            sync_config_aliases(cfg_s)
            sess_chk = PlaySession(cfg_s, _DummySrc(), _DummyTch())  # type: ignore[arg-type]
            seen_life_flags: list[bool] = []

            class _CapCP:
                def __init__(self, *a, **kw) -> None:
                    pass

                def run(self, source, **kw) -> ChartPlayStats:
                    seen_life_flags.append(bool(kw.get("check_life_zero")))
                    return ChartPlayStats(frames=10, fps=60.0, actions_sent=2, sync_summary={"locked": True})

            with mock.patch("holodreams_auto.player.session.ChartPlayer", _CapCP):
                sess_chk.play(song_name="m0369", difficulty="hard", live_mode="solo", check_life_zero=False)
                sess_chk.play(song_name="m0369", difficulty="hard", live_mode="solo", check_life_zero=True)
            self.assertEqual(seen_life_flags, [False, True])

            # 4) cmd_play 全链路 --loop + --auto-detect：
            #    第 1 局识别出 m0369 并预加载谱面走看谱 (check_life_zero=False)；
            #    第 2 局清空缓存且仅见噪声 -> 无缝回退视觉打歌；随后 stop 置位安全退出并释放全部按键
            tpl = self._make_pause_template()
            menu_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            # 非标准特殊模式无血条（life_ratio=0.0）仍能靠连续 2 帧 pause_visible 进入演奏
            play_frame = self._stamp_hud(menu_frame, tpl, life_ratio=0.0, show_pause=True)

            import time as _t

            stage = {"phase": 0, "grabs": 0, "p1_t": 0.0}
            stop_ev = threading.Event()
            release_calls = 0

            class _MockLoopSource:
                size = (1280, 720)

                def grab(self) -> tuple[np.ndarray, float]:
                    stage["grabs"] += 1
                    ph = stage["phase"]
                    if ph == 0:
                        # 第 1 局：先给 1 帧准备页做 OCR 识曲，随后切入演奏 HUD
                        return (menu_frame if stage["grabs"] <= 1 else play_frame), float(stage["grabs"])
                    # 局间离开旧演奏画面 >= 0.55s，再切入第 2 局演奏 HUD（期间 OCR 仅见噪声）
                    if _t.monotonic() - float(stage["p1_t"]) < 0.55:
                        return menu_frame, float(stage["grabs"])
                    return play_frame, float(stage["grabs"])

            class _MockLoopTouch:
                is_keyboard_lanes = True

                def release_all(self) -> None:
                    nonlocal release_calls
                    release_calls += 1

            class _FakeOcr:
                def read(self, _img):
                    return battle_items if stage["phase"] == 0 else noise_only

            play_records: list[dict[str, object]] = []

            class _FakeSession:
                def __init__(self, _cfg, _src, _tch) -> None:
                    self.guard_template = tpl
                    self.pause_template = tpl

                def play(self, **kw) -> PlayOutcome:
                    play_records.append({"fn": "play", **kw})
                    stage["phase"] = 1
                    stage["grabs"] = 0
                    stage["p1_t"] = _t.monotonic()
                    return PlayOutcome(
                        stats=ExecStats(sent=42),
                        offset_ms=0.5,
                        chart_stats=ChartPlayStats(
                            frames=100,
                            fps=120.0,
                            actions_sent=42,
                            sync_summary={"abs_err_p50_ms": 0.9, "abs_err_p95_ms": 2.1, "signed_mean_ms": 0.25, "signed_median_ms": -0.1},
                        ),
                        actual_method="chart",
                    )

                def play_vision(self, **kw) -> PlayOutcome:
                    play_records.append({"fn": "play_vision", **kw})
                    stop_ev.set()
                    return PlayOutcome(stats=ExecStats(sent=15), offset_ms=0.0, actual_method="vision")

            import contextlib

            @contextlib.contextmanager
            def _fake_open_device(_cfg):
                yield _MockLoopSource(), _MockLoopTouch()

            def _fast_sleep(stop_arg, seconds: float, step: float = 0.08) -> bool:
                if seconds < 1.0:
                    _t.sleep(min(seconds, 0.05))
                return bool(stop_arg is not None and stop_arg.is_set())

            args_ns = parser.parse_args(
                ["play", "--play-mode", "chart", "-d", "auto", "--loop", "--auto-detect", "--no-life-guard", "--offset", "0.5"]
            )
            args_ns.stop = stop_ev
            args_ns.summary = ""

            with (
                mock.patch("holodreams_auto.commands.open_device", _fake_open_device),
                mock.patch("holodreams_auto.commands.open_ocr", return_value=_FakeOcr()),
                mock.patch("holodreams_auto.player.session.PlaySession", _FakeSession),
                mock.patch("holodreams_auto.commands._sleep_interruptible", _fast_sleep),
                self.assertLogs("holodreams_auto", level="INFO") as cm_play,
            ):
                rc = cmd_play(cfg_s, args_ns)

            self.assertEqual(rc, 0)
            self.assertEqual(len(play_records), 2, f"应连续完成 2 局后按 stop 退出：{play_records}")
            self.assertEqual(play_records[0]["fn"], "play")
            self.assertEqual(play_records[0]["check_life_zero"], False)
            self.assertIsNotNone(play_records[0]["preloaded_chart"], "识曲锁定后应提前预加载谱面")
            self.assertEqual(play_records[0]["difficulty"], "hard")
            self.assertEqual(play_records[1]["fn"], "play_vision", "第 2 局未识出曲目时应自动清空缓存并无缝回退视觉")
            self.assertGreaterEqual(release_calls, 2)
            logs_joined = "\n".join(r.getMessage() for r in cm_play.records)
            self.assertIn("识曲锁定", logs_joined)
            self.assertIn("均值偏置 +0.25ms / 中位 -0.10ms", logs_joined)

    def test_standalone_play_web_gui_isolation_and_song_index_api(self) -> None:
        """Web GUI 独立打歌入口严格不进入日常任务队列，参数独立持久化，且曲库只读接口缺失时优雅返回空列表。"""
        from holodreams_auto.gui_web import DesktopBridge

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_path = root / "cfg.yaml"
            state_path = root / "gui_state.json"
            charts_dir = root / "charts"
            charts_dir.mkdir()
            cfg = Config()
            cfg.play.chart_cache_dir = str(charts_dir)
            cfg.play.chart_offset_ms = 0.5
            from holodreams_auto.config import save_config

            save_config(cfg, cfg_path)

            with mock.patch("holodreams_auto.gui_web.GUI_STATE_FILE", state_path):
                bridge = DesktopBridge(cfg_path)
                try:
                    boot = bridge.get_bootstrap()
                    # 严格不放入日常任务队列（保持 10 项，不含独立打歌）
                    self.assertEqual(len(boot["options"]["tasks"]), 10)
                    self.assertNotIn("standalone_play", [t["key"] for t in boot["options"]["tasks"]])
                    self.assertNotIn("standalone_play", boot["gui_state"]["task_order"])

                    # 曲库文件不存在时优雅返回空列表
                    empty_res = bridge.get_chart_songs()
                    self.assertTrue(empty_res["ok"])
                    self.assertEqual(empty_res["songs"], [])

                    # 写入 song_index.json 后可按中/英/日/id 模糊搜索
                    self._write_sample_index(charts_dir)
                    all_res = bridge.get_chart_songs()
                    self.assertTrue(all_res["ok"])
                    self.assertGreaterEqual(len(all_res["songs"]), 5)
                    q_res = bridge.get_chart_songs("kaien")
                    self.assertEqual([s["music_id"] for s in q_res["songs"]], ["m0369"])

                    # 默认参数拼装：看谱 + 自动识曲 + 连续待命 + 无血条守卫 + offset 0.5
                    def_args = bridge._args_for_standalone_play()
                    self.assertEqual(def_args[:5], ["play", "--play-mode", "chart", "-d", "expert"])
                    self.assertIn("--auto-detect", def_args)
                    self.assertIn("--loop", def_args)
                    self.assertIn("--no-life-guard", def_args)
                    self.assertEqual(def_args[def_args.index("--offset") + 1], "0.5")

                    # 选择下拉曲目 + 自动识别难度 + 关闭无血条守卫，并持久化
                    st = dict(boot["gui_state"])
                    st["standalone_song"] = "KaienSpectacle (m0369)"
                    st["standalone_difficulty"] = "自动识别"
                    st["standalone_no_life_guard"] = False
                    st["standalone_offset_ms"] = "-1.5"
                    res = bridge.save_state(
                        {"config": boot["config"], "gui_state": st, "selected_task": "standalone_play"}
                    )
                    self.assertTrue(res["ok"])
                    custom_args = bridge._args_for_standalone_play()
                    self.assertEqual(custom_args[custom_args.index("--song") + 1], "m0369")
                    self.assertEqual(custom_args[custom_args.index("-d") + 1], "auto")
                    self.assertNotIn("--auto-detect", custom_args)
                    self.assertIn("--life-guard", custom_args)
                    self.assertEqual(custom_args[custom_args.index("--offset") + 1], "-1.5")
                finally:
                    bridge.shutdown()

    def test_global_shared_chart_offset_migration_isolation_and_cli_flags(self) -> None:
        """看谱判定偏移微调升级为方案级全局共享：落盘 config.yaml、老用户迁移防反弹、视觉严格隔离、CLI --chart-offset。"""
        import contextlib
        from holodreams_auto import gui as gui_mod
        from holodreams_auto.cli import build_parser
        from holodreams_auto.commands import cmd_ap_s, cmd_run
        from holodreams_auto.config import load_config, save_config
        from holodreams_auto.gui_web import DesktopBridge

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_path = root / "cfg.yaml"
            state_path = root / "gui_state.json"
            cfg = Config()
            cfg.play.offset_ms = 12.0
            cfg.play.chart_offset_ms = 0.0
            save_config(cfg, cfg_path)

            # 1) 老用户平滑迁移：cfg.play.chart_offset_ms == 0 且旧 gui_state.json 含 standalone_offset_ms = "-25"
            state_path.write_text(json.dumps({"standalone_offset_ms": "-25"}, ensure_ascii=False), encoding="utf-8")
            with mock.patch("holodreams_auto.gui_web.GUI_STATE_FILE", state_path):
                b1 = DesktopBridge(cfg_path)
                try:
                    boot1 = b1.get_bootstrap()
                    self.assertEqual(boot1["config"]["chart_offset_ms"], "-25")
                    self.assertEqual(boot1["gui_state"]["standalone_offset_ms"], "-25")
                    # 迁移同时原子落盘 config.yaml，供全部 6 个看谱模式共享且不污染视觉 offset_ms
                    disk_cfg1 = load_config(cfg_path)
                    self.assertAlmostEqual(disk_cfg1.play.chart_offset_ms, -25.0)
                    self.assertAlmostEqual(disk_cfg1.play.offset_ms, 12.0)

                    # 看谱模式下独立打歌透传 --offset -25；切到「实时视觉」绝不可传 --offset
                    chart_args = b1._args_for_standalone_play()
                    self.assertIn("--offset", chart_args)
                    self.assertEqual(chart_args[chart_args.index("--offset") + 1], "-25")

                    st_vis = dict(boot1["gui_state"])
                    st_vis["standalone_play_method"] = "实时视觉"
                    b1.save_state({"config": boot1["config"], "gui_state": st_vis})
                    vis_args = b1._args_for_standalone_play()
                    self.assertEqual(vis_args[vis_args.index("--play-mode") + 1], "vision")
                    self.assertNotIn("--offset", vis_args, "实时视觉模式绝不可叠加看谱 chart_offset_ms")

                    # 非法值忽略、越界值限幅至 [-200, 200]
                    cfg_bad = dict(boot1["config"])
                    cfg_bad["chart_offset_ms"] = "not-a-number"
                    b1.save_state({"config": cfg_bad, "gui_state": st_vis})
                    self.assertAlmostEqual(load_config(cfg_path).play.chart_offset_ms, -25.0)

                    cfg_clamp = dict(boot1["config"])
                    cfg_clamp["chart_offset_ms"] = "-999"
                    b1.save_state({"config": cfg_clamp, "gui_state": st_vis})
                    self.assertAlmostEqual(load_config(cfg_path).play.chart_offset_ms, -200.0)
                    self.assertEqual(b1.get_bootstrap()["gui_state"]["standalone_offset_ms"], "-200")

                    # 用户手动重置为 0：两边同时写 0，重启后绝不反弹回旧值
                    cfg_zero = dict(boot1["config"])
                    cfg_zero["chart_offset_ms"] = "0"
                    b1.save_state({"config": cfg_zero, "gui_state": st_vis})
                    self.assertAlmostEqual(load_config(cfg_path).play.chart_offset_ms, 0.0)
                    self.assertEqual(b1.get_bootstrap()["gui_state"]["standalone_offset_ms"], "0")
                finally:
                    b1.shutdown()

                # 重启加载验证不反弹，再改 config.chart_offset_ms = "-12.5" 后再次重启确认全部模式共用
                b2 = DesktopBridge(cfg_path)
                try:
                    boot2 = b2.get_bootstrap()
                    self.assertEqual(boot2["config"]["chart_offset_ms"], "0")
                    self.assertEqual(boot2["gui_state"]["standalone_offset_ms"], "0")

                    cfg_new = dict(boot2["config"])
                    cfg_new["chart_offset_ms"] = "-12.5"
                    b2.save_state({"config": cfg_new, "gui_state": boot2["gui_state"]})
                finally:
                    b2.shutdown()

                b3 = DesktopBridge(cfg_path)
                try:
                    boot3 = b3.get_bootstrap()
                    self.assertEqual(boot3["config"]["chart_offset_ms"], "-12.5")
                    self.assertEqual(boot3["gui_state"]["standalone_offset_ms"], "-12.5")
                    reloaded = load_config(cfg_path)
                    self.assertAlmostEqual(reloaded.play.chart_offset_ms, -12.5)
                    self.assertAlmostEqual(reloaded.play.offset_ms, 12.0)
                finally:
                    b3.shutdown()

            # 2) Tk GUI 双端对齐：迁移、保存至 config.yaml、实时视觉不透传 --offset
            tk_cfg_p = root / "tk_cfg.yaml"
            tk_state_p = root / "tk_state.json"
            tk_cfg = Config()
            tk_cfg.play.offset_ms = 15.0
            tk_cfg.play.chart_offset_ms = 0.0
            save_config(tk_cfg, tk_cfg_p)
            tk_state_p.write_text(json.dumps({"standalone_offset_ms": "-18.5"}, ensure_ascii=False), encoding="utf-8")
            with mock.patch.object(gui_mod, "GUI_STATE_FILE", tk_state_p):
                app = gui_mod.HoloDreamsApp(str(tk_cfg_p))
                try:
                    app.withdraw()
                    self.assertEqual(app.var_chart_offset_ms.get(), "-18.5")
                    self.assertAlmostEqual(load_config(tk_cfg_p).play.chart_offset_ms, -18.5)
                    self.assertAlmostEqual(load_config(tk_cfg_p).play.offset_ms, 15.0)
                    tk_chart_args = app._run_args_for_standalone_play()
                    self.assertIn("--offset", tk_chart_args)
                    self.assertEqual(tk_chart_args[tk_chart_args.index("--offset") + 1], "-18.5")

                    app.var_standalone_play_method.set("实时视觉")
                    tk_vis_args = app._run_args_for_standalone_play()
                    self.assertNotIn("--offset", tk_vis_args)

                    app.var_chart_offset_ms.set("0")
                    app.save_from_widgets(notify_user=False)
                    self.assertAlmostEqual(load_config(tk_cfg_p).play.chart_offset_ms, 0.0)
                    self.assertAlmostEqual(load_config(tk_cfg_p).play.offset_ms, 15.0)
                finally:
                    app.destroy()

        # 3) CLI run / ap-s --chart-offset 覆盖与 PlaySession.chart_offset_ms 隔离
        parser = build_parser()
        ns_run = parser.parse_args(["run", "--play-mode", "chart", "--chart-offset", "-18.5"])
        self.assertAlmostEqual(ns_run.chart_offset, -18.5)
        ns_aps = parser.parse_args(["ap-s", "--play-mode", "chart", "--chart-offset", "7.5"])
        self.assertAlmostEqual(ns_aps.chart_offset, 7.5)

        seen_cfgs: list[tuple[float, float]] = []

        class _DummyCtx:
            nav = None
            session = None
            store = None

        @contextlib.contextmanager
        def _fake_open_ctx(c, _stop):
            seen_cfgs.append((c.play.chart_offset_ms, c.play.offset_ms))
            yield _DummyCtx()

        class _FakeRunner:
            last_ap_s_summary = "ok"
            notified = False

            def __init__(self, *_a, **_kw) -> None:
                pass

            def run(self) -> int:
                return 0

            def run_ap_s(self) -> int:
                return 0

        cfg_run = Config()
        cfg_run.play.offset_ms = 14.0
        ns_run.stop = threading.Event()
        cfg_aps = Config()
        cfg_aps.play.offset_ms = 14.0
        ns_aps.stop = threading.Event()

        with (
            mock.patch("holodreams_auto.commands.launch_game"),
            mock.patch("holodreams_auto.commands.open_context", _fake_open_ctx),
            mock.patch("holodreams_auto.runner.Runner", _FakeRunner),
        ):
            self.assertEqual(cmd_run(cfg_run, ns_run), 0)
            self.assertEqual(cmd_ap_s(cfg_aps, ns_aps), 0)

        self.assertEqual(seen_cfgs, [(-18.5, 14.0), (7.5, 14.0)])

        class _StubSrc:
            size = (1280, 720)

        class _StubTch:
            is_keyboard_lanes = True

        sess = PlaySession(cfg_run, _StubSrc(), _StubTch(), learned_offset_ms=6.0)  # type: ignore[arg-type]
        self.assertAlmostEqual(sess.chart_offset_ms, -18.5)
        self.assertAlmostEqual(sess.offset_ms, 20.0)

    def test_chart_humanize_safety_invariants_and_persistence(self) -> None:
        """看谱拟人化随机偏移：严格安全不变量（仅孤立单键/保脉宽/护长条与首拍/动态防撞/无原地修改）+ 配置与 GUI 持久化 + 透传。"""
        import random
        from holodreams_auto.cli import build_parser
        from holodreams_auto.config import load_config, save_config
        from holodreams_auto.gui_web import DesktopBridge
        from holodreams_auto.player.chart import ChartPlan, KeyAction, apply_humanize_to_plan, compile_6key_plan

        # 1) 构建含开局首拍、安全单键/滑键、长条/换轨/尾滑、跨键滑条近邻单键与短间隔连按的综合测试谱面
        synth_actions = [
            # 开局首拍 (note_time_s = 1.0, 1.4 <= 1.5) -> 绝不可动
            KeyAction(1.000, 0, "down", "tap", 1.000),
            KeyAction(1.022, 0, "up", "tap", 1.000),
            KeyAction(1.400, 1, "down", "tap", 1.400),
            KeyAction(1.422, 1, "up", "tap", 1.400),
            # 键 2 长条 + 滑轨到键 3 + 尾滑 (2.0..2.8) -> 绝不可动
            KeyAction(2.000, 2, "down", "hold_start", 2.000),
            KeyAction(2.400, 3, "down", "slide_switch", 2.400),
            KeyAction(2.425, 2, "up", "hold_end", 2.400),
            KeyAction(2.800, 3, "up", "hold_flick_end", 2.800, is_flick_end=True),
            # 紧邻键 2/3 滑条事件 ±0.15s 内的单键（键 1 @ 2.05，键 4 @ 2.42，键 2 @ 2.75）-> 跨键滑条保护绝不可动
            KeyAction(2.050, 1, "down", "tap", 2.050),
            KeyAction(2.072, 1, "up", "tap", 2.050),
            KeyAction(2.420, 4, "down", "flick", 2.420),
            KeyAction(2.442, 4, "up", "flick", 2.420),
            KeyAction(2.750, 2, "down", "tap", 2.750),
            KeyAction(2.772, 2, "up", "tap", 2.750),
            # retrigger_gap 剪短的连按 -> 绝不可动
            KeyAction(3.200, 5, "down", "tap", 3.200),
            KeyAction(3.218, 5, "up", "retrigger_gap", 3.200),
            KeyAction(3.235, 5, "down", "tap", 3.235),
            KeyAction(3.257, 5, "up", "tap", 3.235),
        ]
        # 开头 10s 保护窗内的孤立单键（5.0s, 10.5s <= first_nt(1.0) + 10.0）-> 绝不可动
        for t_early, k_early in ((5.0, 0), (8.0, 1), (10.5, 4)):
            synth_actions.append(KeyAction(t_early, k_early, "down", "tap", t_early))
            synth_actions.append(KeyAction(t_early + 0.022, k_early, "up", "tap", t_early))
        # 12.0s 起（跳过开头 10s 保护窗后）布置 36 颗安全单键/滑键（含部分较密间距，测试贪心动态防撞）
        for i in range(36):
            k = i % 6
            t = 12.0 + i * 0.14
            r = "flick" if (i % 4 == 0) else "tap"
            synth_actions.append(KeyAction(t, k, "down", r, t))
            synth_actions.append(KeyAction(t + 0.022, k, "up", r, t))
        synth_actions.sort(key=lambda a: (a.time_s, 0 if a.op == "up" else 1, a.key))
        synth_plan = ChartPlan(music_id="m9901", difficulty="expert", actions=synth_actions, tap_assignments=[], slide_segments=[])

        plans_to_check: list[tuple[str, ChartPlan, bool]] = [("synthetic", synth_plan, True)]
        for mid in ("m0303", "m0321"):
            p = Path("data/charts") / f"{mid}_expert.sus"
            if p.is_file():
                ch_real = parse_holodori_sus(p.read_text(encoding="utf-8"), music_id=mid, difficulty="expert")
                plans_to_check.append((mid, compile_6key_plan(ch_real, tap_hold_s=0.022), False))

        for label, base_plan, check_protected_synth in plans_to_check:
            orig_snapshot = list(base_plan.actions)
            first_nt = min(a.note_time_s for a in base_plan.actions if a.op == "down")

            # count=0 / max_ms=0 零改动
            p0, info0 = apply_humanize_to_plan(base_plan, count=0, min_ms=28.0, max_ms=42.0, rng=random.Random(1))
            self.assertIs(p0, base_plan)
            self.assertEqual(info0["applied"], 0)
            p_zero_ms, info_z = apply_humanize_to_plan(base_plan, count=20, min_ms=0.0, max_ms=0.0, rng=random.Random(1))
            self.assertIs(p_zero_ms, base_plan)
            self.assertEqual(info_z["applied"], 0)

            seen_signatures: list[tuple[tuple[int, float], ...]] = []
            for seed in (101, 202, 303):
                h_plan, info = apply_humanize_to_plan(
                    base_plan,
                    count=20,
                    min_ms=28.0,
                    max_ms=42.0,
                    rng=random.Random(seed),
                )
                self.assertEqual(base_plan.actions, orig_snapshot, f"{label}: 严禁原地修改原 plan")
                self.assertGreater(info["applied"], 0, f"{label}: 应成功偏移部分安全单键")
                self.assertLessEqual(info["applied"], 20)
                self.assertEqual(info["fast"] + info["slow"], info["applied"])
                self.assertEqual(len(h_plan.actions), len(base_plan.actions))

                # 严格有序
                sort_keys = [(a.time_s, 0 if a.op == "up" else 1, a.key) for a in h_plan.actions]
                self.assertEqual(sort_keys, sorted(sort_keys), f"{label}: actions 必须严格有序")

                # 按键配对、脉宽、安全保护与防撞校验
                orig_by_k: dict[int, list[KeyAction]] = {k: [] for k in range(NUM_PC_KEYS)}
                new_by_k: dict[int, list[KeyAction]] = {k: [] for k in range(NUM_PC_KEYS)}
                for a in base_plan.actions:
                    orig_by_k[a.key].append(a)
                for a in h_plan.actions:
                    new_by_k[a.key].append(a)

                shifted_sig: list[tuple[int, float]] = []
                for k in range(NUM_PC_KEYS):
                    o_seq = orig_by_k[k]
                    n_seq = new_by_k[k]
                    self.assertEqual(len(o_seq), len(n_seq))
                    prev_up_t = -1e9
                    for idx_p in range(0, len(n_seq), 2):
                        od, ou = o_seq[idx_p], o_seq[idx_p + 1]
                        nd, nu = n_seq[idx_p], n_seq[idx_p + 1]
                        self.assertEqual((nd.op, nu.op), ("down", "up"))
                        self.assertGreaterEqual(nd.time_s, 0.0)
                        self.assertAlmostEqual(nu.time_s - nd.time_s, ou.time_s - od.time_s, places=9)
                        dd = nd.time_s - od.time_s
                        du = nu.time_s - ou.time_s
                        self.assertAlmostEqual(dd, du, places=9)

                        is_shifted = abs(dd) > 1e-9
                        if od.reason == "flick" or ou.reason in ("flick", "flick_up"):
                            self.assertAlmostEqual(dd, 0.0, places=9, msg=f"{label}: flick 上滑键严禁施加拟人化偏移")
                        if is_shifted:
                            # 仅允许安全孤立普通 tap 且跳过开头 10s 保护窗，幅度严格落在 [28, 42]ms
                            self.assertEqual(od.reason, "tap")
                            self.assertIn(ou.reason, ("tap_up", "tap"))
                            self.assertFalse(ou.is_flick_end)
                            self.assertGreater(od.note_time_s, first_nt + 10.0)
                            self.assertGreaterEqual(abs(dd) * 1000.0, 28.0 - 1e-6)
                            self.assertLessEqual(abs(dd) * 1000.0, 42.0 + 1e-6)
                            # 动态防撞：同键相邻间隔 >= 15ms（算法按 18ms 守护）
                            if idx_p > 0:
                                self.assertGreaterEqual(nd.time_s - prev_up_t, 0.015)
                            if idx_p + 2 < len(n_seq):
                                self.assertGreaterEqual(n_seq[idx_p + 2].time_s - nu.time_s, 0.015)
                            shifted_sig.append((k, round(od.note_time_s, 4)))
                        else:
                            # 验证合成谱面的受保护音符（开头 10s、长条/滑轨、跨键滑条近邻、retrigger_gap）确实 0 改动
                            pass
                        if check_protected_synth and od.note_time_s <= first_nt + 10.0:
                            self.assertAlmostEqual(dd, 0.0, places=9, msg=f"受保护音符 {od} 不应被偏移")
                        prev_up_t = nu.time_s
                self.assertEqual(len(shifted_sig), info["applied"])
                seen_signatures.append(tuple(shifted_sig))
            self.assertGreater(len(set(seen_signatures)), 1, f"{label}: 不同随机种子应选出不同键位组合")

        # 2) 配置落盘、Web DesktopBridge 限幅与 min>max 自动规整、PlaySession 透传与 CLI 解析
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_path = root / "cfg.yaml"
            state_path = root / "gui_state.json"
            cache_dir = root / "charts"
            cache_dir.mkdir()
            self._write_sample_index(cache_dir)
            (cache_dir / "m0369_hard.sus").write_text(SAMPLE_SUS, encoding="utf-8")

            cfg = Config()
            cfg.play.chart_cache_dir = str(cache_dir)
            cfg.play.chart_auto_download = False
            save_config(cfg, cfg_path)

            with mock.patch("holodreams_auto.gui_web.GUI_STATE_FILE", state_path):
                bridge = DesktopBridge(cfg_path)
                try:
                    boot = bridge.get_bootstrap()
                    self.assertFalse(boot["config"]["chart_humanize_enabled"])
                    self.assertEqual(boot["config"]["chart_humanize_count"], "8")
                    self.assertEqual(boot["config"]["chart_humanize_min_ms"], "28")
                    self.assertEqual(boot["config"]["chart_humanize_max_ms"], "42")

                    # 测试限幅（count 999 -> 500，min 150 -> 120）与 min > max 自动规整（85 > 68 -> 68..85）
                    cfg_in = dict(boot["config"])
                    cfg_in["chart_humanize_enabled"] = True
                    cfg_in["chart_humanize_count"] = "999"
                    cfg_in["chart_humanize_min_ms"] = "85"
                    cfg_in["chart_humanize_max_ms"] = "68"
                    res = bridge.save_state({"config": cfg_in, "gui_state": boot["gui_state"]})
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["config"]["chart_humanize_count"], "500")
                    self.assertEqual(res["config"]["chart_humanize_min_ms"], "68")
                    self.assertEqual(res["config"]["chart_humanize_max_ms"], "85")

                    reloaded = load_config(cfg_path)
                    self.assertTrue(reloaded.play.chart_humanize_enabled)
                    self.assertEqual(reloaded.play.chart_humanize_count, 500)
                    self.assertAlmostEqual(reloaded.play.chart_humanize_min_ms, 68.0)
                    self.assertAlmostEqual(reloaded.play.chart_humanize_max_ms, 85.0)
                finally:
                    bridge.shutdown()

            # PlaySession.play_chart 透传 4 个拟人化参数到 ChartPlayer
            class _DummySrc:
                size = (1280, 720)
                resolution = (1280, 720)

            class _DummyTch:
                is_keyboard_lanes = True

                def release_all(self) -> None:
                    pass

            captured_kwargs: dict[str, object] = {}

            class _CapChartPlayer:
                def __init__(self, *_a, **kw) -> None:
                    captured_kwargs.update(kw)

                def run(self, *_a, **_kw) -> ChartPlayStats:
                    return ChartPlayStats(frames=5, fps=60.0, actions_sent=1, sync_summary={"locked": True})

            reloaded_cfg = load_config(cfg_path)
            reloaded_cfg.game.play_method = "chart"
            reloaded_cfg.play.mode = "chart"
            sess = PlaySession(reloaded_cfg, _DummySrc(), _DummyTch())  # type: ignore[arg-type]
            with mock.patch("holodreams_auto.player.session.ChartPlayer", _CapChartPlayer):
                sess.play(song_name="m0369", difficulty="hard")
            self.assertEqual(captured_kwargs.get("humanize_enabled"), True)
            self.assertEqual(captured_kwargs.get("humanize_count"), 500)
            self.assertAlmostEqual(float(captured_kwargs.get("humanize_min_ms", 0.0)), 68.0)
            self.assertAlmostEqual(float(captured_kwargs.get("humanize_max_ms", 0.0)), 85.0)

        # 3) CLI play 参数解析
        parser = build_parser()
        ns = parser.parse_args(
            ["play", "--play-mode", "chart", "--humanize-count", "12", "--humanize-min-ms", "68", "--humanize-max-ms", "85"]
        )
        self.assertEqual(ns.humanize_count, 12)
        self.assertAlmostEqual(ns.humanize_min_ms, 68.0)
        self.assertAlmostEqual(ns.humanize_max_ms, 85.0)

    def test_chart_humanize_per_feature_isolation_and_cli_override(self) -> None:
        """6 功能看谱拟人化完全独立存储与透传，互不串扰且显式 --humanize-count 0 隔离 config.yaml 全局残留。"""
        from unittest import mock

        from holodreams_auto.cli import build_parser
        from holodreams_auto.commands import _apply_chart_humanize_args
        from holodreams_auto.config import Config, save_config
        from holodreams_auto.gui import CHART_HUMANIZE_PREFIXES
        from holodreams_auto.gui_web import DesktopBridge, UI_ASSETS_DIR

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_path = root / "cfg.yaml"
            state_path = root / "gui_state.json"

            # 刻意在 config.yaml 遗留全局 chart_humanize_enabled=True，验证 GUI 下发绝不被串扰
            cfg = Config()
            cfg.play.chart_humanize_enabled = True
            cfg.play.chart_humanize_count = 20
            cfg.play.chart_humanize_min_ms = 50.0
            cfg.play.chart_humanize_max_ms = 70.0
            save_config(cfg, cfg_path)

            with mock.patch("holodreams_auto.gui_web.GUI_STATE_FILE", state_path):
                bridge = DesktopBridge(cfg_path)
                try:
                    boot = bridge.get_bootstrap()
                    st = dict(boot["gui_state"])
                    for hp in CHART_HUMANIZE_PREFIXES:
                        self.assertFalse(st[f"{hp}_humanize_enabled"])
                        self.assertEqual(st[f"{hp}_humanize_count"], "8")
                        self.assertEqual(st[f"{hp}_humanize_min_ms"], "28")
                        self.assertEqual(st[f"{hp}_humanize_max_ms"], "42")

                    # 6 个模式均切到看谱，但仅开启 score 拟人化（且故意反写 min=45 > max=30 测试规整）
                    chart_label = "看谱打歌 (优先AP/无谱回退)"
                    for p in ("solo", "grade", "party"):
                        st[f"{p}_play_method"] = chart_label
                    st["score_play_method"] = chart_label
                    st["aps_play_method"] = chart_label
                    st["standalone_play_method"] = "看谱打歌（推荐）"

                    st["score_humanize_enabled"] = True
                    st["score_humanize_count"] = "12"
                    st["score_humanize_min_ms"] = "45"
                    st["score_humanize_max_ms"] = "30"
                    # 非法/越界值兜底测试（grade 仍保持关闭）
                    st["grade_humanize_count"] = "999"
                    st["grade_humanize_min_ms"] = "bad"
                    st["grade_humanize_max_ms"] = "150"

                    res = bridge.save_state({"config": boot["config"], "gui_state": st})
                    self.assertTrue(res["ok"])
                    saved_st = res["gui_state"]
                    self.assertTrue(saved_st["score_humanize_enabled"])
                    self.assertEqual(saved_st["score_humanize_count"], "12")
                    self.assertEqual(saved_st["score_humanize_min_ms"], "30")
                    self.assertEqual(saved_st["score_humanize_max_ms"], "45")
                    self.assertEqual(saved_st["grade_humanize_count"], "500")
                    self.assertEqual(saved_st["grade_humanize_min_ms"], "28")
                    self.assertEqual(saved_st["grade_humanize_max_ms"], "120")
                    for other in ("solo", "grade", "party", "aps", "standalone"):
                        self.assertFalse(saved_st[f"{other}_humanize_enabled"])

                    # 命令行组装：score 携带 12 / 30~45，其余 5 个看谱模式全部显式 --humanize-count 0
                    score_args = bridge._args_for_score()
                    self.assertEqual(score_args[score_args.index("--humanize-count") + 1], "12")
                    self.assertEqual(score_args[score_args.index("--humanize-min-ms") + 1], "30")
                    self.assertEqual(score_args[score_args.index("--humanize-max-ms") + 1], "45")

                    for label, cmd_args in (
                        ("solo", bridge._args_for_clear_mode("solo")),
                        ("grade", bridge._args_for_clear_mode("grade")),
                        ("party", bridge._args_for_clear_mode("party")),
                        ("aps", bridge._args_for_ap_s()),
                        ("standalone", bridge._args_for_standalone_play()),
                    ):
                        self.assertIn("--humanize-count", cmd_args, label)
                        self.assertEqual(cmd_args[cmd_args.index("--humanize-count") + 1], "0", label)
                        self.assertNotIn("--humanize-min-ms", cmd_args, label)
                        self.assertNotIn("--humanize-max-ms", cmd_args, label)

                    # 独立打歌开启拟人化仅影响 standalone，不影响其他 5 个模式
                    st2 = dict(saved_st)
                    st2["standalone_humanize_enabled"] = True
                    st2["standalone_humanize_count"] = "6"
                    st2["standalone_humanize_min_ms"] = "25"
                    st2["standalone_humanize_max_ms"] = "35"
                    bridge.save_state({"gui_state": st2})
                    sa_args = bridge._args_for_standalone_play()
                    self.assertEqual(sa_args[sa_args.index("--humanize-count") + 1], "6")
                    self.assertEqual(sa_args[sa_args.index("--humanize-min-ms") + 1], "25")
                    self.assertEqual(sa_args[sa_args.index("--humanize-max-ms") + 1], "35")
                    aps_args = bridge._args_for_ap_s()
                    self.assertEqual(aps_args[aps_args.index("--humanize-count") + 1], "0")

                    # 切到实时视觉或 AUTO 时不传任何 --humanize-* 参数
                    st3 = dict(st2)
                    st3["score_play_method"] = "实时视觉 (默认)"
                    st3["aps_play_method"] = "内置自动演出 (AUTO)"
                    st3["standalone_play_method"] = "实时视觉"
                    bridge.save_state({"gui_state": st3})
                    for non_chart_args in (
                        bridge._args_for_score(),
                        bridge._args_for_ap_s(),
                        bridge._args_for_standalone_play(),
                    ):
                        self.assertFalse(any(a.startswith("--humanize-") for a in non_chart_args), non_chart_args)
                finally:
                    bridge.shutdown()

                # 重载磁盘持久化验证：仍保持 6 组独立
                bridge2 = DesktopBridge(cfg_path)
                try:
                    st_disk = bridge2.get_bootstrap()["gui_state"]
                    self.assertTrue(st_disk["score_humanize_enabled"])
                    self.assertEqual(st_disk["score_humanize_count"], "12")
                    self.assertTrue(st_disk["standalone_humanize_enabled"])
                    self.assertEqual(st_disk["standalone_humanize_count"], "6")
                    for other in ("solo", "grade", "party", "aps"):
                        self.assertFalse(st_disk[f"{other}_humanize_enabled"])
                finally:
                    bridge2.shutdown()

        # CLI run / ap-s 解析与 _apply_chart_humanize_args 验证
        parser = build_parser()
        for subcmd in ("run", "ap-s"):
            ns_off = parser.parse_args([subcmd, "--play-mode", "chart", "--humanize-count", "0"])
            cfg_off = Config()
            cfg_off.play.chart_humanize_enabled = True
            cfg_off.play.chart_humanize_count = 15
            _apply_chart_humanize_args(cfg_off, ns_off)
            self.assertFalse(cfg_off.play.chart_humanize_enabled)
            self.assertEqual(cfg_off.play.chart_humanize_count, 0)

            ns_on = parser.parse_args(
                [subcmd, "--play-mode", "chart", "--humanize-count", "10", "--humanize-min-ms", "40", "--humanize-max-ms", "30"]
            )
            cfg_on = Config()
            _apply_chart_humanize_args(cfg_on, ns_on)
            self.assertTrue(cfg_on.play.chart_humanize_enabled)
            self.assertEqual(cfg_on.play.chart_humanize_count, 10)
            self.assertAlmostEqual(cfg_on.play.chart_humanize_min_ms, 30.0)
            self.assertAlmostEqual(cfg_on.play.chart_humanize_max_ms, 40.0)

            ns_default = parser.parse_args([subcmd, "--play-mode", "chart"])
            cfg_keep = Config()
            cfg_keep.play.chart_humanize_enabled = True
            cfg_keep.play.chart_humanize_count = 9
            _apply_chart_humanize_args(cfg_keep, ns_default)
            self.assertTrue(cfg_keep.play.chart_humanize_enabled)
            self.assertEqual(cfg_keep.play.chart_humanize_count, 9)

        # Web 前端 app.js 静态回归检查：不再读全局 cfg.chart_humanize_*，全部走前缀
        app_js = (UI_ASSETS_DIR / "app.js").read_text(encoding="utf-8")
        self.assertNotIn("cfg.chart_humanize_", app_js)
        self.assertIn("chartHumanizeRowsHtml(prefix)", app_js)
        self.assertIn("chartHumanizeRowsHtml('score')", app_js)
        self.assertIn("chartHumanizeRowsHtml('aps')", app_js)
        self.assertIn("chartHumanizeRowsHtml('standalone')", app_js)

    def test_negative_offset_early_prelock_preserves_pc_zero_offset(self) -> None:
        """负偏移 (-50ms / -70ms) 高位预锁与 PC 0ms 零变化回归校验。"""
        from holodreams_auto.config import TouchParams, VisionPlayParams
        from holodreams_auto.geometry import Geometry
        from holodreams_auto.player.chart import BpmPoint, Chart, SlideNote, SlidePoint, SpeedPoint, TapNote
        from holodreams_auto.player.chart_player import ChartPlayer
        from holodreams_auto.player.vision import _LaneAnalysis

        class _KbStub:
            is_keyboard_lanes = True

            def down(self, f, x, y):
                pass

            def move(self, f, x, y):
                pass

            def up(self, f):
                pass

            def flush(self):
                pass

            def release_all(self):
                pass

        ch = Chart(
            music_id="bibbidiba_like",
            difficulty="expert",
            score_level=25,
            measure_count=16,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(0.0, 120.0, 0.0)],
            speeds=[SpeedPoint(0.0, 1.0, 0.0)],
            taps=[
                TapNote(12.8, 6.400, 0, 2),
                TapNote(13.6, 6.800, 8, 2),
                TapNote(14.4, 7.200, 2, 2),
            ],
            slides=[
                SlideNote(
                    channel=0,
                    is_critical=False,
                    points=[
                        SlidePoint(12.0, 6.000, 4, 2, "start"),
                        SlidePoint(13.0, 6.500, 4, 2, "end"),
                    ],
                )
            ],
        )
        geo = Geometry(1280, 720)
        p0 = ChartPlayer(ch, geo, VisionPlayParams(), TouchParams(), _KbStub(), offset_ms=0.0, note_speed=10.0)
        self.assertIsNone(p0.early_sensor)
        self.assertIsNone(p0.sync.y_early)

        p50 = ChartPlayer(ch, geo, VisionPlayParams(), TouchParams(), _KbStub(), offset_ms=-50.0, note_speed=10.0)
        self.assertIsNotNone(p50.early_sensor)
        self.assertIsNotNone(p50.sync.y_early)
        self.assertEqual((p50.sensor.y_top, p50.sensor.y_mid, p50.sensor.y_bot), (p0.sensor.y_top, p0.sensor.y_mid, p0.sensor.y_bot))
        self.assertAlmostEqual(p50.sync.y_ref, p0.sync.y_ref, places=9)

        # 验证高位预锁提前量 >= 75ms 且主参考线交接收敛到 < 3ms
        assert p50.early_sensor is not None and p50._early_spec is not None
        assert p50.sync.y_early is not None and p50.sync.dt_early_s is not None
        true_t0 = 2.0
        p50.sync.mark_armed(true_t0 + 4.0)
        t_sim = true_t0 + 5.75
        while t_sim <= true_t0 + 7.35:
            me = [_LaneAnalysis() for _ in range(6)]
            mm = [_LaneAnalysis() for _ in range(6)]
            for ct, lane, is_hold in ((6.0, 2, True), (6.4, 0, False), (6.8, 4, False), (7.2, 1, False)):
                ye = p50.sync.y_early + (t_sim - (true_t0 + ct - p50.sync.dt_early_s + 0.008)) * p50._early_spec["v_early_px_ms"] * 1000.0
                if p50.early_sensor.y_mid + 3.0 < ye < p50.early_sensor.y_bot - 4.0:
                    me[lane] = _LaneAnalysis(head_ok=True, head_score=220.0, bar_bot_y=ye, bar_center_y=ye - 8.0, hold_rib_ok=is_hold)
                ym = p50.sync.y_ref + (t_sim - (true_t0 + ct - p50.sync.dt_ref_s)) * p50.sensor._init_v_px_ms * 1000.0
                if p50.sensor.y_mid + 3.0 < ym < p50.sensor.y_bot - 4.0:
                    mm[lane] = _LaneAnalysis(head_ok=True, head_score=240.0, bar_bot_y=ym, bar_center_y=ym - 10.0, hold_rib_ok=is_hold)
            p50.sync.feed_frame(t_sim, mm, early_metrics=me)
            t_sim += 1.0 / 60.0

        summ = p50.sync.summary()
        self.assertTrue(summ["locked"] and summ["confirmed"] and summ["early_prelock"])
        self.assertGreaterEqual(summ["first_lock_lead_ms"], 75.0)
        self.assertLess(abs(p50.sync.state.t0 - true_t0) * 1000.0, 3.0)

    def test_m0164_opening_hold_early_dedup_lane_aware_slide_cluster36_and_local_ribbon_guard(self) -> None:
        """Bug 2 回归（m0164 样式开局 [5..7) 长条 + 密集边路单键）：
        1) early_emitted 同帧仅被 _process_observation 处理 1 次，无重复计数/诊断；
        2) _is_in_active_slide(..., lane=...) 按轨道豁免 ±1 邻轨，绝不屏蔽边路 lane 0/5 冲突，误锁后 <1s 抢占纠偏；
        3) 超时回退至越过前 12 簇（t=7.8s）时，_find_multi_cluster_lock 扩展至 36 簇直接一次锁准真 t0；
        4) ChartPlayer 空等期遇局部长条带（mean_diff>=12, med_diff==0）绝不刷新基线，全屏亮度跳变（mean>=12, med>=6）仍正常刷新。
        """
        import time as _time

        # 构造 m0164 样式谱面：1.56s..4.48s 中路 [5..7) 长条（覆盖 keys=(2,3)），4.67s 起密集非周期单键延伸至 24 簇（~9.6s）
        opening_slide = SlideNote(
            channel=0,
            is_critical=False,
            points=[
                SlidePoint(beat=3.12, time_s=1.56, lane=5, width=2, kind="start"),
                SlidePoint(beat=8.96, time_s=4.48, lane=5, width=2, kind="end"),
            ],
        )
        # 24 颗单键覆盖 clusters 1..24：4.67s 起步，使用非等距间隔 + 边路/多轨破缺（保证 clusters 13..20 唯一锁定）
        tap_spec: list[tuple[float, int]] = [
            (4.67, 0),   # c1: lane 0
            (4.85, 10),  # c2: lane 5
            (5.04, 0),   # c3: lane 0
            (5.23, 10),  # c4: lane 5
            (5.45, 2),   # c5: lane 1
            (5.68, 8),   # c6: lane 4
            (5.90, 0),   # c7: lane 0
            (6.14, 10),  # c8: lane 5
            (6.37, 4),   # c9: lane 2
            (6.62, 6),   # c10: lane 3
            (6.88, 0),   # c11: lane 0
            (7.15, 10),  # c12: lane 5
            (7.46, 2),   # c13 (越过 [:12]!)
            (7.80, 0),   # c14: lane 0
            (8.03, 10),  # c15: lane 5
            (8.31, 4),   # c16: lane 2
            (8.62, 8),   # c17: lane 4
            (8.88, 0),   # c18: lane 0
            (9.20, 6),   # c19: lane 3
            (9.55, 10),  # c20: lane 5
        ]
        taps = [TapNote(beat=ts * 2.0, time_s=ts, lane=l12, width=2) for ts, l12 in tap_spec]
        ch = Chart(
            music_id="m0164",
            difficulty="expert",
            score_level=27,
            measure_count=40,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(beat=0.0, bpm=120.0, time_s=0.0)],
            speeds=[SpeedPoint(beat=0.0, multiplier=1.0, time_s=0.0)],
            taps=taps,
            slides=[opening_slide],
        )

        # ---- 1) 验证 early_emitted 仅被 _process_observation 处理 1 次 ----
        sync_e = VisualSync(
            ch,
            judge_y=668.0,
            y_mid=573.0,
            y_bot=638.0,
            init_v_px_ms=1.68,
            height_px=829,
            y_early=520.0,
            dt_early_s=0.090,
            y_early_mid=485.0,
            y_early_bot=560.0,
        )
        t_cross_e = 10.0 + 1.56 - 0.090
        me1 = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
        me1[2] = _LaneAnalysis(head_score=220.0, head_ok=True, bar_center_y=508.0, bar_bot_y=514.0)
        sync_e.feed_frame(t_cross_e - 0.004, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)], early_metrics=me1)
        me2 = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
        me2[2] = _LaneAnalysis(head_score=220.0, head_ok=True, bar_center_y=518.0, bar_bot_y=526.0)
        ret_e = sync_e.feed_frame(t_cross_e + 0.004, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)], early_metrics=me2)
        self.assertEqual(len(ret_e), 1)
        self.assertTrue(ret_e[0].is_early)
        self.assertEqual(sync_e.state.total_observations, 1, "early_emitted 绝不可被 _process_observation 重复处理 2 次")
        self.assertEqual(len(sync_e.observations), 1)
        self.assertEqual(len(sync_e.summary()["opening_obs_diag"]), 1)

        # ---- 2) 验证 _is_in_active_slide 轨道感知 + 误锁后边路单键 <1s 快速抢占纠偏 ----
        def _cross_lane(s_obj: VisualSync, t_arrive_abs: float, lane: int) -> None:
            tc = t_arrive_abs - s_obj.dt_ref_s
            for dt_f, dy in ((-0.004, -6.7), (0.004, 6.7)):
                m = [_LaneAnalysis() for _ in range(NUM_PC_KEYS)]
                by = s_obj.y_ref + dy
                m[lane] = _LaneAnalysis(head_score=220.0, head_ok=True, bar_center_y=by - 10.0, bar_bot_y=by)
                s_obj.feed_frame(tc + dt_f, m)
            s_obj.feed_frame(tc + 0.012, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])

        sync_p = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829)
        self.assertGreaterEqual(len(sync_p._early_clusters), 21, "_early_clusters 上限应扩至 36")
        # 中路 [5..7) 长条覆盖 keys=(2,3)：lane=None 返 True；±1 邻轨 1..4 返 True；边路 0/5 返 False
        self.assertTrue(sync_p._is_in_active_slide(3.00))
        for k_near in (1, 2, 3, 4):
            self.assertTrue(sync_p._is_in_active_slide(3.00, lane=k_near))
        self.assertFalse(sync_p._is_in_active_slide(3.00, lane=0))
        self.assertFalse(sync_p._is_in_active_slide(3.00, lane=5))
        # 宽长条 (>=4 键) 对全轨返回 True
        wide_ch = Chart(
            music_id="m_wide",
            difficulty="expert",
            score_level=20,
            measure_count=8,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(0.0, 120.0, 0.0)],
            speeds=[SpeedPoint(0.0, 1.0, 0.0)],
            taps=[],
            slides=[
                SlideNote(
                    channel=0,
                    is_critical=False,
                    points=[
                        SlidePoint(beat=2.0, time_s=1.0, lane=0, width=8, kind="start"),
                        SlidePoint(beat=6.0, time_s=3.0, lane=0, width=8, kind="end"),
                    ],
                )
            ],
        )
        sync_wide = VisualSync(wide_ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829)
        self.assertTrue(sync_wide._is_in_active_slide(2.0, lane=5))

        t0_true = 10.0
        # 在开局中路长条尾段（t0_true + 3.00s，lane 2）产生误预锁：t0_wrong = t0_true + 1.44s
        # 当 4.67s..5.23s 真实边路单键落下时，chart_t_est = 3.23s..3.79s 仍在长条时间区间内，但 lane 0/5 绝不被屏蔽
        _cross_lane(sync_p, t0_true + 3.00, 2)
        self.assertTrue(sync_p.state.locked)
        self.assertFalse(sync_p.state.confirmed)
        self.assertAlmostEqual(sync_p.state.t0, t0_true + 1.44, delta=0.015)

        for ts, l12 in tap_spec[:4]:  # 4.67, 4.85, 5.04, 5.23（全部在 <0.6s 内完成）
            _cross_lane(sync_p, t0_true + ts, l12 // 2)
        self.assertTrue(sync_p.state.confirmed, "边路 lane 0/5 单键不应被中路长条屏蔽，应立即抢占纠偏")
        self.assertGreaterEqual(sync_p.state.false_locks_reset, 1)
        self.assertLess(abs(sync_p.state.t0 - t0_true) * 1000.0, 3.0)
        self.assertLess(sync_p.state.confirm_time_s - (t0_true + 4.67), 1.0)

        # ---- 3) 验证超时回退至 t=7.8s（越过前 12 簇）后，通过扩展后的 36 簇一次锁回真 t0，不再二次锁歪 ----
        sync_r = VisualSync(ch, judge_y=668.0, y_mid=573.0, y_bot=638.0, init_v_px_ms=1.68, height_px=829)
        # 在 t0_true + 2.50s 误预锁 -> t0_wrong = t0_true + 0.94s -> timeout_t = t0_true + 0.94 + 4.67 + 0.25 = t0_true + 5.86s
        _cross_lane(sync_r, t0_true + 2.50, 2)
        self.assertTrue(sync_r.state.locked)
        self.assertFalse(sync_r.state.confirmed)
        # 推进到 t0_true + 6.00s 触发超时回退（false_locks_reset == 1）
        sync_r.feed_frame(t0_true + 6.00, [_LaneAnalysis() for _ in range(NUM_PC_KEYS)])
        self.assertFalse(sync_r.state.locked)
        self.assertEqual(sync_r.state.false_locks_reset, 1)
        # 模拟在 7.80s..8.62s（clusters 14..17，完全越过前 12 簇）依次到达的真实音符
        for ts, l12 in tap_spec[13:17]:  # 7.80 (lane 0), 8.03 (lane 5), 8.31 (lane 2), 8.62 (lane 4)
            _cross_lane(sync_r, t0_true + ts, l12 // 2)
        self.assertTrue(sync_r.state.confirmed, "回退后越过前 12 簇应通过 36 簇直接锁定真 t0")
        self.assertLess(abs(sync_r.state.t0 - t0_true) * 1000.0, 3.0)
        self.assertEqual(sync_r.state.false_locks_reset, 1, "应一次直接锁准真 t0，不再二次锁歪")

        # ---- 4) 验证 ChartPlayer 空等期局部长条带（mean>=12, med==0）绝不刷基线；全屏跳亮（mean>=12, med>=6）正常刷新 ----
        geo = Geometry(1280, 720)

        class _MockTouch2:
            is_keyboard_lanes = True

            def down(self, f: int, x: int, y: int) -> None:
                pass

            def move(self, f: int, x: int, y: int) -> None:
                pass

            def up(self, f: int) -> None:
                pass

            def release_all(self) -> None:
                pass

        # 4a) 局部中路长条带：帧 1..2 全 10，帧 3+ 仅中间 2 轨区域（x∈[540,740)）置 160（mean_diff≈33.8 >= 12，med_diff==0 < 6）
        ribbon_fi = 0

        class _LocalRibbonSource:
            size = (1280, 720)

            def _make(self, h: int, w: int, with_ribbon: bool) -> np.ndarray:
                img = np.full((h, w, 3), 10, dtype=np.uint8)
                if with_ribbon:
                    img[:, 540:740, :] = 160
                return img

            def grab(self) -> tuple[np.ndarray, float]:
                return self._make(720, 1280, True), _time.perf_counter()

            def grab_region(self, y_top: int, y_bot: int) -> tuple[np.ndarray, float]:
                nonlocal ribbon_fi
                ribbon_fi += 1
                _time.sleep(0.015)
                return self._make(y_bot - y_top, 1280, ribbon_fi > 2), _time.perf_counter()

        pl_rib = ChartPlayer(ch, geo, VisionPlayParams(), TouchParams(), _MockTouch2(), note_speed=10.0)  # type: ignore[arg-type]
        reseed_rib = 0
        orig_reseed_rib = pl_rib.sensor.reseed_idle_baseline

        def _spy_rib() -> bool:
            nonlocal reseed_rib
            reseed_rib += 1
            return orig_reseed_rib()

        pl_rib.sensor.reseed_idle_baseline = _spy_rib  # type: ignore[method-assign]
        stop_rib = threading.Event()
        tm_rib = threading.Timer(0.65, stop_rib.set)
        tm_rib.start()
        try:
            pl_rib.run(_LocalRibbonSource(), stop=stop_rib, max_duration_s=3.0, idle_timeout_s=3.0, check_life_zero=False)
        finally:
            tm_rib.cancel()
        assert pl_rib.sensor._last_sub is not None and pl_rib.sensor._baseline is not None
        rib_diff = np.abs(pl_rib.sensor._last_sub.astype(np.float32) - pl_rib.sensor._baseline)
        self.assertGreaterEqual(float(rib_diff.mean()), 12.0)
        self.assertLess(float(np.median(rib_diff)), 1.0)
        self.assertEqual(reseed_rib, 0, "1~2 轨局部长条带（mean_diff>=12 但 med_diff==0）绝不可触发基线重采")

        # 4b) 全屏亮度切场（67% 像素 10->26，33% 亮区 10->80 -> 经 0.42s 慢 EMA 后仍保持 med_diff≈7.5∈[6,12) 且 mean_diff≈27>=12）：
        #     在默认 VisionPlayParams() 下精准命中 (mean_diff >= 12.0 and med_diff >= 6.0) 分支并正常刷新基线
        shift_fi = 0

        class _GlobalShiftSource:
            size = (1280, 720)

            def _make(self, h: int, w: int, shifted: bool) -> np.ndarray:
                if not shifted:
                    return np.full((h, w, 3), 10, dtype=np.uint8)
                img = np.full((h, w, 3), 26, dtype=np.uint8)
                img[::6, :, :] = 80
                return img

            def grab(self) -> tuple[np.ndarray, float]:
                return self._make(720, 1280, True), _time.perf_counter()

            def grab_region(self, y_top: int, y_bot: int) -> tuple[np.ndarray, float]:
                nonlocal shift_fi
                shift_fi += 1
                _time.sleep(0.015)
                return self._make(y_bot - y_top, 1280, shift_fi > 2), _time.perf_counter()

        pl_sh = ChartPlayer(ch, geo, VisionPlayParams(), TouchParams(), _MockTouch2(), note_speed=10.0)  # type: ignore[arg-type]
        reseed_sh = 0
        orig_reseed_sh = pl_sh.sensor.reseed_idle_baseline

        def _spy_sh() -> bool:
            nonlocal reseed_sh
            reseed_sh += 1
            return orig_reseed_sh()

        pl_sh.sensor.reseed_idle_baseline = _spy_sh  # type: ignore[method-assign]
        stop_sh = threading.Event()
        tm_sh = threading.Timer(0.65, stop_sh.set)
        tm_sh.start()
        try:
            pl_sh.run(_GlobalShiftSource(), stop=stop_sh, max_duration_s=3.0, idle_timeout_s=3.0, check_life_zero=False)
        finally:
            tm_sh.cancel()
        self.assertGreaterEqual(reseed_sh, 1, "全屏亮度切场（mean_diff>=12 且 med_diff>=6）应正常刷新基线")
        assert pl_sh.sensor._baseline is not None
        self.assertGreater(float(pl_sh.sensor._baseline.mean()), 25.0)

    def test_touch_dispatch_worker_50ms_stall_prevents_same_finger_collapse_and_nonblocking(self) -> None:
        """_TouchDispatchWorker 在 50ms 突发调度阻塞下：同批次绝无同指多事件、保同指最小真实间隔、不阻塞其它手指。"""
        import time as _time

        from holodreams_auto.geometry import Geometry
        from holodreams_auto.player.chart import TouchChartPlan, TouchEvent
        from holodreams_auto.player.chart_player import _TouchDispatchWorker

        geo = Geometry(1600, 720)
        # f0: 单键 tap (0.050 -> 0.092)
        # f1: 单滑 flick (0.050 -> 4 步 move -> 0.106 up)
        # f2: 阻塞结束后立即到期的另一手指并发单键 (0.102 -> 0.144)，应抢在 f0 顺延 up (0.126+) 前准点发出
        evs = [
            TouchEvent(0.050, 0, "down", 2.0, 0.0, 0.050, "tap", 1),
            TouchEvent(0.050, 1, "down", 6.0, 0.0, 0.066, "flick", 2),
            TouchEvent(0.0615, 1, "move", 6.0, -0.045, 0.066, "flick_move", 2),
            TouchEvent(0.0730, 1, "move", 6.0, -0.090, 0.066, "flick_move", 2),
            TouchEvent(0.0845, 1, "move", 6.0, -0.135, 0.066, "flick_move", 2),
            TouchEvent(0.0920, 0, "up", 2.0, 0.0, 0.050, "tap_up", 1),
            TouchEvent(0.0960, 1, "move", 6.0, -0.180, 0.066, "flick_move", 2),
            TouchEvent(0.1020, 2, "down", 10.0, 0.0, 0.102, "tap", 3),
            TouchEvent(0.1060, 1, "up", 6.0, -0.180, 0.066, "flick_up", 2),
            TouchEvent(0.1440, 2, "up", 10.0, 0.0, 0.102, "tap_up", 3),
        ]
        tplan = TouchChartPlan(music_id="stall_test", difficulty="expert", events=evs, note_assignments=[], stats={})

        class _StallTouchBackend:
            is_keyboard_lanes = False

            def __init__(self) -> None:
                self._cur_batch: list[tuple[int, str, float]] = []
                self.batches: list[list[tuple[int, str, float]]] = []
                self.per_finger: dict[int, list[tuple[str, float]]] = {}
                self._flush_count = 0

            def down(self, f: int, x: int, y: int) -> None:
                t = _time.perf_counter()
                self._cur_batch.append((f, "down", t))
                self.per_finger.setdefault(f, []).append(("down", t))

            def move(self, f: int, x: int, y: int) -> None:
                t = _time.perf_counter()
                self._cur_batch.append((f, "move", t))
                self.per_finger.setdefault(f, []).append(("move", t))

            def up(self, f: int) -> None:
                t = _time.perf_counter()
                self._cur_batch.append((f, "up", t))
                self.per_finger.setdefault(f, []).append(("up", t))

            def flush(self) -> None:
                self._flush_count += 1
                self.batches.append(list(self._cur_batch))
                self._cur_batch.clear()
                if self._flush_count == 1:
                    # 模拟首批下发后遇到 50ms 突发线程/ADB 阻塞
                    _time.sleep(0.050)

            def release_all(self) -> None:
                pass

        backend = _StallTouchBackend()
        worker = _TouchDispatchWorker(tplan, backend, geo, offset_s=0.0)  # type: ignore[arg-type]
        try:
            t0 = _time.perf_counter() + 0.02
            worker.update_clock(locked=True, t0=t0)
            deadline = _time.perf_counter() + 2.0
            while not worker.finished and _time.perf_counter() < deadline:
                _time.sleep(0.005)
            self.assertTrue(worker.finished, "50ms 阻塞后全部延后事件应正常发射完结")
        finally:
            worker.stop_and_join(timeout_s=1.0)

        # 1) 同一次 flush 批次绝不允许同一手指出现两个事件
        self.assertGreaterEqual(len(backend.batches), 6)
        for bi, batch in enumerate(backend.batches):
            fs = [f for f, _op, _t in batch]
            self.assertEqual(len(fs), len(set(fs)), f"批次 #{bi} 出现同指重复事件：{batch}")

        # 2) 单键 f0 真实按住间隔 >= 25ms（防 0ms 吞键）
        f0_evs = backend.per_finger[0]
        self.assertEqual([op for op, _t in f0_evs], ["down", "up"])
        self.assertGreaterEqual((f0_evs[1][1] - f0_evs[0][1]) * 1000.0, 25.0)

        # 3) 滑键 f1 每步 down->move / move->move 真实间隔 >= 5.8ms，末步 move->up (flick_up) >= 1.5ms（含首批 50ms 阻塞防塌陷且允许 2ms 贴尾抬手）
        f1_evs = backend.per_finger[1]
        self.assertEqual([op for op, _t in f1_evs], ["down", "move", "move", "move", "move", "up"])
        for idx in range(len(f1_evs) - 2):
            dt_ms = (f1_evs[idx + 1][1] - f1_evs[idx][1]) * 1000.0
            self.assertGreaterEqual(dt_ms, 5.8, f"f1 第 {idx}->{idx + 1} 步间隔过短：{dt_ms:.2f}ms")
        up_dt_ms = (f1_evs[-1][1] - f1_evs[-2][1]) * 1000.0
        self.assertGreaterEqual(up_dt_ms, 1.5, f"f1 末步 move->up 间隔过短：{up_dt_ms:.2f}ms")

        # 4) 另一手指 f2 准点按下不被 f0 顺延的 tap_up 阻塞（f2 down 必须早于 f0 up 且早于 f1 up）
        f2_evs = backend.per_finger[2]
        self.assertEqual([op for op, _t in f2_evs], ["down", "up"])
        self.assertLess(f2_evs[0][1], f0_evs[1][1], "f2 准点按键不应被 f0 顺延的 tap_up 阻塞")
        self.assertLess(f2_evs[0][1], f1_evs[-1][1], "f2 准点按键不应被 f1 顺延的 flick 序列阻塞")
        self.assertGreaterEqual((f2_evs[1][1] - f2_evs[0][1]) * 1000.0, 25.0)
        self.assertGreaterEqual(worker.first_action_late_ms, 0.0)

    def test_compile_chart_to_touch_flick_tail_and_straight_slide_thinning(self) -> None:
        """真实缓存谱 m0380_expert / m0141_expert：滑键末步 2ms 抬手、12ms 步长直长条瘦身 + 拐点补锚且 10 指不变量全绿。"""
        from tools.chart_play_lab import audit_touch_invariants

        targets = [
            ("m0380", 2900),  # 12ms 步长 + 拐点补锚下仍显著少于全量采样
            ("m0141", 2200),  # 12ms 步长 + 拐点补锚下仍显著少于全量采样
        ]
        checked = 0
        for mid, max_slide_moves in targets:
            p = Path("data/charts") / f"{mid}_expert.sus"
            if not p.exists():
                continue
            checked += 1
            ch = parse_holodori_sus(p.read_text(encoding="utf-8"), music_id=mid, difficulty="expert")
            tplan = compile_chart_to_touch(ch)

            self.assertEqual(tplan.stats["fallback_short_cd"], 0, f"{mid}: fallback_short_cd 应为 0")
            self.assertLessEqual(tplan.stats["peak_fingers"], 10, f"{mid}: peak_fingers 应 <= 10")

            slide_moves = sum(1 for e in tplan.events if e.reason == "slide_move")
            self.assertLess(slide_moves, max_slide_moves, f"{mid}: 直长条冗余 slide_move 未有效瘦身 ({slide_moves})")

            by_nid: dict[int, list[Any]] = {}
            for e in tplan.events:
                by_nid.setdefault(e.note_id, []).append(e)
            flick_checked = 0
            for evs in by_nid.values():
                mvs = [e for e in evs if e.reason in ("flick_move", "slide_flick_move")]
                ups = [e for e in evs if e.reason in ("flick_up", "slide_flick_up")]
                if mvs and ups:
                    flick_checked += 1
                    tail_ms = (ups[0].time_s - mvs[-1].time_s) * 1000.0
                    self.assertAlmostEqual(
                        tail_ms,
                        2.0,
                        places=3,
                        msg=f"{mid}: flick 末步 move->up 应为 2.0ms，实得 {tail_ms:.3f}ms",
                    )
            self.assertGreater(flick_checked, 0)

            inv = audit_touch_invariants(ch, tplan)
            for bad_k in (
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
            ):
                self.assertEqual(inv[bad_k], 0, f"{mid} touch invariant failed: {bad_k}={inv[bad_k]}")
        self.assertGreater(checked, 0, "应至少校验一份真实缓存谱（m0380/m0141）")

    def test_compute_early_prelock_spec_neg68_margin_and_threshold(self) -> None:
        """compute_early_prelock_spec：-68ms 满足安全上界且余量提升（|offset|+82ms），offset >= -15ms 返回 None。"""
        from holodreams_auto.config import TouchParams, VisionPlayParams
        from holodreams_auto.geometry import Geometry
        from holodreams_auto.player.chart_player import _KeyboardSensorStub, compute_early_prelock_spec
        from holodreams_auto.player.vision import VisionPlayer

        vp = VisionPlayParams()
        for w, h in ((1600, 720), (1280, 720)):
            geo = Geometry(w, h)
            sensor = VisionPlayer(
                geo,
                vp,
                TouchParams(),
                backend=_KeyboardSensorStub(),  # type: ignore[arg-type]
                record_only=True,
                offset_ms=0.0,
                note_speed=10.0,
            )
            self.assertIsNone(compute_early_prelock_spec(geo, sensor, vp, 0.0))
            self.assertIsNone(compute_early_prelock_spec(geo, sensor, vp, -15.0))
            self.assertIsNone(compute_early_prelock_spec(geo, sensor, vp, -10.0))

            spec = compute_early_prelock_spec(geo, sensor, vp, -68.0)
            self.assertIsNotNone(spec)
            assert spec is not None
            jy = float(geo.judge_y)
            hy = float(geo.motion_horizon_y)
            min_y_c = max(hy + 0.28 * max(1.0, jy - hy), 0.22 * jy)
            self.assertGreaterEqual(spec["y_early"], min_y_c, f"{w}x{h}: y_early 不应触碰顶部横幅安全上界")
            self.assertLessEqual(spec["lookahead_top"], 0.85)
            # 放宽至 |offset_ms| + 82ms 后，-68ms 的目标飞行时间应 > 原 68+68=136ms（达 ~150ms）
            self.assertGreater(spec["dt_early_s"], 0.145)
            self.assertAlmostEqual(spec["dt_early_s"], 0.150, delta=0.005)

    def test_m17_touch_flick_no_10ms_tail_stall_exit_reason_actions_total_and_gc_restore(self) -> None:
        """M1.7 回归：正常 10ms 步长 + 2ms 贴尾 flick_up 无 10ms 死停；exit_reason / actions_total 准确；disable_gc 正常与异常均恢复 GC。"""
        import gc as _gc
        import time as _time

        from holodreams_auto.config import TouchParams, VisionPlayParams
        from holodreams_auto.geometry import Geometry
        from holodreams_auto.player.chart import BpmPoint, Chart, SpeedPoint, TapNote, TouchChartPlan, TouchEvent
        from holodreams_auto.player.chart_player import ChartPlayer, _TouchDispatchWorker

        geo = Geometry(1600, 720)

        # 1) 正常滑键（10ms 步长 + 2ms flick_up）：末步 move->up 不再被强制拖到 10ms 死停
        flick_evs = [
            TouchEvent(0.040, 0, "down", 6.0, 0.0, 0.054, "flick", 1),
            TouchEvent(0.050, 0, "move", 6.0, -0.045, 0.054, "flick_move", 1),
            TouchEvent(0.060, 0, "move", 6.0, -0.090, 0.054, "flick_move", 1),
            TouchEvent(0.070, 0, "move", 6.0, -0.135, 0.054, "flick_move", 1),
            TouchEvent(0.080, 0, "move", 6.0, -0.180, 0.054, "flick_move", 1),
            TouchEvent(0.082, 0, "up", 6.0, -0.180, 0.054, "flick_up", 1),
        ]
        fplan = TouchChartPlan(music_id="m17_flick", difficulty="expert", events=flick_evs, note_assignments=[], stats={})

        class _RecordTouch:
            is_keyboard_lanes = False

            def __init__(self) -> None:
                self.ops: list[tuple[str, float]] = []

            def down(self, f: int, x: int, y: int) -> None:
                self.ops.append(("down", _time.perf_counter()))

            def move(self, f: int, x: int, y: int) -> None:
                self.ops.append(("move", _time.perf_counter()))

            def up(self, f: int) -> None:
                self.ops.append(("up", _time.perf_counter()))

            def flush(self) -> None:
                pass

            def release_all(self) -> None:
                pass

        rec = _RecordTouch()
        worker = _TouchDispatchWorker(fplan, rec, geo, offset_s=0.0)  # type: ignore[arg-type]
        try:
            worker.update_clock(locked=True, t0=_time.perf_counter() + 0.02)
            deadline = _time.perf_counter() + 1.0
            while not worker.finished and _time.perf_counter() < deadline:
                _time.sleep(0.005)
            self.assertTrue(worker.finished)
        finally:
            worker.stop_and_join(timeout_s=1.0)

        self.assertEqual([op for op, _t in rec.ops], ["down", "move", "move", "move", "move", "up"])
        tail_gap_ms = (rec.ops[-1][1] - rec.ops[-2][1]) * 1000.0
        self.assertGreaterEqual(tail_gap_ms, 1.5, f"末步 move->up 不应塌陷为 0ms：{tail_gap_ms:.2f}ms")
        self.assertLess(tail_gap_ms, 7.0, f"末步 move->up 不应被强推成 10ms 末端死停：{tail_gap_ms:.2f}ms")

        # 校验 _min_finger_gap_s 新阈值
        self.assertAlmostEqual(_TouchDispatchWorker._min_finger_gap_s("down", "flick", "move", "flick_move"), 0.006, places=6)
        self.assertAlmostEqual(_TouchDispatchWorker._min_finger_gap_s("move", "flick_move", "up", "flick_up"), 0.002, places=6)
        self.assertAlmostEqual(_TouchDispatchWorker._min_finger_gap_s("move", "slide_move", "move", "slide_move"), 0.0025, places=6)

        # 2) ChartPlayer.run()：校验 actions_total、exit_reason、raise_visual_priority=False、post_lock_yield_s 与 disable_gc 正常/异常恢复
        ch = Chart(
            music_id="m17_run",
            difficulty="expert",
            score_level=25,
            measure_count=2,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(0.0, 120.0, 0.0)],
            speeds=[SpeedPoint(0.0, 1.0, 0.0)],
            taps=[TapNote(1.0, 0.5, 2, 2, is_flick=False)],
            slides=[],
        )

        class _BlankSource:
            size = (1600, 720)

            def __init__(self, *, raise_on_grab: bool = False) -> None:
                self._raise = raise_on_grab
                self._img = np.zeros((720, 1600, 3), dtype=np.uint8)
                self.gc_states_seen: list[bool] = []

            def grab(self) -> tuple[np.ndarray, float]:
                self.gc_states_seen.append(_gc.isenabled())
                if self._raise:
                    raise RuntimeError("simulated grab crash")
                _time.sleep(0.005)
                return self._img, _time.perf_counter()

        was_gc_on = _gc.isenabled()
        if not was_gc_on:
            _gc.enable()
        try:
            # 2a) stop_signal 正常退出 + disable_gc=True（运行中 GC 关闭，退出后恢复开启）
            stop_ev = threading.Event()
            timer = threading.Timer(0.20, stop_ev.set)
            timer.start()
            src_ok = _BlankSource()
            try:
                pl = ChartPlayer(ch, geo, VisionPlayParams(), TouchParams(), _RecordTouch(), note_speed=10.0)  # type: ignore[arg-type]
                st = pl.run(
                    src_ok,
                    stop=stop_ev,
                    max_duration_s=2.0,
                    idle_timeout_s=2.0,
                    raise_visual_priority=False,
                    post_lock_yield_s=0.012,
                    disable_gc=True,
                )
            finally:
                timer.cancel()
            self.assertEqual(st.exit_reason, "stop_signal")
            self.assertEqual(st.actions_total, len(pl.plan.events))  # type: ignore[union-attr]
            self.assertGreater(st.actions_total, 0)
            self.assertTrue(any(not s for s in src_ok.gc_states_seen), "Phase 2 运行中 GC 应处于禁用状态")
            self.assertTrue(_gc.isenabled(), "正常退出后必须恢复 GC 开启")

            # 2b) hud_wait_stop 退出原因
            stop_now = threading.Event()
            stop_now.set()
            dummy_tpl = np.full((24, 24, 3), 220, dtype=np.uint8)
            pl_hud = ChartPlayer(ch, geo, VisionPlayParams(), TouchParams(), _RecordTouch(), note_speed=10.0)  # type: ignore[arg-type]
            st_hud = pl_hud.run(_BlankSource(), stop=stop_now, pause_template=dummy_tpl, disable_gc=True)
            self.assertEqual(st_hud.exit_reason, "hud_wait_stop")
            self.assertTrue(_gc.isenabled())

            # 2c) Phase 2 抛异常退出时，finally 仍必须恢复 GC 开启
            pl_err = ChartPlayer(ch, geo, VisionPlayParams(), TouchParams(), _RecordTouch(), note_speed=10.0)  # type: ignore[arg-type]
            with self.assertRaises(RuntimeError):
                pl_err.run(_BlankSource(raise_on_grab=True), disable_gc=True, raise_visual_priority=False)
            self.assertTrue(_gc.isenabled(), "异常退出后必须恢复 GC 开启")
        finally:
            if was_gc_on:
                _gc.enable()
            else:
                _gc.disable()

    def test_m0342_sparse_opening_hold_zero_conflict_preserves_lock_and_confirms_on_cluster2(self) -> None:
        """m0342 稀疏长条开局（第 0 簇长条 1.364s + 第 1 簇漏检 2.727s + 第 2 簇 4.773s）：0 冲突绝不误杀退锁；存在冲突仍快速自愈。"""
        from holodreams_auto.player.chart import BpmPoint, Chart, SlideNote, SlidePoint, SpeedPoint, TapNote
        from holodreams_auto.player.chart_sync import VisualSync
        from holodreams_auto.player.vision import _LaneAnalysis

        chart = Chart(
            music_id="m0342_sim",
            difficulty="expert",
            score_level=27,
            measure_count=8,
            wave_offset_s=0.0,
            base_bpm=132.0,
            bpms=[BpmPoint(0.0, 132.0, 0.0)],
            speeds=[SpeedPoint(0.0, 1.0, 0.0)],
            taps=[
                TapNote(beat=6.0, time_s=2.727, lane=2, width=8, is_flick=True),
                TapNote(beat=10.5, time_s=4.773, lane=0, width=2, is_flick=False),
                TapNote(beat=10.9, time_s=4.950, lane=6, width=2, is_flick=False),
            ],
            slides=[
                SlideNote(
                    channel=0,
                    is_critical=False,
                    points=[
                        SlidePoint(beat=3.0, time_s=1.364, lane=4, width=4, kind="start"),
                        SlidePoint(beat=4.5, time_s=2.045, lane=4, width=4, kind="end"),
                    ],
                )
            ],
        )

        def _make_sync() -> VisualSync:
            return VisualSync(
                chart,
                judge_y=600.0,
                y_mid=360.0,
                y_bot=540.0,
                init_v_px_ms=1.0,
                warmup_s=0.0,
            )

        def _feed_note_at(sync: VisualSync, t_arrive: float, lane: int, *, is_hold: bool = False) -> None:
            t_cross = t_arrive - sync.dt_ref_s
            v_px_s = sync.init_v_px_ms * 1000.0
            for dt in (-0.016, -0.008, 0.0, 0.008):
                tf = t_cross + dt
                by = sync.y_ref + dt * v_px_s
                ms = [_LaneAnalysis() for _ in range(6)]
                ms[lane] = _LaneAnalysis(
                    head_score=220.0,
                    head_ok=True,
                    hold_rib_ok=is_hold,
                    bar_center_y=by - 10.0,
                    bar_bot_y=by,
                    unclipped=True,
                )
                sync.feed_frame(tf, ms)

        # A) 0 冲突：首拍长条预锁准（误差 +5ms），第 1 簇 2.727s 完全漏检，越过 2.977s 常规超时不退锁，第 2 簇 4.773s 顺利确认
        true_t0 = 10.0
        sync_ok = _make_sync()
        sync_ok.mark_armed(true_t0)
        _feed_note_at(sync_ok, true_t0 + 1.364 + 0.005, lane=2, is_hold=True)
        self.assertTrue(sync_ok.state.locked)
        self.assertFalse(sync_ok.state.confirmed)

        # 持续喂入空帧到 t0 + 3.80s（远超 second_t + 0.25 = 2.977s，但早于 third_t + 0.25 = 5.023s）
        for tf in (true_t0 + 2.50, true_t0 + 3.05, true_t0 + 3.50, true_t0 + 3.80):
            sync_ok.feed_frame(tf, [_LaneAnalysis() for _ in range(6)])
        self.assertTrue(sync_ok.state.locked, "稀疏长条开局 0 冲突时不应在 2.977s 被误杀退锁")
        self.assertEqual(sync_ok.state.false_locks_reset, 0)

        # 第 2 簇 4.773s 及后续 4.950s 到达 -> 达成 3 点确认并保持高精度
        _feed_note_at(sync_ok, true_t0 + 4.773, lane=0, is_hold=False)
        _feed_note_at(sync_ok, true_t0 + 4.950, lane=3, is_hold=False)
        self.assertTrue(sync_ok.state.confirmed)
        self.assertEqual(sync_ok.state.false_locks_reset, 0)
        self.assertLess(abs(sync_ok.state.t0 - true_t0), 0.020)

        # B) 存在冲突观测（提前 1.0s 真误锁）：仍在常规超时后快速退锁自愈
        sync_bad = _make_sync()
        sync_bad.mark_armed(9.0)
        _feed_note_at(sync_bad, 9.0 + 1.364, lane=2, is_hold=True)  # 误锁 t0 ≈ 9.0
        self.assertTrue(sync_bad.state.locked)
        # 在 t = 11.15s（对应误锁 t0=9.0 下的 chart_t=2.15s，不匹配任何簇且远离长条轨道）喂入一颗冲突非长条音符
        _feed_note_at(sync_bad, 11.15, lane=5, is_hold=False)
        # 越过常规 second_t + 0.25 (9.0 + 2.727 + 0.25 = 11.977s) 即刻触发退锁
        sync_bad.feed_frame(12.05, [_LaneAnalysis() for _ in range(6)])
        self.assertEqual(sync_bad.state.false_locks_reset, 1, "存在冲突观测的真误锁必须按常规超时快速退锁")

    def test_m0136_easy_sparse_tap_opening_preserves_lock_and_confirms_on_cluster2(self) -> None:
        """m0136 EASY 稀疏主线 Tap 开局（1.395s / 2.791s 漏检 / 5.581s）：0 冲突保住正确 t0 并由第 2 簇确认；存在冲突仍快退。"""
        from holodreams_auto.player.chart import BpmPoint, Chart, SpeedPoint, TapNote
        from holodreams_auto.player.chart_sync import VisualSync
        from holodreams_auto.player.vision import _LaneAnalysis

        chart = Chart(
            music_id="m0136_easy_sim",
            difficulty="easy",
            score_level=10,
            measure_count=8,
            wave_offset_s=0.0,
            base_bpm=129.0,
            bpms=[BpmPoint(0.0, 129.0, 0.0)],
            speeds=[SpeedPoint(0.0, 1.0, 0.0)],
            taps=[
                TapNote(beat=3.0, time_s=1.395, lane=6, width=4, is_flick=False),   # keys [3, 4]
                TapNote(beat=6.0, time_s=2.791, lane=2, width=4, is_flick=False),   # keys [1, 2]
                TapNote(beat=12.0, time_s=5.581, lane=6, width=6, is_flick=False),  # keys [3, 4, 5]
                TapNote(beat=13.0, time_s=6.046, lane=0, width=4, is_flick=False),  # keys [0, 1]
            ],
            slides=[],
        )

        def _make_sync() -> VisualSync:
            return VisualSync(
                chart,
                judge_y=600.0,
                y_mid=360.0,
                y_bot=540.0,
                init_v_px_ms=1.0,
                warmup_s=0.0,
            )

        def _feed_tap_at(sync: VisualSync, t_arrive: float, lane: int) -> None:
            t_cross = t_arrive - sync.dt_ref_s
            v_px_s = sync.init_v_px_ms * 1000.0
            for dt in (-0.016, -0.008, 0.0, 0.008):
                tf = t_cross + dt
                by = sync.y_ref + dt * v_px_s
                ms = [_LaneAnalysis() for _ in range(6)]
                ms[lane] = _LaneAnalysis(
                    head_score=220.0,
                    head_ok=True,
                    hold_rib_ok=False,
                    bar_center_y=by - 10.0,
                    bar_bot_y=by,
                    unclipped=True,
                )
                sync.feed_frame(tf, ms)

        # A) 0 冲突：首拍主线插值 Tap 预锁准，第 1 簇 2.791s 漏检，越过 3.041s 常规超时绝不退锁，第 2 簇到达后顺利确认
        true_t0 = 10.0
        sync_ok = _make_sync()
        sync_ok.mark_armed(true_t0)
        _feed_tap_at(sync_ok, true_t0 + 1.395 + 0.004, lane=3)
        self.assertTrue(sync_ok.state.locked)
        self.assertFalse(sync_ok.state.confirmed)
        self.assertFalse(sync_ok._provisional_is_early)
        self.assertFalse(sync_ok._provisional_is_fallback)

        for tf in (true_t0 + 2.80, true_t0 + 3.15, true_t0 + 4.20, true_t0 + 5.10):
            sync_ok.feed_frame(tf, [_LaneAnalysis() for _ in range(6)])
        self.assertTrue(sync_ok.state.locked, "m0136 EASY 稀疏主线 Tap 开局 0 冲突时不应在 3.041s 被误杀退锁")
        self.assertEqual(sync_ok.state.false_locks_reset, 0)

        _feed_tap_at(sync_ok, true_t0 + 5.581, lane=4)
        _feed_tap_at(sync_ok, true_t0 + 6.046, lane=0)
        self.assertTrue(sync_ok.state.confirmed)
        self.assertEqual(sync_ok.state.false_locks_reset, 0)
        self.assertLess(abs(sync_ok.state.t0 - true_t0), 0.020)

        # B) 存在冲突观测（假预锁）：越过常规 second_t + 0.25 立即退锁自愈
        sync_bad = _make_sync()
        sync_bad.mark_armed(9.0)
        _feed_tap_at(sync_bad, 9.0 + 1.395, lane=3)  # 误锁 t0 ≈ 9.0
        self.assertTrue(sync_bad.state.locked)
        _feed_tap_at(sync_bad, 9.0 + 2.10, lane=5)   # 冲突观测
        sync_bad.feed_frame(9.0 + 2.791 + 0.30, [_LaneAnalysis() for _ in range(6)])
        self.assertEqual(sync_bad.state.false_locks_reset, 1, "存在冲突观测时稀疏 Tap 开局必须按常规超时快速退锁")

    def test_v81_dup_frame_skip_update_clock_no_notify_multi_pause_streak5_and_early_anti_chain(self) -> None:
        """v8.1 回归：重复帧跳过、update_clock 零变化免 notify、多人 pause_streak>=5 武装及高位 early 抗噪与退锁后禁用防连环假锁。"""
        from holodreams_auto.config import TouchParams, VisionPlayParams
        from holodreams_auto.geometry import Geometry
        from holodreams_auto.player.chart import BpmPoint, Chart, SpeedPoint, TapNote, compile_6key_plan, compile_chart_to_touch
        from holodreams_auto.player.chart_player import ChartPlayer, _ChartDispatchWorker, _TouchDispatchWorker
        from holodreams_auto.player.chart_sync import ObservedNote, VisualSync
        from holodreams_auto.player.clock import now as _clock_now
        from holodreams_auto.player.guard import MATCH_THRESHOLD, PAUSE_POS, load_template
        from holodreams_auto.player.vision import _LaneAnalysis

        chart = Chart(
            music_id="v81_sim",
            difficulty="expert",
            score_level=28,
            measure_count=8,
            wave_offset_s=0.0,
            base_bpm=120.0,
            bpms=[BpmPoint(0.0, 120.0, 0.0)],
            speeds=[SpeedPoint(0.0, 1.0, 0.0)],
            taps=[
                TapNote(beat=4.0, time_s=2.0, lane=0, width=2, is_flick=False),
                TapNote(beat=5.0, time_s=2.5, lane=4, width=2, is_flick=False),
                TapNote(beat=6.0, time_s=3.0, lane=8, width=2, is_flick=False),
            ],
            slides=[],
        )
        geo = Geometry(1600, 720)

        class _NoopBackend:
            is_keyboard_lanes = False

            def down(self, f, x, y):
                pass

            def move(self, f, x, y):
                pass

            def up(self, f):
                pass

            def flush(self):
                pass

            def release_all(self):
                pass

        # 1) _ChartDispatchWorker 与 _TouchDispatchWorker：locked 未变且 |Δt0| < 1e-4 时直接早退不抢锁不 notify
        plan_6k = compile_6key_plan(chart)
        plan_tc = compile_chart_to_touch(chart)
        workers_to_check = (
            _ChartDispatchWorker(plan_6k, _NoopBackend(), [300, 420, 540, 660, 780, 900], 600, record_only=True),  # type: ignore[arg-type]
            _TouchDispatchWorker(plan_tc, _NoopBackend(), geo, record_only=True),  # type: ignore[arg-type]
        )
        for w in workers_to_check:
            try:
                notify_cnt = {"n": 0}
                orig_notify = w._cv.notify

                def _count_notify(*a, _orig=orig_notify, _c=notify_cnt, **kw):
                    _c["n"] += 1
                    return _orig(*a, **kw)

                w._cv.notify = _count_notify  # type: ignore[method-assign]
                w.update_clock(locked=True, t0=100.0)
                self.assertEqual(notify_cnt["n"], 1)
                # 零变化或 <0.1ms 微漂均应早退，不触发 notify
                w.update_clock(locked=True, t0=100.0)
                w.update_clock(locked=True, t0=100.00005)
                self.assertEqual(notify_cnt["n"], 1)
                # >=0.1ms 真实变化正常唤醒
                w.update_clock(locked=True, t0=100.00025)
                self.assertEqual(notify_cnt["n"], 2)
            finally:
                w.stop_and_join()

        # 2) ChartPlayer Phase 2 重复帧跳过：同一时间戳返回多次只处理 1 帧
        stop_ev = threading.Event()

        class _DupFrameSource:
            size = (1600, 720)

            def __init__(self) -> None:
                self.calls = 0
                self._buf = np.zeros((220, 1600, 3), dtype=np.uint8)
                self._full = np.zeros((720, 1600, 3), dtype=np.uint8)

            def grab(self):
                return self._full, 1.0

            def grab_region(self, y0: int, y1: int):
                self.calls += 1
                if self.calls >= 8:
                    stop_ev.set()
                # 连续 5 次返回相同时间戳 10.0，第 6 次起递增
                ts = 10.0 if self.calls <= 5 else 10.0 + 0.016 * (self.calls - 5)
                return self._buf[: max(1, y1 - y0)], ts

        src_dup = _DupFrameSource()
        pl_dup = ChartPlayer(chart, geo, VisionPlayParams(), TouchParams(), _NoopBackend(), note_speed=10.0)  # type: ignore[arg-type]
        st_dup = pl_dup.run(src_dup, stop=stop_ev, max_duration_s=2.0, idle_timeout_s=2.0)
        self.assertGreaterEqual(src_dup.calls, 8)
        self.assertLess(st_dup.frames, src_dup.calls - 2, f"重复时间戳帧应被跳过：frames={st_dup.frames}, calls={src_dup.calls}")

        # 3) 多人模式（check_life_zero=False）必须 pause_streak >= 5 才武装，4 帧闪现不得武装
        tpl = load_template()
        self.assertIsNotNone(tpl)
        assert tpl is not None
        hud_no_life = np.full((720, 1280, 3), 20, dtype=np.uint8)
        th, tw = tpl.shape[:2]
        hud_no_life[PAUSE_POS[1] : PAUSE_POS[1] + th, PAUSE_POS[0] : PAUSE_POS[0] + tw] = tpl
        blank_1280 = np.full((720, 1280, 3), 20, dtype=np.uint8)

        class _FlashPauseSource:
            size = (1280, 720)

            def __init__(self, streak_len: int) -> None:
                self.streak_len = streak_len
                self.n = 0
                self._last_ts = 0.0

            def grab(self):
                self.n += 1
                ts = max(_clock_now(), self._last_ts + 0.001)
                self._last_ts = ts
                if self.n <= self.streak_len:
                    return hud_no_life, ts
                return blank_1280, ts

        stop4 = threading.Event()

        class _Flash4Src(_FlashPauseSource):
            def grab(self):
                frm, ts = super().grab()
                if self.n >= 6:
                    stop4.set()
                return frm, ts

        pl_m4 = ChartPlayer(chart, Geometry(1280, 720), VisionPlayParams(), TouchParams(), _NoopBackend(), note_speed=10.0)  # type: ignore[arg-type]
        st_m4 = pl_m4.run(_Flash4Src(4), stop=stop4, pause_template=tpl, check_life_zero=False, max_duration_s=2.0)
        self.assertEqual(st_m4.exit_reason, "hud_wait_stop", "多人模式 4 帧暂停闪现不得提前武装")

        stop5 = threading.Event()

        class _Flash5Src(_FlashPauseSource):
            def grab(self):
                frm, ts = super().grab()
                if self.n >= 7:
                    stop5.set()
                return frm, ts

        pl_m5 = ChartPlayer(chart, Geometry(1280, 720), VisionPlayParams(), TouchParams(), _NoopBackend(), note_speed=10.0)  # type: ignore[arg-type]
        st_m5 = pl_m5.run(_Flash5Src(5), stop=stop5, pause_template=tpl, check_life_zero=False, max_duration_s=2.0)
        self.assertEqual(st_m5.exit_reason, "stop_signal", "多人模式连续 5 帧稳定暂停键应正常武装进入 Phase 2")

        # 4) VisualSync 高位 early_fallback 噪声门控 + 多轨闪烁禁锁 + false_locks_reset > 0 后禁用 early 单点预锁
        sync_e = VisualSync(
            chart,
            judge_y=600.0,
            y_mid=360.0,
            y_bot=540.0,
            init_v_px_ms=1.0,
            warmup_s=0.0,
            y_early=320.0,
            y_early_mid=280.0,
            y_early_bot=360.0,
            dt_early_s=0.28,
            v_early_px_ms=1.0,
        )
        sync_e.mark_armed(10.0)

        # (a) 低分非插值 early_fallback (score=160 < 175) 必须被拒绝
        low_fb = ObservedNote(
            t_arrive=12.0, t_cross=11.72, t_detect=11.73, lane=0, y_bot_obs=330.0,
            samples=2, interpolated=False, v_local=1.0, score=160.0, is_early=True,
        )
        sync_e._try_initial_lock(low_fb, batch_lanes=frozenset({0}))
        self.assertFalse(sync_e.state.locked, "高位非插值兜底分 < 175 禁止触发预锁")

        # (b) 同帧多轨闪烁（batch_lanes={0,1,2,3} 超过 max(2, len(first_keys)=1)）禁止触发高位单点预锁
        flash_e = ObservedNote(
            t_arrive=12.0, t_cross=11.72, t_detect=11.73, lane=0, y_bot_obs=320.0,
            samples=3, interpolated=True, v_local=1.0, score=220.0, is_early=True,
        )
        sync_e._try_initial_lock(flash_e, batch_lanes=frozenset({0, 1, 2, 3}))
        self.assertFalse(sync_e.state.locked, "同帧多轨闪烁禁止触发高位单点预锁")

        # (c) 发生过 1 次误锁回退后（false_locks_reset > 0），彻底禁用 early 单点预锁防连环假锁
        sync_e.state.false_locks_reset = 1
        good_e = ObservedNote(
            t_arrive=12.0, t_cross=11.72, t_detect=11.73, lane=0, y_bot_obs=320.0,
            samples=3, interpolated=True, v_local=1.0, score=240.0, is_early=True,
        )
        sync_e._try_initial_lock(good_e, batch_lanes=frozenset({0}))
        self.assertFalse(sync_e.state.locked, "已发生过误锁回退后必须禁用 early 单点预锁")

    def test_song_title_greek_confusables_and_modifier_apostrophe(self) -> None:
        """希腊形近字母（ω cat / ω猫）与修饰撇号（Sʼil vous President）在看谱解析、自动识曲与选曲匹配中均能准确命中且零新增碰撞。"""
        import re as _re
        import unicodedata as _ud
        from holodreams_auto.nav.screens import normalize_song_query, song_title_matches
        from holodreams_auto.nav.song_detect import detect_song_and_difficulty_from_ocr
        from holodreams_auto.player.chart import _is_internal_music_id, _normalize_song_title
        from holodreams_auto.result_reader import OcrItem

        # 1) 归一化函数单测：希腊形近字母 + 修饰字母撇号
        self.assertEqual(_normalize_song_title("ω cat"), "wcat")
        self.assertEqual(_normalize_song_title("ϖ cat"), "wcat")
        self.assertEqual(_normalize_song_title("ώ cat"), "wcat")
        self.assertEqual(_normalize_song_title("ω猫"), "w猫")
        self.assertEqual(_normalize_song_title("S\u02bcil vous President"), "silvouspresident")
        self.assertEqual(_normalize_song_title("S\u02bbil\u02b9 vous"), "silvous")
        self.assertEqual(_normalize_song_title("αβεηικμνορτυχ"), "abenikuvoptux")

        self.assertEqual(normalize_song_query("ω cat"), "wcat")
        self.assertEqual(normalize_song_query("ϖ cat"), "wcat")
        self.assertEqual(normalize_song_query("ω猫"), "w猫")
        self.assertEqual(normalize_song_query("S\u02bcil vous President"), "silvouspresident")

        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            self._write_sample_index(cache)
            idx_path = cache / "song_index.json"
            payload = json.loads(idx_path.read_text(encoding="utf-8"))
            payload["songs"]["m0074"] = {
                "music_id": "m0074",
                "titles": {"eng": "ω cat", "chs": "ω cat", "jpn": "ω猫"},
                "difficulties": {
                    "easy": {"level": 9},
                    "normal": {"level": 16},
                    "hard": {"level": 23},
                    "expert": {"level": 28},
                },
            }
            payload["songs"]["m0077"] = {
                "music_id": "m0077",
                "titles": {"eng": "S\u02bcil vous President", "chs": "S\u02bcil vous President", "jpn": "シル・ヴ・プレジデント"},
                "difficulties": {
                    "easy": {"level": 5},
                    "normal": {"level": 11},
                    "hard": {"level": 21},
                    "expert": {"level": 25},
                },
            }
            payload["count"] = len(payload["songs"])
            idx_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

            # 2) resolve_song 命中 m0074 与 m0077
            for query, lv in (
                ("w cat", 28),
                ("wcat", None),
                ("W cat", None),
                ("w猫", None),
                ("ω cat", None),
            ):
                hit = resolve_song(query, "expert", level=lv, cache_dir=cache, auto_fetch=False)
                self.assertIsNotNone(hit, f"query={query!r} 应命中 m0074")
                assert hit is not None
                self.assertEqual(hit[0], "m0074", f"query={query!r} 命中曲目错误: {hit[0]}")

            for query in ("S'il vous President", "Sil vous President", "S\u02bcil vous President"):
                hit = resolve_song(query, "expert", cache_dir=cache, auto_fetch=False)
                self.assertIsNotNone(hit, f"query={query!r} 应命中 m0077")
                assert hit is not None
                self.assertEqual(hit[0], "m0077", f"query={query!r} 命中曲目错误: {hit[0]}")

            # 3) detect_song_and_difficulty_from_ocr 识别编队确认页 wcat + EXPERT + 28
            ocr_items = [
                OcrItem(360, 120, 120, 32, "wcat"),
                OcrItem(500, 120, 90, 28, "EXPERT"),
                OcrItem(600, 120, 40, 28, "28"),
            ]
            det = detect_song_and_difficulty_from_ocr(ocr_items, cache_dir=cache, auto_fetch=False)
            self.assertIsNotNone(det)
            assert det is not None
            self.assertEqual(det[0], "m0074")
            self.assertEqual(det[3], "expert")

            # 4) 负例防回归：短词 / 无关词不得误命中
            for bad_q in ("cat", "w", "xyz", "ok"):
                self.assertIsNone(
                    resolve_song(bad_q, "expert", cache_dir=cache, auto_fetch=False),
                    f"负例 {bad_q!r} 绝不应误匹配",
                )

        # 5) 选曲列表匹配 song_title_matches 正例与负例
        for cand, query in (
            ("w cat", "ω cat"),
            ("wcat", "ω cat"),
            ("W cat", "ω cat"),
            ("w猫", "ω猫"),
            ("S'il vous President", "S\u02bcil vous President"),
            ("Sil vous President", "S\u02bcil vous President"),
        ):
            self.assertTrue(song_title_matches(cand, query), f"应匹配: cand={cand!r}, query={query!r}")

        for cand, query in (
            ("cat", "ω cat"),
            ("w", "ω cat"),
            ("BIBBIDIBA", "ω cat"),
            ("President", "ω cat"),
        ):
            self.assertFalse(song_title_matches(cand, query), f"不应误匹配: cand={cand!r}, query={query!r}")

        # 6) 若本地存在真实曲库索引，校验映射未在正式曲（music_id < 9000）中引入任何新增同名碰撞
        real_idx_path = Path("data/charts/song_index.json")
        if real_idx_path.is_file():
            real_songs = json.loads(real_idx_path.read_text(encoding="utf-8")).get("songs", {})

            def _legacy_norm(t: str) -> str:
                return _re.sub(r"[\s\W_]+", "", _ud.normalize("NFKC", str(t or "")).strip().lower())

            legacy_map: dict[str, set[str]] = {}
            new_map: dict[str, set[str]] = {}
            for mid, info in real_songs.items():
                if _is_internal_music_id(mid) or not isinstance(info, dict):
                    continue
                for title in (info.get("titles") or {}).values():
                    old_k = _legacy_norm(str(title or ""))
                    if old_k:
                        legacy_map.setdefault(old_k, set()).add(mid)
                    new_k = _normalize_song_title(str(title or ""))
                    if new_k:
                        new_map.setdefault(new_k, set()).add(mid)

            legacy_pairs = {
                tuple(sorted((a, b)))
                for mids in legacy_map.values()
                if len(mids) > 1
                for i, a in enumerate(sorted(mids))
                for b in sorted(mids)[i + 1 :]
            }
            new_pairs = {
                tuple(sorted((a, b)))
                for mids in new_map.values()
                if len(mids) > 1
                for i, a in enumerate(sorted(mids))
                for b in sorted(mids)[i + 1 :]
            }
            added_collisions = new_pairs - legacy_pairs
            self.assertEqual(added_collisions, set(), f"归一化映射在正式曲库中引入了新增碰撞: {added_collisions}")


if __name__ == "__main__":
    unittest.main()
