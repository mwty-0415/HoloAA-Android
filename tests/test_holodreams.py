"""HoloDreams-Auto 单元测试套件（同时兼容 unittest 与 pytest）。"""

from __future__ import annotations

import datetime
import tempfile
import unittest
from pathlib import Path

import numpy as np

from holodreams_auto.agent.params import ParamError, agent_argv, device_from_controller
from holodreams_auto.cli import build_parser
from holodreams_auto.commands import overlay_geometry, overlay_grid
from holodreams_auto.config import (
    DIFFICULTIES,
    GLOBAL_PACKAGE,
    JP_PACKAGE,
    PLAY_METHODS,
    AutoTuneParams,
    Config,
    apply_override,
    load_config,
    save_config,
)
from holodreams_auto.geometry import Geometry, GeometryParams, Span
from holodreams_auto.nav.daily import (
    DAILY_JOBS,
    _free_pack_buy_button,
    free_buys,
    gem_balance,
    page_title,
    shop_free_buys,
)
from holodreams_auto.nav.lang import localize
from holodreams_auto.nav.navigator import (
    BTN_LB_RECOVER_PLUS,
    BTN_MULTI_DIFFICULTIES,
    BTN_MULTI_END,
    BTN_MULTI_LB_COST,
    plan_refill,
)
from holodreams_auto.nav.screens import (
    LbDrink,
    Screen,
    classify,
    lb_bar_held,
    lb_item_owned,
    lb_preview,
    unit_confirm_song,
)
from holodreams_auto.player.guard import pause_score
from holodreams_auto.player.vision import VisionPlayer
from holodreams_auto.records import PlayResult, RecordStore, game_day, game_week
from holodreams_auto.result_reader import (
    EventRewards,
    OcrItem,
    ResultCounts,
    merge,
    parse_event_rewards,
    parse_fast_slow,
    parse_totals,
)
from holodreams_auto.runner import AutoTune, Runner


class TestHoloDreamsAuto(unittest.TestCase):
    def test_config_roundtrip_and_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            cfg = Config()
            apply_override(cfg, "device.backend", "pc")
            apply_override(cfg, "game.difficulty", "hard")
            apply_override(cfg, "game.lb_cost", "3")
            apply_override(cfg, "geometry.judge_y", "0.805")
            self.assertEqual(cfg.device.backend, "pc")
            self.assertEqual(cfg.game.difficulty, "hard")
            self.assertEqual(cfg.game.lb_cost, 3)
            self.assertAlmostEqual(cfg.geometry.judge_y, 0.805, places=6)

            cfg_file = tmp_path / "config.yaml"
            save_config(cfg, cfg_file)
            loaded = load_config(cfg_file)
            self.assertEqual(loaded.device.backend, "pc")
            self.assertEqual(loaded.game.difficulty, "hard")
            self.assertEqual(loaded.game.lb_cost, 3)

    def test_geometry_and_overlays(self) -> None:
        geo = Geometry(1280, 720, GeometryParams(lanes=6))
        self.assertTrue(500 < geo.judge_y < 650)
        xs = [geo.lane_x(i) for i in range(6)]
        self.assertEqual(xs, sorted(xs))
        self.assertEqual(len({round(x) for x in xs}), 6)

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        ov = overlay_geometry(frame, geo, Config())
        self.assertEqual(ov.shape, frame.shape)
        self.assertGreater(int(ov.sum()), 0)

        grid = overlay_grid(frame)
        self.assertEqual(grid.shape, frame.shape)
        self.assertGreater(int(grid.sum()), 0)

    def test_multilingual_localization_5_languages(self) -> None:
        cases = [
            # 简体中文
            ("全部领取", "一键领取"),
            ("红色钻石", "红色钻石"),
            ("蓝色钻石", "蓝色钻石"),
            ("扭蛋", "扭蛋"),
            ("礼物", "礼物"),
            # 繁體中文 -> 简体中文
            ("禮物", "礼物"),
            ("全部領取", "一键领取"),
            ("通知", "通知"),
            # 日本語 -> 简体中文
            ("プレゼント", "礼物"),
            ("一括受取", "一键领取"),
            ("ミッションパス", "任务通行证"),
            ("1日1回限定", "每日1次限定"),
            ("レッドダイヤ", "红色钻石"),
            ("ブルーダイヤを0個消費して", "消耗0个蓝色钻石"),
            ("ガチャ", "扭蛋"),
            ("オートチケット", "自动券"),
            ("ブーストドリンク", "LIVE BOOST饮料"),
            ("タイトルへ戻る", "返回标题画面"),
            # English -> 简体中文
            ("Claim All", "一键领取"),
            ("Mission Pass", "任务通行证"),
            ("1x Daily Paid", "每日1次限定"),
            ("Blue Diamond", "蓝色钻石"),
            ("Red Diamond", "红色钻石"),
            ("Gacha", "扭蛋"),
            ("Boost Drink", "LIVE BOOST饮料"),
            # 한국어 -> 简体中文
            ("선물함", "礼物"),
            ("모두 받기", "一键领取"),
            ("미션 패스", "任务通行证"),
            ("1일 1회 한정", "每日1次限定"),
            ("블루 다이아", "蓝色钻石"),
            ("레드 다이아", "红色钻石"),
            ("뽑기", "扭蛋"),
            ("부스트 드링크", "LIVE BOOST饮料"),
        ]
        for raw_text, expected_sub in cases:
            with self.subTest(raw_text=raw_text):
                loc = localize(raw_text)
                self.assertIn(expected_sub, loc, f"{raw_text!r} -> {loc!r}")

    def test_screen_classification(self) -> None:
        title_items = [OcrItem(580, 560, 120, 40, localize("TAP TO START"))]
        self.assertIs(classify(title_items), Screen.TITLE)

        # 左上角页面标题识别（礼物、编队确认）
        gift_items = [OcrItem(100, 20, 120, 40, localize("プレゼント"))]
        self.assertEqual(page_title(gift_items), "礼物")

        unit_items = [
            OcrItem(1080, 630, 140, 40, "LIVESTART"),
            OcrItem(920, 560, 80, 35, "AUTO"),
        ]
        self.assertIs(classify(unit_items), Screen.UNIT_CONFIRM)

        # 实机简体中文关键界面分类与结算读取验证
        unit_cn = [
            OcrItem(1067, 124, 116, 27, "总推荐编队"),
            OcrItem(1066, 42, 56, 25, "0/10 0"),
            OcrItem(436, 644, 63, 23, "AUTO"),
            OcrItem(1130, 644, 46, 25, "决定"),
            OcrItem(60, 28, 95, 25, "OX90GHOST"),
            OcrItem(168, 31, 69, 24, "EASY"),
        ]
        self.assertIs(classify(unit_cn), Screen.UNIT_CONFIRM)
        self.assertEqual(lb_bar_held(unit_cn), 0)
        self.assertEqual(unit_confirm_song(unit_cn), ("GHOST", "easy"))

        # 实机 SOLO 编队确认页含「总推荐编队 / 服装技能 / 小队总分 / 还剩1K次 / AUTO / 决定」不得误判为共同演出难度页
        solo_1k = [
            OcrItem(1067, 124, 116, 27, "总推荐编队"),
            OcrItem(478, 451, 78, 23, "服装技能"),
            OcrItem(929, 487, 96, 24, "小队总分"),
            OcrItem(462, 596, 102, 23, "还剩1K次"),
            OcrItem(436, 644, 63, 23, "AUTO"),
            OcrItem(1130, 644, 46, 25, "决定"),
            OcrItem(29, 31, 180, 23, "HPEKORISER"),
            OcrItem(227, 33, 90, 21, "EXPERT"),
        ]
        self.assertIs(classify(solo_1k), Screen.UNIT_CONFIRM)

        song_cn = [
            OcrItem(140, 540, 60, 22, "EASY"),
            OcrItem(220, 540, 80, 22, "NORMAL"),
            OcrItem(310, 540, 60, 22, "HARD"),
            OcrItem(1130, 644, 46, 25, "决定"),
        ]
        self.assertIs(classify(song_cn), Screen.SONG_SELECT)

        self.assertIs(
            classify([OcrItem(420, 180, 90, 28, "用道具"), OcrItem(720, 180, 90, 28, "用钻石")]),
            Screen.LB_RECOVER,
        )
        self.assertIs(
            classify([OcrItem(520, 360, 220, 30, "是否从头开始演出？"), OcrItem(495, 530, 60, 25, "算了"), OcrItem(725, 530, 60, 25, "重试")]),
            Screen.RETRY_CONFIRM,
        )
        self.assertIs(
            classify([OcrItem(476, 308, 335, 92, "暂停"), OcrItem(559, 420, 145, 29, "演出已暂停。"), OcrItem(333, 508, 77, 27, "放弃"), OcrItem(875, 509, 90, 26, "返回演出")]),
            Screen.PAUSE,
        )

        result_cn = [
            OcrItem(105, 18, 78, 26, "游戏结果"),
            OcrItem(104, 49, 114, 33, "结算"),
            OcrItem(876, 86, 77, 24, "SCORE"),
            OcrItem(1038, 84, 189, 29, "NEW RECORD!"),
            OcrItem(924, 118, 300, 46, "01801196"),
            OcrItem(667, 255, 127, 27, "PERFECT"),
            OcrItem(849, 254, 76, 28, "0265"),
            OcrItem(979, 265, 81, 21, "COMBO"),
            OcrItem(665, 294, 96, 27, "GREAT"),
            OcrItem(850, 294, 73, 28, "0000"),
            OcrItem(1022, 308, 137, 44, "0148"),
            OcrItem(666, 334, 90, 27, "GOOD"),
            OcrItem(849, 334, 75, 27, "0000"),
            OcrItem(974, 367, 52, 24, "FAST"),
            OcrItem(1109, 369, 60, 20, "SLOW"),
            OcrItem(666, 374, 64, 28, "BAD"),
            OcrItem(850, 374, 74, 27, "0000"),
            OcrItem(665, 414, 73, 27, "MISS"),
            OcrItem(849, 414, 74, 27, "0001"),
            OcrItem(1086, 640, 98, 30, "→下一步"),
        ]
        self.assertIs(classify(result_cn), Screen.RESULT)
        totals = parse_totals(result_cn, 1280)
        fast, slow = parse_fast_slow(result_cn, 1280)
        merged = merge(totals, fast, slow)
        self.assertEqual(merged.score, 1801196)
        self.assertEqual(merged.combo, 148)
        self.assertEqual(merged.counts, {"perfect": 265, "great": 0, "good": 0, "bad": 0, "miss": 1})
        self.assertEqual(merged.fast, {})
        self.assertEqual(merged.slow, {})

    def test_shop_safety_checks(self) -> None:
        # 1. 顶栏红色钻石余额读取（兼容千分位逗号与实机纯数字格式）
        top_items = [
            OcrItem(1040, 18, 100, 30, "3,450"),
        ]
        self.assertEqual(gem_balance(top_items), 3450)
        self.assertEqual(gem_balance([OcrItem(898, 42, 57, 25, "2350")]), 2350)

        # 2. 商店免费商品筛选：只选「免费」且紧邻「购买」按钮的项，且过滤「Sold out / 还剩0次！」售罄卡片与红/蓝钻商品
        shop_items = [
            OcrItem(520, 320, 80, 30, "免费"),
            OcrItem(520, 360, 80, 35, "购买"),
            OcrItem(820, 320, 120, 30, "100红色钻石"),
            OcrItem(820, 360, 80, 35, "购买"),
        ]
        buys = shop_free_buys(shop_items)
        self.assertEqual(len(buys), 1)
        self.assertTrue(500 <= buys[0][0] <= 600)

        sold_out_items = [
            OcrItem(922, 272, 311, 81, "Ld Out Sold out Sold.o"),
            OcrItem(945, 297, 87, 21, "还剩0次！"),
            OcrItem(982, 351, 192, 23, "每周刷新！免费礼包"),
            OcrItem(1063, 429, 80, 40, "免费"),
        ]
        self.assertEqual(free_buys(sold_out_items), [])

        # 3. 购买确认弹窗校验：仅「免费」且价格区无「钻石」「付费」或余额扣减时放行
        safe_dialog = [
            OcrItem(440, 620, 100, 40, "算了"),
            OcrItem(760, 620, 100, 40, "购买"),
            OcrItem(820, 530, 80, 30, "免费"),
        ]
        self.assertIsNotNone(_free_pack_buy_button(safe_dialog))

        gem_dialog = [
            OcrItem(440, 620, 100, 40, "算了"),
            OcrItem(760, 620, 100, 40, "购买"),
            OcrItem(820, 530, 80, 30, "免费"),
            OcrItem(820, 560, 120, 30, "红色钻石"),
        ]
        self.assertIsNone(_free_pack_buy_button(gem_dialog))

        deduct_dialog = [
            OcrItem(440, 620, 100, 40, "算了"),
            OcrItem(760, 620, 100, 40, "购买"),
            OcrItem(820, 530, 80, 30, "免费"),
            OcrItem(260, 530, 160, 30, "2350 -> 2100"),
        ]
        self.assertIsNone(_free_pack_buy_button(deduct_dialog))

    def test_boost_drink_refill_plan(self) -> None:
        drinks = [
            LbDrink(name="LIVE BOOST饮料（小）", lb=1, owned=5, chosen=0, y=280),
            LbDrink(name="LIVE BOOST饮料（大）", lb=10, owned=2, chosen=0, y=400),
        ]
        plan = plan_refill(drinks, need=3, budget=5)
        self.assertEqual(plan, [3, 0])

    def test_vision_player_synthetic_notes(self) -> None:
        cfg = Config()
        geo = Geometry(1280, 720, cfg.geometry)
        vp = VisionPlayer(geo, cfg.play.vision, cfg.play.touch, backend=None, record_only=True)
        stats = vp.last_stats

        bg = np.full((720, 1280, 3), 20, dtype=np.uint8)
        vp.step(bg, 0.0, stats, record_only=True)
        self.assertEqual(stats.taps, 0)

        f2 = bg.copy()
        hx0, hx1 = vp.lane_cols_head[0]
        f2[vp.y_mid : vp.y_bot, hx0:hx1] = (240, 240, 240)
        fx0, fx1 = vp.lane_cols_head[3]
        f2[vp.y_mid : vp.y_bot, fx0:fx1] = (80, 80, 250)
        vp.step(f2, 0.10, stats, record_only=True)
        self.assertEqual(stats.taps, 1)
        self.assertEqual(stats.flicks, 1)

    def test_autotune_and_records(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            at = AutoTune(AutoTuneParams(enabled=True, min_samples=10, gain_ms=10.0, max_step_ms=3.0), initial_ms=0.0)
            counts = ResultCounts(
                counts={"perfect": 500, "great": 20, "good": 0, "miss": 0},
                fast={"perfect": 12, "great": 16, "good": 0},
                slow={"perfect": 2, "great": 4, "good": 0},
                score=1250000,
                combo=520,
            )
            new_off = at.update(counts)
            self.assertGreater(new_off, 0.0)

            store = RecordStore(tmp_path)
            store.append(
                PlayResult(
                    ts=1730000000.0,
                    title="Shiny Smily Story",
                    difficulty="expert",
                    counts=counts,
                    offset_ms=new_off,
                    max_late_ms=2.1,
                    sent=1040,
                )
            )
            hist = store.history()
            self.assertEqual(len(hist), 1)
            self.assertEqual(hist[0].title, "Shiny Smily Story")

            tz_utc8 = datetime.timezone(datetime.timedelta(hours=8))
            before_reset = datetime.datetime(2026, 1, 2, 3, 30, tzinfo=tz_utc8).timestamp()
            after_reset = datetime.datetime(2026, 1, 2, 4, 30, tzinfo=tz_utc8).timestamp()
            self.assertEqual(str(game_day(before_reset)), "2026-01-01")
            self.assertEqual(str(game_day(after_reset)), "2026-01-02")

    def test_agent_params_and_cli_parser(self) -> None:
        win_ctrl = {"type": "Win32"}
        self.assertEqual(device_from_controller(win_ctrl), {"device.backend": "pc"})

        task, argv = agent_argv(
            {
                "task": "daily",
                "attach": {
                    "daily_park": True,
                    "daily_missions": False,
                    "daily_pass": False,
                    "daily_event": True,
                    "daily_shop": False,
                    "daily_gifts": True,
                    "game_language": "ja",
                },
                "controller": win_ctrl,
            }
        )
        self.assertEqual(task, "daily")
        self.assertIn("daily", argv)
        self.assertIn("park,capsule,event,gifts", argv)
        self.assertIn(f"device.package={JP_PACKAGE}", argv)

        _, argv_ko = agent_argv(
            {
                "task": "clear_boost",
                "attach": {
                    "play_method": "auto_ticket",
                    "difficulty": "hard",
                    "clear_lb_cost": 5,
                    "game_language": "ko",
                },
                "controller": win_ctrl,
            }
        )
        self.assertIn("loop.ocr_model=ko_kr", argv_ko)
        self.assertIn(f"device.package={GLOBAL_PACKAGE}", argv_ko)
        self.assertIn("loop.auto_live=true", argv_ko)

        parser = build_parser()
        parsed = parser.parse_args(argv_ko)
        self.assertEqual(parsed.command, "run")

        with self.assertRaises(ParamError):
            agent_argv({"task": "unknown_task", "attach": {}, "controller": win_ctrl})
        with self.assertRaises(ParamError):
            agent_argv({"task": "idle", "attach": {}, "controller": win_ctrl})
        with self.assertRaises(ParamError):
            agent_argv({"task": "park", "attach": {}, "controller": win_ctrl})
        with self.assertRaises(ParamError):
            agent_argv({"task": "clear_boost", "attach": {"play_method": "skip"}, "controller": win_ctrl})
        with self.assertRaises(ParamError):
            agent_argv({"task": "clear_boost", "attach": {"play_method": "unknown_mode"}, "controller": win_ctrl})
        _, argv_chart = agent_argv({"task": "clear_boost", "attach": {"play_method": "chart"}, "controller": win_ctrl})
        self.assertIn("game.play_method=chart", argv_chart)
        self.assertIn("play.mode=chart", argv_chart)
        self.assertIn("loop.auto_live=false", argv_chart)
        self.assertEqual(PLAY_METHODS, ("vision", "chart", "auto_ticket"))
        self.assertEqual(DIFFICULTIES, ("easy", "normal", "hard", "expert"))
        self.assertEqual(list(DAILY_JOBS.keys()), ["park", "capsule", "missions", "pass", "event", "shop", "gifts"])

        import contextlib
        import io

        for obsolete_flag in ("--use-skip", "--wait-lb", "--claim-park", "--claim-daily"):
            with (
                self.subTest(flag=obsolete_flag),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parser.parse_args(["run", obsolete_flag])

        from holodreams_auto import gui as gui_mod

        self.assertEqual(
            [k for k, _, _ in gui_mod.TASK_QUEUE_DEFS],
            ["start", "daily", "clear_solo", "clear_multi_grade", "clear_multi_party", "score", "ap_s", "high_low", "fishing"],
        )
        self.assertEqual([k for k, _, _ in gui_mod.DAILY_JOB_DEFS], ["park", "capsule", "missions", "pass", "event", "shop", "gifts"])
        self.assertEqual(set(gui_mod.PLAY_METHOD_LABELS.values()), {"vision", "chart", "auto_ticket"})
        self.assertFalse(hasattr(gui_mod, "SINGLE_PLAY_LABELS"))
        self.assertFalse(hasattr(gui_mod.HoloDreamsApp, "_build_page_live"))
        self.assertFalse(hasattr(gui_mod.HoloDreamsApp, "start_quick_play_once"))

        # 验证任务顺序规范化与按拖动顺序生成的队列（含旧版 clear 平滑展开为三项独立清体力模式）
        self.assertEqual(
            gui_mod.normalize_task_order(["clear_solo", "park", "invalid", "clear_solo"]),
            ["clear_solo", "start", "daily", "clear_multi_grade", "clear_multi_party", "score", "ap_s", "high_low", "fishing"],
        )
        self.assertEqual(
            gui_mod.normalize_task_order(["clear", "daily"]),
            ["clear_solo", "clear_multi_grade", "clear_multi_party", "daily", "start", "score", "ap_s", "high_low", "fishing"],
        )
        steps = gui_mod.build_task_queue_steps(
            ["clear_multi_grade", "clear_solo", "ap_s", "daily", "start"],
            {"start": False, "daily": True, "clear_solo": True, "clear_multi_grade": True, "ap_s": True},
            ["park", "missions", "gifts"],
            None,
            ap_s_args=["ap-s", "--target", "both", "-d", "expert", "--lb-cost", "0"],
            clear_solo_args=["run", "--live-mode", "solo", "-d", "expert", "--until-lb-empty"],
            clear_multi_grade_args=["run", "--live-mode", "multi_grade", "-d", "expert", "--until-lb-empty"],
        )
        self.assertEqual(
            [label for _, label in steps],
            ["多人野排清体力", "单人清体力", "补 AP/S", "领取奖励"],
        )
        self.assertEqual(steps[2][0], ["ap-s", "--target", "both", "-d", "expert", "--lb-cost", "0"])
        self.assertEqual(steps[3][0], ["daily", "--jobs", "park,missions,gifts"])

    def test_park_notice_and_event_helpers(self) -> None:
        from holodreams_auto.nav.daily import DailyMixin, reward_close
        from holodreams_auto.nav.navigator import GameNavigator

        notice_items = [
            OcrItem(70, 126, 220, 30, "有些Holowork已经完成啦！"),
            OcrItem(70, 197, 220, 30, "可以在holo之家领取礼物了。"),
            OcrItem(70, 265, 240, 30, "可以游玩恰玛红心大转盘了。"),
        ]
        nxt = DailyMixin._next_park_notice(notice_items, set())
        self.assertIsNotNone(nxt)
        self.assertEqual(nxt[0], "holowork")

        nxt2 = DailyMixin._next_park_notice(notice_items, {"有些Holowork已经完成啦！"})
        self.assertIsNotNone(nxt2)
        self.assertEqual(nxt2[0], "gift")

        # 「有Holowork可以执行」也会进入 Holowork 触发推荐设置
        idle_hw = [OcrItem(70, 126, 220, 30, "有Holowork可以执行。")]
        nxt3 = DailyMixin._next_park_notice(idle_hw, set())
        self.assertIsNotNone(nxt3)
        self.assertEqual(nxt3[0], "holowork")

        # 左侧任务追踪或无关通知不应误触发
        non_actionable = [OcrItem(61, 306, 290, 27, "需要帮助吗？在holo之家门口对话。")]
        self.assertIsNone(DailyMixin._next_park_notice(non_actionable, set()))

        self.assertEqual(localize("統一設定"), "统一设置")
        self.assertEqual(localize("推薦設定"), "推荐设置")
        self.assertIn(localize("決定"), ("决定", "确定"))

        # 测试青色按钮亮态检测与 Holowork 领完自动推荐派遣状态机
        def make_frame(color: tuple[int, int, int]) -> np.ndarray:
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            frame[580:690, 960:1220] = color
            return frame

        nav_probe = GameNavigator(Config(), source=None, touch=None, ocr=None)
        btn = OcrItem(1073, 630, 92, 23, "统一设置")
        nav_probe._frame = make_frame((255, 199, 54))  # 亮起青蓝
        self.assertTrue(nav_probe._cyan_btn_lit(btn))
        nav_probe._frame = make_frame((215, 156, 42))  # 暗青（均在执行中 / 未填入编队）
        self.assertFalse(nav_probe._cyan_btn_lit(btn))
        nav_probe._frame = make_frame((180, 180, 180))  # 灰态禁用
        self.assertFalse(nav_probe._cyan_btn_lit(btn))

        class _FakeHwNav(GameNavigator):
            def __init__(self, steps: list[tuple[np.ndarray, list[OcrItem]]]):
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self._steps = list(steps)
                self._idx = 0
                self.taps: list[str] = []

            def _sleep(self, _seconds: float) -> None:
                return None

            def go_home(self, timeout_s: float = 60.0) -> None:
                return None

            def _dismiss(self, screen: Screen, items: list[OcrItem]) -> bool:
                return False

            def look(self, blocking_ok: bool = False):
                frame, items = self._steps[min(self._idx, len(self._steps) - 1)]
                self._frame = frame
                self._items = items
                return Screen.UNKNOWN, items

            def tap(self, point, reason: str = "") -> None:
                self.taps.append(reason)
                if self._idx + 1 < len(self._steps):
                    self._idx += 1

        lit_f = make_frame((255, 199, 54))
        dim_f = make_frame((215, 156, 42))
        hw_title = OcrItem(105, 50, 167, 32, "holowork")

        # 场景 1：先「全部领取」完成后，紧接着触发「统一设置 → 推荐设置 → 决定」
        claim_then_setup = _FakeHwNav(
            [
                (lit_f, [hw_title, OcrItem(1073, 630, 92, 23, "一键领取")]),
                (lit_f, [OcrItem(540, 110, 120, 30, "获得奖励"), OcrItem(1060, 620, 70, 26, "领取")]),
                (lit_f, [OcrItem(564, 48, 90, 40, "GET!"), OcrItem(596, 625, 110, 35, "关闭")]),
                (lit_f, [hw_title, OcrItem(1073, 630, 92, 23, "统一设置")]),
                (dim_f, [hw_title, OcrItem(757, 631, 127, 23, "推荐设置"), OcrItem(1069, 629, 73, 27, "决定")]),
                (lit_f, [hw_title, OcrItem(757, 631, 127, 23, "推荐设置"), OcrItem(1069, 629, 73, 27, "决定")]),
                (dim_f, [hw_title, OcrItem(1068, 628, 92, 23, "统一设置")]),
            ]
        )
        self.assertTrue(claim_then_setup._run_holowork())
        self.assertEqual(
            claim_then_setup.taps,
            ["Holowork·全部领取", "Holowork·确认领取", "关闭", "Holowork·统一设置", "Holowork·推荐设置", "Holowork·决定", "关闭Holowork"],
        )

        # 场景 2：仅有空闲日程时直接走「统一设置 → 推荐设置 → 决定」
        idle_then_setup = _FakeHwNav(
            [
                (lit_f, [hw_title, OcrItem(1073, 630, 92, 23, "统一设置")]),
                (dim_f, [hw_title, OcrItem(757, 631, 127, 23, "推荐设置"), OcrItem(1069, 629, 73, 27, "决定")]),
                (lit_f, [hw_title, OcrItem(757, 631, 127, 23, "推荐设置"), OcrItem(1069, 629, 73, 27, "决定")]),
                (dim_f, [hw_title, OcrItem(1068, 628, 92, 23, "统一设置")]),
            ]
        )
        self.assertTrue(idle_then_setup._run_holowork())
        self.assertEqual(
            idle_then_setup.taps,
            ["Holowork·统一设置", "Holowork·推荐设置", "Holowork·决定", "关闭Holowork"],
        )

        # 场景 3：全部执行中（统一设置暗青态）时跳过派遣
        all_busy = _FakeHwNav([(dim_f, [hw_title, OcrItem(1068, 628, 92, 23, "统一设置")])])
        self.assertFalse(all_busy._run_holowork())
        self.assertEqual(all_busy.taps, ["关闭Holowork"])

        self.assertTrue(
            DailyMixin._is_event_top(
                [OcrItem(110, 35, 220, 35, "还可以玩得更尽兴！"), OcrItem(1100, 635, 60, 35, "GO")]
            )
        )
        self.assertTrue(
            DailyMixin._is_event_hub([OcrItem(1180, 190, 70, 30, "兑换所"), OcrItem(1180, 290, 60, 30, "排名")])
        )
        self.assertTrue(
            DailyMixin._is_event_missions(
                [OcrItem(110, 20, 60, 30, "任务"), OcrItem(110, 52, 80, 30, "Event"), OcrItem(460, 160, 50, 30, "ALL")]
            )
        )
        get_popup = [OcrItem(564, 48, 90, 40, "GET!"), OcrItem(596, 625, 110, 35, localize("点击关闭"))]
        self.assertIsNotNone(reward_close(get_popup))

    def test_event_screen_guard_badges_and_claim_hub(self) -> None:
        import unittest.mock
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import HOME_ENTRIES_BOTTOM_ROI, classify

        bx, by = HOME_ENTRIES_BOTTOM_ROI[0] + 10, HOME_ENTRIES_BOTTOM_ROI[1] + 10
        bottom_nav = [
            OcrItem(bx, by, 50, 24, "游戏"),
            OcrItem(bx + 70, by, 50, 24, "演出"),
            OcrItem(bx + 140, by, 50, 24, "故事"),
        ]
        # 普通主界面可识别，活动页与活动加成页不应误判为 HOME
        self.assertIs(classify(bottom_nav), Screen.HOME)
        event_hub_items = [*bottom_nav, OcrItem(1150, 190, 70, 30, "兑换所"), OcrItem(1150, 290, 60, 30, "排名")]
        self.assertIsNot(classify(event_hub_items), Screen.HOME)
        bonus_items = [*bottom_nav, OcrItem(560, 90, 110, 32, "活动加成")]
        self.assertIsNot(classify(bonus_items), Screen.HOME)

        # 粉红「!」小红点检测：识别 ROI 内真实徽章，忽略暖橙/亮青干扰与 ROI 外噪点
        badge_nav = GameNavigator(Config(), source=None, touch=None, ocr=None)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :] = (240, 240, 240)
        for cx, cy in ((668, 207), (803, 207)):
            cv_y0, cv_y1 = cy - 9, cy + 10
            cv_x0, cv_x1 = cx - 9, cx + 10
            frame[cv_y0:cv_y1, cv_x0:cv_x1] = (200, 120, 246)
        # 干扰色块（暖橙 / 亮青）与 ROI 外粉红点
        frame[198:217, 725:744] = (50, 170, 250)
        frame[198:217, 860:879] = (250, 200, 60)
        frame[50:69, 650:669] = (200, 120, 246)
        badge_nav._frame = frame
        badges = badge_nav._pink_badges((550, 185, 690, 55))
        self.assertEqual(len(badges), 2)
        self.assertLess(abs(badges[0][0] - 668), 3)
        self.assertLess(abs(badges[1][0] - 803), 3)

        # 状态机验证：着陆 Chapter1 先领 → 切 ALL → 每日(跳过)/自由(领) → 红点章节 2(领) → 关闭回 Hub
        def make_solid(bgr: tuple[int, int, int], pink_xs: tuple[int, ...] = (), pink_y: int = 207) -> np.ndarray:
            img = np.empty((720, 1280, 3), dtype=np.uint8)
            img[:, :] = bgr
            for px in pink_xs:
                img[pink_y - 9 : pink_y + 10, px - 9 : px + 10] = (200, 120, 246)
            return img

        lit_btn = (255, 199, 54)
        dim_btn = (215, 156, 42)
        hub_items = [OcrItem(1150, 190, 70, 30, "兑换所"), OcrItem(1150, 290, 60, 30, "排名"), OcrItem(1150, 250, 60, 30, "任务")]
        head = [OcrItem(110, 20, 60, 30, "任务"), OcrItem(110, 52, 80, 30, "Event")]
        top_tabs = [OcrItem(580, 125, 60, 26, "每日"), OcrItem(980, 125, 60, 26, "自由")]
        all_init = [OcrItem(450, 158, 56, 26, "ALL")]
        all_lower = [OcrItem(450, 215, 56, 26, "ALL")]
        claim_btn = [OcrItem(1060, 625, 92, 26, "一键领取")]
        popup_items = [OcrItem(564, 48, 90, 40, "GET!"), OcrItem(596, 625, 110, 35, "关闭")]

        clock = [100.0]

        class _FakeEventNav(GameNavigator):
            def __init__(self) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self.state = "hub"
                self.taps: list[tuple[str, tuple[int, int]]] = []

            def _sleep(self, seconds: float) -> None:
                clock[0] += seconds

            def _dismiss(self, screen: Screen, items: list[OcrItem]) -> bool:
                return False

            def look(self, blocking_ok: bool = False):
                scenes = {
                    "hub": (make_solid(dim_btn), hub_items),
                    "ch1": (make_solid(lit_btn, (533, 668), 157), head + all_init + claim_btn),
                    "ch1_popup": (make_solid(dim_btn), popup_items),
                    "ch1_done": (make_solid(dim_btn, (533,), 157), head + all_init),
                    "all_daily": (make_solid(dim_btn, (533, 803), 207), head + top_tabs + all_lower + claim_btn),
                    "all_free": (make_solid(lit_btn, (533, 803), 207), head + top_tabs + all_lower + claim_btn),
                    "free_popup": (make_solid(dim_btn), popup_items),
                    "free_done": (make_solid(dim_btn, (803,), 207), head + top_tabs + all_lower),
                    "ch2": (make_solid(lit_btn, (803,), 207), head + all_lower + claim_btn),
                    "ch2_popup": (make_solid(dim_btn), popup_items),
                    "ch2_done": (make_solid(dim_btn), head + all_lower),
                }
                frame_cur, items_cur = scenes[self.state]
                self._frame = frame_cur
                self._items = items_cur
                return Screen.UNKNOWN, items_cur

            def tap(self, point, reason: str = "") -> None:
                px, py = round(point[0]), round(point[1])
                self.taps.append((reason, (px, py)))
                transitions = {
                    ("hub", "活动·任务"): "ch1",
                    ("ch1", "活动任务·当前页·全部领取"): "ch1_popup",
                    ("ch1_popup", "关闭"): "ch1_done",
                    ("ch1_done", "活动任务·ALL"): "all_daily",
                    ("all_daily", "活动任务·每日"): "all_daily",
                    ("all_daily", "活动任务·自由"): "all_free",
                    ("all_free", "活动任务·自由·全部领取"): "free_popup",
                    ("free_popup", "关闭"): "free_done",
                    ("free_done", "活动任务·红点章节"): "ch2",
                    ("ch2", "活动任务·红点章节·全部领取"): "ch2_popup",
                    ("ch2_popup", "关闭"): "ch2_done",
                }
                if reason == "关闭任务 Event":
                    self.state = "hub"
                else:
                    self.state = transitions.get((self.state, reason), self.state)

        with unittest.mock.patch("holodreams_auto.nav.daily.time.monotonic", side_effect=lambda: clock[0]):
            ev_nav = _FakeEventNav()
            self.assertTrue(ev_nav._claim_event_hub())

        self.assertEqual(
            [r for r, _ in ev_nav.taps],
            [
                "活动·任务",
                "活动任务·当前页·全部领取",
                "关闭",
                "活动任务·ALL",
                "活动任务·每日",
                "活动任务·自由",
                "活动任务·自由·全部领取",
                "关闭",
                "活动任务·红点章节",
                "活动任务·红点章节·全部领取",
                "关闭",
                "关闭任务 Event",
            ],
        )
        ch2_tap = next(pt for r, pt in ev_nav.taps if r == "活动任务·红点章节")
        self.assertLess(abs(ch2_tap[0] - (803 - 55)), 5)
        self.assertLess(abs(ch2_tap[1] - (207 + 18)), 5)

    def test_pythonw_subprocess_no_winerror(self) -> None:
        import os
        import subprocess
        import sys
        import tempfile
        import unittest.mock
        from pathlib import Path
        from holodreams_auto.device.base import hidden_subprocess_kwargs
        from holodreams_auto.gui import _resolve_worker_python

        kw_devnull = hidden_subprocess_kwargs()
        self.assertIs(kw_devnull["stdin"], subprocess.DEVNULL)
        kw_pipe = hidden_subprocess_kwargs(pipe_stdin=True)
        self.assertIs(kw_pipe["stdin"], subprocess.PIPE)
        if os.name == "nt":
            self.assertEqual(kw_devnull["creationflags"], getattr(subprocess, "CREATE_NO_WINDOW", 0))

        with tempfile.TemporaryDirectory() as td:
            fake_dir = Path(td)
            fake_py = fake_dir / "python.exe"
            fake_pyw = fake_dir / "pythonw.exe"
            fake_py.write_text("", encoding="utf-8")
            fake_pyw.write_text("", encoding="utf-8")
            with unittest.mock.patch.object(sys, "executable", str(fake_pyw)):
                self.assertEqual(_resolve_worker_python(), str(fake_py))

            # 若本机存在 pythonw.exe，实测无控制台 pythonw 父进程里嵌套 subprocess.run 不报 WinError 6/50
            pyw = Path(sys.executable).with_name("pythonw.exe")
            if os.name == "nt" and pyw.is_file():
                marker = fake_dir / "child_ok.txt"
                script = (
                    "import subprocess, sys; "
                    "from holodreams_auto.device.base import hidden_subprocess_kwargs; "
                    "r = subprocess.run([sys.executable, '-c', 'print(123)'], capture_output=True, text=True, "
                    "**hidden_subprocess_kwargs()); "
                    f"open({str(marker)!r}, 'w').write(r.stdout.strip())"
                )
                p = subprocess.Popen([str(pyw), "-c", script], stdin=subprocess.DEVNULL, cwd=str(Path(__file__).resolve().parents[1]))
                self.assertEqual(p.wait(timeout=15), 0)
                self.assertEqual(marker.read_text(encoding="utf-8"), "123")

    def test_vision_player_real_captures_yellow_flick_and_hit_beam(self) -> None:
        from pathlib import Path
        import cv2
        from holodreams_auto.geometry import Span

        root = Path(__file__).resolve().parents[1]
        bg_path = root / "data" / "probe_play3" / "03_play_05.png"
        beam_path = root / "data" / "probe_play3" / "03_play_06.png"
        sparkle_path = root / "data" / "probe_play3" / "03_play_10.png"
        hold_path = root / "data" / "probe_play3" / "03_play_01.png"
        slide_path = root / "data" / "probe_play3" / "03_play_07.png"
        yel_path = root / "data" / "probe_play3" / "05_result_01.png"

        cfg = Config()
        geo = Geometry(1280, 720, cfg.geometry)
        bg = cv2.imread(str(bg_path))
        self.assertIsNotNone(bg)
        beam = cv2.imread(str(beam_path))
        sparkle = cv2.imread(str(sparkle_path))
        hold_img = cv2.imread(str(hold_path))
        slide_img = cv2.imread(str(slide_path))
        yel_img = cv2.imread(str(yel_path))
        self.assertIsNotNone(yel_img)

        # 1. 真机击打光束与判定残影不误触 Tap / Hold / Flick
        vp = VisionPlayer(geo, cfg.play.vision, cfg.play.touch, backend=None, record_only=True)
        st_beam = vp.last_stats
        vp.step(bg, 0.0, st_beam, record_only=True)
        vp.step(beam, 0.05, st_beam, record_only=True)
        vp.step(sparkle, 0.10, st_beam, record_only=True)
        self.assertEqual((st_beam.taps, st_beam.flicks, st_beam.holds), (0, 0, 0))

        # 2. 真机双押绿条 / 弯曲滑条稳定进入 Hold 状态
        vp_h = VisionPlayer(geo, cfg.play.vision, cfg.play.touch, backend=None, record_only=True)
        st_h = vp_h.last_stats
        vp_h.step(bg, 0.0, st_h, record_only=True)
        vp_h.step(hold_img, 0.05, st_h, record_only=True)
        self.assertGreaterEqual(st_h.holds, 2)
        vp_h.step(slide_img, 0.10, st_h, record_only=True)
        self.assertTrue(any(l.holding for l in vp_h._lanes))

        # 3. 真机黄色重音条（05_result_01.png）+ 上方 ^ 青绿箭头识别为 Flick，无箭头纯黄条识别为 Tap
        crop_yt = yel_img[325:351, 320:578]
        cw = crop_yt.shape[1]
        crop_yf = np.zeros((crop_yt.shape[0] + 64, cw, 3), dtype=np.uint8)
        crop_yf[64:] = crop_yt
        # 绘制与真机一致的 ^ 型青绿滑键箭头（G=245, R=120, B=110，满足 cg>cr+10 且 cr-cb<=26）
        cx_arr = cw // 2
        pts = np.array([[cx_arr - 75, 44], [cx_arr, 6], [cx_arr + 75, 44], [cx_arr + 52, 54], [cx_arr, 20], [cx_arr - 52, 54]])
        cv2.fillPoly(crop_yf, [pts], (110, 245, 120))

        f_yel = bg.copy()
        l1x0, l1x1 = geo.row_range(Span.from_lane(1, 1), 525, shrink=0.04)
        tw1 = l1x1 - l1x0
        th1 = int(round(crop_yf.shape[0] * (tw1 / cw)))
        scaled_yf = cv2.resize(crop_yf, (tw1, th1), interpolation=cv2.INTER_NEAREST)
        y_b1 = vp.y_bot - 4
        y_t1 = max(vp.y_top, y_b1 - th1)
        sl = scaled_yf[th1 - (y_b1 - y_t1) :]
        mask = (sl > 0).any(axis=2, keepdims=True)
        f_yel[y_t1:y_b1, l1x0:l1x1] = np.where(mask, sl, f_yel[y_t1:y_b1, l1x0:l1x1])

        l4x0, l4x1 = geo.row_range(Span.from_lane(4, 1), 535, shrink=0.04)
        tw4 = l4x1 - l4x0
        th4 = max(14, int(round(crop_yt.shape[0] * (tw4 / cw))))
        scaled_yt = cv2.resize(crop_yt, (tw4, th4), interpolation=cv2.INTER_LINEAR)
        y_b4 = vp.y_bot - 4
        f_yel[y_b4 - th4 : y_b4, l4x0:l4x1] = scaled_yt

        vp_y = VisionPlayer(geo, cfg.play.vision, cfg.play.touch, backend=None, record_only=True)
        st_y = vp_y.last_stats
        vp_y.step(bg, 0.0, st_y, record_only=True)
        vp_y.step(f_yel, 0.10, st_y, record_only=True)
        self.assertEqual(st_y.flicks, 1)
        self.assertEqual(st_y.taps, 1)

    def test_vision_player_dense_65ms_and_curved_slide_and_worker(self) -> None:
        import threading
        import time
        from holodreams_auto.device.base import TouchBackend
        from holodreams_auto.device.mumu import MuMuFrameSource

        class _RecBackend(TouchBackend):
            def __init__(self) -> None:
                self.events: list[tuple[float, str, int, int, int]] = []
                self.flushes = 0

            def down(self, finger: int, x: int, y: int) -> None:
                self.events.append((time.perf_counter(), "down", finger, x, y))

            def move(self, finger: int, x: int, y: int) -> None:
                self.events.append((time.perf_counter(), "move", finger, x, y))

            def up(self, finger: int) -> None:
                self.events.append((time.perf_counter(), "up", finger, 0, 0))

            def flush(self) -> None:
                self.flushes += 1

        cfg = Config()
        geo = Geometry(1280, 720, cfg.geometry)
        backend = _RecBackend()
        vp = VisionPlayer(geo, cfg.play.vision, cfg.play.touch, backend=backend, record_only=False)
        stats = vp.last_stats
        bg = np.full((720, 1280, 3), 24, dtype=np.uint8)
        vp.step(bg, 0.0, stats, record_only=False)

        # 1. 高密 65ms 连续三连击 + 4 押和弦不漏键（中间有上跳接力与间隔）
        hx2_0, hx2_1 = vp.lane_cols_head[2]
        for idx, t_hit in enumerate((0.10, 0.165, 0.230)):
            if idx > 0:
                vp.step(bg, t_hit - 0.015, stats, record_only=False)
            f_tap = bg.copy()
            f_tap[vp.y_bot - 22 : vp.y_bot - 4, hx2_0:hx2_1] = (245, 210, 80)
            if idx == 1:
                for chord_lane in (0, 1, 5):
                    cx0, cx1 = vp.lane_cols_head[chord_lane]
                    f_tap[vp.y_bot - 22 : vp.y_bot - 4, cx0:cx1] = (245, 210, 80)
            vp.step(f_tap, t_hit, stats, record_only=False)
            vp.step(bg, t_hit + 0.030, stats, record_only=False)
        self.assertEqual(stats.taps, 6)

        # 2. 斜滑绿条 (lane 2 -> lane 3) + 尾滑粉键：同一手指 move 迁移并以 Flick 上划结束
        backend.events.clear()
        f_slide1 = bg.copy()
        r2x0, r2x1 = vp.lane_cols_Ribbon[2]
        h2x0, h2x1 = vp.lane_cols_head[2]
        f_slide1[vp.y_top : vp.y_mid, r2x0:r2x1] = (140, 215, 85)
        f_slide1[vp.y_mid : vp.y_bot, h2x0:h2x1] = (150, 225, 95)
        vp.step(f_slide1, 0.50, stats, record_only=False)

        f_slide2 = bg.copy()
        r3x0, r3x1 = vp.lane_cols_Ribbon[3]
        h3x0, h3x1 = vp.lane_cols_head[3]
        f_slide2[vp.y_top : vp.y_bot, r3x0:r3x1] = (140, 215, 85)
        f_slide2[vp.y_mid : vp.y_bot, h3x0:h3x1] = (140, 215, 85)
        vp.step(f_slide2, 0.62, stats, record_only=False)

        f_tail = bg.copy()
        f_tail[vp.y_bot - 22 : vp.y_bot - 4, h3x0:h3x1] = (90, 90, 250)
        vp.step(f_tail, 0.72, stats, record_only=False)
        self.assertEqual(stats.flicks, 1)
        ops = [ev[1] for ev in backend.events]
        self.assertIn("down", ops)
        self.assertIn("move", ops)
        self.assertIn("up", ops)

        # 3. _TouchWorker 异步多步平滑 Flick（4 步上划 + 独立线程释放 + offset_ms 支持）
        class _SeqSource:
            size = (1280, 720)

            def __init__(self, frames_list: list[tuple[np.ndarray, float]]) -> None:
                self._frames = frames_list
                self._idx = 0
                self._extra_t = 0.06

            def grab(self) -> tuple[np.ndarray, float]:
                if self._idx < len(self._frames):
                    item = self._frames[self._idx]
                    self._idx += 1
                    return item
                time.sleep(0.01)
                self._extra_t += 0.01
                return bg, self._extra_t

        f_pink = bg.copy()
        f0, f1 = vp.lane_cols_head[0]
        f_pink[vp.y_bot - 22 : vp.y_bot - 4, f0:f1] = (90, 90, 250)
        bk2 = _RecBackend()
        vp_run = VisionPlayer(geo, cfg.play.vision, cfg.play.touch, backend=bk2, offset_ms=15.0)
        stop_ev = threading.Event()
        frames_seq = [(bg, 0.01), (f_pink, 0.03), (bg, 0.06)]
        src = _SeqSource(frames_seq)

        def _stop_later() -> None:
            time.sleep(0.28)
            stop_ev.set()

        t_stopper = threading.Thread(target=_stop_later, daemon=True)
        t_stopper.start()
        run_stats = vp_run.run(src, stop=stop_ev, max_duration_s=1.0, idle_timeout_s=5.0)
        t_stopper.join()
        self.assertEqual(run_stats.flicks, 1)
        moves_f0 = [ev for ev in bk2.events if ev[1] == "move" and ev[2] == 0]
        self.assertGreaterEqual(len(moves_f0), 4)
        self.assertTrue(all(moves_f0[i][4] >= moves_f0[i + 1][4] for i in range(len(moves_f0) - 1)))

        # 4. MuMuFrameSource.grab_region(y0, y1) 与 grab()[0][y0:y1] 逐像素完全一致
        raw_buf = np.random.randint(0, 255, size=(720, 1280, 4), dtype=np.uint8)

        class _FakeIpc:
            width = 1280
            height = 720

            def capture_raw(self) -> np.ndarray:
                return raw_buf

        ms = MuMuFrameSource(_FakeIpc())  # type: ignore[arg-type]
        full, _ = ms.grab()
        roi, _ = ms.grab_region(452, 554)
        np.testing.assert_array_equal(roi, full[452:554])

    def test_shop_free_pack_confirm_and_no_life_screen(self) -> None:
        from holodreams_auto.nav.daily import _free_pack_buy_button
        from holodreams_auto.nav.screens import Screen, classify
        from holodreams_auto.result_reader import OcrItem

        safe_pack = [
            OcrItem(600, 110, 120, 26, "每周刷新！免费礼包"),
            OcrItem(920, 550, 50, 26, "免费"),
            OcrItem(490, 550, 110, 26, "2430>2430"),
            OcrItem(660, 635, 100, 32, "算了"),
            OcrItem(905, 635, 100, 32, "购买"),
        ]
        self.assertIsNotNone(_free_pack_buy_button(safe_pack))

        paid_pack = [
            OcrItem(920, 550, 50, 26, "免费"),
            OcrItem(490, 550, 110, 26, "2430>1930"),
            OcrItem(660, 635, 100, 32, "算了"),
            OcrItem(905, 635, 100, 32, "购买"),
        ]
        self.assertIsNone(_free_pack_buy_button(paid_pack))

        currency_pack = [
            OcrItem(920, 550, 50, 26, "免费"),
            OcrItem(900, 510, 60, 24, "¥30"),
            OcrItem(660, 635, 100, 32, "算了"),
            OcrItem(905, 635, 100, 32, "购买"),
        ]
        self.assertIsNone(_free_pack_buy_button(currency_pack))

        self.assertEqual(classify([OcrItem(540, 350, 180, 32, "生命值已耗尽。")]), Screen.PAUSE)
        self.assertEqual(classify([OcrItem(495, 345, 290, 36, "要放弃并结束演出吗？")]), Screen.ABORT_CONFIRM)

    def test_connect_error_retry_and_daily_claim_guards(self) -> None:
        from holodreams_auto.nav.daily import DailyMixin, _is_sold_out_card
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen, classify

        err_items = [
            OcrItem(546, 305, 190, 30, "获取数据失败。"),
            OcrItem(547, 388, 175, 28, "[ERR-G0007]"),
            OcrItem(1096, 645, 52, 26, "重试"),
        ]
        self.assertEqual(classify(err_items), Screen.CONNECT_ERROR)

        # GameNavigator._common_step 遇到 ERR-G0007 时点击「重试」而非死等
        class _DummyNav(GameNavigator):
            def __init__(self) -> None:
                self._connect_errors = 0
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, seconds: float) -> None:
                pass

            def tap(self, point, label: str = "") -> None:
                self.taps.append((point, label))

        dnav = _DummyNav()
        self.assertTrue(dnav._common_step(Screen.CONNECT_ERROR, err_items))
        self.assertEqual(len(dnav.taps), 1)
        self.assertEqual(dnav.taps[0][1], "重试")

        # 商店卡片「已售罄」应被过滤
        self.assertTrue(_is_sold_out_card([OcrItem(300, 260, 120, 32, "已售罄")], 350, 410))

        # _claim 应对变暗灰色「全部领取」不点击、高亮「全部领取」才点击
        class _ClaimProbe(DailyMixin):
            def __init__(self, frame: np.ndarray, items: list[OcrItem]) -> None:
                self._frame = frame
                self._items = items
                self.taps: list[str] = []

            def _lit(self, pt: tuple[int, int]) -> bool:
                x, y = pt
                return float(self._frame[y - 2 : y + 3, x - 2 : x + 3].mean()) > 150.0

            def tap(self, point, label: str = "") -> None:
                self.taps.append(label)

            def _settle_claim(self, title: str) -> int:
                return 1

        claim_item = [OcrItem(1050, 632, 110, 28, "全部领取")]
        dim_frame = np.full((720, 1280, 3), 133, dtype=np.uint8)
        dim_frame[620:660, 990:1030] = (215, 170, 94)  # 模拟左缘白色波形高光
        dim_probe = _ClaimProbe(dim_frame, claim_item)
        self.assertFalse(dim_probe._claim("任务通行证"))
        self.assertEqual(dim_probe.taps, [])

        lit_frame = np.full((720, 1280, 3), 168, dtype=np.uint8)
        lit_probe = _ClaimProbe(lit_frame, claim_item)
        self.assertTrue(lit_probe._claim("礼物"))
        self.assertEqual(lit_probe.taps, ["一键领取"])

    def test_touch_worker_flick_release_clears_inf_busy_until(self) -> None:
        from holodreams_auto.player.vision import _TouchWorker

        class _NoopTouch:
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

        tp = Config().play.touch
        worker = _TouchWorker(_NoopTouch(), tp)
        try:
            used = []
            for k in range(12):
                f = worker.start_hold(k % 6, 200 + (k % 6) * 150, 580, 1.0 + k * 0.1)
                worker.flick_release_hold(f, 200 + (k % 6) * 150, 580, 1.05 + k * 0.1, 100, 0.044, 3)
                self.assertLess(worker._finger_busy_until[f], float("inf"))
                used.append(f)
            self.assertTrue(all(u in range(worker.max_fingers) for u in used))
            # 确保超过槽位数后不再因 inf 死锁并能安全复用所有手指槽位
            f_a = worker.start_hold(0, 200, 580, 5.0)
            f_b = worker.start_hold(0, 200, 580, 5.05)
            self.assertNotEqual(f_a, f_b)
        finally:
            worker.close()

    def test_clear_boost_keep_setting_partial_energy_and_auto_switch(self) -> None:
        import cv2
        from holodreams_auto.commands import check_run_config
        from holodreams_auto.context import SetupError
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.runner import LbExhausted

        # 1. check_run_config 允许「保持游戏设置」(lb_cost=None) 清体力，仅拒绝明确设为 0 的情况
        cfg_keep = Config()
        cfg_keep.game.lb_cost = None
        cfg_keep.game.lb_auto = False
        cfg_keep.loop.clear_boost = True
        check_run_config(cfg_keep)

        cfg_zero = Config()
        cfg_zero.game.lb_cost = 0
        cfg_zero.game.lb_auto = False
        cfg_zero.loop.clear_boost = True
        with self.assertRaises(SetupError):
            check_run_config(cfg_zero)

        # 2. GUI 选择「保持游戏设置」时不应偷偷注入 --lb-cost 3
        from unittest import mock
        from holodreams_auto import gui as gui_mod
        from holodreams_auto.gui import HoloDreamsApp

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.yaml"
            save_config(cfg_keep, p)
            with mock.patch.object(gui_mod, "GUI_STATE_FILE", Path(td) / "gui_state.json"):
                app = HoloDreamsApp(str(p))
                try:
                    app.var_solo_lb_cost.set("保持游戏设置")
                    args = app._run_args_for_clear_solo()
                    self.assertNotIn("--lb-cost", args)
                    self.assertIn("--until-lb-empty", args)
                finally:
                    app.destroy()

        # 3. 演出能量 > 0 但小于设定消耗（如 held=1, cost=3）时，自动改用剩余点数继续打完，不提前停止
        class _LbNav(GameNavigator):
            def __init__(self, cfg: Config, held: int, unit_frame: np.ndarray | None = None) -> None:
                super().__init__(cfg, source=None, touch=None, ocr=None)
                self._held = held
                self._frame = unit_frame if unit_frame is not None else np.zeros((720, 1280, 3), dtype=np.uint8)
                self._items = [
                    OcrItem(1067, 124, 116, 27, "推荐编队"),
                    OcrItem(436, 644, 63, 23, "AUTO"),
                    OcrItem(1130, 644, 46, 25, "决定"),
                ]
                self.taps: list[str] = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def look(self, still_ok: bool = False):
                if self.taps and "充能设定" in self.taps[-1]:
                    return Screen.LB_SETTING, [OcrItem(899, 115, 122, 27, "充能设定"), OcrItem(1061, 648, 47, 25, "决定")]
                return Screen.UNIT_CONFIRM, self._items

            def lb_status(self):
                return self._held, None

            def tap(self, point, label: str = "") -> None:
                self.taps.append(label)

        # 未知画面首次设成 3 时仍按设定值 3 设置（新版游戏 << 归 0，设 3 需点 3 次 +），随后体力跌至 1 < 3 时不再重复开充能设定
        nav_partial = _LbNav(Config(), held=1)
        self.assertEqual(nav_partial.set_boost_cost(3), 1)
        self.assertIn("充能设定", nav_partial.taps)
        self.assertEqual(nav_partial.taps.count("充能+1"), 3)
        self.assertEqual(nav_partial._lb_cost, 3)
        nav_partial.taps.clear()
        self.assertEqual(nav_partial.set_boost_cost(3), 1)
        self.assertEqual(nav_partial.taps, [])

        nav_empty = _LbNav(Config(), held=0)
        with self.assertRaises(LbExhausted):
            nav_empty.set_boost_cost(3)

        nav_keep_has = _LbNav(cfg_keep, held=1)
        self.assertEqual(nav_keep_has.set_boost_cost(None), 0)
        self.assertEqual(nav_keep_has.taps, [])

        nav_keep_zero = _LbNav(cfg_keep, held=0)
        with self.assertRaises(LbExhausted):
            nav_keep_zero.set_boost_cost(None)

        nav_auto = _LbNav(Config(), held=5)
        self.assertEqual(nav_auto.set_boost_cost("auto"), 5)

        # 4. 实机截图上 AUTO 处于关闭状态时，不应把白色滑块圆钮误判为已开启；
        #    同时实机已显示白色「×3」或能量不足时游戏自动标红截断的「×1」，均不再重复打开充能设定
        unit_img = cv2.imread(str(Path(__file__).resolve().parents[1] / "data" / "live_probe_unit_confirm.png"))
        self.assertIsNotNone(unit_img)
        nav_auto_btn = _LbNav(Config(), held=10, unit_frame=unit_img)
        nav_auto_btn._items = [*nav_auto_btn._items, OcrItem(855, 593, 140, 29, "×3的×17")]
        self.assertEqual(nav_auto_btn.set_boost_cost(3), 3)
        self.assertEqual(nav_auto_btn.taps, [])
        nav_auto_btn._held = 1
        self.assertEqual(nav_auto_btn.set_boost_cost(3), 1)
        self.assertEqual(nav_auto_btn.taps, [])
        nav_auto_btn.set_auto_live(True)
        self.assertEqual(nav_auto_btn.taps, ["AUTO(ON)"])

        red_cap_img = cv2.imread(str(Path(__file__).resolve().parents[1] / "data" / "probe_play3" / "00_unit_confirm.png"))
        self.assertIsNotNone(red_cap_img)
        nav_red_cap = _LbNav(Config(), held=1, unit_frame=red_cap_img)
        self.assertEqual(nav_red_cap.set_boost_cost(3), 1)
        self.assertEqual(nav_red_cap.taps, [])

        # 5. OCR 漏掉前导 ×（读成 '3的×17'）或仅由局部 text_recognizer 读出 ×3 时，均能识别为 3 并免开充能设定直接跳过；
        #    若当前显示 ×3 但目标改为 5，即使缓存 _lb_cost 曾为 5 也不盲目跳过而是打开充能设定修改
        nav_no_x = _LbNav(Config(), held=10, unit_frame=unit_img)
        nav_no_x._items = [*nav_no_x._items, OcrItem(855, 593, 140, 29, "3的×17")]
        self.assertEqual(nav_no_x.set_boost_cost(3), 3)
        self.assertEqual(nav_no_x.taps, [])

        from types import SimpleNamespace

        nav_rec_only = _LbNav(Config(), held=10, unit_frame=unit_img)
        nav_rec_only.ocr = SimpleNamespace(
            _rapid=SimpleNamespace(text_recognizer=lambda imgs: ([("×3", 0.91)] * len(imgs), 0.005))
        )
        self.assertEqual(nav_rec_only.set_boost_cost(3), 3)
        self.assertEqual(nav_rec_only.taps, [])
        nav_rec_only._lb_cost = 5
        self.assertEqual(nav_rec_only.set_boost_cost(5), 5)
        self.assertIn("充能设定", nav_rec_only.taps)

    def test_weekly_shop_refresh_monday_0300(self) -> None:
        from holodreams_auto.commands import cmd_daily
        from holodreams_auto.nav.navigator import GameNavigator

        # 周一 02:59 UTC+8 仍属于上一周周期；周一 03:00 UTC+8 切换到新一周
        tz8 = datetime.timezone(datetime.timedelta(hours=8))
        before_reset = datetime.datetime(2026, 11, 16, 2, 59, 59, tzinfo=tz8).timestamp()
        at_reset = datetime.datetime(2026, 11, 16, 3, 0, 0, tzinfo=tz8).timestamp()
        sunday_night = datetime.datetime(2026, 11, 22, 23, 59, 0, tzinfo=tz8).timestamp()
        next_reset = datetime.datetime(2026, 11, 23, 3, 0, 0, tzinfo=tz8).timestamp()
        self.assertEqual(game_week(before_reset), "2026-11-09")
        self.assertEqual(game_week(at_reset), "2026-11-16")
        self.assertEqual(game_week(sunday_night), "2026-11-16")
        self.assertEqual(game_week(next_reset), "2026-11-23")
        self.assertEqual(DAILY_JOBS["shop"], "商店每周免费礼包")

        with tempfile.TemporaryDirectory() as td:
            store = RecordStore(td)
            self.assertFalse(store.is_weekly_shop_done("pkg", ts=at_reset))
            store.mark_weekly_shop_done("pkg", ts=at_reset)
            self.assertTrue(store.is_weekly_shop_done("pkg", ts=sunday_night))
            self.assertFalse(store.is_weekly_shop_done("pkg", ts=next_reset))

            # 若本周期已记录领完，_daily_shop 直接跳过不再打开商店
            class _ShopNav(GameNavigator):
                def __init__(self, st: RecordStore) -> None:
                    super().__init__(Config(), source=None, touch=None, ocr=None, store=st)
                    self.opened = 0
                    self.claimed = 0

                def _sleep(self, _seconds: float) -> None:
                    pass

                def tap(self, point, label: str = "") -> None:
                    pass

                def look(self, still_ok: bool = False):
                    return Screen.HOME, self._items

                def _open_page(self, title: str) -> bool:
                    self.opened += 1
                    self._items = [OcrItem(100, 48, 80, 30, "商店"), OcrItem(400, 300, 120, 26, "已售罄")]
                    return True

                def _claim_free_shop(self) -> int:
                    self.claimed += 1
                    return 0

            fresh_store = RecordStore(Path(td) / "fresh")
            nav = _ShopNav(fresh_store)
            nav.cfg.device.package = "pkg.test"
            nav._daily_shop()
            self.assertEqual(nav.opened, 1)
            self.assertTrue(fresh_store.is_weekly_shop_done("pkg.test"))
            # 同一周期再次运行跳过进入商店
            nav._daily_shop()
            self.assertEqual(nav.opened, 1)

            # 确认 cmd_daily 存在且可绑定参数
            self.assertTrue(callable(cmd_daily))

    def test_multi_grade_screens_guard_and_flow(self) -> None:
        from holodreams_auto.nav.navigator import GameNavigator

        # 1. 共同演出各类页面分类（且不误判为 SOLO 选曲）
        multi_top = [
            OcrItem(100, 48, 110, 32, "共同演出"),
            OcrItem(980, 112, 103, 23, "包括AUTO"),
            OcrItem(940, 272, 155, 33, "GRADE"),
            OcrItem(948, 355, 138, 20, "与得分接近的玩家"),
        ]
        self.assertIs(classify(multi_top), Screen.MULTI_TOP)

        multi_match = [OcrItem(496, 107, 290, 39, "多人房间准备中"), OcrItem(486, 554, 74, 27, "取消")]
        self.assertIs(classify(multi_match), Screen.MULTI_MATCHING)

        multi_song = [
            OcrItem(1197, 34, 48, 18, "还剩"),
            OcrItem(696, 627, 100, 23, "系统生成"),
            OcrItem(897, 625, 95, 27, "Pickup"),
            OcrItem(1123, 626, 53, 25, "决定"),
        ]
        self.assertIs(classify(multi_song), Screen.MULTI_SONG_SELECT)

        multi_diff = [
            OcrItem(554, 22, 178, 26, "正在选择难度"),
            OcrItem(298, 92, 160, 32, "PEKORISER"),
            OcrItem(165, 643, 105, 23, "不可AUTO"),
            OcrItem(716, 668, 152, 21, "EASY NORMAL"),
            OcrItem(860, 670, 61, 20, "HARD"),
            OcrItem(936, 668, 72, 22, "EXPERT"),
            OcrItem(1129, 642, 48, 25, "决定"),
        ]
        self.assertIs(classify(multi_diff), Screen.MULTI_DIFFICULTY)

        team_score = [
            OcrItem(309, 22, 183, 22, "MULTISCORE"),
            OcrItem(883, 641, 89, 26, "成员成绩"),
            OcrItem(1093, 643, 90, 23, "→下一步"),
        ]
        self.assertIs(classify(team_score), Screen.RESULT_OTHER)

        personal_score = [
            OcrItem(310, 22, 183, 22, "MULTISCORE"),
            OcrItem(811, 166, 312, 51, "01708932"),
            OcrItem(781, 223, 67, 21, "最高得分"),
            OcrItem(868, 226, 38, 19, "活动"),
            OcrItem(989, 223, 137, 24, "02324700"),
            OcrItem(599, 280, 127, 26, "PERFECT"),
            OcrItem(782, 280, 75, 27, "1167"),
            OcrItem(901, 300, 81, 21, "COMBO"),
            OcrItem(948, 337, 125, 45, "0179"),
            OcrItem(597, 429, 73, 28, "MISS"),
            OcrItem(782, 431, 74, 25, "0053"),
        ]
        self.assertIs(classify(personal_score), Screen.RESULT)
        rc = parse_totals(personal_score)
        self.assertEqual(rc.counts["perfect"], 1167)
        self.assertEqual(rc.counts["miss"], 53)
        self.assertEqual(rc.score, 1708932)
        self.assertEqual(rc.combo, 179)

        cont_items = [
            OcrItem(543, 144, 178, 33, "要继续玩吗？"),
            OcrItem(412, 406, 164, 29, "玩同一个游戏"),
            OcrItem(758, 404, 57, 32, "结束"),
        ]
        self.assertIs(classify(cont_items), Screen.MULTI_CONTINUE)

        # 2. guard.pause_score：共同演出暗灰暂停键 (mean≈128, std≈26) 不误杀，黑屏/纯色仍拦截
        tmpl = np.full((60, 60, 3), 24, dtype=np.uint8)
        tmpl[18:42, 20:26] = 240
        tmpl[18:42, 34:40] = 240
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        dimmed = np.full((60, 60, 3), 85, dtype=np.uint8)
        dimmed[18:42, 20:26] = 175
        dimmed[18:42, 34:40] = 175
        frame[25:85, 1193:1253] = dimmed
        self.assertGreaterEqual(pause_score(frame, tmpl), 0.85)
        frame_black = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame_black[25:85, 1193:1253] = 20
        self.assertLess(pause_score(frame_black, tmpl), 0.5)

        # 3. 完整多语言共同演出导航流：LIVE_TOP -> MULTI_TOP(勾选包括AUTO) -> Pickup -> 选难度 -> 火焰LB -> 不可AUTO回退
        multi_top_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        multi_top_frame[115:132, 944:962] = (200, 192, 188)  # 未勾选包括AUTO (spread=12 < 48)
        lb_setting = [OcrItem(899, 115, 122, 27, "充能设定"), OcrItem(1061, 648, 47, 25, "决定")]
        steps = [
            (Screen.LIVE_TOP, [OcrItem(717, 361, 72, 23, "个人演出"), OcrItem(982, 361, 74, 23, "共同演出"), OcrItem(946, 270, 146, 36, "MULTI")]),
            (Screen.MULTI_TOP, [*multi_top, OcrItem(1066, 40, 76, 28, "5/10")]),
            (Screen.MULTI_TOP, [*multi_top, OcrItem(1066, 40, 76, 28, "5/10")]),
            (Screen.MULTI_MATCHING, multi_match),
            (Screen.MULTI_SONG_SELECT, multi_song),
            (Screen.MULTI_DIFFICULTY, [*multi_diff, OcrItem(948, 622, 48, 35, "28")]),
            (Screen.MULTI_DIFFICULTY, [*multi_diff, OcrItem(948, 622, 48, 35, "28")]),
            (Screen.MULTI_DIFFICULTY, [*multi_diff, OcrItem(1066, 42, 63, 24, "5/10")]),
            (Screen.LB_SETTING, lb_setting),
            (Screen.MULTI_DIFFICULTY, [*multi_diff, OcrItem(1066, 42, 63, 24, "5/10")]),
            (Screen.MULTI_DIFFICULTY, [*multi_diff, OcrItem(1066, 42, 63, 24, "5/10")]),
        ]

        class _MultiNav(GameNavigator):
            def __init__(self) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self.idx = 0
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, label: str = "") -> None:
                self.taps.append((tuple(point), label))

            def look(self, still_ok: bool = False):
                scr, its = steps[min(self.idx, len(steps) - 1)]
                self.idx += 1
                self._items = its
                self.last_screen = scr
                self._frame = multi_top_frame if scr is Screen.MULTI_TOP else np.zeros((720, 1280, 3), dtype=np.uint8)
                return scr, its

        mnav = _MultiNav()
        label, cost = mnav.start_live(difficulty="hard", boost_cost=3, auto_live=True, live_mode="multi_grade")
        self.assertEqual(label, ("PEKORISER", "hard", None))
        self.assertEqual(cost, 3)
        self.assertFalse(mnav.last_auto_live)
        labels_only = [lbl for _, lbl in mnav.taps]
        self.assertIn("MULTI MODE", labels_only)
        self.assertIn("共同演出·包括AUTO", labels_only)
        self.assertIn("GRADE MODE（与得分接近的玩家）", labels_only)
        self.assertIn("共同演出选曲·Pickup", labels_only)
        self.assertIn("共同演出选曲·决定", labels_only)
        self.assertIn("共同演出难度·HARD", labels_only)
        self.assertTrue(any(880 <= pt[0] <= 905 and lbl == "共同演出难度·HARD" for pt, lbl in mnav.taps))
        self.assertIn((BTN_MULTI_LB_COST, "充能设定"), mnav.taps)
        self.assertIn("共同演出·决定", labels_only)

    def test_event_rewards_parser_and_runner_stop_targets(self) -> None:
        from holodreams_auto.commands import check_run_config
        from holodreams_auto.gui import HoloDreamsApp
        from holodreams_auto.nav.navigator import GameNavigator

        # 1. 解析用户截图与实机截图上的活动Pt（增量/累计）与活动徽章（增量/持有）
        user_items = [
            OcrItem(655, 148, 161, 22, "的获得的活动奖励"),
            OcrItem(718, 171, 182, 44, "37440"),
            OcrItem(654, 184, 70, 30, "活动Pt"),
            OcrItem(1036, 181, 174, 31, "累计311403"),
            OcrItem(771, 226, 118, 34, "3744"),
            OcrItem(658, 236, 78, 22, "活动徽章"),
            OcrItem(1036, 228, 170, 29, "持有007467"),
        ]
        ev_user = parse_event_rewards(user_items)
        self.assertEqual(ev_user, EventRewards(pt_gained=37440, pt_total=311403, badges_gained=3744, badges_held=7467))

        mumu_items = [
            OcrItem(655, 146, 164, 25, "的获得的活动奖励"),
            OcrItem(718, 172, 154, 43, "1352"),
            OcrItem(656, 183, 65, 30, "活动Pt"),
            OcrItem(1038, 184, 171, 26, "累计312755"),
            OcrItem(773, 224, 88, 38, "136"),
            OcrItem(656, 234, 79, 25, "活动徽章"),
            OcrItem(1037, 228, 171, 26, "持有007603"),
        ]
        self.assertIs(classify(mumu_items), Screen.RESULT_REWARD)
        ev_mumu = parse_event_rewards(mumu_items)
        self.assertEqual(ev_mumu, EventRewards(pt_gained=1352, pt_total=312755, badges_gained=136, badges_held=7603))

        # 2. Runner 达成目标累计活动Pt 或 目标持有活动徽章 时自动停止并保存记录
        with tempfile.TemporaryDirectory() as td:
            cfg = Config()
            cfg.game.live_mode = "multi_grade"
            cfg.game.play_method = "auto_ticket"
            cfg.loop.auto_live = True
            cfg.loop.target_event_pt = 312000
            cfg.loop.target_event_badges = 99999
            check_run_config(cfg)

            class _FakeNav(GameNavigator):
                def __init__(self) -> None:
                    super().__init__(cfg, source=None, touch=None, ocr=None)
                    self.run_idx = 0
                    self.left_to: Screen | None = None

                def _sleep(self, _seconds: float) -> None:
                    pass

                def ensure_in_game(self, timeout_s: float = 180.0):
                    return Screen.MULTI_TOP

                def start_live(self, **kw):
                    self.run_idx += 1
                    self.last_auto_live = True
                    return ("PEKORISER", "expert", 28), 3

                def wait_auto_live_finish(self, timeout_s: float = 240.0) -> None:
                    pass

                def read_result(self, expected_total=None, timeout_s: float = 90.0):
                    return ResultCounts(counts={"perfect": 1167, "great": 0, "good": 0, "bad": 0, "miss": 53}, score=1708932, combo=179)

                def leave_result(self, timeout_s: float = 60.0):
                    seq = [
                        (Screen.RESULT_REWARD, [OcrItem(592, 248, 123, 26, "分数奖励"), OcrItem(1093, 643, 90, 23, "→下一步")]),
                        (Screen.RESULT_EXP_NEXT, [OcrItem(190, 128, 122, 29, "成员EXP"), OcrItem(1093, 643, 90, 23, "→下一步")]),
                        (Screen.RESULT_REWARD, user_items if self.run_idx == 1 else mumu_items),
                        (Screen.MULTI_CONTINUE, [OcrItem(543, 144, 178, 33, "要继续玩吗？"), OcrItem(758, 404, 57, 32, "结束")]),
                        (Screen.MULTI_TOP, [OcrItem(100, 48, 110, 32, "共同演出")]),
                    ]
                    self._seq = iter(seq)
                    self.look = lambda still_ok=False: self._next_step()  # type: ignore[assignment]
                    res = super().leave_result(timeout_s=5.0)
                    self.left_to = res
                    return res

                def _next_step(self):
                    scr, its = next(self._seq)
                    self._items = its
                    return scr, its

                def tap(self, point, label: str = "") -> None:
                    pass

            class _FakeSession:
                learned_offset_ms = 0.0
                offset_ms = 0.0

            store = RecordStore(td)
            runner = Runner(cfg, _FakeNav(), _FakeSession(), store)  # type: ignore[arg-type]
            done = runner.run()
            self.assertEqual(done, 2)
            hist = store.history(limit=None)
            self.assertEqual(len(hist), 2)
            self.assertEqual(hist[0].live_mode, "multi_grade")
            self.assertEqual(hist[0].event_pt_total, 311403)
            self.assertEqual(hist[1].event_pt_gained, 1352)
            self.assertEqual(hist[1].event_pt_total, 312755)
            self.assertEqual(hist[1].event_badges_gained, 136)
            self.assertEqual(hist[1].event_badges_held, 7603)

            # 3. CLI / agent_argv / GUI 往返同步
            win_ctrl = {"type": "win32", "window_title": "hololive Dreams"}
            _, argv = agent_argv(
                {
                    "task": "clear_boost",
                    "controller": win_ctrl,
                    "attach": {
                        "live_mode": "multi_grade",
                        "target_event_pt": 500000,
                        "target_event_badges": 12000,
                    },
                }
            )
            self.assertIn("game.live_mode=multi_grade", argv)
            self.assertIn("loop.target_event_pt=500000", argv)
            self.assertIn("loop.target_event_badges=12000", argv)

            from unittest import mock
            from holodreams_auto import gui as gui_mod

            p = Path(td) / "gui_cfg.yaml"
            save_config(cfg, p)
            with mock.patch.object(gui_mod, "GUI_STATE_FILE", Path(td) / "gui_state.json"):
                app = HoloDreamsApp(str(p))
                try:
                    args = app._run_args_for_clear_multi_grade()
                    self.assertIn("--live-mode", args)
                    self.assertIn("multi_grade", args)
                    self.assertIn("--target-pt", args)
                    self.assertIn("312000", args)
                    self.assertIn("--target-badges", args)
                    self.assertIn("99999", args)
                    app.update_idletasks()
                finally:
                    app.destroy()

            # 4. localize 多语言关键词一致性
            self.assertEqual(localize("Multi LIVE"), "共同演出")
            self.assertEqual(localize("Event Pt"), "活动Pt")
            self.assertEqual(localize("Event Badges"), "活动徽章")
            self.assertEqual(localize("Clear Rewards"), "达成奖励")
            self.assertEqual(localize("達成報酬"), "达成奖励")

    def test_achievement_milestone_and_reward_popup_dismiss(self) -> None:
        import cv2
        from holodreams_auto.nav.navigator import BTN_ACHIEVEMENT_ADVANCE, BTN_ACHIEVEMENT_CLOSE, GameNavigator

        # 1. 结算中途「达成奖励」（游玩次数/最大连击/最高得分/全连 + 右上角 ×）识别为 Screen.ACHIEVEMENT
        achv_items = [
            OcrItem(590, 114, 99, 28, "达成奖励"),
            OcrItem(668, 214, 121, 32, "最大连击"),
            OcrItem(252, 220, 117, 24, "最高得分"),
            OcrItem(252, 443, 118, 27, "★游玩次数"),
            OcrItem(240, 479, 112, 54, "5次/10"),
            OcrItem(670, 443, 77, 28, "只全连"),
            OcrItem(690, 539, 39, 18, "EASY"),
            OcrItem(769, 539, 66, 17, "NORMAL"),
            OcrItem(874, 539, 44, 18, "HARD"),
            OcrItem(961, 539, 56, 17, "EXPERT"),
        ]
        self.assertIs(classify(achv_items), Screen.ACHIEVEMENT)

        # 不能误伤选歌页底部「达成奖励」按钮
        song_sel_with_achv = [
            OcrItem(838, 535, 106, 23, "的达成奖励"),
            OcrItem(897, 625, 95, 27, "Pickup"),
            OcrItem(1123, 626, 53, 25, "决定"),
        ]
        self.assertIs(classify(song_sel_with_achv), Screen.MULTI_SONG_SELECT)

        # 2. 中型发奖弹窗与无按钮「获取的奖励」浮层（如「获取的奖励 + 红色钻石×50」）均识别为 Screen.REWARD
        reward_diamond_mid = [
            OcrItem(560, 110, 160, 32, "获得奖励"),
            OcrItem(580, 360, 140, 26, "红色钻石×50"),
            OcrItem(610, 555, 60, 32, "OK"),
        ]
        self.assertIs(classify(reward_diamond_mid), Screen.REWARD)

        reward_tap_anywhere = [
            OcrItem(555, 180, 170, 32, "获取的奖励"),
            OcrItem(580, 360, 140, 26, "红色钻石×50"),
        ]
        self.assertIs(classify(reward_tap_anywhere), Screen.REWARD)

        # 3. 实机顺序：达成奖励 → 点击触发「获取的奖励」→ 点击返回达成奖励 → 点击 × 关闭 → 获得的活动奖励 → 结束游戏
        achv_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        cv2.circle(achv_frame, (1042, 103), 26, (255, 205, 60), 4)
        cv2.line(achv_frame, (1030, 91), (1054, 115), (255, 205, 60), 5)
        cv2.line(achv_frame, (1054, 91), (1030, 115), (255, 205, 60), 5)

        seq = [
            (achv_items, achv_frame),
            (reward_tap_anywhere, np.zeros((720, 1280, 3), dtype=np.uint8)),
            (achv_items, achv_frame),
            (
                [
                    OcrItem(655, 146, 164, 25, "获得的活动奖励"),
                    OcrItem(718, 172, 154, 43, "1352"),
                    OcrItem(656, 183, 65, 30, "活动Pt"),
                    OcrItem(1038, 184, 171, 26, "累计312755"),
                    OcrItem(1093, 643, 90, 23, "→下一步"),
                ],
                np.zeros((720, 1280, 3), dtype=np.uint8),
            ),
            (
                [OcrItem(543, 144, 178, 33, "要继续玩吗？"), OcrItem(758, 404, 57, 32, "结束")],
                np.zeros((720, 1280, 3), dtype=np.uint8),
            ),
            (
                [OcrItem(100, 48, 110, 32, "共同演出"), OcrItem(948, 355, 138, 20, "与得分接近的玩家")],
                np.zeros((720, 1280, 3), dtype=np.uint8),
            ),
        ]

        class _AchvNav(GameNavigator):
            def __init__(self) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self.i = 0
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, label: str = "") -> None:
                self.taps.append((tuple(point), label))

            def look(self, still_ok: bool = False):
                its, frm = seq[min(self.i, len(seq) - 1)]
                self.i += 1
                self._items = its
                self._frame = frm
                return classify(its), its

        anav = _AchvNav()
        dest = anav.leave_result(timeout_s=10.0)
        self.assertIs(dest, Screen.MULTI_TOP)
        self.assertIsNotNone(anav.last_event_rewards)
        self.assertEqual(anav.last_event_rewards.pt_total, 312755)
        self.assertEqual(anav.taps[0], (BTN_ACHIEVEMENT_ADVANCE, "推进达成奖励"))
        self.assertEqual(anav.taps[1][1], "OK/关闭")
        self.assertEqual(anav.taps[2][1], "关闭达成奖励")
        self.assertLessEqual(abs(anav.taps[2][0][0] - BTN_ACHIEVEMENT_CLOSE[0]), 2)
        self.assertLessEqual(abs(anav.taps[2][0][1] - BTN_ACHIEVEMENT_CLOSE[1]), 2)

    def test_real_lb_recover_slider_refill_and_diamond_tab_safety(self) -> None:
        import cv2
        from holodreams_auto.nav.navigator import GameNavigator

        # 1. 实机截图 data/live_probe_lb_recover.png 上的持有药瓶(409)与恢复预览(10 > 11)解析
        real_img = cv2.imread(str(Path(__file__).resolve().parents[1] / "data" / "live_probe_lb_recover.png"))
        self.assertIsNotNone(real_img)
        recover_items = [
            OcrItem(799, 113, 69, 30, "用道具"),
            OcrItem(1054, 116, 66, 25, "用钻石"),
            OcrItem(938, 297, 45, 27, "转换"),
            OcrItem(819, 328, 33, 17, "409"),
            OcrItem(930, 562, 127, 33, "10 > 11"),
            OcrItem(805, 648, 71, 24, "取消"),
            OcrItem(1061, 648, 47, 25, "决定"),
        ]
        self.assertIs(classify(recover_items), Screen.LB_RECOVER)
        self.assertEqual(lb_item_owned(recover_items), 409)
        self.assertEqual(lb_preview(recover_items), (10, 11))

        # 2. 用道具滑块补充：need=3 且持有 409 瓶，先切「用道具」、点 2 次滑块 + (1102, 462)，再点「决定」并更新已补充次数
        recover_items_3 = [
            *recover_items[:4],
            OcrItem(930, 562, 127, 33, "10 > 13"),
            recover_items[5],
            recover_items[6],
        ]
        multi_top_refilled = [
            OcrItem(100, 48, 110, 32, "共同演出"),
            OcrItem(948, 355, 138, 20, "与得分接近的玩家"),
            OcrItem(1066, 40, 76, 28, "3/10"),
        ]
        seq = [
            (Screen.LB_RECOVER, recover_items, real_img),
            (Screen.LB_RECOVER, recover_items_3, real_img),
            (Screen.MULTI_TOP, multi_top_refilled, np.zeros((720, 1280, 3), dtype=np.uint8)),
        ]

        class _RefillNav(GameNavigator):
            def __init__(self, frames) -> None:
                cfg = Config()
                cfg.game.lb_refill = True
                super().__init__(cfg, source=None, touch=None, ocr=None)
                self.frames = frames
                self.idx = 0
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, label: str = "") -> None:
                self.taps.append((tuple(point), label))

            def look(self, still_ok: bool = False):
                scr, its, frm = self.frames[min(self.idx, len(self.frames) - 1)]
                self.idx += 1
                self._items = its
                self._frame = frm
                return scr, its

        rnav = _RefillNav(seq)
        rnav._refill_boost(3)
        self.assertFalse(rnav._refill_out)
        self.assertEqual(rnav._refilled, 3)
        plus_taps = [pt for pt, lbl in rnav.taps if lbl == "恢复药瓶+1"]
        self.assertEqual(plus_taps, [BTN_LB_RECOVER_PLUS, BTN_LB_RECOVER_PLUS])
        self.assertTrue(any(lbl == "决定（用道具恢复）" for _, lbl in rnav.taps))
        self.assertFalse(any("钻石" in lbl for _, lbl in rnav.taps))

        # 3. 当药瓶持有 0 时安全停止且点击取消，绝不点用钻石或灰色决定
        zero_items = [
            OcrItem(799, 113, 69, 30, "用道具"),
            OcrItem(1054, 116, 66, 25, "用钻石"),
            OcrItem(938, 297, 45, 27, "转换"),
            OcrItem(819, 328, 33, 17, "0"),
            OcrItem(930, 562, 127, 33, "0 > 0"),
            OcrItem(805, 648, 71, 24, "取消"),
            OcrItem(1061, 648, 47, 25, "决定"),
        ]
        znav = _RefillNav([(Screen.LB_RECOVER, zero_items, real_img), (Screen.LB_RECOVER, zero_items, real_img)])
        znav._refill_boost(1)
        self.assertTrue(znav._refill_out)
        self.assertEqual(znav._refilled, 0)
        self.assertEqual(znav.taps[-1][1], "取消")

    def test_icon_assets_and_score_farm_loop(self) -> None:
        import threading
        from unittest import mock
        from PIL import Image
        from holodreams_auto.cli import build_parser
        from holodreams_auto.commands import check_run_config
        from holodreams_auto.gui import APP_ICON_ICO, APP_ICON_PNG, HoloDreamsApp, build_task_queue_steps
        from holodreams_auto.nav.navigator import BTN_LB_MIN, BTN_LB_MINUS, GameNavigator

        # 1. 程序图标文件存在且格式正确
        self.assertTrue(APP_ICON_ICO.is_file())
        self.assertTrue(APP_ICON_PNG.is_file())
        with Image.open(APP_ICON_PNG) as im:
            self.assertEqual(im.size, (256, 256))
        with Image.open(APP_ICON_ICO) as ico:
            self.assertEqual(ico.format, "ICO")

        # 2. CLI 参数与 Maa 代理参数支持 --target-score / score_farm
        parser = build_parser()
        ns = parser.parse_args(["run", "--lb-cost", "0", "--target-score", "2000000", "--no-until-lb-empty"])
        self.assertEqual(ns.lb_cost, 0)
        self.assertEqual(ns.target_score, 2000000)
        self.assertTrue(ns.no_until_lb_empty)

        task, argv = agent_argv(
            {
                "task": "score_farm",
                "controller": {"type": "win32", "window_name": "hololive"},
                "attach": {"target_score": 2100000, "score_lb_cost": 0, "difficulty": "expert"},
            }
        )
        self.assertEqual(task, "score_farm")
        self.assertIn("loop.target_score=2100000", argv)
        self.assertIn("game.lb_cost=0", argv)
        self.assertIn("loop.clear_boost=false", argv)

        # 3. 刷分模式下 lb_cost=0 允许运行；若目标分数未达成则继续，>= target_score 时停止并通知
        cfg = Config()
        cfg.game.lb_cost = 0
        cfg.loop.clear_boost = False
        cfg.loop.target_score = 2000000
        check_run_config(cfg)

        class _ScoreRunner(Runner):
            def __init__(self, c: Config, scores: list[int | None]) -> None:
                self.cfg = c
                self.stop = threading.Event()
                self._scores = list(scores)
                self.nav = type("_Nav", (), {"ensure_in_game": lambda self: None})()
                self.last_event_rewards = None

            def run_once(self):
                sc = self._scores.pop(0)
                return None, ResultCounts(counts={"perfect": 500, "great": 0, "good": 0, "bad": 0, "miss": 0}, score=sc)

        with tempfile.TemporaryDirectory() as tmp:
            cfg.notify.channel = "webhook"
            cfg.notify.target = "http://127.0.0.1:9/hook"
            sent: list[tuple[str, str, str]] = []
            with mock.patch("holodreams_auto.runner.notify.send", side_effect=lambda _c, k, t, m: sent.append((k, t, m))):
                runner = _ScoreRunner(cfg, [1850000, None, 2045153, 2200000])
                played = runner.run()
            self.assertEqual(played, 3)
            self.assertEqual(len(sent), 1)
            self.assertEqual(sent[0][0], "done")
            self.assertIn("2045153", sent[0][2])

            # 4. GUI 队列与刷分参数构建互不串扰，且绑定了程序图标
            cfg_path = Path(tmp) / "cfg.yaml"
            state_path = Path(tmp) / "gui_state.json"
            save_config(cfg, cfg_path)
            with mock.patch("holodreams_auto.gui.GUI_STATE_FILE", state_path):
                app = HoloDreamsApp(str(cfg_path))
                try:
                    app._windows_set_titlebar_icon()
                    self.assertIsNotNone(app._window_icon_photo)
                    # 分别设置「多人野排清体力」、「单人清体力」与「目标刷分」，确认修改一侧完全不影响另外两侧
                    app.var_grade_difficulty.set("HARD")
                    app.var_grade_song_mode.set("随机选曲 (random)")
                    app.var_grade_song_list.set("Stellar Stellar")
                    app.var_grade_play_method.set("游戏内置 AUTO（消耗自动券）")
                    app.var_solo_difficulty.set("NORMAL")
                    app.var_solo_lb_cost.set("5")

                    app.var_target_score.set("2050000")
                    app.var_score_lb_cost.set("0")
                    app.var_score_difficulty.set("EXPERT")
                    app.var_score_song_mode.set("按歌单 (list)")
                    app.var_score_song_list.set("HPEKORISER")
                    app.var_score_play_method.set("实时视觉自动打歌")
                    app.var_q_score.set(True)

                    self.assertFalse(hasattr(app, "var_score_live_mode"))
                    self.assertEqual(app.var_grade_difficulty.get(), "HARD")
                    self.assertEqual(app.var_grade_song_mode.get(), "随机选曲 (random)")
                    self.assertEqual(app.var_grade_song_list.get(), "Stellar Stellar")
                    self.assertEqual(app.var_solo_difficulty.get(), "NORMAL")
                    self.assertEqual(app.var_solo_lb_cost.get(), "5")

                    score_args = app._run_args_for_score_farm()
                    grade_args = app._run_args_for_clear_multi_grade()
                    solo_args = app._run_args_for_clear_solo()
                    self.assertIn("--target-score", score_args)
                    self.assertIn("2050000", score_args)
                    self.assertEqual(score_args[score_args.index("--live-mode") + 1], "solo")
                    self.assertIn("--no-multi-pickup", score_args)
                    self.assertIn("--no-multi-reselect-leader", score_args)
                    self.assertEqual(score_args[score_args.index("-d") + 1], "expert")
                    self.assertEqual(score_args[score_args.index("--mode") + 1], "list")
                    self.assertEqual(score_args[score_args.index("--song") + 1], "HPEKORISER")
                    self.assertEqual(score_args[score_args.index("--play-mode") + 1], "vision")
                    self.assertIn("--lb-cost", score_args)
                    self.assertIn("--no-until-lb-empty", score_args)
                    self.assertNotIn("--until-lb-empty", score_args)

                    self.assertEqual(grade_args[grade_args.index("--target-score") + 1], "0")
                    self.assertEqual(grade_args[grade_args.index("--live-mode") + 1], "multi_grade")
                    self.assertEqual(grade_args[grade_args.index("-d") + 1], "hard")
                    self.assertEqual(grade_args[grade_args.index("--mode") + 1], "random")
                    self.assertEqual(grade_args[grade_args.index("--song") + 1], "Stellar Stellar")
                    self.assertEqual(grade_args[grade_args.index("--play-mode") + 1], "auto_ticket")
                    self.assertIn("--until-lb-empty", grade_args)

                    self.assertEqual(solo_args[solo_args.index("--live-mode") + 1], "solo")
                    self.assertEqual(solo_args[solo_args.index("-d") + 1], "normal")
                    self.assertEqual(solo_args[solo_args.index("--lb-cost") + 1], "5")
                    self.assertIn("--no-multi-reselect-leader", solo_args)
                    steps = build_task_queue_steps(
                        ["score", "daily"],
                        {"score": True, "daily": False},
                        [],
                        None,
                        score_args,
                    )
                    self.assertEqual(steps, [(score_args, "目标刷分")])
                finally:
                    app.destroy()

                # 重新打开窗口后，独立配置应仍各自独立持久化保留
                app2 = HoloDreamsApp(str(cfg_path))
                try:
                    self.assertEqual(app2.var_grade_difficulty.get(), "HARD")
                    self.assertEqual(app2.var_grade_song_list.get(), "Stellar Stellar")
                    self.assertEqual(app2.var_solo_difficulty.get(), "NORMAL")
                    self.assertEqual(app2.var_solo_lb_cost.get(), "5")
                    self.assertEqual(app2.var_score_difficulty.get(), "EXPERT")
                    self.assertEqual(app2.var_score_song_list.get(), "HPEKORISER")
                finally:
                    app2.destroy()

        # 5. set_boost_cost(0) 当持有能量>0时点击校准后的 << 与 - 圆心坐标，及 read_result 结算动画稳定等待
        class _LbNav(GameNavigator):
            def __init__(self) -> None:
                c = Config()
                c.loop.clear_boost = False
                super().__init__(c, source=None, touch=None, ocr=None)
                self._items = [OcrItem(1030, 38, 120, 32, "10/10")]
                self.taps: list[tuple[tuple[int, int], str]] = []
                self.idx = 0

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, label: str = "") -> None:
                self.taps.append((tuple(point), label))

            def look(self, still_ok: bool = False):
                self.idx += 1
                if self.idx == 1:
                    return Screen.UNIT_CONFIRM, [OcrItem(1030, 38, 120, 32, "10/10")]
                return Screen.LB_SETTING, [OcrItem(790, 95, 110, 30, "充能设定"), OcrItem(1050, 645, 70, 30, "决定")]

        lbnav = _LbNav()
        self.assertEqual(lbnav.set_boost_cost(0), 0)
        self.assertIn((BTN_LB_MIN, "充能<<最小"), lbnav.taps)
        self.assertEqual(sum(1 for _, lbl in lbnav.taps if lbl == "充能+1"), 0)

        lbnav3 = _LbNav()
        self.assertEqual(lbnav3.set_boost_cost(3), 3)
        self.assertIn((BTN_LB_MIN, "充能<<最小"), lbnav3.taps)
        self.assertEqual(sum(1 for _, lbl in lbnav3.taps if lbl == "充能+1"), 3)

        class _ResultSettleNav(GameNavigator):
            def __init__(self) -> None:
                c = Config()
                super().__init__(c, source=None, touch=None, ocr=type("_O", (), {"read_text": staticmethod(lambda _f, _r: "")})())
                frm = np.zeros((720, 1280, 3), dtype=np.uint8)
                mid = [
                    OcrItem(80, 30, 120, 30, "RESULT"),
                    OcrItem(180, 300, 110, 26, "PERFECT"),
                    OcrItem(340, 300, 80, 26, "1220"),
                    OcrItem(876, 86, 77, 24, "SCORE"),
                    OcrItem(925, 118, 220, 40, "1500000"),
                ]
                done = [
                    OcrItem(80, 30, 120, 30, "RESULT"),
                    OcrItem(180, 300, 110, 26, "PERFECT"),
                    OcrItem(340, 300, 80, 26, "1220"),
                    OcrItem(876, 86, 77, 24, "SCORE"),
                    OcrItem(925, 118, 220, 40, "2910000"),
                ]
                self.seq = [
                    (Screen.RESULT, [OcrItem(80, 30, 120, 30, "RESULT"), OcrItem(180, 300, 110, 26, "PERFECT")], frm),
                    (Screen.RESULT, mid, frm),
                    (Screen.RESULT, done, frm),
                    (Screen.RESULT, done, frm),
                ]
                self.i = 0

            def _sleep(self, _seconds: float) -> None:
                pass

            def look(self, still_ok: bool = False):
                scr, its, frm = self.seq[min(self.i, len(self.seq) - 1)]
                self.i += 1
                self._frame = frm
                return scr, its

        counts_settled = _ResultSettleNav().read_result(timeout_s=10.0)
        self.assertEqual(counts_settled.counts.get("perfect"), 1220)
        self.assertEqual(counts_settled.score, 2910000)

    def test_minigames_high_low_and_fishing_integration(self) -> None:
        import contextlib
        import os
        import sys
        import threading
        from unittest import mock
        from holodreams_auto.cli import build_parser
        from holodreams_auto.gui import HoloDreamsApp, build_task_queue_steps
        from holodreams_auto.minigames import (
            FISHING_DIR,
            HIGH_LOW_DIR,
            _BridgeMouseController,
            run_fishing,
            run_high_low,
        )

        # 1. 验证 third_party 目录与授权声明均已就位
        self.assertTrue((HIGH_LOW_DIR / "auto_bot.py").is_file())
        self.assertTrue((HIGH_LOW_DIR / "licenses" / "poker-core-MIT.txt").is_file())
        self.assertTrue((FISHING_DIR / "auto_fishing.py").is_file())
        self.assertTrue((FISHING_DIR / "LICENSE").is_file())

        # 2. 验证 CLI 与 Maa agent 参数分发
        parser = build_parser()
        ns_hl = parser.parse_args(["high-low", "--strategy", "phased", "--max-coins", "15000"])
        self.assertEqual(ns_hl.strategy, "phased")
        self.assertEqual(ns_hl.max_coins, 15000)

        ns_fs = parser.parse_args(["fishing", "--target-catches", "12", "--lead", "0.25", "--fps", "35", "--once", "--stop-hotkey", "none"])
        self.assertEqual(ns_fs.target_catches, 12)
        self.assertAlmostEqual(ns_fs.lead, 0.25)
        self.assertTrue(ns_fs.once)

        t_hl, argv_hl = agent_argv(
            {
                "task": "high_low",
                "controller": {"type": "win32", "window_name": "hololive"},
                "attach": {"high_low_strategy": "phased", "high_low_max_coins": 12000},
            }
        )
        self.assertEqual(t_hl, "high_low")
        self.assertEqual(argv_hl[-5:], ["high-low", "--strategy", "phased", "--max-coins", "12000"])

        t_fs, argv_fs = agent_argv(
            {
                "task": "fishing",
                "controller": {"type": "win32", "window_name": "hololive"},
                "attach": {"fishing_target_catches": 8},
            }
        )
        self.assertEqual(t_fs, "fishing")
        self.assertEqual(argv_fs[-5:], ["fishing", "--target-catches", "8", "--stop-hotkey", "none"])

        # 3. 构造模拟 1280x720 设备，端到端实测 run_high_low 与 run_fishing 的设备桥接与模块隔离
        class _FakeSource:
            def __init__(self) -> None:
                self.size = (1280, 720)
                self.idle_s = 0.05
                self.hwnd = 12345
                self.grabs = 0

            def grab(self):
                self.grabs += 1
                return np.zeros((720, 1280, 3), dtype=np.uint8), 0.0

        class _FakeTouch:
            def __init__(self) -> None:
                self.events: list[tuple] = []

            def down(self, finger: int, x: int, y: int) -> None:
                self.events.append(("down", finger, x, y))

            def up(self, finger: int) -> None:
                self.events.append(("up", finger))

            def flush(self) -> None:
                pass

            def tap(self, x: int, y: int, hold_s: float = 0.06) -> None:
                self.events.append(("tap", x, y))

            def release_all(self) -> None:
                self.events.append(("release_all",))

        fake_src = _FakeSource()
        fake_touch = _FakeTouch()

        # 验证 MouseController 桥接固定使用槽位 9（不误触 Win32 音游轨道按键）
        mc = _BridgeMouseController(fake_touch)
        mc.press_gameplay(1280, 720)
        mc.release()
        mc.click((640, 360))
        self.assertEqual(fake_touch.events, [("down", 9, 640, 360), ("up", 9), ("tap", 640, 360)])

        cfg = Config()
        cfg.device.backend = "mumu"

        @contextlib.contextmanager
        def _fake_open_device(_cfg):
            yield fake_src, fake_touch

        ns_hl_nonav = parser.parse_args(["high-low", "--no-auto-nav"])
        self.assertFalse(ns_hl_nonav.auto_nav)
        ns_fs_nonav = parser.parse_args(["fishing", "--no-auto-nav"])
        self.assertFalse(ns_fs_nonav.auto_nav)

        # 实测 run_fishing 真实加载 third_party/fishing，降帧等待且结束后恢复 idle_s 并清理 sys.modules
        with mock.patch("holodreams_auto.minigames.open_device", side_effect=_fake_open_device):
            catches = run_fishing(cfg, max_seconds=0.08, stop_hotkey="none", fps=30.0, auto_nav=False)
        self.assertEqual(catches, 0)
        self.assertGreater(fake_src.grabs, 0)
        self.assertAlmostEqual(fake_src.idle_s, 0.05)
        self.assertNotIn("auto_fishing", sys.modules)
        self.assertNotIn("app_locale", sys.modules)

        # 实测 run_high_low 真实加载 third_party/high_low 并执行 auto_play_loop + 1920x1080->1280x720 桥接
        hl_stop = threading.Event()
        hl_capture_shapes: list[tuple[int, int, int]] = []
        orig_grab = fake_src.grab

        def _hl_grab():
            frm, ts = orig_grab()
            ab = sys.modules.get("auto_bot")
            if ab is not None and not hl_capture_shapes:
                hl_capture_shapes.append((frm.shape[0], frm.shape[1], frm.shape[2]))
                ab.safe_click(960, 540, 0, 0)
                hl_stop.set()
            return frm, ts

        fake_src.grab = _hl_grab  # type: ignore[method-assign]
        with tempfile.TemporaryDirectory() as hl_tmp, mock.patch.dict(os.environ, {"LOCALAPPDATA": hl_tmp}):
            with mock.patch("holodreams_auto.minigames.open_device", side_effect=_fake_open_device):
                coins = run_high_low(cfg, stop=hl_stop, strategy="legacy", max_coins=15000, auto_nav=False)
        self.assertIsInstance(coins, int)
        self.assertEqual(hl_capture_shapes, [(720, 1280, 3)])
        self.assertTrue(any(ev[0] == "tap" and 635 <= ev[1] <= 645 and 355 <= ev[2] <= 365 for ev in fake_touch.events))
        self.assertNotIn("auto_bot", sys.modules)
        self.assertNotIn("app_locale", sys.modules)

        # 4. 验证 GUI 队列包含 guess/fishing 参数与顺序构建（含关闭自动寻路）
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "cfg.yaml"
            save_config(cfg, cfg_path)
            with mock.patch("holodreams_auto.gui.GUI_STATE_FILE", Path(tmp) / "gui_state.json"):
                app = HoloDreamsApp(str(cfg_path))
                try:
                    app.var_hl_max_coins.set("12000")
                    app.var_hl_auto_nav.set(False)
                    app.var_fish_catches.set("15")
                    app.var_fish_once.set(True)
                    hl_args = app._run_args_for_high_low()
                    fs_args = app._run_args_for_fishing()
                    self.assertEqual(hl_args, ["high-low", "--strategy", "legacy", "--max-coins", "12000", "--no-auto-nav"])
                    self.assertIn("--target-catches", fs_args)
                    self.assertIn("15", fs_args)
                    self.assertIn("--once", fs_args)
                    self.assertNotIn("--no-auto-nav", fs_args)
                    steps = build_task_queue_steps(
                        ["high_low", "fishing"],
                        {"high_low": True, "fishing": True},
                        [],
                        [],
                        high_low_args=hl_args,
                        fishing_args=fs_args,
                    )
                    self.assertEqual(steps, [(hl_args, "猜高低"), (fs_args, "自动钓鱼")])
                finally:
                    app.destroy()

    def test_minigame_map_pathfinding_high_low_and_fishing(self) -> None:
        import cv2
        import threading
        from unittest import mock
        from holodreams_auto.minigames import (
            BTN_HOME_MAP,
            BTN_MAP_CARD_CLOSE,
            BTN_MAP_FLOOR_PLAY,
            BTN_MAP_MOVE,
            BTN_MAP_PIN_HIGH_LOW,
            BTN_MAP_PIN_LAMY_FISHING,
            BTN_MAP_TAB_ARCADE,
            BTN_MAP_TAB_BAY,
            BTN_MAP_ZOOM_MIN,
            _card_matches_target,
            _detect_map_pins,
            _enter_minigame_from_park,
            _is_in_high_low,
            _navigate_via_map,
            ensure_minigame_ready,
        )
        from holodreams_auto.nav.navigator import GameNavigator

        # 1. Screen.MAP 与卡片匹配校验
        hl_map_items = [
            OcrItem(104, 18, 47, 24, "MAP"),
            OcrItem(108, 44, 165, 32, "电玩巨蛋城"),
            OcrItem(969, 188, 99, 27, "强欲之牌"),
            OcrItem(985, 238, 69, 24, "猜高低"),
            OcrItem(988, 521, 67, 25, "√移动"),
            OcrItem(189, 649, 47, 29, "大厅"),
            OcrItem(286, 651, 90, 27, "游玩区域"),
        ]
        self.assertIs(classify(hl_map_items), Screen.MAP)
        self.assertEqual(_card_matches_target(hl_map_items, "high_low"), (True, True))
        self.assertEqual(_card_matches_target(hl_map_items, "fishing"), (False, False))

        fs_map_items = [
            OcrItem(104, 18, 47, 24, "MAP"),
            OcrItem(106, 44, 199, 32, "汽水泡泡海湾"),
            OcrItem(935, 189, 168, 25, "米的冰天雪堡"),
            OcrItem(994, 236, 50, 28, "钓场"),
            OcrItem(987, 519, 69, 28, "√移动"),
        ]
        self.assertIs(classify(fs_map_items), Screen.MAP)
        self.assertEqual(_card_matches_target(fs_map_items, "fishing"), (True, True))

        # 探测图钉列表包含主坐标；card_open=False 时右侧区域图钉 (1115, 260) 应保留
        self.assertIn(BTN_MAP_PIN_HIGH_LOW, _detect_map_pins(None, "high_low"))
        self.assertIn(BTN_MAP_PIN_LAMY_FISHING, _detect_map_pins(None, "fishing"))
        pin_frm = np.zeros((720, 1280, 3), dtype=np.uint8)
        cv2.circle(pin_frm, (1115, 260), 22, (40, 180, 255), -1)  # BGR 橙黄手柄图钉 (HSV H~19)
        pins_closed = _detect_map_pins(pin_frm, "high_low", card_open=False)
        self.assertTrue(any(abs(px - 1115) <= 6 and abs(py - 260) <= 6 for px, py in pins_closed))
        pins_open = _detect_map_pins(pin_frm, "high_low", card_open=True)
        self.assertFalse(any(abs(px - 1115) <= 6 and abs(py - 260) <= 6 for px, py in pins_open))

        # 动态水印导致 OCR 漏识「移动」文字时，依靠蓝色按钮 HSV 兜底仍可精确匹配卡片
        shimmer_items = [it for it in hl_map_items if "移动" not in it.text]
        move_frm = np.zeros((720, 1280, 3), dtype=np.uint8)
        cv2.rectangle(move_frm, (920, 505), (1120, 560), (245, 160, 30), -1)  # BGR 蓝色「移动」按钮
        self.assertEqual(_card_matches_target(shimmer_items, "high_low", move_frm), (True, True))

        # 钓鱼「GET!」结算界面不能误判为猜高低 HOLD_CARDS
        fish_get_items = [
            OcrItem(684, 24, 90, 32, "GET!"),
            OcrItem(276, 539, 140, 24, "这里能钓到的鱼"),
            OcrItem(115, 637, 90, 26, "更换鱼饵"),
        ]
        fake_hl_bot = type("_HLBot", (), {"REFERENCE_WIDTH": 1920, "REFERENCE_HEIGHT": 1080, "detect_game_state": staticmethod(lambda _img: "HOLD_CARDS")})()
        self.assertFalse(_is_in_high_low(np.zeros((720, 1280, 3), dtype=np.uint8), fish_get_items, fake_hl_bot))

        # 2. 状态机模拟：主界面 -> MAP -> 切区域/游玩区域 -> 点点位/移动 -> 走近并点击进入猜高低
        home_base = [
            OcrItem(900, 72, 48, 20, "演出"),
            OcrItem(968, 72, 48, 20, "任务"),
            OcrItem(1216, 65, 40, 20, "菜单"),
        ]
        map_center = [OcrItem(104, 18, 47, 24, "MAP"), OcrItem(108, 44, 140, 32, "中心广场")]
        map_arcade_bare = [
            OcrItem(104, 18, 47, 24, "MAP"),
            OcrItem(108, 44, 165, 32, "电玩巨蛋城"),
            OcrItem(189, 649, 47, 29, "大厅"),
            OcrItem(286, 651, 90, 27, "游玩区域"),
        ]
        park_with_pill = [*home_base, OcrItem(980, 420, 120, 36, "玩猜高低")]
        hl_ready = [OcrItem(400, 500, 100, 40, "HIGH"), OcrItem(700, 500, 100, 40, "LOW")]

        class _PathNav(GameNavigator):
            def __init__(self, seq):
                super().__init__(Config(), source=type("_S", (), {"size": (1280, 720)})(), touch=type("_T", (), {"down": lambda *a: None, "move": lambda *a: None, "up": lambda *a: None, "flush": lambda *a: None})(), ocr=None)
                self.seq = list(seq)
                self.idx = 0
                self.taps = []
                self.walked = []
                self._frm = np.zeros((720, 1280, 3), dtype=np.uint8)

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, label: str = "") -> None:
                self.taps.append((tuple(point), label))

            def _walk_step(self, dx: int, dy: int, hold_s: float = 0.4) -> None:
                self.walked.append((dx, dy))

            def look(self, still_ok: bool = False):
                its = self.seq[min(self.idx, len(self.seq) - 1)]
                self.idx += 1
                self._frame = self._frm
                self._items = its
                return classify(its), its

        hl_nav = _PathNav([
            home_base,        # _navigate_via_map initial look -> HOME
            map_center,       # after tapping BTN_HOME_MAP -> MAP
            map_arcade_bare,  # after tapping arcade tab -> 电玩巨蛋城
            map_arcade_bare,  # after tapping 游玩区域
            hl_map_items,     # after tapping pin -> 强欲之牌 card open
            home_base,        # _enter_minigame_from_park wait load
            home_base,        # park check before walk
            home_base,        # park 1 step away -> walks forward
            park_with_pill,   # pill visible -> 玩猜高低
            hl_ready,         # check_ready inside loop!
        ])
        _navigate_via_map(hl_nav, "high_low")
        entered = _enter_minigame_from_park(
            hl_nav,
            "high_low",
            lambda _f, its, _e: any(i.text == "HIGH" for i in its),
            timeout_s=5.0,
        )
        self.assertTrue(entered)
        self.assertIn((BTN_HOME_MAP, "打开地图(MAP)"), hl_nav.taps)
        self.assertIn((BTN_MAP_TAB_ARCADE, "切换地图区域·电玩巨蛋城"), hl_nav.taps)
        self.assertIn((BTN_MAP_ZOOM_MIN, "缩放地图总览"), hl_nav.taps)
        self.assertIn((BTN_MAP_PIN_HIGH_LOW, "选中地图点位#1"), hl_nav.taps)
        self.assertTrue(any(lbl == "地图·移动" for _, lbl in hl_nav.taps))
        self.assertTrue(any("玩猜高低" in lbl for _, lbl in hl_nav.taps))
        self.assertTrue(hl_nav.walked)

        # 3. 钓鱼地图寻路：关闭错误卡片 -> 切汽水泡泡海湾 -> 点雪堡点位 -> 移动 -> 进入钓场
        wrong_bay_card = [
            OcrItem(104, 18, 47, 24, "MAP"),
            OcrItem(106, 44, 199, 32, "汽水泡泡海湾"),
            OcrItem(950, 188, 120, 27, "扭蛋商店"),
            OcrItem(988, 521, 67, 25, "√移动"),
        ]
        fs_nav = _PathNav([
            home_base,         # _navigate_via_map initial look -> HOME
            wrong_bay_card,    # opened MAP with unrelated card
            [OcrItem(104, 18, 47, 24, "MAP"), OcrItem(106, 44, 199, 32, "汽水泡泡海湾")],  # after closing wrong card
            fs_map_items,      # tapped Lamy pin -> card open
            home_base,         # teleported (wait load)
            [*home_base, OcrItem(740, 260, 80, 28, "Fishing")],  # off-center 3D label: must still walk straight forward!
            [*home_base, OcrItem(990, 420, 110, 36, "开始钓鱼")],
            [OcrItem(990, 620, 90, 30, "抛竿")],
        ])
        _navigate_via_map(fs_nav, "fishing")
        fs_entered = _enter_minigame_from_park(
            fs_nav,
            "fishing",
            lambda _f, its, _e: any("抛竿" in i.text for i in its),
            timeout_s=5.0,
        )
        self.assertTrue(fs_entered)
        self.assertTrue(fs_nav.walked)
        self.assertTrue(all(dx == 0 and dy < 0 for dx, dy in fs_nav.walked))
        self.assertIn((BTN_MAP_CARD_CLOSE, "关闭当前地图详情卡"), fs_nav.taps)
        self.assertIn((BTN_MAP_PIN_LAMY_FISHING, "选中地图点位#1"), fs_nav.taps)
        self.assertTrue(any(lbl == "地图·移动" for _, lbl in fs_nav.taps))
        self.assertTrue(any("开始钓鱼" in lbl for _, lbl in fs_nav.taps))

        # 4. 已处于目标界面时零点击直接返回
        already_src = type("_AS", (), {"size": (1280, 720), "grab": lambda self: (np.zeros((720, 1280, 3), dtype=np.uint8), 0.0)})()
        taps_zero: list = []
        with mock.patch("holodreams_auto.minigames.open_ocr", return_value=type("_AO", (), {"read": lambda self, _f: hl_ready})()):
            with mock.patch("holodreams_auto.minigames._navigate_via_map") as m_nav:
                ok_fast = ensure_minigame_ready(
                    Config(),
                    already_src,
                    type("_AT", (), {"tap": lambda *a: taps_zero.append(a)})(),
                    "high_low",
                    lambda _f, its, _e: any(i.text == "HIGH" for i in its),
                    threading.Event(),
                )
        self.assertTrue(ok_fast)
        m_nav.assert_not_called()
        self.assertEqual(taps_zero, [])

    def test_universal_subscreen_ensure_in_game_and_go_home(self) -> None:
        import cv2
        from holodreams_auto.minigames import _enter_minigame_from_park
        from holodreams_auto.nav.daily import BTN_PARK_DIALOG, BTN_TOP_CLOSE
        from holodreams_auto.nav.navigator import GameNavigator

        home_base = [
            OcrItem(900, 72, 48, 20, "演出"),
            OcrItem(968, 72, 48, 20, "任务"),
            OcrItem(1216, 65, 40, 20, "菜单"),
        ]
        # 构造右上角标准圆形关闭钮画面（模拟实机各子界面右上角 × 按钮）
        corner_frm = np.full((720, 1280, 3), 60, dtype=np.uint8)
        cv2.circle(corner_frm, (1223, 55), 26, (255, 255, 255), -1)
        cv2.circle(corner_frm, (1223, 55), 26, (200, 120, 60), 3)

        hl_result = [
            OcrItem(36, 60, 110, 40, "HigheLow"),
            OcrItem(700, 177, 90, 30, "获得代币"),
            OcrItem(1055, 622, 90, 34, "结束"),
        ]
        hl_leave_confirm = [
            OcrItem(518, 301, 240, 30, "确定中途离开房间吗？"),
            OcrItem(618, 523, 120, 34, "退出房间"),
        ]
        fish_get = [
            OcrItem(684, 24, 90, 32, "GET!"),
            OcrItem(276, 539, 140, 24, "这里能钓到的鱼"),
            OcrItem(115, 637, 90, 26, "更换鱼饵"),
            OcrItem(760, 632, 90, 34, "算了"),
            OcrItem(1010, 632, 110, 34, "继续"),
        ]
        gacha_screen = [
            OcrItem(53, 46, 110, 30, "抽取记录"),
            OcrItem(1110, 580, 120, 40, "抽取1次"),
        ]
        title_loading = [OcrItem(540, 580, 200, 40, "TAP TO START"), OcrItem(40, 680, 180, 24, "COVER Corp.")]
        now_loading = [OcrItem(540, 350, 200, 36, "NOW LOADING 45%")]

        class _SubNav(GameNavigator):
            def __init__(self, seq):
                super().__init__(
                    Config(),
                    source=type("_S", (), {"size": (1280, 720)})(),
                    touch=type("_T", (), {"down": lambda *a: None, "move": lambda *a: None, "up": lambda *a: None, "flush": lambda *a: None})(),
                    ocr=None,
                )
                self.seq = list(seq)
                self.idx = 0
                self.taps = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, label: str = "") -> None:
                self.taps.append((tuple(point), label))

            def look(self, still_ok: bool = False):
                frm, its = self.seq[min(self.idx, len(self.seq) - 1)]
                self.idx += 1
                self._frame = frm
                self._items = its
                return classify(its), its

        # 1. ensure_in_game 立即识别各类游戏内子界面，绝不误认标题/加载画面
        probe_nav = _SubNav([(corner_frm, hl_result)])
        probe_nav._frame = corner_frm
        self.assertIsNotNone(probe_nav._detect_top_corner_close())
        self.assertTrue(probe_nav._looks_like_in_game(Screen.UNKNOWN, hl_result))
        self.assertTrue(probe_nav._looks_like_in_game(Screen.UNKNOWN, gacha_screen))
        self.assertFalse(probe_nav._looks_like_in_game(Screen.UNKNOWN, title_loading))
        self.assertFalse(probe_nav._looks_like_in_game(Screen.UNKNOWN, now_loading))

        # 2. go_home 能依次安全退出 High & Low 结算、二次退出确认、钓鱼 GET!（点算了不点继续）和扭蛋（不点抽取）
        hl_res_nav = _SubNav([(corner_frm, hl_result), (corner_frm, hl_leave_confirm), (corner_frm, home_base)])
        self.assertIs(hl_res_nav.ensure_in_game(timeout_s=3.0), Screen.UNKNOWN)
        hl_res_nav.idx = 0
        hl_res_nav.go_home(timeout_s=3.0)
        self.assertTrue(any(lbl == "关闭当前子界面" and 1215 <= pt[0] <= 1230 for pt, lbl in hl_res_nav.taps))
        self.assertTrue(any(lbl == "退出猜高低房间" for _, lbl in hl_res_nav.taps))

        fish_nav = _SubNav([(np.zeros((720, 1280, 3), dtype=np.uint8), fish_get), (corner_frm, gacha_screen), (corner_frm, home_base)])
        fish_nav.go_home(timeout_s=3.0)
        self.assertTrue(any(lbl == "关闭弹窗(算了)" and pt[0] < 900 for pt, lbl in fish_nav.taps))
        self.assertFalse(any(pt[0] > 980 and pt[1] > 550 for pt, _ in fish_nav.taps))
        self.assertTrue(any(lbl == "关闭当前子界面" for _, lbl in fish_nav.taps) or any(pt == BTN_TOP_CLOSE for pt, _ in fish_nav.taps))

        # 3. 猜高低每日上限 NPC 对话（「今天结束啦～下次再来哦～」）直接关闭对话并干净返回 False
        cap_nav = _SubNav([
            (corner_frm, home_base),
            (corner_frm, [*home_base, OcrItem(935, 430, 71, 28, "猜高低")]),
            (corner_frm, [*home_base, OcrItem(475, 626, 260, 28, "今天结束啦～下次再来哦～")]),
        ])
        cap_entered = _enter_minigame_from_park(cap_nav, "high_low", lambda _f, _i, _e: False, timeout_s=5.0)
        self.assertFalse(cap_entered)
        self.assertIn((BTN_PARK_DIALOG, "猜高低·关闭上限提示"), cap_nav.taps)

        # 4. _is_in_fishing 互斥防护：绝不在猜高低/扭蛋页面误判已在钓鱼，同时支持钓鱼 reward/encyclopedia 状态
        from types import SimpleNamespace
        from holodreams_auto.minigames import _is_in_fishing

        fake_vision_reward = type("_BV", (), {"analyze": staticmethod(lambda _f, _l: SimpleNamespace(track_present=False, tap=False, catch_result=False, scene="reward"))})()
        fake_vision_item_detail = type("_BV2", (), {"analyze": staticmethod(lambda _f, _l: SimpleNamespace(track_present=False, tap=False, catch_result=False, scene="item_detail"))})()
        self.assertFalse(_is_in_fishing(corner_frm, hl_result, fake_vision_reward))
        self.assertFalse(_is_in_fishing(corner_frm, gacha_screen, fake_vision_reward))
        # 传送白屏/加载画面或仍在 3D 乐园（含 Alt/Space 提示）绝不能因 item_detail 误判已进入钓鱼
        self.assertFalse(_is_in_fishing(corner_frm, [], fake_vision_item_detail))
        self.assertFalse(_is_in_fishing(corner_frm, [OcrItem(580, 350, 120, 30, "Now Loading")], fake_vision_item_detail))
        self.assertFalse(_is_in_fishing(corner_frm, [OcrItem(1167, 675, 40, 24, "Alt")], fake_vision_item_detail))
        self.assertTrue(_is_in_fishing(corner_frm, [OcrItem(99, 32, 60, 28, "钓鱼")], fake_vision_reward))
        self.assertTrue(_is_in_fishing(corner_frm, [OcrItem(99, 32, 60, 28, "Fishing")], fake_vision_item_detail))

    def test_ap_s_detection_scanner_runner_and_gui_isolation(self) -> None:
        from unittest import mock

        import cv2
        from holodreams_auto import gui as gui_mod
        from holodreams_auto.agent.params import agent_argv
        from holodreams_auto.cli import build_parser
        from holodreams_auto.config import parse_ap_s_difficulties
        from holodreams_auto.nav.navigator import BTN_SONG_LIST_NEXT, GameNavigator
        from holodreams_auto.nav.screens import (
            SONG_DIFF_PILL_CENTERS,
            SONG_FILTER_CHIPS,
            SONG_LIST_DOT_CENTERS,
            SongSelectStatus,
            song_select_active_difficulty,
            song_select_count,
            song_select_dot_statuses,
            song_select_filter_chip_on,
            song_select_filter_vinyl_tab_active,
            song_select_has_selected_card,
            song_select_high_score,
            song_select_in_list_view,
            song_select_rank,
            song_select_rank_is_s,
            song_select_selected_title,
        )
        from holodreams_auto.runner import Runner

        # 1. 难度解析与校验
        self.assertEqual(parse_ap_s_difficulties("expert"), ("expert",))
        self.assertEqual(parse_ap_s_difficulties("all"), ("easy", "normal", "hard", "expert"))
        self.assertEqual(parse_ap_s_difficulties("hard,expert,hard"), ("hard", "expert"))
        with self.assertRaises(ValueError):
            parse_ap_s_difficulties("master")

        # 2. 合成列表视图选曲画面：验证 4 种圆点 (ap/fc/clear/none)、Rank (S/A/B/C/none) 与 00000000 否决
        def _make_song_frame(
            dots: dict[str, str],
            rank: str,
            active_diff: str = "expert",
        ) -> np.ndarray:
            frm = np.full((720, 1280, 3), 90, dtype=np.uint8)
            # 选中曲目白色卡片与底栏浅灰条
            frm[315:408, 70:560] = (252, 250, 250)
            frm[408:450, 70:560] = (242, 240, 240)
            # 绘制 4 个难度圆点
            for d, st in dots.items():
                cx, cy = (round(v) for v in SONG_LIST_DOT_CENTERS[d])
                if st == "none":
                    cv2.circle(frm, (cx, cy), 8, (205, 198, 198), -1)
                elif st == "clear":
                    # 亮黄 (HSV H≈30 -> BGR=(60, 255, 255))
                    cv2.circle(frm, (cx, cy), 8, (60, 255, 255), -1)
                elif st == "fc":
                    # 粉红 (HSV H≈158 -> BGR=(190, 60, 255))
                    cv2.circle(frm, (cx, cy), 8, (190, 60, 255), -1)
                elif st == "ap":
                    # 彩虹渐变（沿对角线平滑扫过 青→蓝→紫→粉，贴近游戏实机 AP 圆点）
                    for dy in range(-7, 8):
                        for dx in range(-7, 8):
                            if dx * dx + dy * dy <= 49:
                                t = max(0.0, min(1.0, (dx + dy + 8.5) / 17.0))
                                hue = int(round(78 + t * 88))
                                bgr = cv2.cvtColor(np.array([[[hue, 170, 252]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
                                frm[cy + dy, cx + dx] = bgr
            # 绘制右下角当前选中难度白色椭圆高亮
            for d, (dx, dy) in SONG_DIFF_PILL_CENTERS.items():
                ix, iy = round(dx), round(dy)
                if d == active_diff:
                    frm[iy - 14 : iy + 24, ix - 30 : ix + 31] = (255, 255, 255)
                else:
                    frm[iy - 14 : iy + 24, ix - 30 : ix + 31] = (220, 140, 180)
            # 绘制右侧 Rank 徽章 (x=696..784, y=332..428)
            if rank != "none":
                # 白色外轮廓底框
                frm[332:428, 696:784] = (255, 255, 255)
                if rank == "S":
                    frm[338:360, 712:768] = (70, 235, 255)   # top yellow
                    frm[368:392, 712:768] = (200, 90, 250)   # mid pink/purple
                    frm[396:422, 708:772] = (255, 200, 80)   # bot cyan/blue
                elif rank == "A":
                    frm[340:420, 706:774] = (185, 70, 255)   # solid pink
                elif rank == "B":
                    frm[340:420, 706:774] = (50, 215, 255)   # solid yellow/orange
                elif rank == "C":
                    frm[340:420, 706:774] = (140, 235, 70)   # solid green
            return frm

        frm_all = _make_song_frame(
            {"easy": "ap", "normal": "none", "hard": "fc", "expert": "clear"},
            rank="S",
            active_diff="expert",
        )
        self.assertTrue(song_select_has_selected_card(frm_all))
        self.assertEqual(song_select_active_difficulty(frm_all), "expert")
        self.assertEqual(
            song_select_dot_statuses(frm_all),
            {"easy": "ap", "normal": "none", "hard": "fc", "expert": "clear"},
        )
        self.assertEqual(song_select_rank(frm_all), "S")
        self.assertTrue(song_select_rank_is_s(frm_all))
        # 若最高分显式为 00000000，即使背景彩色也必须判为 none
        items_zero = [OcrItem(700, 452, 160, 30, "00000000")]
        self.assertEqual(song_select_high_score(items_zero), 0)
        self.assertEqual(song_select_rank(frm_all, items_zero), "none")
        self.assertFalse(song_select_rank_is_s(frm_all, items_zero))

        for rk in ("A", "B", "C", "none"):
            f_rk = _make_song_frame({"easy": "ap", "normal": "ap", "hard": "ap", "expert": "ap"}, rank=rk)
            self.assertEqual(song_select_rank(f_rk), rk)
            self.assertEqual(song_select_rank_is_s(f_rk), False)

        # 筛选抽屉黑胶分页与芯片高亮检测
        flt_frm = np.full((720, 1280, 3), 252, dtype=np.uint8)
        flt_frm[618:624, 830:990] = (240, 200, 60)  # vinyl tab cyan underline
        flt_frm[618:624, 1050:1210] = (235, 235, 235)
        ap_cx, ap_cy = SONG_FILTER_CHIPS["not_ap"]
        flt_frm[ap_cy - 10 : ap_cy + 10, ap_cx - 70 : ap_cx + 40] = (250, 205, 85)
        self.assertTrue(song_select_filter_vinyl_tab_active(flt_frm))
        self.assertTrue(song_select_filter_chip_on(flt_frm, "not_ap"))
        self.assertFalse(song_select_filter_chip_on(flt_frm, "not_s"))
        # 切到右侧成员分页时芯片读取必须返回 False（防止蓝色头像误判）
        flt_frm[618:624, 830:990] = (235, 235, 235)
        flt_frm[618:624, 1050:1210] = (240, 200, 60)
        self.assertFalse(song_select_filter_vinyl_tab_active(flt_frm))
        self.assertFalse(song_select_filter_chip_on(flt_frm, "not_ap"))

        # SongSelectStatus 判定逻辑
        st_done = SongSelectStatus("SongA", "expert", "ap", "S", 1500000)
        st_no_s = SongSelectStatus("SongB", "expert", "ap", "A", 920000)
        st_no_ap = SongSelectStatus("SongC", "expert", "fc", "S", 1300000)
        self.assertTrue(st_done.satisfies(True, True))
        self.assertFalse(st_no_s.satisfies(True, True))
        self.assertTrue(st_no_s.satisfies(True, False))
        self.assertFalse(st_no_ap.satisfies(True, True))
        self.assertTrue(st_no_ap.satisfies(False, True))
        self.assertIn("缺S", st_no_s.missing_summary(True, True))
        self.assertIn("缺AP", st_no_ap.missing_summary(True, True))

        # 3. 端到端扫描器 + Runner.run_ap_s：跳过已达标曲目、命中缺 AP/S 曲目、遵守单曲上限并干净退出
        def _song_items(title: str, score_str: str, count: int = 3) -> list[OcrItem]:
            return [
                OcrItem(38, 35, 95, 34, "封面"),
                OcrItem(130, 332, 260, 30, title),
                OcrItem(705, 452, 150, 28, score_str),
                OcrItem(60, 605, 65, 26, str(count)),
                OcrItem(650, 645, 55, 22, "EASY"),
                OcrItem(730, 645, 75, 22, "NORMAL"),
                OcrItem(825, 645, 60, 22, "HARD"),
                OcrItem(910, 645, 75, 22, "EXPERT"),
                OcrItem(1110, 622, 95, 36, "决定"),
            ]

        self.assertTrue(song_select_in_list_view(_song_items("TestSong", "01200000")))
        self.assertEqual(song_select_selected_title(_song_items("TestSong", "01200000")), "TestSong")
        self.assertEqual(song_select_count(_song_items("TestSong", "01200000", 27)), 27)

        catalog = [
            ("SongAP_S", _make_song_frame({"easy": "ap", "normal": "ap", "hard": "ap", "expert": "ap"}, "S"), _song_items("SongAP_S", "01500000")),
            ("SongAP_NoS", _make_song_frame({"easy": "ap", "normal": "ap", "hard": "ap", "expert": "ap"}, "A"), _song_items("SongAP_NoS", "00920000")),
            ("SongNoAP_S", _make_song_frame({"easy": "ap", "normal": "ap", "hard": "ap", "expert": "fc"}, "S"), _song_items("SongNoAP_S", "01300000")),
        ]
        unit_items = [OcrItem(80, 24, 180, 28, "编队确认"), OcrItem(1080, 635, 140, 40, "LIVESTART"), OcrItem(440, 640, 80, 30, "AUTO")]

        class _ScanNav(GameNavigator):
            def __init__(self):
                super().__init__(
                    Config(),
                    source=type("_S", (), {"size": (1280, 720), "grab": lambda s: (catalog[0][1], 0.0)})(),
                    touch=type("_T", (), {"tap": lambda *a: None, "down": lambda *a: None, "move": lambda *a: None, "up": lambda *a: None, "flush": lambda *a: None})(),
                    ocr=type("_O", (), {"read_text": lambda s, f, roi: ""})(),
                )
                self.pos = 0
                self.in_unit = False
                self.played_titles: list[str] = []
                self.cleared_filter = False

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, point, what: str = "") -> None:
                if point == BTN_SONG_LIST_NEXT:
                    self.pos = min(len(catalog) - 1, self.pos + 1)
                elif "决定" in what:
                    self.in_unit = True
                elif "返回" in what:
                    self.in_unit = False

            def swipe(self, a, b, duration_s: float = 0.25, steps: int = 12) -> None:
                pass

            def look(self, still_ok: bool = False, blocking_ok: bool = False):
                if self.in_unit:
                    self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                    self._items = unit_items
                    self.last_screen = Screen.UNIT_CONFIRM
                    return Screen.UNIT_CONFIRM, unit_items
                _, frm, its = catalog[self.pos]
                self._frame = frm
                self._items = its
                self.last_screen = Screen.SONG_SELECT
                return Screen.SONG_SELECT, its

            def start_live(self, **kwargs):
                title = catalog[self.pos][0]
                self.played_titles.append(title)
                return (title, kwargs.get("difficulty", "expert"), 25), 0

            def read_result(self, expected_total=None, timeout_s=90.0):
                return ResultCounts(counts={"perfect": 400, "great": 0, "good": 0, "bad": 0, "miss": 0}, score=1600000)

            def leave_result(self, timeout_s: float = 90.0):
                self.in_unit = False
                return Screen.SONG_SELECT

            def clear_song_clear_filter(self) -> None:
                self.cleared_filter = True
                self._ap_s_filter_applied = False

        cfg = Config()
        cfg.game.lb_cost = 0
        cfg.loop.ap_s_target = "both"
        cfg.loop.ap_s_difficulties = "expert"
        cfg.loop.ap_s_max_retries = 1
        cfg.loop.ap_s_use_filter = False

        scan_nav = _ScanNav()
        scan_nav._ap_s_filter_applied = True
        fake_session = type(
            "_Sess",
            (),
            {
                "learned_offset_ms": 0.0,
                "offset_ms": 0.0,
                "play": lambda s, stop=None: type("_Out", (), {"stats": type("_St", (), {"max_late_ms": 1.0, "sent": 400})()})(),
            },
        )()
        with tempfile.TemporaryDirectory() as td:
            store = RecordStore(td)
            runner = Runner(cfg, scan_nav, fake_session, store)
            done_runs = runner.run()
            self.assertEqual(done_runs, 2)
            # SongAP_S 被跳过，SongAP_NoS 和 SongNoAP_S 各补打 1 次后因 max_retries=1 停止
            self.assertEqual(scan_nav.played_titles, ["SongAP_NoS", "SongNoAP_S"])
            self.assertTrue(scan_nav.cleared_filter)
            self.assertIn("共补打 2 局", runner.last_ap_s_summary)
            self.assertEqual(len(store.history(10)), 2)

        # 4. CLI ap-s 与 agent_argv(task="ap_s") 解析测试
        parser = build_parser()
        ns = parser.parse_args(["ap-s", "--target", "ap", "-d", "all", "--retries", "3", "-n", "5", "--lb-cost", "0", "--no-game-filter"])
        self.assertEqual(ns.target, "ap")
        self.assertEqual(ns.difficulty, "all")
        self.assertEqual(ns.retries, 3)
        self.assertEqual(ns.max_plays, 5)
        self.assertEqual(ns.lb_cost, 0)
        self.assertFalse(ns.game_filter)

        task_name, argv = agent_argv(
            {
                "task": "ap_s",
                "attach": {
                    "ap_s_target": "s",
                    "ap_s_difficulty": "hard,expert",
                    "ap_s_retries": "1",
                    "ap_s_lb_cost": "0",
                    "ap_s_use_filter": False,
                },
                "controller": {"type": "win32"},
            }
        )
        self.assertEqual(task_name, "ap_s")
        self.assertIn("ap-s", argv)
        self.assertIn("hard,expert", argv)
        self.assertIn("--no-game-filter", argv)

        # 5. GUI「补 AP/S」面板配置与「打歌清体力 / 目标刷分」完全独立
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cfg_file = td_path / "config.yaml"
            state_file = td_path / "gui_state.json"
            with mock.patch.object(gui_mod, "GUI_STATE_FILE", state_file):
                app = gui_mod.HoloDreamsApp(config_path=cfg_file)
                try:
                    app.withdraw()
                    app.var_solo_lb_cost.set("5")
                    app.var_solo_difficulty.set("HARD")
                    app.var_score_difficulty.set("NORMAL")
                    app.var_score_lb_cost.set("2")

                    app.var_aps_target.set("仅补 AP（完美）")
                    app.var_aps_difficulty.set("全难度 (EASY~EXPERT)")
                    app.var_aps_retries.set("3")
                    app.var_aps_lb_cost.set("0")
                    app.var_aps_max_plays.set("10")
                    app.var_aps_use_filter.set(False)

                    aps_args = app._run_args_for_ap_s()
                    self.assertEqual(
                        aps_args,
                        [
                            "ap-s",
                            "--target",
                            "ap",
                            "-d",
                            "all",
                            "--retries",
                            "3",
                            "-n",
                            "10",
                            "--play-mode",
                            "vision",
                            "--lb-cost",
                            "0",
                            "--no-game-filter",
                        ],
                    )
                    # 修改补 AP/S 配置不应影响清体力与刷分配置
                    self.assertEqual(app.var_solo_lb_cost.get(), "5")
                    self.assertEqual(app.var_solo_difficulty.get(), "HARD")
                    self.assertEqual(app.var_score_difficulty.get(), "NORMAL")
                    self.assertEqual(app.var_score_lb_cost.get(), "2")
                finally:
                    app.destroy()

    def test_multi_profile_manager_cli_and_gui_switching(self) -> None:
        from unittest import mock

        from holodreams_auto import gui as gui_mod
        from holodreams_auto.cli import build_parser
        from holodreams_auto.profiles import DEFAULT_PROFILE_ID, ProfileError, ProfileManager

        # 1. ProfileManager 完整 CRUD、复制、重命名、保护默认方案与文件隔离
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            def_cfg = td_path / "config.yaml"
            def_gui = td_path / "data" / "gui_state.json"
            pm = ProfileManager(default_config_path=def_cfg, default_gui_state_path=def_gui)

            # 初始仅含默认配置
            profs = pm.list_profiles()
            self.assertEqual(len(profs), 1)
            self.assertEqual(profs[0].id, DEFAULT_PROFILE_ID)
            self.assertEqual(pm.active_profile().id, DEFAULT_PROFILE_ID)

            # 写入默认配置内容后复制出新方案
            c0 = Config()
            c0.device.instance = 0
            c0.game.lb_cost = 3
            save_config(c0, def_cfg)
            def_gui.parent.mkdir(parents=True, exist_ok=True)
            def_gui.write_text('{"queue_ap_s": true, "aps_difficulty": "HARD"}', encoding="utf-8")

            p_copy = pm.create_profile("小号 / MuMu#1", copy_from=DEFAULT_PROFILE_ID, activate=True)
            self.assertNotEqual(p_copy.config_path, def_cfg)
            self.assertEqual(load_config(p_copy.config_path).game.lb_cost, 3)
            self.assertIn("HARD", p_copy.gui_state_path.read_text(encoding="utf-8"))
            self.assertEqual(pm.active_profile().id, p_copy.id)

            # 校验重名、空名与禁止删除默认配置
            with self.assertRaises(ProfileError):
                pm.create_profile("小号 / MuMu#1")
            with self.assertRaises(ProfileError):
                pm.create_profile("   ")
            with self.assertRaises(ProfileError):
                pm.delete_profile(DEFAULT_PROFILE_ID)

            # 新建空白方案不继承旧方案参数
            p_blank = pm.create_profile("活动冲榜", copy_from=None, activate=False)
            self.assertIsNone(load_config(p_blank.config_path).game.lb_cost)

            # 重命名自定义方案 & 重命名默认方案显示名
            p_ren = pm.rename_profile(p_copy.id, "小号一号")
            self.assertEqual(p_ren.name, "小号一号")
            self.assertEqual(pm.get_profile("小号一号").id, p_copy.id)
            p_def_ren = pm.rename_profile(DEFAULT_PROFILE_ID, "大号主力")
            self.assertEqual(p_def_ren.config_path, def_cfg)

            # 删除当前激活方案应自动回落到默认配置并清理文件夹
            deleted_dir = p_copy.config_path.parent
            self.assertTrue(deleted_dir.is_dir())
            fallback = pm.delete_profile(p_copy.id)
            self.assertEqual(fallback.id, DEFAULT_PROFILE_ID)
            self.assertFalse(deleted_dir.exists())

        # 2. CLI -p/--profile 与 profiles 子命令解析
        parser = build_parser()
        ns1 = parser.parse_args(["-p", "小号一号", "ap-s", "--target", "ap"])
        self.assertEqual(ns1.profile, "小号一号")
        self.assertEqual(ns1.command, "ap-s")
        ns2 = parser.parse_args(["profiles", "new", "活动冲榜", "--copy-from", "默认配置", "--use"])
        self.assertEqual(ns2.command, "profiles")
        self.assertEqual(ns2.profile_action, "new")
        self.assertEqual(ns2.name, "活动冲榜")
        self.assertEqual(ns2.copy_from, "默认配置")
        self.assertTrue(ns2.use)

        # 3. GUI 多配置切换、参数完全隔离与重启记忆当前方案
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cfg_file = td_path / "config.yaml"
            state_file = td_path / "data" / "gui_state.json"
            with mock.patch.object(gui_mod, "GUI_STATE_FILE", state_file):
                app = gui_mod.HoloDreamsApp(config_path=cfg_file)
                try:
                    app.withdraw()
                    # 在默认配置设置一组独特参数
                    app.var_backend_label.set("MuMu 模拟器 (12/15)")
                    app.var_instance.set("0")
                    app.var_note_speed.set("8.5")
                    app.var_solo_lb_cost.set("3")
                    app.var_aps_difficulty.set("EXPERT")
                    app.var_q_ap_s.set(False)
                    app.var_score_lb_cost.set("0")
                    app.save_from_widgets(notify_user=False)
                    self.assertAlmostEqual(app.cfg.game.note_speed, 8.5)

                    # 复制当前配置创建「小号 #1」并修改为完全不同的一组参数
                    p_alt = app.create_profile("小号 #1", copy_current=True, switch_to=True)
                    self.assertEqual(app.active_profile.id, p_alt.id)
                    self.assertEqual(app.var_solo_lb_cost.get(), "3")  # 已继承源配置
                    self.assertEqual(app.var_note_speed.get(), "8.5")
                    app.var_backend_label.set("Steam PC 桌面版")
                    app.var_instance.set("2")
                    app.var_note_speed.set("10")
                    app.var_solo_lb_cost.set("5")
                    app.var_aps_difficulty.set("HARD")
                    app.var_q_ap_s.set(True)
                    app.var_score_lb_cost.set("2")
                    app.save_from_widgets(notify_user=False)
                    self.assertAlmostEqual(app.cfg.game.note_speed, 10.0)

                    # 新建空白配置应为干净默认值（含最新视觉默认 lead_ms=22.0 / lookahead_top=0.24）
                    p_blank = app.create_profile("纯净测试", copy_current=False, switch_to=True)
                    self.assertEqual(app.active_profile.id, p_blank.id)
                    self.assertEqual(app.var_aps_difficulty.get(), "EXPERT")
                    self.assertFalse(app.var_q_ap_s.get())
                    self.assertEqual(app.var_vision_lead.get(), "22")
                    self.assertAlmostEqual(app.cfg.play.vision.lead_ms, 22.0)
                    self.assertAlmostEqual(app.cfg.play.vision.lookahead_top, 0.24)

                    # 切回默认配置：全部参数原封不动还原
                    app.switch_profile(DEFAULT_PROFILE_ID)
                    self.assertEqual(app.config_path, cfg_file)
                    self.assertEqual(app.var_backend_label.get(), "MuMu 模拟器 (12/15)")
                    self.assertEqual(app.var_instance.get(), "0")
                    self.assertEqual(app.var_note_speed.get(), "8.5")
                    self.assertEqual(app.var_solo_lb_cost.get(), "3")
                    self.assertEqual(app.var_aps_difficulty.get(), "EXPERT")
                    self.assertFalse(app.var_q_ap_s.get())
                    self.assertEqual(app.var_score_lb_cost.get(), "0")

                    # 切回「小号 #1」：所有 Steam PC / HARD / 5体力 / 10流速 等参数完整恢复
                    app.switch_profile("小号 #1")
                    self.assertEqual(app.config_path, p_alt.config_path)
                    self.assertEqual(app.var_backend_label.get(), "Steam PC 桌面版")
                    self.assertEqual(app.var_instance.get(), "2")
                    self.assertEqual(app.var_note_speed.get(), "10")
                    self.assertEqual(app.var_solo_lb_cost.get(), "5")
                    self.assertEqual(app.var_aps_difficulty.get(), "HARD")
                    self.assertTrue(app.var_q_ap_s.get())
                    self.assertEqual(app.var_score_lb_cost.get(), "2")

                    # 重命名并在删除激活方案时验证自动回退
                    app.rename_profile(p_alt.id, "小号 PC")
                    self.assertEqual(app.active_profile.name, "小号 PC")
                    self.assertEqual(app.var_profile_name.get(), "小号 PC")
                finally:
                    app.destroy()

                # 重新启动 GUI：自动记住并加载上次激活的「小号 PC」
                app2 = gui_mod.HoloDreamsApp(config_path=cfg_file)
                try:
                    app2.withdraw()
                    self.assertEqual(app2.active_profile.name, "小号 PC")
                    self.assertEqual(app2.var_backend_label.get(), "Steam PC 桌面版")
                    self.assertEqual(app2.var_solo_lb_cost.get(), "5")
                    self.assertEqual(app2.var_aps_difficulty.get(), "HARD")
                    self.assertTrue(app2.var_q_ap_s.get())

                    # 删除当前激活方案应自动切回默认配置并刷新控件
                    app2.delete_profile("小号 PC")
                    self.assertEqual(app2.active_profile.id, DEFAULT_PROFILE_ID)
                    self.assertEqual(app2.var_backend_label.get(), "MuMu 模拟器 (12/15)")
                    self.assertEqual(app2.var_solo_lb_cost.get(), "3")
                    self.assertFalse(app2.var_q_ap_s.get())
                finally:
                    app2.destroy()

    def test_pc_win32_elevation_guard_and_window_filtering(self) -> None:
        import os
        from unittest import mock

        from holodreams_auto.device import pc_win32

        # 1. 排除本助手自身、浏览器与资源管理器窗口，只保留真正游戏窗口
        self.assertFalse(pc_win32._is_candidate_game_window("HoloDreams-Auto v0.1.0 [默认配置] — hololive Dreams 全自动助手", "TkTopLevel", 99999, None))
        self.assertFalse(pc_win32._is_candidate_game_window("hololive Dreams - Google Chrome", "Chrome_WidgetWin_1", 99999, None))
        self.assertFalse(pc_win32._is_candidate_game_window("hololive Dreams", "UnityWndClass", os.getpid(), None))
        self.assertTrue(pc_win32._is_candidate_game_window("hololive Dreams", "UnityWndClass", 99999, None))

        # 2. UIPI 权限不匹配检测：游戏以管理员运行而本助手非管理员时必须立即报错提示
        with (
            mock.patch.object(pc_win32, "get_window_pid", return_value=31784),
            mock.patch.object(pc_win32, "_is_pid_elevated", return_value=True),
            mock.patch.object(pc_win32, "is_self_elevated", return_value=False),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                pc_win32.check_window_elevation(0x61260)
            self.assertIn("管理员权限", str(ctx.exception))
            self.assertIn("UIPI", str(ctx.exception))

        # 同为管理员或均为普通权限时正常放行
        with (
            mock.patch.object(pc_win32, "get_window_pid", return_value=31784),
            mock.patch.object(pc_win32, "_is_pid_elevated", return_value=True),
            mock.patch.object(pc_win32, "is_self_elevated", return_value=True),
        ):
            pc_win32.check_window_elevation(0x61260)
        with (
            mock.patch.object(pc_win32, "get_window_pid", return_value=31784),
            mock.patch.object(pc_win32, "_is_pid_elevated", return_value=False),
            mock.patch.object(pc_win32, "is_self_elevated", return_value=False),
        ):
            pc_win32.check_window_elevation(0x61260)

    def test_pc_input_mode_sendinput_only_and_foreground_touch(self) -> None:
        import ctypes
        import types
        from unittest import mock

        from holodreams_auto import gui as gui_mod
        from holodreams_auto.config import Config, DeviceConfig, PC_INPUT_MODES, sync_config_aliases
        from holodreams_auto.device import pc_win32

        # 1. 配置默认与允许列表仅保留前台键鼠模拟 (sendinput)，旧 post 配置自动迁移
        self.assertEqual(PC_INPUT_MODES, ("sendinput",))
        self.assertEqual(DeviceConfig().pc_input_mode, "sendinput")
        for legacy in ("post", "post_message", "touch", "", "POST"):
            cfg = Config()
            cfg.device.pc_input_mode = legacy
            sync_config_aliases(cfg)
            self.assertEqual(cfg.device.pc_input_mode, "sendinput")

        # 2. GUI 选项已移除后台 post 模式
        self.assertEqual(set(gui_mod.PC_INPUT_LABELS.values()), {"sendinput"})
        self.assertNotIn("post", gui_mod.PC_INPUT_TO_LABEL)

        # 3. Win32Touch 固定使用前台置前 + 真实鼠标点击与硬件扫描码键盘多押
        fake_src = mock.MagicMock()
        fake_src._ensure_hwnd.return_value = 0x61260
        fake_src.client_rect_screen.return_value = (100, 200, 1280, 720)
        cfg = DeviceConfig(backend="pc", pc_input_mode="post", pc_lane_keys="S,D,F,J,K,L")
        touch = pc_win32.Win32Touch(cfg, fake_src)
        self.assertEqual(touch.mode, "sendinput")

        fake_user32 = mock.MagicMock()
        fake_user32.GetSystemMetrics.side_effect = lambda idx: {
            pc_win32.SM_XVIRTUALSCREEN: 0,
            pc_win32.SM_YVIRTUALSCREEN: 0,
            pc_win32.SM_CXVIRTUALSCREEN: 2560,
            pc_win32.SM_CYVIRTUALSCREEN: 1440,
        }.get(idx, 1920)
        with (
            mock.patch.object(pc_win32, "_bring_window_to_front") as m_front,
            mock.patch.object(pc_win32, "_send_vk") as m_vk,
            mock.patch.object(pc_win32.time, "sleep"),
            mock.patch.object(ctypes, "windll", types.SimpleNamespace(user32=fake_user32)),
        ):
            touch.tap(300, 400, hold_s=0.01)
            m_front.assert_called_with(0x61260)
            fake_user32.SetCursorPos.assert_any_call(400, 600)
            # tap 流程发送移动 + 左键按下 + 移动 + 左键抬起 4 次 SendInput
            self.assertGreaterEqual(fake_user32.SendInput.call_count, 4)
            fake_user32.PostMessageW.assert_not_called()

            # 音游 6 轨 finger 0 -> 'S'
            touch.down(0, 150, 600)
            touch.up(0)
            m_vk.assert_any_call(ord("S"), is_up=False)
            m_vk.assert_any_call(ord("S"), is_up=True)

        # 4. restart_pc_app 会轮询等待新窗口出现后再返回
        hwnd_seq = iter([0, 0, 0, 0x99999])
        with (
            mock.patch.object(pc_win32, "find_game_hwnd", side_effect=lambda _c: next(hwnd_seq)),
            mock.patch.object(pc_win32, "start_pc_app") as m_start,
            mock.patch.object(pc_win32.time, "sleep"),
        ):
            pc_win32.restart_pc_app(cfg)
            m_start.assert_called_once_with(cfg)

    def test_pc_win32_dxgi_capture_fallback_recovery_and_cleanup(self) -> None:
        from unittest import mock

        from holodreams_auto.config import Config, DeviceConfig, sync_config_aliases
        from holodreams_auto.device import pc_win32

        # 1. pc_capture_backend 配置归一化与默认值校验
        cfg = Config()
        self.assertEqual(cfg.device.pc_capture_backend, "auto")
        cfg.device.pc_capture_backend = "DXGI"
        sync_config_aliases(cfg)
        self.assertEqual(cfg.device.pc_capture_backend, "dxgi")
        cfg.device.pc_capture_backend = "invalid_backend"
        sync_config_aliases(cfg)
        self.assertEqual(cfg.device.pc_capture_backend, "auto")

        # 2. _bgra_to_bgr 与 NumPy 切片完全一致
        bgra = np.arange(4 * 6 * 4, dtype=np.uint8).reshape(4, 6, 4)
        self.assertTrue(np.array_equal(pc_win32._bgra_to_bgr(bgra), np.ascontiguousarray(bgra[:, :, :3])))

        # 3. DXGI 正常抓帧（新帧 / 缓存帧）、完整视口、跨屏回退 GDI、ACCESS_LOST 重建、切屏重建、失焦清缓存与资源释放
        created_dupls: list[Any] = []

        class _FakeDupl:
            def __init__(self, hmon: int) -> None:
                self.monitor_handle = hmon
                self.device_name = f"\\\\.\\DISPLAY_{hmon}"
                self.output_rect = (0, 0, 1920, 1080)
                self.closed = False
                self.invalidated = 0
                self.calls: list[tuple[int, int, int, int, int]] = []
                self.next_result: tuple[np.ndarray | None, bool, bool] = (
                    np.full((40, 1280, 3), 42, dtype=np.uint8),
                    True,
                    False,
                )
                created_dupls.append(self)

            def grab_screen_rect(
                self, sx: int, sy: int, w: int, h: int, *, timeout_ms: int = 16
            ) -> tuple[np.ndarray | None, bool, bool]:
                self.calls.append((sx, sy, w, h, timeout_ms))
                return self.next_result

            def invalidate_cache(self) -> None:
                self.invalidated += 1

            def close(self) -> None:
                self.closed = True

        src = pc_win32.Win32FrameSource(DeviceConfig(backend="pc", pc_capture_backend="auto"))
        src.hwnd = 0x1234
        src.size = (1280, 720)
        src.raw_client_size = (1280, 720)
        src.viewport_offset = (0, 0)

        gdi_strip = np.full((40, 1280, 3), 99, dtype=np.uint8)
        pw_full = np.full((720, 1280, 3), 77, dtype=np.uint8)
        cur_mon = [0x10001]

        class _FakeU32:
            def MonitorFromWindow(self, _hwnd: int, _flags: int) -> int:
                return cur_mon[0]

        with (
            mock.patch.object(pc_win32.os, "name", "nt"),
            mock.patch.object(pc_win32.ctypes, "windll", create=True, user32=_FakeU32()),
            mock.patch.object(pc_win32, "_DxgiOutputDuplicator", side_effect=_FakeDupl),
            mock.patch.object(src, "_refresh_fast_origin", return_value=(100, 50)),
            mock.patch.object(src, "_blt_desktop_rect", return_value=gdi_strip) as m_blt,
            mock.patch.object(src, "capture", return_value=pw_full) as m_cap,
        ):
            # 3a. DXGI 新帧命中
            img, _ = src.grab_region(200, 240)
            self.assertEqual(src._last_grab_mode, "dxgi_region")
            self.assertEqual(img.shape, (40, 1280, 3))
            self.assertEqual(int(img[0, 0, 0]), 42)
            self.assertEqual(len(created_dupls), 1)
            self.assertEqual(created_dupls[0].calls[-1][:4], (100, 250, 1280, 40))
            m_blt.assert_not_called()

            # 3b. DXGI 超时返回缓存帧（标记 dxgi_region_cached）
            created_dupls[0].next_result = (np.full((40, 1280, 3), 43, dtype=np.uint8), False, False)
            img_c, _ = src.grab_region(200, 240)
            self.assertEqual(src._last_grab_mode, "dxgi_region_cached")
            self.assertEqual(int(img_c[0, 0, 0]), 43)

            # 3c. grab_rect 始终走独立无缓存 GDI，不与主线程 DXGI 争抢帧或锁
            prev_dxgi_calls = len(created_dupls[0].calls)
            patch_img, _ = src.grab_rect(1180, 10, 80, 80)
            self.assertEqual(len(created_dupls[0].calls), prev_dxgi_calls)
            m_blt.assert_called_once_with(1280, 60, 80, 80, use_cache=False)
            self.assertIs(patch_img, gdi_strip)
            m_blt.reset_mock()

            # 3d. 窗口跨屏超出单输出范围时，grab_screen_rect 返回 (None, False, False) -> 优雅回退 GDI 且不销毁 DXGI
            created_dupls[0].next_result = (None, False, False)
            img_gdi, _ = src.grab_region(200, 240)
            self.assertEqual(src._last_grab_mode, "desktop_blt_region")
            self.assertIs(img_gdi, gdi_strip)
            self.assertFalse(created_dupls[0].closed)

            # 3e. 窗口拖动至另一显示器 -> 自动释放旧 duplicator、清空坐标缓存并为新显示器重建
            src._cached_origin_t = 123.45
            cur_mon[0] = 0x10003
            img_m2, _ = src.grab_region(200, 240)
            self.assertEqual(len(created_dupls), 2)
            self.assertTrue(created_dupls[0].closed)
            self.assertFalse(created_dupls[1].closed)
            self.assertEqual(src._cached_origin_t, 0.0)
            self.assertEqual(src._last_grab_mode, "dxgi_region")
            self.assertEqual(int(img_m2[0, 0, 0]), 42)

            # 3f. ACCESS_LOST -> 立即释放当前 duplicator、设置退避并无缝回退 GDI
            created_dupls[1].next_result = (None, False, True)
            img_lost, _ = src.grab_region(200, 240)
            self.assertTrue(created_dupls[1].closed)
            self.assertIsNone(src._dxgi)
            self.assertGreater(src._dxgi_retry_after, 0.0)
            self.assertEqual(src._last_grab_mode, "desktop_blt_region")
            self.assertIs(img_lost, gdi_strip)

            # 退避期内直接走 GDI，不频繁重建 DXGI
            src.grab_region(200, 240)
            self.assertEqual(len(created_dupls), 2)

            # 退避期过后自动恢复 DXGI，且 grab_foreground 同样走 DXGI
            src._dxgi_retry_after = 0.0
            full_arr = np.full((720, 1280, 3), 55, dtype=np.uint8)
            img_fg, _ = src.grab_foreground()
            self.assertEqual(len(created_dupls), 3)
            self.assertEqual(src._last_grab_mode, "dxgi_full")
            created_dupls[2].next_result = (full_arr, True, False)
            img_fg2, _ = src.grab_foreground()
            self.assertIs(img_fg2, full_arr)
            self.assertEqual(src._last_grab_mode, "dxgi_full")

            # 3g. 失焦时清空 DXGI 缓存并回退 PrintWindow
            with mock.patch.object(src, "_refresh_fast_origin", return_value=None):
                img_pw, _ = src.grab_region(200, 240)
                self.assertEqual(created_dupls[2].invalidated, 1)
                self.assertEqual(src._last_grab_mode, "printwindow_fallback")
                self.assertEqual(img_pw.shape, (40, 1280, 3))
                m_cap.assert_called_once()

            # 3h. close() 安全释放 DXGI 与 GDI 缓存，且支持重复调用
            with mock.patch.object(src, "_release_strip_cache") as m_rel_gdi:
                src.close()
                src.close()
                self.assertTrue(created_dupls[2].closed)
                self.assertIsNone(src._dxgi)
                self.assertEqual(src.hwnd, 0)
                self.assertEqual(m_rel_gdi.call_count, 2)

        # 4. DXGI 初始化异常（如 RDP/无支持显卡）与 pc_capture_backend="gdi" 均静默回退 GDI 不崩溃
        src_err = pc_win32.Win32FrameSource(DeviceConfig(backend="pc", pc_capture_backend="auto"))
        src_err.hwnd = 0x5678
        src_err.size = (1280, 720)
        with (
            mock.patch.object(pc_win32.os, "name", "nt"),
            mock.patch.object(pc_win32.ctypes, "windll", create=True, user32=_FakeU32()),
            mock.patch.object(pc_win32, "_DxgiOutputDuplicator", side_effect=RuntimeError("DuplicateOutput 0x887a0004")),
            mock.patch.object(src_err, "_refresh_fast_origin", return_value=(0, 0)),
            mock.patch.object(src_err, "_blt_desktop_rect", return_value=gdi_strip),
        ):
            out_img, _ = src_err.grab_region(100, 140)
            self.assertIs(out_img, gdi_strip)
            self.assertEqual(src_err._last_grab_mode, "desktop_blt_region")
            self.assertEqual(src_err._dxgi_fail_count, 1)
            self.assertGreater(src_err._dxgi_retry_after, 0.0)
            src_err.close()

        src_gdi = pc_win32.Win32FrameSource(DeviceConfig(backend="pc", pc_capture_backend="gdi"))
        src_gdi.hwnd = 0x5678
        src_gdi.size = (1280, 720)
        with (
            mock.patch.object(pc_win32, "_DxgiOutputDuplicator") as m_dxgi_cls,
            mock.patch.object(src_gdi, "_refresh_fast_origin", return_value=(0, 0)),
            mock.patch.object(src_gdi, "_blt_desktop_rect", return_value=gdi_strip),
        ):
            out_img2, _ = src_gdi.grab_region(100, 140)
            self.assertIs(out_img2, gdi_strip)
            self.assertEqual(src_gdi._last_grab_mode, "desktop_blt_region")
            m_dxgi_cls.assert_not_called()
            src_gdi.close()

        # 5. 显示器刷新率诊断接口只读且永不抛异常
        disp = pc_win32.query_display_refresh_info(0)
        self.assertIn("dwm_compose_hz", disp)
        self.assertIn("primary_hz", disp)
        self.assertIn("monitor_hz", disp)

    def test_english_home_hud_daily_and_global_stop_hotkey(self) -> None:
        import threading
        import time

        from holodreams_auto import gui as gui_mod
        from holodreams_auto.config import Config, DeviceConfig, sync_config_aliases
        from holodreams_auto.hotkey import GlobalHotkeyWatcher, hotkey_vk, normalize_stop_hotkey
        from holodreams_auto.nav.daily import DailyMixin
        from holodreams_auto.nav.lang import localize
        from holodreams_auto.nav.screens import Screen, classify

        # 1. Steam PC 英文版主界面顶部 HUD (Event / Game / Live / Mission / Achieve / Gacha) 正确归一化并识别为 Screen.HOME
        en_hud = [
            OcrItem(730, 65, 50, 22, localize("Event")),
            OcrItem(800, 65, 50, 22, localize("Game")),
            OcrItem(880, 65, 45, 22, localize("Live")),
            OcrItem(945, 65, 60, 22, localize("Mission")),
            OcrItem(1018, 65, 60, 22, localize("Achieve")),
            OcrItem(1095, 65, 55, 22, localize("Gacha")),
        ]
        self.assertEqual([i.text for i in en_hud], ["活动", "游戏", "演出", "任务", "成就", "扭蛋"])
        self.assertEqual(classify(en_hud), Screen.HOME)

        # 即使左上角 TITLE_ROI 同时出现 Park（归一化为「乐园」），有右上角主界面 HUD 时也必须判为 HOME 而非 PARK
        self.assertEqual(classify([OcrItem(120, 25, 60, 24, localize("Park")), *en_hud]), Screen.HOME)

        # 确认大小写敏感词不被误映射：选曲难度 NORMAL 与活动任务 ALL 保持原样
        self.assertEqual(localize("NORMAL"), "NORMAL")
        self.assertEqual(localize("ALL"), "ALL")
        self.assertEqual(localize("LIVE"), "演出首页")
        self.assertEqual(localize("Live"), "演出")
        self.assertEqual(localize("Achievs"), "成就")
        self.assertEqual(localize("Scratch Card"), "刮奖券")
        self.assertEqual(localize("Tap to Scratch"), "点击刮开")
        self.assertEqual(localize("Collect All"), "一键领取")
        self.assertEqual(localize("Batch Assign"), "统一设置")
        self.assertEqual(localize("✓ Configure All Settings"), "统一设置")
        self.assertEqual(localize("Recommendation"), "推荐设置")
        self.assertEqual(localize("✓ Confirm"), "确定")
        self.assertEqual(localize("✓ Claim"), "领取")
        self.assertEqual(localize("Connection Error"), "发生网络连接错误")
        self.assertEqual(localize("Date Changed"), "日期已变更")
        self.assertEqual(localize("確定"), "确定")
        self.assertEqual(localize("일괄 설정"), "统一设置")
        self.assertIsNotNone(
            DailyMixin._holowork_claim_btn(
                [
                    OcrItem(107, 53, 120, 30, "holowork"),
                    OcrItem(843, 149, 90, 24, localize("Rewards")),
                    OcrItem(1066, 629, 88, 26, localize("✓ Claim")),
                ]
            )
        )
        self.assertTrue(DailyMixin._is_event_top([OcrItem(110, 25, 80, 30, localize("Event"))]))
        # 确认 _RECT / _POINT 复用 wintypes 且 64 位 GDI 句柄 (>2^31) 传给 GetDIBits/BitBlt 不会报 OverflowError
        import ctypes
        import ctypes.wintypes as wt
        import os
        from holodreams_auto.device import pc_win32 as _pcw
        self.assertIs(_pcw._RECT, wt.RECT)
        self.assertIs(_pcw._POINT, wt.POINT)
        if os.name == "nt":
            big_h = 0xFFFFFFFF8A012345
            bmi = _pcw._BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(_pcw._BITMAPINFOHEADER)
            self.assertEqual(ctypes.windll.gdi32.GetDIBits(big_h, big_h, 0, 1, None, ctypes.byref(bmi), 0), 0)
            self.assertEqual(ctypes.windll.gdi32.BitBlt(big_h, 0, 0, 1, 1, big_h, 0, 0, _pcw.SRCCOPY), 0)

        # 2. 英文乐园通知抽屉识别
        notice_items = [
            OcrItem(60, 30, 80, 24, localize("Notice")),
            OcrItem(80, 150, 200, 28, "Holowork Complete"),
            OcrItem(80, 220, 200, 28, "Haachama Roulette"),
            OcrItem(80, 290, 200, 28, "Claim Gift at holo Home"),
        ]
        self.assertTrue(DailyMixin._is_notify_open(notice_items))
        self.assertEqual(DailyMixin._next_park_notice(notice_items, set())[0], "holowork")
        self.assertEqual(DailyMixin._next_park_notice(notice_items, {"HoloworkComplete"})[0], "roulette")
        self.assertEqual(DailyMixin._next_park_notice(notice_items, {"HoloworkComplete", "HaachamaRoulette"})[0], "gift")

        # 3. 全局停止快捷键支持用户自定义任意单键/组合键、防抖与录制暂停
        from holodreams_auto.hotkey import hotkey_vks, parse_hotkey, tk_event_to_hotkey
        from holodreams_auto.device import pc_win32
        from holodreams_auto.nav.navigator import GameNavigator
        import ctypes
        import tempfile
        import types
        from unittest import mock

        self.assertEqual(DeviceConfig().stop_hotkey, "F9")
        self.assertEqual(normalize_stop_hotkey("f8"), "F8")
        self.assertEqual(normalize_stop_hotkey("ctrl+shift+q"), "Ctrl+Shift+Q")
        self.assertEqual(normalize_stop_hotkey("alt+f1"), "Alt+F1")
        self.assertEqual(normalize_stop_hotkey("ctrl+num+"), "Ctrl+Num+")
        self.assertEqual(normalize_stop_hotkey("关闭"), "none")
        self.assertEqual(normalize_stop_hotkey("bad_key"), "F9")
        self.assertIsNone(parse_hotkey("Ctrl"))  # 不能只配修饰键
        self.assertEqual(hotkey_vk("F9"), 0x78)
        self.assertEqual(hotkey_vks("Ctrl+Shift+Q"), (0x11, 0x10, ord("Q")))
        self.assertIsNone(hotkey_vk("none"))
        self.assertIsNone(tk_event_to_hotkey(types.SimpleNamespace(keysym="Control_L", state=0x0004, keycode=0x11)))
        self.assertEqual(
            tk_event_to_hotkey(types.SimpleNamespace(keysym="??", state=0x0004 | 0x0001, keycode=ord("Q"))),
            "Ctrl+Shift+Q",
        )
        self.assertEqual(
            tk_event_to_hotkey(types.SimpleNamespace(keysym="F8", state=0, keycode=0x77)),
            "F8",
        )
        cfg = Config()
        cfg.device.stop_hotkey = "ctrl+shift+x"
        sync_config_aliases(cfg)
        self.assertEqual(cfg.device.stop_hotkey, "Ctrl+Shift+X")

        fired = threading.Event()
        fire_count = [0]
        down_vks: set[int] = set()

        def _on_fire() -> None:
            fire_count[0] += 1
            fired.set()

        watcher = GlobalHotkeyWatcher(
            "Ctrl+Shift+Q",
            _on_fire,
            poll_interval=0.01,
            debounce_s=0.05,
            key_state_fn=lambda vk: vk in down_vks,
        )
        watcher.start()
        try:
            # 仅按 Ctrl+Q 不触发组合键
            down_vks.update({0x11, ord("Q")})
            time.sleep(0.04)
            self.assertEqual(fire_count[0], 0)
            # 补按 Shift 触发一次
            down_vks.add(0x10)
            self.assertTrue(fired.wait(0.5))
            self.assertEqual(fire_count[0], 1)
            # 持续按住不重复触发
            time.sleep(0.08)
            self.assertEqual(fire_count[0], 1)
            # 录制期间暂停不触发
            down_vks.clear()
            time.sleep(0.05)
            watcher.set_paused(True)
            fired.clear()
            down_vks.update({0x11, 0x10, ord("Q")})
            time.sleep(0.06)
            self.assertEqual(fire_count[0], 1)
            # 恢复后重新按下触发第二次
            down_vks.clear()
            watcher.set_paused(False)
            time.sleep(0.05)
            down_vks.update({0x11, 0x10, ord("Q")})
            self.assertTrue(fired.wait(0.5))
            self.assertEqual(fire_count[0], 2)
        finally:
            watcher.stop()

        # 4. Steam PC 3D 乐园点击自动按住 Left Alt 解锁鼠标并在点击后释放，以及 WASD 走动
        fake_src = mock.MagicMock()
        fake_src._ensure_hwnd.return_value = 0x2A160A
        fake_src.client_rect_screen.return_value = (100, 200, 1447, 814)
        pc_cfg = DeviceConfig(backend="pc", pc_lane_keys="S,D,F,J,K,L")
        touch = pc_win32.Win32Touch(pc_cfg, fake_src)
        events: list[tuple] = []
        with (
            mock.patch.object(pc_win32, "_bring_window_to_front"),
            mock.patch.object(pc_win32, "_is_cursor_hidden_or_locked", return_value=False),
            mock.patch.object(pc_win32, "_send_vk", side_effect=lambda vk, is_up=False: events.append(("vk", vk, is_up))),
            mock.patch.object(pc_win32, "_send_mouse_move", side_effect=lambda x, y, **kw: events.append(("move", x, y))),
            mock.patch.object(pc_win32, "_send_mouse_button", side_effect=lambda down: events.append(("btn", down))),
            mock.patch.object(pc_win32.time, "sleep"),
        ):
            touch.set_hold_alt(True)
            touch.tap(300, 57, hold_s=0.01)
            self.assertEqual(events[0], ("vk", pc_win32.VK_LMENU, False))
            self.assertEqual(events[-1], ("vk", pc_win32.VK_LMENU, True))
            self.assertIn(("btn", True), events)
            self.assertIn(("btn", False), events)
            self.assertFalse(touch._alt_held)

            # 非 3D 乐园且鼠标可见时不按 Alt；鼠标被游戏隐藏/锁定时自动按住 Alt
            events.clear()
            touch.set_hold_alt(False)
            touch.tap(300, 57, hold_s=0.01)
            self.assertFalse(any(e[0] == "vk" for e in events))

        with (
            mock.patch.object(pc_win32, "_bring_window_to_front"),
            mock.patch.object(pc_win32, "_is_cursor_hidden_or_locked", return_value=True),
            mock.patch.object(pc_win32, "_send_vk", side_effect=lambda vk, is_up=False: events.append(("vk", vk, is_up))),
            mock.patch.object(pc_win32, "_send_mouse_move"),
            mock.patch.object(pc_win32, "_send_mouse_button"),
            mock.patch.object(pc_win32.time, "sleep"),
        ):
            events.clear()
            touch.set_hold_alt(False)
            touch.tap(300, 57, hold_s=0.01)
            self.assertEqual(events, [("vk", pc_win32.VK_LMENU, False), ("vk", pc_win32.VK_LMENU, True)])

            # PC 3D 乐园 WASD 移动
            events.clear()
            touch.hold_keys([ord("W")], hold_s=0.01)
            self.assertEqual(events, [("vk", ord("W"), False), ("vk", ord("W"), True)])

        # GameNavigator 在 HOME 或右下角出现 Alt 提示时通知 touch 按住 Left Alt
        nav = GameNavigator(Config(), fake_src, touch, ocr=mock.MagicMock())
        nav.last_screen = Screen.HOME
        nav._items = en_hud
        self.assertTrue(nav._needs_pc_alt_cursor())
        nav._items = [*en_hud, OcrItem(60, 30, 80, 24, "通知")]
        self.assertFalse(nav._needs_pc_alt_cursor())
        nav.last_screen = Screen.UNKNOWN
        nav._items = [OcrItem(1167, 675, 40, 24, "Alt")]
        self.assertTrue(nav._needs_pc_alt_cursor())
        nav.last_screen = Screen.SONG_SELECT
        nav._items = []
        self.assertFalse(nav._needs_pc_alt_cursor())

        # 5. GUI 自定义快捷键交互录制与持久化
        with tempfile.TemporaryDirectory() as td:
            cfg_file = Path(td) / "config.yaml"
            with (
                mock.patch.object(gui_mod, "ROOT", Path(td)),
                mock.patch.object(gui_mod, "GUI_STATE_FILE", Path(td) / "data" / "gui_state.json"),
            ):
                app = gui_mod.HoloDreamsApp(config_path=str(cfg_file))
                try:
                    app._toggle_hotkey_recording()
                    self.assertTrue(app._recording_hotkey)
                    # 按 Esc 取消录制不改变当前快捷键
                    app._on_hotkey_record_keypress(types.SimpleNamespace(keysym="Escape", state=0, keycode=0x1B))
                    self.assertFalse(app._recording_hotkey)
                    self.assertEqual(app.cfg.device.stop_hotkey, "F9")
                    # 录制自定义组合键 Ctrl+Shift+Q
                    app._toggle_hotkey_recording()
                    app._on_hotkey_record_keypress(
                        types.SimpleNamespace(keysym="??", state=0x0004 | 0x0001, keycode=ord("Q"))
                    )
                    self.assertFalse(app._recording_hotkey)
                    self.assertEqual(app.cfg.device.stop_hotkey, "Ctrl+Shift+Q")
                    self.assertEqual(app._hotkey_watcher.hotkey, "Ctrl+Shift+Q")
                    self.assertIn("Ctrl+Shift+Q", app.btn_hotkey_record.cget("text"))
                finally:
                    app.destroy()

    def test_multi_pickup_switch_and_specified_song_selection(self) -> None:
        """测试共同演出 Pickup 开关、带空格/标点曲名模糊匹配、翻页检索、编队确认页返回换歌及歌单轮询。"""
        import types
        from unittest import mock
        from holodreams_auto import gui as gui_mod
        from holodreams_auto.cli import build_parser
        from holodreams_auto.config import Config, parse_song_list, save_config
        from holodreams_auto.nav.lang import localize
        from holodreams_auto.nav.navigator import BTN_BACK, GameNavigator
        from holodreams_auto.nav.screens import (
            Screen,
            classify,
            multi_remaining_seconds,
            song_select_visible_rows,
            song_title_matches,
        )
        from holodreams_auto.records import RecordStore
        from holodreams_auto.result_reader import OcrItem, ResultCounts
        from holodreams_auto.runner import NavigationError, Runner

        # 1. 歌单拆分与曲名匹配（含空格、标点、大小写、书名号及同行分段 OCR）
        self.assertEqual(
            parse_song_list("《HOT DUCK!》，Say! Fanfare!; Virtualove\nBIBBIDIBA"),
            ["HOT DUCK!", "Say! Fanfare!", "Virtualove", "BIBBIDIBA"],
        )
        self.assertTrue(song_title_matches("HOT DUCK!", "HOT DUCK!"))
        self.assertTrue(song_title_matches("HOT DUCK!", "hot duck"))
        self.assertTrue(song_title_matches("Say!Fanfare!", "Say! Fanfare!"))
        self.assertTrue(song_title_matches("WeareGAMERS!!!!", "We are GAMERS"))
        self.assertFalse(song_title_matches("Pickup", "pick"))
        self.assertFalse(song_title_matches("0000", "00"))
        self.assertFalse(song_title_matches("28", "280"))

        # 英文界面 C Cover / ✓ Confirm 识别
        self.assertEqual(localize("C Cover"), "封面")
        self.assertEqual(localize("↻ List"), "列表")
        en_multi_song = [
            OcrItem(897, 625, 95, 27, localize("✓ Pickup")),
            OcrItem(1123, 626, 65, 25, localize("✓ Confirm")),
        ]
        self.assertIs(classify(en_multi_song), Screen.MULTI_SONG_SELECT)

        # 英文界面 Live Together (MULTI_TOP / MULTI_MATCHING / MULTI_DIFFICULTY / LB_SETTING / MULTI_CONTINUE)
        en_live_together = [
            OcrItem(100, 56, 208, 36, localize("Live Together")),
            OcrItem(976, 110, 81, 20, localize("Includes")),
            OcrItem(979, 130, 101, 17, localize("Auto Mode")),
            OcrItem(939, 270, 155, 33, localize("GRADE")),
            OcrItem(951, 370, 128, 22, localize("Similar-Score")),
            OcrItem(814, 460, 144, 26, localize("PRIVATE")),
            OcrItem(686, 515, 158, 24, localize("CreateRoom")),
            OcrItem(925, 515, 202, 23, localize("JoinMultiRoom")),
            OcrItem(865, 610, 116, 19, localize("UnitScore")),
        ]
        self.assertIs(classify(en_live_together), Screen.MULTI_TOP)
        self.assertIs(
            classify([OcrItem(500, 340, 280, 30, localize("Searching for players..."))]),
            Screen.MULTI_MATCHING,
        )
        self.assertIs(
            classify(
                [
                    OcrItem(550, 22, 200, 26, localize("Selecting Difficulty")),
                    OcrItem(165, 643, 120, 23, localize("Auto Mode Unavailable")),
                    OcrItem(1129, 642, 65, 25, localize("✓ Confirm")),
                ]
            ),
            Screen.MULTI_DIFFICULTY,
        )
        self.assertIs(
            classify([OcrItem(520, 110, 240, 30, localize("Live Boost Settings"))]),
            Screen.LB_SETTING,
        )
        self.assertIs(
            classify(
                [
                    OcrItem(510, 240, 260, 30, localize("Continue Playing?")),
                    OcrItem(440, 410, 140, 28, localize("Play Again")),
                    OcrItem(740, 410, 120, 28, localize("End Game")),
                ]
            ),
            Screen.MULTI_CONTINUE,
        )

        # 提取可见曲目行：过滤等级列、歌手名行、0000圆点噪点，合并同行拆分词
        sample_items = [
            OcrItem(73, 44, 64, 21, "封面"),
            OcrItem(28, 132, 40, 27, "28"),
            OcrItem(168, 122, 110, 23, "HOT DUCK!"),
            OcrItem(169, 152, 82, 20, "000"),
            OcrItem(99, 332, 122, 22, "KANADE"),
            OcrItem(98, 369, 171, 22, "Otonose Kanade"),
            OcrItem(546, 417, 26, 15, "MV"),
            OcrItem(168, 581, 140, 22, "Pretty Guardian"),
            OcrItem(318, 583, 150, 22, "Matsulimit Zero"),
            OcrItem(76, 596, 49, 28, "喜爱"),
            OcrItem(1198, 51, 48, 35, "19"),
        ]
        vis_rows = song_select_visible_rows(sample_items)
        self.assertEqual(
            [t for t, _, _ in vis_rows],
            ["HOT DUCK!", "KANADE", "Pretty Guardian Matsulimit Zero"],
        )
        self.assertEqual(multi_remaining_seconds(sample_items), 19)

        # 2. 共同演出 Pickup 开关关闭时：支持指定曲名（翻页后命中）与随机选曲
        page1_multi = [
            OcrItem(73, 44, 64, 21, "封面"),
            OcrItem(168, 122, 110, 23, "HOT DUCK!"),
            OcrItem(99, 332, 122, 22, "KANADE"),
            OcrItem(897, 625, 95, 27, "Pickup"),
            OcrItem(1123, 626, 53, 25, "决定"),
            OcrItem(1177, 536, 38, 22, "随机"),
            OcrItem(1198, 51, 48, 35, "18"),
        ]
        page2_multi = [
            OcrItem(73, 44, 64, 21, "封面"),
            OcrItem(168, 223, 120, 23, "Say! Fanfare!"),
            OcrItem(99, 332, 122, 22, "Homenobi"),
            OcrItem(897, 625, 95, 27, "Pickup"),
            OcrItem(1123, 626, 53, 25, "决定"),
            OcrItem(1198, 51, 48, 35, "15"),
        ]
        multi_diff_page = [
            OcrItem(554, 22, 178, 26, "正在选择难度"),
            OcrItem(298, 92, 160, 32, "Say! Fanfare!"),
            OcrItem(936, 668, 72, 22, "EXPERT"),
            OcrItem(948, 622, 48, 35, "26"),
            OcrItem(1129, 642, 48, 25, "决定"),
        ]

        class _ScriptNav(GameNavigator):
            def __init__(self, seq) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self.seq = list(seq)
                self.idx = 0
                self.taps: list[tuple[tuple[int, int], str]] = []
                self.swipes: list[tuple[tuple[int, int], tuple[int, int]]] = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, label: str = "") -> None:
                self.taps.append((tuple(point), label))

            def swipe(self, a, b, duration_s: float = 0.25, steps: int = 12) -> None:
                self.swipes.append((tuple(a), tuple(b)))

            def look(self, still_ok: bool = False):
                scr, its = self.seq[min(self.idx, len(self.seq) - 1)]
                self.idx += 1
                self._items = its
                self.last_screen = scr
                self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                return scr, its

        nav_multi_song = _ScriptNav(
            [
                (Screen.MULTI_SONG_SELECT, page1_multi),  # ensure_unit_confirm 初次 look
                (Screen.MULTI_SONG_SELECT, page2_multi),  # swipe 翻页后命中 Say! Fanfare!
                (Screen.MULTI_SONG_SELECT, page2_multi),  # 点击曲目后确认画面
                (Screen.MULTI_DIFFICULTY, multi_diff_page),
                (Screen.MULTI_DIFFICULTY, multi_diff_page),
            ]
        )
        lbl = nav_multi_song.ensure_unit_confirm(
            song="Say! Fanfare!",
            difficulty="expert",
            live_mode="multi_grade",
            multi_pickup=False,
        )
        self.assertEqual(lbl, ("Say! Fanfare!", "expert", 26))
        tap_labels = [t[1] for t in nav_multi_song.taps]
        self.assertNotIn("共同演出选曲·Pickup", tap_labels)
        self.assertEqual(len(nav_multi_song.swipes), 1)
        self.assertIn("选曲·Say! Fanfare!", tap_labels)
        self.assertIn("共同演出选曲·决定", tap_labels)

        # 共同演出 Pickup 关闭 + 随机选曲
        nav_multi_rnd = _ScriptNav(
            [
                (Screen.MULTI_SONG_SELECT, page1_multi),
                (Screen.MULTI_SONG_SELECT, page1_multi),
                (Screen.MULTI_DIFFICULTY, multi_diff_page),
                (Screen.MULTI_DIFFICULTY, multi_diff_page),
            ]
        )
        nav_multi_rnd.ensure_unit_confirm(
            song=None,
            difficulty="expert",
            random_each=True,
            live_mode="multi_grade",
            multi_pickup=False,
        )
        rnd_labels = [t[1] for t in nav_multi_rnd.taps]
        self.assertNotIn("共同演出选曲·Pickup", rnd_labels)
        self.assertIn("共同演出选曲·随机", rnd_labels)
        self.assertIn("共同演出选曲·决定", rnd_labels)

        # 3. 个人演出：在编队确认页发现当前曲目与指定曲名不符时自动返回选曲页翻页换歌
        unit_wrong = [
            OcrItem(95, 22, 160, 26, "BIBBIDIBA"),
            OcrItem(235, 22, 70, 26, "EXPERT"),
            OcrItem(1080, 640, 140, 36, "LIVESTART"),
            OcrItem(460, 640, 80, 30, "AUTO"),
        ]
        solo_page1 = [
            OcrItem(73, 44, 64, 21, "封面"),
            OcrItem(168, 122, 110, 23, "BIBBIDIBA"),
            OcrItem(99, 332, 122, 22, "KANADE"),
            OcrItem(910, 650, 72, 24, "EXPERT"),
            OcrItem(1123, 626, 53, 25, "决定"),
        ]
        solo_page2 = [
            OcrItem(73, 44, 64, 21, "封面"),
            OcrItem(168, 479, 130, 23, "HOT DUCK!"),
            OcrItem(99, 332, 122, 22, "Virtualove"),
            OcrItem(910, 650, 72, 24, "EXPERT"),
            OcrItem(1123, 626, 53, 25, "决定"),
        ]
        unit_right = [
            OcrItem(95, 22, 160, 26, "HOT DUCK!"),
            OcrItem(235, 22, 70, 26, "EXPERT"),
            OcrItem(1080, 640, 140, 36, "LIVESTART"),
            OcrItem(460, 640, 80, 30, "AUTO"),
        ]
        nav_solo = _ScriptNav(
            [
                (Screen.UNIT_CONFIRM, unit_wrong),  # 当前是 BIBBIDIBA != hot duck -> 点返回
                (Screen.SONG_SELECT, solo_page1),   # 进入选曲页
                (Screen.SONG_SELECT, solo_page1),   # 切换难度后 look
                (Screen.SONG_SELECT, solo_page2),   # swipe 后看到 HOT DUCK!
                (Screen.SONG_SELECT, solo_page2),   # 点击 HOT DUCK! 后 look
                (Screen.SONG_SELECT, solo_page2),   # 决定前 look
                (Screen.UNIT_CONFIRM, unit_right),  # 进入编队确认页
            ]
        )
        solo_lbl = nav_solo.ensure_unit_confirm(song="hot duck", difficulty="expert", live_mode="solo")
        self.assertEqual(solo_lbl[0], "HOT DUCK!")
        self.assertIn((BTN_BACK, "返回选曲页切换曲目"), nav_solo.taps)
        self.assertIn("选曲·HOT DUCK!", [t[1] for t in nav_solo.taps])
        self.assertIn("选曲·决定", [t[1] for t in nav_solo.taps])

        # 个人演出指定不存在曲名时立即报错而非误打当前曲目
        nav_missing = _ScriptNav([(Screen.SONG_SELECT, solo_page1)] * 8)
        with self.assertRaises(NavigationError):
            nav_missing.ensure_unit_confirm(song="NonExistentSongXYZ", difficulty="expert", live_mode="solo")

        # 4. Runner 歌单轮询与 song_mode=random 优先级
        with tempfile.TemporaryDirectory() as td:
            rcfg = Config()
            rcfg.game.live_mode = "multi_grade"
            rcfg.loop.multi_pickup = False
            rcfg.loop.song_mode = "current"  # 即使保持默认 current，只要填了歌单就按歌单轮询
            rcfg.loop.song_list = "Virtualove，HOT DUCK!"
            rcfg.loop.runs = 3
            rcfg.loop.auto_live = True
            recorded_calls: list[dict] = []

            class _RecNav:
                last_auto_live = True
                last_event_rewards = None

                def ensure_in_game(self) -> None:
                    pass

                def start_live(self, **kw):
                    recorded_calls.append(kw)
                    return (str(kw.get("song") or "RND"), kw.get("difficulty", "expert"), 26), 3

                def wait_auto_live_finish(self) -> None:
                    pass

                def read_result(self) -> ResultCounts:
                    return ResultCounts(counts={"perfect": 500}, score=1800000, combo=500)

                def leave_result(self):
                    return Screen.MULTI_TOP

            dummy_session = types.SimpleNamespace(learned_offset_ms=0.0, offset_ms=0.0)
            runner = Runner(rcfg, _RecNav(), dummy_session, RecordStore(Path(td) / "data"))
            self.assertEqual(runner.run(), 3)
            self.assertEqual([c["song"] for c in recorded_calls], ["Virtualove", "HOT DUCK!", "Virtualove"])
            self.assertTrue(all(c["multi_pickup"] is False for c in recorded_calls))
            self.assertTrue(all(c["random_each"] is False for c in recorded_calls))

            # 当 song_mode 显式选为 random 时，忽略残留 song_list，执行真随机
            rcfg.loop.song_mode = "random"
            rcfg.loop.runs = 1
            recorded_calls.clear()
            runner2 = Runner(rcfg, _RecNav(), dummy_session, RecordStore(Path(td) / "data2"))
            self.assertEqual(runner2.run(), 1)
            self.assertIsNone(recorded_calls[0]["song"])
            self.assertTrue(recorded_calls[0]["random_each"])

        # 5. CLI 与 GUI「共同演出 Pick」开关持久化与参数生成
        parser = build_parser()
        ns_off = parser.parse_args(["run", "--live-mode", "multi_grade", "--no-multi-pickup", "--song", "Virtualove"])
        self.assertFalse(ns_off.multi_pickup)
        ns_on = parser.parse_args(["run", "--live-mode", "multi_grade", "--multi-pickup"])
        self.assertTrue(ns_on.multi_pickup)

        with tempfile.TemporaryDirectory() as td:
            cfg_p = Path(td) / "test_pick_cfg.yaml"
            state_p = Path(td) / "gui_state.json"
            save_config(Config(), cfg_p)
            with (
                mock.patch.object(gui_mod, "ROOT", Path(td)),
                mock.patch.object(gui_mod, "GUI_STATE_FILE", state_p),
            ):
                app = gui_mod.HoloDreamsApp(str(cfg_p))
                try:
                    self.assertTrue(app.var_grade_multi_pickup.get())
                    self.assertFalse(hasattr(app, "var_score_multi_pickup"))
                    app.var_grade_multi_pickup.set(False)
                    app.var_grade_song_list.set("Virtualove")
                    clear_argv = app._run_args_for_clear_multi_grade()
                    score_argv = app._run_args_for_score_farm()
                    self.assertIn("--no-multi-pickup", clear_argv)
                    self.assertIn("--no-multi-pickup", score_argv)
                    app._save_gui_state()
                finally:
                    app.destroy()

                app_reloaded = gui_mod.HoloDreamsApp(str(cfg_p))
                try:
                    self.assertFalse(app_reloaded.var_grade_multi_pickup.get())
                    self.assertEqual(app_reloaded.var_grade_song_list.get(), "Virtualove")
                finally:
                    app_reloaded.destroy()

    def test_universal_popups_phone_menu_new_event_and_new_song(self) -> None:
        """测试启动连续弹窗（新活动白底蓝叉 + 新歌曲点击继续）、手机菜单抽屉关闭、断线弹窗与演奏中防误触。"""
        import cv2
        from holodreams_auto.config import Config
        from holodreams_auto.nav.lang import localize
        from holodreams_auto.nav.navigator import BTN_DISCONNECT_OK, GameNavigator, TAP_NEW_SONG
        from holodreams_auto.nav.screens import Screen, classify
        from holodreams_auto.result_reader import OcrItem

        # 1. 多语言新歌曲追加、解锁、断线与英文手机菜单归一化
        self.assertIs(
            classify([OcrItem(480, 120, 320, 40, localize("New Song Added"))]),
            Screen.NEW_SONG,
        )
        self.assertIs(
            classify([OcrItem(480, 120, 320, 40, localize("楽曲追加"))]),
            Screen.NEW_SONG,
        )
        self.assertIs(
            classify([OcrItem(584, 345, 113, 34, localize("Connection Terminated"))]),
            Screen.OK_POPUP,
        )
        self.assertEqual(localize("➞ OK"), "OK")

        # 构造「新活动海报」白底+蓝环+中心蓝叉 (1162, 84)（原 1140..1185 盲区位置）
        event_banner_frm = np.full((720, 1280, 3), 50, dtype=np.uint8)
        cv2.circle(event_banner_frm, (1162, 84), 28, (255, 255, 255), -1)
        cv2.circle(event_banner_frm, (1162, 84), 25, (248, 195, 45), 4)  # BGR 天蓝环
        cv2.line(event_banner_frm, (1152, 74), (1172, 94), (248, 195, 45), 4)
        cv2.line(event_banner_frm, (1152, 94), (1172, 74), (248, 195, 45), 4)

        # 构造手机菜单抽屉画面（右上角圆形关闭钮 + 个人资料/乐曲商店/持有物品/编辑小队）
        phone_menu_frm = np.full((720, 1280, 3), 70, dtype=np.uint8)
        cv2.circle(phone_menu_frm, (1220, 58), 26, (255, 255, 255), -1)
        cv2.circle(phone_menu_frm, (1220, 58), 24, (235, 185, 65), 3)
        phone_menu_items = [
            OcrItem(1020, 180, 120, 28, localize("Profile")),
            OcrItem(980, 360, 110, 24, localize("Song Shop")),
            OcrItem(980, 510, 110, 24, localize("Inventory")),
            OcrItem(1090, 620, 110, 24, localize("Edit Unit")),
        ]
        home_items = [
            OcrItem(900, 72, 48, 20, "演出"),
            OcrItem(968, 72, 48, 20, "任务"),
            OcrItem(1036, 72, 48, 20, "成就"),
        ]
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)

        class _PopupNav(GameNavigator):
            def __init__(self, seq):
                super().__init__(
                    Config(),
                    source=type("_S", (), {"size": (1280, 720)})(),
                    touch=type("_T", (), {"tap": lambda *a: None, "down": lambda *a: None, "move": lambda *a: None, "up": lambda *a: None, "flush": lambda *a: None})(),
                    ocr=None,
                )
                self.seq = list(seq)
                self.idx = 0
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, label: str = "") -> None:
                self.taps.append((tuple(point), label))

            def look(self, still_ok: bool = False, blocking_ok: bool = False):
                frm, its = self.seq[min(self.idx, len(self.seq) - 1)]
                self.idx += 1
                self._frame = frm
                self._items = its
                scr = classify(its)
                self.prev_screen, self.last_screen = self.last_screen, scr
                return scr, its

        # 2. 启动进入游戏：TITLE -> 新活动海报(蓝叉 1162,84) -> 主界面闪现 -> 新歌曲追加(点一下过) -> 稳定停在主界面
        boot_nav = _PopupNav(
            [
                (blank, [OcrItem(540, 580, 200, 40, "TAP TO START")]),
                (event_banner_frm, [OcrItem(500, 320, 260, 36, "Special Event Banner")]),
                (blank, home_items),  # 第一次主界面闪现，1.1s 复检时弹出新歌曲追加
                (blank, [OcrItem(510, 110, 260, 40, localize("New Song Added"))]),
                (blank, home_items),
                (blank, home_items),
            ]
        )
        final_scr = boot_nav.ensure_in_game(timeout_s=5.0)
        self.assertIs(final_scr, Screen.HOME)
        self.assertTrue(any(lbl == "关闭浮层弹窗" and abs(pt[0] - 1162) <= 6 and abs(pt[1] - 84) <= 6 for pt, lbl in boot_nav.taps))
        self.assertIn((TAP_NEW_SONG, "TAP TO NEXT"), boot_nav.taps)

        # 3. 打歌清体力 (ensure_unit_confirm) 遇到残留手机菜单抽屉、新活动蓝叉、断线弹窗均可自动清退进入打歌
        live_top_items = [OcrItem(717, 361, 72, 23, "个人演出"), OcrItem(982, 361, 74, 23, "共同演出"), OcrItem(946, 270, 146, 36, "MULTI")]
        unit_items = [OcrItem(95, 22, 160, 26, "Virtualove"), OcrItem(235, 22, 70, 26, "EXPERT"), OcrItem(1080, 640, 140, 36, "LIVESTART"), OcrItem(460, 640, 80, 30, "AUTO")]
        live_nav = _PopupNav(
            [
                (phone_menu_frm, phone_menu_items),  # 手机菜单展开 -> 点右上角蓝叉关闭
                (event_banner_frm, [OcrItem(480, 300, 240, 32, "Campaign Banner")]),  # 活动海报蓝叉
                (blank, [OcrItem(584, 345, 113, 34, "连接终止")]),  # 断线弹窗 -> 点右下角 OK
                (blank, home_items),
                (blank, live_top_items),
                (blank, unit_items),
            ]
        )
        res_unit = live_nav.ensure_unit_confirm(difficulty="expert", live_mode="solo", timeout_s=5.0)
        self.assertEqual(res_unit[0], "Virtualove")
        self.assertTrue(any(lbl == "关闭手机菜单抽屉" and abs(pt[0] - 1220) <= 6 for pt, lbl in live_nav.taps))
        self.assertTrue(any(lbl == "关闭浮层弹窗" and abs(pt[0] - 1162) <= 6 for pt, lbl in live_nav.taps))
        self.assertIn((BTN_DISCONNECT_OK, "OK"), live_nav.taps)

        # 4. 演奏中画面（含 SCORE+ / LIFE / COMBO）绝不误判为待关闭子界面
        gameplay_items = [
            OcrItem(143, 24, 90, 24, "SCORE +"),
            OcrItem(991, 22, 60, 24, "LIFE"),
            OcrItem(926, 116, 100, 28, "COMBO"),
        ]
        play_guard_nav = _PopupNav([(phone_menu_frm, gameplay_items)])
        play_guard_nav._frame = phone_menu_frm
        self.assertTrue(play_guard_nav._is_active_gameplay(gameplay_items))
        self.assertFalse(play_guard_nav._leave_unknown_screen(Screen.UNKNOWN, gameplay_items))

        # 5. 共同演出内置 AUTO 直接进入 MULTI SCORE (Screen.RESULT_REWARD) 时立即读取团队总分并返回，绝不卡死 90s
        multi_score_items = [
            OcrItem(309, 51, 185, 25, "MULTISCORE"),
            OcrItem(841, 42, 241, 36, "09839639"),
            OcrItem(591, 266, 126, 30, "分数奖励"),
            OcrItem(878, 643, 95, 26, "成员成绩"),
            OcrItem(1091, 646, 91, 23, "下一步"),
        ]
        ms_nav = _PopupNav([(blank, multi_score_items), (blank, multi_score_items)])
        rc_multi = ms_nav.read_result(timeout_s=5.0)
        self.assertEqual(rc_multi.score, 9839639)

    def test_holowork_claim_all_priority_and_auto_resolution_viewport(self) -> None:
        """测试 Holowork 优先点全部领取（不误触右侧第4张卡片的领取）及 720p/1080p/2K/4K/16:10/21:9 分辨率自适应。"""
        from unittest import mock
        from holodreams_auto.config import Config
        from holodreams_auto.device import pc_win32
        from holodreams_auto.device.pc_win32 import detect_game_viewport
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen, classify
        from holodreams_auto.player.session import PlaySession
        from holodreams_auto.result_reader import OcrItem

        # 1. Holowork 看板同时存在第4张卡片露出的单项「领取」(y=570) 与右下角「全部领取->一键领取」(y=658)
        board_frm = np.zeros((720, 1280, 3), dtype=np.uint8)
        board_frm[630:685, 980:1240] = (235, 195, 50)  # 右下角亮青色「全部领取」按钮底色
        board_items = [
            OcrItem(110, 52, 160, 32, "holowork"),
            OcrItem(200, 560, 90, 26, "领取"),
            OcrItem(760, 560, 130, 26, "选择holo成员"),
            OcrItem(1005, 560, 80, 26, "领取"),  # 右侧边缘第4张卡的单项「领取」(y=573)，绝不能误点！
            OcrItem(1060, 645, 110, 26, "一键领取"),  # 右下角「✓ 全部领取」(y=658)
        ]
        confirm_items = [
            OcrItem(110, 52, 160, 32, "holowork"),
            OcrItem(880, 220, 110, 26, "获得奖励"),
            OcrItem(1070, 645, 80, 26, "领取"),
        ]
        done_board_items = [
            OcrItem(110, 52, 160, 32, "holowork"),
            OcrItem(760, 560, 130, 26, "选择holo成员"),
        ]

        # 同时验证 1920x1080 分辨率下的坐标自动换算（1.5x）
        class _HwNav1080(GameNavigator):
            def __init__(self) -> None:
                super().__init__(
                    Config(),
                    source=type("_S", (), {"size": (1920, 1080)})(),
                    touch=type("_T", (), {"tap": lambda *a: None})(),
                    ocr=None,
                )
                import cv2
                self._frame = cv2.resize(board_frm, (1920, 1080))
                self._items = board_items
                self.seq = [
                    (board_frm, confirm_items),
                    (board_frm, [OcrItem(580, 630, 120, 28, "点击继续")]),
                    (board_frm, done_board_items),
                ]
                self.i = 0
                self.phys_taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, what: str = "") -> None:
                w, h = self.source.size
                px, py = round(point[0] * w / 1280), round(point[1] * h / 720)
                self.phys_taps.append(((px, py), what))

            def look(self, still_ok: bool = False):
                frm, its = self.seq[min(self.i, len(self.seq) - 1)]
                self.i += 1
                self._frame = frm
                self._items = its
                scr = classify(its)
                self.last_screen = scr
                return scr, its

        hw_nav = _HwNav1080()
        self.assertIsNone(hw_nav._holowork_claim_btn(board_items))
        self.assertTrue(hw_nav._claim_holowork_rewards())
        # 第一下必须点右下角「Holowork·全部领取」(1920x1080 下 y≈987)，绝不点 y≈860 的卡片「领取」
        self.assertEqual(hw_nav.phys_taps[0][1], "Holowork·全部领取")
        self.assertGreaterEqual(hw_nav.phys_taps[0][0][1], 950)
        self.assertEqual(hw_nav.phys_taps[1][1], "Holowork·确认领取")
        self.assertTrue(any(lbl == "登录奖励" for _, lbl in hw_nav.phys_taps))

        # 2. 任意分辨率与屏幕比例（16:9 / 16:10 上下黑边 / 21:9 左右黑边）视口自动检测
        for w, h in ((1280, 720), (1447, 814), (1600, 900), (1920, 1080), (2560, 1440), (3840, 2160)):
            f169 = np.full((h, w, 3), 120, dtype=np.uint8)
            self.assertEqual(detect_game_viewport(f169), (0, 0, w, h))

        # 16:10 笔记本全屏 (1920x1200，上下各 60px 黑边)
        f1610 = np.zeros((1200, 1920, 3), dtype=np.uint8)
        f1610[60:1140, :, :] = 140
        self.assertEqual(detect_game_viewport(f1610), (0, 60, 1920, 1080))

        # 21:9 带鱼屏全屏 (2560x1080，左右各 320px 黑边)
        f219 = np.zeros((1080, 2560, 3), dtype=np.uint8)
        f219[:, 320:2240, :] = 140
        self.assertEqual(detect_game_viewport(f219), (320, 0, 1920, 1080))

        # Win32Touch 自动叠加黑边偏移 (left + vx + x, top + vy + y)
        fake_fs = type(
            "_FS",
            (),
            {"_ensure_hwnd": lambda self: 0x1234, "client_rect_screen": lambda self: (100, 50, 2560, 1080), "viewport_offset": (320, 0)},
        )()
        wtouch = pc_win32.Win32Touch(Config().device, fake_fs)
        moved_pts: list[tuple[int, int]] = []
        with (
            mock.patch.object(pc_win32, "_bring_window_to_front"),
            mock.patch.object(pc_win32, "_is_cursor_hidden_or_locked", return_value=False),
            mock.patch.object(pc_win32, "_send_mouse_move", side_effect=lambda sx, sy, **kw: moved_pts.append((sx, sy))),
            mock.patch.object(pc_win32, "_send_mouse_button"),
            mock.patch.object(pc_win32.time, "sleep"),
        ):
            wtouch.tap(960, 540, hold_s=0.01)
            self.assertEqual(moved_pts[0], (100 + 320 + 960, 50 + 0 + 540))

        # 3. PlaySession 运行中窗口分辨率从 1280x720 动态切到 1920x1080 时自动同步轨道几何
        dyn_src = type("_DS", (), {"size": (1280, 720)})()
        ps = PlaySession(Config(), dyn_src, type("_DT", (), {"release_all": lambda self: None})())
        self.assertEqual((ps.geometry.width, ps.geometry.height), (1280, 720))
        dyn_src.size = (1920, 1080)
        ps._sync_resolution()
        self.assertEqual((ps.geometry.width, ps.geometry.height), (1920, 1080))
        self.assertEqual(ps.vision_player.geo.width, 1920)

    def test_event_three_formats_and_multicard_claiming(self) -> None:
        from unittest import mock
        from holodreams_auto.nav.lang import localize
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen, classify

        # 1. 多语言事件关键词与无「排名」活动主页识别（兼容 3 种活动格式 + 日/韩/英）
        self.assertEqual(localize("イベントミッション"), "活动任务")
        self.assertEqual(localize("이벤트 목록"), "活动一览")
        self.assertEqual(localize("Event Missions"), "活动任务")

        # 格式 A（日服/繁中 交换所+排名）、格式 B（无排名仅兑换所+底部任务）、格式 C（活动加成+玩法+任务）
        hub_ja = [OcrItem(1160, 210, 70, 26, "交换所"), OcrItem(1160, 315, 60, 26, "排名"), OcrItem(1160, 420, 50, 26, "任务")]
        hub_no_rank = [OcrItem(1160, 210, 70, 26, "兑换所"), OcrItem(220, 40, 80, 24, "活动加成"), OcrItem(600, 620, 60, 28, "任务")]
        hub_special = [OcrItem(60, 36, 64, 24, "玩法"), OcrItem(310, 500, 72, 22, "正在举办"), OcrItem(180, 560, 90, 28, "活动任务")]
        home_hud = [
            OcrItem(740, 55, 50, 24, "活动"),
            OcrItem(830, 55, 50, 24, "游戏"),
            OcrItem(905, 55, 50, 24, "演出"),
            OcrItem(970, 55, 50, 24, "任务"),
            OcrItem(1045, 55, 50, 24, "成就"),
        ]
        self.assertTrue(GameNavigator._is_event_hub(hub_ja))
        self.assertTrue(GameNavigator._is_event_hub(hub_no_rank))
        self.assertTrue(GameNavigator._is_event_hub(hub_special))
        self.assertFalse(GameNavigator._is_event_hub(home_hud))
        # 无「排名」的活动主页也不得误判为 HOME
        self.assertIsNot(classify(hub_no_rank + [OcrItem(900, 620, 50, 24, "演出"), OcrItem(980, 620, 50, 24, "故事")]), Screen.HOME)

        # 2. 同截止日期的两张不同活动卡片必须生成不同 marker，避免提前跳出循环
        card1_items = [
            OcrItem(106, 20, 160, 22, "还可以玩得更尽兴！"),
            OcrItem(112, 107, 100, 24, "活动一览"),
            OcrItem(200, 360, 240, 60, "童心跳跃TwinkleNight"),
            OcrItem(991, 582, 250, 20, "2026/12/04 18:59截止"),
            OcrItem(1113, 643, 46, 22, "→G0"),  # OCR 噪声变体
        ]
        card2_items = [
            OcrItem(106, 20, 160, 22, "还可以玩得更尽兴！"),
            OcrItem(112, 107, 100, 24, "活动一览"),
            OcrItem(200, 360, 240, 60, "高分挑战嘉年华"),
            OcrItem(991, 582, 250, 20, "2026/12/04 18:59截止"),
            OcrItem(1110, 640, 60, 24, "前往"),
        ]
        self.assertNotEqual(GameNavigator._event_card_marker(card1_items), GameNavigator._event_card_marker(card2_items))

        # 3. 完整端到端状态机：主界面 → 活动一览(卡片1: 无排名Hub→每日/自由双页无ALL) → 滑动切卡片2(直达任务Event+未知红点分页+左侧红点分页) → 返回主界面
        def make_frame(
            bgr: tuple[int, int, int],
            pink_pts: tuple[tuple[int, int], ...] = (),
            *,
            cyan_go_pill: bool = False,
        ) -> np.ndarray:
            img = np.full((720, 1280, 3), bgr, dtype=np.uint8)
            if cyan_go_pill:
                img[625:665, 1045:1185] = (255, 199, 54)
            for px, py in pink_pts:
                img[py - 9 : py + 10, px - 9 : px + 10] = (200, 120, 246)
            return img

        lit_btn = (255, 199, 54)
        dim_btn = (215, 156, 42)
        bg_gray = (235, 235, 235)
        head = [OcrItem(105, 19, 44, 26, "任务"), OcrItem(104, 49, 108, 36, "活动")]
        tabs_twinkle = [OcrItem(596, 132, 46, 26, "每日"), OcrItem(1001, 131, 48, 26, "自由")]
        tabs_en_free = [OcrItem(596, 132, 46, 26, "每日"), OcrItem(1001, 131, 48, 26, "免费")]
        claim_btn = [OcrItem(1073, 630, 90, 26, "一键领取")]
        popup_items = [OcrItem(564, 48, 90, 40, "GET!"), OcrItem(596, 625, 110, 35, "关闭")]

        # 视觉青钮 GO 兜底测试（当卡片上 GO 完全漏检时仍可点击）
        card1_no_go_ocr = [it for it in card1_items if it.text != "→G0"]
        probe_nav = GameNavigator(Config(), source=None, touch=None, ocr=None)
        probe_nav._frame = make_frame(bg_gray, cyan_go_pill=True)
        self.assertEqual(probe_nav._find_event_go_btn(card1_no_go_ocr), (1115, 645))
        # 英文 Free -> 免费 标签识别
        self.assertTrue(GameNavigator._is_event_missions(head + tabs_en_free))

        clock = [200.0]

        class _MultiFormatEventNav(GameNavigator):
            def __init__(self) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self.state = "home"
                self.card_idx = 0
                self.taps: list[str] = []
                self.swipes = 0

            def _sleep(self, seconds: float) -> None:
                clock[0] += seconds

            def _dismiss(self, screen: Screen, items: list[OcrItem]) -> bool:
                return False

            def swipe(self, a, b, duration_s: float = 0.25, steps: int = 12) -> None:
                self.swipes += 1
                if self.state == "top_card1":
                    self.state = "top_card2"
                elif self.state == "top_card2":
                    self.state = "top_card2"  # 到底不再变化，触发 marker 去重退出

            def look(self, still_ok: bool = False):
                scenes = {
                    "home": (Screen.HOME, make_frame(bg_gray), home_hud),
                    "top_card1": (Screen.UNKNOWN, make_frame(bg_gray), card1_items),
                    "hub1": (Screen.UNKNOWN, make_frame(bg_gray), hub_no_rank),
                    "c1_daily": (Screen.UNKNOWN, make_frame(lit_btn, ((811, 128), (1158, 128))), head + tabs_twinkle + claim_btn),
                    "c1_daily_pop": (Screen.UNKNOWN, make_frame(bg_gray), popup_items),
                    "c1_daily_done": (Screen.UNKNOWN, make_frame(dim_btn, ((1158, 128),)), head + tabs_twinkle + claim_btn),
                    "c1_free": (Screen.UNKNOWN, make_frame(lit_btn, ((1158, 128),)), head + tabs_twinkle + claim_btn),
                    "c1_free_pop": (Screen.UNKNOWN, make_frame(bg_gray), popup_items),
                    "c1_free_done": (Screen.UNKNOWN, make_frame(dim_btn), head + tabs_twinkle + claim_btn),
                    "top_card2": (Screen.UNKNOWN, make_frame(bg_gray), card2_items),
                    # 格式 3：点前往后直达任务页（无 Hub），顶部带未知名称红点分页 + 左侧红点分页
                    "c2_direct": (Screen.UNKNOWN, make_frame(dim_btn, ((960, 128), (220, 280))), head + [OcrItem(560, 130, 70, 26, "特别篇")] + claim_btn),
                    "c2_top_badge": (Screen.UNKNOWN, make_frame(lit_btn, ((220, 280),)), head + [OcrItem(560, 130, 70, 26, "特别篇")] + claim_btn),
                    "c2_top_pop": (Screen.UNKNOWN, make_frame(bg_gray), popup_items),
                    "c2_top_done": (Screen.UNKNOWN, make_frame(dim_btn, ((220, 280),)), head + [OcrItem(560, 130, 70, 26, "特别篇")] + claim_btn),
                    "c2_left_badge": (Screen.UNKNOWN, make_frame(lit_btn), head + [OcrItem(560, 130, 70, 26, "特别篇")] + claim_btn),
                    "c2_left_pop": (Screen.UNKNOWN, make_frame(bg_gray), popup_items),
                    "c2_done": (Screen.UNKNOWN, make_frame(dim_btn), head + [OcrItem(560, 130, 70, 26, "特别篇")] + claim_btn),
                }
                scr, frm, its = scenes[self.state]
                self._frame = frm
                self._items = its
                self.last_screen = scr
                return scr, its

            def tap(self, point, what: str = "") -> None:
                self.taps.append(what)
                transitions = {
                    ("home", "活动"): "top_card1",
                    ("top_card1", "进入活动(GO)"): "hub1",
                    ("hub1", "活动·任务"): "c1_daily",
                    ("c1_daily", "活动任务·当前页·全部领取"): "c1_daily_pop",
                    ("c1_daily_pop", "关闭"): "c1_daily_done",
                    ("c1_daily_done", "活动任务·自由"): "c1_free",
                    ("c1_free", "活动任务·自由·全部领取"): "c1_free_pop",
                    ("c1_free_pop", "关闭"): "c1_free_done",
                    ("c1_free_done", "关闭任务 Event"): "hub1",
                    ("hub1", "返回活动一览"): "top_card1",
                    ("top_card2", "进入活动(GO)"): "c2_direct",
                    ("c2_direct", "活动任务·红点分页"): "c2_top_badge",
                    ("c2_top_badge", "活动任务·红点分页·全部领取"): "c2_top_pop",
                    ("c2_top_pop", "关闭"): "c2_top_done",
                    ("c2_top_done", "活动任务·左侧分页"): "c2_left_badge",
                    ("c2_left_badge", "活动任务·左侧分页·全部领取"): "c2_left_pop",
                    ("c2_left_pop", "关闭"): "c2_done",
                    ("c2_done", "返回活动一览"): "top_card2",
                    ("top_card2", "关闭活动一览"): "home",
                }
                self.state = transitions.get((self.state, what), self.state)

        with mock.patch("holodreams_auto.nav.daily.time.monotonic", side_effect=lambda: clock[0]):
            nav3 = _MultiFormatEventNav()
            nav3.look()
            nav3._daily_event()

        self.assertEqual(nav3.state, "home")
        self.assertIn("活动任务·当前页·全部领取", nav3.taps)
        self.assertIn("活动任务·自由·全部领取", nav3.taps)
        self.assertIn("活动任务·红点分页·全部领取", nav3.taps)
        self.assertIn("活动任务·左侧分页·全部领取", nav3.taps)
        self.assertEqual(nav3.taps.count("进入活动(GO)"), 2)

    def test_multi_difficulty_verified_selection_and_roulette_guard(self) -> None:
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import MULTI_DIFF_PILL_CENTERS, Screen, classify, multi_diff_active_difficulty

        # 1. multi_diff_active_difficulty 准确识别 4 档白色高亮椭圆，纯黑/纯白帧返回 None
        def make_multi_diff_frame(active: str | None) -> np.ndarray:
            img = np.full((720, 1280, 3), (180, 120, 90), dtype=np.uint8)
            for d, (cx, cy) in MULTI_DIFF_PILL_CENTERS.items():
                x0, y0, x1, y1 = int(cx - 32), int(cy - 18), int(cx + 32), int(cy + 20)
                if d == active:
                    img[y0:y1, x0:x1] = (255, 255, 255)
                else:
                    img[y0:y1, x0:x1] = (230, 140, 80)
            return img

        for d in ("easy", "normal", "hard", "expert"):
            self.assertEqual(multi_diff_active_difficulty(make_multi_diff_frame(d)), d)
        self.assertIsNone(multi_diff_active_difficulty(np.zeros((720, 1280, 3), dtype=np.uint8)))
        self.assertIsNone(multi_diff_active_difficulty(np.full((720, 1280, 3), 255, dtype=np.uint8)))

        # 2. 选曲后等待/转盘画面（顶栏含「共同演出」+ 右上角「还剩」）绝不误判为 MULTI_TOP
        roulette_items = [
            OcrItem(100, 48, 110, 32, "共同演出"),
            OcrItem(1197, 34, 48, 18, "还剩"),
            OcrItem(1198, 51, 48, 35, "19"),
        ]
        self.assertIsNot(classify(roulette_items), Screen.MULTI_TOP)

        # 3. 首次点击 EXPERT 因过场动画未生效（仍停在 NORMAL）→ 自动校验并重试直至切成 EXPERT，且转盘期绝不误触关闭按钮
        multi_song = [
            OcrItem(1197, 34, 48, 18, "还剩"),
            OcrItem(696, 627, 100, 23, "系统生成"),
            OcrItem(897, 625, 95, 27, "Pickup"),
            OcrItem(1123, 626, 53, 25, "决定"),
        ]
        multi_diff_items = [
            OcrItem(554, 22, 178, 26, "正在选择难度"),
            OcrItem(298, 92, 160, 32, "Holiday Dream"),
            OcrItem(165, 643, 105, 23, "不可AUTO"),
            OcrItem(716, 668, 152, 21, "EASY NORMAL"),
            OcrItem(860, 670, 61, 20, "HARD"),
            OcrItem(936, 668, 72, 22, "EXPERT"),
            OcrItem(948, 622, 48, 35, "26"),
            OcrItem(1129, 642, 48, 25, "决定"),
        ]

        class _RetryDiffNav(GameNavigator):
            def __init__(self) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self.phase = "song"
                self.expert_taps = 0
                self.taps: list[str] = []
                self.leave_unknown_calls = 0

            def _sleep(self, _seconds: float) -> None:
                pass

            def _leave_unknown_screen(self, screen: Screen, items: list[OcrItem]) -> bool:
                self.leave_unknown_calls += 1
                return True

            def tap(self, point, label: str = "") -> None:
                self.taps.append(label)
                if label == "共同演出选曲·决定":
                    self.phase = "roulette"
                elif label == "共同演出难度·EXPERT":
                    self.expert_taps += 1
                    # 模拟第 1 下被过场动画吃掉，第 2 下才真正从 NORMAL 切到 EXPERT
                    if self.expert_taps >= 2:
                        self.phase = "diff_expert"

            def look(self, still_ok: bool = False):
                if self.phase == "song":
                    scr, frm, its = Screen.MULTI_SONG_SELECT, make_multi_diff_frame(None), multi_song
                elif self.phase == "roulette":
                    # 转盘过渡帧（未知画面），下一次进入难度选择页（默认停在 NORMAL）
                    self.phase = "diff_normal"
                    scr, frm, its = Screen.UNKNOWN, make_multi_diff_frame(None), roulette_items
                elif self.phase == "diff_normal":
                    scr, frm, its = Screen.MULTI_DIFFICULTY, make_multi_diff_frame("normal"), multi_diff_items
                else:
                    scr, frm, its = Screen.MULTI_DIFFICULTY, make_multi_diff_frame("expert"), multi_diff_items
                self._frame = frm
                self._items = its
                self.last_screen = scr
                return scr, its

        rnav = _RetryDiffNav()
        title, diff, lv = rnav.ensure_unit_confirm(difficulty="expert", live_mode="multi_grade")
        self.assertEqual((title, diff, lv), ("Holiday Dream", "expert", 26))
        self.assertEqual(rnav.expert_taps, 2)
        self.assertEqual(rnav.leave_unknown_calls, 0)
        self.assertEqual(multi_diff_active_difficulty(rnav._frame, rnav._items), "expert")

    def test_arcade_zone_switch_and_capsule_gacha_daily(self) -> None:
        from datetime import datetime
        from holodreams_auto.minigames import (
            _card_matches_target,
            _detect_map_pins,
            _find_park_pill,
            _navigate_via_map,
            run_arcade_capsule_gacha,
        )
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen
        from holodreams_auto.records import RecordStore, UTC8

        # 1. 卡片匹配与 3D 右侧交互气泡识别（切换操纵杆 / 扭蛋明猩）
        lever_card = [
            OcrItem(958, 188, 124, 26, "切换操纵杆"),
            OcrItem(955, 237, 130, 24, "更改游玩区域"),
            OcrItem(990, 520, 65, 28, "移动"),
        ]
        gacha_card = [
            OcrItem(970, 187, 99, 28, "扭蛋明猩"),
            OcrItem(975, 237, 88, 24, "道具扭蛋"),
            OcrItem(990, 520, 65, 28, "移动"),
        ]
        hl_card = [
            OcrItem(958, 188, 124, 26, "强欲之牌"),
            OcrItem(955, 237, 130, 24, "猜高低"),
            OcrItem(990, 520, 65, 28, "移动"),
        ]
        self.assertEqual(_card_matches_target(lever_card, "arcade_lever"), (True, True))
        self.assertEqual(_card_matches_target(gacha_card, "capsule_gacha"), (True, True))
        self.assertEqual(_card_matches_target(gacha_card, "high_low"), (False, False))
        self.assertIsNotNone(_find_park_pill([OcrItem(939, 432, 108, 24, "切换操纵杆")], ("切换操纵杆",)))
        self.assertIsNotNone(_find_park_pill([OcrItem(940, 432, 95, 24, "扭蛋明猩")], ("扭蛋明猩", "道具扭蛋")))

        # 青蓝色地图图钉视觉探测：大厅切换操纵杆 & 游玩区域扭蛋明猩
        pin_frame = np.full((720, 1280, 3), 240, dtype=np.uint8)
        pin_frame[320:376, 610:666] = (240, 200, 40)  # HSV H≈95 亮青色图钉
        pins_lever = _detect_map_pins(pin_frame, "arcade_lever")
        pins_gacha = _detect_map_pins(pin_frame, "capsule_gacha")
        self.assertTrue(any(abs(x - 638) <= 6 and abs(y - 348) <= 6 for x, y in pins_lever))
        self.assertTrue(any(abs(x - 638) <= 6 and abs(y - 348) <= 6 for x, y in pins_gacha))

        # 2. 猜高低自动寻路：当前在「游戏区域」找不到强欲之牌 → 自动前往大厅「切换操纵杆」切回「赌场区域」→ 成功移动至强欲之牌
        map_arcade_play = [
            OcrItem(104, 18, 48, 24, "MAP"),
            OcrItem(108, 43, 166, 33, "电玩巨蛋城"),
            OcrItem(189, 650, 49, 28, "大厅"),
            OcrItem(286, 651, 90, 26, "游玩区域"),
        ]
        home_items = [
            OcrItem(739, 75, 30, 20, "活动"),
            OcrItem(811, 76, 35, 19, "游戏"),
            OcrItem(886, 76, 36, 18, "演出"),
            OcrItem(964, 75, 30, 19, "任务"),
        ]

        class _ArcadeZoneNav(GameNavigator):
            def __init__(self, start_zone: str) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self.zone = start_zone  # "game" | "casino"
                self.screen = Screen.HOME
                self.floor = "play"
                self.card: str | None = None
                self.at_spot: str | None = None
                self.lever_menu_open = False
                self.lever_cutscene_ticks = 0
                self.walked = 0
                self.total_walked = 0
                self.taps: list[str] = []
                self.capsule_phase = "home"  # "home" | "ui" | "reward"
                self.draws_done = 0
                self.force_diamond_popup = False
                self.front_machine_occupied = False

            def _sleep(self, _seconds: float) -> None:
                pass

            def _walk_step(self, dx: int, dy: int, hold_s: float = 0.4) -> None:
                self.walked += 1
                self.total_walked += 1

            def go_home(self, timeout_s: float = 60.0) -> None:
                self.screen = Screen.HOME
                self.capsule_phase = "home"

            def _dismiss(self, screen: Screen, items: list[OcrItem]) -> bool:
                if screen is Screen.REWARD:
                    self.capsule_phase = "home"
                    self.screen = Screen.HOME
                    return True
                return False

            def tap(self, point, what: str = "") -> None:
                self.taps.append(what)
                if what == "打开地图(MAP)":
                    self.screen = Screen.MAP
                    self.card = None
                elif what == "切换大厅":
                    self.floor = "lobby"
                    self.card = None
                elif what == "切换游玩区域":
                    self.floor = "play"
                    self.card = None
                elif what.startswith("选中地图点位"):
                    if self.floor == "lobby":
                        self.card = "lever"
                    elif self.zone == "casino":
                        self.card = "high_low"
                    else:
                        self.card = "gacha"
                elif what == "关闭非目标点位卡":
                    self.card = None
                elif what == "地图·移动":
                    self.at_spot = self.card
                    self.card = None
                    self.lever_menu_open = False
                    self.screen = Screen.HOME
                    self.walked = 0
                elif what == "乐园·切换操纵杆":
                    self.lever_menu_open = True
                    self.screen = Screen.HOME
                elif what == "切换操纵杆·切换为赌场区":
                    self.zone = "casino"
                    self.lever_menu_open = False
                    self.lever_cutscene_ticks = 2
                    self.screen = Screen.UNKNOWN
                elif what == "切换操纵杆·切换为游戏区":
                    self.zone = "game"
                    self.lever_menu_open = False
                    self.lever_cutscene_ticks = 2
                    self.screen = Screen.UNKNOWN
                elif what == "切换操纵杆·不进行更改":
                    self.lever_menu_open = False
                    self.screen = Screen.HOME
                elif what == "乐园·旋转操纵杆":
                    self.capsule_phase = "ui"
                    self.screen = Screen.UNKNOWN
                elif what.startswith("扭蛋明猩·抽奖"):
                    self.draws_done += 1
                    self.capsule_phase = "reward"
                    self.screen = Screen.REWARD
                elif what in ("扭蛋明猩·安全取消", "扭蛋明猩·关闭上限提示"):
                    self.capsule_phase = "home"
                    self.screen = Screen.HOME

            def look(self, still_ok: bool = False):
                if self.lever_cutscene_ticks > 0:
                    self.lever_cutscene_ticks -= 1
                    if self.lever_cutscene_ticks == 0:
                        self.screen = Screen.HOME
                    self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                    self._items = []
                    self.last_screen = Screen.UNKNOWN
                    return Screen.UNKNOWN, []
                if self.screen is Screen.MAP:
                    its = list(map_arcade_play)
                    if self.card == "lever":
                        its.extend(lever_card)
                    elif self.card == "gacha":
                        its.extend(gacha_card)
                    elif self.card == "high_low":
                        its.extend(hl_card)
                    self._frame = pin_frame
                    self._items = its
                    self.last_screen = Screen.MAP
                    return Screen.MAP, its
                if self.capsule_phase == "ui":
                    if self.force_diamond_popup:
                        its = [OcrItem(520, 300, 220, 30, "消耗红色钻石进行抽取"), OcrItem(480, 520, 80, 28, "取消")]
                    elif self.draws_done >= 3:
                        its = [OcrItem(508, 348, 247, 27, "您今天无法再抽卡了。"), OcrItem(1076, 646, 63, 27, "OK")]
                    else:
                        its = [OcrItem(560, 480, 120, 32, "使用游戏币"), OcrItem(600, 360, 100, 26, f"剩余 {3 - self.draws_done}/3")]
                    self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                    self._items = its
                    self.last_screen = Screen.UNKNOWN
                    return Screen.UNKNOWN, its
                if self.capsule_phase == "reward":
                    its = [OcrItem(560, 120, 120, 30, "获得奖励"), OcrItem(600, 620, 80, 30, "关闭")]
                    self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                    self._items = its
                    self.last_screen = Screen.REWARD
                    return Screen.REWARD, its
                its = list(home_items)
                if self.at_spot == "lever":
                    if self.lever_menu_open:
                        choice = "切换为赌场区" if self.zone == "game" else "切换为游戏区"
                        its.append(OcrItem(939, 363, 127, 23, choice))
                        its.append(OcrItem(938, 432, 109, 24, "不进行更改"))
                    else:
                        its.append(OcrItem(939, 432, 108, 24, "切换操纵杆"))
                elif self.at_spot == "gacha":
                    need_steps = 4 if self.front_machine_occupied else 1
                    if self.walked >= need_steps:
                        its.append(OcrItem(938, 432, 109, 24, "旋转操纵杆"))
                self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                self._items = its
                self.last_screen = Screen.HOME
                return Screen.HOME, its

        hl_nav = _ArcadeZoneNav(start_zone="game")
        _navigate_via_map(hl_nav, "high_low")
        self.assertEqual(hl_nav.zone, "casino")
        self.assertEqual(hl_nav.at_spot, "high_low")
        self.assertIn("切换操纵杆·切换为赌场区", hl_nav.taps)

        # 3. 扭蛋明猩每日 3 次游戏币抽奖（含正前方机器被占用时左移绕到左侧第二台机器）：赌场 → 游戏区 → 抽满 3 次 → 调回赌场区
        cap_nav = _ArcadeZoneNav(start_zone="casino")
        cap_nav.front_machine_occupied = True
        draws, done_today = run_arcade_capsule_gacha(cap_nav, max_draws=3, restore_casino=True)
        self.assertEqual(draws, 3)
        self.assertTrue(done_today)
        self.assertGreaterEqual(cap_nav.total_walked, 4)
        self.assertEqual(cap_nav.zone, "casino")
        self.assertIn("切换操纵杆·切换为游戏区", cap_nav.taps)
        self.assertIn("切换操纵杆·切换为赌场区", cap_nav.taps)

        # 4. 严格 0 钻石安全护栏：若界面出现红色钻石提示立即安全取消，0 次抽奖且仍调回赌场区域
        safe_nav = _ArcadeZoneNav(start_zone="game")
        safe_nav.force_diamond_popup = True
        draws_d, done_d = run_arcade_capsule_gacha(safe_nav, max_draws=3, restore_casino=True)
        self.assertEqual(draws_d, 0)
        self.assertFalse(done_d)
        self.assertIn("扭蛋明猩·安全取消", safe_nav.taps)
        self.assertEqual(safe_nav.zone, "casino")

        # 5. RecordStore 每日扭蛋明猩状态按 04:00 游戏日重置
        with tempfile.TemporaryDirectory() as td:
            st = RecordStore(td)
            day1 = datetime(2026, 11, 28, 12, 0, tzinfo=UTC8).timestamp()
            day2 = datetime(2026, 11, 29, 5, 0, tzinfo=UTC8).timestamp()
            self.assertFalse(st.is_daily_capsule_done("acc", ts=day1))
            st.mark_daily_capsule_done("acc", ts=day1)
            self.assertTrue(st.is_daily_capsule_done("acc", ts=day1))
            self.assertFalse(st.is_daily_capsule_done("acc", ts=day2))

    def test_board_optimizer_parser_compression_and_executor(self) -> None:
        import cv2
        from holodreams_auto.board_optimizer import (
            BoardExecutor,
            BoardPlan,
            MemberBoardPlan,
            canonical_member_name,
            compute_reset_roots,
            compute_unlock_targets,
            load_board_plan_json,
            member_name_matches,
            parse_holodori_board_screenshot,
            render_board_plan_preview,
            save_board_plan_json,
        )
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen

        # 1. 中/英/日成员别名归一化与匹配
        self.assertEqual(canonical_member_name("伊那尔栖"), "Ninomae Ina'nis")
        self.assertEqual(canonical_member_name("pekora"), "Usada Pekora")
        self.assertTrue(member_name_matches("Ina'nis", "Ninomae Ina'nis"))
        self.assertTrue(member_name_matches("佩克拉", "Usada Pekora"))

        # 2. 合成 holodori.best 面板截图自动网格解析（含 20 格恒定中心十字 + 绿圈解锁 + 红×重置）
        img = np.full((720, 1280, 3), (235, 225, 225), dtype=np.uint8)
        img[240:520, :] = (180, 155, 165)  # 中央紫彩带
        ox, oy, step = 640.0, 390.0, 18.0
        # 绘制 20 格恒定中心十字（灰底圆）
        cross = [
            (0, 0),
            (0, -1), (-1, -2), (0, -2), (1, -2),
            (0, 1), (-1, 2), (0, 2), (1, 2),
            (-1, 0), (-2, 0), (-3, 0), (-4, 0), (-5, 0),
            (1, 0), (2, 0), (3, 0), (4, 0), (5, 0),
        ]
        for c, r in cross:
            cv2.circle(img, (round(ox + c * step), round(oy + r * step)), 7, (170, 165, 175), -1)
        expected_resets = [(1, 0), (2, 0), (3, 0), (0, 1), (0, 2), (0, 3)]
        expected_unlocks = [(0, -1), (0, -2), (0, -3), (0, -4), (1, -4), (2, -4), (-7, 0), (-7, -1), (-8, 0), (-8, -1)]
        for c, r in expected_resets:
            px, py = round(ox + c * step), round(oy + r * step)
            cv2.circle(img, (px, py), 7, (40, 40, 230), 2)
            cv2.line(img, (px - 4, py - 4), (px + 4, py + 4), (40, 40, 230), 2)
        for c, r in expected_unlocks:
            px, py = round(ox + c * step), round(oy + r * step)
            cv2.circle(img, (px, py), 7, (60, 200, 60), 2)

        parsed = parse_holodori_board_screenshot(img, member="Ina'nis")
        self.assertEqual(parsed.member, "Ninomae Ina'nis")
        self.assertEqual(set(parsed.reset_nodes), set(expected_resets))
        self.assertEqual(set(parsed.unlock_nodes), set(expected_unlocks))

        # 3. 动作压缩：6 格重置压缩为 2 次分支重置根；2x2 方格 (-7,0)(-7,-1)(-8,0)(-8,-1) 闭环完整覆盖
        roots = compute_reset_roots(parsed.reset_nodes)
        self.assertEqual(roots, [(1, 0), (0, 1)])
        targets = compute_unlock_targets(parsed.unlock_nodes, fast_path=True)
        self.assertIn((2, -4), targets)
        self.assertIn((-8, -1), targets)
        self.assertTrue((-7, -1) in targets or (-8, 0) in targets)
        vis = render_board_plan_preview(img, parsed)
        self.assertEqual(vis.shape, img.shape)

        # 4. JSON 序列化往返 + CLI 参数解析
        with tempfile.TemporaryDirectory() as td:
            jp = Path(td) / "plan.json"
            save_board_plan_json(BoardPlan(members=[parsed]), jp)
            reloaded = load_board_plan_json(jp)
            self.assertEqual(len(reloaded.members), 1)
            self.assertEqual(reloaded.members[0].member, "Ninomae Ina'nis")
            self.assertEqual(set(reloaded.members[0].reset_nodes), set(expected_resets))
        p_cli = build_parser()
        ns = p_cli.parse_args(["board-apply", "--plan", "x.json", "--dry-run", "--step-by-step"])
        self.assertTrue(ns.dry_run)
        self.assertTrue(ns.step_by_step)

        # 5. BoardExecutor 执行流与 0 钻石安全守卫
        class _FakeBoardNav(GameNavigator):
            def __init__(self, *, inject_diamond: bool = False) -> None:
                super().__init__(Config(), source=type("_S", (), {"size": (1280, 720)})(), touch=type("_T", (), {"down": lambda *a: None, "move": lambda *a: None, "up": lambda *a: None, "flush": lambda *a: None})(), ocr=None)
                self.mode = "board"  # "board" | "card_reset" | "modal_reset" | "card_unlock" | "modal_unlock"
                self.inject_diamond = inject_diamond
                self.taps: list[str] = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, what: str = "") -> None:
                self.taps.append(what)
                if "·重置" in what:
                    self.mode = "card_reset"
                elif what.startswith("前往重置"):
                    self.mode = "modal_reset"
                elif what.startswith("确认重置"):
                    self.mode = "board"
                elif "·解锁" in what:
                    self.mode = "card_unlock"
                elif what.startswith("面板·确认"):
                    self.mode = "modal_unlock"
                elif what.startswith("确认路径解锁") or "关闭" in what:
                    self.mode = "board"

            def look(self, still_ok: bool = False):
                base = [OcrItem(106, 50, 216, 32, "Holo成员面板"), OcrItem(884, 624, 200, 26, "Ninomae Ina'nis"), OcrItem(934, 660, 62, 28, "解锁数")]
                if self.mode == "card_reset":
                    its = [*base, OcrItem(814, 616, 72, 25, "算了"), OcrItem(1017, 613, 124, 32, "前往重置")]
                elif self.mode == "modal_reset":
                    its = [OcrItem(490, 133, 289, 26, "是否重置当前选中的格子和其后的格子？"), OcrItem(602, 565, 75, 28, "重置")]
                    if self.inject_diamond:
                        its.append(OcrItem(400, 300, 120, 26, "消耗红色钻石"))
                elif self.mode == "card_unlock":
                    its = [*base, OcrItem(814, 616, 72, 25, "算了"), OcrItem(1069, 613, 49, 29, "确认")]
                elif self.mode == "modal_unlock":
                    its = [OcrItem(480, 120, 280, 28, "是否消耗道具进行解锁?"), OcrItem(928, 578, 51, 30, "决定")]
                else:
                    its = base
                self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                self._items = its
                self.last_screen = Screen.UNKNOWN
                return Screen.UNKNOWN, its

        mini_plan = MemberBoardPlan(member="Ninomae Ina'nis", reset_nodes=[(1, 0), (2, 0)], unlock_nodes=[(0, -1), (0, -2)])
        fnav = _FakeBoardNav()
        res = BoardExecutor(fnav, fast_path=True, dry_run=False).execute_member(mini_plan)
        self.assertEqual(res, {"resets": 1, "unlocks": 1})
        self.assertIn("确认重置(1,0)", fnav.taps)
        self.assertIn("确认路径解锁(0,-2)", fnav.taps)

        # 钻石安全护栏：弹窗含红色钻石时绝对不点确认重置
        dnav = _FakeBoardNav(inject_diamond=True)
        res_d = BoardExecutor(dnav, fast_path=True, dry_run=False).execute_member(MemberBoardPlan(member="Ninomae Ina'nis", reset_nodes=[(1, 0)]))
        self.assertEqual(res_d["resets"], 0)
        self.assertIn("安全关闭重置弹窗", dnav.taps)
        self.assertFalse(any(t.startswith("确认重置") for t in dnav.taps))

    def test_board_optimizer_visual_scan_reconcile_and_leader_guard(self) -> None:
        import cv2
        import tempfile
        import threading
        from pathlib import Path
        from types import SimpleNamespace
        from holodreams_auto.board_optimizer import (
            BoardExecutor,
            BoardPlan,
            MemberBoardPlan,
            classify_board_cell,
            compute_reset_roots,
            compute_unlock_targets,
        )
        from holodreams_auto.nav.ocr import OcrItem
        from holodreams_auto.nav.screens import Screen

        # 1. 多支路保留连结槽重置根 + 防绕路/折返末端解锁目标
        kiara_resets = [
            (-2, -1), (-2, 1), (0, 6), (0, 7),
            (-7, -1), (-7, -2), (-7, -3), (-6, -3), (-5, -3),
            (-8, 0), (-8, -1), (-8, 1), (-9, 0),
            (-7, 1), (-7, 2), (-7, 3), (-6, 3),
        ]
        self.assertEqual(
            compute_reset_roots(kiara_resets),
            [(-2, -1), (-2, 1), (0, 6), (-7, -1), (-8, 0), (-7, 1)],
        )
        # 外部 (-7,1) 可能已解锁时 (-8,0) 不可省略；向内折返末端 (-5,-3) 必须保留
        ina_left = [(-7, -1), (-8, 0), (-8, -1), (-8, 1)]
        self.assertIn((-8, 0), compute_unlock_targets(ina_left, fast_path=True))
        mio_wing = [(-7, -1), (-7, -2), (-7, -3), (-6, -3), (-5, -3)]
        self.assertIn((-5, -3), compute_unlock_targets(mio_wing, fast_path=True))

        # 2. 视觉节点分类器（unlocked / locked / empty）
        frame = np.full((720, 1280, 3), (220, 210, 215), dtype=np.uint8)
        # 高饱和亮红已解锁圆 (640, 224)
        cv2.circle(frame, (640, 224), 40, (55, 65, 240), -1)
        cv2.circle(frame, (640, 224), 16, (250, 250, 250), -1)
        # 低饱和灰暗未解锁圆 (776, 360)
        cv2.circle(frame, (776, 360), 40, (200, 195, 190), -1)
        cv2.circle(frame, (776, 360), 40, (230, 175, 120), 3)
        cv2.circle(frame, (776, 360), 16, (150, 150, 150), 2)
        self.assertEqual(classify_board_cell(frame, 640, 224), "unlocked")
        self.assertEqual(classify_board_cell(frame, 776, 360), "locked")
        self.assertEqual(classify_board_cell(frame, 504, 224), "empty")

        # 3. 领队格防误触护栏：目标 (-5,-3) 不在上方红区，若点出「领队效果」卡必须立即取消、绝不点确认/决定
        class _LeaderMisclickNav:
            def __init__(self) -> None:
                self.stop = threading.Event()
                self.source = SimpleNamespace(size=(1280, 720))
                self.touch = SimpleNamespace(down=lambda *a: None, move=lambda *a: None, up=lambda *a: None, flush=lambda: None)
                self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                self.taps: list[str] = []
                self.card_open = False

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, _pt, label: str = "") -> None:
                self.taps.append(label)
                if "面板格(" in label:
                    self.card_open = True
                elif "关闭节点卡" in label:
                    self.card_open = False

            def look(self, **_kw):
                its = [
                    OcrItem(text="Holo成员面板", x=100, y=40, w=140, h=24),
                    OcrItem(text="大神澪", x=880, y=620, w=90, h=24),
                ]
                if self.card_open:
                    its.extend([
                        OcrItem(text="领队效果", x=838, y=158, w=80, h=24),
                        OcrItem(text="算了", x=820, y=615, w=60, h=24),
                        OcrItem(text="确认", x=1065, y=615, w=60, h=24),
                    ])
                return Screen.UNKNOWN, its

        lnav = _LeaderMisclickNav()
        lex = BoardExecutor(lnav, fast_path=True, dry_run=False)
        lex._exit_and_reenter_board = lambda: None  # type: ignore[method-assign]
        lex._pan_to_cell = lambda c, r: (500, 340)  # type: ignore[method-assign]
        ok = lex._execute_unlock_node(-5, -3)
        self.assertFalse(ok)
        self.assertFalse(any("确认" in t or "解锁" in t and "面板·" in t for t in lnav.taps))
        self.assertIn("面板·关闭节点卡", lnav.taps)

        # 4. 全盘校对 audit_and_reconcile_plan：记录 JSON 未激活但游戏内已激活的多余格，并自动触发两阶段修复 + 写报告
        rnav = _LeaderMisclickNav()
        rex = BoardExecutor(rnav, fast_path=True, dry_run=False)
        rex.scan_member_board = lambda _m: {  # type: ignore[method-assign]
            "unlocked": {(-1, 0), (-2, 0), (0, -1), (0, -2)},  # 多开了 (0,-1),(0,-2) 领队格，漏开了 (-3,0)
            "locked": {(-3, 0)},
        }
        recorded_exec: list[BoardPlan] = []

        def _fake_exec(p: BoardPlan):
            recorded_exec.append(p)
            return {m.member: {"resets": len(compute_reset_roots(m.reset_nodes)), "unlocks": len(compute_unlock_targets(m.unlock_nodes))} for m in p.members}

        rex.execute_plan = _fake_exec  # type: ignore[method-assign]
        plan = BoardPlan(
            version=2,
            members=[
                MemberBoardPlan(
                    member="Ookami Mio",
                    target_unlocked=[(-1, 0), (-2, 0), (-3, 0)],
                )
            ],
        )
        with tempfile.TemporaryDirectory() as td:
            rep_path = Path(td) / "audit.json"
            rep = rex.audit_and_reconcile_plan(plan, report_path=rep_path)
            self.assertTrue(rep_path.exists())
            mio_rep = rep["members"]["Ookami Mio"]
            self.assertEqual(mio_rep["extra_in_game"], [[0, -2], [0, -1]])
            self.assertEqual(mio_rep["missing_in_game"], [[-3, 0]])
            self.assertEqual(mio_rep["extra_reset_roots"], [[0, -1]])
            self.assertEqual(mio_rep["resets"], 1)
            self.assertEqual(mio_rep["unlocks"], 1)
            self.assertEqual(len(recorded_exec), 1)

    def test_board_optimizer_hardening_guards(self) -> None:
        import cv2
        import threading
        from types import SimpleNamespace
        from holodreams_auto.board_optimizer import (
            BoardExecutor,
            _card_quadrant_mismatch,
            _measure_board_shift,
            compute_reset_roots,
        )
        from holodreams_auto.nav.ocr import OcrItem
        from holodreams_auto.nav.screens import Screen

        # 1. kept_nodes 感知的重置根计算：挂在保留父节点上的相邻重置格不得被合并漏拆
        kept = [(0, -1), (0, -2), (0, -3), (0, -4), (0, -5), (0, -6), (0, -8)]
        resets = [(-1, -2), (1, -2), (-1, -8), (-2, -8), (0, -9)]
        roots_with_kept = compute_reset_roots(resets, kept_nodes=kept)
        self.assertEqual(roots_with_kept, [(-1, -2), (1, -2), (0, -9), (-1, -8)])

        # 2. 四象限效果标签护栏校验
        leader_items = [OcrItem(text="领队效果", x=838, y=158, w=80, h=24)]
        all_items = [OcrItem(text="全体效果", x=838, y=158, w=80, h=24)]
        member_items = [OcrItem(text="成员效果", x=838, y=158, w=80, h=24)]
        self.assertEqual(_card_quadrant_mismatch(0, -5, leader_items), "")
        self.assertNotEqual(_card_quadrant_mismatch(-5, -3, leader_items), "")
        self.assertNotEqual(_card_quadrant_mismatch(-5, -3, all_items), "")
        self.assertEqual(_card_quadrant_mismatch(0, 5, all_items), "")
        self.assertNotEqual(_card_quadrant_mismatch(0, 5, member_items), "")
        self.assertNotEqual(_card_quadrant_mismatch(0, -5, member_items), "")

        # 3. 静止帧直接返回 (0, 0)，绝不产生 136px 周期混叠假位移
        static_frame = np.full((720, 1280, 3), 200, dtype=np.uint8)
        for c in range(-3, 4):
            cv2.circle(static_frame, (640 + c * 136, 360), 38, (50, 90, 230), 4)
        self.assertEqual(_measure_board_shift(static_frame, static_frame.copy(), expected=(136.0, 0.0)), (0.0, 0.0))

        # 4. _execute_reset_node 四象限误触拦截（点到领队效果时绝不点「前往重置」或「确认重置」）
        class _GuardNav:
            def __init__(self, *, badge: str = "领队效果", card_open_on_tap: bool = True, already_unlocked: bool = True) -> None:
                self.stop = threading.Event()
                self.source = SimpleNamespace(size=(1280, 720))
                self.touch = SimpleNamespace(down=lambda *a: None, move=lambda *a: None, up=lambda *a: None, flush=lambda: None)
                self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                self.taps: list[str] = []
                self.card_open = False
                self.badge = badge
                self.card_open_on_tap = card_open_on_tap
                self.already_unlocked = already_unlocked

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, _pt, label: str = "") -> None:
                self.taps.append(label)
                if "面板格(" in label and self.card_open_on_tap:
                    self.card_open = True
                elif "关闭节点卡" in label:
                    self.card_open = False

            def look(self, **_kw):
                its = [
                    OcrItem(text="Holo成员面板", x=100, y=40, w=140, h=24),
                    OcrItem(text="大神澪", x=880, y=620, w=90, h=24),
                ]
                if self.card_open:
                    its.append(OcrItem(text=self.badge, x=838, y=158, w=80, h=24))
                    its.append(OcrItem(text="算了", x=820, y=615, w=60, h=24))
                    if self.already_unlocked:
                        its.append(OcrItem(text="前往重置", x=1017, y=613, w=124, h=32))
                    else:
                        its.append(OcrItem(text="确认", x=1065, y=615, w=60, h=24))
                return Screen.UNKNOWN, its

        rnav = _GuardNav(badge="领队效果", already_unlocked=True)
        rex = BoardExecutor(rnav, fast_path=True, dry_run=False)
        rex._camera_synced = True
        rex._exit_and_reenter_board = lambda: None  # type: ignore[method-assign]
        rex._pan_to_cell = lambda c, r: (500, 340)  # type: ignore[method-assign]
        self.assertFalse(rex._execute_reset_node(-2, 1))
        self.assertFalse(any("前往重置" in t or "确认重置" in t for t in rnav.taps))
        self.assertIn("面板·关闭节点卡", rnav.taps)

        # 5. _execute_unlock_node 即使误点到「已解锁」的异象限格，也不得 silently skip，必须触发归中重试
        unav = _GuardNav(badge="领队效果", already_unlocked=True)
        uex = BoardExecutor(unav, fast_path=True, dry_run=False)
        uex._camera_synced = True
        recenter_calls: list[int] = []
        uex._exit_and_reenter_board = lambda: recenter_calls.append(1)  # type: ignore[method-assign]
        uex._pan_to_cell = lambda c, r: (500, 340)  # type: ignore[method-assign]
        self.assertFalse(uex._execute_unlock_node(-5, -3))
        self.assertEqual(len(recenter_calls), 1)

        # 6. _pan_to_cell 目标超界 > 22px 时返回 None，绝不强行夹紧去盲点相邻格
        pnav = _GuardNav()
        pex = BoardExecutor(pnav, fast_path=True, dry_run=False)
        pex._camera_synced = True
        pex._drag_board = lambda dx, dy: (0.0, 0.0)  # type: ignore[method-assign]
        self.assertIsNone(pex._pan_to_cell(0, 6))  # 360 + 6*136 = 1176 >> 545+22

        # 7. _tap_cell_and_inspect 卡片未弹出时清空 _pre_card_cell；落点为空白真实帧时拒绝盲点
        enav = _GuardNav(card_open_on_tap=False)
        eex = BoardExecutor(enav, fast_path=True, dry_run=False)
        eex._camera_synced = True
        eex._pan_to_cell = lambda c, r: (500, 340)  # type: ignore[method-assign]
        eex._tap_cell_and_inspect(1, 0, "重置")
        self.assertIsNone(eex._pre_card_cell)
        self.assertIsNone(eex._pre_card_frame)

        # 真实非空背景帧（有彩带渐变 std > 5，但落点 (500, 340) 无节点圆形边缘 -> empty）拒绝盲点
        bg = np.full((720, 1280, 3), (235, 225, 230), dtype=np.uint8)
        bg[0:100, :] = (80, 80, 220)  # 拉高全局 std > 5，但中间 (500, 340) 纯净空白
        enav2 = _GuardNav()
        enav2._frame = bg
        eex2 = BoardExecutor(enav2, fast_path=True, dry_run=False)
        eex2._camera_synced = True
        eex2._pan_to_cell = lambda c, r: (500, 340)  # type: ignore[method-assign]
        out_items = eex2._tap_cell_and_inspect(1, 0, "重置")
        self.assertEqual(out_items, [])
        self.assertEqual(enav2.taps, [])
        self.assertFalse(eex2._camera_synced)

        # 8. _drag_board 模板匹配失败时不得盲加估算位移，必须标记 _camera_synced = False 并保持原点不变
        dnav = _GuardNav()
        # 前后两帧剧烈变化但无任何可匹配前景节点结构 -> _measure_board_shift 返回 None
        rng = np.random.default_rng(42)
        f_before = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
        f_after = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
        dnav._frame = f_before
        orig_look = dnav.look

        def _look_swap(**kw):
            res = orig_look(**kw)
            dnav._frame = f_after
            return res

        dnav.look = _look_swap  # type: ignore[method-assign]
        dex = BoardExecutor(dnav, fast_path=True, dry_run=False)
        dex._camera_synced = True
        dex._dismiss_node_card = lambda: None  # type: ignore[method-assign]
        before_origin = (dex.origin_x, dex.origin_y)
        shift = dex._drag_board(200.0, 0.0)
        self.assertEqual(shift, (0.0, 0.0))
        self.assertEqual((dex.origin_x, dex.origin_y), before_origin)
        self.assertFalse(dex._camera_synced)

        # 9. 全员 66 位成员名及别名零跨词误匹配（回归：Inugami Korone 不得因含 miko 被识别成 Sakura Miko）
        from holodreams_auto.board_optimizer import (
            HOLOMEM_ALIASES,
            canonical_member_name,
            compute_unlock_targets,
            member_branch,
            member_name_matches,
        )

        self.assertEqual(canonical_member_name("Inugami Korone"), "Inugami Korone")
        self.assertTrue(member_name_matches("成神沁音", "Inugami Korone"))
        self.assertFalse(member_name_matches("樱巫女", "Inugami Korone"))
        for n1 in HOLOMEM_ALIASES:
            self.assertEqual(canonical_member_name(n1), n1)
            self.assertIn(member_branch(n1), ("hololive", "hololive ID", "hololive EN", "DEV_IS"))
            for n2 in HOLOMEM_ALIASES:
                if n1 != n2:
                    self.assertFalse(member_name_matches(n1, n2), f"collision: {n1} vs {n2}")

        # 10. 路径解锁提速压缩：(-10,-2)/(-10,2)/(-5,±3) 等纯链末端一键连开，不再多点中间格
        mio_unlocks = [(-10, -2), (-10, -1), (-10, 0), (-10, 1), (-10, 2), (-9, -3), (-9, 0), (-9, 3), (-8, 0)]
        mio_kept = [(-8, -3), (-8, -1), (-8, 1), (-8, 3), (-7, -3), (-7, -2), (-7, -1), (-7, 1), (-7, 2), (-7, 3)]
        self.assertEqual(
            set(compute_unlock_targets(mio_unlocks, fast_path=True, kept_nodes=mio_kept + mio_unlocks)),
            {(-9, -3), (-9, 3), (-10, -2), (-10, 2)},
        )
        flare_unlocks = [(-10, -2), (-10, -1), (-10, 0), (-10, 1), (-10, 2), (-9, 0), (-9, 3), (-8, 0), (-8, 1), (-6, -3), (-6, 3), (-5, -3), (-5, 3)]
        flare_kept = [(-9, -3), (-8, -3), (-8, -1), (-8, 3), (-7, -3), (-7, -2), (-7, -1), (-7, 1), (-7, 2), (-7, 3)]
        self.assertEqual(
            set(compute_unlock_targets(flare_unlocks, fast_path=True, kept_nodes=flare_kept + flare_unlocks)),
            {(-8, 1), (-9, 3), (-5, -3), (-5, 3), (-10, -2), (-10, 2)},
        )

        # 11. 切人弹窗分支筛选提速：切往 hololive ID 成员时点击筛选下拉框直达，0 次滚动即可选中
        class _FilterSwitchNav:
            def __init__(self) -> None:
                self.stop = threading.Event()
                self.source = SimpleNamespace(size=(1280, 720))
                self.touch = SimpleNamespace(down=lambda *a: None, move=lambda *a: None, up=lambda *a: None, flush=lambda: None)
                self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                self.taps: list[str] = []
                self.scrolls = 0
                self.state = "board_jp"  # board_jp | switcher_all | dropdown | switcher_id | board_moona

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, _pt, label: str = "") -> None:
                self.taps.append(label)
                if label == "面板·切换成员":
                    self.state = "switcher_all"
                elif label.startswith("切人筛选框·"):
                    self.state = "dropdown"
                elif label == "切人筛选·hololive ID":
                    self.state = "switcher_id"
                elif label == "切换成员·决定":
                    self.state = "board_moona"

            def look(self, **_kw):
                if self.state == "board_jp":
                    return Screen.UNKNOWN, [
                        OcrItem(text="Holo成员面板", x=100, y=40, w=140, h=24),
                        OcrItem(text="时乃空", x=880, y=620, w=80, h=24),
                    ]
                if self.state == "switcher_all":
                    return Screen.UNKNOWN, [
                        OcrItem(text="全部", x=610, y=111, w=49, h=29),
                        OcrItem(text="萝卜子", x=418, y=385, w=58, h=21),
                        OcrItem(text="决定", x=905, y=578, w=70, h=28),
                    ]
                if self.state == "dropdown":
                    return Screen.UNKNOWN, [
                        OcrItem(text="全部", x=615, y=184, w=44, h=26),
                        OcrItem(text="hololive", x=596, y=261, w=80, h=21),
                        OcrItem(text="hololive ID", x=583, y=336, w=106, h=22),
                        OcrItem(text="hololive EN", x=580, y=410, w=112, h=22),
                        OcrItem(text="DEV_IS", x=601, y=484, w=71, h=24),
                    ]
                if self.state == "switcher_id":
                    return Screen.UNKNOWN, [
                        OcrItem(text="hololive ID", x=580, y=111, w=110, h=29),
                        OcrItem(text="Moona", x=420, y=380, w=80, h=24),
                        OcrItem(text="决定", x=905, y=578, w=70, h=28),
                    ]
                return Screen.UNKNOWN, [
                    OcrItem(text="Holo成员面板", x=100, y=40, w=140, h=24),
                    OcrItem(text="Moona Hoshinova", x=860, y=620, w=180, h=24),
                ]

        fsnav = _FilterSwitchNav()
        fsex = BoardExecutor(fsnav, fast_path=True, dry_run=False)
        fsex._exit_and_reenter_board = lambda: None  # type: ignore[method-assign]
        orig_scroll = fsex._scroll_switcher

        def _count_scroll(*a, **kw):
            fsnav.scrolls += 1
            return orig_scroll(*a, **kw)

        fsex._scroll_switcher = _count_scroll  # type: ignore[method-assign]
        fsex.recenter_member_board("Moona Hoshinova")
        self.assertEqual(fsnav.scrolls, 0)
        self.assertIn("切人筛选框·hololive ID", fsnav.taps)
        self.assertIn("切人筛选·hololive ID", fsnav.taps)
        self.assertIn("选中成员·Moona Hoshinova", fsnav.taps)

        # 12. 剪贴板解析兼容 Chrome 控制台拖选夹带的 [holodreams-auto] 前缀与 VM32:1 行尾标记
        from holodreams_auto.board_optimizer import load_board_plan_json_text

        dirty_paste = '[holodreams-auto] 面板JSON: {"version":2,"members":[{"member":"Ookami Mio","reset_nodes":[[1,0], VM32:1 [2,0]],"unlock_nodes":[[0,1]],"target_unlocked":[[0,1]]}]}\n'
        parsed_dirty = load_board_plan_json_text(dirty_paste)
        self.assertEqual(len(parsed_dirty.members), 1)
        self.assertEqual(parsed_dirty.members[0].member, "Ookami Mio")
        self.assertEqual(parsed_dirty.members[0].reset_nodes, [(1, 0), (2, 0)])

        # 13. 交互式面板画布数据模型与 GUI 渲染/编辑联动
        import tempfile
        from pathlib import Path
        from unittest import mock
        from holodreams_auto.board_optimizer import (
            MemberBoardPlan,
            STANDARD_BOARD_CELLS,
            get_board_node_state,
            set_board_node_state,
        )
        from holodreams_auto.config import Config, save_config
        from holodreams_auto.gui import HoloDreamsApp

        self.assertEqual(len(STANDARD_BOARD_CELLS), 156)
        ep = MemberBoardPlan(member="Ookami Mio", reset_nodes=[(0, 5)], unlock_nodes=[(-10, -2)], target_unlocked=[(-10, -2), (-1, 0)])
        self.assertEqual(get_board_node_state(ep, (0, 0)), "origin")
        self.assertEqual(set_board_node_state(ep, (0, 0), "reset"), "origin")
        self.assertEqual(set_board_node_state(ep, (0, 4), "cycle"), "unlock")
        self.assertIn((0, 4), ep.unlock_nodes)
        self.assertIn((0, 4), ep.target_unlocked)
        self.assertEqual(set_board_node_state(ep, (0, 4), "cycle"), "kept")
        self.assertNotIn((0, 4), ep.unlock_nodes)
        self.assertIn((0, 4), ep.target_unlocked)
        self.assertEqual(set_board_node_state(ep, (0, 4), "cycle"), "reset")
        self.assertIn((0, 4), ep.reset_nodes)
        self.assertNotIn((0, 4), ep.target_unlocked)
        self.assertEqual(set_board_node_state(ep, (0, 4), "cycle"), "locked")
        self.assertNotIn((0, 4), ep.reset_nodes)

        with tempfile.TemporaryDirectory() as td:
            cfg_p = Path(td) / "cfg.yaml"
            st_p = Path(td) / "gui_state.json"
            save_config(Config(), cfg_p)
            with mock.patch("holodreams_auto.gui.GUI_STATE_FILE", st_p):
                app = HoloDreamsApp(str(cfg_p))
                try:
                    app._board_plans = [
                        ep,
                        MemberBoardPlan(member="Shiranui Flare", reset_nodes=[], unlock_nodes=[(-5, -3)], target_unlocked=[(-5, -3)]),
                    ]
                    app._refresh_board_plan_list()
                    self.assertGreaterEqual(len(app._board_canvas_node_pos), 156)
                    app._board_step_member(1)
                    self.assertEqual(app._board_selected_idx, 1)
                    app._apply_board_cell_edit((-10, 2), "unlock")
                    self.assertIn((-10, 2), app._board_plans[1].unlock_nodes)
                    app._board_clear_plans()
                    self.assertEqual(len(app._board_plans), 0)
                finally:
                    app.destroy()

        # 14. 象限聚类最近邻排序 + 双指缩小 0.36x 中心头像多尺度直点
        from holodreams_auto.board_optimizer import order_board_targets_nearest

        miko_roots = [(0, 6), (-8, 0), (-7, 1), (0, -13), (-1, -12), (1, -12), (-1, -14), (1, -14), (-7, -10), (-9, -8)]
        ordered_miko = order_board_targets_nearest(miko_roots, preserve_prereq_order=False)
        self.assertEqual(set(ordered_miko), set(miko_roots))
        # 验证同一上方红区的 7 个格连续相邻访问（不再中途跳回左翼或下绿）
        top_indices = [i for i, p in enumerate(ordered_miko) if p[1] <= -8]
        self.assertEqual(max(top_indices) - min(top_indices) + 1, len(top_indices))

        # 解锁顺序保前置：(-8, 0) 必须排在 (-8, -1) 和 (-8, 1) 之前
        ordered_ina = order_board_targets_nearest([(-8, -1), (-8, 1), (-7, -1), (-8, 0)], preserve_prereq_order=True)
        self.assertLess(ordered_ina.index((-8, 0)), ordered_ina.index((-8, -1)))
        self.assertLess(ordered_ina.index((-8, 0)), ordered_ina.index((-8, 1)))

        # 双指缩小 0.36x 定位测试：在合成 0.36x 帧中准确识别中心头像并算出 (-9, -3) 坐标
        tpl = np.zeros((88, 88, 3), dtype=np.uint8)
        cv2.rectangle(tpl, (4, 4), (83, 83), (220, 120, 60), 3)
        cv2.circle(tpl, (44, 44), 26, (60, 180, 240), -1)
        cv2.line(tpl, (18, 22), (70, 66), (250, 250, 250), 4)
        zoomed_frame = np.full((720, 1280, 3), (230, 220, 235), dtype=np.uint8)
        scaled_tpl = cv2.resize(tpl, (32, 32), interpolation=cv2.INTER_AREA)  # 88 * 0.36 ≈ 32
        ox_z, oy_z = 700, 407
        zoomed_frame[oy_z - 16 : oy_z + 16, ox_z - 16 : ox_z + 16] = scaled_tpl
        znav = _GuardNav()
        znav.source = SimpleNamespace(size=(1280, 720), grab=lambda: (zoomed_frame, 0.0))
        zex = BoardExecutor(znav, fast_path=True, dry_run=True)
        zex._origin_template = tpl
        zex._dismiss_node_card = lambda: None  # type: ignore[method-assign]
        zpt = zex._pinch_zoom_locate_cell(-9, -3)
        self.assertIsNotNone(zpt)
        assert zpt is not None
        self.assertLess(abs(zpt[0] - (ox_z - 9 * 136 * 0.36)), 8)
        self.assertLess(abs(zpt[1] - (oy_z - 3 * 136 * 0.36)), 8)

        # 双指缩小匹配失败时必须强制将 _camera_synced 置 False，防止在缩小态上继续按 1.0x 平移
        blank_frame = np.full((720, 1280, 3), 230, dtype=np.uint8)
        znav.source = SimpleNamespace(size=(1280, 720), grab=lambda: (blank_frame, 0.0))
        zex._camera_synced = True
        self.assertIsNone(zex._pinch_zoom_locate_cell(-9, -3))
        self.assertFalse(zex._camera_synced)

        # 15. 剩余点数提取/对比校验 + 连结卡 JSON 序列化 + SSRF 域名白名单 + 缩略图匹配
        from holodreams_auto.board_optimizer import (
            BOARD_CONNECT_GRID_ROI,
            HOLODORI_BROWSER_EXTRACTOR_JS,
            HOLOMEM_CHAR_ID,
            ConnectCardSlot,
            fetch_connect_card_thumb,
            match_connect_card_in_frame,
        )

        self.assertIn("bo-board-pts", HOLODORI_BROWSER_EXTRACTOR_JS)
        self.assertIn("board-socket-card", HOLODORI_BROWSER_EXTRACTOR_JS)
        self.assertEqual(HOLOMEM_CHAR_ID.get("00014"), "Ookami Mio")
        self.assertEqual(HOLOMEM_CHAR_ID.get("04003"), "Ninomae Ina'nis")

        cc_plan = MemberBoardPlan.from_dict(
            {
                "member": "Himemori Luna",
                "reset_nodes": [],
                "unlock_nodes": [(1, 0)],
                "points_spent": 250,
                "points_total": 361,
                "connect_cards": [
                    {
                        "slot": [0, -7],
                        "card_id": "00014-5-uniq-0013-00",
                        "card_name": "放松消融的nightscape",
                        "rarity": 5,
                        "bloom": 5,
                        "card_url": "https://cdn.holodori.dev/assets/assetbundles/img_card_thumb_00014-5-uniq-0013-00/img_card_thumb_00014-5-uniq-0013-00.webp",
                    }
                ],
            }
        )
        self.assertEqual(cc_plan.expected_points_remaining(), 111)
        self.assertEqual(len(cc_plan.connect_cards), 1)
        self.assertEqual(cc_plan.connect_cards[0].resolved_owner(), "Ookami Mio")
        roundtrip = MemberBoardPlan.from_dict(cc_plan.to_dict())
        self.assertEqual(roundtrip.expected_points_remaining(), 111)
        self.assertEqual(roundtrip.connect_cards[0].card_id, "00014-5-uniq-0013-00")

        # SSRF 白名单：拒绝非官方 CDN 地址
        bad_slot = ConnectCardSlot(col=7, row=0, card_id="", card_url="http://127.0.0.1:8080/evil.png")
        self.assertIsNone(fetch_connect_card_thumb(bad_slot))

        # 剩余点数 OCR 读取与比对校验
        pts_nav = _GuardNav()
        pts_items = [
            OcrItem(915, 40, 33, 28, "111"),
            OcrItem(1080, 40, 60, 28, "2.3M"),
            OcrItem(934, 660, 62, 28, "解锁数"),
            OcrItem(1022, 652, 65, 46, "67"),
        ]
        pts_nav.look = lambda still_ok=False: (Screen.UNKNOWN, pts_items)  # type: ignore[method-assign]
        pts_ex = BoardExecutor(pts_nav, fast_path=True, dry_run=True)
        pts_ex._dismiss_node_card = lambda: None  # type: ignore[method-assign]
        res_match = pts_ex._verify_member_points(cc_plan)
        self.assertEqual(res_match["game_points_remaining"], 111)
        self.assertTrue(res_match["points_match"])
        self.assertEqual(res_match["game_unlocked"], 67)

        # 连结卡缩略图去遮挡中心裁剪匹配（用带空间纹理的模拟卡面，贴合真实插画特征）
        rng2 = np.random.default_rng(7)
        card_art = cv2.GaussianBlur(rng2.integers(20, 240, size=(200, 200, 3), dtype=np.uint8), (15, 15), 0)
        cv2.circle(card_art, (95, 95), 55, (60, 140, 230), -1)
        cv2.rectangle(card_art, (40, 120), (150, 175), (220, 90, 160), -1)
        picker_frame = np.full((720, 1280, 3), 240, dtype=np.uint8)
        slot_im = cv2.resize(card_art, (84, 84), interpolation=cv2.INTER_AREA)
        # 放到 (910, 370) 并故意覆盖右上角小头像与底部色带，验证去遮挡匹配仍高分命中
        picker_frame[370 : 370 + 84, 910 : 910 + 84] = slot_im
        picker_frame[370 : 370 + 20, 910 + 62 : 910 + 84] = (20, 20, 220)
        picker_frame[370 + 70 : 370 + 84, 910 : 910 + 84] = (240, 200, 40)
        hit_cc = match_connect_card_in_frame(picker_frame, card_art, BOARD_CONNECT_GRID_ROI)
        self.assertIsNotNone(hit_cc)
        assert hit_cc is not None
        self.assertGreater(hit_cc[0], 0.90)
        self.assertLess(abs(hit_cc[1] - 952), 6)
        self.assertLess(abs(hit_cc[2] - 412), 6)

        # 16. 个位数 OCR rec-only 精读兜底 + 余点一致快速跳过 + 棋盘槽位 10ms 预检免点开
        # (a) 模拟全帧 OCR 漏检个位数 '2'，通过 _rapid(use_det=False, use_rec=True) 精读成功
        digit_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        cv2.putText(digit_frame, "2", (905, 68), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        cv2.putText(digit_frame, "6", (1040, 688), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        dnav = _GuardNav()
        dnav._frame = digit_frame
        dnav.ocr = SimpleNamespace(
            read=lambda _img: [],
            _rapid=lambda img, use_det=True, use_cls=True, use_rec=True: (
                ([("2", 0.99)], None) if img.shape[0] < 180 else ([("6", 0.99)], None)
            ),
        )
        dex = BoardExecutor(dnav, fast_path=True, dry_run=True, skip_if_matched=True)
        self.assertEqual(dex._current_remaining_points([]), 2)
        self.assertEqual(dex._current_unlocked_count([]), 2)  # mock returns '2' when height < 180

        # (b) expected_unlocked_count_range 与 skip_if_matched 快速跳过
        skip_plan = MemberBoardPlan(
            member="Usada Pekora",
            reset_nodes=[(1, 0)],
            unlock_nodes=[(2, 0)],
            target_unlocked=[(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0)],
            points_remaining=104,
        )
        self.assertEqual(skip_plan.expected_unlocked_count_range(), (6, 7))
        snav = _GuardNav()
        sitems = [OcrItem(910, 40, 40, 28, "104"), OcrItem(934, 660, 62, 28, "解锁数"), OcrItem(1022, 652, 40, 40, "7")]
        snav.look = lambda still_ok=False: (Screen.UNKNOWN, sitems)  # type: ignore[method-assign]
        sex = BoardExecutor(snav, fast_path=True, dry_run=True, skip_if_matched=True)
        self.assertTrue(sex._should_skip_member_nodes(skip_plan))
        # 余点不一致时绝不跳过
        sitems_diff = [OcrItem(910, 40, 40, 28, "99"), OcrItem(934, 660, 62, 28, "解锁数"), OcrItem(1022, 652, 40, 40, "7")]
        snav.look = lambda still_ok=False: (Screen.UNKNOWN, sitems_diff)  # type: ignore[method-assign]
        self.assertFalse(sex._should_skip_member_nodes(skip_plan))

        # (c) 连结卡棋盘槽位 10ms 预检：中心 (0,0) 已装备目标卡时，不触发任何点击直接返回 True
        pre_frame = np.full((720, 1280, 3), 235, dtype=np.uint8)
        slot_108 = cv2.resize(card_art, (108, 108), interpolation=cv2.INTER_AREA)
        pre_frame[360 - 54 : 360 + 54, 640 - 54 : 640 + 54] = slot_108
        pnav = _GuardNav()
        pnav._frame = pre_frame
        pnav.source = SimpleNamespace(size=(1280, 720), grab=lambda: (pre_frame, 0.0))
        pex = BoardExecutor(pnav, fast_path=True, dry_run=False, equip_connect_cards=True)
        pex._camera_synced = True
        pex.origin_x, pex.origin_y = 640.0, 360.0
        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "00014-5-uniq-0013-00.png"
            cv2.imwrite(str(cpath), card_art)
            from unittest import mock

            with mock.patch("holodreams_auto.board_optimizer.fetch_connect_card_thumb", return_value=card_art):
                ok_pre = pex._execute_connect_card(ConnectCardSlot(col=0, row=0, card_id="00014-5-uniq-0013-00"))
        self.assertTrue(ok_pre)
        self.assertEqual(pnav.taps, [])

    def test_security_and_stability_audit_fixes(self) -> None:
        import io
        import json
        import subprocess
        import tempfile
        import threading
        from pathlib import Path
        from types import SimpleNamespace
        from unittest import mock

        import requests

        from holodreams_auto import cli, notify
        from holodreams_auto.agent import server as agent_server
        from holodreams_auto.config import (
            AutoTuneParams,
            Config,
            DeviceConfig,
            NotifyConfig,
            save_config,
            sync_config_aliases,
        )
        from holodreams_auto.device import adb, mumu_ipc, pc_win32
        from holodreams_auto.device.minitouch import MinitouchTouch
        from holodreams_auto.profiles import ProfileError, ProfileManager, is_valid_profile_id
        from holodreams_auto.records import PlayResult, RecordStore
        from holodreams_auto.result_reader import ResultCounts
        from holodreams_auto.runner import Runner

        # P0-1: profiles.py 路径遍历拦截与原子写入
        self.assertTrue(is_valid_profile_id("default"))
        self.assertTrue(is_valid_profile_id("p_20261129_01"))
        self.assertFalse(is_valid_profile_id("../outside"))
        self.assertFalse(is_valid_profile_id("C:/Windows"))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            victim = root / "victim_dir"
            victim.mkdir()
            (victim / "keep.txt").write_text("safe", encoding="utf-8")
            idx_path = root / "data" / "profiles.json"
            idx_path.parent.mkdir(parents=True, exist_ok=True)
            idx_path.write_text(
                json.dumps(
                    {
                        "active": "../../victim_dir",
                        "profiles": [
                            {"id": "default", "name": "默认配置"},
                            {"id": "../../victim_dir", "name": "恶意路径"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            pm = ProfileManager(
                default_config_path=root / "config.yaml",
                default_gui_state_path=root / "data" / "gui_state.json",
                index_path=idx_path,
                profiles_dir=root / "data" / "profiles",
            )
            # _load_raw 自动丢弃非法 ID
            self.assertEqual([p.id for p in pm.list_profiles()], ["default"])
            self.assertEqual(pm.active_profile().id, "default")
            with self.assertRaises(ProfileError):
                pm._paths_for("../../victim_dir")
            self.assertTrue((victim / "keep.txt").exists())

        # P0-2 & P2-11a: adb.py 包名注入拦截 + connect 文本错误检测
        self.assertEqual(adb.validate_package_name("game.qualiarts.hololive.dreams.com"), "game.qualiarts.hololive.dreams.com")
        for bad_pkg in ("com.foo; rm -rf /", "badpkg", "com.a$(id)", "com.a b"):
            with self.assertRaises(ValueError):
                adb.validate_package_name(bad_pkg)
        with mock.patch("holodreams_auto.device.adb.CONNECT_RETRY_S", 0.0):
            fake_cp = subprocess.CompletedProcess(
                args=["adb", "connect", "127.0.0.1:16384"],
                returncode=0,
                stdout=b"unable to connect to 127.0.0.1:16384: Connection refused\n",
                stderr=b"",
            )
            with mock.patch("holodreams_auto.device.adb.subprocess.run", return_value=fake_cp):
                with self.assertRaises(adb.AdbError):
                    adb.connect("adb", "127.0.0.1:16384", 5.0)

        # P0-3: pc_win32.py steam_app_id 注入拦截与 restart_pc_app 误杀拦截
        bad_pc_cfg = DeviceConfig(backend="pc", steam_app_id="4282500 & calc.exe", pc_exe_path="")
        with mock.patch("holodreams_auto.device.pc_win32.find_game_hwnd", return_value=0):
            with self.assertRaises(ValueError):
                pc_win32.start_pc_app(bad_pc_cfg)
        safe_pc_cfg = DeviceConfig(backend="pc", steam_app_id="4282500")
        with (
            mock.patch("holodreams_auto.device.pc_win32.find_game_hwnd", return_value=12345),
            mock.patch("holodreams_auto.device.pc_win32._is_safe_to_kill_game_hwnd", return_value=False),
            mock.patch("holodreams_auto.device.pc_win32.subprocess.run") as m_kill,
            mock.patch("holodreams_auto.device.pc_win32.start_pc_app") as m_start,
        ):
            # 模拟 GetWindowThreadProcessId 返回非 0 PID
            def _fake_pid(_hwnd, ptr):
                ptr._obj.value = 99999
                return 1

            with mock.patch("ctypes.windll.user32.GetWindowThreadProcessId", side_effect=_fake_pid):
                pc_win32.restart_pc_app(safe_pc_cfg)
            m_kill.assert_not_called()
            m_start.assert_not_called()

        # P0-4: notify.py 凭据脱敏、Bark safe=""、ntfy RFC2047 ASCII Header、协议校验 + agent stdin payload
        secret_key = "SCT999999SECRETKEY"
        with mock.patch(
            "holodreams_auto.notify.requests.post",
            side_effect=requests.ConnectionError(f"Failed to connect to https://sctapi.ftqq.com/{secret_key}.send?x=1"),
        ):
            with self.assertRaises(notify.NotifyError) as cm:
                notify.send(NotifyConfig(channel="serverchan", target=secret_key), "done", "测试", "内容")
            self.assertNotIn(secret_key, str(cm.exception))
            self.assertIn("https://sctapi.ftqq.com/***", str(cm.exception))

        with mock.patch("holodreams_auto.notify.requests.get") as m_get:
            m_get.return_value = SimpleNamespace(status_code=200)
            notify.send(NotifyConfig(channel="bark", target="MyBarkKey"), "done", "A/B", "1/2")
            called_url = m_get.call_args[0][0]
            self.assertIn("%2F", called_url)
            self.assertNotIn("A/B", called_url)

        with mock.patch("holodreams_auto.notify.requests.post") as m_post:
            m_post.return_value = SimpleNamespace(status_code=200)
            notify.send(NotifyConfig(channel="ntfy", target="my_topic"), "done", "中文标题", "正文")
            hdr_title = m_post.call_args.kwargs["headers"]["Title"]
            self.assertIsInstance(hdr_title, str)
            hdr_title.encode("ascii")
            self.assertTrue(hdr_title.startswith("=?UTF-8?B?"))

        with self.assertRaises(notify.NotifyError):
            notify.send(NotifyConfig(channel="webhook", target="file:///etc/passwd"), "done", "T", "B")
        with self.assertRaises(notify.NotifyError):
            notify.send(NotifyConfig(channel="serverchan", target="../evil"), "done", "T", "B")

        # agent/server.py 改用 stdin 传递 payload 而非 argv
        captured_cmd: list[str] = []
        written_stdin: list[str] = []

        class _FakeProc:
            def __init__(self, cmd, **_kw) -> None:
                captured_cmd.extend(cmd)
                self.stdin = SimpleNamespace(write=lambda s: written_stdin.append(s), flush=lambda: None)
                self.stdout = io.StringIO("")
                self._rc = 0

            def poll(self):
                return self._rc

            def wait(self, timeout=None):
                return self._rc

        with mock.patch("holodreams_auto.agent.server.subprocess.Popen", side_effect=_FakeProc):
            rc = agent_server._run_subprocess({"task": "records", "attach": {"notify_target": "TOP_SECRET_KEY"}, "controller": {}}, lambda: False)
        self.assertEqual(rc, 0)
        self.assertIn("--stdin-payload", captured_cmd)
        self.assertFalse(any("TOP_SECRET_KEY" in a for a in captured_cmd))
        self.assertTrue(any("TOP_SECRET_KEY" in s for s in written_stdin))

        # cli._agent_run 支持 --stdin-payload
        with (
            mock.patch.object(cli.sys, "stdin", io.StringIO(json.dumps({"task": "records", "attach": {}, "controller": {}}) + "\n")),
            mock.patch.object(cli, "_main", return_value=0) as m_cli_main,
        ):
            self.assertEqual(cli._agent_run(["--stdin-payload"]), 0)
            m_cli_main.assert_called_once()

        # P1-5 & P1-6 & P1-8d: AutoTune 持久化、NotifyError 不崩任务、Humanizer.after_play 接入
        with tempfile.TemporaryDirectory() as td:
            store = RecordStore(td)
            cfg = Config()
            cfg.loop.runs = 2
            cfg.play.autotune = AutoTuneParams(enabled=True, min_samples=10, gain_ms=10.0, max_step_ms=3.0)
            cfg.play.humanize.enabled = True
            cfg.play.humanize.rest_every_plays = 1
            cfg.play.humanize.rest_min_s = 1.0
            cfg.play.humanize.rest_max_s = 1.0
            cfg.play.humanize.rare_rest_chance = 0.0
            cfg.notify = NotifyConfig(channel="webhook", target="https://example.com/hook", events="done,error")

            class _MiniNav:
                last_auto_live = False
                last_event_rewards = None

                def ensure_in_game(self):
                    pass

                def start_live(self, **_kw):
                    return ("Test Song", "expert", 26), 1

                def read_result(self):
                    return ResultCounts(
                        counts={"perfect": 400, "great": 50, "good": 0, "bad": 0, "miss": 0},
                        fast={"perfect": 12, "great": 16, "good": 0},
                        slow={"perfect": 2, "great": 4, "good": 0},
                        score=2000000,
                    )

                def leave_result(self):
                    pass

            class _MiniSession:
                offset_ms = 0.0
                learned_offset_ms = 0.0

                def play(self, stop=None):
                    return SimpleNamespace(stats=SimpleNamespace(max_late_ms=1.2, sent=100))

            r = Runner(cfg, _MiniNav(), _MiniSession(), store)  # type: ignore[arg-type]
            slept: list[float] = []
            r._sleep = lambda s: slept.append(s)  # type: ignore[method-assign]
            self.assertEqual(r.run(), 2)
            self.assertNotEqual(store.learned_offset_ms, 0.0)
            reloaded_store = RecordStore(td)
            self.assertEqual(reloaded_store.learned_offset_ms, store.learned_offset_ms)
            hist = reloaded_store.history(limit=10)
            self.assertEqual(len(hist), 2)
            self.assertEqual(hist[0].learned_offset_ms, hist[0].learned_offset_ms)
            self.assertNotEqual(hist[0].learned_offset_ms, 0.0)
            # 2 局之间触发了 1 次拟人化休息
            self.assertEqual(slept, [1.0])

            # NotifyError 不会令 _notify_safe 抛异常，且 events 不包含时跳过推送
            with mock.patch("holodreams_auto.runner.notify.send", side_effect=notify.NotifyError("net down")):
                r._notify_safe("done", "T", "B")
            self.assertTrue(r.notified)
            r.notified = False
            cfg.notify.events = "error"
            with mock.patch("holodreams_auto.runner.notify.send") as m_ns:
                r._notify_safe("done", "T", "B")
            m_ns.assert_not_called()
            self.assertFalse(r.notified)

        # P1-6 & P1-7: cli._main 跳过非任务命令的 task_end；-p <方案> gui 不破坏默认配置路径
        with tempfile.TemporaryDirectory() as td:
            cfg_p = Path(td) / "config.yaml"
            cfg_n = Config()
            cfg_n.notify = NotifyConfig(channel="webhook", target="https://example.com/h", events="done,error")
            save_config(cfg_n, cfg_p)
            with (
                mock.patch("holodreams_auto.notify.task_end") as m_te,
                mock.patch("holodreams_auto.gui.launch_gui", return_value=0) as m_gui,
            ):
                rc_gui = cli._main(["-c", str(cfg_p), "-p", "custom_prof", "gui"])
                self.assertEqual(rc_gui, 0)
                m_gui.assert_called_once_with(str(cfg_p), profile="custom_prof")
                m_te.assert_not_called()

        # P1-8: autotune 双向同步、vision 重置 auto_live、records.history 跳过坏行
        cfg_sync = Config()
        cfg_sync.autotune.enabled = False
        cfg_sync.game.play_method = "vision"
        cfg_sync.loop.auto_live = True
        sync_config_aliases(cfg_sync)
        self.assertFalse(cfg_sync.play.autotune.enabled)
        self.assertIs(cfg_sync.autotune, cfg_sync.play.autotune)
        self.assertFalse(cfg_sync.loop.auto_live)

        with tempfile.TemporaryDirectory() as td:
            st = RecordStore(td)
            st.append(PlayResult(title="Song1", counts=ResultCounts()))
            with st.records_path.open("a", encoding="utf-8") as f:
                f.write("{corrupted json line\n")
            st.append(PlayResult(title="Song2", counts=ResultCounts()))
            items = st.history(limit=10)
            self.assertEqual([x.title for x in items], ["Song1", "Song2"])

        # P2-9: mumu_ipc.connect 异常回滚 _refs，_query_size 拦截 0x0
        fake_dll = SimpleNamespace(
            nemu_connect=lambda _d, _i: 77,
            nemu_disconnect=mock.Mock(),
            nemu_get_display_id=lambda _h, _p, _a: 0,
            nemu_capture_display=lambda _h, _d, _n, wp, hp, _b: 0,  # w=0, h=0
        )
        with (
            mock.patch.object(mumu_ipc, "resolve_mumu_dir", return_value="C:/FakeMuMu"),
            mock.patch.object(mumu_ipc, "find_dll", return_value="C:/FakeMuMu/ipc.dll"),
            mock.patch.object(mumu_ipc, "_load_dll", return_value=fake_dll),
        ):
            mumu_ipc._refs.pop(("C:/FakeMuMu", 99), None)
            ipc = mumu_ipc.MuMuIpc("C:/FakeMuMu", 99)
            with self.assertRaises(mumu_ipc.MuMuIpcError):
                ipc.connect()
            self.assertNotIn(("C:/FakeMuMu", 99), mumu_ipc._refs)
            fake_dll.nemu_disconnect.assert_called_once_with(77)

        # P2-11: minitouch._spawn 握手失败时回收 _proc
        with (
            mock.patch("holodreams_auto.device.minitouch.adb_path", return_value="adb"),
            mock.patch("holodreams_auto.device.minitouch.adb_serial", return_value="127.0.0.1:16384"),
        ):
            mt = MinitouchTouch(DeviceConfig(), (1280, 720))
        killed_flag = {"killed": False, "waited": False}

        class _BadMiniProc:
            stdin = SimpleNamespace(close=lambda: None)
            stderr = io.BytesIO(b"garbage\n")

            def kill(self):
                killed_flag["killed"] = True

            def wait(self, timeout=None):
                killed_flag["waited"] = True
                return 1

        with (
            mock.patch.object(mt, "_kill_server"),
            mock.patch("holodreams_auto.device.minitouch.subprocess.Popen", return_value=_BadMiniProc()),
        ):
            with self.assertRaises(RuntimeError):
                mt._spawn()
        self.assertTrue(killed_flag["killed"])
        self.assertTrue(killed_flag["waited"])
        self.assertIsNone(mt._proc)

        # P2-12: requirements.txt 与 pyproject.toml 包含 customtkinter 和 Pillow
        req_txt = (Path(__file__).resolve().parents[1] / "requirements.txt").read_text(encoding="utf-8")
        pyproj_txt = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
        for dep in ("customtkinter", "Pillow"):
            self.assertIn(dep, req_txt)
            self.assertIn(dep, pyproj_txt)

    def test_multi_party_room_and_leader_bounce(self) -> None:
        import cv2
        from holodreams_auto.commands import check_run_config
        from holodreams_auto.config import LIVE_MODES, Config
        from holodreams_auto.gui import LIVE_MODE_LABELS, HoloDreamsApp
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen, classify
        from holodreams_auto.result_reader import OcrItem

        self.assertIn("multi_party", LIVE_MODES)
        self.assertEqual(LIVE_MODE_LABELS.get("共同演出 · 组排房间 (PARTY)"), "multi_party")

        # 1. 画面分类：多人等候室（含无「匹配中」的私密房）→ MULTI_MATCHING；领队切换页（含「小队总分」）→ MULTI_LEADER_SELECT（不误判为 UNIT_CONFIRM）
        room_items = [
            OcrItem(95, 25, 110, 26, "共同演出"),
            OcrItem(95, 58, 150, 32, "多人等候室"),
            OcrItem(820, 355, 90, 28, "Waiting."),
            OcrItem(550, 655, 80, 32, "解锁"),
            OcrItem(720, 655, 80, 32, "邀请"),
        ]
        self.assertIs(classify(room_items), Screen.MULTI_MATCHING)

        # 1b. 打完回到房间「等待房主」状态（无 Waiting. / 无 匹配中）也识别为 MULTI_MATCHING，且组排模式绝不把右上角 (1224,56) 退房箭头误判为浮层蓝叉
        wait_host_items = [
            OcrItem(95, 25, 110, 26, "共同演出"),
            OcrItem(520, 32, 180, 28, "等待房主开始"),
            OcrItem(550, 655, 80, 32, "锁定"),
            OcrItem(720, 655, 80, 32, "邀请"),
        ]
        self.assertIs(classify(wait_host_items), Screen.MULTI_MATCHING)

        fake_room_frame = np.full((720, 1280, 3), 240, dtype=np.uint8)
        cv2.circle(fake_room_frame, (1224, 56), 24, (245, 200, 40), 5)
        cv2.line(fake_room_frame, (1214, 56), (1234, 56), (245, 200, 40), 4)
        cfg_guard = Config()
        cfg_guard.game.live_mode = "multi_party"
        guard_nav = GameNavigator(cfg_guard, source=None, touch=None, ocr=None)
        guard_nav._frame = fake_room_frame
        guard_nav.last_screen = Screen.UNKNOWN
        guard_nav._items = []
        self.assertIsNone(guard_nav._detect_modal_close())

        leader_items = [
            OcrItem(460, 32, 340, 30, "将自动应用所选领队的首个队伍"),
            OcrItem(220, 108, 60, 24, "推荐"),
            OcrItem(220, 360, 90, 24, "评定范围"),
            OcrItem(650, 502, 95, 24, "当前选择"),
            OcrItem(880, 548, 90, 24, "小队总分"),
            OcrItem(795, 636, 80, 32, "取消"),
            OcrItem(1018, 636, 80, 32, "决定"),
        ]
        self.assertIs(classify(leader_items), Screen.MULTI_LEADER_SELECT)

        # 2. 组排选曲直接点当前曲目（不点 Pickup）→ 难度页自动重切其他领队再切回原领队 → 返回难度
        diff_items = [
            OcrItem(560, 22, 160, 28, "正在选择难度"),
            OcrItem(300, 95, 260, 30, "We are GAMERS !!!!"),
            OcrItem(1195, 42, 48, 34, "28"),
            OcrItem(34, 595, 42, 22, "领队"),
            OcrItem(170, 642, 95, 26, "不可AUTO"),
            OcrItem(950, 622, 45, 26, "26"),
            OcrItem(940, 660, 70, 22, "EXPERT"),
            OcrItem(1100, 640, 80, 30, "决定"),
        ]
        song_items = [
            OcrItem(910, 622, 90, 28, "Pickup"),
            OcrItem(710, 622, 95, 28, "系统生成"),
            OcrItem(1110, 622, 80, 28, "决定"),
            OcrItem(1195, 42, 48, 34, "19"),
        ]
        leader_items_2 = [
            OcrItem(460, 32, 340, 30, "将自动应用所选领队的首个队伍"),
            OcrItem(240, 250, 95, 24, "当前选择"),
            OcrItem(880, 548, 90, 24, "小队总分"),
            OcrItem(795, 636, 80, 32, "取消"),
            OcrItem(1018, 636, 80, 32, "决定"),
        ]

        class _PartyNav(GameNavigator):
            def __init__(self, cfg: Config) -> None:
                super().__init__(cfg, source=None, touch=None, ocr=None)
                self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                self._seq = [
                    (Screen.MULTI_MATCHING, room_items),
                    (Screen.MULTI_SONG_SELECT, song_items),
                    (Screen.MULTI_DIFFICULTY, diff_items),
                    (Screen.MULTI_LEADER_SELECT, leader_items),
                    (Screen.MULTI_DIFFICULTY, diff_items),
                    (Screen.MULTI_LEADER_SELECT, leader_items_2),
                    (Screen.MULTI_DIFFICULTY, diff_items),
                ]
                self._idx = 0
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def look(self, still_ok: bool = False):
                cur = self._seq[min(self._idx, len(self._seq) - 1)]
                self._idx += 1
                self.last_screen, self._items = cur
                return cur

            def tap(self, point, label: str = "") -> None:
                self.taps.append(((int(point[0]), int(point[1])), label))

            def lb_status(self):
                return 0, None

        cfg = Config()
        cfg.game.live_mode = "multi_party"
        cfg.loop.multi_pickup = True
        cfg.loop.multi_reselect_leader = True
        nav = _PartyNav(cfg)
        title, diff, lv = nav.ensure_unit_confirm(difficulty="expert", live_mode="multi_party")
        self.assertEqual(title, "We are GAMERS !!!!")
        self.assertEqual(diff, "expert")
        self.assertEqual(lv, 26)
        labels = [lbl for _, lbl in nav.taps]
        # 组排选曲绝不点 Pickup，直接确认当前曲目
        self.assertFalse(any("Pickup" in lbl for lbl in labels))
        self.assertIn("组排选曲·决定当前曲目", labels)
        # 完整执行两轮领队切换（其他领队 -> 决定 -> 原领队 -> 决定）
        self.assertIn("领队重切·选中其他领队", labels)
        self.assertIn("领队重切·确认其他领队", labels)
        self.assertIn("领队重切·切回原领队", labels)
        self.assertIn("领队重切·确认切回原领队", labels)
        # 验证切回原领队的点击坐标回到原「当前选择」头像中心 (698, 470 附近)
        restore_pt = next(pt for pt, lbl in nav.taps if lbl == "领队重切·切回原领队")
        self.assertLess(abs(restore_pt[0] - 698), 8)
        self.assertLess(abs(restore_pt[1] - 470), 8)

        # 3. 组排模式 0 能量不抛 LbExhausted，持续循环；结算直回多人等候室即视为离开结算
        self.assertEqual(nav.set_boost_cost(3, allow_zero_continue=True), 0)
        self.assertEqual(nav.set_boost_cost("auto", allow_zero_continue=True), 0)
        nav._seq = [(Screen.MULTI_MATCHING, room_items)]
        nav._idx = 0
        self.assertIs(nav.leave_result(timeout_s=5.0), Screen.MULTI_MATCHING)

        # 4. 配置校验与 GUI 参数拼装
        cfg_ok = Config()
        cfg_ok.game.live_mode = "multi_party"
        cfg_ok.game.lb_cost = 0
        cfg_ok.loop.clear_boost = True
        check_run_config(cfg_ok)
        args = HoloDreamsApp._assemble_live_args(
            difficulty="expert",
            live_mode="multi_party",
            song_mode="current",
            song=None,
            multi_pickup=True,
            multi_reselect_leader=True,
            play_method="vision",
            runs=None,
            target_pt=0,
            target_badges=0,
            target_score=0,
            lb_auto=False,
            lb_cost=0,
            clear_boost=False,
            explicit_no_clear=True,
        )
        self.assertIn("--live-mode", args)
        self.assertIn("multi_party", args)
        self.assertIn("--multi-reselect-leader", args)
        self.assertIn("--no-until-lb-empty", args)

    def test_multi_auto_toggle_uncheck_and_multi_read_result_next_page(self) -> None:
        from holodreams_auto.config import Config
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen, classify
        from holodreams_auto.result_reader import OcrItem

        class _SeqMultiNav(GameNavigator):
            def __init__(self, seq: list[tuple[np.ndarray, list[OcrItem]]], cfg: Config | None = None) -> None:
                super().__init__(
                    cfg or Config(),
                    source=type("_S", (), {"size": (1280, 720), "grab": lambda _self: (self._frame, 0.0)})(),
                    touch=type(
                        "_T",
                        (),
                        {
                            "tap": lambda *a: None,
                            "down": lambda *a: None,
                            "move": lambda *a: None,
                            "up": lambda *a: None,
                            "flush": lambda *a: None,
                        },
                    )(),
                    ocr=None,
                )
                self._seq = list(seq)
                self._idx = 0
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, label: str = "") -> None:
                self.taps.append((tuple(point), label))

            def save_debug(self, tag: str) -> None:
                pass

            def look(self, still_ok: bool = False, blocking_ok: bool = False):
                frm, its = self._seq[min(self._idx, len(self._seq) - 1)]
                self._idx += 1
                self._frame = frm
                self._items = its
                scr = classify(its)
                self.prev_screen, self.last_screen = self.last_screen, scr
                return scr, its

        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        # 1a) 野排 MULTI_TOP：auto_live=False（看谱/视觉）且「包括AUTO」已勾选（亮青色）-> 自动点取消（首点未翻转可重试 1 次）
        frm_auto_on = np.zeros((720, 1280, 3), dtype=np.uint8)
        frm_auto_on[115:132, 944:962] = (235, 210, 40)  # BGR 高饱和亮青色（已勾选）
        frm_auto_off = np.zeros((720, 1280, 3), dtype=np.uint8)
        frm_auto_off[115:132, 944:962] = (195, 192, 188)  # 灰白底（未勾选）
        multi_top_items = [
            OcrItem(100, 48, 110, 32, "共同演出"),
            OcrItem(980, 112, 103, 23, "包括AUTO"),
            OcrItem(940, 272, 155, 33, "GRADE"),
            OcrItem(948, 355, 138, 20, "与得分接近的玩家"),
            OcrItem(1066, 40, 76, 28, "5/10"),
        ]
        multi_diff_off_items = [
            OcrItem(554, 22, 178, 26, "正在选择难度"),
            OcrItem(298, 92, 160, 32, "Bloom Again"),
            OcrItem(165, 643, 105, 23, "不可AUTO"),
            OcrItem(936, 668, 72, 22, "EXPERT"),
            OcrItem(948, 622, 48, 35, "27"),
            OcrItem(1129, 642, 48, 25, "决定"),
        ]
        nav_uncheck = _SeqMultiNav(
            [
                (frm_auto_on, multi_top_items),   # 首次看到已勾选 -> 点击取消
                (frm_auto_on, multi_top_items),   # 首点未翻转 -> 重试 1 次
                (frm_auto_off, multi_top_items),  # 已确认取消 -> 进 GRADE MODE
                (blank, multi_diff_off_items),
                (blank, multi_diff_off_items),
            ]
        )
        title_u, diff_u, lv_u = nav_uncheck.ensure_unit_confirm(
            difficulty="expert", live_mode="multi_grade", auto_live=False, boost_cost=0, timeout_s=5.0
        )
        self.assertEqual(title_u, "Bloom Again")
        self.assertEqual(diff_u, "expert")
        self.assertEqual(lv_u, 27)
        uncheck_labels = [lbl for _, lbl in nav_uncheck.taps if "取消包括AUTO" in lbl]
        self.assertEqual(len(uncheck_labels), 2)
        self.assertTrue(any("GRADE MODE" in lbl for _, lbl in nav_uncheck.taps))

        # 1b) 野排 MULTI_TOP：auto_live=True 且「包括AUTO」未勾选 -> 依然自动勾选
        nav_check = _SeqMultiNav(
            [
                (frm_auto_off, multi_top_items),
                (frm_auto_on, multi_top_items),
                (blank, multi_diff_off_items),
                (blank, multi_diff_off_items),
            ]
        )
        nav_check.ensure_unit_confirm(
            difficulty="expert", live_mode="multi_grade", auto_live=True, boost_cost=0, timeout_s=5.0
        )
        self.assertTrue(any(lbl == "共同演出·包括AUTO" for _, lbl in nav_check.taps))

        # 1c) 共同演出难度页：auto_live=False 但页内 AUTO 开关意外开启 -> start_live 确认前自动关闭
        frm_diff_auto_on = np.zeros((720, 1280, 3), dtype=np.uint8)
        # AUTO 文案在 x=165..215, cy=654 -> 滑块轨道 sx0=225..307，右半白圆点 + 亮青轨道 => is_on=True
        frm_diff_auto_on[646:663, 225:266] = (235, 200, 45)
        frm_diff_auto_on[646:663, 266:307] = (245, 245, 245)
        multi_diff_auto_items = [
            OcrItem(554, 22, 178, 26, "正在选择难度"),
            OcrItem(298, 92, 160, 32, "Bloom Again"),
            OcrItem(165, 643, 50, 23, "AUTO"),
            OcrItem(936, 668, 72, 22, "EXPERT"),
            OcrItem(948, 622, 48, 35, "27"),
            OcrItem(1129, 642, 48, 25, "决定"),
            OcrItem(1066, 42, 63, 24, "5/10"),
        ]
        cfg_no_bounce = Config()
        cfg_no_bounce.loop.multi_reselect_leader = False
        nav_diff_off = _SeqMultiNav(
            [
                (frm_diff_auto_on, multi_diff_auto_items),
                (frm_diff_auto_on, multi_diff_auto_items),
                (frm_diff_auto_on, multi_diff_auto_items),
                (frm_diff_auto_on, multi_diff_auto_items),
                (blank, []),  # 点决定后离开难度页
            ],
            cfg=cfg_no_bounce,
        )
        nav_diff_off.start_live(
            difficulty="expert", boost_cost=None, auto_live=False, live_mode="multi_grade"
        )
        self.assertTrue(
            any("MULTI_AUTO(OFF)" in lbl for _, lbl in nav_diff_off.taps),
            f"看谱/视觉模式下难度页 AUTO 意外开启时应自动关闭：{nav_diff_off.taps}",
        )

        # 2a) 多人结算 read_result：首屏 MULTISCORE 点一次「下一步」-> 关掉弹窗 -> 进入 Screen.RESULT 读全套 P/Gr/Go/B/M & FAST/SLOW
        multi_first_items = [
            OcrItem(309, 51, 185, 25, "MULTISCORE"),
            OcrItem(841, 42, 241, 36, "09839639"),
            OcrItem(591, 266, 126, 30, "分数奖励"),
            OcrItem(878, 643, 95, 26, "成员成绩"),
            OcrItem(1091, 646, 91, 23, "下一步"),
        ]
        achv_popup_items = [OcrItem(560, 120, 140, 32, "达成奖励"), OcrItem(600, 620, 80, 28, "关闭")]
        personal_result_items = [
            OcrItem(310, 22, 183, 22, "MULTISCORE"),
            OcrItem(811, 166, 312, 51, "01708932"),
            OcrItem(781, 223, 67, 21, "最高得分"),
            OcrItem(599, 280, 127, 26, "PERFECT"),
            OcrItem(782, 280, 75, 27, "1538"),
            OcrItem(599, 318, 95, 26, "GREAT"),
            OcrItem(782, 318, 75, 27, "0001"),
            OcrItem(920, 318, 45, 27, "0000"),
            OcrItem(599, 355, 80, 26, "GOOD"),
            OcrItem(782, 355, 75, 27, "0000"),
            OcrItem(599, 392, 70, 26, "BAD"),
            OcrItem(782, 392, 75, 27, "0000"),
            OcrItem(597, 429, 73, 28, "MISS"),
            OcrItem(782, 431, 74, 25, "0000"),
            OcrItem(901, 265, 81, 21, "COMBO"),
            OcrItem(948, 290, 125, 45, "1539"),
            OcrItem(1091, 646, 91, 23, "下一步"),
        ]
        ev_reward_items = [
            OcrItem(520, 80, 180, 30, "获得的活动奖励"),
            OcrItem(420, 220, 90, 24, "活动Pt"),
            OcrItem(600, 220, 80, 24, "+1200"),
            OcrItem(1091, 646, 91, 23, "下一步"),
        ]
        multi_cont_items = [
            OcrItem(543, 144, 178, 33, "要继续玩吗？"),
            OcrItem(412, 406, 164, 29, "玩同一个游戏"),
            OcrItem(758, 404, 57, 32, "结束"),
        ]
        nav_res_ok = _SeqMultiNav(
            [
                (blank, multi_first_items),      # 首屏 MULTISCORE
                (blank, multi_first_items),      # 0.55s 复检确认非弹窗 -> 采兜底分 + 点下一步
                (blank, achv_popup_items),       # 中途弹窗 -> 自动关闭
                (blank, personal_result_items),  # 下一页 Screen.RESULT 判定详情
                (blank, personal_result_items),  # 动画稳定复检一致 -> 立即返回
                # 以下供 leave_result() 推进：
                (blank, personal_result_items),
                (blank, ev_reward_items),
                (blank, multi_cont_items),
                (blank, multi_top_items),
            ]
        )
        rc_ok = nav_res_ok.read_result(timeout_s=5.0)
        self.assertEqual(rc_ok.counts["perfect"], 1538)
        self.assertEqual(rc_ok.counts["great"], 1)
        self.assertEqual(rc_ok.counts["good"], 0)
        self.assertEqual(rc_ok.counts["bad"], 0)
        self.assertEqual(rc_ok.counts["miss"], 0)
        self.assertEqual(rc_ok.fast.get("great"), 1)
        self.assertEqual(rc_ok.slow.get("great"), 0)
        self.assertEqual(rc_ok.combo, 1539)
        self.assertEqual(rc_ok.score, 1708932)
        end_scr = nav_res_ok.leave_result(timeout_s=5.0)
        self.assertIs(end_scr, Screen.MULTI_TOP)
        self.assertIsNotNone(nav_res_ok.last_event_rewards)
        assert nav_res_ok.last_event_rewards is not None
        self.assertEqual(nav_res_ok.last_event_rewards.pt_gained, 1200)

        # 2b) 多人结算 read_result：首屏 MULTISCORE 点下一步后直进继续/经验页（无独立判定页）-> 不超时并保留兜底 score
        nav_res_auto = _SeqMultiNav(
            [
                (blank, multi_first_items),
                (blank, multi_first_items),
                (blank, multi_cont_items),
            ]
        )
        rc_fallback = nav_res_auto.read_result(timeout_s=5.0)
        self.assertEqual(rc_fallback.score, 9839639)
        self.assertEqual(sum(rc_fallback.counts.values()), 0)

    def test_audit_fixes_board_multi_cli_notify_and_capsule_confirm(self) -> None:
        import os
        import tempfile
        import threading
        from pathlib import Path
        from types import SimpleNamespace
        from unittest import mock

        import cv2
        import numpy as np

        from holodreams_auto import cli, notify
        from holodreams_auto.board_optimizer import (
            BoardExecutor,
            ConnectCardSlot,
            MemberBoardPlan,
            _sanitize_thumb_id,
            fetch_connect_card_thumb,
            load_board_plan_json_text,
        )
        from holodreams_auto.config import Config
        from holodreams_auto.context import SetupError
        from holodreams_auto.minigames import run_arcade_capsule_gacha
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen
        from holodreams_auto.result_reader import OcrItem
        from holodreams_auto.runner import Runner

        # 1. P0 #1: _pinch_zoom_locate_cell 仅支持真多指后端，且 pinch/drag 异常时 finally 必释放触点
        class Win32Touch:
            def __init__(self) -> None:
                self.events: list[tuple] = []

            def down(self, c, x, y):
                self.events.append(("down", c, x, y))

            def move(self, c, x, y):
                self.events.append(("move", c, x, y))

            def up(self, c):
                self.events.append(("up", c))

            def flush(self):
                self.events.append(("flush",))

        class AdbTouch(Win32Touch):
            pass

        class _BoomTouch(Win32Touch):
            def move(self, c, x, y):
                super().move(c, x, y)
                raise RuntimeError("injected move failure")

        frame_ok = np.full((720, 1280, 3), 120, dtype=np.uint8)
        cv2.circle(frame_ok, (640, 360), 40, (240, 100, 50), -1)
        for bad_touch, backend in ((Win32Touch(), "mumu"), (AdbTouch(), "adb"), (SimpleNamespace(down=lambda *a: None, move=lambda *a: None, up=lambda *a: None, flush=lambda: None), "pc")):
            cfg_p = Config()
            cfg_p.device.backend = backend
            nav_p = SimpleNamespace(
                cfg=cfg_p,
                touch=bad_touch,
                source=SimpleNamespace(size=(1280, 720), grab=lambda: (frame_ok, 0.0)),
                stop=threading.Event(),
                _frame=frame_ok,
                _sleep=lambda _s: None,
                look=lambda still_ok=False: (Screen.UNKNOWN, []),
            )
            ex_p = BoardExecutor(nav_p, fast_path=True, dry_run=True)  # type: ignore[arg-type]
            ex_p._origin_template = frame_ok[316:404, 596:684].copy()
            self.assertIsNone(ex_p._pinch_zoom_locate_cell(5, 0))
            if isinstance(bad_touch, Win32Touch):
                self.assertEqual(bad_touch.events, [])

        # 捏合/拖拽异常时 finally 必调用 up(0)/up(1) 或 up(9) + flush
        boom = _BoomTouch()
        # 重命名类避免被 Win32Touch MRO 拦截
        class _MuMuBoomTouch:
            def __init__(self) -> None:
                self.events: list[tuple] = []

            def down(self, c, x, y):
                self.events.append(("down", c))

            def move(self, c, x, y):
                raise RuntimeError("mid-move boom")

            def up(self, c):
                self.events.append(("up", c))

            def flush(self):
                self.events.append(("flush",))

        mt_boom = _MuMuBoomTouch()
        nav_b = SimpleNamespace(
            cfg=Config(),
            touch=mt_boom,
            source=SimpleNamespace(size=(1280, 720), grab=lambda: (frame_ok, 0.0)),
            stop=threading.Event(),
            _frame=frame_ok,
            _sleep=lambda _s: None,
            look=lambda still_ok=False: (Screen.UNKNOWN, []),
        )
        ex_b = BoardExecutor(nav_b, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        ex_b._origin_template = frame_ok[316:404, 596:684].copy()
        with self.assertRaises(RuntimeError):
            ex_b._pinch_zoom_locate_cell(5, 0)
        self.assertIn(("up", 0), mt_boom.events)
        self.assertIn(("up", 1), mt_boom.events)
        self.assertEqual(mt_boom.events[-1], ("flush",))

        mt_boom.events.clear()
        with self.assertRaises(RuntimeError):
            ex_b._drag_board(120.0, 0.0)
        self.assertIn(("up", 9), mt_boom.events)
        self.assertEqual(mt_boom.events[-1], ("flush",))

        # 2. P0 #2: fetch_connect_card_thumb 禁重定向、限体积、过滤保留名/点号、支持中文路径 imdecode/imencode 缓存
        self.assertEqual(_sanitize_thumb_id("CON"), "card_CON")
        self.assertNotIn(".", _sanitize_thumb_id("../../evil.png"))
        self.assertLessEqual(len(_sanitize_thumb_id("a" * 200)), 80)

        tiny_img = np.full((64, 64, 3), 180, dtype=np.uint8)
        ok_png, png_buf = cv2.imencode(".png", tiny_img)
        self.assertTrue(ok_png)
        png_bytes = png_buf.tobytes()

        class _FakeResp:
            def __init__(self, status: int, chunks: list[bytes]) -> None:
                self.status_code = status
                self._chunks = chunks

            def iter_content(self, chunk_size: int = 65536):
                return iter(self._chunks)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with tempfile.TemporaryDirectory() as td:
            cn_dir = Path(td) / "连结卡中文缓存目录"
            slot_ok = ConnectCardSlot(col=0, row=0, card_id="00014-5-uniq-0013-00")
            calls_kw: list[dict] = []

            def _fake_get(url, **kwargs):
                calls_kw.append(kwargs)
                return _FakeResp(200, [png_bytes])

            with mock.patch("holodreams_auto.board_optimizer.requests.get", side_effect=_fake_get):
                im1 = fetch_connect_card_thumb(slot_ok, cache_dir=cn_dir)
            self.assertIsNotNone(im1)
            self.assertEqual(calls_kw[0].get("allow_redirects"), False)
            self.assertEqual(calls_kw[0].get("stream"), True)
            self.assertTrue((cn_dir / "00014-5-uniq-0013-00.png").exists())
            # 再次读取命中中文路径本地缓存，不再发网络请求
            with mock.patch("holodreams_auto.board_optimizer.requests.get", side_effect=AssertionError("should hit cache")):
                im2 = fetch_connect_card_thumb(slot_ok, cache_dir=cn_dir)
            self.assertIsNotNone(im2)

            # 超 5MB 响应直接拒绝
            slot_big = ConnectCardSlot(col=0, row=0, card_id="00015-5-uniq-0067-00")
            with mock.patch(
                "holodreams_auto.board_optimizer.requests.get",
                return_value=_FakeResp(200, [b"x" * (3 * 1024 * 1024), b"y" * (3 * 1024 * 1024)]),
            ):
                self.assertIsNone(fetch_connect_card_thumb(slot_big, cache_dir=cn_dir))

        # 3. P1 #3 & #4: 组排 MULTI_TOP 日志不刷屏；领队重切后非 MULTI_DIFFICULTY 跳过选难度；第 2 轮无滚动也支持小幅滚动找回
        class _PartyLogNav(GameNavigator):
            def __init__(self) -> None:
                c = Config()
                c.game.live_mode = "multi_party"
                c.loop.multi_reselect_leader = True
                super().__init__(c, source=None, touch=None, ocr=None)
                self._seq = [
                    (Screen.MULTI_TOP, [OcrItem(80, 20, 120, 30, "共同演出")]),
                    (Screen.MULTI_TOP, [OcrItem(80, 20, 120, 30, "共同演出")]),
                    (Screen.MULTI_DIFFICULTY, [OcrItem(580, 25, 160, 28, "正在选择难度"), OcrItem(955, 625, 45, 28, "26")]),
                    (Screen.MULTI_DIFFICULTY, [OcrItem(580, 25, 160, 28, "正在选择难度"), OcrItem(955, 625, 45, 28, "26")]),
                ]
                self._idx = 0
                self.bounce_calls = 0
                self.diff_calls = 0

            def _sleep(self, _s: float) -> None:
                pass

            def look(self, still_ok: bool = False):
                scr, its = self._seq[min(self._idx, len(self._seq) - 1)]
                self._idx += 1
                self.last_screen = scr
                self._items = its
                return scr, its

            def _bounce_multi_leader(self, items):
                self.bounce_calls += 1
                if self.bounce_calls == 1:
                    self.last_screen = Screen.MULTI_LEADER_SELECT
                    return items
                self.last_screen = Screen.MULTI_DIFFICULTY
                return items

            def _select_multi_difficulty(self, diff, items, settle_s=0.45):
                self.diff_calls += 1
                return items

        pl_nav = _PartyLogNav()
        with self.assertLogs("holodreams_auto.nav.navigator", level="INFO") as cm:
            pl_nav.ensure_unit_confirm(difficulty="expert", live_mode="multi_party")
        wait_logs = [m for m in cm.output if "请先进入多人等候室" in m]
        self.assertEqual(len(wait_logs), 1)
        self.assertEqual(pl_nav.bounce_calls, 2)
        self.assertEqual(pl_nav.diff_calls, 1)

        # 4. P1 #5: 组排模式下 _leave_unknown_screen 遇到 MULTI_CONTINUE 绝不点「结束游戏」
        #    同时共同演出首页 MULTI_TOP（含右侧「邀请」图标与左上角「共同演出」）绝不能误判为 MULTI_MATCHING
        from holodreams_auto.nav.screens import classify as _classify_scr

        multi_top_items = [
            OcrItem(95, 50, 110, 32, "共同演出"),
            OcrItem(710, 290, 90, 38, "FREE"),
            OcrItem(960, 290, 110, 38, "GRADE"),
            OcrItem(690, 535, 110, 28, "创建房间"),
            OcrItem(950, 535, 110, 28, "加入房间"),
            OcrItem(1190, 185, 45, 22, "邀请"),
            OcrItem(1180, 415, 70, 22, "私密模式"),
        ]
        self.assertIs(_classify_scr(multi_top_items), Screen.MULTI_TOP)

        cfg_mp = Config()
        cfg_mp.game.live_mode = "multi_party"
        nav_mp = GameNavigator(cfg_mp, source=None, touch=None, ocr=None)
        mp_taps: list[str] = []
        nav_mp.tap = lambda _pt, label="": mp_taps.append(label)  # type: ignore[method-assign]
        self.assertFalse(nav_mp._leave_unknown_screen(Screen.MULTI_CONTINUE, [OcrItem(500, 620, 120, 30, "结束游戏")]))
        self.assertEqual(mp_taps, [])

        # 5. P1 #6: _execute_connect_card 离线无缩略图安全跳过、__REMOVE__ 重读防钻石、筛选后清理不污染下次
        picker_items = [OcrItem(960, 200, 80, 30, "稀有度"), OcrItem(720, 280, 60, 30, "卸下"), OcrItem(950, 620, 80, 30, "决定")]
        class _CcNav(GameNavigator):
            def __init__(self, seq) -> None:
                super().__init__(Config(), source=SimpleNamespace(size=(1280, 720), grab=lambda: (frame_ok, 0.0)), touch=None, ocr=None)
                self._frame = frame_ok
                self._seq = list(seq)
                self._idx = 0
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, point, label: str = "") -> None:
                self.taps.append((tuple(point), label))

            def look(self, still_ok: bool = False):
                its = self._seq[min(self._idx, len(self._seq) - 1)]
                self._idx += 1
                self._items = its
                return Screen.UNKNOWN, its

        # (a) 无缩略图时绝不盲点 (860, 315) 或决定
        nav_no_th = _CcNav([picker_items, picker_items, picker_items])
        ex_no_th = BoardExecutor(nav_no_th, fast_path=True, dry_run=False, equip_connect_cards=True)
        ex_no_th._camera_synced = True
        ex_no_th.origin_x, ex_no_th.origin_y = 640.0, 360.0
        with mock.patch("holodreams_auto.board_optimizer.fetch_connect_card_thumb", return_value=None):
            self.assertFalse(ex_no_th._execute_connect_card(ConnectCardSlot(col=0, row=0, card_id="00014-5-uniq-9999-00")))
        self.assertFalse(any(pt == (860, 315) or "决定" in lbl for pt, lbl in nav_no_th.taps))

        # (b) __REMOVE__ 点卸下后重读若出现钻石字样立即安全取消、不点决定
        diamond_items = [OcrItem(500, 300, 120, 30, "消耗蓝色钻石")]
        nav_rm = _CcNav([picker_items, picker_items, diamond_items])
        ex_rm = BoardExecutor(nav_rm, fast_path=True, dry_run=False, equip_connect_cards=True)
        ex_rm._camera_synced = True
        ex_rm.origin_x, ex_rm.origin_y = 640.0, 360.0
        self.assertFalse(ex_rm._execute_connect_card(ConnectCardSlot(col=0, row=0, card_id="__REMOVE__")))
        self.assertFalse(any("决定卸下" in lbl for _, lbl in nav_rm.taps))

        # 6. P1 #7: _should_skip_member_nodes 在 game_unl is None 时返回 False；非法 JSON 统一转 SetupError
        skip_plan = MemberBoardPlan(
            member="Usada Pekora",
            reset_nodes=[(1, 0)],
            unlock_nodes=[(2, 0)],
            target_unlocked=[(i, 0) for i in range(1, 7)],
            points_remaining=104,
        )
        nav_no_unl = _CcNav([[OcrItem(910, 40, 40, 28, "104")]])
        ex_no_unl = BoardExecutor(nav_no_unl, fast_path=True, dry_run=True, skip_if_matched=True)
        ex_no_unl._current_unlocked_count = lambda _items: None  # type: ignore[method-assign]
        self.assertFalse(ex_no_unl._should_skip_member_nodes(skip_plan))

        for bad_json in (
            '{"members":[{"member":"Miko","reset_nodes":["bad"]}]}',
            '{"members":[{"member":"Miko","points_remaining":true}]}',
            '{"members":[{"member":"Miko","connect_cards":[{"slot":[1]}]}]}',
            '{"members":"not-a-list"}',
        ):
            with self.assertRaises(SetupError):
                load_board_plan_json_text(bad_json)

        # 7. P2 #9: notify._sanitize_error 剥离 user:pass@；cli._read_stdin_first_line 不吞后续 stop\n；fishing 不被屏蔽通知
        masked = notify._sanitize_error(RuntimeError("POST https://alice:secret123@hooks.example.com:8443/tok/abc?x=1 failed"))
        self.assertNotIn("alice", masked)
        self.assertNotIn("secret123", masked)
        self.assertIn("https://hooks.example.com:8443/***", masked)

        r_fd, w_fd = os.pipe()
        try:
            os.write(w_fd, b'{"task":"daily"}\nstop\n')
            os.close(w_fd)
            w_fd = -1
            with os.fdopen(r_fd, "rb", buffering=0) as raw_in:
                r_fd = -1
                with mock.patch.object(cli.sys, "stdin", raw_in):
                    first = cli._read_stdin_first_line()
                rest_bytes = os.read(raw_in.fileno(), 32)
            self.assertEqual(first, '{"task":"daily"}\n')
            self.assertEqual(rest_bytes, b"stop\n")
        finally:
            if r_fd >= 0:
                os.close(r_fd)
            if w_fd >= 0:
                os.close(w_fd)

        # run_ap_s 调用 _maybe_humanize_rest
        cfg_ap = Config()
        cfg_ap.loop.runs = 2
        rest_calls: list[float] = []
        target_song = SimpleNamespace(title="TestSong", difficulty="expert")
        fake_counts = SimpleNamespace(is_all_perfect=True, score=1500000)
        ap_nav = SimpleNamespace(
            ensure_in_game=lambda: None,
            select_next_ap_s_song=lambda **kw: target_song,
            _ap_s_filter_applied=False,
        )
        runner_ap = Runner(cfg_ap, ap_nav, SimpleNamespace(learned_offset_ms=0.0), None)  # type: ignore[arg-type]
        runner_ap._execute_live = lambda **kw: (None, fake_counts, "TestSong")  # type: ignore[method-assign]
        runner_ap._maybe_humanize_rest = lambda elapsed: rest_calls.append(elapsed)  # type: ignore[method-assign]
        runner_ap.run_ap_s()
        self.assertEqual(len(rest_calls), 1)

        # 8. 扭蛋明猩代币抽选确认弹窗 + 3D 8秒转蛋动画期间顶栏仍在（HOME 无气泡）时不提前退出，完整抽满 3 次
        confirm_modal_items = [
            OcrItem(440, 165, 400, 32, "是否消耗300个电玩巨蛋城代币进行抽选?"),
            OcrItem(580, 390, 140, 26, "电玩巨蛋城代币"),
            OcrItem(550, 425, 200, 26, "369.4K > 369.1K"),
            OcrItem(495, 526, 70, 28, "算了"),
            OcrItem(725, 526, 65, 28, "OK"),
        ]
        home_anim_items = [OcrItem(812, 76, 40, 22, "游戏"), OcrItem(887, 76, 40, 22, "演出")]
        home_pill_items = [*home_anim_items, OcrItem(950, 430, 110, 28, "旋转操纵杆")]
        reward_items = [
            OcrItem(560, 120, 160, 36, "获得奖励"),
            OcrItem(600, 620, 80, 30, "关闭"),
        ]
        class _CapNav:
            def __init__(self) -> None:
                self.stop = threading.Event()
                self.taps: list[tuple[tuple[int, int], str]] = []
                # 模拟完整 3 抽：每次点旋转操纵杆 -> 确认窗点 OK -> 4 帧 3D 转蛋动画(HOME无气泡) -> 获得奖励
                one_draw = [
                    (Screen.HOME, home_pill_items),
                    (Screen.UNKNOWN, confirm_modal_items),
                    (Screen.HOME, home_anim_items),
                    (Screen.HOME, home_anim_items),
                    (Screen.HOME, home_anim_items),
                    (Screen.HOME, home_anim_items),
                    (Screen.REWARD, reward_items),
                ]
                self._seq = one_draw * 3
                self._idx = 0

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, pt, label: str = "") -> None:
                self.taps.append((tuple(pt), label))

            def look(self, still_ok: bool = False):
                res = self._seq[min(self._idx, len(self._seq) - 1)]
                self._idx += 1
                return res

            def _dismiss(self, screen, items) -> bool:
                return False

            def go_home(self, timeout_s: float = 25.0) -> None:
                pass

        cap_nav = _CapNav()
        with (
            mock.patch("holodreams_auto.minigames._navigate_via_map"),
            mock.patch("holodreams_auto.minigames._wait_park_home"),
        ):
            draws, done_today = run_arcade_capsule_gacha(cap_nav, max_draws=3, restore_casino=False)  # type: ignore[arg-type]
        self.assertEqual(draws, 3)
        self.assertTrue(done_today)
        self.assertEqual(sum(1 for _, lbl in cap_nav.taps if lbl == "扭蛋明猩·确认消耗代币抽选"), 3)

        # 9. 组排提速回归：
        #    (a) 多人等候室（MULTI_MATCHING）等待期间绝不主动补体力；
        #    (b) 领队重切有 source.grab 时，轮间关闭与第 2 轮找回原领队全程零 OCR（总 look() 仅 2 次）
        room_low_lb = [
            OcrItem(95, 50, 140, 30, "多人等候室"),
            OcrItem(1065, 42, 65, 28, "0/20"),
            OcrItem(720, 645, 70, 26, "邀请"),
        ]
        diff_ready = [
            OcrItem(580, 25, 160, 28, "正在选择难度"),
            OcrItem(1065, 42, 65, 28, "3/20"),
            OcrItem(955, 625, 45, 28, "26"),
        ]

        class _RoomRefillNav(GameNavigator):
            def __init__(self) -> None:
                c = Config()
                c.game.live_mode = "multi_party"
                c.game.lb_refill = True
                c.loop.multi_reselect_leader = False
                super().__init__(c, source=None, touch=None, ocr=None)
                self.refills: list[int] = []
                self._seq = [(Screen.MULTI_MATCHING, room_low_lb), (Screen.MULTI_DIFFICULTY, diff_ready)]
                self._idx = 0

            def _sleep(self, _s: float) -> None:
                pass

            def look(self, still_ok: bool = False):
                scr, its = self._seq[min(self._idx, len(self._seq) - 1)]
                self._idx += 1
                self.last_screen = scr
                self._items = its
                return scr, its

            def _refill_boost(self, need: int) -> None:
                self.refills.append(need)

            def _select_multi_difficulty(self, diff, items, settle_s=0.45):
                return items

        rr_nav = _RoomRefillNav()
        rr_nav.ensure_unit_confirm(difficulty="expert", live_mode="multi_party", boost_cost=3)
        self.assertEqual(rr_nav.refills, [])

        # (b) 领队重切快速视觉路径：模拟底部白底条切换 + 头像内芯跨轮匹配
        diff_bg = np.full((720, 1280, 3), 50, dtype=np.uint8)
        cv2.rectangle(diff_bg, (60, 60), (260, 260), (140, 100, 190), -1)
        leader_f1 = np.full((720, 1280, 3), 50, dtype=np.uint8)
        leader_f1[520:690, 90:1190] = 248
        # 原领队头像在 (698, 462)，带清晰色块图案，底部叠加粉色「当前选择」模拟干扰
        cv2.circle(leader_f1, (698, 462), 36, (40, 180, 230), -1)
        cv2.rectangle(leader_f1, (680, 445), (716, 475), (180, 60, 120), -1)
        leader_f2 = leader_f1.copy()
        # 第 1 轮原领队底部贴粉色标签，第 2 轮移走标签模拟真实切换后差异
        leader_f1[495:525, 655:745] = (190, 70, 220)

        class _FastBounceNav(GameNavigator):
            def __init__(self) -> None:
                self._stage = 0  # 0=diff, 1=modal1, 2=diff, 3=modal2, 4=diff
                frames = [diff_bg, leader_f1, diff_bg, leader_f2, diff_bg]
                src = SimpleNamespace(size=(1280, 720), grab=lambda: (frames[min(self._stage, 4)], 0.0))
                super().__init__(Config(), source=src, touch=None, ocr=None)
                self._frame = diff_bg
                self.taps: list[tuple[tuple[int, int], str]] = []
                self.look_calls = 0

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, pt, label: str = "") -> None:
                self.taps.append((tuple(pt), label))
                if "打开领队切换(1/2)" in label:
                    self._stage = 1
                elif "确认其他领队" in label:
                    self._stage = 2
                elif "打开领队切换(2/2)" in label:
                    self._stage = 3
                elif "确认切回原领队" in label:
                    self._stage = 4

            def look(self, still_ok: bool = False):
                self.look_calls += 1
                if self._stage == 1:
                    self._frame = leader_f1
                    self.last_screen = Screen.MULTI_LEADER_SELECT
                    its = [
                        OcrItem(460, 25, 360, 30, "将自动应用所选领队的首个队伍"),
                        OcrItem(660, 502, 76, 24, "当前选择"),
                        OcrItem(1030, 640, 80, 28, "决定"),
                    ]
                    self._items = its
                    return Screen.MULTI_LEADER_SELECT, its
                self._frame = diff_bg
                self.last_screen = Screen.MULTI_DIFFICULTY
                self._items = diff_ready
                return Screen.MULTI_DIFFICULTY, diff_ready

        fb_nav = _FastBounceNav()
        fb_nav._bounce_multi_leader(diff_ready)
        # 全程仅 2 次 OCR（第 1 轮找「当前选择」+ 最后返回难度页），轮间关闭与第 2 轮找回 0 OCR
        self.assertEqual(fb_nav.look_calls, 2)
        restore_pt2 = next(pt for pt, lbl in fb_nav.taps if lbl == "领队重切·切回原领队")
        self.assertLess(abs(restore_pt2[0] - 698), 4)
        self.assertLess(abs(restore_pt2[1] - 470), 4)

        # 10. PC 端 Ctrl+滚轮面板缩小（Win32Touch.ctrl_wheel 必释放 Ctrl + BoardExecutor 绝不触发 down(0/1)）
        from holodreams_auto.device import pc_win32

        vk_ev: list[tuple[int, bool]] = []
        wheel_ev: list[int] = []
        fake_src_pc = SimpleNamespace(
            size=(1280, 720),
            viewport_offset=(0, 0),
            _ensure_hwnd=lambda: 12345,
            client_rect_screen=lambda: (100, 50, 1380, 770),
        )
        w_touch = pc_win32.Win32Touch(Config().device, fake_src_pc)  # type: ignore[arg-type]
        with (
            mock.patch.object(pc_win32, "_bring_window_to_front"),
            mock.patch.object(pc_win32, "_send_mouse_move"),
            mock.patch.object(pc_win32, "_send_vk", side_effect=lambda vk, is_up=False: vk_ev.append((vk, is_up))),
            mock.patch.object(pc_win32, "_send_mouse_wheel", side_effect=lambda d: wheel_ev.append(d)),
            mock.patch.object(pc_win32.time, "sleep"),
        ):
            w_touch.ctrl_wheel(640, 320, -120, steps=3, interval_s=0.01)
        self.assertEqual(vk_ev, [(pc_win32.VK_LCONTROL, False), (pc_win32.VK_LCONTROL, True)])
        self.assertEqual(wheel_ev, [-120, -120, -120])

        # 滚轮中途抛异常时 finally 仍确保释放 Left Ctrl
        vk_ev.clear()
        with (
            mock.patch.object(pc_win32, "_bring_window_to_front"),
            mock.patch.object(pc_win32, "_send_mouse_move"),
            mock.patch.object(pc_win32, "_send_vk", side_effect=lambda vk, is_up=False: vk_ev.append((vk, is_up))),
            mock.patch.object(pc_win32, "_send_mouse_wheel", side_effect=RuntimeError("wheel boom")),
            mock.patch.object(pc_win32.time, "sleep"),
        ):
            with self.assertRaises(RuntimeError):
                w_touch.ctrl_wheel(640, 320, -120, steps=2)
        self.assertEqual(vk_ev, [(pc_win32.VK_LCONTROL, False), (pc_win32.VK_LCONTROL, True)])

        # BoardExecutor 在 PC 端通过 ctrl_wheel 缩小定位，绝不调用 down(0/1)
        zoom_tpl = np.full((88, 88, 3), 60, dtype=np.uint8)
        cv2.circle(zoom_tpl, (44, 44), 30, (240, 160, 40), -1)
        cv2.rectangle(zoom_tpl, (20, 32), (68, 56), (40, 90, 220), -1)
        zoomed_bg = np.full((720, 1280, 3), 120, dtype=np.uint8)
        cv2.rectangle(zoomed_bg, (10, 10), (120, 120), (80, 80, 80), -1)
        scaled_tpl = cv2.resize(zoom_tpl, (44, 44), interpolation=cv2.INTER_AREA)  # 0.50x
        zoomed_bg[360 - 22 : 360 + 22, 640 - 22 : 640 + 22] = scaled_tpl
        pc_wheel_calls: list[tuple] = []
        pc_down_calls: list[int] = []
        pc_zoom_state = {"zoomed": False}

        class _PcWheelTouch:
            def down(self, c, x, y):
                pc_down_calls.append(c)

            def move(self, c, x, y):
                pass

            def up(self, c):
                pass

            def flush(self):
                pass

            def ctrl_wheel(self, x, y, delta=-120, *, steps=1, interval_s=0.035):
                pc_wheel_calls.append((x, y, delta, steps))
                pc_zoom_state["zoomed"] = True

        cfg_pc_z = Config()
        cfg_pc_z.device.backend = "pc"
        nav_pc_z = SimpleNamespace(
            cfg=cfg_pc_z,
            touch=_PcWheelTouch(),
            source=SimpleNamespace(size=(1280, 720), grab=lambda: (zoomed_bg if pc_zoom_state["zoomed"] else frame_ok, 0.0)),
            stop=threading.Event(),
            _frame=frame_ok,
            _sleep=lambda _s: None,
            look=lambda still_ok=False: (Screen.UNKNOWN, []),
        )
        ex_pc_z = BoardExecutor(nav_pc_z, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        ex_pc_z._origin_template = zoom_tpl
        pt_pc_z = ex_pc_z._pinch_zoom_locate_cell(5, 0)
        self.assertIsNotNone(pt_pc_z)
        self.assertEqual(pc_down_calls, [])
        self.assertEqual(len(pc_wheel_calls), 1)
        self.assertEqual(pc_wheel_calls[0][2], -120)

        # 11. Windows Tkinter 下 NumLock (0x0008) 常亮时，录制快捷键绝不能自动加上 Alt+
        from holodreams_auto.hotkey import tk_event_to_hotkey

        if os.name == "nt":
            self.assertEqual(tk_event_to_hotkey(SimpleNamespace(keysym="F8", keycode=0x77, state=0x0008)), "F8")
            self.assertEqual(tk_event_to_hotkey(SimpleNamespace(keysym="F8", keycode=0x77, state=0x20008)), "Alt+F8")
            self.assertEqual(tk_event_to_hotkey(SimpleNamespace(keysym="F8", keycode=0x77, state=0x000C)), "Ctrl+F8")

        # 12. PC 端滚动列表（选角色/连结卡/筛选列表）改用纯鼠标滚轮 wheel()，不按 Ctrl 且方向正确
        wheel_ev.clear()
        vk_ev.clear()
        with (
            mock.patch.object(pc_win32, "_bring_window_to_front"),
            mock.patch.object(pc_win32, "_send_mouse_move"),
            mock.patch.object(pc_win32, "_send_vk", side_effect=lambda vk, is_up=False: vk_ev.append((vk, is_up))),
            mock.patch.object(pc_win32, "_send_mouse_wheel", side_effect=lambda d: wheel_ev.append(d)),
            mock.patch.object(pc_win32.time, "sleep"),
        ):
            w_touch.wheel(650, 360, -120, steps=4, interval_s=0.01)
        self.assertEqual(vk_ev, [])
        self.assertEqual(wheel_ev, [-120, -120, -120, -120])

        sw_wheels: list[tuple] = []
        nav_sw = SimpleNamespace(
            cfg=cfg_pc_z,
            touch=SimpleNamespace(wheel=lambda x, y, d, steps=1, interval_s=0.035: sw_wheels.append((x, y, d, steps))),
            source=SimpleNamespace(size=(1280, 720)),
            stop=threading.Event(),
            _sleep=lambda _s: None,
        )
        ex_sw = BoardExecutor(nav_sw, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        ex_sw._scroll_switcher(450, 295)  # 向下翻列表 -> delta=-120
        ex_sw._scroll_switcher(270, 395)  # 向上翻列表 -> delta=+120
        ex_sw._scroll_connect_picker(515, 290)
        ex_sw._scroll_connect_filter_list(540, 260)
        self.assertEqual(sw_wheels[0][2], -120)
        self.assertEqual(sw_wheels[1][2], 120)
        self.assertEqual(sw_wheels[2][2], -120)
        self.assertEqual(sw_wheels[3][2], -120)

        # 13. 缩小直点 |col|<=8（如 Nene (-7,-1)→(-8,0)→(-7,1)）关闭卡片后保持同步就近直点，不再反复退出重进；
        #     同时连结卡筛选抽屉支持动态定位下拉胶囊与多别名分支选项（hololive English / hololive EN）
        nav_nene = SimpleNamespace(
            cfg=cfg_pc_z,
            touch=SimpleNamespace(tap=lambda *a: None),
            source=SimpleNamespace(size=(1280, 720), grab=lambda: (frame_ok, 0.0)),
            stop=threading.Event(),
            _frame=frame_ok,
            _sleep=lambda _s: None,
            tap=lambda *a: None,
            look=lambda still_ok=False: (Screen.UNKNOWN, []),
        )
        ex_nene = BoardExecutor(nav_nene, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        ex_nene._last_zoomed_cell = (-7, -1)
        ex_nene._dismiss_node_card()
        self.assertTrue(ex_nene._camera_synced)
        # 紧邻格 (-8, 0) 距当前已居中 (-7,-1) 仅 (-1,+1) 格，直接落在安全可点区 (504, 496)
        self.assertEqual(round(ex_nene.origin_x + (-8) * 136), 504)
        self.assertEqual(round(ex_nene.origin_y + 0 * 136), 496)

        # 连结卡筛选抽屉：动态点实际「全部」胶囊 (900, 82) 并在扩大菜单区匹配「hololive English」
        f_taps: list[tuple[tuple[int, int], str]] = []
        f_seq = [
            [OcrItem(850, 140, 80, 26, "选择全部"), OcrItem(860, 640, 60, 26, "重置")],
            [OcrItem(875, 70, 50, 24, "全部"), OcrItem(850, 140, 80, 26, "选择全部")],
            [OcrItem(875, 70, 50, 24, "全部"), OcrItem(620, 320, 140, 28, "hololive English")],
            [OcrItem(880, 220, 140, 28, "Fuwawa Abyssgard")],
        ]
        f_state = {"i": 0}
        def _f_look(still_ok=False):
            its = f_seq[min(f_state["i"], len(f_seq) - 1)]
            f_state["i"] += 1
            return Screen.UNKNOWN, its
        nav_flt = SimpleNamespace(
            cfg=cfg_pc_z,
            touch=None,
            source=SimpleNamespace(size=(1280, 720)),
            stop=threading.Event(),
            _frame=frame_ok,
            _sleep=lambda _s: None,
            tap=lambda pt, lbl="": f_taps.append((tuple(pt), lbl)),
            look=_f_look,
        )
        ex_flt = BoardExecutor(nav_flt, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        self.assertTrue(ex_flt._filter_connect_cards_by_member("Fuwawa Abyssgard"))
        self.assertTrue(any("选中分支·hololive EN" in lbl for _, lbl in f_taps))
        self.assertTrue(any("连结卡筛选成员·Fuwawa Abyssgard" in lbl for _, lbl in f_taps))

        # 14. 全员通用面板优化回归：
        # (a) 已在原点 (640,360) 调 _pan_to_cell(7, 0) 绝不再白做退出重进；
        # (b) _match_origin_zoomed 下探至 0.20，可精准识别 PC 极小倍率 0.28（防 0.32 下限截断导致 |col|>=9 偏靶）；
        # (c) 节点重试（_retried=True）禁用缩小直点，强制走 1.0x 平移确保不原地复现同一偏移点击
        ex_org = BoardExecutor(nav_nene, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        ex_org._camera_synced = True
        ex_org.origin_x, ex_org.origin_y = 640.0, 360.0
        reenter_cnt = {"n": 0}
        ex_org._exit_and_reenter_board = lambda: reenter_cnt.__setitem__("n", reenter_cnt["n"] + 1)  # type: ignore[method-assign]
        ex_org._pan_to_cell_direct = lambda c, r: (900, 360)  # type: ignore[method-assign]
        self.assertEqual(ex_org._pan_to_cell(7, 0), (900, 360))
        self.assertEqual(reenter_cnt["n"], 0)

        # (b) 合成 0.28 倍率中心头像帧，验证 _match_origin_zoomed 识别出 0.28（±0.01）而非卡在 0.32
        ex_sc = BoardExecutor(nav_nene, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        ex_sc._origin_template = zoom_tpl
        sc_true = 0.28
        tw_28 = round(zoom_tpl.shape[1] * sc_true)
        th_28 = round(zoom_tpl.shape[0] * sc_true)
        small_28 = cv2.resize(zoom_tpl, (tw_28, th_28), interpolation=cv2.INTER_AREA)
        img_28 = np.full((720, 1280, 3), 24, dtype=np.uint8)
        x0_28, y0_28 = 640 - tw_28 // 2, 360 - th_28 // 2
        img_28[y0_28 : y0_28 + th_28, x0_28 : x0_28 + tw_28] = small_28
        matched_28 = ex_sc._match_origin_zoomed(img_28)
        self.assertIsNotNone(matched_28)
        assert matched_28 is not None
        self.assertGreaterEqual(matched_28[0], 0.90)
        self.assertLessEqual(abs(matched_28[1] - sc_true), 0.01)

        # (c) _execute_unlock_node(_retried=True) 禁用缩小直点，走 1.0x 平移
        zoom_called = {"n": 0}
        pan_called = {"n": 0}
        nav_retry = SimpleNamespace(
            cfg=cfg_pc_z,
            touch=SimpleNamespace(ctrl_wheel=lambda *a, **k: None),
            source=SimpleNamespace(size=(1280, 720), grab=lambda: (frame_ok, 0.0)),
            stop=threading.Event(),
            _frame=frame_ok,
            _sleep=lambda _s: None,
            tap=lambda *a: None,
            look=lambda still_ok=False: (Screen.UNKNOWN, []),
        )
        ex_rt = BoardExecutor(nav_retry, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        ex_rt._camera_synced = True
        ex_rt.origin_x, ex_rt.origin_y = 640.0, 360.0
        ex_rt._origin_template = zoom_tpl
        ex_rt._pinch_zoom_locate_cell = lambda c, r: (zoom_called.__setitem__("n", zoom_called["n"] + 1) or (1000, 400))  # type: ignore[method-assign]
        ex_rt._pan_to_cell = lambda c, r: (pan_called.__setitem__("n", pan_called["n"] + 1) or None)  # type: ignore[method-assign]
        ex_rt._execute_unlock_node(10, 2, _retried=True)
        self.assertEqual(zoom_called["n"], 0)
        self.assertEqual(pan_called["n"], 1)

        # 15. 连结卡转移确认窗「是否更换连结？ / ✓ 更换」+ 禁止 1.0x 误复用缩小视野 + 远翼禁止缩小改 1.0x 顺路平移
        # (a) 相机在 (5,3)（origin 偏出原点）去点 (10,-1)：不发起缩小，直接 1.0x 平移
        zoom_called["n"] = 0
        pan_called["n"] = 0
        ex_rt._camera_synced = True
        ex_rt._view_zoomed = False
        ex_rt.origin_x = 640.0 - 5 * 136.0
        ex_rt.origin_y = 360.0 - 3 * 136.0
        ex_rt._tap_cell_and_inspect(10, -1, "解锁")
        self.assertEqual(zoom_called["n"], 0)
        self.assertEqual(pan_called["n"], 1)

        # (b) 1.0x 画面（_view_zoomed=False）即使 _camera_synced=False 也绝不误触发「复用当前缩小视野」
        match_called = {"n": 0}
        ex_rt._camera_synced = False
        ex_rt._view_zoomed = False
        ex_rt._match_origin_zoomed = lambda img, **k: (match_called.__setitem__("n", match_called["n"] + 1) or (0.95, 0.30, 640.0, 360.0))  # type: ignore[method-assign]
        ex_rt._exit_and_reenter_board = lambda: None  # type: ignore[method-assign]
        ex_rt._tap_cell_and_inspect(5, 3, "解锁")
        self.assertEqual(match_called["n"], 0)

        # (c) 装备已连结在其他成员上的连结卡时，自动点击「是否更换连结？」弹窗的「更换」按钮
        card_thumb = np.full((128, 128, 3), 80, dtype=np.uint8)
        cv2.circle(card_thumb, (64, 64), 40, (60, 210, 240), -1)
        cv2.rectangle(card_thumb, (42, 42), (86, 86), (220, 80, 140), -1)
        grid_f = np.full((720, 1280, 3), 40, dtype=np.uint8)
        # 在网格首格放入目标卡缩略图（96x96），并添加纹理让 _wait_connect_grid_ready 立即就绪
        grid_f[260:575, 710:1215:2] = 190
        small_card = cv2.resize(card_thumb, (96, 96), interpolation=cv2.INTER_AREA)
        grid_f[265:361, 805:901] = small_card
        cc_taps: list[tuple[tuple[int, int], str]] = []
        def _cc_look(still_ok=False):
            labels = [lbl for _, lbl in cc_taps]
            if any("确认更换连结" in lbl for lbl in labels):
                return Screen.UNKNOWN, [OcrItem(60, 25, 160, 28, "Holo成员面板")]
            if any("决定装备" in lbl for lbl in labels):
                return Screen.UNKNOWN, [
                    OcrItem(555, 190, 170, 32, "是否更换连结？"),
                    OcrItem(580, 445, 180, 26, "当前正在连结。"),
                    OcrItem(495, 540, 70, 30, "算了"),
                    OcrItem(720, 540, 70, 30, "更换"),
                ]
            if any("面板格(0,0)" in lbl for lbl in labels):
                return Screen.UNKNOWN, [OcrItem(950, 195, 70, 24, "稀有度"), OcrItem(1030, 635, 60, 26, "决定")]
            return Screen.UNKNOWN, [OcrItem(60, 25, 160, 28, "Holo成员面板")]
        nav_cc = SimpleNamespace(
            cfg=cfg_pc_z,
            touch=None,
            source=SimpleNamespace(size=(1280, 720), grab=lambda: (grid_f, 0.0)),
            stop=threading.Event(),
            _frame=grid_f,
            _sleep=lambda _s: None,
            tap=lambda pt, lbl="": cc_taps.append((tuple(pt), lbl)),
            look=_cc_look,
        )
        ex_cc = BoardExecutor(nav_cc, fast_path=True, dry_run=False)  # type: ignore[arg-type]
        ex_cc._camera_synced = True
        ex_cc.origin_x, ex_cc.origin_y = 640.0, 360.0
        slot_cc = ConnectCardSlot(col=0, row=0, card_id="00014-5-uniq-0067-00", card_name="轻飘飘的甜甜圈派对♪", owner_member="Fuwawa Abyssgard")
        with mock.patch("holodreams_auto.board_optimizer.fetch_connect_card_thumb", return_value=card_thumb):
            ok_cc = ex_cc._execute_connect_card(slot_cc)
        self.assertTrue(ok_cc)
        self.assertTrue(any("确认更换连结" in lbl for _, lbl in cc_taps))

        # 16. 确认重置弹窗淡入吞点击（如 Robocosan (-1,2)）：自动补点「确认重置·补点」，绝不直接点右上角 × 取消掉！
        rst_taps: list[str] = []
        rst_confirm_hits = {"n": 0}
        def _rst_tap(pt, lbl=""):
            rst_taps.append(lbl)
            if lbl.startswith("确认重置"):
                rst_confirm_hits["n"] += 1
        def _rst_look(still_ok=False):
            if rst_confirm_hits["n"] >= 2:
                return Screen.UNKNOWN, [OcrItem(60, 25, 160, 28, "Holo成员面板")]
            if any(lbl.startswith("前往重置") for lbl in rst_taps):
                # 第 1 次点确认重置时模拟淡入吞点击，弹窗仍在；第 2 次补点后关闭
                return Screen.UNKNOWN, [
                    OcrItem(490, 180, 300, 30, "是否重置当前选中的格子？"),
                    OcrItem(590, 560, 100, 35, "重置"),
                ]
            if any(lbl.startswith("面板格(-1,2)") for lbl in rst_taps):
                return Screen.UNKNOWN, [
                    OcrItem(814, 616, 72, 25, "算了"),
                    OcrItem(1017, 613, 124, 32, "前往重置"),
                ]
            return Screen.UNKNOWN, [OcrItem(60, 25, 160, 28, "Holo成员面板")]
        nav_rst = SimpleNamespace(
            cfg=cfg_pc_z,
            touch=None,
            source=SimpleNamespace(size=(1280, 720), grab=lambda: (frame_ok, 0.0)),
            stop=threading.Event(),
            _frame=frame_ok,
            _sleep=lambda _s: None,
            tap=_rst_tap,
            look=_rst_look,
        )
        ex_rst = BoardExecutor(nav_rst, fast_path=True, dry_run=False)  # type: ignore[arg-type]
        ex_rst._camera_synced = True
        ex_rst.origin_x, ex_rst.origin_y = 640.0, 360.0
        ex_rst._pan_to_cell = lambda c, r: (504, 632)  # type: ignore[method-assign]
        self.assertTrue(ex_rst._execute_reset_node(-1, 2))
        self.assertIn("确认重置(-1,2)", rst_taps)
        self.assertIn("确认重置(-1,2)·补点", rst_taps)
        self.assertNotIn("安全关闭意外弹窗", rst_taps)

        # 17. 顶墙周期性防漂移 + 偏差原地自动校准 + 最终剩余方块/点数汇总
        # (a) 构造 136px 周期性棋盘图，在撞顶墙实际未动（仅略微变化过掉静态差阈值）而 expected=(0, +150) 时，
        #     _measure_board_shift 必须返回真实 (0, 0) 而非 +136px 周期假峰！
        from holodreams_auto.board_optimizer import BoardPlan, _measure_board_shift

        grid_before = np.full((720, 1280, 3), 25, dtype=np.uint8)
        for gx in range(80, 1200, 136):
            for gy in range(110, 580, 136):
                cv2.circle(grid_before, (gx, gy), 34, (60, 100, 230), -1)
                cv2.circle(grid_before, (gx, gy), 34, (240, 240, 240), 3)
        # 在顶部 (624, 110) 放唯一特征（模拟 (0,-14) 大节点），使原地匹配明显高于 +136px 周期假峰
        cv2.rectangle(grid_before, (595, 118), (653, 168), (30, 220, 250), -1)
        grid_after = grid_before.copy()
        # 仅在左上角微调一格状态让帧差 > 2.8（绕开纯静止短路，真正考验模板搜索排序）
        cv2.circle(grid_after, (216, 246), 34, (220, 80, 40), -1)
        shift_wall = _measure_board_shift(grid_before, grid_after, expected=(0.0, 150.0), tol=95.0)
        self.assertIsNotNone(shift_wall)
        assert shift_wall is not None
        self.assertLessEqual(abs(shift_wall[0]), 6.0)
        self.assertLessEqual(abs(shift_wall[1]), 6.0)

        # (b) 偏差自动校准：完成校验检出余点 12 vs 预期 0 后自动原地扫描并补解 (-1,-14)，再复核变一致
        fuwawa_plan = MemberBoardPlan(
            member="Fuwawa Abyssgard",
            unlock_nodes=[(-1, -14)],
            target_unlocked=[(-1, -14), (0, -14)],
            points_remaining=0,
        )
        ex_cal = BoardExecutor(nav_rst, fast_path=True, dry_run=False)  # type: ignore[arg-type]
        cal_unlocks: list[list[tuple[int, int]]] = []
        ex_cal.scan_member_board = lambda name: {"unlocked": {(0, -14)}, "locked": {(-1, -14)}}  # type: ignore[method-assign]
        ex_cal._run_member_unlocks = lambda p: (cal_unlocks.append(list(p.unlock_nodes)) or len(p.unlock_nodes))  # type: ignore[method-assign]
        ex_cal._verify_member_points = lambda p, phase="": {  # type: ignore[method-assign]
            "game_points_remaining": 0,
            "expected_points_remaining": 0,
            "points_match": True,
            "game_unlocked": 2,
            "expected_unlocked_range": [2, 2],
            "unlocked_match": True,
        }
        after_cal = ex_cal._auto_reconcile_on_mismatch(
            fuwawa_plan,
            {
                "game_points_remaining": 12,
                "expected_points_remaining": 0,
                "points_match": False,
                "game_unlocked": 1,
                "expected_unlocked_range": [2, 2],
                "unlocked_match": False,
            },
        )
        self.assertEqual(cal_unlocks, [[(-1, -14)]])
        self.assertTrue(after_cal["points_match"])
        self.assertEqual(after_cal["reconcile_unlocks"], 1)

        # (c) 最终剩余方块/点数汇总日志无异常输出
        BoardExecutor._log_final_remaining_summary(
            BoardPlan(members=[fuwawa_plan]),
            {"Fuwawa Abyssgard": after_cal},
        )

        # 18. 9 种养成方块（红/蓝/黄/绿方块与核心/红星）初始 + 退还 - 消耗 = 预计剩余计算、JSON 持久化与脚本校验
        import json
        from holodreams_auto.board_optimizer import (
            HOLODORI_BROWSER_EXTRACTOR_JS,
            format_board_materials_lines,
            load_board_plan_json_text,
            normalize_board_materials,
        )

        raw_mats = {
            "initial": {
                "skill-tree-leader-1": "9,600",
                "skill-tree-leader-2": 959,
                "skill-tree-leader-3": 0,
                "blue_cube": 380,
                "blue_core": 192,
                "yellow_cube": 428,
                "yellow_core": "1,000",
                "green_cube": 670,
                "green_core": 530,
            },
            "needed": {
                "red_cube": 3800,
                "red_core": 340,
                "blue_cube": 330,
                "blue_core": 135,
                "yellow_cube": 350,
                "yellow_core": 10,
                "green_cube": 640,
                "green_core": 110,
            },
            "refunded": {
                "red_cube": 200,
                "red_core": 15,
                "blue_cube": 40,
                "blue_core": 10,
                "yellow_cube": 20,
                "yellow_core": 3,
                "green_cube": 10,
            },
        }
        norm_mats = normalize_board_materials(raw_mats)
        self.assertEqual(norm_mats["remaining"]["red_cube"], 6000)
        self.assertEqual(norm_mats["remaining"]["red_core"], 634)
        self.assertEqual(norm_mats["remaining"]["red_star"], 0)
        self.assertEqual(norm_mats["remaining"]["blue_cube"], 90)
        self.assertEqual(norm_mats["remaining"]["blue_core"], 67)
        self.assertEqual(norm_mats["remaining"]["yellow_cube"], 98)
        self.assertEqual(norm_mats["remaining"]["yellow_core"], 993)
        self.assertEqual(norm_mats["remaining"]["green_cube"], 40)
        self.assertEqual(norm_mats["remaining"]["green_core"], 420)
        plan_with_mats = BoardPlan(version=3, members=[fuwawa_plan], materials=raw_mats)
        rt_plan = load_board_plan_json_text(json.dumps(plan_with_mats.to_dict(), ensure_ascii=False))
        self.assertEqual(rt_plan.materials["remaining"]["blue_cube"], 90)
        mat_lines = format_board_materials_lines(rt_plan.materials)
        self.assertTrue(any("红方块" in ln and "6,000" in ln for ln in mat_lines))
        self.assertTrue(any("绿核心" in ln and "420" in ln for ln in mat_lines))
        # 未填初始库存时（网页勾无限材料）仍正常展示退还/消耗/净变化
        inf_lines = format_board_materials_lines({"needed": {"blue_cube": 120}, "refunded": {"blue_cube": 20}})
        self.assertTrue(any("蓝方块" in ln and "-100" in ln for ln in inf_lines))
        for slug in (
            "skill-tree-leader-1",
            "skill-tree-leader-2",
            "skill-tree-leader-3",
            "skill-tree-card-1",
            "skill-tree-card-2",
            "skill-tree-content-1",
            "skill-tree-content-2",
            "skill-tree-allmember-1",
            "skill-tree-allmember-2",
            ".boardopt-mats-grid",
            ".bo-totals",
        ):
            self.assertIn(slug, HOLODORI_BROWSER_EXTRACTOR_JS)

        # 19. 漏连结三大根因回归：
        # (a) 4★ -cmmn- 连结卡即使旧 JSON 缺失 card_id/owner_member，也能从 card_url 自动补齐归属与稀有度；
        # (b) JP (hololive) 分支筛选绝不被顶栏「hololive成员」/「hololive EN」子串误判跳过下拉框；
        # (c) 筛选成员后若开花换图导致缩略图模板未命中，阶段 B-2 按顶部预览卡名 OCR 精准选中并装备！
        from holodreams_auto.board_optimizer import _connect_card_name_matches

        c4_kaela = ConnectCardSlot.from_dict(
            {
                "slot": [-7, 0],
                "card_name": "匹敌锻造场！超火热演出",
                "card_url": "https://cdn.holodori.dev/assets/assetbundles/img_card_thumb_03008-4-cmmn-0000-00/img_card_thumb_03008-4-cmmn-0000-00.webp",
            }
        )
        self.assertEqual(c4_kaela.card_id, "03008-4-cmmn-0000-00")
        self.assertEqual(c4_kaela.char_id, "03008")
        self.assertEqual(c4_kaela.rarity, 4)
        self.assertEqual(c4_kaela.resolved_owner(), "Kaela Kovalskia")

        c4_matsuri = ConnectCardSlot.from_dict(
            {
                "slot": [0, 0],
                "card_name": "娇俏全开的心动演出",
                "card_url": "https://cdn.holodori.dev/assets/assetbundles/img_card_thumb_00007-4-cmmn-0000-00/img_card_thumb_00007-4-cmmn-0000-00.webp",
            }
        )
        self.assertEqual(c4_matsuri.resolved_owner(), "Natsuiro Matsuri")

        # (b) 顶栏含「hololive成员」和当前分支胶囊「全部」时，搜 Ookami Mio (hololive) 必须展开下拉选中「hololive」
        jp_taps: list[str] = []
        jp_seq = [
            [OcrItem(850, 140, 80, 26, "选择全部"), OcrItem(860, 640, 60, 26, "重置")],
            [OcrItem(810, 45, 110, 26, "hololive成员"), OcrItem(1000, 68, 50, 24, "全部")],
            [OcrItem(1000, 68, 50, 24, "全部"), OcrItem(950, 180, 100, 26, "hololive"), OcrItem(950, 240, 120, 26, "hololive EN")],
            [OcrItem(880, 220, 100, 28, "大神澪")],
        ]
        jp_i = {"i": 0}
        def _jp_look(still_ok=False):
            its = jp_seq[min(jp_i["i"], len(jp_seq) - 1)]
            jp_i["i"] += 1
            return Screen.UNKNOWN, its
        nav_jp = SimpleNamespace(
            cfg=cfg_pc_z,
            touch=None,
            source=SimpleNamespace(size=(1280, 720)),
            stop=threading.Event(),
            _frame=frame_ok,
            _sleep=lambda _s: None,
            tap=lambda pt, lbl="": jp_taps.append(lbl),
            look=_jp_look,
        )
        ex_jp = BoardExecutor(nav_jp, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        self.assertTrue(ex_jp._filter_connect_cards_by_member("Ookami Mio"))
        self.assertIn("选中分支·hololive", jp_taps)
        self.assertIn("连结卡筛选成员·Ookami Mio", jp_taps)

        # (c) 预览卡名 OCR 匹配 + 阶段 B-2 开花换图按名试探选中
        self.assertTrue(_connect_card_name_matches([OcrItem(860, 80, 240, 28, "撑起组织的超强干部")], "撑起组织的超强干部"))
        self.assertFalse(_connect_card_name_matches([OcrItem(860, 80, 240, 28, "完全不同的卡名")], "撑起组织的超强干部"))
        bloom_frame = np.full((720, 1280, 3), 245, dtype=np.uint8)
        # 在 (858, 315) 画一张与 thumb 完全不同图案的“开花后”卡牌，仅靠模板匹配绝不会命中
        bloom_frame[275:355, 818:898] = 60
        cv2.circle(bloom_frame, (858, 315), 25, (30, 190, 90), -1)
        b_taps: list[str] = []
        def _b_look(still_ok=False):
            if any("决定装备" in lbl for lbl in b_taps):
                return Screen.UNKNOWN, [OcrItem(60, 25, 160, 28, "Holo成员面板")]
            if any("按卡名试探(858,315)" in lbl for lbl in b_taps):
                return Screen.UNKNOWN, [
                    OcrItem(860, 82, 220, 28, "撑起组织的超强干部"),
                    OcrItem(950, 195, 70, 24, "稀有度"),
                    OcrItem(1030, 635, 60, 26, "决定"),
                ]
            if any("面板格(0,0)" in lbl for lbl in b_taps):
                return Screen.UNKNOWN, [
                    OcrItem(730, 300, 60, 26, "卸下"),
                    OcrItem(950, 195, 70, 24, "稀有度"),
                    OcrItem(1030, 635, 60, 26, "决定"),
                ]
            return Screen.UNKNOWN, [OcrItem(60, 25, 160, 28, "Holo成员面板")]
        nav_bloom = SimpleNamespace(
            cfg=cfg_pc_z,
            touch=None,
            source=SimpleNamespace(size=(1280, 720), grab=lambda: (bloom_frame, 0.0)),
            stop=threading.Event(),
            _frame=bloom_frame,
            _sleep=lambda _s: None,
            tap=lambda pt, lbl="": b_taps.append(lbl),
            look=_b_look,
        )
        ex_bloom = BoardExecutor(nav_bloom, fast_path=True, dry_run=False)  # type: ignore[arg-type]
        ex_bloom._camera_synced = True
        ex_bloom.origin_x, ex_bloom.origin_y = 640.0, 360.0
        ex_bloom._filter_connect_cards_by_member = lambda owner: True  # type: ignore[method-assign]
        ex_bloom._clear_connect_card_filter = lambda: None  # type: ignore[method-assign]
        ex_bloom._scroll_connect_picker = lambda *a, **k: None  # type: ignore[method-assign]
        slot_lui = ConnectCardSlot(col=0, row=0, card_id="00036-5-uniq-0029-00", card_name="撑起组织的超强干部", owner_member="Takane Lui")
        with mock.patch("holodreams_auto.board_optimizer.fetch_connect_card_thumb", return_value=card_thumb):
            self.assertTrue(ex_bloom._execute_connect_card(slot_lui))
        self.assertTrue(any("按卡名试探(858,315)" in lbl for lbl in b_taps))
        self.assertTrue(any("决定装备" in lbl for lbl in b_taps))

        # 20. 本轮 5 处边界缺陷收口回归：
        # (a) _tap_cell_and_inspect 点开已解锁外圈连结槽弹出选卡器（仅有「稀有度」无节点卡按钮）：不盲目补点、不误标失步、清 _view_zoomed
        pk_taps: list[str] = []
        nav_pk = SimpleNamespace(
            cfg=cfg_pc_z,
            touch=SimpleNamespace(ctrl_wheel=lambda *a, **k: None),
            source=SimpleNamespace(size=(1280, 720), grab=lambda: (frame_ok, 0.0)),
            stop=threading.Event(),
            _frame=frame_ok,
            _sleep=lambda _s: None,
            tap=lambda pt, lbl="": pk_taps.append(lbl),
            look=lambda still_ok=False: (Screen.UNKNOWN, [OcrItem(950, 195, 70, 24, "稀有度")]),
        )
        ex_pk = BoardExecutor(nav_pk, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        ex_pk._camera_synced = True
        ex_pk._view_zoomed = True
        ex_pk._pinch_zoom_locate_cell = lambda c, r: (900, 360)  # type: ignore[method-assign]
        ex_pk._tap_cell_and_inspect(7, 0, "连结槽(7,0)")
        self.assertEqual(pk_taps, ["面板格(7,0)·连结槽(7,0)"])
        self.assertTrue(ex_pk._camera_synced)
        self.assertFalse(ex_pk._view_zoomed)

        # (b) _pan_to_cell 当 _view_zoomed=True 时即使 _camera_synced=True 也必先归中再 1.0x 平移
        zoom_reenter = {"n": 0}
        ex_pz = BoardExecutor(nav_pk, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        ex_pz._camera_synced = True
        ex_pz._view_zoomed = True
        def _fake_reenter_pz():
            zoom_reenter["n"] += 1
            ex_pz._view_zoomed = False
            ex_pz._camera_synced = True
        ex_pz._exit_and_reenter_board = _fake_reenter_pz  # type: ignore[method-assign]
        ex_pz._pan_to_cell_direct = lambda c, r: (776, 360)  # type: ignore[method-assign]
        self.assertEqual(ex_pz._pan_to_cell(1, 0), (776, 360))
        self.assertEqual(zoom_reenter["n"], 1)

        # (c) _auto_reconcile_on_mismatch：
        #   1) 执行了右翼 (7,1) 分支重置时，仅补装同象限受影响外圈槽 (7,0)，不重跑永久中心槽 (0,0)；
        #   2) 且 fix_plan 不带 points_remaining；重置后若复核已一致则跳过疑似漏开格复查！
        rec_plans_seen: list[MemberBoardPlan] = []
        rec_cc_plans: list[MemberBoardPlan] = []
        ex_rec2 = BoardExecutor(nav_pk, fast_path=True, dry_run=False, equip_connect_cards=True)  # type: ignore[arg-type]
        ex_rec2.scan_member_board = lambda name: {"unlocked": {(7, 1)}, "locked": {(7, 2)}}  # type: ignore[method-assign]
        ex_rec2._run_member_resets = lambda p: (rec_plans_seen.append(p) or 1)  # type: ignore[method-assign]
        ex_rec2._run_member_unlocks = lambda p: (rec_plans_seen.append(p) or 1)  # type: ignore[method-assign]
        ex_rec2._run_member_connect_cards = lambda p: (rec_cc_plans.append(p) or len(p.connect_cards))  # type: ignore[method-assign]
        ex_rec2._verify_member_points = lambda p, phase="": {  # type: ignore[method-assign]
            "game_points_remaining": 0,
            "expected_points_remaining": 0,
            "points_match": True,
            "game_unlocked": 2,
            "expected_unlocked_range": [2, 2],
            "unlocked_match": True,
        }
        slot_outer_r = ConnectCardSlot(col=7, row=0, card_id="00036-5-uniq-0029-00", card_name="撑起组织的超强干部", owner_member="Takane Lui")
        plan_rec2 = MemberBoardPlan(
            member="Fuwawa Abyssgard",
            target_unlocked=[(7, 2)],
            points_remaining=0,
            connect_cards=[slot_lui, slot_outer_r],
        )
        res_rec2 = ex_rec2._auto_reconcile_on_mismatch(
            plan_rec2,
            {"game_points_remaining": 4, "expected_points_remaining": 0, "points_match": False, "game_unlocked": 1, "unlocked_match": False},
        )
        self.assertEqual(len(rec_cc_plans), 1)
        self.assertEqual([(s.col, s.row) for s in rec_cc_plans[0].connect_cards], [(7, 0)])
        self.assertEqual(res_rec2.get("reconcile_connect_cards"), 1)
        self.assertEqual(res_rec2.get("reconcile_unlocks"), 0)  # 重置后复核已一致，跳过多余漏开复查
        self.assertTrue(all(p.expected_points_remaining() is None for p in rec_plans_seen))

        # (d) _execute_connect_card 离线 thumb=None 但 owner+card_name 齐全时，放行走阶段 B-2（成员筛选 + 预览卡名 OCR）成功装备
        b_taps.clear()
        with mock.patch("holodreams_auto.board_optimizer.fetch_connect_card_thumb", return_value=None):
            self.assertTrue(ex_bloom._execute_connect_card(slot_lui))
        self.assertTrue(any("按卡名试探(858,315)" in lbl for lbl in b_taps))
        self.assertTrue(any("决定装备" in lbl for lbl in b_taps))

        # (e) _bounce_multi_leader 第 2 轮快速路径点早没弹开弹窗（仍停在 MULTI_DIFFICULTY）时，必须补调 _open_leader_modal 重试切回原领队
        class _RetryRound2BounceNav(GameNavigator):
            def __init__(self) -> None:
                self._stage = 0  # 0=diff, 1=modal1, 2=diff(after swap), 3=modal2(after retry), 4=diff(restored)
                self._r2_attempts = 0
                frames = [diff_bg, leader_f1, diff_bg, leader_f2, diff_bg]
                src = SimpleNamespace(size=(1280, 720), grab=lambda: (frames[min(self._stage, 4)], 0.0))
                super().__init__(Config(), source=src, touch=None, ocr=None)
                self._frame = diff_bg
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, pt, label: str = "") -> None:
                self.taps.append((tuple(pt), label))
                if "打开领队切换(1/2)" in label:
                    self._stage = 1
                elif "确认其他领队" in label:
                    self._stage = 2
                elif "打开领队切换(2/2)" in label:
                    self._r2_attempts += 1
                    # 第 1 次点击模拟过早被吞仍停留在难度页；重试点击后正常弹出领队列表
                    if self._r2_attempts >= 2:
                        self._stage = 3
                elif "确认切回原领队" in label:
                    self._stage = 4

            def look(self, still_ok: bool = False):
                if self._stage == 1:
                    self._frame = leader_f1
                    self.last_screen = Screen.MULTI_LEADER_SELECT
                    its = [
                        OcrItem(460, 25, 360, 30, "将自动应用所选领队的首个队伍"),
                        OcrItem(660, 502, 76, 24, "当前选择"),
                        OcrItem(1030, 640, 80, 28, "决定"),
                    ]
                    self._items = its
                    return Screen.MULTI_LEADER_SELECT, its
                if self._stage == 3:
                    self._frame = leader_f2
                    self.last_screen = Screen.MULTI_LEADER_SELECT
                    its = [
                        OcrItem(460, 25, 360, 30, "将自动应用所选领队的首个队伍"),
                        OcrItem(1030, 640, 80, 28, "决定"),
                    ]
                    self._items = its
                    return Screen.MULTI_LEADER_SELECT, its
                self._frame = diff_bg
                self.last_screen = Screen.MULTI_DIFFICULTY
                self._items = diff_ready
                return Screen.MULTI_DIFFICULTY, diff_ready

        # 加速 _wait_modal_visual 超时以便单测秒跑（不改真实逻辑）
        rr2_nav = _RetryRound2BounceNav()
        fake_clock = {"t": 0.0}
        def _fast_mono() -> float:
            fake_clock["t"] += 0.35
            return fake_clock["t"]
        with mock.patch("holodreams_auto.nav.navigator.time.monotonic", side_effect=_fast_mono):
            rr2_nav._bounce_multi_leader(diff_ready)
        self.assertTrue(any("打开领队切换(2/2)重试" in lbl for _, lbl in rr2_nav.taps))
        self.assertTrue(any(lbl == "领队重切·确认切回原领队" for _, lbl in rr2_nav.taps))

        # (f) 外圈空连结槽 (0,-7)/(-7,0)/(7,0) 为低饱和灰框+「+」号，不被圆形节点 empty 护栏误杀
        empty_sock_frame = np.full((720, 1280, 3), 205, dtype=np.uint8)
        empty_sock_frame[100:600, 100:1100:4] = 225  # 让整帧 std > 5 触发 1.0x 护栏分支
        sock_taps: list[str] = []
        nav_sock = SimpleNamespace(
            cfg=cfg_pc_z,
            touch=None,
            source=SimpleNamespace(size=(1280, 720), grab=lambda: (empty_sock_frame, 0.0)),
            stop=threading.Event(),
            _frame=empty_sock_frame,
            _sleep=lambda _s: None,
            tap=lambda pt, lbl="": sock_taps.append(lbl),
            look=lambda still_ok=False: (Screen.UNKNOWN, [OcrItem(950, 195, 70, 24, "稀有度")]),
        )
        ex_sock = BoardExecutor(nav_sock, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        ex_sock._camera_synced = True
        ex_sock._pan_to_cell = lambda c, r: (560, 354)  # type: ignore[method-assign]
        res_sock = ex_sock._tap_cell_and_inspect(0, -7, "连结槽(0,-7)", allow_zoom=False)
        self.assertEqual(sock_taps, ["面板格(0,-7)·连结槽(0,-7)"])
        self.assertTrue(ex_sock._is_connect_picker_open(res_sock))

        # (g) 开启 skip_if_matched 时：切人先查余点，余点一致直接跳过且零退出重进；余点不一致才退出重进归中再操作
        recenter_args: list[bool] = []
        exit_cnt = {"n": 0}
        ex_sk = BoardExecutor(nav_sock, fast_path=True, dry_run=True, skip_if_matched=True)  # type: ignore[arg-type]
        ex_sk.ensure_on_board = lambda: None  # type: ignore[method-assign]
        def _fake_switch(name, *, force=False, recenter=True):
            recenter_args.append(recenter)
            ex_sk._camera_synced = bool(recenter)
        ex_sk.recenter_member_board = _fake_switch  # type: ignore[method-assign]
        ex_sk._exit_and_reenter_board = lambda: (exit_cnt.__setitem__("n", exit_cnt["n"] + 1) or setattr(ex_sk, "_camera_synced", True))  # type: ignore[method-assign]
        ex_sk._execute_unlock_node = lambda c, r: True  # type: ignore[method-assign]
        ex_sk._dismiss_node_card = lambda: None  # type: ignore[method-assign]
        plan_sk = MemberBoardPlan(member="Tokino Sora", unlock_nodes=[(1, 0)], target_unlocked=[(1, 0)], points_remaining=42)
        # 情况 1：余点一致 -> recenter=False，直接跳过，_exit_and_reenter_board 调 0 次
        ex_sk._should_skip_member_nodes = lambda p: True  # type: ignore[method-assign]
        self.assertEqual(ex_sk._run_member_unlocks(plan_sk), 0)
        self.assertEqual(recenter_args, [False])
        self.assertEqual(exit_cnt["n"], 0)
        # 情况 2：余点不一致 -> recenter=False 先查，发现不符后补调 _exit_and_reenter_board 1 次再解锁
        recenter_args.clear()
        ex_sk._should_skip_member_nodes = lambda p: False  # type: ignore[method-assign]
        self.assertEqual(ex_sk._run_member_unlocks(plan_sk), 1)
        self.assertEqual(recenter_args, [False])
        self.assertEqual(exit_cnt["n"], 1)

        # (h) Windows 启动自动 UAC 提权：非管理员调用 ShellExecuteW("runas") 后立即退出；带 --elevated-retry 防死循环
        from holodreams_auto import gui as gui_mod

        shell_calls: list[tuple] = []
        app_opened = {"n": 0}
        class _FakeApp:
            def __init__(self, config_path="config.yaml", profile=None):
                app_opened["n"] += 1
            def mainloop(self):
                pass
        with (
            mock.patch.object(gui_mod, "_is_windows_admin", return_value=False),
            mock.patch.object(gui_mod, "_set_windows_app_id"),
            mock.patch.object(gui_mod, "HoloDreamsApp", _FakeApp),
            mock.patch.object(gui_mod.ctypes.windll.shell32, "ShellExecuteW", side_effect=lambda *a: (shell_calls.append(a) or 42)),
            mock.patch.object(gui_mod.sys, "argv", ["run_gui.pyw"]),
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("HOLODREAMS_NO_AUTO_ELEVATE", None)
            self.assertEqual(gui_mod.launch_gui("config.yaml"), 0)
        self.assertEqual(len(shell_calls), 1)
        self.assertEqual(shell_calls[0][1], "runas")
        self.assertIn("--elevated-retry", shell_calls[0][3])
        self.assertEqual(app_opened["n"], 0)

        # 带 --elevated-retry 时不再递归提权，直接打开界面
        shell_calls.clear()
        with (
            mock.patch.object(gui_mod, "_is_windows_admin", return_value=False),
            mock.patch.object(gui_mod, "_set_windows_app_id"),
            mock.patch.object(gui_mod, "HoloDreamsApp", _FakeApp),
            mock.patch.object(gui_mod.ctypes.windll.shell32, "ShellExecuteW", side_effect=lambda *a: (shell_calls.append(a) or 42)),
            mock.patch.object(gui_mod.sys, "argv", ["run_gui.pyw", "--elevated-retry"]),
        ):
            self.assertEqual(gui_mod.launch_gui("config.yaml"), 0)
        self.assertEqual(len(shell_calls), 0)
        self.assertEqual(app_opened["n"], 1)

        # (i) 实机全 54 位成员 RapidOCR 真实输出精确匹配且 54×54 零串名碰撞回归
        from holodreams_auto.board_optimizer import HOLOMEM_ALIASES, member_name_matches

        real_board_ocr_samples = {
            "AZKi": "AZKi",
            "Akai Haato": "赤井心",
            "Aki Rosenthal": "亚绮·罗森塔尔",
            "Hakui Koyori": "博衣小夜璃",
            "Himemori Luna": "姬森璐娜",
            "Hoshimachi Suisei": "星街彗星",
            "Houshou Marine": "宝钟玛琳",
            "Inugami Korone": "戌神沁音",
            "Kazama Iroha": "风真伊吕波",
            "La+ Darknesss": "拉普拉斯·暗黑",
            "Momosuzu Nene": "桃铃音音",
            "Nakiri Ayame": "百鬼目",
            "Natsuiro Matsuri": "夏色祭",
            "Nekomata Okayu": "猫又小粥",
            "Omaru Polka": "尾丸波尔卡",
            "Ookami Mio": "大神",
            "Oozora Subaru": "大空昂",
            "Robocosan": "萝卜子",
            "Sakura Miko": "樱巫女",
            "Shirakami Fubuki": "白上吹雪",
            "Shiranui Flare": "不知火芙蕾雅",
            "Shirogane Noel": "白银诺艾尔",
            "Shishiro Botan": "狮白牡丹",
            "Takane Lui": "鹰岭琉依",
            "Tokino Sora": "时乃空",
            "Tokoyami Towa": "常暗永远",
            "Tsunomaki Watame": "角卷绵芽",
            "Usada Pekora": "兔田佩克拉",
            "Yukihana Lamy": "雪花米",
            "Yuzuki Choco": "瘾月巧可",
            "Airani Iofifteen": "Airani lofifteen",
            "Anya Melfissa": "Anya Melfissa",
            "Ayunda Risu": "Ayunda Risu",
            "Kaela Kovalskia": "Kaeta Kovalskia",
            "Kobo Kanaeru": "Kobo Kanaeru",
            "Kureiji Ollie": "Kureiji ollie",
            "Moona Hoshinova": "Moona Hoshinova",
            "Pavolia Reine": "Pavolia Reine",
            "Vestia Zeta": "Vestia Zeta",
            "Fuwawa Abyssgard": "Fuwawa Abyssgard",
            "Hakos Baelz": "Hakos Baelz",
            "IRyS": "IRyS",
            "Koseki Bijou": "Koseki Bijou",
            "Mococo Abyssgard": "Mococo Abyssgard",
            "Mori Calliope": "Mori Calliope",
            "Nerissa Ravencroft": "Nerissa Ravencroft",
            "Ninomae Ina'nis": "Ninomae Ina'nis",
            "Ouro Kronii": "Ouro Kronii",
            "Shiori Novella": "Shiori Novella",
            "Takanashi Kiara": "Takanashi Kiara",
            "Ichijou Ririka": "一条莉莉华",
            "Juufuutei Raden": "儒乌风亭螺钿",
            "Otonose Kanade": "音乃濑奏",
            "Todoroki Hajime": "轰一",
        }
        self.assertEqual(len(real_board_ocr_samples), 54)
        for target_m, real_ocr in real_board_ocr_samples.items():
            matched_all = [m for m in HOLOMEM_ALIASES if member_name_matches(real_ocr, m)]
            self.assertEqual(matched_all, [target_m], f"OCR={real_ocr!r} expected [{target_m}] got {matched_all}")
        self.assertTrue(member_name_matches("缕目", "Nakiri Ayame"))

        # (j) 连结卡筛选抽屉 2 列相邻锚点（夏色祭/雪花菈米 OCR 漏检）+ 顶栏已是 hololive 仍重新跳转归顶
        lm_taps: list[tuple[tuple[int, int], str]] = []
        lm_seq = [
            [OcrItem(860, 165, 90, 24, "选择全部"), OcrItem(865, 642, 36, 18, "重置")],
            [OcrItem(968, 62, 95, 30, "hololive")],
            [OcrItem(971, 67, 90, 23, "hololive"), OcrItem(979, 140, 81, 20, "hololive"), OcrItem(962, 286, 113, 25, "hololiveEN")],
            [OcrItem(860, 306, 60, 24, "5期生"), OcrItem(1097, 374, 42, 24, "音音")],
        ]
        lm_i = {"i": 0}
        def _lm_look(still_ok=False):
            its = lm_seq[min(lm_i["i"], len(lm_seq) - 1)]
            lm_i["i"] += 1
            return Screen.UNKNOWN, its
        nav_lm = SimpleNamespace(
            cfg=cfg_pc_z,
            touch=None,
            source=SimpleNamespace(size=(1280, 720)),
            stop=threading.Event(),
            _frame=frame_ok,
            _sleep=lambda _s: None,
            tap=lambda pt, lbl="": lm_taps.append((tuple(pt), lbl)),
            look=_lm_look,
        )
        ex_lm = BoardExecutor(nav_lm, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        self.assertTrue(ex_lm._filter_connect_cards_by_member("Yukihana Lamy"))
        self.assertTrue(any("选中分支·hololive" in lbl for _, lbl in lm_taps))
        lamy_pt = next(pt for pt, lbl in lm_taps if lbl == "连结卡筛选成员·Yukihana Lamy")
        self.assertLessEqual(abs(lamy_pt[0] - 922), 6)
        self.assertLessEqual(abs(lamy_pt[1] - 386), 6)

        # (k) _pan_to_cell 从左翼 (-10,0) 跳到上红翼 (-6,-8) 必先归中，不斜穿左上角无节点空白区
        desert_exits = {"n": 0}
        ex_ds = BoardExecutor(nav_lm, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        ex_ds._camera_synced = True
        ex_ds._view_zoomed = False
        ex_ds.origin_x = 640.0 - (-10) * 136.0
        ex_ds.origin_y = 360.0
        def _ds_reenter():
            desert_exits["n"] += 1
            ex_ds.origin_x, ex_ds.origin_y = 640.0, 360.0
            ex_ds._camera_synced = True
        ex_ds._exit_and_reenter_board = _ds_reenter  # type: ignore[method-assign]
        ex_ds._pan_to_cell_direct = lambda c, r: (500, 300)  # type: ignore[method-assign]
        self.assertEqual(ex_ds._pan_to_cell(-6, -8), (500, 300))
        self.assertEqual(desert_exits["n"], 1)

        # (l) _execute_unlock_node 点到已解锁外圈连结槽 (7,0) 弹出选卡器时立刻跳过（0 重试、0 退出）；
        #     且 _pinch_zoom_locate_cell 对 row>=5（被底栏遮挡）直接返回 None 走 1.0x 主干平移
        ex_ul_sock = BoardExecutor(nav_pk, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        ul_exits = {"n": 0}
        ex_ul_sock._tap_cell_and_inspect = lambda c, r, lbl, allow_zoom=True: [OcrItem(950, 195, 70, 24, "稀有度")]  # type: ignore[method-assign]
        ex_ul_sock._dismiss_node_card = lambda: None  # type: ignore[method-assign]
        ex_ul_sock._exit_and_reenter_board = lambda: ul_exits.__setitem__("n", ul_exits["n"] + 1)  # type: ignore[method-assign]
        self.assertFalse(ex_ul_sock._execute_unlock_node(7, 0))
        self.assertEqual(ul_exits["n"], 0)
        ex_ul_sock._origin_template = zoom_tpl
        self.assertIsNone(ex_ul_sock._pinch_zoom_locate_cell(0, 6))

        # (m) 红区（及全盘）基于 STANDARD_BOARD_CELLS 的精确最短路径压缩与顺序保证：
        #     1) Korone 红区 (-6,-10)→(-7,-10) 合并为 1 次路径解锁 (-7,-10)，且 (0,-14) 必先于两侧 3×3 节点，绝不漏开 (0,-13)；
        #     2) 半冠 [(0,-9)..(0,-12), (-1,-12..-14)] 拆为 (-1,-12)→(-1,-14) 绝不绕路误开 (0,-13)/(0,-14)；
        #     3) 左红翼 20 格无论有无 kept_nodes 均按真实空洞压成 3~4 次路径解锁（不再退化为 19 次逐格）。
        from holodreams_auto.board_optimizer import STANDARD_BOARD_CELLS, _shortest_path_nodes, compute_unlock_targets

        korone_red_unlocks = [
            (-9, -8), (-7, -10), (-6, -10),
            (-1, -14), (-1, -13), (-1, -12),
            (0, -14), (0, -13), (0, -12), (0, -11), (0, -10), (0, -9), (0, -7),
            (1, -14), (1, -13), (1, -12),
        ]
        korone_red_kept = [
            (-8, -8), (-7, -8), (-6, -8), (-5, -10), (-5, -8), (-4, -10), (-4, -9), (-4, -8), (-4, -7),
            (-3, -8), (-2, -8), (-2, -7), (-1, -8), (-1, -7), (0, -8), (1, -8), (1, -7), (2, -7), (0, -6),
        ]
        k_targets = compute_unlock_targets(korone_red_unlocks, fast_path=True, kept_nodes=korone_red_kept)
        self.assertNotIn((-6, -10), k_targets)
        self.assertIn((-7, -10), k_targets)
        self.assertLess(k_targets.index((0, -14)), k_targets.index((-1, -13)))
        self.assertLess(k_targets.index((0, -14)), k_targets.index((1, -13)))
        # 逐步仿真验证每一步最短路径 100% 唯一、0 误开、100% 覆盖全部 16 格
        sim_u = ({(0, 0), (7, 0), (-7, 0), (0, -7)} | set(korone_red_kept)) - set(korone_red_unlocks)
        valid_g = set(STANDARD_BOARD_CELLS) | set(korone_red_unlocks) | sim_u
        for t in k_targets:
            d, all_n, must_n = _shortest_path_nodes(valid_g, sim_u, t)
            self.assertIsNotNone(d)
            self.assertEqual(all_n, must_n, f"target {t} has ambiguous shortest paths: {all_n} vs {must_n}")
            self.assertTrue(all_n.issubset(set(korone_red_unlocks)), f"target {t} leaks outside plan: {all_n}")
            sim_u |= must_n
        self.assertTrue(set(korone_red_unlocks).issubset(sim_u))

        half_crown = [(0, -9), (0, -10), (0, -11), (0, -12), (-1, -12), (-1, -13), (-1, -14)]
        self.assertEqual(compute_unlock_targets(half_crown, fast_path=True, kept_nodes={(0, -8)}), [(-1, -12), (-1, -14)])

        left_red_arm = [
            (0, -8), (-1, -8), (-2, -8), (-3, -8), (-4, -8), (-5, -8), (-6, -8), (-7, -8), (-8, -8), (-9, -8),
            (-4, -9), (-4, -10), (-5, -10), (-6, -10), (-7, -10), (-4, -7), (-4, -6), (-5, -6), (-6, -6), (-7, -6),
        ]
        # 从 (0,-7) 出发时，因 (-1,-7) 与 (0,-8) 构成 2×2 旁路，必须先点 (0,-8) 防止误开 (-1,-7)，再 3 次末端一键连开其余 19 格
        left_from_sock = compute_unlock_targets(left_red_arm, fast_path=True, kept_nodes={(0, -7)})
        self.assertEqual(left_from_sock[0], (0, -8))
        self.assertEqual(set(left_from_sock), {(0, -8), (-9, -8), (-7, -10), (-7, -6)})
        # 若 (0,-8) 已激活，其余 19 格直接压为 3 次末端路径解锁
        self.assertEqual(
            set(compute_unlock_targets([p for p in left_red_arm if p != (0, -8)], fast_path=True, kept_nodes={(0, -7), (0, -8)})),
            {(-9, -8), (-7, -10), (-7, -6)},
        )
        # 未提供 kept_nodes 时，依赖 STANDARD_BOARD_CELLS 自动识别全部红区空洞，从旧版 19 次逐格压至 <=6 次（仅保留 (-1,-7)/(-2,-7) 潜在旁路口）
        self.assertLessEqual(len(compute_unlock_targets(left_red_arm, fast_path=True, kept_nodes=None)), 6)

        # (n) 右上翼 (6,-3) 大幅向下拖拽（左半屏 col=3..6,row=-1..-2 全空白，仅右上角 (7,-1)/(8,-1) 有节点）
        #     _measure_board_shift 必须靠右上补锚精确测出 (-216, +240)，绝不产生 136px 垂直周期漂移导致 (574,187) 判空
        from holodreams_auto.board_optimizer import _measure_board_shift

        def _render_right_wing(ox: float, oy: float) -> np.ndarray:
            img = np.full((720, 1280, 3), (225, 220, 230), dtype=np.uint8)
            wing_cells = [
                (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0),
                (7, -1), (8, -1), (7, -2), (7, -3), (6, -3), (8, -3), (9, -3),
                (7, 1), (8, 1),
            ]
            for idx, (c, r) in enumerate(wing_cells):
                cx, cy = round(ox + c * 136.0), round(oy + r * 136.0)
                if -50 <= cx <= 1330 and -50 <= cy <= 770:
                    cv2.circle(img, (cx, cy), 40, (90 + (idx * 17) % 120, 110, 190), -1)
                    cv2.circle(img, (cx, cy), 40, (50, 50, 50), 3)
                    cv2.putText(img, f"{c},{r}", (cx - 24, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            # 模拟底栏遮挡 (y >= 595)
            img[595:, :] = (240, 200, 60)
            return img

        f_before = _render_right_wing(-40.0, 360.0)
        f_after = _render_right_wing(-40.0 - 216.0, 360.0 + 240.0)
        meas = _measure_board_shift(f_before, f_after, expected=(-216.0, 240.0), tol=95.0)
        self.assertIsNotNone(meas)
        assert meas is not None
        self.assertLessEqual(abs(meas[0] - (-216.0)), 3.0, f"dx drift: {meas}")
        self.assertLessEqual(abs(meas[1] - 240.0), 3.0, f"dy drift: {meas}")

        # (o) 余点一致跳过：个位余点 "I"→"1" 容错 + 首帧漏读自动补读 + 阶段1跳过后阶段2直接免切人跳过
        skip_frames = [
            [],  # 第 1 帧刚切人尚未渲染完，余点/解锁数均空
            [OcrItem(860, 48, 22, 24, "I"), OcrItem(920, 650, 90, 26, "解锁数 59")],  # 第 2 帧把 "1" 误读为 "I"
        ]
        skip_i = {"i": 0}
        def _skip_look(still_ok=False):
            its = skip_frames[min(skip_i["i"], len(skip_frames) - 1)]
            skip_i["i"] += 1
            return Screen.UNKNOWN, its
        nav_skip = SimpleNamespace(
            cfg=cfg_pc_z,
            touch=None,
            source=SimpleNamespace(size=(1280, 720)),
            stop=threading.Event(),
            _frame=np.zeros((720, 1280, 3), dtype=np.uint8),
            ocr=None,
            _sleep=lambda _s: None,
            tap=lambda pt, lbl="": None,
            look=_skip_look,
        )
        ex_skip = BoardExecutor(nav_skip, fast_path=True, dry_run=False, skip_if_matched=True)  # type: ignore[arg-type]
        korone_plan = MemberBoardPlan(
            member="Inugami Korone",
            reset_nodes=[(-7, 1)],
            unlock_nodes=[(0, -14)],
            target_unlocked=[(0, r) for r in range(-14, 1)] + [(c, 0) for c in range(1, 46)],
            points_spent=170,
            points_total=171,
            points_remaining=1,
        )
        self.assertTrue(ex_skip._should_skip_member_nodes(korone_plan))
        self.assertEqual(skip_i["i"], 2)
        # 阶段 1 已记录该成员跳过后，阶段 2 _run_member_unlocks 应 0 切人、0 点格直接跳过
        ex_skip.recenter_member_board = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not switch in stage 2"))  # type: ignore[method-assign]
        ex_skip._execute_unlock_node = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not tap node in stage 2"))  # type: ignore[method-assign]
        self.assertEqual(ex_skip._run_member_unlocks(korone_plan), 0)

        # (p) _bounce_multi_leader 第 2 轮「切回原领队/确认」偶发被淡入吞掉（弹窗仍未关闭）时，自动补点切回并再次确认
        class _SwallowConfirmR2Nav(_RetryRound2BounceNav):
            def __init__(self) -> None:
                super().__init__()
                self._r2_confirm_tries = 0

            def tap(self, pt, label: str = "") -> None:
                self.taps.append((tuple(pt), label))
                if "打开领队切换(1/2)" in label:
                    self._stage = 1
                elif "确认其他领队" in label:
                    self._stage = 2
                elif "打开领队切换(2/2)" in label:
                    self._stage = 3
                elif "确认切回原领队" in label:
                    self._r2_confirm_tries += 1
                    # 第 1 次确认模拟被吞（弹窗仍在 stage=3），补点确认后成功关闭回到难度页 stage=4
                    if self._r2_confirm_tries >= 2:
                        self._stage = 4

        sw_nav = _SwallowConfirmR2Nav()
        sw_clock = {"t": 0.0}
        def _sw_mono() -> float:
            sw_clock["t"] += 0.35
            return sw_clock["t"]
        with mock.patch("holodreams_auto.nav.navigator.time.monotonic", side_effect=_sw_mono):
            sw_nav._bounce_multi_leader(diff_ready)
        self.assertEqual(sw_nav._stage, 4)
        self.assertTrue(any(lbl == "领队重切·补点切回原领队" for _, lbl in sw_nav.taps))
        self.assertTrue(any(lbl == "领队重切·补点确认切回原领队" for _, lbl in sw_nav.taps))

        # (q) 野排清体力遇到 MULTI_CONTINUE 必须点「结束游戏」退回大厅核验体力，余体为 0 时立刻抛 LbExhausted 不再继续匹配；
        #     且共同演出若倒计时结束已直接进入实机演奏画面，start_live 立即接管而非白等 150s 超时报错
        from holodreams_auto.runner import LbExhausted

        class _MultiContinueZeroLbNav(GameNavigator):
            def __init__(self, clear_boost: bool = True) -> None:
                c = Config()
                c.loop.clear_boost = clear_boost
                c.game.lb_refill = False
                super().__init__(c, source=None, touch=None, ocr=None)
                self._step = 0
                self.taps: list[str] = []

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, _pt, label: str = "") -> None:
                self.taps.append(label)
                if "结束游戏" in label:
                    self._step = 1

            def look(self, still_ok: bool = False):
                if self._step == 0:
                    its = [
                        OcrItem(440, 260, 260, 30, "是否继续共同演出"),
                        OcrItem(420, 405, 150, 30, "玩同一个游戏"),
                        OcrItem(720, 405, 130, 30, "结束游戏"),
                    ]
                    self.last_screen = Screen.MULTI_CONTINUE
                    self._items = its
                    return Screen.MULTI_CONTINUE, its
                its = [
                    OcrItem(70, 35, 160, 32, "共同演出"),
                    OcrItem(920, 280, 180, 32, "GRADE MODE"),
                    OcrItem(1030, 34, 90, 28, "0/10"),
                ]
                self.last_screen = Screen.MULTI_TOP
                self._items = its
                return Screen.MULTI_TOP, its

        mc_nav = _MultiContinueZeroLbNav(clear_boost=True)
        with self.assertRaises(LbExhausted):
            mc_nav.ensure_unit_confirm(live_mode="multi_grade", boost_cost=5)
        self.assertTrue(any("结束游戏" in lbl for lbl in mc_nav.taps))
        self.assertFalse(any("玩同一个游戏" in lbl for lbl in mc_nav.taps))

        class _MultiAlreadyPlayingNav(GameNavigator):
            def __init__(self) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)

            def _sleep(self, _s: float) -> None:
                pass

            def look(self, still_ok: bool = False):
                its = [
                    OcrItem(140, 30, 100, 28, "SCORE"),
                    OcrItem(1000, 30, 80, 28, "LIFE"),
                    OcrItem(960, 140, 120, 32, "COMBO"),
                ]
                self.last_screen = Screen.UNKNOWN
                self._items = its
                return Screen.UNKNOWN, its

        ap_nav = _MultiAlreadyPlayingNav()
        lbl_ap, cost_ap = ap_nav.start_live(difficulty="expert", live_mode="multi_grade", auto_live=True, boost_cost=5)
        self.assertEqual(lbl_ap[1], "expert")
        self.assertEqual(cost_ap, 0)

        # (r) _sync_origin_after_card 防 1 格周期漂移：越界 136px 假峰必判失步 + 落点为空白必判失步，
        #     但正常解锁刚结束的白色闪光帧（classify=locked）绝不误报失步，且居中到 661px (+21px) 正常放行
        ex_sync = BoardExecutor(nav_skip, fast_path=True, dry_run=False)  # type: ignore[arg-type]
        ex_sync.origin_x, ex_sync.origin_y = 602.0 - 10 * 136.0, 412.0 - 2 * 136.0
        ex_sync._camera_synced = True
        ex_sync._pre_card_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        ex_sync._pre_card_cell = (10, 2)
        with mock.patch("holodreams_auto.board_optimizer._measure_board_shift", return_value=(0.0, -136.0)):
            ex_sync._sync_origin_after_card(expect_state="unlocked")
        self.assertFalse(ex_sync._camera_synced)

        # 刚解锁完节点中心仍有白光闪光（低饱和度判为 locked）且落点在 (661, 360) 时，不应误判失步
        frame_flash_node = np.full((720, 1280, 3), (220, 215, 225), dtype=np.uint8)
        cv2.circle(frame_flash_node, (661, 360), 40, (240, 240, 240), -1)
        cv2.circle(frame_flash_node, (661, 360), 40, (200, 180, 150), 3)
        cv2.circle(frame_flash_node, (661, 360), 16, (160, 160, 160), 2)
        nav_skip._frame = frame_flash_node
        ex_sync.origin_x, ex_sync.origin_y = 574.0, 360.0 + 14 * 136.0
        ex_sync._camera_synced = True
        ex_sync._pre_card_frame = frame_flash_node.copy()
        ex_sync._pre_card_cell = (0, -14)
        with mock.patch("holodreams_auto.board_optimizer._measure_board_shift", return_value=(87.0, 0.0)):
            ex_sync._sync_origin_after_card(expect_state="unlocked")
        self.assertTrue(ex_sync._camera_synced)

        # 若同步后落点为空白无节点区（即使位移在界内），视觉自检仍必须立即标失步
        frame_blank_spot = np.full((720, 1280, 3), (220, 215, 225), dtype=np.uint8)
        frame_blank_spot[100:200, 100:200] = (40, 40, 40)  # 让整帧 std > 5
        nav_skip._frame = frame_blank_spot
        ex_sync.origin_x, ex_sync.origin_y = 574.0, 360.0 + 14 * 136.0
        ex_sync._camera_synced = True
        ex_sync._pre_card_frame = frame_blank_spot.copy()
        ex_sync._pre_card_cell = (0, -14)
        with mock.patch("holodreams_auto.board_optimizer._measure_board_shift", return_value=(66.0, 0.0)):
            ex_sync._sync_origin_after_card(expect_state="unlocked")
        self.assertFalse(ex_sync._camera_synced)

        # (s) _bounce_multi_leader 首屏原领队 (scrolled_steps=0) 第 2 轮即使模板轻度失配也绝不上下反复拖拽，
        #     且绝不被远处相似头像 (955,472) 劫持，直接精准切回原位 (698,470)
        leader_f2_dim = leader_f2.copy()
        # 在 (698,470) 轻度破坏亮度使模板得分低于 0.72，同时在 (955,472) 放一个高相似度但 <0.92 的干扰头像
        leader_f2_dim[434:490, 670:726] = np.clip(leader_f2_dim[434:490, 670:726].astype(np.int16) // 3 + 80, 0, 255).astype(np.uint8)
        decoy = leader_f1[434:490, 670:726].copy()
        decoy[:18, :18] = (20, 220, 220)  # 制造约 ~0.85 的近似干扰项
        leader_f2_dim[434:490, 927:983] = decoy

        class _NoScrollBounceNav(_FastBounceNav):
            def __init__(self) -> None:
                super().__init__()
                frames = [diff_bg, leader_f1, diff_bg, leader_f2_dim, diff_bg]
                self.source = SimpleNamespace(size=(1280, 720), grab=lambda: (frames[min(self._stage, 4)], 0.0))
                self.swipes = 0

            def swipe(self, *a, **kw) -> None:
                self.swipes += 1

        ns_nav = _NoScrollBounceNav()
        ns_nav._bounce_multi_leader(diff_ready)
        self.assertEqual(ns_nav.swipes, 0)
        ns_restore = next(pt for pt, lbl in ns_nav.taps if lbl == "领队重切·切回原领队")
        self.assertLessEqual(abs(ns_restore[0] - 698), 4)
        self.assertLessEqual(abs(ns_restore[1] - 470), 4)

        # (t) 外圈连结槽 (7,0)/(-7,0)/(0,-7) 不再无条件视为已解锁起点：
        #     新开或重置 (1,0)..(6,0) 时，解锁只点 1 次 (6,0)、重置只点 1 次 (1,0)；仅当内侧格已保留时外圈槽才生效
        from holodreams_auto.board_optimizer import compute_reset_roots

        arm_r = [(c, 0) for c in range(1, 7)]
        arm_l = [(-c, 0) for c in range(1, 7)]
        arm_t = [(0, -r) for r in range(1, 7)]
        self.assertEqual(compute_unlock_targets(arm_r, fast_path=True, kept_nodes=[]), [(6, 0)])
        self.assertEqual(compute_reset_roots(arm_r, kept_nodes=[]), [(1, 0)])
        self.assertEqual(compute_unlock_targets(arm_l, fast_path=True, kept_nodes=[]), [(-6, 0)])
        self.assertEqual(compute_reset_roots(arm_l, kept_nodes=[]), [(-1, 0)])
        self.assertEqual(compute_unlock_targets(arm_t, fast_path=True, kept_nodes=[]), [(0, -6)])
        self.assertEqual(compute_reset_roots(arm_t, kept_nodes=[]), [(0, -1)])
        # 内侧 (6,0) 已在 kept_nodes 中时，外圈槽 (7,0) 正常视为已解锁，(8,0)→(9,0) 压成 1 次 (9,0)
        self.assertEqual(compute_unlock_targets([(8, 0), (9, 0)], fast_path=True, kept_nodes=[(6, 0)]), [(9, 0)])

        # (u) 多成员 skip_if_matched=True：成员 A 在阶段 1 命中跳过后切去成员 B，阶段 2 轮到无连结卡的成员 A
        #     必须复用阶段 1 缓存的校验结果，绝不对成员 B 的当前画面调 _verify_member_points 误触发全盘校准；
        #     同时校验 _auto_reconcile_on_mismatch 在 unlocked_match=None 时绝不误跳漏开解锁，且 reconcile_connect_cards 正确累加。
        active_scr = {"member": "Tokino Sora"}
        verify_calls: list[tuple[str, str]] = []
        reconcile_calls: list[str] = []

        def _mm_look(still_ok=False):
            if active_scr["member"] == "Tokino Sora":
                return Screen.UNKNOWN, [
                    OcrItem(860, 48, 40, 24, "10"),
                    OcrItem(920, 650, 90, 26, "解锁数 2"),
                ]
            return Screen.UNKNOWN, [
                OcrItem(860, 48, 40, 24, "99"),
                OcrItem(920, 650, 90, 26, "解锁数 5"),
            ]

        nav_mm = SimpleNamespace(
            cfg=cfg_pc_z,
            touch=None,
            source=SimpleNamespace(size=(1280, 720)),
            stop=threading.Event(),
            _frame=np.zeros((720, 1280, 3), dtype=np.uint8),
            ocr=None,
            _sleep=lambda _s: None,
            tap=lambda pt, lbl="": None,
            look=_mm_look,
        )
        ex_mm = BoardExecutor(nav_mm, fast_path=True, dry_run=False, equip_connect_cards=False, skip_if_matched=True)  # type: ignore[arg-type]
        ex_mm.ensure_on_board = lambda: None  # type: ignore[method-assign]
        ex_mm._exit_and_reenter_board = lambda: setattr(ex_mm, "_camera_synced", True)  # type: ignore[method-assign]
        ex_mm._dismiss_node_card = lambda **kw: None  # type: ignore[method-assign]
        def _mm_switch(member_name: str, **kw) -> None:
            active_scr["member"] = member_name
            ex_mm._active_member = member_name
            ex_mm._camera_synced = True
        ex_mm.recenter_member_board = _mm_switch  # type: ignore[method-assign]
        ex_mm._execute_reset_node = lambda c, r: True  # type: ignore[method-assign]
        ex_mm._execute_unlock_node = lambda c, r: True  # type: ignore[method-assign]
        orig_verify_mm = ex_mm._verify_member_points
        def _traced_verify_mm(pl, *, phase="点数校验"):
            verify_calls.append((pl.member, active_scr["member"]))
            return orig_verify_mm(pl, phase=phase)
        ex_mm._verify_member_points = _traced_verify_mm  # type: ignore[method-assign]
        def _traced_reconcile_mm(pl, info):
            reconcile_calls.append(pl.member)
            out = dict(info)
            if pl.member == "Robocosan":
                out["reconcile_connect_cards"] = 1
            return out
        ex_mm._auto_reconcile_on_mismatch = _traced_reconcile_mm  # type: ignore[method-assign]

        m_a = MemberBoardPlan(
            member="Tokino Sora",
            reset_nodes=[(1, 0)],
            unlock_nodes=[(2, 0)],
            target_unlocked=[(1, 0), (2, 0)],
            points_spent=2,
            points_total=12,
            points_remaining=10,
        )
        m_b = MemberBoardPlan(
            member="Robocosan",
            reset_nodes=[(1, 0)],
            unlock_nodes=[(2, 0)],
            target_unlocked=[(1, 0), (2, 0)],
            points_spent=2,
            points_total=12,
            points_remaining=10,
        )
        res_mm = ex_mm.execute_plan(BoardPlan(members=[m_a, m_b]))
        # 成员 A 在阶段 2 绝不能对着成员 B 画面调 _verify_member_points，也绝不误触发自动校准
        self.assertFalse(any(pm == "Tokino Sora" for pm, _ in verify_calls), f"unexpected verify on A: {verify_calls}")
        self.assertNotIn("Tokino Sora", reconcile_calls)
        self.assertTrue(res_mm["Tokino Sora"]["points_match"])
        self.assertEqual(res_mm["Tokino Sora"]["game_points_remaining"], 10)
        self.assertEqual(res_mm["Robocosan"]["connect_cards"], 1)

        # _auto_reconcile_on_mismatch：当 expected_unlocked_range 存在但 unlocked_match=None（OCR 漏读）时，不得跳过漏开解锁
        ex_rec_u = BoardExecutor(nav_mm, fast_path=True, dry_run=False, equip_connect_cards=False)  # type: ignore[arg-type]
        ex_rec_u.scan_member_board = lambda _m: {"unlocked": {(1, 0)}, "locked": {(2, 0)}}  # type: ignore[method-assign]
        ex_rec_u._run_member_resets = lambda _p: 1  # type: ignore[method-assign]
        unlock_called_rec = {"n": 0}
        def _rec_u_unlock(_p):
            unlock_called_rec["n"] += 1
            return 1
        ex_rec_u._run_member_unlocks = _rec_u_unlock  # type: ignore[method-assign]
        ex_rec_u._verify_member_points = lambda _p, phase="": {  # type: ignore[method-assign]
            "game_points_remaining": 10,
            "expected_points_remaining": 10,
            "points_match": True,
            "game_unlocked": None,
            "expected_unlocked_range": [2, 2],
            "unlocked_match": None,
        }
        ex_rec_u._auto_reconcile_on_mismatch(
            MemberBoardPlan(member="Tokino Sora", target_unlocked=[(2, 0)], points_remaining=10),
            {"points_match": False, "unlocked_match": False, "game_points_remaining": 12, "expected_points_remaining": 10},
        )
        self.assertEqual(unlock_called_rec["n"], 1)

    def test_pc_rhythm_keyboard_mode_120fps_and_16_9_scaling(self) -> None:
        import time

        from holodreams_auto.config import DeviceConfig, TouchParams, VisionPlayParams
        from holodreams_auto.device.pc_win32 import Win32FrameSource, Win32Touch
        from holodreams_auto.geometry import Geometry
        from holodreams_auto.player.clock import now as _clock_now
        from holodreams_auto.player.vision import VisionPlayer, VisionStats, _TouchWorker

        # (1) PC 6 键模式（is_keyboard_lanes=True）：绝不溢出到 finger>=6 或邻轨，滑键转短按，斜滑平顺换轨
        class _FakeKBBackend:
            is_keyboard_lanes = True

            def __init__(self) -> None:
                self.events: list[tuple[str, int, float]] = []

            def down(self, finger: int, x: int, y: int) -> None:
                self.events.append(("down", finger, _clock_now()))

            def move(self, finger: int, x: int, y: int) -> None:
                self.events.append(("move", finger, _clock_now()))

            def up(self, finger: int) -> None:
                self.events.append(("up", finger, _clock_now()))

            def flush(self) -> None:
                pass

            def release_all(self) -> None:
                self.events.append(("release_all", -1, _clock_now()))

            def tap(self, x: int, y: int, hold_s: float = 0.06) -> None:
                pass

            def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_s: float = 0.35, steps: int = 16) -> None:
                pass

        kb = _FakeKBBackend()
        worker = _TouchWorker(kb, TouchParams(tap_hold_ms=20.0, max_fingers=10))
        try:
            t0 = _clock_now()
            # 连续同轨高密点击 + 滑键：全部必须落在 lane 2，且绝无 move 事件
            f1 = worker.schedule_tap(2, 500, 580, t0 + 0.005, 0.025)
            f2 = worker.schedule_flick(2, 500, 580, t0 + 0.015, 110, 0.044, 3)
            self.assertEqual(f1, 2)
            self.assertEqual(f2, 2)
            # 刚触发的 tap 原地升级 flick 时不增加多余滑动
            f3 = worker.upgrade_flick(f2, 2, 500, 580, t0 + 0.018, 110, 0.044, 3)
            self.assertEqual(f3, 2)
            # 斜滑换轨：lane 1 -> lane 3 必须返回新轨 3，并先按 3 后抬 1
            fh = worker.start_hold(1, 300, 580, t0 + 0.060)
            self.assertEqual(fh, 1)
            fh2 = worker.move_hold(fh, 700, 580, t0 + 0.080, target_lane=3)
            self.assertEqual(fh2, 3)
            worker.flick_release_hold(fh2, 700, 580, t0 + 0.110, 110, 0.044, 3)
            time.sleep(0.18)
        finally:
            worker.close()

        ops = [(op, f) for op, f, _ in kb.events]
        # 禁止出现任何 move 或 finger>=6 鼠标溢出
        self.assertFalse(any(op == "move" for op, _ in ops), f"PC 键盘模式不应发送 move: {ops}")
        self.assertTrue(all(f in (-1, 0, 1, 2, 3, 4, 5) for _, f in ops), f"手指编号越界: {ops}")
        # lane 2 连续两击之间必须有 up 边沿
        l2_ops = [op for op, f in ops if f == 2]
        self.assertGreaterEqual(l2_ops.count("down"), 2, f"lane 2 应至少触发 2 次 down: {l2_ops}")
        self.assertIn("up", l2_ops[l2_ops.index("down") + 1 :], f"lane 2 连打缺少中间 up 边沿: {l2_ops}")
        # 斜滑换轨顺序：down(3) 先于 up(1)，最后 up(3)
        idx_down3 = ops.index(("down", 3))
        idx_up1 = ops.index(("up", 1))
        idx_up3 = ops.index(("up", 3))
        self.assertLess(idx_down3, idx_up1, f"斜滑换轨应先按新轨再松旧轨: {ops}")
        self.assertLess(idx_up1, idx_up3, f"新轨应持续到尾滑抬起: {ops}")

        # (2) Win32Touch.is_keyboard_lanes 属性与 Win32FrameSource.grab_region 存在性校验
        dcfg = DeviceConfig(backend="pc", pc_lane_keys="S,D,F,J,K,L")
        src_dummy = Win32FrameSource(dcfg)
        touch_dummy = Win32Touch(dcfg, src_dummy)
        self.assertTrue(touch_dummy.is_keyboard_lanes)
        self.assertTrue(callable(getattr(src_dummy, "grab_region", None)))
        self.assertTrue(callable(getattr(src_dummy, "grab_foreground", None)))
        src_dummy.close()

        # (3) 任意 16:9 分辨率（720p / 900p / 1080p / 1440p）工作网格一致性 + 120 FPS 在线测速
        res_cases = [(1280, 720, 2), (1920, 1080, 3), (2560, 1440, 4), (1600, 900, 0)]
        ref_sub_shape: tuple[int, int] | None = None
        for w, h, expected_stride in res_cases:
            geo = Geometry(w, h)
            vp = VisionPlayer(
                geo,
                VisionPlayParams(lookahead_top=0.24, lookahead_bottom=0.045, lead_ms=72.0),
                TouchParams(),
                note_speed=9.0,
                record_only=True,
            )
            self.assertEqual(vp._fast_stride, expected_stride, f"{w}x{h} stride 异常")
            # 所有 16:9 分辨率均规约至与 720p 等价的 360p 网格（偏差 ≤ 2px）
            if ref_sub_shape is None:
                ref_sub_shape = (vp._sub_h, vp._sub_w)
            else:
                self.assertLessEqual(abs(vp._sub_h - ref_sub_shape[0]), 2, f"{w}x{h} sub_h={vp._sub_h} vs {ref_sub_shape[0]}")
                self.assertLessEqual(abs(vp._sub_w - ref_sub_shape[1]), 2, f"{w}x{h} sub_w={vp._sub_w} vs {ref_sub_shape[1]}")

            # 合成 120 FPS 下落音符（真速度 = init_v * 1.20，高于 2px 降采样量化步长），验证 8.33ms 帧间隔下在线测速生效且准确检测
            bg = np.full((h, w, 3), 24, dtype=np.uint8)
            stats = VisionStats()
            t_cur = 1.0
            vp.step(bg, t_cur, stats, record_only=True)
            scale = h / 720.0
            true_v_px_ms = vp._init_v_px_ms * 1.20
            init_v = vp._init_v_px_ms
            lx0, lx1 = vp.lane_cols_head[3]
            note_h = int(round(36 * scale))
            y_bot_start = float(vp.y_top + vp._trig_idx() + 6 * scale)
            for fi in range(1, 14):
                t_cur += 1.0 / 120.0
                frame = bg.copy()
                yb = int(round(y_bot_start + true_v_px_ms * (fi * (1000.0 / 120.0))))
                yt = max(0, yb - note_h)
                if yt < h and yb > 0:
                    frame[yt : min(h, yb), lx0:lx1] = (235, 240, 245)
                vp.step(frame, t_cur, stats, record_only=True)
            self.assertGreaterEqual(stats.taps, 1, f"{w}x{h} @ 120 FPS 未检出合成下落音符")
            self.assertAlmostEqual(vp._ema_dt_s, 1.0 / 120.0, delta=0.002, msg=f"{w}x{h} 120 FPS EMA 收敛异常")
            self.assertGreater(vp._est_v_px_ms, init_v, f"{w}x{h} @ 120 FPS 在线速度自校准未更新")

        # (4) PC 键盘模式短绿条最小保底时长 (>=55ms) + 宽音符暗谷双押判别
        w4, h4 = 1280, 720
        geo4 = Geometry(w4, h4)
        kb4 = _FakeKBBackend()
        rec_evs: list[dict[str, object]] = []
        vp4 = VisionPlayer(
            geo4,
            VisionPlayParams(lookahead_top=0.24, lookahead_bottom=0.045, lead_ms=22.0),
            TouchParams(),
            backend=kb4,
            note_speed=9.0,
            record_only=True,
            trace_hook=lambda _s, _t, _m, evs: rec_evs.extend(evs),
        )
        bg4 = np.full((h4, w4, 3), 24, dtype=np.uint8)
        stats4 = VisionStats()
        dummy_worker = object()
        t4 = 1.0
        vp4._step_crop(bg4[vp4.y_top : vp4.y_bot], t4, stats4, True, dummy_worker)  # type: ignore[arg-type]

        # 合成极短绿条：t=1.017 入窗带绿筋，t=1.034 绿条消失，校验调度时长 >= 54ms
        hx0, hx1 = vp4.lane_cols_head[1]
        y_trig = vp4.y_top + vp4._trig_idx()
        f_hold = bg4.copy()
        f_hold[vp4.y_top : y_trig + 4, hx0:hx1] = (40, 220, 40)
        f_hold[y_trig + 2 : y_trig + 22, hx0:hx1] = (230, 250, 230)
        t4 += 1.0 / 60.0
        vp4._step_crop(f_hold[vp4.y_top : vp4.y_bot], t4, stats4, True, dummy_worker)  # type: ignore[arg-type]
        # 持续 2 帧 / >=16ms 无丝带后安全释放（Round 12 防止 125 FPS 单帧抖动误断）
        t4 += 1.0 / 60.0
        vp4._step_crop(bg4[vp4.y_top : vp4.y_bot], t4, stats4, True, dummy_worker)  # type: ignore[arg-type]
        t4 += 1.0 / 60.0
        vp4._step_crop(bg4[vp4.y_top : vp4.y_bot], t4, stats4, True, dummy_worker)  # type: ignore[arg-type]

        h_starts = [e for e in rec_evs if e["kind"] == "hold_start" and e["lane"] == 1]
        h_rels = [e for e in rec_evs if e["kind"] in ("hold_release", "hold_flick_end") and e["lane"] == 1]
        self.assertEqual(len(h_starts), 1, f"短绿条未触发 hold_start: {rec_evs}")
        self.assertEqual(len(h_rels), 1, f"短绿条未触发 release: {rec_evs}")
        sched_down = float(h_starts[0]["t"]) + float(h_starts[0]["delay_s"])  # type: ignore[arg-type]
        sched_up = float(h_rels[0]["t"]) + float(h_rels[0]["delay_s"])  # type: ignore[arg-type]
        self.assertGreaterEqual(sched_up - sched_down, 0.054, f"PC 短绿条保底时长不足: {sched_up - sched_down:.4f}s")

        # 宽音符（中央带亮峰，无暗谷）应去重仅按 1 键；相邻双押（轨间有暗缝）应按 2 键
        l2_x0, l2_x1 = vp4.lane_cols_head[2]
        l3_x0, l3_x1 = vp4.lane_cols_head[3]
        gap_mid = (l2_x1 + l3_x0) // 2
        f_wide = bg4.copy()
        f_wide[y_trig + 4 : y_trig + 28, l2_x0:l3_x1] = (80, 225, 230)
        f_wide[y_trig + 4 : y_trig + 28, gap_mid - 3 : gap_mid + 3] = (255, 255, 255)
        rec_evs.clear()
        t4 += 0.25
        vp4._step_crop(bg4[vp4.y_top : vp4.y_bot], t4, stats4, True, dummy_worker)  # type: ignore[arg-type]
        t4 += 1.0 / 60.0
        vp4._step_crop(f_wide[vp4.y_top : vp4.y_bot], t4, stats4, True, dummy_worker)  # type: ignore[arg-type]
        wide_hits = [e for e in rec_evs if e["kind"] in ("tap", "flick") and e["lane"] in (2, 3)]
        self.assertEqual(len(wide_hits), 1, f"中央带亮峰的宽键应去重为 1 键: {wide_hits}")

        f_split = bg4.copy()
        f_split[y_trig + 4 : y_trig + 28, l2_x0:l2_x1] = (235, 240, 245)
        f_split[y_trig + 4 : y_trig + 28, l3_x0:l3_x1] = (235, 240, 245)
        f_split[y_trig + 4 : y_trig + 28, gap_mid - 2 : gap_mid + 2] = (90, 95, 100)
        rec_evs.clear()
        t4 += 0.30
        vp4._step_crop(bg4[vp4.y_top : vp4.y_bot], t4, stats4, True, dummy_worker)  # type: ignore[arg-type]
        t4 += 1.0 / 60.0
        vp4._step_crop(f_split[vp4.y_top : vp4.y_bot], t4, stats4, True, dummy_worker)  # type: ignore[arg-type]
        split_hits = [e for e in rec_evs if e["kind"] in ("tap", "flick") and e["lane"] in (2, 3)]
        self.assertEqual(len(split_hits), 2, f"带暗缝的相邻双押不应被吞键: {split_hits}")

    def test_vision_player_round8_anti_double_trigger_and_seam_guard(self) -> None:
        from holodreams_auto.config import TouchParams, VisionPlayParams
        from holodreams_auto.geometry import Geometry, Span
        from holodreams_auto.player.vision import VisionPlayer, VisionStats

        class _FakeKB:
            is_keyboard_lanes = True

            def down(self, *_a) -> None:
                pass

            def move(self, *_a) -> None:
                pass

            def up(self, *_a) -> None:
                pass

            def flush(self) -> None:
                pass

            def release_all(self) -> None:
                pass

        w, h = 1280, 720
        geo = Geometry(w, h)
        bg = np.full((h, w, 3), 24, dtype=np.uint8)
        evs: list[dict[str, object]] = []
        vp = VisionPlayer(
            geo,
            VisionPlayParams(lookahead_top=0.24, lookahead_bottom=0.045, lead_ms=22.0),
            TouchParams(),
            backend=_FakeKB(),  # type: ignore[arg-type]
            note_speed=9.0,
            record_only=True,
            trace_hook=lambda _s, _t, _m, e: evs.extend(e),
        )
        stats = VisionStats()
        dummy_worker = object()
        t = 1.0
        vp._step_crop(bg[vp.y_top : vp.y_bot], t, stats, True, dummy_worker)  # type: ignore[arg-type]

        # 1. 中缝 L2.5 顶部浅层静态「PERFECT」残影（仅占 trig_s 顶部 6 个子行 = 12 像素高）连续 10 帧绝不自激连发
        y_trig = vp.y_top + vp._trig_idx()
        sx0, sx1 = geo.row_range(Span(11.0, 13.0), (vp.y_mid + vp.y_bot) / 2.0, shrink=0.0)
        f_perfect_text = bg.copy()
        f_perfect_text[y_trig : y_trig + 12, sx0:sx1] = (230, 240, 250)
        for _ in range(10):
            t += 1.0 / 60.0
            vp._step_crop(f_perfect_text[vp.y_top : vp.y_bot], t, stats, True, dummy_worker)  # type: ignore[arg-type]
        self.assertEqual(stats.taps + stats.flicks, 0, f"顶部静态判定字残影不应触发任何音符: {evs}")

        # 2. 粉键主条与其上方悬浮 ^ 箭头之间出现 2 帧暗缝，83ms 后箭头入窗仍只触发 1 次 Flick
        evs.clear()
        t += 0.20
        vp._step_crop(bg[vp.y_top : vp.y_bot], t, stats, True, dummy_worker)  # type: ignore[arg-type]
        l1x0, l1x1 = vp.lane_cols_head[1]
        f_pink_bar = bg.copy()
        f_pink_bar[y_trig + 2 : y_trig + 20, l1x0:l1x1] = (145, 95, 245)
        f_pink_arrow = bg.copy()
        f_pink_arrow[y_trig + 4 : y_trig + 20, l1x0:l1x1] = (145, 95, 245)

        t += 1.0 / 60.0
        vp._step_crop(f_pink_bar[vp.y_top : vp.y_bot], t, stats, True, dummy_worker)  # type: ignore[arg-type]
        t += 1.0 / 60.0
        vp._step_crop(f_pink_bar[vp.y_top : vp.y_bot], t, stats, True, dummy_worker)  # type: ignore[arg-type]
        # 2 帧暗缝（~33ms）
        t += 1.0 / 60.0
        vp._step_crop(bg[vp.y_top : vp.y_bot], t, stats, True, dummy_worker)  # type: ignore[arg-type]
        t += 1.0 / 60.0
        vp._step_crop(bg[vp.y_top : vp.y_bot], t, stats, True, dummy_worker)  # type: ignore[arg-type]
        # ^ 箭头落入触发带（距首帧约 67~83ms）
        t += 1.0 / 60.0
        vp._step_crop(f_pink_arrow[vp.y_top : vp.y_bot], t, stats, True, dummy_worker)  # type: ignore[arg-type]
        flick_evs = [e for e in evs if e["kind"] == "flick" and e["lane"] == 1]
        self.assertEqual(len(flick_evs), 1, f"粉键上方 ^ 箭头不应 83ms 双触: {flick_evs}")

        # 3. 触底音符在 50ms 处因击打光斑分裂出 bar_gap=1 时不双触；而 90ms 处真实第二颗音符或 65ms 空白后新音符仍可正常触发
        evs.clear()
        t += 0.30
        vp._step_crop(bg[vp.y_top : vp.y_bot], t, stats, True, dummy_worker)  # type: ignore[arg-type]
        l4x0, l4x1 = vp.lane_cols_head[4]
        f_bot_note = bg.copy()
        f_bot_note[y_trig + 2 : vp.y_bot - 1, l4x0:l4x1] = (235, 240, 245)
        f_gap_split = bg.copy()
        f_gap_split[y_trig + 1 : y_trig + 12, l4x0:l4x1] = (235, 240, 245)
        f_gap_split[y_trig + 20 : vp.y_bot - 1, l4x0:l4x1] = (235, 240, 245)

        t += 1.0 / 60.0
        vp._step_crop(f_bot_note[vp.y_top : vp.y_bot], t, stats, True, dummy_worker)  # type: ignore[arg-type]
        t += 0.050
        vp._step_crop(f_gap_split[vp.y_top : vp.y_bot], t, stats, True, dummy_worker)  # type: ignore[arg-type]
        self.assertEqual(sum(1 for e in evs if e["kind"] == "tap" and e["lane"] == 4), 1, f"50ms bar_gap 裂隙不应双触: {evs}")

        # 距离首次触发 90ms 后，真实第 2 颗同轨分体音符（bar_gap=1）仍可正常触发第 2 击
        t += 0.042
        vp._step_crop(f_gap_split[vp.y_top : vp.y_bot], t, stats, True, dummy_worker)  # type: ignore[arg-type]
        self.assertEqual(sum(1 for e in evs if e["kind"] == "tap" and e["lane"] == 4), 2, f"92ms 真实连打应触发第 2 击: {evs}")

    def test_pc_multi_grade_retry_and_split_independent_modes(self) -> None:
        from unittest import mock
        from holodreams_auto import gui as gui_mod
        from holodreams_auto.config import Config, save_config
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen, classify
        from holodreams_auto.result_reader import OcrItem

        # 1. 加载教学提示弹窗「服装技能」不应误判为编队确认页 Screen.UNIT_CONFIRM
        tip_items = [
            OcrItem(580, 120, 120, 30, "服装技能"),
            OcrItem(440, 570, 400, 30, "您可以通过更换服装来改变您的服装技能！"),
        ]
        self.assertIs(classify(tip_items), Screen.UNKNOWN)
        real_unit_items = [
            OcrItem(580, 120, 120, 30, "服装技能"),
            OcrItem(1130, 644, 64, 28, "决定"),
        ]
        self.assertIs(classify(real_unit_items), Screen.UNIT_CONFIRM)

        # 1b. 左上角 Pickup 徽标 + 还剩 / SELECTEDMUSIC 过渡帧不得误判为 Screen.MULTI_SONG_SELECT
        pickup_reveal_items = [
            OcrItem(150, 39, 69, 25, "Pickup"),
            OcrItem(1197, 34, 47, 18, "还剩"),
            OcrItem(1198, 51, 48, 35, "19"),
        ]
        self.assertIs(classify(pickup_reveal_items), Screen.UNKNOWN)
        pickup_banner_items = [
            *pickup_reveal_items,
            OcrItem(316, 66, 637, 17, "SELECTEDMUSIC"),
        ]
        self.assertIs(classify(pickup_banner_items), Screen.UNKNOWN)
        real_multi_song = [
            OcrItem(1197, 34, 48, 18, "还剩"),
            OcrItem(696, 627, 100, 23, "系统生成"),
            OcrItem(897, 625, 95, 27, "Pickup"),
            OcrItem(1123, 626, 53, 25, "决定"),
        ]
        self.assertIs(classify(real_multi_song), Screen.MULTI_SONG_SELECT)

        # 2. _bounce_multi_leader 首击被淡入动画吞掉时（仍停留在 MULTI_DIFFICULTY）应自动补点重试并完成切人
        class _SwallowedFirstTapNav(GameNavigator):
            def __init__(self) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self._stage = 0
                self._open1_taps = 0
                self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                self.taps: list[tuple[tuple[int, int], str]] = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, label: str = "") -> None:
                self.taps.append((tuple(point), label))
                if "打开领队切换(1/2)" in label:
                    self._open1_taps += 1
                    if self._open1_taps >= 2:
                        self._stage = 1
                elif "确认其他领队" in label:
                    self._stage = 2
                elif "打开领队切换(2/2)" in label:
                    self._stage = 3
                elif "确认切回原领队" in label:
                    self._stage = 4

            def look(self, still_ok: bool = False):
                diff_its = [
                    OcrItem(580, 25, 160, 28, "正在选择难度"),
                    OcrItem(20, 560, 80, 36, "领队"),
                    OcrItem(1130, 644, 60, 28, "决定"),
                ]
                modal_its = [
                    OcrItem(460, 25, 360, 30, "将自动应用所选领队的首个队伍"),
                    OcrItem(660, 502, 76, 24, "当前选择"),
                    OcrItem(1030, 640, 80, 28, "决定"),
                ]
                if self._stage in (1, 3):
                    self.last_screen = Screen.MULTI_LEADER_SELECT
                    self._items = modal_its
                    return Screen.MULTI_LEADER_SELECT, modal_its
                self.last_screen = Screen.MULTI_DIFFICULTY
                self._items = diff_its
                return Screen.MULTI_DIFFICULTY, diff_its

        sw_nav = _SwallowedFirstTapNav()
        sw_nav._bounce_multi_leader([OcrItem(20, 560, 80, 36, "领队"), OcrItem(1130, 644, 60, 28, "决定")])
        self.assertTrue(any("补点" in lbl for _, lbl in sw_nav.taps), sw_nav.taps)
        self.assertTrue(any("确认切回原领队" in lbl for _, lbl in sw_nav.taps), sw_nav.taps)

        # 3. 充能设定关闭后若短暂返回 Screen.UNKNOWN，set_auto_live / start_live 必须等待回到 MULTI_DIFFICULTY 再开 AUTO 并点决定；
        # 且即使关闭态右半轨道带高色差着色（spread=57 >= 45），只要白色圆钮仍在左侧就必须判定为关闭并点击开启。
        diff_frame_off = np.zeros((720, 1280, 3), dtype=np.uint8)
        diff_frame_off[646:663, 245:273] = (248, 248, 248)  # 左侧白色滑块
        diff_frame_off[646:663, 274:305] = (175, 118, 140)  # 右侧紫蓝着底色 (spread=57.0)
        diff_its_auto = [
            OcrItem(580, 25, 160, 28, "正在选择难度"),
            OcrItem(1030, 38, 120, 32, "10/10"),
            OcrItem(165, 636, 70, 32, "AUTO"),
            OcrItem(500, 590, 90, 28, "×1的×17"),
            OcrItem(955, 625, 45, 28, "26"),
            OcrItem(1130, 644, 60, 28, "决定"),
        ]

        class _TransientAutoNav(GameNavigator):
            def __init__(self) -> None:
                c = Config()
                c.game.live_mode = "multi_grade"
                c.loop.multi_reselect_leader = False
                super().__init__(c, source=None, touch=None, ocr=None)
                self._frame = diff_frame_off.copy()
                self._lb_cost = 0
                self.taps: list[tuple[tuple[int, int], str]] = []
                self._seq = [
                    (Screen.MULTI_DIFFICULTY, diff_its_auto),  # ensure_unit_confirm
                    (Screen.MULTI_DIFFICULTY, diff_its_auto),  # _select_multi_difficulty 点击 EXPERT 后校验
                    (Screen.LB_SETTING, [OcrItem(580, 30, 120, 30, "充能设定"), OcrItem(990, 640, 70, 28, "决定")]),  # set_boost_cost(3)
                    (Screen.UNKNOWN, []),  # set_auto_live 第1次处于充能弹窗淡出未知页
                    (Screen.MULTI_DIFFICULTY, diff_its_auto),  # set_auto_live 重试成功回到难度页并开启 AUTO
                    (Screen.MULTI_DIFFICULTY, diff_its_auto),  # start_live 确认决定前刷新
                    (Screen.UNKNOWN, [OcrItem(1100, 640, 120, 40, "now loading")]),  # click decide 后进入加载
                ]
                self._idx = 0

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, label: str = "") -> None:
                self.taps.append((tuple(point), label))

            def look(self, still_ok: bool = False):
                import time as _t

                scr, its = self._seq[min(self._idx, len(self._seq) - 1)]
                self._idx += 1
                self.last_screen = scr
                self._items = its
                self._last_look_ts = _t.monotonic()
                return scr, its

        ta_nav = _TransientAutoNav()
        _lbl, used_cost = ta_nav.start_live(difficulty="expert", boost_cost=3, auto_live=True, live_mode="multi_grade")
        self.assertEqual(used_cost, 3)
        self.assertTrue(ta_nav.last_auto_live)
        tap_labels = [lbl for _, lbl in ta_nav.taps]
        self.assertIn("充能设定", tap_labels)
        self.assertIn("MULTI_AUTO(ON)", tap_labels)
        self.assertIn("共同演出·决定", tap_labels)
        self.assertNotIn("LIVE START", tap_labels)

        # 3b. 共同演出 AUTO 已处于开启态（左半着色 + 右侧白色滑块）时不再重复点击
        diff_frame_on = np.zeros((720, 1280, 3), dtype=np.uint8)
        diff_frame_on[646:663, 245:279] = (230, 130, 215)
        diff_frame_on[646:663, 280:307] = (248, 248, 248)
        on_nav = _TransientAutoNav()
        on_nav._frame = diff_frame_on
        on_nav._seq = [(Screen.MULTI_DIFFICULTY, diff_its_auto)]
        self.assertTrue(on_nav.set_auto_live(True))
        self.assertNotIn("MULTI_AUTO(ON)", [lbl for _, lbl in on_nav.taps])

        # 4. GUI 三个清体力模式与单人刷分完全独立、互不串扰、各自持久化
        with tempfile.TemporaryDirectory() as td:
            cfg_p = Path(td) / "split_cfg.yaml"
            state_p = Path(td) / "gui_state.json"
            save_config(Config(), cfg_p)
            with mock.patch.object(gui_mod, "GUI_STATE_FILE", state_p):
                app = gui_mod.HoloDreamsApp(str(cfg_p))
                try:
                    app.withdraw()
                    # 默认：多人野排与多人组排默认开启领队重切，组排默认 0 体力
                    self.assertTrue(app.var_grade_multi_reselect_leader.get())
                    self.assertTrue(app.var_party_multi_reselect_leader.get())
                    self.assertEqual(app.var_party_lb_cost.get(), "0")
                    self.assertFalse(hasattr(app, "var_score_live_mode"))

                    # 各自独立修改参数
                    app.var_solo_lb_cost.set("5")
                    app.var_solo_difficulty.set("HARD")
                    app.var_grade_lb_cost.set("3")
                    app.var_grade_difficulty.set("EXPERT")
                    app.var_grade_multi_pickup.set(False)
                    app.var_party_lb_cost.set("1")
                    app.var_party_difficulty.set("NORMAL")
                    app.var_target_score.set("2500000")

                    solo_args = app._run_args_for_clear_solo()
                    grade_args = app._run_args_for_clear_multi_grade()
                    party_args = app._run_args_for_clear_multi_party()
                    score_args = app._run_args_for_score_farm()

                    self.assertEqual(solo_args[solo_args.index("--live-mode") + 1], "solo")
                    self.assertIn("--no-multi-reselect-leader", solo_args)
                    self.assertIn("--no-multi-pickup", solo_args)
                    self.assertIn("--until-lb-empty", solo_args)

                    self.assertEqual(grade_args[grade_args.index("--live-mode") + 1], "multi_grade")
                    self.assertIn("--multi-reselect-leader", grade_args)
                    self.assertIn("--no-multi-pickup", grade_args)
                    self.assertIn("--until-lb-empty", grade_args)

                    self.assertEqual(party_args[party_args.index("--live-mode") + 1], "multi_party")
                    self.assertIn("--multi-reselect-leader", party_args)
                    self.assertIn("--no-multi-pickup", party_args)
                    self.assertIn("--no-until-lb-empty", party_args)

                    self.assertEqual(score_args[score_args.index("--live-mode") + 1], "solo")
                    self.assertIn("--no-multi-reselect-leader", score_args)
                    self.assertIn("--no-multi-pickup", score_args)
                    self.assertIn("2500000", score_args)
                finally:
                    app.destroy()

                # 重启后所有三套独立清体力模式仍各自保留
                app2 = gui_mod.HoloDreamsApp(str(cfg_p))
                try:
                    app2.withdraw()
                    self.assertEqual(app2.var_solo_lb_cost.get(), "5")
                    self.assertEqual(app2.var_solo_difficulty.get(), "HARD")
                    self.assertEqual(app2.var_grade_lb_cost.get(), "3")
                    self.assertFalse(app2.var_grade_multi_pickup.get())
                    self.assertEqual(app2.var_party_lb_cost.get(), "1")
                    self.assertEqual(app2.var_party_difficulty.get(), "NORMAL")
                    self.assertEqual(app2.var_target_score.get(), "2500000")
                finally:
                    app2.destroy()

        # 5. Dream Park 手机菜单抽屉展开时，_detect_modal_close 不得误中「个人资料」蓝白头像框，且优先点击右上角关闭抽屉
        phone_items = [
            OcrItem(920, 175, 90, 28, "个人资料"),
            OcrItem(820, 320, 80, 24, "乐曲商店"),
            OcrItem(820, 440, 80, 24, "持有物品"),
            OcrItem(980, 600, 80, 24, "编辑小队"),
        ]
        phone_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        phone_frame[173:200, 908:940] = (245, 190, 40)
        phone_frame[180:192, 916:932] = (250, 250, 250)

        class _PhoneNav(GameNavigator):
            def __init__(self) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self._frame = phone_frame
                self._items = phone_items
                self.taps: list[tuple[tuple[int, int], str]] = []

            def tap(self, point, label: str = "") -> None:
                self.taps.append((tuple(point), label))

        pnav = _PhoneNav()
        self.assertIsNone(pnav._detect_modal_close())
        self.assertTrue(pnav._leave_unknown_screen(Screen.UNKNOWN, phone_items))
        self.assertEqual(len(pnav.taps), 1)
        pt, lbl = pnav.taps[0]
        self.assertEqual(lbl, "关闭手机菜单抽屉")
        self.assertGreaterEqual(pt[0], 1185)
        self.assertLessEqual(pt[1], 88)

    def test_arcade_zone_top_pin_detection_multi_claim_and_event_end_guard(self) -> None:
        from unittest import mock
        import cv2
        from holodreams_auto.minigames import (
            _arcade_zone_from_card,
            _detect_arcade_play_zone_visual,
            _detect_map_pins,
            _detect_top_arcade_minigame_pin,
            _navigate_via_map,
            toggle_arcade_play_area,
        )
        from holodreams_auto.nav.daily import DailyMixin
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen, classify

        # 1. 电玩巨蛋城顶部固定小游戏识别地区 + 圆盘底色兜底 + 扭蛋明猩大蓝标优先
        game_top_card = [
            OcrItem(958, 188, 130, 26, "终极向前冲"),
            OcrItem(972, 237, 96, 24, "迷你游戏"),
            OcrItem(990, 520, 65, 28, "移动"),
        ]
        casino_top_card = [
            OcrItem(958, 188, 110, 26, "扑克屋！"),
            OcrItem(972, 237, 96, 24, "迷你游戏"),
            OcrItem(990, 520, 65, 28, "移动"),
        ]
        self.assertEqual(_arcade_zone_from_card(game_top_card), "game")
        self.assertEqual(_arcade_zone_from_card(casino_top_card), "casino")

        # 视觉底色区分：赌场红棕地毯 vs 游戏区灰白冷色，纯平帧返回 None
        casino_bg = np.full((720, 1280, 3), (245, 235, 215), dtype=np.uint8)
        casino_bg[210:560, 390:730] = (140, 145, 200)
        casino_bg[330:440, 510:610] = (210, 215, 225)
        self.assertEqual(_detect_arcade_play_zone_visual(casino_bg), "casino")

        game_bg = np.full((720, 1280, 3), (242, 226, 198), dtype=np.uint8)
        game_bg[240:480, 420:460] = (165, 165, 165)
        game_bg[240:480, 660:700] = (165, 165, 165)
        self.assertEqual(_detect_arcade_play_zone_visual(game_bg), "game")
        self.assertIsNone(_detect_arcade_play_zone_visual(np.full((720, 1280, 3), 240, dtype=np.uint8)))

        # 扭蛋明猩大蓝标 (58x57) 优先于 32x32 普通蓝色方格
        gacha_pin_frame = game_bg.copy()
        cv2.circle(gacha_pin_frame, (638, 117), 24, (40, 180, 255), -1)  # 顶部橙色小游戏图钉
        gacha_pin_frame[213:245, 446:478] = (240, 200, 40)  # 32x32 小蓝格
        cv2.circle(gacha_pin_frame, (527, 450), 27, (240, 200, 40), -1)  # 55x55 扭蛋明猩大蓝标
        top_pin = _detect_top_arcade_minigame_pin(gacha_pin_frame)
        self.assertIsNotNone(top_pin)
        self.assertLess(abs(top_pin[0] - 638), 10)
        self.assertLess(abs(top_pin[1] - 117), 10)
        gacha_pins = _detect_map_pins(gacha_pin_frame, "capsule_gacha")
        self.assertTrue(abs(gacha_pins[0][0] - 527) <= 6 and abs(gacha_pins[0][1] - 450) <= 6)

        # 2. 过场动画右下沿「跳过」标签 (y≈102) 识别为 SKIPPABLE，且点击向上偏移命中圆形图标本体
        skip_items = [OcrItem(1188, 92, 52, 20, "跳过")]
        self.assertIs(classify(skip_items), Screen.SKIPPABLE)

        class _SkipProbe(GameNavigator):
            def __init__(self) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self.taps: list[tuple[tuple[int, int], str]] = []

            def tap(self, point, label: str = "") -> None:
                self.taps.append((tuple(point), label))

        skip_probe = _SkipProbe()
        self.assertTrue(skip_probe._common_step(Screen.SKIPPABLE, skip_items))
        self.assertEqual(skip_probe.taps[0][1], "跳过")
        self.assertLess(skip_probe.taps[0][0][1], 92)

        # 3. 端到端：扭蛋明猩在赌场区开局 -> 先点顶部「扑克屋！」直接认出赌场区 -> 不误点赌场小蓝格 -> 跳过过场切到游戏区 -> 点扭蛋大蓝标移动
        casino_map_frame = casino_bg.copy()
        cv2.circle(casino_map_frame, (642, 127), 24, (40, 180, 255), -1)  # 顶部橙色小游戏图钉
        casino_map_frame[208:240, 535:567] = (240, 200, 40)  # 赌场小蓝格（未识别地区时容易被误点）
        casino_map_frame[226:258, 391:423] = (240, 200, 40)  # 赌场小蓝格

        lobby_map_frame = np.full((720, 1280, 3), 240, dtype=np.uint8)
        lobby_map_frame[320:376, 610:666] = (240, 200, 40)

        map_arcade_play = [
            OcrItem(104, 18, 48, 24, "MAP"),
            OcrItem(108, 43, 166, 33, "电玩巨蛋城"),
            OcrItem(189, 650, 49, 28, "大厅"),
            OcrItem(286, 651, 90, 26, "游玩区域"),
        ]
        lever_card = [
            OcrItem(958, 188, 124, 26, "切换操纵杆"),
            OcrItem(955, 237, 130, 24, "更改游玩区域"),
            OcrItem(990, 520, 65, 28, "移动"),
        ]
        gacha_card = [
            OcrItem(970, 187, 99, 28, "扭蛋明猩"),
            OcrItem(975, 237, 88, 24, "道具扭蛋"),
            OcrItem(990, 520, 65, 28, "移动"),
        ]
        home_items = [
            OcrItem(739, 75, 30, 20, "活动"),
            OcrItem(811, 76, 35, 19, "游戏"),
            OcrItem(886, 76, 36, 18, "演出"),
            OcrItem(964, 75, 30, 19, "任务"),
        ]

        class _ZoneFirstNav(GameNavigator):
            def __init__(self) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self.zone = "casino"
                self.screen = Screen.HOME
                self.floor = "play"
                self.card: str | None = None
                self.at_spot: str | None = None
                self.lever_menu_open = False
                self.cutscene_ticks = 0
                self.taps: list[str] = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def tap(self, point, what: str = "") -> None:
                self.taps.append(what)
                if what == "打开地图(MAP)":
                    self.screen = Screen.MAP
                    self.card = None
                elif what == "切换大厅":
                    self.floor = "lobby"
                    self.card = None
                elif what == "切换游玩区域":
                    self.floor = "play"
                    self.card = None
                elif what == "识别电玩区域·顶部小游戏":
                    self.card = "top_game"
                elif what in ("关闭顶部小游戏详情卡", "关闭非目标点位卡"):
                    self.card = None
                elif what.startswith("选中地图点位"):
                    if self.floor == "lobby":
                        self.card = "lever"
                    elif self.zone == "game" and abs(point[0] - 527) <= 15 and abs(point[1] - 450) <= 15:
                        self.card = "gacha"
                    else:
                        self.card = "other"
                elif what == "地图·移动":
                    self.at_spot = self.card
                    self.card = None
                    self.lever_menu_open = False
                    self.screen = Screen.HOME
                elif what == "乐园·切换操纵杆":
                    self.lever_menu_open = True
                elif what == "切换操纵杆·切换为游戏区":
                    self.zone = "game"
                    self.lever_menu_open = False
                    self.cutscene_ticks = 1
                    self.screen = Screen.SKIPPABLE
                elif what == "跳过":
                    self.cutscene_ticks = 0
                    self.screen = Screen.HOME

            def look(self, still_ok: bool = False):
                if self.cutscene_ticks > 0:
                    self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                    self._items = skip_items
                    self.last_screen = Screen.SKIPPABLE
                    return Screen.SKIPPABLE, skip_items
                if self.screen is Screen.MAP:
                    its = list(map_arcade_play)
                    if self.card == "top_game":
                        its.extend(casino_top_card if self.zone == "casino" else game_top_card)
                    elif self.card == "lever":
                        its.extend(lever_card)
                    elif self.card == "gacha":
                        its.extend(gacha_card)
                    elif self.card == "other":
                        its.extend([OcrItem(958, 188, 100, 26, "其他设施"), OcrItem(990, 520, 65, 28, "移动")])
                    frm = lobby_map_frame if self.floor == "lobby" else (casino_map_frame if self.zone == "casino" else gacha_pin_frame)
                    self._frame = frm
                    self._items = its
                    self.last_screen = Screen.MAP
                    return Screen.MAP, its
                its = list(home_items)
                if self.at_spot == "lever":
                    if self.lever_menu_open:
                        its.append(OcrItem(939, 363, 127, 23, "切换为游戏区"))
                        its.append(OcrItem(938, 432, 109, 24, "不进行更改"))
                    else:
                        its.append(OcrItem(939, 432, 108, 24, "切换操纵杆"))
                self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                self._items = its
                self.last_screen = Screen.HOME
                return Screen.HOME, its

        znav = _ZoneFirstNav()
        _navigate_via_map(znav, "capsule_gacha")
        self.assertEqual(znav.zone, "game")
        self.assertEqual(znav.at_spot, "gacha")
        self.assertIn("识别电玩区域·顶部小游戏", znav.taps)
        self.assertIn("跳过", znav.taps)
        # 在赌场区尚未识别并切往大厅「切换操纵杆」前，不能先去乱点赌场区的「选中地图点位#1」
        lobby_idx = znav.taps.index("切换大厅")
        self.assertFalse(any(t.startswith("选中地图点位") for t in znav.taps[:lobby_idx]))

        # 4. 领取任务奖励后新任务立刻亮起可再次点击「全部领取」（常规任务 + 活动任务）
        lit_btn = (255, 199, 54)
        dim_btn = (215, 156, 42)
        bg_gray = (235, 235, 235)
        clock = [300.0]

        class _MultiRoundClaimNav(DailyMixin):
            def __init__(self) -> None:
                self.stage = "m_lit1"
                self.taps: list[str] = []
                self._frame = np.full((720, 1280, 3), 175, dtype=np.uint8)
                self._items: list[OcrItem] = []

            def _sleep(self, seconds: float) -> None:
                clock[0] += seconds

            def _lit(self, pt: tuple[int, int], threshold: float = 140.0) -> bool:
                x, y = round(pt[0]), round(pt[1])
                return float(self._frame[y - 2 : y + 3, x - 2 : x + 3].mean()) > 150.0

            def _patch(self, pt: tuple[int, int], radius: int = 3) -> np.ndarray:
                x, y = round(pt[0]), round(pt[1])
                return self._frame[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1]

            def _dismiss(self, screen: Screen, items: list[OcrItem]) -> bool:
                if screen is Screen.REWARD:
                    self.stage = "m_lit2" if self.stage == "m_pop1" else "m_dim"
                    return True
                return False

            def _fail(self, msg: str):
                return RuntimeError(msg)

            def tap(self, point, label: str = "") -> None:
                self.taps.append(label)
                if self.stage == "m_lit1" and label == "一键领取":
                    self.stage = "m_pop1"
                elif self.stage == "m_lit2" and label == "一键领取":
                    self.stage = "m_pop2"
                elif self.stage == "ev_lit1" and label.endswith("全部领取"):
                    self.stage = "ev_pop1"
                elif self.stage == "ev_pop1" and label == "关闭":
                    self.stage = "ev_lit2"
                elif self.stage == "ev_lit2" and label.endswith("全部领取"):
                    self.stage = "ev_pop2"
                elif self.stage == "ev_pop2" and label == "关闭":
                    self.stage = "ev_dim"

            def look(self, still_ok: bool = False):
                if self.stage in ("m_lit1", "m_lit2", "m_dim"):
                    val = 175 if self.stage != "m_dim" else 130
                    self._frame = np.full((720, 1280, 3), val, dtype=np.uint8)
                    self._items = [OcrItem(110, 20, 120, 30, "任务通行证"), OcrItem(1030, 625, 110, 28, "一键领取")]
                    return Screen.UNKNOWN, self._items
                if self.stage in ("m_pop1", "m_pop2"):
                    self._frame = np.full((720, 1280, 3), 175, dtype=np.uint8)
                    self._items = [OcrItem(564, 48, 90, 40, "GET!")]
                    return Screen.REWARD, self._items
                if self.stage in ("ev_pop1", "ev_pop2"):
                    self._frame = np.full((720, 1280, 3), bg_gray, dtype=np.uint8)
                    self._items = [OcrItem(564, 48, 90, 40, "GET!"), OcrItem(596, 625, 110, 35, "关闭")]
                    return Screen.UNKNOWN, self._items
                bgr = lit_btn if self.stage in ("ev_lit1", "ev_lit2") else dim_btn
                self._frame = np.full((720, 1280, 3), bgr, dtype=np.uint8)
                self._items = [
                    OcrItem(105, 19, 44, 26, "任务"),
                    OcrItem(104, 49, 108, 36, "活动"),
                    OcrItem(1073, 630, 90, 26, "一键领取"),
                ]
                return Screen.UNKNOWN, self._items

        with mock.patch("holodreams_auto.nav.daily.time.monotonic", side_effect=lambda: clock[0]):
            mclaim = _MultiRoundClaimNav()
            mclaim.look()
            self.assertTrue(mclaim._claim("任务通行证", "任务·一键领取", max_rounds=4))
            self.assertEqual(mclaim.taps.count("一键领取"), 2)
            mclaim.stage = "ev_lit1"
            self.assertTrue(mclaim._claim_event_current("活动任务"))
            self.assertEqual(mclaim.taps.count("活动任务·全部领取"), 2)

        # 5. 活动一览向右排查到最后一张时：即使 OCR 抖动或横幅仅靠视觉画面区分，也必须在第一次滑不动时直接退出，绝不重复再看一轮
        home_hud = [
            OcrItem(740, 55, 50, 24, "活动"),
            OcrItem(830, 55, 50, 24, "游戏"),
            OcrItem(905, 55, 50, 24, "演出"),
            OcrItem(970, 55, 50, 24, "任务"),
            OcrItem(1045, 55, 50, 24, "成就"),
        ]

        def textured_banner(seed: int) -> np.ndarray:
            rng = np.random.default_rng(seed)
            img = np.full((720, 1280, 3), (235, 235, 235), dtype=np.uint8)
            patch = rng.integers(30, 225, size=(100, 200, 3), dtype=np.uint8)
            img[160:560, 180:1080] = cv2.resize(patch, (900, 400), interpolation=cv2.INTER_LINEAR)
            return img

        class _EventEndGuardNav(GameNavigator):
            def __init__(self, *, jitter_ocr: bool) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self.jitter_ocr = jitter_ocr
                self.state = "home"
                self.swipes_at_last = 0
                self.taps: list[str] = []
                self.frm1 = textured_banner(11)
                self.frm2 = textured_banner(22)

            def _sleep(self, seconds: float) -> None:
                clock[0] += seconds

            def _dismiss(self, screen: Screen, items: list[OcrItem]) -> bool:
                return False

            def swipe(self, a, b, duration_s: float = 0.25, steps: int = 12) -> None:
                if self.state == "card1":
                    self.state = "card2"
                elif self.state == "card2":
                    self.swipes_at_last += 1

            def tap(self, point, what: str = "") -> None:
                self.taps.append(what)
                if self.state == "home" and what == "活动":
                    self.state = "card1"
                elif self.state == "card1" and what == "进入活动(GO)":
                    self.state = "ev1"
                elif self.state == "ev1" and what == "返回活动一览":
                    self.state = "card1"
                elif self.state == "card2" and what == "进入活动(GO)":
                    self.state = "ev2"
                elif self.state == "ev2" and what == "返回活动一览":
                    self.state = "card2"
                elif what == "关闭活动一览":
                    self.state = "home"

            def look(self, still_ok: bool = False):
                if self.state == "home":
                    its = home_hud
                    frm = np.full((720, 1280, 3), bg_gray, dtype=np.uint8)
                    scr = Screen.HOME
                elif self.state == "card1":
                    frm = self.frm1
                    scr = Screen.UNKNOWN
                    its = (
                        [OcrItem(112, 107, 100, 24, "活动一览"), OcrItem(220, 360, 220, 50, "夏日嘉年华"), OcrItem(1110, 640, 50, 24, "GO")]
                        if self.jitter_ocr
                        else [OcrItem(112, 107, 100, 24, "活动一览"), OcrItem(1110, 640, 50, 24, "GO")]
                    )
                elif self.state == "card2":
                    frm = self.frm2
                    scr = Screen.UNKNOWN
                    if self.jitter_ocr:
                        title = "秋日音乐祭" if self.swipes_at_last == 0 else "秋日音乐祭!"
                        its = [OcrItem(112, 107, 100, 24, "活动一览"), OcrItem(220, 360, 220, 50, title), OcrItem(1110, 640, 50, 24, "GO")]
                    else:
                        its = [OcrItem(112, 107, 100, 24, "活动一览"), OcrItem(1110, 640, 50, 24, "GO")]
                else:
                    frm = np.full((720, 1280, 3), dim_btn, dtype=np.uint8)
                    scr = Screen.UNKNOWN
                    its = [OcrItem(105, 19, 44, 26, "任务"), OcrItem(104, 49, 108, 36, "活动"), OcrItem(1073, 630, 90, 26, "一键领取")]
                self._frame = frm
                self._items = its
                self.last_screen = scr
                return scr, its

        with mock.patch("holodreams_auto.nav.daily.time.monotonic", side_effect=lambda: clock[0]):
            ev_jitter = _EventEndGuardNav(jitter_ocr=True)
            ev_jitter.look()
            ev_jitter._daily_event()
            self.assertEqual(ev_jitter.taps.count("进入活动(GO)"), 2)
            self.assertEqual(ev_jitter.swipes_at_last, 1)

            ev_visual = _EventEndGuardNav(jitter_ocr=False)
            ev_visual.look()
            ev_visual._daily_event()
            self.assertEqual(ev_visual.taps.count("进入活动(GO)"), 2)
            self.assertEqual(ev_visual.swipes_at_last, 1)

    def test_arcade_fixed_pins_and_claw_backup_capsule_machine(self) -> None:
        import cv2
        from holodreams_auto.minigames import (
            BTN_MAP_PIN_ARCADE_LEVER,
            BTN_MAP_PIN_CAPSULE_GACHA,
            BTN_MAP_PIN_CLAW_MACHINE,
            BTN_MAP_PIN_HIGH_LOW,
            _card_matches_target,
            _detect_arcade_play_zone_visual,
            _detect_map_pins,
            _find_move_button,
            run_arcade_capsule_gacha,
        )
        from holodreams_auto.nav.navigator import GameNavigator
        from holodreams_auto.nav.screens import Screen

        # 1. 大厅同时存在「勤工飞车」(710,257) 与「切换操纵杆」(669,204) 时，直接锁定切换操纵杆
        lobby_frm = np.full((720, 1280, 3), 240, dtype=np.uint8)
        cv2.circle(lobby_frm, (669, 204), 16, (240, 200, 40), -1)
        cv2.circle(lobby_frm, (710, 257), 16, (240, 200, 40), -1)
        cv2.circle(lobby_frm, (555, 214), 16, (240, 200, 40), -1)
        lever_pins = _detect_map_pins(lobby_frm, "arcade_lever")
        self.assertEqual(len(lever_pins), 1)
        self.assertLess(abs(lever_pins[0][0] - 669), 5)
        self.assertLess(abs(lever_pins[0][1] - 204), 5)

        # 2. 游戏区存在多个蓝点 + 冷蓝灰外环时：扭蛋明猩直锁 (536,441)，夹萝卜机直锁 (466,340)，且底色识别为 game
        game_frm = np.full((720, 1280, 3), (242, 226, 198), dtype=np.uint8)
        game_frm[220:540, 360:405] = (195, 165, 155)  # b - r = 40 的冷灰蓝圆环墙体
        cv2.circle(game_frm, (536, 441), 27, (240, 200, 40), -1)  # 扭蛋明猩大图标
        game_frm[324:356, 450:482] = (240, 200, 40)  # 夹萝卜机 32x32
        game_frm[213:245, 453:485] = (240, 200, 40)
        game_frm[418:450, 732:764] = (240, 200, 40)
        self.assertEqual(_detect_arcade_play_zone_visual(game_frm), "game")

        cap_pins = _detect_map_pins(game_frm, "capsule_gacha")
        self.assertEqual(len(cap_pins), 1)
        self.assertLess(abs(cap_pins[0][0] - 536), 5)
        self.assertLess(abs(cap_pins[0][1] - 441), 5)

        claw_pins = _detect_map_pins(game_frm, "claw_machine")
        self.assertLessEqual(len(claw_pins), 2)
        self.assertLess(abs(claw_pins[0][0] - 466), 5)
        self.assertLess(abs(claw_pins[0][1] - 340), 5)

        # 3. 赌场区同时存在顶部「扑克屋！」(646,115) 与「强欲之牌」(874,253) 时，自动排除顶部并直锁 (874,253)
        casino_frm = np.full((720, 1280, 3), 240, dtype=np.uint8)
        cv2.circle(casino_frm, (646, 115), 22, (40, 180, 255), -1)
        cv2.circle(casino_frm, (874, 253), 20, (40, 180, 255), -1)
        hl_pins = _detect_map_pins(casino_frm, "high_low")
        self.assertEqual(len(hl_pins), 1)
        self.assertLess(abs(hl_pins[0][0] - 874), 5)
        self.assertLess(abs(hl_pins[0][1] - 253), 5)

        # 4. 无副标题的「夹萝卜机」卡片移动按钮在 y≈491 处也可正常识别
        claw_card_frm = np.zeros((720, 1280, 3), dtype=np.uint8)
        cv2.rectangle(claw_card_frm, (920, 466), (1120, 516), (245, 160, 30), -1)
        claw_card_items = [
            OcrItem(965, 190, 96, 26, "夹萝卜机"),
            OcrItem(990, 480, 65, 24, "移动"),
        ]
        self.assertIsNotNone(_find_move_button(claw_card_frm, claw_card_items))
        self.assertEqual(_card_matches_target(claw_card_items, "claw_machine", claw_card_frm), (True, True))

        # 5. 端到端：扭蛋明猩正前与偏左两台机均不可用时，自动经「夹萝卜机」传送并向右后方(dx>0, dy>0)走到背侧 3 号机完成 3 次抽奖并调回赌场区
        map_arcade_play = [
            OcrItem(104, 18, 48, 24, "MAP"),
            OcrItem(108, 43, 166, 33, "电玩巨蛋城"),
            OcrItem(189, 650, 49, 28, "大厅"),
            OcrItem(286, 651, 90, 26, "游玩区域"),
        ]
        gacha_card = [
            OcrItem(970, 187, 99, 28, "扭蛋明猩"),
            OcrItem(975, 237, 88, 24, "道具扭蛋"),
            OcrItem(990, 520, 65, 28, "移动"),
        ]
        lever_card = [
            OcrItem(958, 188, 124, 26, "切换操纵杆"),
            OcrItem(955, 237, 130, 24, "更改游玩区域"),
            OcrItem(990, 520, 65, 28, "移动"),
        ]
        home_items = [
            OcrItem(739, 75, 30, 20, "活动"),
            OcrItem(811, 76, 35, 19, "游戏"),
            OcrItem(886, 76, 36, 18, "演出"),
            OcrItem(964, 75, 30, 19, "任务"),
        ]

        class _ClawBackupGachaNav(GameNavigator):
            def __init__(self) -> None:
                super().__init__(Config(), source=None, touch=None, ocr=None)
                self.zone = "game"
                self.screen = Screen.HOME
                self.floor = "play"
                self.card: str | None = None
                self.at_spot: str | None = None
                self.walk_history: list[tuple[str | None, int, int]] = []
                self.gacha_walk_steps = 0
                self.back_right_steps = 0
                self.capsule_phase = "home"
                self.draws_done = 0
                self.lever_menu_open = False
                self.cutscene_ticks = 0
                self.taps: list[str] = []

            def _sleep(self, _seconds: float) -> None:
                pass

            def _walk_step(self, dx: int, dy: int, hold_s: float = 0.4) -> None:
                self.walk_history.append((self.at_spot, dx, dy))
                if self.at_spot == "gacha":
                    self.gacha_walk_steps += 1
                elif self.at_spot == "claw" and dx > 0 and dy > 0:
                    self.back_right_steps += 1

            def go_home(self, timeout_s: float = 60.0) -> None:
                self.screen = Screen.HOME
                self.capsule_phase = "home"

            def _dismiss(self, screen: Screen, items: list[OcrItem]) -> bool:
                if screen is Screen.REWARD:
                    self.capsule_phase = "home"
                    self.screen = Screen.HOME
                    return True
                return False

            def tap(self, point, what: str = "") -> None:
                self.taps.append(what)
                if what == "打开地图(MAP)":
                    self.screen = Screen.MAP
                    self.card = None
                elif what == "切换大厅":
                    self.floor = "lobby"
                    self.card = None
                elif what == "切换游玩区域":
                    self.floor = "play"
                    self.card = None
                elif what.startswith("选中地图点位"):
                    if self.floor == "lobby":
                        self.card = "lever"
                    elif abs(point[0] - BTN_MAP_PIN_CLAW_MACHINE[0]) <= 15 and abs(point[1] - BTN_MAP_PIN_CLAW_MACHINE[1]) <= 15:
                        self.card = "claw"
                    elif abs(point[0] - BTN_MAP_PIN_CAPSULE_GACHA[0]) <= 15 and abs(point[1] - BTN_MAP_PIN_CAPSULE_GACHA[1]) <= 15:
                        self.card = "gacha"
                elif what == "地图·移动":
                    self.at_spot = self.card
                    self.card = None
                    self.screen = Screen.HOME
                elif what == "乐园·旋转操纵杆":
                    self.capsule_phase = "ui"
                    self.screen = Screen.UNKNOWN
                elif what.startswith("扭蛋明猩·抽奖"):
                    self.draws_done += 1
                    self.capsule_phase = "reward"
                    self.screen = Screen.REWARD
                elif what == "乐园·切换操纵杆":
                    self.lever_menu_open = True
                elif what == "切换操纵杆·切换为赌场区":
                    self.zone = "casino"
                    self.lever_menu_open = False
                    self.cutscene_ticks = 1
                    self.screen = Screen.UNKNOWN

            def look(self, still_ok: bool = False):
                if self.cutscene_ticks > 0:
                    self.cutscene_ticks = 0
                    self.screen = Screen.HOME
                    self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                    self._items = []
                    return Screen.UNKNOWN, []
                if self.screen is Screen.MAP:
                    its = list(map_arcade_play)
                    if self.card == "gacha":
                        its.extend(gacha_card)
                        frm = game_frm
                    elif self.card == "claw":
                        its.extend(claw_card_items)
                        frm = claw_card_frm
                    elif self.card == "lever":
                        its.extend(lever_card)
                        frm = lobby_frm
                    else:
                        frm = lobby_frm if self.floor == "lobby" else game_frm
                    self._frame = frm
                    self._items = its
                    return Screen.MAP, its
                if self.capsule_phase == "ui":
                    its = [OcrItem(560, 480, 120, 32, "使用游戏币"), OcrItem(600, 360, 100, 26, f"剩余 {3 - self.draws_done}/3")]
                    self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                    self._items = its
                    return Screen.UNKNOWN, its
                if self.capsule_phase == "reward":
                    its = [OcrItem(560, 120, 120, 30, "获得奖励"), OcrItem(600, 620, 80, 30, "关闭")]
                    self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                    self._items = its
                    return Screen.REWARD, its
                its = list(home_items)
                if self.at_spot == "gacha" and self.gacha_walk_steps == 2:
                    # 模拟实机走位途中某 1 帧闪烁为 Screen.UNKNOWN 且带有 NPC 台词气泡（绝不可误点「再抽一次」并卡死走位）
                    npc_items = [
                        OcrItem(480, 340, 300, 30, "我控制不住再抽一次的欲望呀"),
                        OcrItem(920, 360, 260, 30, "用不着动脑筋一直扭蛋抽奖到为止"),
                    ]
                    self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                    self._items = npc_items
                    return Screen.UNKNOWN, npc_items
                if self.at_spot == "claw" and self.back_right_steps >= 2:
                    its.append(OcrItem(938, 432, 109, 24, "旋转操纵杆"))
                elif self.at_spot == "lever":
                    if self.lever_menu_open:
                        its.append(OcrItem(939, 363, 127, 23, "切换为赌场区"))
                        its.append(OcrItem(938, 432, 109, 24, "不进行更改"))
                    else:
                        its.append(OcrItem(939, 432, 108, 24, "切换操纵杆"))
                self._frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                self._items = its
                return Screen.HOME, its

        bnav = _ClawBackupGachaNav()
        draws, done_today = run_arcade_capsule_gacha(bnav, max_draws=3, restore_casino=True)
        self.assertEqual(draws, 3)
        self.assertTrue(done_today)
        self.assertFalse(any("我控制不住" in t or "用不着动脑筋" in t for t in bnav.taps))
        self.assertTrue(any(spot == "claw" and dx > 0 and dy > 0 for spot, dx, dy in bnav.walk_history))
        self.assertEqual(bnav.zone, "casino")

    def test_vision_player_static_ui_guard_and_win32_fg_safety(self) -> None:
        import ctypes
        import types
        from unittest import mock
        from holodreams_auto.config import DeviceConfig, TouchParams, VisionPlayParams
        from holodreams_auto.device import pc_win32
        from holodreams_auto.geometry import Geometry
        from holodreams_auto.player.vision import VisionPlayer, VisionStats

        class _KbRec:
            is_keyboard_lanes = True

            def __init__(self) -> None:
                self.downs: list[int] = []

            def down(self, f: int, x: int, y: int) -> None:
                self.downs.append(f)

            def move(self, f: int, x: int, y: int) -> None:
                pass

            def up(self, f: int) -> None:
                pass

            def flush(self) -> None:
                pass

            def release_all(self) -> None:
                pass

        geo = Geometry(1280, 720)
        bk = _KbRec()
        vp = VisionPlayer(geo, VisionPlayParams(lead_ms=22.0), TouchParams(), backend=bk, note_speed=10.0)
        stats = VisionStats()

        dark = np.full((720, 1280, 3), 24, dtype=np.uint8)
        vp.step(dark, 0.0, stats)

        # 1. 静止亮白弹窗按钮（如 No Life 界面「放弃/重试/续关」）连播 25 帧不得周期性每 83ms 狂点
        static_ui = dark.copy()
        for ln in (1, 2, 4):
            lx0, lx1 = geo.lane_bounds(ln, 6, y=float(vp.y_bot), shrink=0.05)
            static_ui[vp.y_mid : vp.y_bot, lx0:lx1] = (245, 245, 245)
        t = 0.0
        for _ in range(25):
            t += 0.0167
            vp.step(static_ui, t, stats)
        self.assertLessEqual(stats.taps, 3, f"静止弹窗按钮触发过多误点: {stats.taps}")
        taps_after_static = stats.taps

        # 2. 清屏后正常下落音符仍可准确触发
        for _ in range(4):
            t += 0.0167
            vp.step(dark, t, stats)
        lx0, lx1 = geo.lane_bounds(0, 6, y=float(vp.y_bot), shrink=0.08)
        for cy in (vp.y_mid + 8, vp.y_mid + 26, vp.y_mid + 44, vp.y_mid + 62):
            t += 0.0167
            frm = dark.copy()
            y0 = max(vp.y_top, cy - 11)
            y1 = min(vp.y_bot, cy + 11)
            frm[y0:y1, lx0:lx1] = (255, 235, 195)
            vp.step(frm, t, stats)
        self.assertGreater(stats.taps, taps_after_static)
        self.assertIn(0, bk.downs)

        # 3. Win32Touch 音游键盘轨道在前台失焦时跳过 SendInput，恢复焦点后正常注入
        fake_src = mock.MagicMock()
        fake_src.hwnd = 0x61260
        fake_src._ensure_hwnd.return_value = 0x61260
        touch = pc_win32.Win32Touch(DeviceConfig(backend="pc", pc_lane_keys="S,D,F,J,K,L"), fake_src)
        fake_user32 = mock.MagicMock()
        fake_user32.GetForegroundWindow.return_value = 0x99999
        with (
            mock.patch.object(pc_win32, "_bring_window_to_front") as m_front,
            mock.patch.object(pc_win32, "_send_vk") as m_vk,
            mock.patch.object(ctypes, "windll", types.SimpleNamespace(user32=fake_user32)),
        ):
            touch.down(0, 150, 600)
            m_front.assert_called_once_with(0x61260)
            m_vk.assert_not_called()
            self.assertEqual(touch.fg_miss_count, 1)
            self.assertEqual(touch.keys_sent_count, 0)

            fake_user32.GetForegroundWindow.return_value = 0x61260
            touch.down(0, 150, 600)
            m_vk.assert_any_call(ord("S"), is_up=False)
            self.assertEqual(touch.keys_sent_count, 1)

    def test_vision_player_round9b_hyperbolic_speed_gold_curved_and_hold_end_fixes(self) -> None:
        """验证 Round 9b-9j：双曲流速定律、斜向金条起手、中央轨判定字遮挡绿条与松手后紧跟单键不锁死。"""
        from holodreams_auto.config import TouchParams, VisionPlayParams
        from holodreams_auto.geometry import Geometry
        from holodreams_auto.player.vision import VisionPlayer, VisionStats

        class _KbRec:
            is_keyboard_lanes = True

            def __init__(self) -> None:
                self.events: list[tuple[str, int]] = []

            def down(self, f: int, x: int, y: int) -> None:
                self.events.append(("down", f))

            def move(self, f: int, x: int, y: int) -> None:
                pass

            def up(self, f: int) -> None:
                self.events.append(("up", f))

            def flush(self) -> None:
                pass

            def release_all(self) -> None:
                pass

        # 1. 双曲流速定律：display_ms = (12 - speed) * 500 -> speed=10.0 为 speed=9.0 的 1.50x
        geo829 = Geometry(1474, 829)
        vp9 = VisionPlayer(geo829, VisionPlayParams(lead_ms=22.0), TouchParams(), backend=_KbRec(), note_speed=9.0)
        vp10 = VisionPlayer(geo829, VisionPlayParams(lead_ms=22.0), TouchParams(), backend=_KbRec(), note_speed=10.0)
        self.assertAlmostEqual(vp9._init_v_px_ms, 1.1207, delta=0.02)
        self.assertAlmostEqual(vp10._init_v_px_ms, 1.6810, delta=0.02)
        self.assertAlmostEqual(vp10._init_v_px_ms / vp9._init_v_px_ms, 1.50, delta=0.02)

        # 2. 中央轨 L2 顶部被 PERFECT 字样遮挡时，判定字下方绿带 + 绿头仍识别为长按（不退化为短 Tap）
        geo = Geometry(1280, 720)
        bk = _KbRec()
        vp = VisionPlayer(geo, VisionPlayParams(lead_ms=22.0), TouchParams(), backend=bk, note_speed=10.0)
        stats = VisionStats()
        dark = np.full((720, 1280, 3), 24, dtype=np.uint8)
        vp.step(dark, 0.0, stats)

        f_occ = dark.copy()
        rx0, rx1 = vp.lane_cols_Ribbon[2]
        hx0, hx1 = vp.lane_cols_head[2]
        mid_y = (vp.y_top + vp.y_mid) // 2
        # 顶部半段绘制高红白字模拟 PERFECT 遮挡，下半段绘制纯翠绿丝带 + 触发带绿头
        f_occ[vp.y_top : mid_y, rx0:rx1] = (230, 230, 240)
        f_occ[mid_y : vp.y_mid, rx0:rx1] = (90, 225, 95)
        f_occ[vp.y_mid + 4 : vp.y_mid + 26, hx0:hx1] = (100, 240, 110)
        vp.step(f_occ, 0.05, stats)
        self.assertGreaterEqual(stats.holds, 1)
        self.assertTrue(vp._lanes[2].holding)

        # 3. _finish_hold_release 复位 last_hold_rib=False，且在 2 帧光柱消抖后及时释放以接住后续单键
        vp._finish_hold_release(vp._lanes[2], stats, 0.15, record_only=False, worker=None, delay_s=0.0)
        self.assertFalse(vp._lanes[2].holding)
        self.assertFalse(vp._lanes[2].last_hold_rib)
        self.assertEqual(vp._lanes[2].hold_miss_frames, 0)

    def test_board_member_name_clipped_ocr_and_switch_retry(self):
        """面板右下角长英文名被亮色节点遮挡截断/缺空格/单字误识仍可唯一校验，且切人校验失败时重试读帧。"""
        import threading
        from types import SimpleNamespace
        from holodreams_auto.board_optimizer import (
            BoardExecutor,
            HOLOMEM_ALIASES,
            member_name_matches,
        )
        from holodreams_auto.context import SetupError
        from holodreams_auto.nav.ocr import OcrItem
        from holodreams_auto.nav.screens import Screen

        # 1. 实机高频 OCR 截断/缺空格/单字误识均只唯一命中目标成员
        clipped_samples = [
            ("omaeIna'nis", "Ninomae Ina'nis"),
            ("omae Ina'nis", "Ninomae Ina'nis"),
            ("NromaeIna'nis", "Ninomae Ina'nis"),
            ("Nromae Ina'nis", "Ninomae Ina'nis"),
            ("abethRoseBloodflame", "Elizabeth Rose Bloodflame"),
            ("eBloodflame", "Elizabeth Rose Bloodflame"),
            ("awaAbyssgard", "Fuwawa Abyssgard"),
            ("cocoAbyssgard", "Mococo Abyssgard"),
            ("gamiKorone", "Inugami Korone"),
            ("issaRavencroft", "Nerissa Ravencroft"),
        ]
        for ocr_txt, target in clipped_samples:
            matched = [m for m in HOLOMEM_ALIASES if member_name_matches(ocr_txt, m)]
            self.assertEqual(matched, [target], f"OCR={ocr_txt!r} expected [{target}], got {matched}")

        # 2. 严防误匹配：跨成员名、共享姓氏残片、无关 UI 文案均必须拒绝
        self.assertFalse(member_name_matches("awaAbyssgard", "Mococo Abyssgard"))
        self.assertFalse(member_name_matches("cocoAbyssgard", "Fuwawa Abyssgard"))
        self.assertFalse(member_name_matches("gamiKorone", "Sakura Miko"))
        self.assertFalse(member_name_matches("ssgard", "Fuwawa Abyssgard"))
        self.assertFalse(member_name_matches("ssgard", "Mococo Abyssgard"))
        self.assertFalse(member_name_matches("hololive", "Ninomae Ina'nis"))
        self.assertFalse(member_name_matches("in", "Ninomae Ina'nis"))

        # 3. 放宽后的 BOARD_MEMBER_NAME_ROI 可覆盖最左端延伸至 x≈750 的超长英文名分段
        dummy_nav = SimpleNamespace(
            cfg=Config(),
            touch=None,
            source=SimpleNamespace(size=(1280, 720)),
            stop=threading.Event(),
            _frame=np.zeros((720, 1280, 3), dtype=np.uint8),
            _sleep=lambda _s: None,
            tap=lambda *_a, **_k: None,
            look=lambda still_ok=False: (Screen.UNKNOWN, []),
        )
        ex_roi = BoardExecutor(dummy_nav, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        long_name_items = [
            OcrItem(748, 622, 112, 26, "Elizabeth"),
            OcrItem(868, 622, 215, 26, "Rose Bloodflame"),
            OcrItem(932, 658, 64, 30, "解锁数"),
        ]
        self.assertEqual(ex_roi._current_board_member(long_name_items), "Elizabeth Rose Bloodflame")

        # 4. 切人后校验循环：首帧误识非空乱码时不提前 break，重试读到正确名后通过；若连续 3 帧为其他成员仍抛 SetupError
        def _make_switch_exec(post_switch_frames: list[list[OcrItem]]) -> BoardExecutor:
            board_other = [OcrItem(920, 622, 140, 26, "姬森璐娜"), OcrItem(40, 20, 180, 36, "Holo成员面板")]
            seq = [
                # _dismiss_node_card() 读帧（无节点卡）
                board_other,
                # recenter_member_board 初查当前成员（为另一人，触发打开切人弹窗）
                board_other,
                # 切人弹窗已打开且直接可见目标成员
                [
                    OcrItem(900, 580, 90, 30, "决定"),
                    OcrItem(520, 350, 140, 24, "Ninomae Ina'nis"),
                ],
                # _wait_board_ready
                [OcrItem(40, 20, 180, 36, "Holo成员面板")],
                *post_switch_frames,
            ]
            idx = {"i": 0}
            def _look(still_ok=False):
                its = seq[min(idx["i"], len(seq) - 1)]
                idx["i"] += 1
                return Screen.UNKNOWN, its
            nav_sw = SimpleNamespace(
                cfg=Config(),
                touch=None,
                source=SimpleNamespace(size=(1280, 720)),
                stop=threading.Event(),
                _frame=np.zeros((720, 1280, 3), dtype=np.uint8),
                _sleep=lambda _s: None,
                tap=lambda *_a, **_k: None,
                look=_look,
            )
            return BoardExecutor(nav_sw, fast_path=True, dry_run=True)  # type: ignore[arg-type]

        ex_retry_ok = _make_switch_exec([
            [OcrItem(920, 622, 120, 26, "???")],
            [OcrItem(920, 622, 160, 26, "omaeIna'nis")],
        ])
        ex_retry_ok.recenter_member_board("Ninomae Ina'nis", recenter=False)

        ex_wrong = _make_switch_exec([
            [OcrItem(920, 622, 120, 26, "Tokino Sora")],
            [OcrItem(920, 622, 120, 26, "Tokino Sora")],
            [OcrItem(920, 622, 120, 26, "Tokino Sora")],
        ])
        with self.assertRaises(SetupError):
            ex_wrong.recenter_member_board("Ninomae Ina'nis", recenter=False)

    def test_connect_card_filter_edge_nudge_toggle_verify_and_stage_c_rewind(self):
        """连结卡筛选抽屉避开底栏遮挡(y>555)轻滚归中、胶囊高亮切换视觉复核与补点，及阶段 C 归顶+半页重叠扫描。"""
        import threading
        from types import SimpleNamespace
        from unittest.mock import patch
        import cv2
        from holodreams_auto.board_optimizer import (
            BOARD_CONNECT_GRID_ROI,
            BoardExecutor,
            ConnectCardSlot,
        )
        from holodreams_auto.nav.ocr import OcrItem
        from holodreams_auto.nav.screens import Screen

        rng = np.random.default_rng(77)
        base_drawer = rng.integers(30, 220, size=(720, 1280, 3), dtype=np.uint8)
        toggled_drawer = base_drawer.copy()
        # 模拟 (1117, 440) 胶囊被点中后高亮变色
        toggled_drawer[422:458, 1060:1175] = (240, 120, 40)

        # 1. 目标成员位于底栏边缘 y=598 时：禁止盲点 y=598，必须先轻滚归中至安全区 (205..555) 再点；
        #    且首点后胶囊无视觉变化时自动重读补点并确认切换成功
        taps1: list[tuple[tuple[int, int], str]] = []
        scrolls1: list[tuple[int, int]] = []
        grab_frames1 = [
            base_drawer.copy(),    # 首次点击前
            base_drawer.copy(),    # 首次点击后（无变化 → 触发补点）
            base_drawer.copy(),    # 补点前
            toggled_drawer.copy(), # 补点后（胶囊高亮 → 校验通过）
            toggled_drawer.copy(), # _wait_connect_grid_ready
        ]
        g1 = {"i": 0}
        def _grab1():
            f = grab_frames1[min(g1["i"], len(grab_frames1) - 1)]
            g1["i"] += 1
            return f, 0.0

        seq1 = [
            [OcrItem(860, 165, 90, 24, "选择全部"), OcrItem(865, 642, 36, 18, "重置")],
            [OcrItem(968, 62, 95, 30, "hololive")],
            [OcrItem(968, 62, 95, 30, "hololive"), OcrItem(979, 140, 81, 20, "hololive")],
            # 首次看到「永远」在底部边缘 y=598（> 555）
            [OcrItem(1095, 586, 44, 24, "永远")],
            # 轻滚归中后「永远」落入安全区 y=440
            [OcrItem(1095, 428, 44, 24, "永远")],
            # 首点无变化后的重读
            [OcrItem(1095, 428, 44, 24, "永远")],
        ]
        s1 = {"i": 0}
        def _look1(still_ok=False):
            its = seq1[min(s1["i"], len(seq1) - 1)]
            s1["i"] += 1
            return Screen.UNKNOWN, its

        nav1 = SimpleNamespace(
            cfg=Config(),
            touch=None,
            source=SimpleNamespace(size=(1280, 720), grab=_grab1),
            stop=threading.Event(),
            _frame=base_drawer.copy(),
            _sleep=lambda _s: None,
            tap=lambda pt, lbl="": taps1.append((tuple(pt), lbl)),
            look=_look1,
        )
        ex1 = BoardExecutor(nav1, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        ex1._scroll_connect_filter_list = lambda sy=540, ey=260, force_drag=False: scrolls1.append((sy, ey))  # type: ignore[method-assign]
        self.assertTrue(ex1._filter_connect_cards_by_member("Tokoyami Towa"))
        # 绝未直接点击 y=598 的边缘坐标
        member_taps = [(pt, lbl) for pt, lbl in taps1 if "连结卡筛选成员·Tokoyami Towa" in lbl]
        self.assertTrue(all(pt[1] <= 555 for pt, _ in member_taps), f"edge tap not nudged: {member_taps}")
        self.assertEqual(len(member_taps), 2)  # 首点无变化 + 补点成功
        self.assertIn((470, 320), scrolls1)

        # 2. 若连续两次点击胶囊均无视觉变化，_filter_connect_cards_by_member 应如实返回 False
        g2 = {"i": 0}
        def _grab2():
            g2["i"] += 1
            return base_drawer.copy(), 0.0
        seq2 = [
            [OcrItem(860, 165, 90, 24, "选择全部"), OcrItem(865, 642, 36, 18, "重置")],
            [OcrItem(968, 62, 95, 30, "hololive")],
            [OcrItem(968, 62, 95, 30, "hololive"), OcrItem(979, 140, 81, 20, "hololive")],
            [OcrItem(1095, 428, 44, 24, "永远")],
            [OcrItem(1095, 428, 44, 24, "永远")],
        ]
        s2 = {"i": 0}
        nav2 = SimpleNamespace(
            cfg=Config(),
            touch=None,
            source=SimpleNamespace(size=(1280, 720), grab=_grab2),
            stop=threading.Event(),
            _frame=base_drawer.copy(),
            _sleep=lambda _s: None,
            tap=lambda *_a, **_k: None,
            look=lambda still_ok=False: (Screen.UNKNOWN, seq2[min((s2.__setitem__("i", s2["i"] + 1) or s2["i"] - 1), len(seq2) - 1)]),
        )
        ex2 = BoardExecutor(nav2, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        self.assertFalse(ex2._filter_connect_cards_by_member("Tokoyami Towa"))

        # 3. 阶段 C 归顶 + 半页重叠步长 (475->315) 扫回漏检的 5★ 卡
        thumb_towa = rng.integers(20, 235, size=(120, 120, 3), dtype=np.uint8)
        thumb_towa[20:100, 20:100] = (180, 70, 210)
        thumb_towa[40:80, 35:85] = (50, 230, 190)

        # 构造 4 页不同卡池画面：第 1 页（顶部往下一格）含目标卡
        pages = [rng.integers(10, 240, size=(720, 1280, 3), dtype=np.uint8) for _ in range(4)]
        card_84 = cv2.resize(thumb_towa, (84, 84), interpolation=cv2.INTER_AREA)
        pages[1][310:394, 820:904] = card_84  # 位于第 1 次半页下滚后的网格内

        pos = {"p": 3}  # 模拟游戏点开已装 4★ 卡槽位时，自动将网格预滚至中段「当前选择」位置（5★ 卡在上方）
        picker_scrolls: list[tuple[int, int]] = []
        def _scroll_picker(sy=515, ey=290, force_drag=False):
            picker_scrolls.append((sy, ey))
            if ey < sy:
                pos["p"] = min(len(pages) - 1, pos["p"] + 1)
            else:
                pos["p"] = max(0, pos["p"] - 1)

        nav3 = SimpleNamespace(
            cfg=Config(),
            touch=None,
            source=SimpleNamespace(size=(1280, 720), grab=lambda: (pages[pos["p"]].copy(), 0.0)),
            stop=threading.Event(),
            _frame=pages[3].copy(),
            _sleep=lambda _s: None,
            tap=lambda *_a, **_k: None,
            look=lambda still_ok=False: (
                Screen.UNKNOWN,
                [OcrItem(980, 210, 80, 24, "稀有度"), OcrItem(1030, 620, 80, 26, "决定")],
            ),
        )
        ex3 = BoardExecutor(nav3, fast_path=True, dry_run=True)  # type: ignore[arg-type]
        ex3._camera_synced = True
        ex3._scroll_connect_picker = _scroll_picker  # type: ignore[method-assign]
        # 模拟筛选阶段失败（返回 False），阶段 C 必须先向上归顶 (280->520) 再半页下滚 (475->315) 命中 pages[1] 上的 5★ 目标卡
        ex3._filter_connect_cards_by_member = lambda _owner: False  # type: ignore[method-assign]
        slot_towa = ConnectCardSlot(
            col=0,
            row=0,
            card_id="00027-5-uniq-0022-00",
            card_name="真心没有尽头的放松夜游",
            owner_member="Tokoyami Towa",
        )
        with patch("holodreams_auto.board_optimizer.fetch_connect_card_thumb", return_value=thumb_towa):
            self.assertTrue(ex3._execute_connect_card(slot_towa))
        self.assertIn((280, 520), picker_scrolls)
        self.assertIn((475, 315), picker_scrolls)

    def test_target_score_comma_separated_input(self):
        """目标刷分（GUI / CLI / config / Maa Agent）均支持 2,963,619 等带千分位分隔符的输入。"""
        import tempfile
        from pathlib import Path
        from holodreams_auto.agent.params import worker_args
        from holodreams_auto.cli import build_parser
        from holodreams_auto.config import Config, apply_override, parse_int_number, sync_config_aliases

        # 1. parse_int_number 覆盖英文逗号、全角逗号、空格、下划线与非法值拒绝
        self.assertEqual(parse_int_number("2,963,619"), 2963619)
        self.assertEqual(parse_int_number(" 2，963，619 "), 2963619)
        self.assertEqual(parse_int_number("2 963 619"), 2963619)
        self.assertEqual(parse_int_number("2_963_619"), 2963619)
        self.assertEqual(parse_int_number(2963619), 2963619)
        self.assertEqual(parse_int_number("", default=0), 0)
        for bad in (True, False, "2,963.5", "abc", ",,,"):
            with self.assertRaises(ValueError):
                parse_int_number(bad)

        # 2. CLI --target-score / --target-pt / --set
        parser = build_parser()
        ns = parser.parse_args(["run", "--target-score", "2,963,619", "--target-pt", "120,000"])
        self.assertEqual(ns.target_score, 2963619)
        self.assertEqual(ns.target_pt, 120000)

        cfg = Config()
        apply_override(cfg, "loop.target_score", "2,963,619")
        self.assertEqual(cfg.loop.target_score, 2963619)
        cfg.loop.target_score = "2，963，619"  # type: ignore[assignment]
        sync_config_aliases(cfg)
        self.assertEqual(cfg.loop.target_score, 2963619)

        # 3. Maa Agent params
        argv = worker_args(
            "score_farm",
            {"target_score": "2,963,619", "score_lb_cost": "0", "difficulty": "expert"},
            {"device.backend": "mumu"},
        )
        self.assertIn("loop.target_score=2963619", argv)

        # 4. GUI 目标刷分输入框支持 "2,963,619" 并正确拼出 --target-score 2963619
        from unittest import mock
        from holodreams_auto.gui import HoloDreamsApp
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.yaml"
            state_path = Path(td) / "gui_state.json"
            with mock.patch("holodreams_auto.gui.GUI_STATE_FILE", state_path):
                app = HoloDreamsApp(str(cfg_path))
                try:
                    app.var_target_score.set("2,963,619")
                    score_args = app._run_args_for_score_farm()
                    self.assertEqual(app.cfg.loop.target_score, 2963619)
                    self.assertEqual(score_args[score_args.index("--target-score") + 1], "2963619")
                    app.var_target_score.set("2，963，619")
                    score_args2 = app._run_args_for_score_farm()
                    self.assertEqual(score_args2[score_args2.index("--target-score") + 1], "2963619")
                finally:
                    app.destroy()

    def test_expected_unlocked_count_origin_and_outer_sockets(self):
        """原点(0,0)绝不计入解锁数；外圈连结槽仅在空着已解锁或放了连结卡时计 +1，且上红臂横向分支绝不跨臂误算左右连结槽。"""
        from holodreams_auto.board_optimizer import (
            ConnectCardSlot,
            HOLODORI_BROWSER_EXTRACTOR_JS,
            MemberBoardPlan,
        )

        # 1. 原点 (0,0) 即使在 target_unlocked 中或装了连结卡，也绝不计入解锁数
        p_origin = MemberBoardPlan(
            member="IRyS",
            target_unlocked=[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)],
            connect_cards=[ConnectCardSlot(col=0, row=0, card_id="00001-5-uniq-0001-00", card_name="test")],
            outer_sockets_known=True,
        )
        self.assertEqual(p_origin.expected_unlocked_count_range(), (5, 5))

        # 2. 外圈连结槽：未解锁（锁住）不计入；空着已解锁或放了连结卡计 +1
        base_arm = [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0)]
        p_sock_locked = MemberBoardPlan(
            member="Tokoyami Towa",
            target_unlocked=list(base_arm),
            outer_sockets_known=True,
        )
        self.assertEqual(p_sock_locked.expected_unlocked_count_range(), (6, 6))

        p_sock_empty_unlocked = MemberBoardPlan(
            member="Tokoyami Towa",
            target_unlocked=[*base_arm, (7, 0)],
            outer_sockets_known=True,
        )
        self.assertEqual(p_sock_empty_unlocked.expected_unlocked_count_range(), (7, 7))

        p_sock_with_card = MemberBoardPlan(
            member="Tokoyami Towa",
            target_unlocked=list(base_arm),
            connect_cards=[ConnectCardSlot(col=7, row=0, card_id="00001-5-uniq-0001-00", card_name="card")],
            outer_sockets_known=True,
        )
        self.assertEqual(p_sock_with_card.expected_unlocked_count_range(), (7, 7))

        # 明确重置的外圈连结槽在旧版 JSON（outer_sockets_known=False）下也不多算 +1
        p_sock_reset = MemberBoardPlan(
            member="Tokoyami Towa",
            reset_nodes=[(7, 0)],
            target_unlocked=list(base_arm),
            outer_sockets_known=False,
        )
        self.assertEqual(p_sock_reset.expected_unlocked_count_range(), (6, 6))

        # 3. 跨臂回归（Inugami Korone 实机案例）：上红臂的 (-7,-6)/(-7,-8)/(-8,-8)/(7,-6)/(8,-8) 只桥接 (0,-7)，
        #    绝不能跨臂误判成左连结槽 (-7,0) 或右连结槽 (7,0) 已解锁！
        korone_like = MemberBoardPlan(
            member="Inugami Korone",
            target_unlocked=[
                (0, -1), (0, -2), (0, -3), (0, -4), (0, -5), (0, -6),
                (0, -8), (-1, -8), (-7, -8), (-8, -8), (-7, -6), (7, -6), (8, -8),
                (-1, 0), (-2, 0), (-3, 0), (-4, 0), (-5, 0), (-6, 0),
            ],
            connect_cards=[
                ConnectCardSlot(col=0, row=0, card_id="c0", card_name="center"),
                ConnectCardSlot(col=0, row=-7, card_id="ct", card_name="top"),
            ],
            outer_sockets_known=True,
        )
        # 19 个普通格 + 1 个上连结槽 (0,-7) = 20；左连结槽 (-7,0) 未开不计，原点 (0,0) 不计
        self.assertEqual(korone_like.expected_unlocked_count_range(), (20, 20))
        # 旧版未带 outer_sockets_known 的 JSON：(-6,0) 已开故 (-7,0) 可能锁住或空开，区间应为 (20, 21) 而非错误的 (21, 21)
        korone_legacy = MemberBoardPlan.from_dict({**korone_like.to_dict(), "outer_sockets_known": False})
        self.assertEqual(korone_legacy.expected_unlocked_count_range(), (20, 21))

        # 4. 上红臂 (1,-7) 也应正确判定桥接 (0,-7)
        top_side = MemberBoardPlan(
            member="Sakura Miko",
            target_unlocked=[(0, -1), (0, -2), (0, -3), (0, -4), (0, -5), (0, -6), (1, -7)],
            outer_sockets_known=True,
        )
        self.assertEqual(top_side.expected_unlocked_count_range(), (8, 8))

        # 5. to_dict / from_dict 保留 outer_sockets_known，浏览器导出脚本包含外圈连结槽标记
        rt = MemberBoardPlan.from_dict(korone_like.to_dict())
        self.assertTrue(rt.outer_sockets_known)
        self.assertIn("outer_sockets_known:true", HOLODORI_BROWSER_EXTRACTOR_JS)

    def test_board_visual_scan_ribbon_immunity_reconcile_early_stop_and_material_guard(self) -> None:
        import threading
        from types import SimpleNamespace
        from unittest import mock

        import cv2

        from holodreams_auto.board_optimizer import (
            BOARD_CELL_PX,
            BOARD_ORIGIN_DEFAULT,
            BoardExecutor,
            ConnectCardSlot,
            MemberBoardPlan,
            canonical_member_name,
            classify_board_cell,
        )
        from holodreams_auto.nav.ocr import OcrItem

        # 1. 高饱和彩带背景（模拟 IRyS 深洋红彩带）下，未解锁灰白格（含外圈彩色细边 r=36..40）绝不误判为 unlocked；
        #    同彩带背景上的已解锁高饱和实心格仍准确判为 unlocked。
        ribbon_frame = np.full((720, 1280, 3), (185, 30, 210), dtype=np.uint8)  # HSV S≈219 极高饱和彩带
        # (1,0) 处画未解锁节点：灰白实心内圆 r=37 + 高饱和外细边 r=39 + 中心小图标
        ox, oy = round(BOARD_ORIGIN_DEFAULT[0]), round(BOARD_ORIGIN_DEFAULT[1])
        cell_px = round(BOARD_CELL_PX)
        lx, ly = ox + cell_px, oy
        cv2.circle(ribbon_frame, (lx, ly), 37, (235, 232, 238), -1)
        cv2.circle(ribbon_frame, (lx, ly), 39, (220, 140, 40), 3)
        cv2.circle(ribbon_frame, (lx, ly), 14, (200, 110, 35), 2)
        self.assertEqual(classify_board_cell(ribbon_frame, lx, ly), "locked")

        # (-1,0) 处画已解锁节点：高饱和亮蓝实心圆 r=38 + 白色中心图标 r=16
        ux, uy = ox - cell_px, oy
        cv2.circle(ribbon_frame, (ux, uy), 38, (235, 145, 45), -1)
        cv2.circle(ribbon_frame, (ux, uy), 16, (250, 250, 250), -1)
        self.assertEqual(classify_board_cell(ribbon_frame, ux, uy), "unlocked")

        # (1,1) 是非合法棋盘空洞（不在 STANDARD_BOARD_CELLS），即便上面出现高亮色块/水印，_scan_visible_cells 也必须忽略！
        hx, hy = ox + cell_px, oy + cell_px
        cv2.circle(ribbon_frame, (hx, hy), 38, (55, 65, 240), -1)
        cv2.circle(ribbon_frame, (hx, hy), 16, (250, 250, 250), -1)

        class _ScanNav:
            def __init__(self, frm: np.ndarray) -> None:
                self.stop = threading.Event()
                self.source = SimpleNamespace(size=(1280, 720))
                self.touch = SimpleNamespace(down=lambda *a: None, move=lambda *a: None, up=lambda *a: None, flush=lambda: None)
                self._frame = frm
                self.taps: list[str] = []

            def _sleep(self, _s: float) -> None:
                pass

            def tap(self, _pt, label: str = "") -> None:
                self.taps.append(label)

            def look(self, **_kw):
                return self._frame, []

        ex_scan = BoardExecutor(_ScanNav(ribbon_frame), fast_path=True, dry_run=False)  # type: ignore[arg-type]
        u_cells: set[tuple[int, int]] = set()
        l_cells: set[tuple[int, int]] = set()
        ex_scan._scan_visible_cells(u_cells, l_cells)
        self.assertIn((-1, 0), u_cells)
        self.assertIn((1, 0), l_cells)
        self.assertNotIn((1, 1), u_cells)
        self.assertNotIn((1, 1), l_cells)

        # 2. 自动校准重置阶段逐次早停：假多开 4 个分支 [(0,5), (-8,1), (7,1), (0,-8)]，
        #    仅第 1 个 (0,5) 重置成功后 HUD 已一致 → 立刻早停（只执行 1 次重置），且不触发未重置象限 (7,0) 外圈连结卡复核！
        nav_es = _ScanNav(ribbon_frame)
        ex_es = BoardExecutor(nav_es, fast_path=True, dry_run=False, equip_connect_cards=True)  # type: ignore[arg-type]
        ex_es.ensure_on_board = lambda: True  # type: ignore[method-assign]
        ex_es.recenter_member_board = lambda *a, **kw: None  # type: ignore[method-assign]
        ex_es._dismiss_node_card = lambda *a, **kw: None  # type: ignore[method-assign]
        ex_es.scan_member_board = lambda _m: {  # type: ignore[method-assign]
            "unlocked": {(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (-8, 1), (7, 1), (0, -8)},
            "locked": set(),
        }
        reset_exec_log: list[tuple[int, int]] = []
        def _fake_reset(c: int, r: int) -> bool:
            reset_exec_log.append((c, r))
            return True
        ex_es._execute_reset_node = _fake_reset  # type: ignore[method-assign]
        cc_checked: list[tuple[int, int]] = []
        ex_es._run_member_connect_cards = lambda p: (cc_checked.extend((s.col, s.row) for s in p.connect_cards) or len(p.connect_cards))  # type: ignore[method-assign]
        ex_es._verify_member_points = lambda _p, phase="": {  # type: ignore[method-assign]
            "game_points_remaining": 90,
            "expected_points_remaining": 90,
            "points_match": True,
            "game_unlocked": 4,
            "expected_unlocked_range": [4, 4],
            "unlocked_match": True,
        }
        plan_es = MemberBoardPlan(
            member="IRyS",
            target_unlocked=[(0, 1), (0, 2), (0, 3), (0, 4)],
            points_remaining=90,
            connect_cards=[
                ConnectCardSlot(col=0, row=0, card_id="c0", card_name="center"),
                ConnectCardSlot(col=7, row=0, card_id="c7", card_name="right"),
            ],
        )
        res_es = ex_es._auto_reconcile_on_mismatch(
            plan_es,
            {"game_points_remaining": 88, "expected_points_remaining": 90, "points_match": False, "game_unlocked": 5, "unlocked_match": False},
        )
        self.assertEqual(len(reset_exec_log), 1)  # 第 1 次重置后立即早停，不再空跑剩余 3 处假多开分支
        self.assertEqual(res_es.get("reconcile_resets"), 1)
        self.assertTrue(res_es.get("points_match"))
        self.assertEqual(cc_checked, [])  # 实际只重置了下方象限 (0,5)，绝不误触发右翼外圈槽 (7,0) 复核

        # 3. 缺材料防无效自动校准循环：本轮已记录材料不足且仅漏开（无多开）时跳过全盘扫描；若存在多开仍须正常校准
        scan_calls = {"n": 0}
        ex_mat = BoardExecutor(nav_es, fast_path=True, dry_run=False)  # type: ignore[arg-type]
        def _count_scan(_m: str):
            scan_calls["n"] += 1
            return {"unlocked": {(0, 1), (0, 2)}, "locked": set()}
        ex_mat.scan_member_board = _count_scan  # type: ignore[method-assign]
        ex_mat._insufficient_material_members.add(canonical_member_name("La+ Darknesss"))
        plan_mat = MemberBoardPlan(member="La+ Darknesss", target_unlocked=[(0, 1), (0, 2)], points_remaining=43)
        ex_mat._auto_reconcile_on_mismatch(
            plan_mat,
            {
                "game_points_remaining": 58,
                "expected_points_remaining": 43,
                "points_match": False,
                "game_unlocked": 16,
                "expected_unlocked_range": [21, 21],
                "unlocked_match": False,
            },
        )
        self.assertEqual(scan_calls["n"], 0)  # 仅因缺材料漏开 → 跳过无效全盘扫描
        # 若存在多开（游戏剩余点数 < 预期），仍必须执行自动校准
        ex_mat._auto_reconcile_on_mismatch(
            plan_mat,
            {
                "game_points_remaining": 40,
                "expected_points_remaining": 43,
                "points_match": False,
                "game_unlocked": 22,
                "expected_unlocked_range": [21, 21],
                "unlocked_match": False,
            },
        )
        self.assertEqual(scan_calls["n"], 1)

        # 4. 连结槽 (0,0) 选卡面板慢弹出时，0.75s 补检应成功识别并继续装备流程（不再误判跳过）
        class _SlowPickerNav(_ScanNav):
            def __init__(self, frm: np.ndarray) -> None:
                super().__init__(frm)
                self.look_n = 0

            def look(self, **_kw):
                self.look_n += 1
                if self.look_n == 1:
                    # 第 1 次 look 面板尚未淡入完成
                    return self._frame, [OcrItem(text="Holo成员面板", x=100, y=40, w=140, h=24)]
                # 第 2 次补检时选卡面板已淡入完成（含「算了」+「决定」+「卸下」）
                return self._frame, [
                    OcrItem(text="卸下", x=740, y=300, w=50, h=24),
                    OcrItem(text="算了", x=810, y=615, w=60, h=28),
                    OcrItem(text="决定", x=1040, y=615, w=60, h=28),
                ]

        nav_sp = _SlowPickerNav(ribbon_frame)
        ex_sp = BoardExecutor(nav_sp, fast_path=True, dry_run=True, equip_connect_cards=True)  # type: ignore[arg-type]
        ex_sp._camera_synced = True
        ex_sp._dismiss_node_card = lambda *a, **kw: None  # type: ignore[method-assign]
        ex_sp._wait_connect_grid_ready = lambda timeout_s=1.6: ribbon_frame  # type: ignore[method-assign]
        with mock.patch("holodreams_auto.board_optimizer.fetch_connect_card_thumb", return_value=None):
            ok_slow = ex_sp._execute_connect_card(ConnectCardSlot(col=0, row=0, card_id="__REMOVE__", card_name="卸下"))
        self.assertTrue(ok_slow)
        self.assertGreaterEqual(nav_sp.look_n, 2)

    def test_vision_player_round10_reschedule_blue_beam_slide_and_miss_fixes(self) -> None:
        """验证 Round 10：_TouchWorker 次帧改期、蓝光柱截断恢复与双押白连线过滤、金闪误升级防护、斜滑防抢判与长条后新键防漏。"""
        import time

        from holodreams_auto.config import TouchParams, VisionPlayParams
        from holodreams_auto.geometry import Geometry
        from holodreams_auto.player.clock import now as _clock_now
        from holodreams_auto.player.vision import VisionPlayer, VisionStats, _TouchWorker

        class _KbRec:
            is_keyboard_lanes = True

            def __init__(self) -> None:
                self.events: list[tuple[str, int, float]] = []

            def down(self, f: int, x: int, y: int) -> None:
                self.events.append(("down", f, _clock_now()))

            def move(self, f: int, x: int, y: int) -> None:
                self.events.append(("move", f, _clock_now()))

            def up(self, f: int) -> None:
                self.events.append(("up", f, _clock_now()))

            def flush(self) -> None:
                pass

            def release_all(self) -> None:
                pass

        # 1. _TouchWorker.reschedule_pending_down：未发键时原地精确改期，已发键后安全无操作
        kb1 = _KbRec()
        w1 = _TouchWorker(kb1, TouchParams(tap_hold_ms=20.0, max_fingers=10))
        try:
            t0 = _clock_now()
            f_tap = w1.schedule_tap(2, 500, 580, t0 + 0.045, 0.020)
            self.assertEqual(f_tap, 2)
            ok_rs = w1.reschedule_pending_down(f_tap, t0 + 0.075, 0.020)
            self.assertTrue(ok_rs)
            time.sleep(0.125)
            # 按键已发送后改期必须返回 False 且不产生重复按压
            self.assertFalse(w1.reschedule_pending_down(f_tap, t0 + 0.160, 0.020))
        finally:
            w1.close()
        downs_l2 = [et for op, f, et in kb1.events if op == "down" and f == 2]
        ups_l2 = [et for op, f, et in kb1.events if op == "up" and f == 2]
        self.assertEqual(len(downs_l2), 1, f"改期不应重复发键: {kb1.events}")
        self.assertEqual(len(ups_l2), 1, f"改期不应重复抬键: {kb1.events}")
        self.assertGreaterEqual(downs_l2[0] - t0, 0.065, f"改期后按下时刻未生效: {downs_l2[0] - t0:.4f}s")

        # 1b. 负向提前改期边界保护：同轨堆中已有前一颗音符尚未执行的 up 时，新 down 绝不可插到旧 up 之前
        from holodreams_auto.player.clock import high_resolution_timer

        kb1b = _KbRec()
        with high_resolution_timer():
            w1b = _TouchWorker(kb1b, TouchParams(tap_hold_ms=20.0, max_fingers=10))
            try:
                t1 = _clock_now()
                # 第 1 颗音符：down@+10ms, up@+60ms（长按/延长释放）
                f_prev = w1b.start_hold(2, 500, 580, t1 + 0.010)
                w1b.release_hold(f_prev, t1 + 0.060)
                # 第 2 颗音符：原定 down@+95ms, up@+115ms
                f_next = w1b.schedule_tap(2, 500, 580, t1 + 0.095, 0.020)
                self.assertEqual(f_next, 2)
                # 试图负向提前到 +40ms（早于前一颗音符的 up@+60ms）：必须钳位到 >= +68ms，严禁插到旧 up 之前
                ok_neg = w1b.reschedule_pending_down(f_next, t1 + 0.040, 0.020)
                self.assertTrue(ok_neg)
                time.sleep(0.160)
            finally:
                w1b.close()
        seq_l2 = [(op, et - t1) for op, f, et in kb1b.events if f == 2]
        ops_l2 = [op for op, _ in seq_l2]
        self.assertEqual(ops_l2, ["down", "up", "down", "up"], f"负向改期破坏了前键 up 与新键 down 顺序: {seq_l2}")
        self.assertGreaterEqual(seq_l2[2][1], 0.064, f"负向改期未钳位至旧 up+8ms 之后: {seq_l2}")
        self.assertGreaterEqual(seq_l2[2][1] - seq_l2[1][1], 0.004, f"新键 down 与旧键 up 间隔过近: {seq_l2}")

        # 2. 蓝光柱上：3~4 行白色双押连线必须被拒绝，而真实蓝/白音符应准确恢复 bot_unclipped 底边
        geo = Geometry(1280, 720)
        kb2 = _KbRec()
        evs2: list[dict[str, object]] = []
        vp = VisionPlayer(
            geo,
            VisionPlayParams(lookahead_top=0.24, lookahead_bottom=0.045, lead_ms=22.0),
            TouchParams(),
            backend=kb2,  # type: ignore[arg-type]
            note_speed=10.0,
            record_only=True,
            trace_hook=lambda _s, _t, _m, e: evs2.extend(e),
        )
        stats = VisionStats()
        dummy_w = object()
        bg = np.full((720, 1280, 3), 24, dtype=np.uint8)
        t = 1.0
        vp._step_crop(bg[vp.y_top : vp.y_bot], t, stats, True, dummy_w)  # type: ignore[arg-type]

        y_trig = vp.y_top + vp._trig_idx()
        hx0_3, hx1_3 = vp.lane_cols_head[3]
        # 2a. 蓝光柱 + 仅 6px 高白色双押连线 -> 必须拒判（0 tap）
        f_conn = bg.copy()
        f_conn[vp.y_top : vp.y_bot, hx0_3:hx1_3] = (170, 128, 60)
        f_conn[y_trig + 16 : y_trig + 22, hx0_3:hx1_3] = (255, 255, 245)
        t += 1.0 / 60.0
        vp._step_crop(f_conn[vp.y_top : vp.y_bot], t, stats, True, dummy_w)  # type: ignore[arg-type]
        self.assertEqual(
            sum(1 for e in evs2 if e["lane"] == 3 and e["kind"] == "tap"),
            0,
            f"蓝光柱上的薄白色双押连线不应误触为单键: {evs2}",
        )

        # 2b. 同蓝光柱上的真实蓝/白音符（高 20px 进入触发带顶部）-> 准确恢复 bot_unclipped=True 且不被拉到底边 y_bot
        f_real_on_beam = bg.copy()
        f_real_on_beam[vp.y_top : vp.y_bot, hx0_3:hx1_3] = (170, 128, 60)
        f_real_on_beam[y_trig - 14 : y_trig + 14, hx0_3:hx1_3] = (245, 220, 90)
        f_real_on_beam[y_trig + 12 : y_trig + 18, hx0_3:hx1_3] = (255, 245, 200)
        t += 1.0 / 60.0
        m_beam = vp._analyze_crop_detailed(f_real_on_beam[vp.y_top : vp.y_bot])[3]
        self.assertTrue(m_beam.head_ok)
        self.assertTrue(m_beam.bot_unclipped, f"蓝光柱上真实音符应恢复 bot_unclipped: {m_beam}")
        self.assertLess(m_beam.bar_bot_y, vp.y_bot - 15.0)

        # 3. 活跃长条残留绿光柱上落入全新蓝/白单键（MISS #1/#2 根因）-> 立即释放旧长按并在本帧触发单键
        vp3 = VisionPlayer(
            geo,
            VisionPlayParams(lookahead_top=0.24, lookahead_bottom=0.045, lead_ms=22.0),
            TouchParams(),
            backend=_KbRec(),  # type: ignore[arg-type]
            note_speed=10.0,
            record_only=True,
        )
        evs3: list[dict[str, object]] = []
        vp3.trace_hook = lambda _s, _t, _m, e: evs3.extend(e)
        st3 = VisionStats()
        t3 = 1.0
        vp3._step_crop(bg[vp3.y_top : vp3.y_bot], t3, st3, True, dummy_w)  # type: ignore[arg-type]
        hx0_2, hx1_2 = vp3.lane_cols_head[2]
        rx0_2, rx1_2 = vp3.lane_cols_Ribbon[2]
        # 先起按绿长条
        f_gh = bg.copy()
        f_gh[vp3.y_top : y_trig + 2, rx0_2:rx1_2] = (50, 225, 60)
        f_gh[y_trig : y_trig + 22, hx0_2:hx1_2] = (140, 245, 190)
        t3 += 1.0 / 60.0
        vp3._step_crop(f_gh[vp3.y_top : vp3.y_bot], t3, st3, True, dummy_w)  # type: ignore[arg-type]
        self.assertTrue(vp3._lanes[2].holding)
        # 长条上方残余淡绿光柱 + 触发带落入高饱和蓝/白单键
        f_blue_after = bg.copy()
        f_blue_after[vp3.y_top : y_trig, rx0_2:rx1_2] = (90, 195, 110)
        f_blue_after[y_trig + 2 : y_trig + 20, hx0_2:hx1_2] = (255, 230, 80)
        f_blue_after[y_trig + 16 : y_trig + 22, hx0_2:hx1_2] = (255, 250, 225)
        evs3.clear()
        t3 += 0.08
        vp3._step_crop(f_blue_after[vp3.y_top : vp3.y_bot], t3, st3, True, dummy_w)  # type: ignore[arg-type]
        kinds3 = [e["kind"] for e in evs3 if e["lane"] == 2]
        self.assertIn("hold_release", kinds3, f"蓝键入窗应先释放旧长按: {evs3}")
        self.assertIn("tap", kinds3, f"释放旧长按后应立即触发新蓝键防止 MISS: {evs3}")

        # 4. 刚松手邻轨防斜滑抢拉 & 禁止跨已占中间轨 2 轨大跳 & 禁止 85ms 内往返乒乓
        vp4 = VisionPlayer(
            geo,
            VisionPlayParams(lookahead_top=0.24, lookahead_bottom=0.045, lead_ms=22.0),
            TouchParams(),
            backend=_KbRec(),  # type: ignore[arg-type]
            note_speed=10.0,
            record_only=True,
        )
        evs4: list[dict[str, object]] = []
        vp4.trace_hook = lambda _s, _t, _m, e: evs4.extend(e)
        st4 = VisionStats()
        t4 = 1.0
        vp4._step_crop(bg[vp4.y_top : vp4.y_bot], t4, st4, True, dummy_w)  # type: ignore[arg-type]
        # L4 持条，L3 刚刚在 16ms 前松手，L3 尚有绿丝带残留 -> L4 严禁滑入 L3 强拉其待执行松手
        vp4._lanes[4].active = True
        vp4._lanes[4].holding = True
        vp4._lanes[4].cur_lane = 4
        vp4._lanes[4].down_at = t4 - 0.15
        vp4._lanes[4].release_at = t4 + 0.05
        vp4._lanes[3].last_hold_end_at = t4 - 0.016
        f_rel_nb = bg.copy()
        rx0_3, rx1_3 = vp4.lane_cols_Ribbon[3]
        f_rel_nb[vp4.y_top : y_trig, rx0_3:rx1_3] = (50, 225, 60)
        t4 += 1.0 / 60.0
        vp4._step_crop(f_rel_nb[vp4.y_top : vp4.y_bot], t4, st4, True, dummy_w)  # type: ignore[arg-type]
        self.assertEqual(
            [e for e in evs4 if e["kind"] == "slide_move" and e["lane"] == 3],
            [],
            f"不应滑入刚松手 33ms 内的邻轨 L3: {evs4}",
        )

        # 5. 金条刚松手后 17ms 紧接全新金色长条起手（MISS #3-#5 根因）不应被 cooldown_s(35ms) 吞掉
        vp5 = VisionPlayer(
            geo,
            VisionPlayParams(lookahead_top=0.24, lookahead_bottom=0.045, lead_ms=22.0),
            TouchParams(),
            backend=_KbRec(),  # type: ignore[arg-type]
            note_speed=10.0,
            record_only=True,
        )
        evs5: list[dict[str, object]] = []
        vp5.trace_hook = lambda _s, _t, _m, e: evs5.extend(e)
        st5 = VisionStats()
        t5 = 1.0
        vp5._step_crop(bg[vp5.y_top : vp5.y_bot], t5, st5, True, dummy_w)  # type: ignore[arg-type]
        # 模拟 L4 刚在 17ms 前结束上一条长按且已解除锁存
        vp5._lanes[4].last_trigger_at = t5
        vp5._lanes[4].last_hold_end_at = t5
        vp5._lanes[4].note_latched = False
        f_gold_next = bg.copy()
        rx0_4, rx1_4 = vp5.lane_cols_Ribbon[4]
        hx0_4, hx1_4 = vp5.lane_cols_head[4]
        f_gold_next[vp5.y_top : y_trig + 2, rx0_4:rx1_4] = (80, 215, 225)
        f_gold_next[y_trig + 2 : y_trig + 24, hx0_4:hx1_4] = (95, 240, 250)
        t5 += 0.017
        vp5._step_crop(f_gold_next[vp5.y_top : vp5.y_bot], t5, st5, True, dummy_w)  # type: ignore[arg-type]
        self.assertTrue(
            any(e["kind"] == "hold_start" and e["lane"] == 4 for e in evs5),
            f"长条刚结束 17ms 后的全新金条起手不应被 cooldown 漏判: {evs5}",
        )

    def test_vision_player_round11_125fps_cyan_beam_and_wide_dedup_fixes(self) -> None:
        """验证 Round 11：青绿击打光柱 trig_g_b 隔离、125 FPS 时间化 hold_miss_since/static_since、
        fresh_post_hold_accent 穿透 note_latched、持续长条邻轨不吞蓝单键与贴底纯青单键豁免。"""
        from holodreams_auto.config import TouchParams, VisionPlayParams
        from holodreams_auto.geometry import Geometry
        from holodreams_auto.player.vision import VisionPlayer, VisionStats

        class _KbStub:
            is_keyboard_lanes = True
            def down(self, f: int, x: int, y: int) -> None: pass
            def move(self, f: int, x: int, y: int) -> None: pass
            def up(self, f: int) -> None: pass
            def flush(self) -> None: pass
            def release_all(self) -> None: pass

        class _DummyWorker:
            def schedule_tap(self, lane: int, tx: int, ty: int, start_at: float, hold_s: float) -> int: return lane
            def start_hold(self, lane: int, tx: int, ty: int, start_at: float) -> int: return lane
            def release_hold(self, finger: int, at: float) -> None: pass
            def move_hold(self, finger: int, tx: int, ty: int, at: float, target_lane: int = -1) -> int: return target_lane if target_lane >= 0 else finger
            def upgrade_hold(self, finger: int, lane: int, tx: int, ty: int, at: float) -> int: return lane
            def reschedule_pending_down(self, finger: int, new_start_at: float, hold_s: float | None = None) -> bool: return True

        geo = Geometry(1280, 720)
        bg = np.full((720, 1280, 3), (38, 42, 46), dtype=np.uint8)
        dummy_w = _DummyWorker()

        # 1. 青绿击打光柱（G-B <= 30，无硬边）必须标为 is_beam=True 且不误启 hold_start；
        #    真翠绿长条带（G-B >= 65）必须正常放行
        vp1 = VisionPlayer(
            geo,
            VisionPlayParams(lookahead_top=0.24, lookahead_bottom=0.045, lead_ms=22.0),
            TouchParams(),
            backend=_KbStub(),  # type: ignore[arg-type]
            note_speed=9.0,
            record_only=True,
        )
        evs1: list[dict[str, object]] = []
        vp1.trace_hook = lambda _s, _t, _m, e: evs1.extend(e)
        st1 = VisionStats()
        vp1._step_crop(bg[vp1.y_top : vp1.y_bot], 1.0, st1, True, dummy_w)  # type: ignore[arg-type]
        f_cyan_beam = bg.copy()
        rx0_1, rx1_1 = vp1.lane_cols_Ribbon[1]
        hx0_1, hx1_1 = vp1.lane_cols_head[1]
        # 平滑青绿击打光柱：B=192, G=216 (G-B=24 <= 48), R=48
        f_cyan_beam[vp1.y_top : vp1.y_bot, min(rx0_1, hx0_1) : max(rx1_1, hx1_1)] = (192, 216, 48)
        ms_cb = vp1._analyze_crop_detailed(f_cyan_beam[vp1.y_top : vp1.y_bot])
        self.assertTrue(ms_cb[1].is_beam, f"青绿击打光柱应被标为 is_beam=True: {ms_cb[1]}")
        self.assertFalse(ms_cb[1].head_ok, f"青绿击打光柱不应通过 head_ok: {ms_cb[1]}")
        # 真翠绿长条带：B=138, G=212 (G-B=74 >= 48), R=88
        f_emerald = bg.copy()
        f_emerald[vp1.y_top : vp1.y_bot, min(rx0_1, hx0_1) : max(rx1_1, hx1_1)] = (138, 212, 88)
        ms_em = vp1._analyze_crop_detailed(f_emerald[vp1.y_top : vp1.y_bot])
        self.assertFalse(ms_em[1].is_beam, f"真翠绿长条带不应被误判为 is_beam: {ms_em[1]}")
        self.assertTrue(ms_em[1].head_ok, f"真翠绿长条带应保留 head_ok=True: {ms_em[1]}")

        # 2. 125 FPS（8ms/帧）下，长条遭遇 2 帧（仅 8ms 跨度）光柱遮挡不得提前松手，须持续 >=15ms（第 3 帧）才释放
        vp2 = VisionPlayer(
            geo,
            VisionPlayParams(lookahead_top=0.24, lookahead_bottom=0.045, lead_ms=22.0),
            TouchParams(),
            backend=_KbStub(),  # type: ignore[arg-type]
            note_speed=9.0,
            record_only=True,
        )
        evs2: list[dict[str, object]] = []
        vp2.trace_hook = lambda _s, _t, _m, e: evs2.extend(e)
        st2 = VisionStats()
        t2 = 2.0
        vp2._step_crop(bg[vp2.y_top : vp2.y_bot], t2, st2, True, dummy_w)  # type: ignore[arg-type]
        vp2._lanes[2].active = True
        vp2._lanes[2].holding = True
        vp2._lanes[2].cur_lane = 2
        vp2._lanes[2].down_at = t2 - 0.15
        vp2._lanes[2].release_at = t2 + 0.05
        f_beam2 = bg.copy()
        hx0_2, hx1_2 = vp2.lane_cols_head[2]
        # 纯蓝色平滑光柱（is_beam=True, hold_rib_ok=False, hold_tail_ok=False）
        f_beam2[vp2.y_top : vp2.y_bot, hx0_2:hx1_2] = (210, 140, 60)
        # 第 1 帧缺失（+8ms）：elapsed=0ms -> 不释放
        t2 += 0.008
        vp2._step_crop(f_beam2[vp2.y_top : vp2.y_bot], t2, st2, True, dummy_w)  # type: ignore[arg-type]
        self.assertTrue(vp2._lanes[2].holding, "125 FPS 第 1 帧光柱遮挡不应松手")
        # 第 2 帧缺失（+8ms）：elapsed=8ms < 45ms -> 仍不释放（普通长条无尾判，严防 125 FPS 光柱遮挡误断）
        t2 += 0.008
        vp2._step_crop(f_beam2[vp2.y_top : vp2.y_bot], t2, st2, True, dummy_w)  # type: ignore[arg-type]
        self.assertTrue(vp2._lanes[2].holding, "125 FPS 第 2 帧（仅 8ms 跨度）光柱遮挡不应提前松手")
        # 第 3 帧缺失（+8ms，累计 16ms < 45ms）：Round 12 普通无尾滑长条取消激进 15ms 早斩，仍须保持持有
        t2 += 0.008
        vp2._step_crop(f_beam2[vp2.y_top : vp2.y_bot], t2, st2, True, dummy_w)  # type: ignore[arg-type]
        self.assertTrue(vp2._lanes[2].holding, "Round 12 普通长条 16ms 瞬态光柱遮挡应继续保持持有")
        # 持续至 >=45ms（累计 48ms）后安全释放
        for _ in range(4):
            t2 += 0.008
            vp2._step_crop(f_beam2[vp2.y_top : vp2.y_bot], t2, st2, True, dummy_w)  # type: ignore[arg-type]
        self.assertFalse(vp2._lanes[2].holding, "125 FPS 持续 >=45ms 光柱缺失后应正常释放")

        # 3. fresh_post_hold_accent 在 note_latched 尚未解锁时（长条刚结束 17ms）仍须触发全新金条起手
        vp3 = VisionPlayer(
            geo,
            VisionPlayParams(lookahead_top=0.24, lookahead_bottom=0.045, lead_ms=22.0),
            TouchParams(),
            backend=_KbStub(),  # type: ignore[arg-type]
            note_speed=10.0,
            record_only=True,
        )
        evs3: list[dict[str, object]] = []
        vp3.trace_hook = lambda _s, _t, _m, e: evs3.extend(e)
        st3 = VisionStats()
        t3 = 3.0
        vp3._step_crop(bg[vp3.y_top : vp3.y_bot], t3, st3, True, dummy_w)  # type: ignore[arg-type]
        vp3._lanes[1].last_trigger_at = t3
        vp3._lanes[1].last_hold_end_at = t3
        vp3._lanes[1].note_latched = True  # 模拟 _finish_hold_release 遗留的锁存态
        f_gold = bg.copy()
        y_trig = vp3.y_top + vp3._trig_idx()
        rx0_1, rx1_1 = vp3.lane_cols_Ribbon[1]
        hx0_1, hx1_1 = vp3.lane_cols_head[1]
        f_gold[vp3.y_top : y_trig + 2, rx0_1:rx1_1] = (80, 215, 225)
        f_gold[y_trig + 2 : y_trig + 24, hx0_1:hx1_1] = (95, 240, 250)
        t3 += 0.017
        vp3._step_crop(f_gold[vp3.y_top : vp3.y_bot], t3, st3, True, dummy_w)  # type: ignore[arg-type]
        self.assertTrue(
            any(e["kind"] == "hold_start" and e["lane"] == 1 for e in evs3),
            f"长条刚结束 17ms 且 note_latched=True 时全新金条应穿透触发: {evs3}",
        )

    def test_vision_player_round11b_connector_glow_upgrade_and_slide_fixes(self) -> None:
        """验证 Round 11b：底边白连线通用拒识、外侧轨暗光晕簇剥离、白/绿核长条头光柱裁剪、upgrade_hold 禁重按与禁滑入无头光柱。"""
        import numpy as np
        from holodreams_auto.config import GeometryParams, TouchParams, VisionPlayParams
        from holodreams_auto.geometry import Geometry
        from holodreams_auto.player.vision import VisionPlayer, VisionStats, _TouchWorker

        class _KbStub:
            is_keyboard_lanes = True

            def __init__(self) -> None:
                self.ops: list[tuple[str, int]] = []

            def down(self, f: int, x: int, y: int) -> None:
                self.ops.append(("down", f))

            def move(self, f: int, x: int, y: int) -> None:
                self.ops.append(("move", f))

            def up(self, f: int) -> None:
                self.ops.append(("up", f))

            def flush(self) -> None:
                pass

            def release_all(self) -> None:
                pass

        geo = Geometry(1280, 720, GeometryParams())
        vp = VisionPlayer(
            geo,
            VisionPlayParams(lookahead_top=0.24, lookahead_bottom=0.045, lead_ms=22.0),
            TouchParams(),
            backend=_KbStub(),  # type: ignore[arg-type]
            note_speed=10.0,
            record_only=True,
        )
        bg = np.full((720, 1280, 3), 24, dtype=np.uint8)
        vp._analyze_crop_detailed(bg[vp.y_top : vp.y_bot])

        # 1. 滑入底部 3 行（rows roi_s-3:roi_s）的 3 行白色双押连线（落于蓝光柱上，R≈G≈B≈245）必须被通用拒识，不绕过 bot3_max_r<115
        f_conn = bg.copy()
        hx0_2, hx1_2 = vp.lane_cols_head[2]
        f_conn[vp.y_top : vp.y_bot, hx0_2:hx1_2] = (210, 140, 60)
        f_conn[vp.y_bot - 6 : vp.y_bot, hx0_2:hx1_2] = (245, 245, 245)
        m_conn = vp._analyze_crop_detailed(f_conn[vp.y_top : vp.y_bot])[2]
        self.assertFalse(m_conn.head_ok, f"贴底 3 行白色双押连线不应误触发 head_ok: {m_conn}")
        self.assertTrue(m_conn.is_beam, f"贴底 3 行白色双押连线应归类为 is_beam: {m_conn}")

        # 2. 外侧轨（L5）真实入窗音符下方隔暗谷附着低红暗光晕簇 -> 剥离暗光晕下簇，bar_bot_y 不被拉到底部
        f_glow = bg.copy()
        hx0_5, hx1_5 = vp.lane_cols_head[5]
        y_trig = vp.y_top + vp._trig_idx()
        f_glow[vp.y_top : y_trig + 12, hx0_5:hx1_5] = (250, 225, 180)
        # 间隔 16px 暗谷后在底部上方放入低红暗光晕（R=60, G=118, B=150）
        f_glow[y_trig + 30 : vp.y_bot - 6, hx0_5:hx1_5] = (150, 118, 60)
        m_glow = vp._analyze_crop_detailed(f_glow[vp.y_top : vp.y_bot])[5]
        self.assertTrue(m_glow.head_ok, f"外侧轨上方真实音符应正常检出: {m_glow}")
        self.assertLess(
            m_glow.bar_bot_y,
            y_trig + 20.0,
            f"外侧轨暗光晕下簇应被剥离，不应拖低 bar_bot_y: {m_glow}",
        )

        # 3. 高亮绿/白核长条头落于残余低红青光柱（bot3_max_r<95, G-B<35）上方 -> 裁剪底部青光柱恢复准确 bar_bot_y
        f_hbeam = bg.copy()
        hx0_1, hx1_1 = vp.lane_cols_head[1]
        rx0_1, rx1_1 = vp.lane_cols_Ribbon[1]
        f_hbeam[vp.y_top : y_trig, rx0_1:rx1_1] = (120, 210, 60)
        f_hbeam[y_trig : y_trig + 6, hx0_1:hx1_1] = (235, 252, 165)
        f_hbeam[y_trig + 6 : vp.y_bot, hx0_1:hx1_1] = (140, 154, 38)
        m_hbeam = vp._analyze_crop_detailed(f_hbeam[vp.y_top : vp.y_bot])[1]
        self.assertTrue(m_hbeam.head_ok and m_hbeam.hold_rib_ok, f"青光柱上绿长条头应正常检出: {m_hbeam}")
        self.assertLess(
            m_hbeam.bar_bot_y,
            y_trig + 14.0,
            f"长条头下方残余青光柱应被裁剪，避免 cy 粘底偏早: {m_hbeam}",
        )

        # 4. Round 12：普通无尾滑长条「见新音符即抢占 + 零冷却无缝重触发」且不发 delay=0 截断旧条，
        # 由 _TouchWorker._prepare_kb_retrigger_locked 在新音符按下前 11ms 才抬起旧长条键
        vp_pre = VisionPlayer(
            geo,
            VisionPlayParams(lookahead_top=0.24, lookahead_bottom=0.045, lead_ms=22.0),
            TouchParams(),
            backend=_KbStub(),  # type: ignore[arg-type]
            note_speed=10.0,
            record_only=False,
        )
        evs_pre: list[dict[str, object]] = []
        vp_pre.trace_hook = lambda _s, _t, _m, e: evs_pre.extend(e)
        st_pre = VisionStats()
        kb_pre = _KbStub()
        worker_pre = _TouchWorker(kb_pre, TouchParams())  # type: ignore[arg-type]
        try:
            t_pre = 6.0
            vp_pre._step_crop(bg[vp_pre.y_top : vp_pre.y_bot], t_pre, st_pre, False, worker_pre)
            vp_pre._lanes[3].active = True
            vp_pre._lanes[3].holding = True
            vp_pre._lanes[3].cur_lane = 3
            vp_pre._lanes[3].finger = worker_pre.start_hold(3, 640, 620, 0.0)
            vp_pre._lanes[3].down_at = t_pre - 0.25
            vp_pre._lanes[3].hold_down_t = t_pre - 0.20
            vp_pre._lanes[3].release_at = t_pre + 0.10
            # 同轨落入全新白色/金色非长按单键（R=250, G=245, B=40）
            f_new = bg.copy()
            hx0_3, hx1_3 = vp_pre.lane_cols_head[3]
            y_trig_p = vp_pre.y_top + vp_pre._trig_idx()
            f_new[y_trig_p + 4 : y_trig_p + 20, hx0_3:hx1_3] = (40, 245, 250)
            t_pre += 0.008
            vp_pre._step_crop(f_new[vp_pre.y_top : vp_pre.y_bot], t_pre, st_pre, False, worker_pre)
            rel_evs = [e for e in evs_pre if e["kind"] == "hold_release" and e["lane"] == 3]
            tap_evs = [e for e in evs_pre if e["kind"] == "tap" and e["lane"] == 3]
            self.assertEqual(len(rel_evs), 1, f"抢占时应预约兜底 hold_release: {evs_pre}")
            self.assertGreater(
                float(rel_evs[0]["delay_s"]),  # type: ignore[arg-type]
                0.050,
                f"普通长条无尾判：抢占不得用 delay=0 提前截断旧条，须用充裕晚松手余量: {rel_evs}",
            )
            self.assertEqual(len(tap_evs), 1, f"抢占后同帧须零冷却无缝调度新音符 tap: {evs_pre}")
        finally:
            worker_pre.close()

        # 5. Round 12：普通长条延后松手（+60ms）不得拖慢带尾滑箭头（tail_flick）的独立尾滑时机，
        # 且 _prepare_kb_retrigger_locked 须在新键前 ~11ms 抬起旧键
        kb_gap = _KbStub()
        w_gap = _TouchWorker(kb_gap, TouchParams())  # type: ignore[arg-type]
        try:
            with w_gap._cv:
                from holodreams_auto.player import vision as _vmod
                base_now = _vmod.now()
                w_gap._held_fingers.add(2)
                w_gap._finger_token[2] = 99
                w_gap._finger_busy_until[2] = float("inf")
                eff = w_gap._prepare_kb_retrigger_locked(2, base_now + 0.050)
                self.assertAlmostEqual(eff, base_now + 0.050, places=3)
                ups = [item for item in w_gap._heap if item[2] == "up" and item[3] == 2]
                self.assertEqual(len(ups), 1)
                self.assertAlmostEqual(eff - ups[0][0], 0.011, places=3)
        finally:
            w_gap.close()

    def test_vision_player_round12b_speed_gold_hold_slide_and_dedup_fixes(self) -> None:
        """验证 Round 12b：60Hz 重复帧抗污染测速、金长条头防误判黄滑键与 kb_mode 滑键升级长按、is_far/130ms 乒乓门控、飞行中防提前解锁与跨帧宽键桥记忆。"""
        import numpy as np
        from holodreams_auto.config import GeometryParams, TouchParams, VisionPlayParams
        from holodreams_auto.geometry import Geometry
        from holodreams_auto.player.vision import VisionPlayer, VisionStats, _LaneAnalysis, _TouchWorker

        class _KbStub:
            is_keyboard_lanes = True

            def __init__(self) -> None:
                self.ops: list[tuple[str, int]] = []

            def down(self, f: int, x: int, y: int) -> None:
                self.ops.append(("down", f))

            def move(self, f: int, x: int, y: int) -> None:
                self.ops.append(("move", f))

            def up(self, f: int) -> None:
                self.ops.append(("up", f))

            def flush(self) -> None:
                pass

            def release_all(self) -> None:
                pass

        geo = Geometry(1280, 720, GeometryParams())
        vp = VisionPlayer(
            geo,
            VisionPlayParams(lookahead_top=0.24, lookahead_bottom=0.045, lead_ms=22.0),
            TouchParams(),
            backend=_KbStub(),  # type: ignore[arg-type]
            note_speed=10.0,
            record_only=True,
        )
        bg = np.full((720, 1280, 3), 24, dtype=np.uint8)
        crop_bg = bg[vp.y_top : vp.y_bot]
        vp._analyze_crop_detailed(crop_bg)

        # 1. 125 FPS 抓取 60 FPS 重复帧时，bar_bot_y 未动的新帧必须被忽略，不能把 28px/24ms=1.16 灌进 _est_v_px_ms
        init_v = vp._est_v_px_ms
        st_v = VisionStats()
        # 构造 3 轨齐下的合成指标流：60Hz 真实下移（每 16.7ms 下移 28px -> 1.68 px/ms），中间穿插 8ms 重复帧
        fake_seq: list[tuple[float, float]] = [
            (1.000, 560.0),
            (1.008, 560.0),  # 重复帧
            (1.0167, 588.0),  # 新鲜帧 (+28px / 16.7ms = 1.677)
            (1.0247, 588.0),  # 重复帧（旧逻辑在此按 28px/24.7ms=1.13 拖低流速！）
            (1.0334, 616.0),  # 新鲜帧 (+28px / 16.7ms = 1.677)
        ]
        orig_analyze = vp._analyze_crop_detailed
        try:
            for ts_f, bot_y in fake_seq:
                ms = [_LaneAnalysis() for _ in range(6)]
                for ln in (0, 1, 2):
                    ms[ln] = _LaneAnalysis(
                        head_ok=True,
                        head_score=200.0,
                        bot_unclipped=True,
                        bar_bot_y=bot_y,
                        bar_center_y=bot_y - 12.0,
                    )
                vp._analyze_crop_detailed = lambda _c, _m=ms: _m  # type: ignore[method-assign]
                vp._step_crop(crop_bg, ts_f, st_v, True, None)
        finally:
            vp._analyze_crop_detailed = orig_analyze  # type: ignore[method-assign]
        self.assertGreater(
            vp._est_v_px_ms,
            init_v * 0.96,
            f"125 FPS 重复帧与三押不得拖低 _est_v_px_ms: init={init_v:.4f}, got={vp._est_v_px_ms:.4f}",
        )

        # 2. kb_mode 下首帧误判为 flick 的金色长条，次帧出现连续丝带（hold_rib_ok, not tail_flick）必须成功原地升级为 holding
        kb2 = _KbStub()
        vp2 = VisionPlayer(
            geo,
            VisionPlayParams(lookahead_top=0.24, lookahead_bottom=0.045, lead_ms=22.0),
            TouchParams(),
            backend=kb2,  # type: ignore[arg-type]
            note_speed=10.0,
            record_only=False,
        )
        w2 = _TouchWorker(kb2, TouchParams())  # type: ignore[arg-type]
        st2 = VisionStats()
        try:
            vp2._step_crop(crop_bg, 2.0, st2, False, w2)
            # 帧 1：L0 首帧作为 flick 触发
            m_f1 = [_LaneAnalysis() for _ in range(6)]
            m_f1[0] = _LaneAnalysis(
                head_ok=True, head_score=230.0, is_flick=True, is_accent=True,
                bar_bot_y=585.0, bar_center_y=570.0, bot_unclipped=True,
            )
            vp2._analyze_crop_detailed = lambda _c, _m=m_f1: _m  # type: ignore[method-assign]
            vp2._step_crop(crop_bg, 2.010, st2, False, w2)
            self.assertTrue(vp2._lanes[0].is_flick and not vp2._lanes[0].holding)
            # 帧 2：8ms 后确认上方出现连续金长条丝带（非 tail_flick）-> 升级为 holding
            m_f2 = [_LaneAnalysis() for _ in range(6)]
            m_f2[0] = _LaneAnalysis(
                head_ok=True, head_score=220.0, hold_rib_ok=True, hold_tail_ok=True,
                is_accent=True, bar_bot_y=600.0, bar_center_y=585.0,
            )
            vp2._analyze_crop_detailed = lambda _c, _m=m_f2: _m  # type: ignore[method-assign]
            vp2._step_crop(crop_bg, 2.018, st2, False, w2)
            self.assertTrue(vp2._lanes[0].holding, "kb_mode 误判为 flick 的金色长条头次帧须升级为 holding")
            self.assertFalse(vp2._lanes[0].is_flick, "升级为 holding 后应清除 is_flick 标记")

            # 3. is_far 跨 2 轨斜滑在中间轨无丝带连贯或来源为光柱态时必须拦截
            vp2._lanes[3].active = True
            vp2._lanes[3].holding = True
            vp2._lanes[3].cur_lane = 3
            vp2._lanes[3].down_at = 1.90
            vp2._lanes[3].release_at = 2.15
            vp2._lanes[3].finger = 3
            m_far = [_LaneAnalysis() for _ in range(6)]
            m_far[3] = _LaneAnalysis(is_beam=False)
            m_far[4] = _LaneAnalysis()  # 中间轨完全为空
            m_far[5] = _LaneAnalysis(hold_rib_ok=True, hold_tail_ok=True)
            vp2._analyze_crop_detailed = lambda _c, _m=m_far: _m  # type: ignore[method-assign]
            vp2._step_crop(crop_bg, 2.030, st2, False, w2)
            self.assertEqual(vp2._lanes[3].cur_lane, 3, "中间轨无丝带连贯时严禁跨 2 轨 is_far 误跳")

            # 4. 音符飞行中（t < est_hit_at - 0.015）即使 1 帧无 head_ok 且 is_beam=False 也不得提前解锁双触
            y_enter = float(vp2.y_top + 24.0)
            m_tap = [_LaneAnalysis() for _ in range(6)]
            m_tap[1] = _LaneAnalysis(
                head_ok=True, head_score=195.0, bot_unclipped=True,
                bar_bot_y=y_enter + 18.0, bar_center_y=y_enter,
                bridge_left=True, solid_bridge_left=True,
            )
            vp2._analyze_crop_detailed = lambda _c, _m=m_tap: _m  # type: ignore[method-assign]
            vp2._step_crop(crop_bg, 3.000, st2, False, w2)
            self.assertTrue(vp2._lanes[1].note_latched)
            # 12ms 后 L0 补入宽键左半边（仅 bridge_right=True，依赖 L1 记忆的 last_solid_bridge_left 去重）
            evs_dedup: list[dict[str, object]] = []
            vp2.trace_hook = lambda _s, _t, _m, e: evs_dedup.extend(e)
            m_stagger = [_LaneAnalysis() for _ in range(6)]
            m_stagger[0] = _LaneAnalysis(
                head_ok=True, head_score=190.0, bot_unclipped=True,
                bar_bot_y=y_enter + 32.0, bar_center_y=y_enter + 14.0, bridge_right=True,
            )
            m_stagger[1] = _LaneAnalysis(
                head_ok=True, head_score=170.0, bot_unclipped=True,
                bar_bot_y=y_enter + 32.0, bar_center_y=y_enter + 14.0, bridge_left=True,
            )
            vp2._analyze_crop_detailed = lambda _c, _m=m_stagger: _m  # type: ignore[method-assign]
            vp2._step_crop(crop_bg, 3.012, st2, False, w2)
            self.assertEqual(
                [e for e in evs_dedup if e["kind"] == "tap" and e["lane"] == 0],
                [],
                f"跨 1 帧补入的宽键左半边应复用邻轨 last_solid_bridge_left 去重防双触发: {evs_dedup}",
            )
            # 28ms 后（仍早于 est_hit_at - 15ms）L1 瞬态黑帧（head_ok=False, is_beam=False）不得提前解锁
            m_flicker = [_LaneAnalysis() for _ in range(6)]
            vp2._analyze_crop_detailed = lambda _c, _m=m_flicker: _m  # type: ignore[method-assign]
            vp2._step_crop(crop_bg, 3.028, st2, False, w2)
            self.assertTrue(vp2._lanes[1].note_latched, "音符飞行中瞬态丢检不得在 est_hit_at-15ms 前提前解锁")
        finally:
            w2.close()

    def test_vision_player_gold_sustain_l2_l3_occlusion_and_washout(self) -> None:
        """验证金色长条续按盲区修复：L2/L3 顶部被 PERFECT/GREAT 判定字遮挡、或半透明金条叠高光泛白时，
        起手阶段 hold_rib_ok 仍严格防误触，而已持按阶段（st.holding==True）由 gold_sustain_ok 稳定续按不断条。"""
        import numpy as np
        from holodreams_auto.config import GeometryParams, TouchParams, VisionPlayParams
        from holodreams_auto.geometry import Geometry
        from holodreams_auto.player.vision import VisionPlayer, VisionStats, _TouchWorker

        class _KbStub:
            is_keyboard_lanes = True

            def down(self, f: int, x: int, y: int) -> None:
                pass

            def move(self, f: int, x: int, y: int) -> None:
                pass

            def up(self, f: int) -> None:
                pass

            def flush(self) -> None:
                pass

            def release_all(self) -> None:
                pass

        geo = Geometry(1280, 720, GeometryParams())
        vp = VisionPlayer(
            geo,
            VisionPlayParams(lookahead_top=0.24, lookahead_bottom=0.045, lead_ms=22.0),
            TouchParams(),
            backend=_KbStub(),  # type: ignore[arg-type]
            note_speed=10.0,
            record_only=False,
        )
        bg = np.full((720, 1280, 3), 24, dtype=np.uint8)
        vp._analyze_crop_detailed(bg[vp.y_top : vp.y_bot])

        # 1. L2 顶部被白色「PERFECT」判定字遮挡（上半段无金像素），仅判定字下方保留高覆盖金带（BGR=(90,210,220)）
        f_occ = bg.copy()
        rx0_2, rx1_2 = vp.lane_cols_Ribbon[2]
        y_mid_abs = vp.y_top + vp._mid_idx
        txt_split = vp.y_top + (vp._mid_idx // 2)
        f_occ[vp.y_top : txt_split, rx0_2:rx1_2] = (235, 235, 235)  # 模拟顶部白色判定字遮挡
        f_occ[txt_split:y_mid_abs, rx0_2:rx1_2] = (90, 210, 220)  # 判定字下方真实金带
        m_occ = vp._analyze_crop_detailed(f_occ[vp.y_top : vp.y_bot])[2]
        self.assertFalse(m_occ.hold_rib_ok, f"起手阶段不应放宽顶部被遮挡的 gold_rib_ok: {m_occ}")
        self.assertTrue(m_occ.gold_sustain_ok, f"L2 判定字遮挡下方高覆盖金带应置位 gold_sustain_ok: {m_occ}")

        # 2. 半透明金条叠高光泛白（BGR=(198,224,230): r-b=32, g-b=26，略低于起手 38/32 阈值但仍具金暖色差）
        f_wash = bg.copy()
        rx0_1, rx1_1 = vp.lane_cols_Ribbon[1]
        f_wash[vp.y_top : y_mid_abs, rx0_1:rx1_1] = (198, 224, 230)
        m_wash = vp._analyze_crop_detailed(f_wash[vp.y_top : vp.y_bot])[1]
        self.assertFalse(m_wash.hold_rib_ok, f"泛白半透明金带起手阶段不得误触 gold_rib_ok: {m_wash}")
        self.assertTrue(m_wash.gold_sustain_ok, f"已持按泛白半透明金带应置位 gold_sustain_ok: {m_wash}")

        # 3. 纯白光/青蓝击打光柱绝不误触发 gold_sustain_ok
        f_white = bg.copy()
        f_white[vp.y_top : y_mid_abs, rx0_2:rx1_2] = (235, 235, 235)
        f_white[vp.y_top : y_mid_abs, rx0_1:rx1_1] = (230, 210, 120)
        ms_w = vp._analyze_crop_detailed(f_white[vp.y_top : vp.y_bot])
        self.assertFalse(ms_w[2].gold_sustain_ok, f"纯白像素不得误置 gold_sustain_ok: {ms_w[2]}")
        self.assertFalse(ms_w[1].gold_sustain_ok, f"青蓝光柱不得误置 gold_sustain_ok: {ms_w[1]}")

        # 4. 已持按状态（st.holding==True）在 L2 连续 5 帧被判定字遮挡时须稳定续按不断条
        w = _TouchWorker(_KbStub(), TouchParams())  # type: ignore[arg-type]
        st_v = VisionStats()
        try:
            vp._step_crop(bg[vp.y_top : vp.y_bot], 1.0, st_v, False, w)
            vp._lanes[2].active = True
            vp._lanes[2].holding = True
            vp._lanes[2].cur_lane = 2
            vp._lanes[2].down_at = 0.80
            vp._lanes[2].hold_down_t = 0.85
            vp._lanes[2].release_at = 1.05
            vp._lanes[2].finger = w.start_hold(2, 540, 620, 0.0)
            for k in range(1, 6):
                vp._step_crop(f_occ[vp.y_top : vp.y_bot], 1.0 + k * 0.016, st_v, False, w)
                self.assertTrue(
                    vp._lanes[2].holding,
                    f"L2 已持按金色长条在第 {k} 帧判定字遮挡期间不得中途断条",
                )
        finally:
            w.close()

    def test_pc_rhythm_lab_metrics_worker_sim_suite_diff_and_anomalies(self) -> None:
        import importlib.util
        import json
        import tempfile
        from pathlib import Path
        import cv2
        from holodreams_auto.config import Config, TouchParams

        lab_path = Path(__file__).resolve().parent.parent / "tools" / "pc_rhythm_lab.py"
        spec = importlib.util.spec_from_file_location("pc_rhythm_lab_testmod", lab_path)
        assert spec is not None and spec.loader is not None
        lab = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lab)

        # 1. _analyze_replay_trace: 7 类事件归一化、bar_row==0 截断率、reschedule 分位数、同轨<60ms冲突、极短长条<55ms、测速分位数
        trace_records = [
            {"frame_idx": 1, "t": 1.000, "lane": 0, "kind": "tap", "delay_s": 0.040, "bar_row": 0, "v_px_ms": 1.50},
            {"frame_idx": 2, "t": 1.016, "lane": 0, "kind": "reschedule", "delta_ms": 15.0, "delay_s": 0.039},
            # 同轨 45ms 后再次触发 -> 同轨 <60ms 冲突
            {"frame_idx": 4, "t": 1.045, "lane": 0, "kind": "tap", "delay_s": 0.040, "bar_row": 6, "v_px_ms": 1.60},
            # 另一轨不受同轨冲突影响
            {"frame_idx": 5, "t": 1.060, "lane": 1, "kind": "flick", "delay_s": 0.030, "bar_row": 0, "v_px_ms": 1.70},
            # 正常长条 + 斜滑 + 尾滑（raw=120ms, sched=120ms -> 不算极短）
            {"frame_idx": 10, "t": 2.000, "lane": 2, "kind": "hold_start", "delay_s": 0.040, "bar_row": 0, "v_px_ms": 1.65},
            {"frame_idx": 13, "t": 2.060, "lane": 3, "from_lane": 2, "kind": "slide_move", "delay_s": 0.040},
            {"frame_idx": 16, "t": 2.120, "lane": 3, "kind": "hold_flick_end", "delay_s": 0.040},
            # 极短长条（raw=30ms < 55ms, sched=45ms < 55ms）
            {"frame_idx": 20, "t": 3.000, "lane": 4, "kind": "hold_start", "delay_s": 0.040, "bar_row": 4, "v_px_ms": 1.55},
            {"frame_idx": 22, "t": 3.030, "lane": 4, "kind": "hold_release", "delay_s": 0.055},
            # 另一条改期（|delta_ms| = 6ms < 12ms）
            {"frame_idx": 25, "t": 4.000, "lane": 5, "kind": "tap", "delay_s": 0.040, "bar_row": 0, "v_px_ms": 1.80},
            {"frame_idx": 26, "t": 4.016, "lane": 5, "kind": "reschedule", "delta_ms": -6.0, "delay_s": 0.018},
        ]
        v_samples = [1.50, 1.60, 1.70, 1.65, 1.55, 1.80]
        diag = lab._analyze_replay_trace(
            trace_records,
            v_samples,
            init_v_px_ms=1.55,
            final_v_px_ms=1.72,
        )
        ec = diag["event_counts"]
        self.assertEqual(
            ec,
            {
                "tap": 3,
                "flick": 1,
                "hold_start": 2,
                "slide_move": 1,
                "hold_end": 1,
                "hold_flick": 1,
                "reschedule": 2,
            },
        )
        self.assertEqual(diag["total_triggers"], 6)
        self.assertEqual(diag["bar_row0"]["count"], 4)
        self.assertAlmostEqual(diag["bar_row0"]["rate"], 4 / 6, places=5)
        self.assertEqual(diag["reschedule"]["count"], 2)
        self.assertEqual(diag["reschedule"]["large_ge12ms_count"], 1)
        self.assertEqual(diag["reschedule"]["delta_ms"]["min"], -6.0)
        self.assertEqual(diag["reschedule"]["delta_ms"]["max"], 15.0)
        self.assertEqual(diag["reschedule"]["delta_ms"]["abs_max"], 15.0)
        self.assertEqual(diag["conflicts"]["same_lane_lt60ms"], 1)
        self.assertEqual(diag["short_holds"]["lt55ms_count"], 1)
        self.assertEqual(diag["short_holds"]["raw_lt55ms_count"], 1)
        self.assertEqual(diag["short_holds"]["total_releases"], 2)
        self.assertEqual(diag["velocity_px_ms"]["min"], 1.5)
        self.assertEqual(diag["velocity_px_ms"]["max"], 1.8)
        self.assertAlmostEqual(diag["velocity_px_ms"]["p50"], 1.625, places=4)
        # 验证 reschedule 更新了 trigger_timeline 的最终 sched_t（1.016 + 0.039 = 1.055）
        self.assertAlmostEqual(diag["trigger_timeline"][0]["sched_t"], 1.055, places=4)

        # 2. _OfflineTouchWorkerSim: 强拉早抬 >3ms 与交棒冲刷统计
        kb = lab._ReplayKbBackend()
        sim = lab._OfflineTouchWorkerSim(kb, TouchParams(tap_hold_ms=28), clock_base=1000.0)
        sim.advance_to(1001.000)
        # L0 预约长按并延后释放（up 在 1001.080），随即同轨在 1001.050 再次 tap -> up 被强拉至 1001.042（提前 38ms > 3ms）
        f0 = sim.start_hold(0, 100, 500, 1001.010)
        sim.release_hold(f0, 1001.080)
        sim.advance_to(1001.020)
        sim.schedule_tap(0, 100, 500, 1001.050, 0.024)
        self.assertEqual(sim.forced_early_up_gt3ms, 1)
        self.assertGreater(sim.summary()["forced_early_up_max_ms"], 30.0)

        # L2 斜滑到 L3（L2 延迟 45ms 抬起在 1002.055），短尾滑在 1002.035 就松手 -> 触发交棒冲刷
        sim.advance_to(1002.000)
        f2 = sim.start_hold(2, 300, 500, 1002.005)
        f3 = sim.move_hold(f2, 400, 500, 1002.010, target_lane=3)
        sim.release_hold(f3, 1002.035)
        self.assertEqual(sim.handover_flush_count, 1)

        # reschedule_pending_down: 未到期改期成功；到期后改期拒绝
        sim.advance_to(1003.000)
        f4 = sim.schedule_tap(4, 500, 500, 1003.040, 0.024)
        self.assertTrue(sim.reschedule_pending_down(f4, 1003.052, 0.024))
        sim.advance_to(1003.060)
        self.assertFalse(sim.reschedule_pending_down(f4, 1003.070, 0.024))
        self.assertEqual(sim.reschedule_applied, 1)
        self.assertEqual(sim.reschedule_rejected, 1)
        sim.drain_all()
        self.assertEqual(sim.executed_downs, sim.executed_ups)

        # 3. match_trigger_timelines & compare_case_to_baseline & render_suite_markdown
        base_tl = [
            {"lane": 0, "kind": "tap", "t": 1.000, "sched_t": 1.040},
            {"lane": 0, "kind": "tap", "t": 2.000, "sched_t": 2.040},
            {"lane": 2, "kind": "hold_start", "t": 3.000, "sched_t": 3.040},
        ]
        cur_tl = [
            {"lane": 0, "kind": "tap", "t": 1.000, "sched_t": 1.042},   # +2ms (<=10ms)
            {"lane": 0, "kind": "tap", "t": 1.500, "sched_t": 1.540},   # 新增幽灵键（不应错位后续匹配）
            {"lane": 0, "kind": "tap", "t": 2.000, "sched_t": 2.055},   # +15ms (>10ms)
            {"lane": 2, "kind": "hold_start", "t": 3.000, "sched_t": 3.025},  # -15ms (>10ms)
        ]
        tm = lab.match_trigger_timelines(cur_tl, base_tl, shift_threshold_ms=10.0)
        self.assertEqual(tm["matched"], 3)
        self.assertEqual(tm["added"], 1)
        self.assertEqual(tm["removed"], 0)
        self.assertEqual(tm["shifted_gt_threshold"], 2)
        self.assertAlmostEqual(tm["max_abs_shift_ms"], 15.0, places=2)

        def _fake_case(name: str, trigs: int, conf: int, sh: int, br_pct: float, rs: int, eu: int, ho: int, tl: list) -> dict:
            return {
                "schema_version": 1,
                "name": name,
                "meta_path": f"debug/{name}.npz",
                "params": {"speed": 10.0, "offset_ms": 0.0, "lead_ms": 22.0, "width": 1280, "height": 720, "native_speed": 10.0, "diff_threshold": 22.0},
                "recording": {"frames": 100, "duration_s": 2.0, "fps": 60.0, "recorded_events": trigs},
                "event_counts": {"tap": trigs, "flick": 0, "hold_start": 0, "slide_move": 0, "hold_end": 0, "hold_flick": 0, "reschedule": rs},
                "total_triggers": trigs,
                "bar_row0": {"count": int(round(trigs * br_pct / 100.0)), "total_triggers": trigs, "rate": br_pct / 100.0, "rate_pct": br_pct},
                "reschedule": {"count": rs, "large_ge12ms_count": 0, "delta_ms": lab._quantiles_dict([5.0] if rs else [], include_abs=True)},
                "conflicts": {"same_lane_lt60ms": conf, "fast_retaps_lt115ms": conf, "details": []},
                "short_holds": {"lt55ms_count": sh, "raw_lt55ms_count": sh, "sched_lt55ms_count": 0, "total_releases": 5, "details": []},
                "velocity_px_ms": {"init": 1.5, "final": 1.5, "count": 1, "min": 1.5, "p50": 1.5, "max": 1.5},
                "worker_sim": {"forced_early_up_gt3ms": eu, "forced_early_up_max_ms": 0.0, "handover_flush_count": ho},
                "trigger_timeline": tl,
            }

        base_case = _fake_case("song_a", 3, 2, 1, 90.0, 4, 2, 1, base_tl)
        cur_case = _fake_case("song_a", 4, 1, 0, 80.0, 6, 1, 2, cur_tl)
        diff = lab.compare_case_to_baseline(cur_case, base_case, shift_threshold_ms=10.0)
        self.assertEqual(diff["triggers_delta"], +1)
        self.assertEqual(diff["conflicts_delta"], -1)
        self.assertEqual(diff["short_holds_delta"], -1)
        self.assertAlmostEqual(diff["bar_row0_rate_pp_delta"], -10.0, places=2)
        self.assertEqual(diff["reschedule_delta"], +2)
        self.assertEqual(diff["worker_early_up_delta"], -1)
        self.assertEqual(diff["worker_handover_delta"], +1)
        self.assertEqual(diff["timing"]["shifted_gt_threshold"], 2)

        suite_no_base = {"cases": [cur_case], "baseline_path": "", "baseline_diff": {}, "shift_threshold_ms": 10.0}
        md_plain = lab.render_suite_markdown(suite_no_base)
        self.assertIn("`song_a`", md_plain)
        self.assertIn("bar_row==0", md_plain)

        suite_with_base = {
            "cases": [cur_case],
            "baseline_path": "base.json",
            "baseline_diff": {"song_a": diff},
            "shift_threshold_ms": 10.0,
        }
        md_diff = lab.render_suite_markdown(suite_with_base)
        self.assertIn("(+1)", md_diff)
        self.assertIn("(-1)", md_diff)
        self.assertIn("-10.00pp", md_diff)
        self.assertIn("**2** (+1/-0, max=15.0ms)", md_diff)

        # 4. 端到端临时 .npz/.avi + load_baseline_map（单文件/目录）+ dump_anomaly_collages
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            avi_p = tdir / "mini_song.avi"
            npz_p = tdir / "mini_song.npz"
            sh, sw = 48, 360
            writer = cv2.VideoWriter(str(avi_p), cv2.VideoWriter_fourcc(*"MJPG"), 60.0, (sw, sh))
            for i in range(12):
                fr = np.full((sh, sw, 3), 30 + i * 5, dtype=np.uint8)
                writer.write(fr)
            writer.release()

            ts = np.arange(12, dtype=np.float64) * (1.0 / 60.0)
            meta = {
                "width": 1280,
                "height": 720,
                "note_speed": 10.0,
                "offset_ms": 0.0,
                "lead_ms": 22.0,
                "video": str(avi_p),
            }
            np.savez_compressed(
                npz_p,
                timestamps=ts,
                metrics=np.zeros((12, 6, 5), dtype=np.float32),
                events_json=np.array("[]"),
                meta_json=np.array(json.dumps(meta)),
            )

            # 导出异常拼图测试
            anom_dir = tdir / "anoms"
            dumped = lab.dump_anomaly_collages(
                avi_p,
                ts,
                "mini_song",
                [
                    {
                        "type": "conflict_60ms",
                        "lane": 2,
                        "frame_idx": 5,
                        "t": float(ts[5]),
                        "detail": "tap->tap sched_gap=25.0ms",
                    },
                    {
                        "type": "large_reschedule",
                        "lane": 4,
                        "frame_idx": 8,
                        "t": float(ts[8]),
                        "detail": "reschedule delta=+18.0ms",
                    },
                ],
                {5: ["L2:tap"], 8: ["L4:reschedule(+18.0ms)"]},
                out_dir=anom_dir,
                head_bounds_sub=[(i * 60, (i + 1) * 60 - 2) for i in range(6)],
                trig_row_sub=32,
                max_anomalies=10,
            )
            self.assertEqual(len(dumped), 2)
            for fn in dumped:
                img_path = anom_dir / fn
                self.assertTrue(img_path.exists())
                img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertIsNotNone(img)
                self.assertGreater(img.shape[0], 200)
            idx_json = json.loads((anom_dir / "anomalies_index.json").read_text(encoding="utf-8"))
            self.assertEqual(idx_json["dumped_count"], 2)

            # load_baseline_map 兼容单份 suite JSON 与目录
            base_dir = tdir / "base_dir"
            base_dir.mkdir()
            lab._save_json_atomic(base_dir / "song_a.json", base_case)
            loaded_dir = lab.load_baseline_map(base_dir)
            self.assertIn("song_a", loaded_dir)

            suite_json = tdir / "suite_base.json"
            lab._save_json_atomic(suite_json, {"schema_version": 1, "cases": [base_case]})
            loaded_file = lab.load_baseline_map(suite_json)
            self.assertIn("song_a", loaded_file)

            # run_offline_replay + run_suite 端到端冒烟（空画面无报错，schema 完整）
            cfg = Config()
            rep = lab.run_offline_replay(cfg, npz_p)
            self.assertEqual(rep["name"], "mini_song")
            self.assertEqual(rep["replay_frames"], 12)
            for k in lab.CANONICAL_EVENT_KINDS:
                self.assertIn(k, rep["event_counts"])
            self.assertIn("worker_sim", rep)
            suite_out = lab.run_suite(cfg, [npz_p], baseline_path=suite_json)
            self.assertEqual(suite_out["case_count"], 1)


if __name__ == "__main__":
    unittest.main()
