# HANDOFF

## 1. 当前已测通状态（2026-12-26）
- **看谱打歌全链路与编译器（`player/chart.py` / `chart_sync.py` / `chart_player.py` / `session.py` / `runner.py` / `commands.py` / `gui_web.py` / `gui.py` / `agent`）**：
  - 公开 `.sus` 谱面离线缓存（`chart-sync` 全库预下载至 `data/charts/`）、高置信度 OCR 曲名匹配（含单字日文/音符噪点前缀/防 `m9999` 撞名）与缺谱 10 分钟节流刷索引；无谱/异常 100% 无缝回退 `VisionPlayer`。
  - PC 6 键编译器通过全库 1,028 谱终态不变量门禁（`tools/chart_play_lab.py audit-all --strict`：`A 断档=0 / B1 尾滑腰斩=0 / B2=1(m0350 物理5层4键叠条) / C 丢键偏移=0 / D=0/0/0 / merged_real_notes=0 / sw_0_22_adj=0`），已落地大 X 共击豁免、回旋镖同键续按与短末端贴边零换轨。
  - 五曲标杆实机 **100% ALL PERFECT**（`offset=0.0ms, speed=10.0, 0 LB, AUTO OFF`）：`KaienSpectacle HARD 22 (717)`、`BIBBIDIBA EX 25 (806)`、`Stellar Stellar EX 25 (1119)`、`六兆年 EX 30 (1520)`、`KINGWORLD EX 30 (2022)`；`We are GAMERS!!!! EX` 实机稳锁；高刷 DXGI 重复帧与多人无血条守卫已加固。
  - **独立打歌 & 偏移/拟人化**：`play` 子命令与 Web/Tk 独立入口（`--loop` / `--auto-detect` / `--no-life-guard`）；`chart_offset_ms` 方案级共享且与视觉隔离（默认 `note_speed=10.0`）；看谱拟人化（`apply_humanize_to_plan()` 纯函数保 AP/FC）已改为 **`solo/grade/party/score/aps/standalone` 6 功能独立存储与 CLI 透传**（看谱关闭显式传 `--humanize-count 0` 隔离 `config.yaml` 残留，非看谱不传；`run`/`ap-s`/`play` 全支持）。
- **多人共同演出（`multi_grade` / `multi_party`）**：支持看谱/视觉/AUTO；`MULTI_TOP`「包括AUTO」与 `MULTI_DIFFICULTY` 页内 AUTO 在 `auto_live=False` 时主动关闭；组排默认开启 Pickup；`read_result()` 遇首屏 `MULTISCORE` 先采兜底分/奖励再点「下一步」读完整 `P/Gr/Go/B/M`。
- **PC 纯视觉与面板优化器**：`VisionPlayer`（Round 12b + DXGI 120+ FPS）与 `board_optimizer.py`（内环 `r∈[22,34]` 分类、27/27 连结卡、0 钻石拦截）稳定封板；`tests/test_chart_player.py`（60/60）与核心回归测试全绿。

## 2. 刚改完待实机验证
- **拟人化 6 功能独立隔离**：在 GUI 队列混跑「目标刷分（拟人化开）→ 补 AP/S（拟人化关）」，实机确认互不串扰且不被旧 `config.yaml` 污染。
- **编译器最新防抢判加固曲目（`speed=10.0 / offset=0.0ms / 0 LB / AUTO OFF`）**：实打 `Bloom Again [EX 27]`、`yumeiro wonder [EX 29]`、`VOICE [EX 26]`、`Heart＆Peace [EX 26]`、`Grave of Halo [EX 29]`、`Countach [EX 26]`，并抽测回归《六兆年》与连续 2~3 局 `KINGWORLD`。
- **多人野排与结算**：实机复核 `auto_live=False` 自动取消「包括AUTO」以及首屏 `MULTISCORE` 点「下一步」读取 `P/Gr/Go/B/M` 与活动奖励。
- **其余历史改动复测**：面板降噪 4 项修复完整 `board-apply`、扭蛋明猩三机位与日常多轮领取。

## 3. 关键踩坑记录
- **并行窗口提交红线**：工作区当前含另一窗口未提交改动（`board_optimizer.py`、`gui_web.py`、`ui_assets/*`、`minigames.py`、`daily.py`、`navigator.py`、`screens.py`、`pc_win32.py`、`tests/test_holodreams.py` 及 `promo/` 等），务必按文件名精准 `git add`，严禁 `git add -A` 或提交 `data/`/`debug/`。
- **编译器约束**：Step 3 拆段续延必须入 `heapq` 最小堆维持 `t_on` 严格单调（防同毫秒叠条 `DOUBLE_DOWN`）；`pre_steal_pen` 必须保持 `0..215ms ek > nk10 > nk12 > 215..235ms 外沿` 梯度，且 `tail_pen` 仅在旧键覆盖至 `s.end` 时触发（防 `KINGWORLD S94` 权重倒挂）。
- **同步与实机约束**：`VisualSync` 已命中 `>=2` 簇后禁止用开局簇抢占 `t0`，`#NMS` 非恒速区±1.2s 冻结 PLL；双屏实打点完「决定」需 `bring_to_front` 保活前台；共同演出暗灰暂停键 `mean≈128` 不可上调亮度下限。

## 4. 下一步待办
1. 执行第 2 节实机验收清单（拟人化 6 模式独立隔离 + 新加固高难曲冲 AP + 多人取消 AUTO/结算读判）。
2. 完成 `holodori.best` 剩余成员面板同步；为 `scan_member_board` 上红臂补 `(0,-4)` 视点并排查 `Usada Pekora` 余点 `104→1047` OCR 粘连。
