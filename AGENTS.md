# AGENTS.md — HoloDreams-Auto 开发与交接铁律

## 1. 项目与运行环境
- **项目**：`HoloDreams-Auto`（《hololive Dreams》自动日常、实时视觉打歌、小游戏与成员面板优化工具）。
- **环境**：Python >= 3.11（当前本机为 Windows + Python 3.13），支持 MuMu 模拟器 12/15（IPC）、Steam PC 桌面版（Win32）与通用 ADB。
- **测试工具**：本机使用标准库 `python -m unittest` 运行测试（**未安装 `pytest`**）。

## 2. 阅读与改动规范（必守）
- **严禁整文件盲读**：以下文件均已超数千行，修改前必须先用关键字搜索定位行号，再按 `StartLine`/`EndLine` 分段精读：
  - `holodreams_auto/board_optimizer.py`（~5200+ 行）
  - `holodreams_auto/gui.py`（~6160 行）、`holodreams_auto/gui_web.py`（~2340 行）、`holodreams_auto/ui_assets/app.js`（~1860+ 行）
  - `holodreams_auto/player/chart.py`（~3000 行）
  - `holodreams_auto/nav/navigator.py`（~2750 行）
  - `holodreams_auto/nav/daily.py`（~1600+ 行）
  - `holodreams_auto/minigames.py`（~1600+ 行）
  - `tests/test_chart_player.py`（~4230 行）、`tests/test_holodreams.py`（~12300 行）
- **依赖同步**：新增或调整依赖时，必须同步维护 `requirements.txt` 与 `pyproject.toml`（含 GUI 依赖 `customtkinter`、`Pillow`）。

## 3. 核心模块地图
- **配置与入口**：`config.py`（数据模型、别名双向同步、原子保存）、`profiles.py`（多配置方案隔离与路径校验）、`cli.py`（CLI 与 `--stdin-payload`/`--stdin-stop` 入口）、`commands.py`（子命令注册与参数校验）、`runner.py`（刷歌/清体力/补 AP-S 编排与 AutoTune 持久化）、`records.py`（JSONL 记录与状态持久化）、`notify.py`（ntfy/Server酱/Bark/Webhook 推送）、`hotkey.py`（Win32 全局热键监听，区分 Windows `0x0008` NumLock 与 `0x20000` Alt）。
- **界面与小工具**：`gui.py`（CustomTkinter 桌面工作台）、`gui_web.py` + `ui_assets/`（pywebview 桌面工作台）、`geometry.py`（16:9 音游轨道透视几何）、`board_optimizer.py`（成员面板解析、最短路径压缩、双指/Ctrl+滚轮定位、连结卡装备与全盘视觉校对）、`minigames.py`（猜高低/自动钓鱼/电玩城扭蛋明猩）、`tools/chart_play_lab.py`（看谱离线仿真与全库 `audit-all --strict` 门禁）。
- **Agent 与底层后端**：
  - `agent/`：`server.py`（MaaFramework CustomAction 转发）、`params.py`（UI 参数映射）。
  - `device/`：`mumu_ipc.py`（MuMu DLL 截图/触控封装）、`mumu.py`、`pc_win32.py`（Win32/DXGI 截图、`SendInput` 键鼠、滚轮与权限/进程校验）、`adb.py`、`minitouch.py`。
  - `nav/`：`screens.py`（页面识别）、`navigator.py`（选曲/编队/共同演出与领队重切）、`daily.py`（日常清理与退房保护）、`ocr.py`、`lang.py`。
  - `player/`：`vision.py`（实时视觉音符检测）、`chart.py`（`.sus` 解析/索引/6 键最小换键 DP 编译/安全拟人化）、`chart_sync.py`（视觉首拍预锁 + PLL + 失锁自愈）、`chart_player.py`（看谱调度）、`guard.py`（暂停键/血条守卫）、`session.py`。

## 4. 绝对安全红线（严禁回退）
1. **0 钻石红线**：体力恢复（只进「用道具」分页）、电玩城扭蛋明猩、面板重置/解锁/连结卡均必须在操作与确认弹窗前**置顶拦截**红/蓝钻石关键词，严禁触碰消费钻石按钮。
2. **路径与原子写安全**：
   - `profiles.py`：非 `default` 的 `profile_id` 必须匹配 `^p_[0-9A-Za-z_]+$`，读写与 `shutil.rmtree` 前须校验 `resolve().is_relative_to()`。
   - `config.yaml`、`profiles.json`、`state.json`、`gui_state.json`、面板 JSON 与校对报告均须先写临时文件再 `os.replace()` 原子替换。
3. **设备与进程安全**：
   - `adb.py`：严校 `cfg.package` 合法性并对 `adb shell` 动态参数用 `shlex.quote`；`adb connect` 须同时检查 stdout/stderr 的失败文案（不能只看退出码）。
   - `pc_win32.py`：`steam_app_id` 仅允许纯数字 `^\d+$`；`restart_pc_app` 强杀进程前须校验 `UnityWndClass` 或游戏进程映像名；GDI 句柄判空并在 `finally` 安全释放。
   - `mumu_ipc.py`：DLL 加载持 `_global_lock` 并关闭 `NUL` 句柄；`connect()` 异常须回滚 `_refs` 引用计数；校验分辨率 `> 0`。
4. **网络与凭据安全**：
   - `notify.py`：限制仅 `http://`/`https://`；异常日志须脱敏 URL、密钥与 Basic Auth（用 `parsed.hostname` 替换 `parsed.netloc`）；ntfy 中文标题用 RFC 2047 编码；Bark 路径用 `quote(..., safe="")`。
   - `agent/server.py` + `cli.py`：通过 `--stdin-payload` 首行传递敏感参数（`cli.py` 对真实 fd 用逐字节 `os.read` 读取，避免 `BufferedReader` 预读吞掉 `stop\n`），监听超时后逐级 `terminate()`/`kill()`。
   - `board_optimizer.py` / `player/chart.py`：联网下载仅允许官方 HTTPS 白名单（`cdn.holodori.dev` / `api.holodori.best`），须 `allow_redirects=False`、限制响应体积（缩略图 `<= 5MB`，`.sus` `<= 2MB`）、校验路径不穿越，并用 `imdecode`/`imencode` + 原子写兼容 Windows 中文路径。
5. **零入侵外部辅助红线**：严禁读游戏内存、严禁注入/Hook 游戏进程或修改游戏文件；看谱打歌仅使用公开谱面 + 纯外部视觉同步 + 正常 `SendInput`/触控，严禁破坏纯视觉 `VisionPlayer` 主链路（无谱/低置信度/异常必无缝回退纯视觉）。

## 5. 关键底层约定与已知边界
- **坐标系与比例**：导航/OCR/面板统一基于 `1280×720` 设计坐标；自动打歌原生适配所有 `16:9` 分辨率及 PC 端带纯黑信箱边的非 `16:9` 屏幕（`detect_game_viewport()`），**模拟器非 `16:9` 与 PC 无黑边铺满屏幕尚未自动适配**。
- **Steam PC `Win32Touch`**：`finger 0..5` 映射为音游轨道键盘键（`S,D,F,J,K,L`），按下前须确认游戏窗口在前台（节流重试置前，失焦跳过 `SendInput` 防误输入其它窗口）；UI 点击/拖拽**必须使用 `finger 9`**；长列表滚动优先 `wheel()`，面板缩放使用 `ctrl_wheel()`（非真多指后端严禁发送 `down(0/1)` 双指捏合）；所有按下与组合键必须 `try...finally` 释放防卡键。
- **实时视觉打歌**：`VisionPlayer` 须保留帧间 `static_head/static_frames` 守卫（防 `No Life`/结算页等静止亮 UI 每 83ms 狂点）与中缝静态判定字过滤；`guard.pause_score` 亮度下限须兼容共同演出暗灰暂停键（`mean≈128`），不可粗暴上调；`_TouchWorker` 保留 `45ms` 斜滑换轨重叠的同时，须经 `_flush_kb_handover_before_locked()` 在短尾滑/连换轨前提前释放原轨，确保 `down(new) < up(old) < up(new)`。
- **看谱打歌（`chart.py` / `chart_sync.py` / `chart_player.py`）**：
  - 改动 `chart.py` 必过全库 `tools/chart_play_lab.py audit-all --strict` 门禁（`A 断档=0 / B1 尾滑腰斩=0 / C 丢键偏移=0 / D 冲突与短按(<10ms)/短间隔(<9ms)=0 / merged_real_notes=0 / sw_0_22_adj=0`）；Step 3 须用最小堆保 `t_on` 单调，严禁合并独立真音符或腰斩 `is_flick_end`；`ch1 v==3` 忽略几何中继保物量不扭曲插值；`pre_steal_pen` 严守 `0..215ms ek > nk10 > nk12 > 215..235ms 外沿` 梯度且 `tail_pen` 仅在旧键覆盖至 `s.end` 时触发。
  - `VisualSync` 预锁超时底线 `max(second_t+0.25, first_t+0.65)`，长条滑行不计冲突、已命中 `>=2` 簇后禁开局簇抢占 `t0`、`#NMS` 非 `1.0×`±1.2s 冻结 PLL、重复帧不污染轨迹；多人模式默认禁用 `No Life` 守卫。
  - `play.chart_offset_ms` 为方案级全局共享且与视觉 `offset_ms`/`AutoTune` 严格隔离；看谱拟人化 `apply_humanize_to_plan()` 为纯函数且仅偏孤立安全单键（不扰对拍），GUI 6 功能（`solo/grade/party/score/aps/standalone`）在 `gui_state.json` 各自独立保存，看谱关闭显式传 `--humanize-count 0` 隔离 `config.yaml` 残留，非看谱模式不传 `--humanize-*`。
- **乐园电玩城与扭蛋明猩**：先凭顶部固定小游戏（`终极向前冲`/`扑克屋！`）+ 视觉辨区再直点固定点位，走位中扭蛋 UI 按钮与上限弹窗须受 `interacted` 与短文案门控，防止 NPC 台词气泡劫持走位。
- **GUI 并发与生命周期**：后台线程严禁直接读写 Tk `Variable`（主线程预读后传入）；`_on_close()` 调用 `stop_current_task(wait=True)` 清理子进程，工作线程 `finally` 须调用 `_close_proc_pipes()` 显式关闭 `stdin/stdout`（防 Windows `pythonw` GC 报 `Errno 22`）；`destroy()` 须 `after_cancel` 取消 `_log_poll_after_id`；日志框裁剪上限 2000 行；`_on_board_canvas_motion()` 须复用渲染缓存避免每像素重算 BFS。
- **面板优化器约定**：仅 `(0,0)` 为永久已解锁起点且永不计入解锁数，外圈连结槽 `(7,0)/(-7,0)/(0,-7)` 仅已解锁（空或已装卡）计 `+1` 且须通过 `_effective_kept_with_outer_sockets()` 按连通性判定（禁上红臂跨臂误判左右槽）；`classify_board_cell()` 仅采纯内环 `r∈[22,34]`（`hi120>=0.22, p75>=120` 抗彩带渗色且兼容远臂大图标），`_scan_visible_cells()` 必须过滤 `STANDARD_BOARD_CELLS`；多成员开启 `skip_if_matched` 跳过时须复用 `_skip_nodes_info` 缓存，严禁对着其他成员画面校验点数；`_tap_cell_and_inspect()` 须同时识别 `_has_node_card` 与 `_is_connect_picker_open`，连结槽慢出须补等 `0.75s` 复检（中心槽 `(0,0)` 允许补点一次）；自动校准重置阶段须每处成功重置后早停复核 HUD，仅对实际重置象限（`_last_reset_executed_cells`）补装外圈连结卡，本轮因材料不足跳过且无多开时免无效重扫。
- **共同演出与组排**：`daily.py` `_leave_unknown_screen()` 中 `multi_party` 退房保护必须置顶；`_bounce_multi_leader()` 第 2 轮优先原位局部窗口匹配（避免误点旁人）并含弹窗防吞补点；`MULTI_TOP`「包括AUTO」与 `MULTI_DIFFICULTY` 页内 AUTO 在 `auto_live=False` 时须主动关闭；`read_result()` 遇多人首屏 `MULTISCORE` 须先采兜底分/活动奖励再点「下一步」读取 `P/Gr/Go/B/M`。
- **通知与偏移**：AutoTune 更新后须持久化到 `RecordStore.learned_offset_ms`；`Runner` 推送须走 `_notify_safe()` 遵守 `cfg.notify.events` 并捕获 `NotifyError`，`cli.py` `_NO_NOTIFY_CMDS` 仅排除非任务命令（不可屏蔽 `fishing`）。

## 6. 修改后必跑验证命令
```powershell
python -m compileall -q holodreams_auto tools agent tests
python -m unittest -v tests.test_chart_player
python -m unittest -v tests.test_holodreams.TestHoloDreamsAuto.test_security_and_stability_audit_fixes tests.test_holodreams.TestHoloDreamsAuto.test_audit_fixes_board_multi_cli_notify_and_capsule_confirm tests.test_holodreams.TestHoloDreamsAuto.test_multi_party_room_and_leader_bounce tests.test_holodreams.TestHoloDreamsAuto.test_board_optimizer_parser_compression_and_executor tests.test_holodreams.TestHoloDreamsAuto.test_board_optimizer_hardening_guards tests.test_holodreams.TestHoloDreamsAuto.test_board_optimizer_visual_scan_reconcile_and_leader_guard tests.test_holodreams.TestHoloDreamsAuto.test_web_desktop_bridge_state_args_profiles_and_board
# 改动 player/chart.py 时追加全库 1,028 谱终态物理不变量门禁：
python tools/chart_play_lab.py audit-all --strict
```
