# HoloAA

**HoloAA** 是面向 **《hololive Dreams》（ホロドリ / hololive ドリームス）** 的全自动日常领取、清体力挂机、成员面板优化与音游自动打歌工具（支持 Steam PC、MuMu 模拟器、USB/Wi-Fi 免 Root Android 真机及独立 Android APK）。

---

## 核心特性

1. **双平台原生支持**
   - **MuMu 模拟器 12 / 15 (`device.backend: mumu`)**：通过 `external_renderer_ipc.dll` 内存截图（毫秒级延迟）+ MuMu IPC / `minitouch` 多指触控，自动识别国际服（`game.qualiarts.hololive.dreams.com`）与日服（`game.qualiarts.hololive.dreams.jp`）。
   - **Steam PC 桌面版 (`device.backend: pc`)**：支持 Steam App ID `4282500` 自动启动、Win32 窗口截图，以及前台键鼠模拟（`sendinput`）与音轨键盘多押映射（默认 `S, D, F, J, K, L`）。
   - **通用 ADB 回退 (`device.backend: adb`)**：兼容其他模拟器或真机调试。

2. **五语言 UI 自动归一化 (`holodreams_auto/nav/lang.py`)**
   - 支持 **简体中文、繁體中文、日本語、English、한국어** 全部 5 种游戏内语言。
   - OCR 识别到的任意语言文本会自动归一化为简中 UI 术语（`红色钻石`、`蓝色钻石`、`钻石`、`扭蛋`、`礼物`、`个人演出`、`充能设定` 等）。
   - **双引擎 OCR 支持**：优先支持 `MaaFramework` (`PP-OCRv6` + `ko_kr`)，并在未安装时自动回退到开箱即用的 `rapidocr-onnxruntime`。

3. **一键领取日常奖励 (`daily`)**
   - **自动启动与登录 (`start`)**：自动过标题画面 `TAP TO START`、处理追加数据下载、领取每日登录奖励、关闭公告弹窗、处理 `[ERR-G0007] / 获取数据失败` 重试以及每日换日重登（`05:00 JST / 04:00 UTC+8`）。
   - **一键日常 (`daily`)**：按顺序自动完成：
     1. **乐园「通知」(`park`)**：处理 Holowork 领奖及「统一设置 → 推荐设置 → 决定」重新派遣、恰玛红心大转盘、以及颜岩山 / holo之家 / The Cell 等成员雕塑每日礼物；
     2. **电玩城扭蛋明猩 (`capsule`)**：自动寻路进入电玩巨蛋城游戏区域，仅消耗游戏币抽取扭蛋明猩直至上限，全程置顶 0 钻石安全护栏；
     3. **每日与成就任务 (`missions`)**：领取任务通行证→任务页签（每日/每周/季度）奖励以及成就奖励；
     4. **任务通行证 (`pass`)**：领取免费通行证进度奖励；
     5. **活动任务 (`event`)**：进入活动一览 → 任务领取可领活动任务奖励；
     6. **商店每周免费礼包 (`shop`)**：周一 03:00 (UTC+8) 刷新；进入右上角菜单 → 商店 → 超值套装，领取未售罄的 `免费` 礼包（本周领完后记录状态，周一 03:00 前自动跳过）；
     7. **礼物 (`gifts`)**：打开右上角菜单 → 礼物（Gift 页面），点击全部领取（最后执行防止溢出奖励滞留）。
   - **红色钻石 / 蓝色钻石绝对安全护栏**：
     - 商店每周免费礼包仅点击价格区明确显示 `免费` 且未 `SOLD OUT / 还剩0次 / 已售罄` 的商品，确认弹窗必须显示 `免费` 且不含 `钻石`、`付费`、法币价格或余额扣减，并在购买前后核对顶栏红色钻石余额未减少；
     - 演出能量补充仅点击「用道具」分页下的恢复饮料，绝不触碰「用钻石」分页，绝不消耗任何红色钻石或蓝色钻石。

4. **打歌清体力、补 AP/S 与目标刷分 (`run` / `play` / `ap-s`)**
   - 支持 **`个人演出 (SOLO)`**、**`共同演出 · GRADE MODE（与得分接近的玩家）`** 与 **`共同演出 · 组排房间 (PARTY)`** (`--live-mode solo|multi_grade|multi_party`，共同演出支持领队重切防加成失效与退房保护)。
   - 支持自由设置单局演出能量消耗（`0~10` 点，每 45 分钟自然恢复 1 点），支持 `EASY / NORMAL / HARD / EXPERT` 难度选择。
   - 支持自动读取结算页「获得的活动奖励」中的 **`活动Pt`（增量 & 累计）** 与 **`活动徽章`（增量 & 持有）**，并可设置 **`目标累计活动Pt`**（`--target-pt`）或 **`目标持有活动徽章`**（`--target-badges`），任一非零目标达成即自动停止。
   - **目标刷分模式（`目标刷分` / `--target-score`）**：正常打歌至结算页后读取本局 **`SCORE`**，若低于目标分数则自动继续重打，直到单局分数达到或超过设定值后自动停止并通知（支持 `2,963,619` 等千分位逗号输入，可视化界面默认单局能量消耗为 `0`，不消耗演出能量与钻石）。
   - **自动补 AP / S 评级 (`ap-s`)**：自动扫描曲目列表（默认开启游戏内未达成筛选加速），识别未达成 `ALL PERFECT` 或 `S` 评级的曲目并循环补打，支持多难度（`-d expert,hard` / `-d all`）、单曲重试上限与独立 0 能量配置。
   - 支持三种执行方式（`--play-mode vision|chart|auto_ticket`）：
     1. `vision`：**实时视觉自动打歌**（默认，实时识别 6 条轨道的 Tap / 黄色重音 / 滑键 Flick / 绿条 Hold 与斜滑 Slide）；
     2. `chart`：**看谱打歌（优先公开谱面 AP，无谱自动回退纯视觉）**（按曲名与难度从官方公开静态源 `cdn.holodori.dev` 下载并原子缓存 `.sus` 谱面至 `data/charts/`，支持 `chart-sync` / GUI「同步全部谱面」一键全量预下载，运行时遇到新曲缺谱还会按 10 分钟节流冷却自动刷新远端索引再重搜补拉；结合视觉首拍自动预锁 + 滚动 PLL 对拍实现 Lv.22~Lv.30 高难曲稳定 FC/AP；若曲名未匹配、离线无网或解析失败，自动无缝降级回退 `vision` 实时视觉，绝不中断刷歌；且独立使用 `play.chart_offset_ms`，与视觉 AutoTune 互不污染）；
     3. `auto_ticket`：**游戏内置 AUTO**（自动开启 `AUTO` 开关消耗自动券；若共同演出房间显示 `不可AUTO` 则自动切回视觉打歌）。
   - **自动微调 (`AutoTune`)**：每局结算自动读取 `PERFECT / GREAT / GOOD / BAD / MISS` 及 `FAST / SLOW` 比例，自适应学习并修正 `offset_ms`。

5. **Holo 成员面板优化器 (`board-parse` / `board-apply`)**
   - 支持一键从 `holodori.best` 面板规划页导出 JSON（内置控制台提取脚本）或解析规划截图（`board-parse`），内置 GUI 交互式面板编辑器，自动压缩分支重置与最短路径解锁步骤。
   - 支持多成员自动切换、双指/Ctrl+滚轮缩放直点、外圈与中心连结卡自动识别装备、余点与解锁数核对（`--skip-if-matched` 跳过已对齐角色）、偏差自动全盘视觉扫描校准（`--reconcile`）与 0 钻石安全拦截。

6. **小游戏自动游玩（猜高低 High & Low / 自动钓鱼）**
   - 来自 [Holodori-Auto](https://github.com/harrykuang-dev/Holodori-Auto) 生态的 [`third_party/high_low`](file:///e:/AI/Gemini/holo/third_party/high_low/) 与 [`third_party/fishing`](file:///e:/AI/Gemini/holo/third_party/fishing/)（详见 [`THIRD_PARTY_NOTICES.md`](file:///e:/AI/Gemini/holo/THIRD_PARTY_NOTICES.md)）。
   - 通过 [`holodreams_auto/minigames.py`](file:///e:/AI/Gemini/holo/holodreams_auto/minigames.py) 桥接至本项目的统一设备通道，**同时支持 MuMu 模拟器（后台 IPC 抓帧与触控）与 Steam PC 桌面版**；默认支持**自动寻路前往**（若当前不在小游戏界面，自动从乐园打开 `MAP` 定位到 `电玩巨蛋城 → 游玩区域 → 强欲之牌（猜高低）` 或 `汽水泡泡海湾 → 菈米的冰天雪堡（钓场）`，点击 `移动` 传送后走近交互进入；加 `--no-auto-nav` 可关闭），并在桌面界面保留一键打开原版独立 Fluent 窗口（仅 PC）的按钮。

7. **兼容通用图形界面 (MFAAvalonia / MXU)**
   - 提供完整的 `interface.json`、`agent/main.py`、`tasks/`、`locales/` 与 `resource/pipeline/holodreams.json`（默认 `agent.child_exec` 使用 `PATH` 中的 `python`；如使用项目虚拟环境可按需改为 `./.venv/Scripts/python.exe`）。

---

## 快速开始

### 方式一：直接双击打开可视化窗口（推荐，零指令操作）

本项目内置了 **CustomTkinter 可视化桌面窗口**：

1. 直接双击项目根目录下的 **[`启动可视化界面.bat`](file:///e:/AI/Gemini/holo/启动可视化界面.bat)**（或 [`run_gui.pyw`](file:///e:/AI/Gemini/holo/run_gui.pyw)）。
2. 在左侧任务队列中可拖动 `⋮⋮` 或任务名调整顺序（`启动游戏`、`领取奖励`、`打歌清体力`、`目标刷分`、`猜高低`、`自动钓鱼`），勾选需要运行的任务并点击右侧⚙图标细调参数。
3. 在「领取奖励」面板勾选需要的日常子项（包含乐园「通知」、任务/成就、任务通行证、活动任务、商店每周免费礼包、礼物），然后点击左下角 **「开始运行」**（或中间面板右上角 **「单独运行此项」**）。
4. 在 **「小工具」** 页面中可随时抓拍游戏画面、叠加 6 轨判定线与视觉采样带预览、测试 OCR 识别结果或打开坐标拾取器。

---

### 方式二：命令行运行（进阶）

#### 1. 安装依赖

```powershell
cd e:\AI\Gemini\holo
pip install -r requirements.txt

# 直接启动可视化窗口
python -m holodreams_auto
```

#### 2. 生成并配置 `config.yaml`

```powershell
python -m holodreams_auto init-config
```

或者直接复制 `config.example.yaml` 为 `config.yaml`：
- **使用 MuMu 模拟器 12 / 15**：
  - 将模拟器分辨率设为 **16:9 横屏**（推荐 `1280x720` 或 `1920x1080`）。
  - 在 `config.yaml` 中设置 `device.backend: mumu`、`device.mumu_path: "D:\\MuMuPlayer"`、`device.instance: 0`。
- **使用 Steam PC 桌面版**：
  - 将游戏设为 **16:9 窗口模式**（推荐 `1280x720` 或 `1920x1080`），不要最小化窗口。
  - 在 `config.yaml` 中设置 `device.backend: pc`（或在命令行加 `--set device.backend=pc`）。

---

## 常用命令行示例

```powershell
# 1. 启动游戏并自动过标题画面、数据下载、登录奖励、公告，直到进入主界面
python -m holodreams_auto start

# 2. 一键领取全部日常奖励（乐园通知、电玩城扭蛋明猩、任务/成就、通行证、活动任务、商店每周免费礼包、礼物）
python -m holodreams_auto daily

# 3. 仅执行指定日常项（例如只跑扭蛋明猩、商店每周免费礼包与礼物）
python -m holodreams_auto daily --jobs capsule,shop,gifts

# 4. 清体力：每局消耗 3 点演出能量，使用实时视觉检测打 EXPERT 难度，打完即停
python -m holodreams_auto run -d expert --lb-cost 3 --until-lb-empty

# 5. 共同演出（与得分接近的玩家 / 组排房间）：匹到后选 Pickup，打到活动目标达成即停
python -m holodreams_auto run --live-mode multi_grade -d expert --target-pt 350,000 --target-badges 8,000
python -m holodreams_auto run --live-mode multi_party -d expert --lb-cost 3 --until-lb-empty

# 6. 目标刷分：单局消耗 0 能量循环重打，直到本局结算 SCORE >= 2,963,619 后停止
python -m holodreams_auto run -d expert --lb-cost 0 --target-score 2,963,619

# 7. 自动补 AP / S 评级：扫描未达成曲目并补打（默认 0 体力消耗，支持多难度；加 --play-mode chart 优先看谱 AP，无谱自动回退视觉）
python -m holodreams_auto ap-s --target both -d expert --play-mode chart --retries 2 --lb-cost 0

# 8. 成员面板解析与自动应用（支持 holodori.best JSON 方案与截图，自动填装连结卡与校准）
python -m holodreams_auto board-parse plan_shot.png -o data/board_plan.json
python -m holodreams_auto board-apply --plan data/board_plan_active.json --skip-if-matched
python -m holodreams_auto board-apply --plan data/board_plan_active.json --reconcile --report data/audit.json

# 9. 猜高低（High & Low）：进入小游戏界面后使用稳健/三阶段翻倍策略刷代币（支持 MuMu / Steam PC）
python -m holodreams_auto high-low --strategy legacy --max-coins 20000

# 10. 自动钓鱼（Fishing）：进入钓鱼界面后自动咬钩/拉扯并结算（目标 20 条）
python -m holodreams_auto fishing --target-catches 20 --lead 0.20 --fps 40

# 11. 使用游戏内置 AUTO（消耗自动券）随机选歌清完体力
python -m holodreams_auto run --mode random --auto-live --lb-cost 5 --until-lb-empty

# 12. 在 Steam PC 桌面版上运行一键日常
python -m holodreams_auto --set device.backend=pc daily

# 13. 单曲打歌与全曲库谱面一键预下载（支持增量跳过已缓存谱面）
python -m holodreams_auto chart-sync
python -m holodreams_auto play
python -m holodreams_auto play --play-mode chart --song "KaienSpectacle" -d hard

# 14. 查看本地演出统计记录与 AutoTune 学习的 offset
python -m holodreams_auto records
```

---

## 实机坐标校准与调试工具 (`tools/`)

所有 UI 坐标均以 **`1280x720`** 设计分辨率为基准，运行时自动按实际分辨率缩放：

### 1. 截图与网格/音轨叠加 (`tools/snap.py`)

```powershell
# 截取当前画面并生成带 1280x720 坐标网格的 debug/home_grid.png
python tools/snap.py home --grid

# 在打歌画面截取并叠加 6 条音轨边界、判定线 (JudgeY) 与视觉检测采样带 (ScanY)
python tools/snap.py live --overlay
```

### 2. 交互式坐标与 ROI 拾取器 (`tools/ui_inspector.py`)

```powershell
python tools/ui_inspector.py
```
- **鼠标左键单击**：打印 `BTN_SAMPLE = (x, y)`（`1280x720` 标准坐标）与像素 BGR 值；
- **鼠标左键拖拽框选**：打印 `SAMPLE_ROI: Rect = (x, y, w, h)`；
- 按 `G` 切换坐标网格，按 `R` 重新截帧，按 `Q` / `ESC` 退出。

### 3. 多语言 OCR 与画面分类转储 (`tools/ocr_dump.py`)

```powershell
python tools/ocr_dump.py
```

---

## 运行单元测试

```powershell
python -m unittest discover -s tests -v
```
