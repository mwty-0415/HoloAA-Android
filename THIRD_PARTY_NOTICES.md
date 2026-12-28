# 第三方开源组件说明（Third-Party Notices）

本项目在 [`third_party/`](third_party/) 目录下集成并保留了以下轻量小游戏自动化与传输组件（上游小游戏核心均来自 `harrykuang-dev/Holodori-Auto` 的 MIT 授权模块，**未引入 AGPL-3.0 跳绳模块**；拼配厨房 ONNX 模型权重按需从上游 GitHub Releases 下载并做 SHA-256 校验后缓存至 `data/cooking_models/`，不入仓库）：

1. **High & Low 猜高低 (`third_party/high_low`)**
   - 上游仓库：<https://github.com/harrykuang-dev/Hololive-Dreams-High-low-Auto-Personal>
   - 锁定提交：`7d30b4c572b2aa686158672b98c54519ffb08e5c`（v1.1.3）
   - 保留授权与声明：[`third_party/high_low/licenses/poker-core-MIT.txt`](third_party/high_low/licenses/poker-core-MIT.txt)（MIT, Copyright (c) 2026 Totarou Oriki / `hololive-dreams-helper`）、[`third_party/high_low/licenses/jump-rope-MIT.txt`](third_party/high_low/licenses/jump-rope-MIT.txt)（MIT, Copyright (c) 2026 harrykuang-dev）。

2. **自动钓鱼 Auto Fishing (`third_party/fishing`)**
   - 上游仓库：<https://github.com/harrykuang-dev/Hololive-Dreams-Fishing-Auto>
   - 锁定提交：`dbc1aee9227d5d7bfecfa542cf424ffaa4a0a2ab`（v1.1.2）
   - 授权协议：MIT License，见 [`third_party/fishing/LICENSE`](third_party/fishing/LICENSE)（Copyright (c) 2026 harrykuang-dev）；视觉资源与图标来源见 [`third_party/fishing/assets/NOTICE.md`](third_party/fishing/assets/NOTICE.md) 与 [`third_party/fishing/assets/vision/PROVENANCE.md`](third_party/fishing/assets/PROVENANCE.md)。

3. **scrcpy-server (`third_party/scrcpy/scrcpy-server-v5.2`)**
   - 上游仓库：<https://github.com/Genymobile/scrcpy>
   - 锁定发布：`v5.2`（`scrcpy-server-v5.2`）
   - SHA-256：`24c077cb675b72adfa759e9d46a561585201a999fba172e196de85c71aae7e56`
   - 授权协议：Apache License 2.0，见 [`third_party/scrcpy/LICENSE`](third_party/scrcpy/LICENSE)（Copyright (C) 2018 Genymobile / Copyright (C) 2018-2026 Romain Vimont）。

4. **拼配厨房 Collect Cooking (`third_party/cooking`)**
   - 上游仓库：<https://github.com/harrykuang-dev/Holodori-Auto>（`components/cooking`，同步来源 <https://github.com/harrykuang-dev/Hololive-Dreams-Collect-Cooking-Auto> v1.1.2）
   - 锁定提交：`66e7b6d1bebc929330cde8e17a29d678ea7bf710`
   - 授权协议：MIT License，见 [`third_party/cooking/LICENSE`](third_party/cooking/LICENSE) 与 [`third_party/cooking/third-party/README.md`](third_party/cooking/third-party/README.md)（Copyright (c) 2026 harrykuang-dev）。
   - ONNX 推理权重通过 [`third_party/cooking/models-manifest.json`](third_party/cooking/models-manifest.json) 锁定 SHA-256，首次运行时按需从上游 Releases 下载并校验至本地 `data/cooking_models/`。

游戏名称、角色、截图与界面美术素材版权均归 COVER Corporation、QualiArts 及相关权利方所有。
