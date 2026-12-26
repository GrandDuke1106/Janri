# 安装与运行环境配置

`Janri` 将麻将状态机、观测特征编码器、神经网络推理与命令行工具打包在单一可执行程序 `janri` 中。根据运行环境是否有独立显卡，可以选择无外部动态库依赖的纯 Rust 模式（`pure-cpu`）或链接 C++20 `libtorch` 的 GPU/CPU 模式（`libtorch`）。

---

## 1. 硬件与操作系统要求

| 运行模式 | 适用场景 | CPU / 内存参考 | GPU / 外部动态库要求 |
| :--- | :--- | :--- | :--- |
| **`pure-cpu` 模式** | `riichi.dev` 在线排位守护进程、本地 `mjai` 单桌对局、单局牌谱复盘（`janri review`）、无显卡容器部署 | 支持 x86_64（建议 AVX2）或 ARM64（Apple Silicon / Graviton）的双核及以上 CPU；内存 `>= 512 MB` | 无外部动态库依赖（无需安装 CUDA 或 `libtorch`） |
| **`libtorch` (CPU) 模式** | 多线程批量牌谱复盘、无显卡机器上的中等规模复式评测 | 8 核及以上 CPU；内存 `>= 4 GB` | 需链接 C++20 `libtorch`（CPU 版） |
| **`libtorch` (CUDA) 模式** | 对称复式评测（`janri eval-duplicate`）、`Janri v1` 监督/MPO/KL-PPO 训练、`Janri v2` 序列预训练与全动作 `VRPO + Muon` 训练 | 8~32 核 CPU（驱动 `Rayon` 并行状态机）；内存 `>= 32 GB` | 支持 `BF16` 的 NVIDIA Ampere / Ada / Blackwell / Hopper GPU（如 RTX 3090 Ti / RTX 4090 / RTX 5090 / A100，建议显存 `>= 24 GB`） |

支持的操作系统：
- **Linux**：Ubuntu 22.04 / 24.04 LTS、Debian 12+、Arch Linux、Rocky Linux 9+。
- **macOS**：macOS 13+（Apple Silicon 原生支持 `pure-cpu` 编译与推理）。
- **Windows**：建议在 WSL2（Ubuntu 24.04）下编译和运行；纯推理也可使用 MSVC 编译 `pure-cpu` 模式。

---

## 2. 安装 Rust 工具链 (Edition 2024)

Workspace 采用 **Rust 2024 Edition**，要求 `rustc >= 1.85.0`：

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"
rustup update stable
rustc --version
```

如需在本地检查依赖许可证或重新构建本文档站点，可按需安装 `cargo-deny` 与 `mdbook`：

```bash
cargo install --locked cargo-deny mdbook
```

---

## 3. 编译 `janri`

对于在线对局、牌谱复盘与牌谱校验场景，直接编译 `pure-cpu` 二进制即可：

```bash
cd /path/to/Janri

RUSTFLAGS="-C target-cpu=native" \
  cargo build --release -p janri-cli --no-default-features --features pure-cpu

./target/release/janri --version
```

编译产物 `./target/release/janri` 不依赖 `libtorch` 动态库，可直接复制到目标主机或轻量容器镜像中运行。如需启用 CUDA `BF16` 训练与批量评测，请参见 **[从源码编译：pure-cpu 与 libtorch 双后端](./build-from-source.md)**。

---

## 4. 模型权重目录规范 (`.safetensors`)

`Janri` 使用标准 **[SafeTensors (`.safetensors`)](https://github.com/huggingface/safetensors)** 格式存取权重，并在文件头的 `__metadata__` 字段写入架构代际（`v1` 或 `v2`）与结构参数。同一份 `.safetensors` 文件可同时被 `pure-cpu` 与 `libtorch` 后端加载，`janri` 各子命令会根据元数据自动选择对应的推理路径。

建议在工作区使用如下目录结构：

```text
Janri/
└── models/
    ├── janri_v1_offline.safetensors   # [v1 · 已发布] 离线监督 + MPO 基座权重 (21.71M, Tenhou)
    ├── janri_v1_ppo.safetensors       # [v1 · 已发布] 在线 KL-PPO 强化权重 (21.71M, Tenhou)
    ├── janri_v2_ftt.safetensors       # [v2 · 训练中] FTT + 全动作 VRPO 单检查点权重 (48.17M)
    └── janri_v2_soup.safetensors      # [v2 · 训练中] 退火尾段 EMA(0.9985) Greedy Model Soup 权重 (48.17M)
```

> **代际使用说明**：在 `v2` 长程自博弈训练完成并正式发布权重前，所有推理命令（`bot`、`riichi-dev`、`review`、`eval-duplicate`）均可直接指定 `--weights models/janri_v1_ppo.safetensors`（或设置环境变量 `JANRI_WEIGHTS=models/janri_v1_ppo.safetensors`）运行。

### 训练期 `Q_oracle` 参数自动剥离
在 `Janri v2` 训练阶段，完整检查点（`69,914,616` 参数，`311` 个张量，`FP32` 约 `266.7 MiB`）包含仅训练期使用的独立 6 层防牌山剧透 `Q_oracle` 网络 `ftt.q_oracle.*`（`113` 个张量，`21,746,821` 参数，占 `31.1%`）。导出部署权重或运行 `janri soup` 时，默认剥离 `ftt.q_oracle.*`（保留 `ftt.critic_cond.*` 供公开价值头与 `TableValueHead` 使用），输出 `48,167,795` 参数（`198` 个张量，`FP32` 约 `183.7 MiB`、`BF16` 约 `98.0 MiB`）的推理权重。

---

## 5. 常用环境变量

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `JANRI_WEIGHTS` | `models/janri_v2_soup.safetensors` | `bot`、`riichi-dev`、`review` 的默认模型路径（命令行传入 `--weights` 时优先使用命令行参数） |
| `LIBTORCH` | 无 | 启用 `--features libtorch` 编译时指向 C++ `libtorch` 根目录 |
| `RIICHI_DEV_TOKEN` | 无 | 连接 `riichi.dev` WebSocket 所需的 Bearer JWT 令牌 |
| `JANRI_WORKER_TOKEN` | 无 | 分布式采样协调端（`--worker-listen`）与 `janri worker` 之间的共享鉴权令牌 |
| `RAYON_NUM_THREADS` | 系统逻辑核心数 | 控制状态机批处理、牌谱校验与主节点轨迹重放的 CPU 并行线程数 |
| `CUDA_VISIBLE_DEVICES` | 系统可见 GPU | 控制可见 GPU 设备；设为空字符串 `""` 时回退至 CPU 执行 |

---

## 6. 冒烟自检

准备好模型权重后，可通过一条标准 `mjai` 握手消息检查二进制与向听查表初始化是否正常：

```bash
printf '{"type":"hello","protocol":"mjsonp","protocol_version":3}\n' | \
  ./target/release/janri bot \
    --weights models/janri_v1_ppo.safetensors \
    --ruleset tenhou-hanchan
```

终端返回标准 `mjai` JSON 响应行且进程正常退出，即表示运行环境配置完成。
