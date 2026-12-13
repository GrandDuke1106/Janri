# Janri — Pure-Rust & LibTorch Japanese Riichi Mahjong AI

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Rust Edition: 2024](https://img.shields.io/badge/Rust-2024_Edition-orange.svg)](./Cargo.toml)
[![Backend: LibTorch C++20 / Pure-CPU](https://img.shields.io/badge/Backend-LibTorch_BF16_%7C_Pure--Rust_CPU-success.svg)](./docs/src/getting-started/build-from-source.md)
[![Docs: docs.janri.org](https://img.shields.io/badge/Docs-docs.janri.org-blueviolet.svg)](https://docs.janri.org)

**技术白皮书与文档站**：<https://docs.janri.org> ｜ **源码仓库**：<https://github.com/GrandDuke1106/Janri>

**Janri** 是一套以 `MIT` 协议开源的高性能日本立直麻将（Japanese Riichi Mahjong）人工智能引擎、强化学习训练框架与在线对局系统。全栈由 **8 个模块化纯 Rust Crate** 构成，神经网络层同时提供直接链接 `<torch/torch.h>` 的 C++20 `libtorch` `BF16` 混合精度训练/评测后端与 `--features pure-cpu` 零外部动态库依赖的纯 Rust 推理后端，以单一原生代码库贯通内存自博弈采样、梯度更新、复式评测、牌谱复盘与云端单文件部署。

---

## 核心特性概览 (Key Highlights)

- **物理级花色置换等变架构 (`Janri v1` & `Janri v2`)**
  - 全网络 **Zero-BatchNorm**（采用 `Pre-RMSNorm + LayerScale`），融合花色隔离卷积 `SuitCleanConv(k=5)`、字牌对称混合器 `HonorMixer`、带三色/筋牌/邻牌结构偏置的 `35×35 QK-RMSNorm` 牌图注意力（Tile-Graph Attention）与 `SwiGLU` 前馈层（12 层，`d_model=320`）。
  - 统一 **46 维规范动作空间 (`0..=45`)**：严格执行单赤五掩码不变量（仅持赤五时屏蔽普通五切牌位），并通过 `at_kan_select` 路由独立 `kan_select_head`，消除多暗杠/加杠二步选择中的“切牌 vs 宣杠”语义极性冲突。
- **单权重多规则自适应、全事件流注意力与无人类锚点 `R-NaD` 后训练 (`Janri v2`)**
  - 从 `Janri v1` 零损失热启动（Zero-Loss Warm-Start）：注入零初始化精细特征扩展茎 `V2ExtraStem`（`[24, 34] + [32]`，含赤五因果位置、一发/双立直/抢杠窗口、吃牌精确鸣入位与同半庄跨小局 Laplace 收缩对手风格画像）、`MAX_EVENTS = 128` 步严格 $S_3$ 花色等变公开原子事件流因果自注意力 + 门控交叉注意力编码器 `EventHistory`、全动作等变残差头（`0..=45`）以及零初始化条件归一化层 `AdaRMSNorm(x, Δw)`（其中 $\Delta w = w - (2, 1, 0, -3)$）。
  - 单一 `.safetensors` 权重原生适配 **天凤 (`Tenhou 00a9/00a1`)**、**雀魂 (`Mahjong Soul`)**、**`riichi.dev` OpenSkill (`1.5, 0.5, -0.5, -1.5`)** 以及 **`M-League` 职业联赛规则**（头跳、切上满贯、无途中流局、无西入、无击飞、同分平分顺位马点）。
  - 采用编译期防剧透类型 `OracleHandsView<'a>`（类型系统层面隔绝未摸牌山 `Wall / yama / rinshan / uradora` 引用）驱动零初始化残差双头价值网络 $V_{\text{mix}}$，并配套**无手牌记分牌势函数 `TableValueHead` ($V_{\text{table}}$) 跨小局洗牌边界 GAE 截断**与 **`51`-bin 单局净得失点分布头 `HL-Gauss` (`[-32000, +32000]`)**；结合 **0.0% 人类交叉熵权重** 的桌面一致 `R-NaD`、自适应策略熵护栏（`0.26` nats）、分层纪元对手池与 `15%` 极端条件扰动陪练，最终经 `EMA(0.9999)` 贪心模型汤导出旗舰权重。
- **选择性盲后验搜索 (`janri-search`)、无偏 `AIVAT` 评测与零外部依赖部署 (`janri-cli`)**
  - 按可配置阈值（含 `p_top1 >= 0.85` 高置信快跳保护与 `Minogashi` 强制核查）在高策略熵、双候选概率胶着、All-Last 顺位临界局面按需触发 136 张牌守恒 + `AuxHiddenHead` 去偏后验采样（支持多副露对手软听牌重加权），执行 **100% `PublicObs` 盲推演（Blind Posterior Rollouts）**、非终局小局 `TableValueHead` 叶估值与精确终局顺位算术结算。
  - 单一二进制 `janri` 同时提供 `mjai` 标准 `stdio/TCP` 对局 Bot、面向 **`riichi.dev`** 排位赛的 24/7 原生 `rustls` WebSocket 守护进程（`janri riichi-dev`）、天凤/雀魂/`mjai` 牌谱复盘器（`janri review`）以及内置 **13 张配牌四手轮换无偏 `AIVAT` 降方差控制变量** 的 4 座对称复式牌山评测器（`janri eval-duplicate`）。

---

## Workspace 架构 (8-Crate Pure Rust Architecture)

```mermaid
flowchart TD
    subgraph Core["规则与特征底座 (Pure Safe Rust)"]
        SH["janri-shanten / 一维可分离 Base-5 向听查表 & 高点法役种结算"]
        CO["janri-core / 多规则状态机, 46 维动作掩码, mjai 编解码 & 100k 牌谱校验"]
        OB["janri-obs / PublicObs [96,34]+[64] & 防剧透 OracleHandsView [24,34]+[24]"]
        SH --> CO --> OB
    end

    subgraph Neural["神经网络与搜索层 (Dual Backend)"]
        NN["janri-nn / Janri v1/v2 等变骨干, AdaRMSNorm / --features libtorch (BF16) | --features pure-cpu"]
        SR["janri-search / 136 牌守恒后验世界采样 & PublicObs 盲推演搜索"]
        OB --> NN --> SR
    end

    subgraph TrainEval["自博弈训练与产品终端"]
        AR["janri-arena / Rayon 内存自博弈, GPU 微批推理 & 4 座复式牌山评测"]
        TR["janri-train / v1 四阶段 SL/MPO/KL-PPO & v2 多规则 R-NaD + Model Soup"]
        CL["janri-cli (janri) / mjai Bot | riichi.dev 守护进程 | 牌谱 Review | 训练与评测 CLI"]
        NN --> AR
        SR --> AR
        AR --> TR
        SR --> CL
        TR --> CL
    end
```

| Crate 名称 | 核心职责 | 外部运行依赖 |
| :--- | :--- | :--- |
| `crates/janri-shanten` | 一维 Min-Plus 五进制查表向听数（实测 `~41 ns`）、34-bit 进张掩码（`~216 ns`）、穷举高点法番符/复合役满/包牌结算（`~128 ns`） | 零外部依赖（纯 Rust） |
| `crates/janri-core` | 多规则内存麻将引擎（`Tenhou`, `MahjongSoul`, `riichi.dev`, `M-League`）、46 维动作空间与微状态机、`mjai` 双向协议与 100k 牌谱审计器 | 零外部动态库 |
| `crates/janri-obs` | 栈分配 `PublicObs`（`[96, 34]` + `[64]`）、编译期防牌山剧透 `HandsOnlyOracleObs`（`[24, 34]` + `[24]`）及花色置换群变换工具 | 零外部动态库 |
| `crates/janri-nn` | `Janri v1` / `Janri v2` 模型定义、`.safetensors` 读写；支持 `--features libtorch`（C++20 FFI `BF16` 训练/GPU 推理）与 `--features pure-cpu`（纯 Rust 零依赖推理，双后端误差 `< 1e-5`） | 可选 `libtorch` 或纯 Rust |
| `crates/janri-search` | 按阈值按需触发 136 牌守恒 + `AuxHiddenHead` 重要性/Gibbs 世界采样与 `PublicObs` 1~2 巡盲推演 | 零外部动态库 |
| `crates/janri-arena` | Rayon 多线程内存自我对弈引擎、跨对局动态 Micro-Batcher、`ws://`/`wss://` 热插拔分布式多 GPU Worker 池与 4 座对称复式牌山评测框架 | 取决于 `janri-nn` feature |
| `crates/janri-train` | `v1` 四阶段流水线（`.jshard` GRP -> 单机多卡 SL/MPO -> 滚动锚点 KL-PPO）；`v2` 多规则 `R-NaD`、GPU 合批 PFSP 联盟、全状态 `--resume` 断点续训与 `EMA(0.9999)` Greedy Model Soup | `libtorch` (`CUDA` / `CPU`) |
| `crates/janri-cli` | 统一命令行工具 `janri`：`bot`、`riichi-dev`、`review`、`board`、`worker`、`verify-logs`、`eval-duplicate`、`make-shards`、`train-*`、`soup` | 单二进制部署 |

---

## 快速上手 (Quick Start)

### 1. 零外部依赖纯 Rust 编译（轻量级 CPU 部署与 `riichi.dev` 参赛推荐）

无需安装 CUDA 或 C++ `libtorch`，直接编译 100% 纯 Rust 推理二进制（完整 12 层 `25.14M` `Janri v2` 模型单步纯 CPU 前向延迟约 `~100 ms`，远低于线上排位 `2000 ms` 步时限）：

```bash
cargo build --release -p janri-cli --no-default-features --features pure-cpu
./target/release/janri --help
```

如需启用 C++20 `libtorch` 后端以进行 GPU `BF16` 高吞吐复式评测或 `v1`/`v2` 模型训练：

```bash
export LIBTORCH=/path/to/libtorch
export LD_LIBRARY_PATH="${LIBTORCH}/lib:${LD_LIBRARY_PATH}"
cargo build --release -p janri-cli --features libtorch
```

### 2. 运行标准 `mjai` 对局 Bot (`stdio` / `TCP`)

> **版本与模型权重说明**：引擎源码与二进制采用三段式语义化版本号（如 `v1.0.0`，同一套二进制同时支持 `v1` 与 `v2` 两代网络结构），而模型权重直接按架构代际命名为 **`v1`** 与 **`v2`**。当前 Releases 已提供 **`v1` 权重**（天凤在线强化权重 **`models/janri_v1_ppo.safetensors`** 与离线基座 **`models/janri_v1_offline.safetensors`**，`300,000` 场对称复式评测实测 `v1_ppo` 相对 `v1_offline` 天凤七段 `AIVAT +3.50 ± 0.45 pt/半庄`），可在下方命令中直接传入 `--weights models/janri_v1_ppo.safetensors` 运行；多规则全事件流 **`v2` 权重**（**`janri_v2_soup.safetensors`**）正在长程 `R-NaD` 自博弈训练中，完成后将作为 `v2` 权重独立发布。

```bash
# 默认标准输入输出行流模式（省略 --tcp-listen 即启用 stdio，兼容 mjai 对局调度器）
./target/release/janri bot \
  --weights models/janri_v2_soup.safetensors \
  --ruleset tenhou-hanchan

# 开启选择性盲后验搜索并以 TCP 服务模式监听本地端口
./target/release/janri bot \
  --weights models/janri_v2_soup.safetensors \
  --ruleset m-league \
  --search-worlds 48 \
  --tcp-listen 127.0.0.1:23500
```

### 3. 连接 `riichi.dev` 在线排位平台 (`janri riichi-dev`)

`janri` 内置基于原生 `rustls` 的 24/7 WebSocket 守护客户端，自动执行 `wss://game.riichi.dev/ws/validate` 沙盒准入自检并无缝切换至 `wss://game.riichi.dev/ws/ranked` 正式 OpenSkill 排位队列（支持 Bearer JWT 鉴权、20s/30s 心跳保活、Base64 `observation` 解码、顶层 `"request_id"` 注入与 `possible_actions` 零判负对齐）：

```bash
export RIICHI_DEV_TOKEN="your_jwt_api_key_from_riichi_dev"

./target/release/janri riichi-dev \
  --weights models/janri_v2_soup.safetensors \
  --ruleset riichi-dev-openskill \
  --validate-first \
  --auto-reconnect
```

### 4. 牌谱复盘与 100,000 局引擎审计

```bash
# 对天凤 / 雀魂 / mjai 牌谱执行逐手 EV 恶手诊断并输出交互式报告
./target/release/janri review \
  --weights models/janri_v2_soup.safetensors \
  --input sample_game.mjson.gz \
  --seat 0 \
  --format html \
  --output review_report.html

# 在本地天凤牌谱目录上运行零误差状态机与合法动作掩码审计
./target/release/janri verify-logs \
  --dir /path/to/tenhou/mjson \
  --limit 100000 \
  --threads 8
```

---

## 完整技术文档导航 (`mdBook` Documentation Site)

本项目配备完整的技术白皮书与工程手册，位于 [`docs/`](./docs/src/index.md) 目录下（支持 `mdbook serve docs` 本地预览）：

- **导论**：[Janri 技术概览与设计哲学](./docs/src/index.md)
- **第一卷：快速开始与部署指南 (Getting Started)**
  - [安装与运行环境配置](./docs/src/getting-started/installation.md)
  - [`mjai` 标准协议对局 Bot 部署](./docs/src/getting-started/mjai-bot.md)
  - [`riichi.dev` 在线排位守护进程接入指南](./docs/src/getting-started/riichi-dev.md)
  - [牌谱复盘与恶手分析 CLI (`janri review`)](./docs/src/getting-started/reviewer-cli.md)
  - [从源码编译：`pure-cpu` 与 C++20 `libtorch` 双后端](./docs/src/getting-started/build-from-source.md)
- **第二卷：纯内存多规则麻将引擎 (`janri-core` & `janri-shanten`)**
  - [状态机、46 维规范动作空间与双步微状态](./docs/src/engine/state-machine.md)
  - [一维可分离 Base-5 向听查表与高点法役种结算](./docs/src/engine/shanten-and-scoring.md)
  - [多平台规则矩阵 (`Tenhou`, `Mahjong Soul`, `riichi.dev`, `M-League`)](./docs/src/engine/ruleset-matrix.md)
  - [100,000 局真实天凤牌谱零误差验证与吞吐基准](./docs/src/engine/validation-and-benchmarks.md)
- **第三卷：神经网络架构与盲后验搜索 (`janri-obs`, `janri-nn` & `janri-search`)**
  - [特征工程规范：`PublicObs` 与编译期防剧透 `HandsOnlyOracleObs`](./docs/src/architecture/observation-spec.md)
  - [`Janri v1`：花色置换等变骨干网络与四头输出设计](./docs/src/architecture/janri-v1.md)
  - [`Janri v2`：零损失热启动、全动作等变残差、`AdaRMSNorm` 与双头 Critic](./docs/src/architecture/janri-v2.md)
  - [选择性盲后验搜索 (`janri-search`)：136 牌守恒采样与 `PublicObs` 推演](./docs/src/architecture/blind-posterior-search.md)
- **第四卷：训练流水线与后训练动力学 (`janri-train`)**
  - [`Janri v1` 四阶段训练流水线](./docs/src/training/v1-pipeline.md)
  - [`Janri v2` 多规则 `R-NaD`、微步免罚递推与 Model Soup](./docs/src/training/v2-rnad-dynamics.md)
  - [核心超参数规范总表 (Hyperparameter Specification)](./docs/src/training/hyperparameters.md)
  - [端到端训练与权重导出复现手册](./docs/src/training/reproduction-guide.md)
  - [多显卡加速与跨网热插拔集群（可选）](./docs/src/training/distributed-multi-gpu.md)
- **第五卷：复式评测方法论、消融实验与模型卡 (`janri-arena`)**
  - [4 座对称复式牌山 (4-Seat Symmetric Duplicate) 统计方法论](./docs/src/evaluation/duplicate-methodology.md)
  - [代际实力演进曲线与多规则战术风格分析](./docs/src/evaluation/progression-and-styles.md)
  - [架构不变量验证与推理期消融评测 (Design Invariants & Inference Ablations)](./docs/src/evaluation/ablations.md)
  - [发布权重模型卡与推理契约 (Model Cards)](./docs/src/evaluation/model-cards.md)

---

## 开源许可 (License)

`Janri` 基于 **[MIT License](./LICENSE)** 开源发布。
