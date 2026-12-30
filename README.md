# Janri — Pure-Rust & LibTorch Japanese Riichi Mahjong AI

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Rust Edition: 2024](https://img.shields.io/badge/Rust-2024_Edition-orange.svg)](./Cargo.toml)
[![Backend: LibTorch C++20 / Pure-CPU](https://img.shields.io/badge/Backend-LibTorch_BF16_%7C_Pure--Rust_CPU-success.svg)](./docs/src/getting-started/build-from-source.md)
[![Docs: docs.janri.org](https://img.shields.io/badge/Docs-docs.janri.org-blueviolet.svg)](https://docs.janri.org)

**文档站**：<https://docs.janri.org> ｜ **源码仓库**：<https://github.com/GrandDuke1106/Janri>

**Janri** 是一个以 `MIT` 协议开源的日本立直麻将规则引擎、强化学习训练框架和在线对局客户端。仓库由 8 个 Rust Crate 组成，同时提供链接 C++20 `<torch/torch.h>` 的 `libtorch` 后端（支持 `BF16` 混合精度训练与批量 GPU 推理）以及无外部动态库依赖的 `--features pure-cpu` 纯 Rust 推理后端。单个 `janri` 可执行文件根据 `.safetensors` 文件头元数据自动识别 **`Janri v1`** 与 **`Janri v2`** 模型。

---

## 核心结构

- **双代模型并存与自动路由 (`ModelGeneration::V1` & `ModelGeneration::V2`)**
  - **`Janri v1`（无状态 `46` 维动作，已发布权重）**：基于 `PublicObs`（`[96, 34] + [64]`），使用 12 层花色隔离卷积 `SuitCleanConv(k=5)`、`HonorMixer`、`35×35 QK-RMSNorm` 牌图注意力与 `SwiGLU` 主干（`d_model = 320`，`21.71M` 参数），保留 `make-shards -> train-v1-sl -> train-v1-mpo -> train-v1-ppo` 复现链路。
  - **`Janri v2`（有状态 `684` 维原子动作与 `FTT` 时序架构，`v2_arch_version = 3`，支持四麻与三麻）**：
    - **动作与帧发射契约**：`34 牌 × 20 动作族 + 4 全局 (PASS / KYUUSHU / KITA / NOOP) = 684` 单步原子动作（`682: KITA` 为三麻拔北），区分手切（`Tedashi`）与摸切（`Tsumogiri`）、一步原子立直以及消耗暗手红五的吃/碰副露；全场公开出牌、鸣牌、开杠、拔北及本家回合各推进一帧（对手暗摸不发帧），单小局总帧数不超过 `96`。
    - **四麻 / 三麻同构 (`num_players = 4 | 3`)**：三麻（`108` 张牌，去除 `2m..8m`）复用同样的 `K = 39` 实体与 `684` 维动作形状，在空间注意力中屏蔽 `2m..8m` 和哑席位实体 `37`；花色增广收缩为筒/索 $S_2$ 置换，支持 `--sanma --init-weights` 从四麻权重迁移初始化。
    - **`K = 39` 实体特征 (`cells [39, 76]` + `cont [39, 24]`)**：包括 `16` 类扣除公开死牌容量的役种距离 DP、`15` 档有符号逆转番符表、跨筋/里筋/立直前手切牌距危险度、切牌保底番数档位、负分连续数值、`8` 个静态规则开关，以及 `8` 项同半庄跨小局对手统计画像。
    - **二维 `FTT` 主干与多赛制条件 (`V2RewardCond`)**：`L = 6` 层 6 子层 Field-Time Transformer（`D = 512, FFN = 1536 ReLU²`，部署态 `198` 张量 / `48.17M` 参数），配 `W = 128` 环形 KV 缓存 `RingHistory`（支持零拷贝分支 `probe`）、原生多温度 $\alpha$ 旋转（默认对数均匀 `[0.0010, 0.0030]`，评估与实盘自动读取持久化 `ModelConfig.v2_eval_alpha`）和 6 维 `(Δw, ||Δw||₁, κ̃)` 条件归一化（Actor 用 `ftt.cond`，`pub_value` 与 `TableValueHead` 用独立的 `ftt.critic_cond`）。全网对万/筒/索满足 $S_3$ 花色置换等变。
    - **解耦 5 列价值头与全动作双重鲁棒 `VRPO`**：价值头输出 `[4_rel, 5]`（前 `4` 列为纯顺位零和概率残差，第 `5` 列为席位中心化素点差 `(S - S̄)/10000`），任意赛制 `(w, κ)` 由 $U_{w,\kappa}(v_5) = \sum w_r v_5[r] + \kappa v_5[4]$ 合成。训练期使用无 `Wall` 引用的 `V2OracleHandsView` 驱动独立 6 层 `OD = 512` `Q_oracle`（均匀合法均值 Dueling，完整训练态 `311` 张量 / `69.91M` 参数），配合 Pearson $\chi^2 \le 0.015$ 公开信任域门控的全 `684` 动作双重鲁棒逐帧多温度 QRE 梯度、整半庄回溯（`lambda_kyoku = 1.0, gae_lambda = 0.99`）、`1,024` 场紧凑回放池（`JV2CRPL3`）、PFSP 历史快照池（逐座位记录 `seat_alphas`）以及 IEEE `FP32` `Muon + AdamW` 混合优化器。支持从 `train-v2-sl` 牌谱预训练热启动，也支持省略 `--init-weights` 从零开始纯自对弈训练（推荐放宽高温上界至 `[0.0010, 0.0100]`）。
- **盲后验搜索 (`janri-search`)、复式 `AIVAT` 评测与多端工具 (`janri-cli`)**
  - 按策略熵、Top-2 概率差、All-Last 分差或见逃条件触发 136 张（四麻）/ 108 张（三麻）牌守恒 Gibbs 世界采样，支持 `v1` 无状态推演与 `v2` `RingHistory::probe` 分支盲推演。
  - `eval-duplicate` 支持四麻 4 座 / 三麻 3 座对称复式牌山评测（含 `v2` 对 `v1` 跨代同桌）与首摸前 13 张配牌轮换 `AIVAT` 控制变量。
  - 提供 `mjai`（`stdio` / `TCP`）对局客户端、`riichi.dev` WebSocket 排位客户端、牌谱复盘 `janri review`（天凤 XML/JSON、雀魂 JSON、`mjai`，默认盲评，可选 `--omniscient-oracle`）及紧凑轨迹分布式采样 Worker。

---

## Workspace 模块结构

```mermaid
flowchart LR
    subgraph Base["1. 规则与特征层 (Pure Rust)"]
        direction TB
        SH["janri-shanten
            五进制向听表 · 高点法结算
            16 役种容量 DP & 15 档逆转表"]
        CO["janri-core
            多规则状态机 · mjai 编解码
            v1 (46 动作) & v2 (684 原子动作)"]
        OB["janri-obs
            v1 PublicObs · v2 39 实体 (cont 24)
            防牌山剧透 OracleHandsView"]
        SH --> CO --> OB
    end

    subgraph Brain["2. 网络与搜索层 (Dual Backend)"]
        direction TB
        NN["janri-nn
            v1 混合等变主干 · v2 FTT + RingHistory
            libtorch (BF16) | pure-cpu (FP32)"]
        SR["janri-search
            136 牌守恒 Gibbs 采样
            公开盲推演 & RingHistory::probe"]
        NN --> SR
    end

    subgraph App["3. 训练、评测与终端"]
        direction TB
        AR["janri-arena
            对称复式 AIVAT · PFSP 联盟
            紧凑轨迹分布式采样 Worker"]
        TR["janri-train
            v1: SL / MPO / KL-PPO
            v2: 序列 SL + 全动作 DR-VRPO"]
        CL["janri-cli (janri)
            bot · riichi-dev · review
            eval-duplicate · make-*-shards · train-*"]
        AR --> TR --> CL
    end

    OB --> NN
    SR --> AR
    SR --> CL
```

| Crate 路径 | 主要职责 | 运行时外部依赖 |
| :--- | :--- | :--- |
| `crates/janri-shanten` | 五进制向听查表、34-bit 进张掩码、高点法番符与包牌结算、`16` 类役种容量 DP 与 `15` 档逆转表 | 无（纯 Rust） |
| `crates/janri-core` | 多规则状态机（`Tenhou`, `MahjongSoul`, `riichi.dev`, `M-League`）、`V2RewardCond`、`v1`/`v2` 动作层、`mjai` 协议与牌谱校验 | 无 |
| `crates/janri-obs` | `v1` `PublicObs` / `HandsOnlyOracleObs`、`v2` `V2EntityObs`（`cells [39, 76]` + `cont [39, 24]`）、`table_obs[48]`、`V2OracleObs` 与 $S_3 / S_2$ 置换 | 无 |
| `crates/janri-nn` | `v1` / `v2` 权重读写与双后端计算图：`--features libtorch`（C++20 `BF16` 训练与推理）与 `--features pure-cpu`（纯 Rust 推理） | 可选 `libtorch` 或无 |
| `crates/janri-search` | 触发门控、136/108 牌守恒 Gibbs 采样、`v1` 公开盲推演与 `v2` `RingHistory::probe` 分支推演 | 无 |
| `crates/janri-arena` | 多线程自博弈采样、WebSocket 分布式 Worker（协议版本 `3`）、PFSP 历史联盟与对称复式 `AIVAT` 评测 | 随 `janri-nn` feature |
| `crates/janri-train` | `v1` 管线（`make-shards / train-v1-sl / train-v1-mpo / train-v1-ppo`）；`v2` 管线（可选 `make-v2-shards / train-v2-sl`，以及支持牌谱热启动或零牌谱从零直训的 `train-v2-vrpo`）、断点续训与 `janri soup` | `libtorch` |
| `crates/janri-cli` | 命令行入口 `janri`：`bot`、`riichi-dev`、`review`、`board`、`worker`、`verify-logs`、`eval-duplicate`、`train-*`、`soup` | 单二进制 |

---

## 快速上手

### 1. 编译

仅需推理（本地对局、`riichi.dev` 或牌谱复盘）时，编译无外部库依赖的 `pure-cpu` 版本：

```bash
cargo build --release -p janri-cli --no-default-features --features pure-cpu
./target/release/janri --help
```

需要 GPU 批量复式评测或训练时，启用 `libtorch` 后端：

```bash
export LIBTORCH=/path/to/libtorch
export LD_LIBRARY_PATH="${LIBTORCH}/lib:${LD_LIBRARY_PATH}"
cargo build --release -p janri-cli --features libtorch
```

### 2. 运行 `mjai` 对局 Bot (`stdio` / `TCP`)

> **模型权重**：`janri` 按 `.safetensors` 文件头自动选择 `v1` 或 `v2` 推理路径。Releases 已发布 `v1` 权重（`models/janri_v1_ppo.safetensors` 与 `models/janri_v1_offline.safetensors`）；`v2`（`v2_arch_version = 3`）权重仍在长程自博弈训练中，完成前可直接使用 `--weights models/janri_v1_ppo.safetensors`。

```bash
# stdio 模式
./target/release/janri bot \
  --weights models/janri_v1_ppo.safetensors \
  --ruleset tenhou-hanchan

# 开启盲后验搜索并以 TCP 服务模式监听
./target/release/janri bot \
  --weights models/janri_v2_soup.safetensors \
  --ruleset m-league \
  --search-worlds 32 \
  --tcp-listen 127.0.0.1:23500
```

### 3. 连接 `riichi.dev` 在线排位

```bash
export RIICHI_DEV_TOKEN="your_jwt_api_key_from_riichi_dev"

./target/release/janri riichi-dev \
  --weights models/janri_v1_ppo.safetensors \
  --ruleset riichi-dev-openskill \
  --validate-first \
  --auto-reconnect
```

### 4. 牌谱复盘与状态机校验

```bash
./target/release/janri review \
  --weights models/janri_v1_ppo.safetensors \
  --input sample_game.mjson.gz \
  --seat 0 \
  --format html \
  --output review_report.html

./target/release/janri verify-logs \
  --dir /path/to/tenhou/mjson \
  --limit 100000 \
  --threads 8
```

---

## 技术文档导航 (`mdBook`)

完整文档位于 [`docs/`](./docs/src/index.md)（可用 `mdbook serve docs` 本地预览）：

- **导论**：[Janri 技术概览与架构设计](./docs/src/index.md)
- **第一卷：快速开始与部署指南**
  - [安装与运行环境配置](./docs/src/getting-started/installation.md)
  - [`mjai` 标准协议对局 Bot 部署](./docs/src/getting-started/mjai-bot.md)
  - [`riichi.dev` 在线排位守护进程](./docs/src/getting-started/riichi-dev.md)
  - [牌谱复盘与恶手分析 CLI (`janri review`)](./docs/src/getting-started/reviewer-cli.md)
  - [从源码编译：`pure-cpu` 与 `libtorch` 双后端](./docs/src/getting-started/build-from-source.md)
- **第二卷：多规则麻将引擎与牌理算法 (`janri-core` & `janri-shanten`)**
  - [状态机：`v1` 46 维微状态与 `v2` 684 维原子动作层](./docs/src/engine/state-machine.md)
  - [五进制向听查表、16 役种容量 DP 与高点法结算](./docs/src/engine/shanten-and-scoring.md)
  - [多平台规则矩阵 (`Tenhou` / `Mahjong Soul` / `riichi.dev` / `M-League`)](./docs/src/engine/ruleset-matrix.md)
  - [100,000 局天凤牌谱验证与性能基准](./docs/src/engine/validation-and-benchmarks.md)
- **第三卷：特征规范、神经网络与盲后验搜索 (`janri-obs`, `janri-nn` & `janri-search`)**
  - [观测特征规范：`v1 PublicObs`、`v2` 39 实体与 `OracleHandsView`](./docs/src/architecture/observation-spec.md)
  - [`Janri v1`：花色置换等变混合骨干与四头输出](./docs/src/architecture/janri-v1.md)
  - [`Janri v2`：$S_3$ 等变 `FTT`、`RingHistory` 与 Dueling $Q_{\text{oracle}}$](./docs/src/architecture/janri-v2.md)
  - [选择性盲后验搜索 (`janri-search`)](./docs/src/architecture/blind-posterior-search.md)
- **第四卷：训练管线与优化算法 (`janri-train`)**
  - [`Janri v1` 四阶段训练管线](./docs/src/training/v1-pipeline.md)
  - [`Janri v2` 序列预训练、全动作 `VRPO` 与 `Muon` 优化](./docs/src/training/v2-rnad-dynamics.md)
  - [超参数规范总表](./docs/src/training/hyperparameters.md)
  - [端到端训练与复现操作手册](./docs/src/training/reproduction-guide.md)
  - [多显卡加速与紧凑轨迹分布式采样](./docs/src/training/distributed-multi-gpu.md)
- **第五卷：复式评测、不变量校验与模型卡 (`janri-arena`)**
  - [4 座对称复式牌山与无偏 `AIVAT` 评测方法](./docs/src/evaluation/duplicate-methodology.md)
  - [代际实力对比与多规则战术风格分析](./docs/src/evaluation/progression-and-styles.md)
  - [架构不变量单测与推理期消融方案](./docs/src/evaluation/ablations.md)
  - [发布权重模型卡与推理接口契约](./docs/src/evaluation/model-cards.md)

---

## 开源许可

`Janri` 基于 **[MIT License](./LICENSE)** 开源发布。
