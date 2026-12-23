# Janri — Pure-Rust & LibTorch Japanese Riichi Mahjong AI

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Rust Edition: 2024](https://img.shields.io/badge/Rust-2024_Edition-orange.svg)](./Cargo.toml)
[![Backend: LibTorch C++20 / Pure-CPU](https://img.shields.io/badge/Backend-LibTorch_BF16_%7C_Pure--Rust_CPU-success.svg)](./docs/src/getting-started/build-from-source.md)
[![Docs: docs.janri.org](https://img.shields.io/badge/Docs-docs.janri.org-blueviolet.svg)](https://docs.janri.org)

**文档站**：<https://docs.janri.org> ｜ **源码仓库**：<https://github.com/GrandDuke1106/Janri>

**Janri** 是一套以 `MIT` 协议开源的日本立直麻将（Japanese Riichi Mahjong）规则状态机、强化学习训练管线与在线对局客户端。项目由 8 个 Rust Crate 组成，神经网络模块同时提供直接调用 `<torch/torch.h>` 的 C++20 `libtorch` 后端（支持 `BF16` 混合精度训练与批量 GPU 推理）以及 `--features pure-cpu` 纯 Rust 推理后端（无外部动态库依赖）。单个 `janri` 可执行文件按 `.safetensors` 权重元数据自动识别并路由 **`Janri v1`** 与 **`Janri v2`** 两代网络架构。

---

## 核心架构概览

- **两代架构并存与自动路由 (`ModelGeneration::V1` & `ModelGeneration::V2`)**
  - **`Janri v1`（无状态 `46` 维动作架构，已发布权重）**：基于 `PublicObs`（`[96, 34] + [64]`），采用 12 层混合花色隔离卷积 `SuitCleanConv(k=5)`、`HonorMixer`、`35×35 QK-RMSNorm` 牌图注意力与 `SwiGLU` 主干（`d_model = 320`，`21.71M` 参数），通过 `at_kan_select` 路由独立 `kan_select_head` 处理多候选开杠微状态，完整保留 `make-shards -> train-v1-sl -> train-v1-mpo -> train-v1-ppo` 复现链路。
  - **`Janri v2`（有状态 `684` 维原子动作与 `FTT` 时序架构，支持四人麻将与三人麻将）**：
    - **动作与帧契约**：采用 `34 牌 × 20 动作族 + 4 全局 (PASS / KYUUSHU / KITA / NOOP) = 684` 单步原子动作空间（其中 `682: KITA` 为三麻拔北动作，四麻下恒掩码禁用），显式区分手切（`Tedashi`）与摸切（`Tsumogiri`）、一步原子立直以及消耗本家暗手红五的吃/碰副露；全场每次公开出牌、吃碰开杠、拔北及自身回合均推进一帧（对手暗摸不发帧），单小局总帧数不超过 `96`。
    - **四麻 / 三麻张量同构 (`num_players = 4 | 3`)**：三麻（`108` 张牌，去除 `2m..8m`、无吃牌、支持拔北与抢北、自摸损或丸取）完全复用与四麻一致的 `K = 39` 实体与 `684` 维输出张量形状（无需修改底层 C++ `FTT` 算子，三麻空间注意力对 `2m..8m` 与哑席位实体 `37` 施加列掩码），花色增广自动收缩为保持万子不动的筒/索 $S_2$ 置换，并支持通过 `--sanma --init-weights`（底层自动调用 `JanriWeights::adapt_4p_to_3p_sanma()`）从四麻基座热迁移初始化三麻权重。
    - **精确牌理 DP 与 `K = 39` 实体特征**：纯 Rust 实现扣除公开可见死牌的 `16` 类役种/役满缺牌距离 DP（`tile_struct[34][16]`，观测 DP 剔除绿一色以保持 $S_3$ 花色等变，真实和牌结算保留原版绿一色）、有效待牌活张数与 `15` 档顺位逆转番符表；编码为 `34` 种牌 + `4` 相对席位 + `1` 全局寄存器共 `K = 39` 个持久化实体，保留负分连续数值与同半庄跨小局对手统计画像。
    - **二维 `FTT` 主干与 `W = 128` 滑窗**：采用 `L = 6` 层对称 6 子层 Field-Time Transformer（`D = 512, FFN = 1536 ReLU²`，部署参数量 `48.15M`），结合 `W = 128` 环形 KV 缓存 `RingHistory`（完整覆盖整小局且支持零拷贝分支 `probe`）、多赛制 `AdaRMSNorm(Δw)` 条件归一化与闭环 `log(α)` 温度旋转编码，全网及 `684` 维输出头严格满足 $S_3$ 万/筒/索花色置换等变。
    - **全桌联合控制变量强化学习 (`VRPO + Q-boosting + TableValueHead + Muon`)**：训练期结合编译期防牌山剧透 `V2OracleHandsView`（`72×34 + 72` 容量感知 16 役种暗手 DP）驱动的独立 `6` 层 `OD = 512` 时空全桌中心化 Dueling $Q_{\text{oracle}}(s_t, a)$（`[684, 4_rel, 4_rank]`，完整训练态 `69.84M` 参数，部署剥离后 `48.15M` 参数），按先更新 Actor（`1 epoch × 16 macro-steps`、全轮 `N - 1` 标准差归一化、解析均匀 `KL` 锁温 QRE 与 $\kappa = 0.02$ 反向 `KL`）后更新 Critic（当轮新轨迹 + `8,192` 场 `~6 KB/半庄` 紧凑持久化回放池）执行同步 `table_tick` 全桌联合 `Q-boosting`（含同时鸣牌双重稳健反事实修正）、跨小局 $\lambda_{\text{kyoku}} = 0.25$ `TableValueHead` 低方差自举，以及真 IEEE `FP32` `Muon(match_rms_adamw, wd = 0.01)` + `AdamW(wd = 0.0)` 混合优化器。
- **盲后验搜索 (`janri-search`)、跨代复式 `AIVAT` 评测与多端部署 (`janri-cli`)**
  - 按策略熵、Top-2 概率差或 All-Last 分差阈值按需触发 136 张（四麻）/ 108 张（三麻）牌守恒后验世界采样，支持 `v1` 无状态 `PublicObs` 推演与 `v2` `RingHistory::probe` 零拷贝分支盲推演。
  - `eval-duplicate` 支持 `v1` 与 `v2` 四麻 4 座对称复式牌山对打及 `v2` 三麻 3 座对称复式牌山对打，并内置首摸前 13 张配牌轮换无偏 `AIVAT` 控制变量。
  - 提供标准 `mjai`（`stdio` / `TCP`）对局客户端、`riichi.dev` WebSocket 排位客户端、多格式牌谱复盘工具 `janri review`（支持四麻与三麻牌谱，默认纯盲推理，可选 `--omniscient-oracle` 上帝诊断）以及紧凑轨迹（`< 2 KB/半庄`）分布式采样 Worker。

---

## Workspace 模块结构

```mermaid
flowchart LR
    subgraph Base["1. 规则与特征层 (Pure Rust)"]
        direction TB
        SH["janri-shanten
            Base-5 向听表 · 高点法结算
            16 役种容量 DP & 15 档逆转表"]
        CO["janri-core
            多规则状态机 · mjai 编解码
            v1 (46 动作) & v2 (684 原子动作)"]
        OB["janri-obs
            v1 PublicObs · v2 39 实体特征
            防牌山剧透 OracleHandsView"]
        SH --> CO --> OB
    end

    subgraph Brain["2. 网络与搜索层 (Dual Backend)"]
        direction TB
        NN["janri-nn
            v1 混合等变主干 · v2 FTT + RingHistory
            libtorch (BF16) | pure-cpu (FP32)"]
        SR["janri-search
            136 牌守恒后验采样
            公开盲推演 & RingHistory::probe"]
        NN --> SR
    end

    subgraph App["3. 训练、评测与终端"]
        direction TB
        AR["janri-arena
            跨代 4 座复式 AIVAT · PFSP 联盟
            紧凑轨迹分布式采样 Worker"]
        TR["janri-train
            v1: SL / MPO / KL-PPO
            v2: 序列 SL / 蒸馏 + Soft-VRPO"]
        CL["janri-cli (janri)
            bot · riichi-dev · review
            eval-duplicate · make-*-shards · train-*"]
        AR --> TR --> CL
    end

    OB --> NN
    SR --> AR
    SR --> CL
```

| Crate 路径 | 主要职责 | 运行时外部库依赖 |
| :--- | :--- | :--- |
| `crates/janri-shanten` | 五进制向听查表、34-bit 进张掩码、高点法番符/包牌结算、`v2` 16 类役种容量 DP 与 15 档逆转表 | 无（纯 Rust） |
| `crates/janri-core` | 多规则状态机（`Tenhou`, `MahjongSoul`, `riichi.dev`, `M-League`）、`v1` 46 维与 `v2` 684 维动作层、`mjai` 协议与 100k 牌谱校验 | 无 |
| `crates/janri-obs` | `v1` `PublicObs` / `HandsOnlyOracleObs`、`v2` `K = 39` 实体特征 `V2EntityObs`、无手牌记分牌 `table_obs`、容量感知防剧透 `V2OracleObs` 与 $S_3 / S_2$ 置换变换 | 无 |
| `crates/janri-nn` | `v1` / `v2` 权重读写与双后端计算图：`--features libtorch`（C++20 `BF16` 训练与推理）与 `--features pure-cpu`（纯 Rust 推理） | 可选 `libtorch` 或纯 Rust |
| `crates/janri-search` | 选择性触发门控、136 牌守恒 + `AuxHidden` 后验采样、`v1` 公开盲推演与 `v2` `RingHistory::probe` 分支推演 | 无 |
| `crates/janri-arena` | 多线程自博弈与在线蒸馏采样、`< 12 KB/局` 紧凑轨迹 WebSocket 分布式 Worker、PFSP 历史联盟与跨代 4 座复式 `AIVAT` 评测 | 随 `janri-nn` feature |
| `crates/janri-train` | `v1` 四阶段管线（`make-shards / v1_sl / v1_mpo / v1_ppo`）；`v2` 牌谱序列分片与多卡预训练（`make-v2-shards / train-v2-sl`）、在线序列蒸馏、`Soft-VRPO + TableValueHead + Muon/AdamW`、断点续训与 `Model Soup` | `libtorch` |
| `crates/janri-cli` | 命令行入口 `janri`：`bot`、`riichi-dev`、`review`、`board`、`worker`、`verify-logs`、`eval-duplicate`、`train-*`、`soup` | 单二进制 |

---

## 快速上手

### 1. 编译 `janri`

仅需推理（本地对局、`riichi.dev` 守护进程或牌谱复盘）时，可直接编译无外部动态库依赖的纯 Rust 版本：

```bash
cargo build --release -p janri-cli --no-default-features --features pure-cpu
./target/release/janri --help
```

需要运行 GPU 批量复式评测或 `v1` / `v2` 模型训练时，启用 `libtorch` 后端：

```bash
export LIBTORCH=/path/to/libtorch
export LD_LIBRARY_PATH="${LIBTORCH}/lib:${LD_LIBRARY_PATH}"
cargo build --release -p janri-cli --features libtorch
```

### 2. 运行 `mjai` 对局 Bot (`stdio` / `TCP`)

> **模型权重说明**：`janri` 根据 `.safetensors` 文件头中的架构元数据自动路由 `v1` 或 `v2` 推理引擎。仓库 Releases 已发布 `v1` 权重（`models/janri_v1_ppo.safetensors` 与 `models/janri_v1_offline.safetensors`）；新版 `v2` 权重（`janri_v2_ftt.safetensors` / `janri_v2_soup.safetensors`）正在基于 `FTT + Soft-VRPO + Muon` 管线训练中，训练完成前可直接使用 `--weights models/janri_v1_ppo.safetensors`。

```bash
# 默认 stdio 行流模式（兼容标准 mjai 调度器）
./target/release/janri bot \
  --weights models/janri_v1_ppo.safetensors \
  --ruleset tenhou-hanchan

# 开启盲后验搜索并以 TCP 服务模式监听本地端口
./target/release/janri bot \
  --weights models/janri_v2_soup.safetensors \
  --ruleset m-league \
  --search-worlds 32 \
  --tcp-listen 127.0.0.1:23500
```

### 3. 连接 `riichi.dev` 在线排位 (`janri riichi-dev`)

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
# 对天凤 / 雀魂 / mjai 牌谱生成 HTML 复盘报告
./target/release/janri review \
  --weights models/janri_v1_ppo.safetensors \
  --input sample_game.mjson.gz \
  --seat 0 \
  --format html \
  --output review_report.html

# 在本地天凤牌谱目录上校验状态机合法掩码与点数结算
./target/release/janri verify-logs \
  --dir /path/to/tenhou/mjson \
  --limit 100000 \
  --threads 8
```

---

## 技术文档导航 (`mdBook`)

完整技术文档位于 [`docs/`](./docs/src/index.md) 目录（可通过 `mdbook serve docs` 本地查看）：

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
  - [观测特征规范：`v1 PublicObs`、`v2` 39 实体表征与 `OracleHandsView`](./docs/src/architecture/observation-spec.md)
  - [`Janri v1`：花色置换等变混合骨干与四头输出](./docs/src/architecture/janri-v1.md)
  - [`Janri v2`：$S_3$ 等变二维 `FTT`、`RingHistory` 与 Dueling $Q_{\text{oracle}}$](./docs/src/architecture/janri-v2.md)
  - [选择性盲后验搜索 (`janri-search`)](./docs/src/architecture/blind-posterior-search.md)
- **第四卷：训练管线与优化算法 (`janri-train`)**
  - [`Janri v1` 四阶段训练管线](./docs/src/training/v1-pipeline.md)
  - [`Janri v2` 序列预训练、`Soft-VRPO` 与 `Muon` 优化](./docs/src/training/v2-rnad-dynamics.md)
  - [超参数规范总表](./docs/src/training/hyperparameters.md)
  - [端到端训练与复现操作手册](./docs/src/training/reproduction-guide.md)
  - [多显卡加速与紧凑轨迹分布式采样](./docs/src/training/distributed-multi-gpu.md)
- **第五卷：复式评测、不变量校验与模型卡 (`janri-arena`)**
  - [4 座对称复式牌山与无偏 `AIVAT` 评测方法](./docs/src/evaluation/duplicate-methodology.md)
  - [代际实力对比与多规则战术风格分析](./docs/src/evaluation/progression-and-styles.md)
  - [架构不变量单测与推理期消融方案](./docs/src/evaluation/ablations.md)
  - [发布权重模型卡与推理接口契约](./docs/src/evaluation/model-cards.md)

---

## 开源许可 (License)

`Janri` 基于 **[MIT License](./LICENSE)** 开源发布。
