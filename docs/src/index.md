# Janri 技术概览与架构设计

**Janri** 是一个以 `MIT` 协议开源的日本立直麻将（Japanese Riichi Mahjong）规则引擎、强化学习训练框架与在线对局系统。从底层的五进制向听查表与容量感知役种 DP、多平台麻将状态机、栈内联特征编码器，到直接桥接 C++20 `<torch/torch.h>` 的 `BF16` 混合精度神经网络算子、零外部动态库依赖的纯 Rust CPU 推理后端、分布式紧凑轨迹采样器以及 `riichi.dev` 在线排位客户端，均由 8 个模块化 Rust Crate 实现。

---

## 核心设计要点

立直麻将是典型的四人非完美信息零和博弈，具有较高的摸牌随机方差、非线性的终局顺位收益结构（All-Last 逆转、西入、击飞、头跳或同分平分马点），以及明确的组合对称结构（万/筒/索三花色 $S_3$ 置换对称性、同花色顺子邻接与异花色三色同顺关系）。围绕这些领域特性，`Janri` 采用以下工程设计：

### 1. 单二进制双代架构并存与双后端执行 (`v1` & `v2`, `libtorch` & `pure-cpu`)
- **双代模型自动路由**：同一套可执行文件 `janri` 通过读取 `.safetensors` 元数据中的架构标识自动选择执行路径：
  1. **`Janri v1` (`ModelGeneration::V1`, `21.71M` 参数)**：无状态 `PublicObs`（`[96, 34] + [64]`）输入、`46` 维动作空间与 12 层混合卷积-注意力网络，完整保留已发布权重的推理与四阶段复现管线；
  2. **`Janri v2` (`ModelGeneration::V2`, `v2_arch_version = 2`, 部署版 `48.15M` 参数 / 训练态 `69.84M` 参数)**：有状态 `684` 维单步原子动作空间、`K = 39` 持久化实体特征、6 层二维 Field-Time Transformer（`FTT`, `D = 512`）Actor、独立 6 层全宽全桌中心化 `Q_oracle` Critic（`OD = 512`）与 `W = 128` 环形时序缓存 `RingHistory`；通过 `ModelConfig.num_players`（`4` 或 `3`）在不改动 C++ 算子张量形状的前提下同时支持四人麻将（`136` 张牌）与三人麻将（`108` 张牌，槽位 `682` 对应拔北动作 `V2Action::KITA`，死牌 `2m..8m` 与第 4 相对席位实体 `37` 施加空间列掩码）。
- **双计算后端**：
  1. **`--features libtorch`**：通过 C++20 FFI 调用 PyTorch 原生 `scaled_dot_product_attention`、逐块激活重计算（Per-Block Gradient Checkpointing）与 `BF16` 矩阵乘，用于模型训练与 GPU 批量评测；
  2. **`--features pure-cpu`**：100% 纯安全 Rust 前向实现，不依赖 `libtorch.so` 或 CUDA，与 `libtorch` `FP32` 前向输出的逐头数值误差：`v1 < 1e-5`、`v2 < 1e-4`。

### 2. 端到端 $S_3$ 花色置换硬等变性
万子（`0..9`）、筒子（`9..18`）、索子（`18..27`）在麻将规则与收益下具有对称群 $S_3$ 置换对称性（注：真实和牌结算 `janri-core` 完整保留绿一色役满判定，仅在 `v2` 的 `16` 类观测距离 DP 中不单列绿一色分支，以确保输入观测 100% 满足 $S_3$ 等变）：
- `v1` 采用三花色隔离卷积 `SuitCleanConv(k=5)`、字牌 `HonorMixer` 与共享序数嵌入；
- `v2` 在 `K = 39` 实体（`34` 种牌 + `4` 相对席位 + `1` 全局寄存器）上对 `0..27` 数牌共享 `1..9` 序数键嵌入（严禁在 4 个席位实体中写入具体花色编号，对手染手倾向直接投射在对应数牌实体行上），在 `39×39` 空间注意力中注入同花色有向序数差 `[-8..+8]` 与异花色同数字（三色）结构偏置，并通过 `[34, 20]` 共享牌动作读出头 + `[4]` 全局读出头输出 `684` 维动作 logits。单元测试验证多步 `RingHistory` 推进下的四麻全网 $S_3$ 置换误差与三麻筒/索 $S_2$ 置换误差均 `< 1e-5`。

### 3. 编译期防牌山剧透的非对称全桌中心化 Critic (`V2OracleHandsView<'a>`)
在麻将强化学习中，若向训练期 Critic 暴露未摸牌山 `Wall`、岭上牌或未翻开里宝牌，一旦桌面发生吃、碰或大明杠改变摸牌模 4 相位，价值目标会产生无法由公开策略解释的跳变噪声。
- `janri-obs` 定义受限借用视图 `OracleHandsView<'a>`（`v1`）与容量感知 `V2OracleHandsView<'a>`（`v2`），结构体物理上不持有任何指向 `Wall` 的引用，仅读取活跃对手当前的暗手 `HandCounts`、副露、振听状态 `FuritenState` 与公开死牌计数 `public_dead_counts`。
- 在 `Janri v2` 中，完全独立无参数共享的 6 层 `OD = 512` 3 子层时空 FTT 中心化 Critic 直接融合独立公开实体嵌入与 `72×34 + 72` 容量感知 16 役种暗手特征 `V2OracleObs`，输出活跃席位与顺位双向零和、策略加权 Dueling 中心化的全桌动作价值 $Q_{\text{oracle}}(s_t, a) \in \mathbb{R}^{684 \times 4_{\text{rel}} \times 4_{\text{rank}}}$；导出部署权重时自动零残留剥离 `ftt.q_oracle.*` 参数。

### 4. 全桌联合 `Q-boosting` 回溯与混合正交化优化 (`VRPO + Q-boosting + TableValueHead + Muon`)
- **先更 Actor、后更 Critic 的全桌联合 `VRPO`**：每轮 `100%` 4 席位纯当前策略自博弈采样后，**Step 1 先在更新前旧 $Q_{\text{oracle}}$ 与 $\pi_{\text{old}}$ 下**按同步 `table_tick` 计算全桌无偏 `Q-boosting` 优势（多人同巡鸣牌窗口采用双重稳健反事实基线 $\bar{\rho} = 4.0$），以全轮 `N - 1` 标准差 $\sigma_{\text{epoch}}$ 标准化并结合解析均匀 `KL`（锁定天凤 `0.120 pt_7d/nat` 物理 QRE 温度）与 $\kappa = 0.02$ 反向 `KL` 更新 `1` 轮 Actor（`16` 宏步）；**Step 2 再在最新 $\pi_{\text{new}}$ 下**对当轮新轨迹与 `8,192` 场紧凑整半庄回放池（`~6 KB/半庄`，断点持久化）更新 `2` 遍 Critic；
- **跨小局 `TableValueHead` 低方差自举**：在局间洗牌边界评估严格无手牌的 `48` 维局首记分牌势函数 `TableValueHead`，经行、列双零和中心化后以默认 $1 - \lambda_{\text{kyoku}} = 0.75$（$\lambda_{\text{kyoku}} = 0.25$）权重滤除下局洗牌运气方差；
- **Actor / Critic 永远独立裁剪的真 `FP32 Muon + AdamW` 参数分组**：禁用 `TF32` 的 IEEE `FP32` `Muon(match_rms_adamw, wd = 0.01)` 仅作用于 Actor 6 层内部 `72` 个二维矩阵与 `Q_oracle` 6 层内部 `36` 个二维矩阵（拼接 `QKV` 按子块独立正交化）；所有嵌入层、一维归一化/偏置、条件调制层及包括动作读出头在内的全部读出头统一由 `AdamW(wd = 0.0)` 更新，Actor 与 Critic 梯度范数永远各自独立裁剪至 `1.0`。

---

## 系统数据流概览 (`Janri v1` & `Janri v2`)

```mermaid
flowchart LR
    subgraph Env["1. 规则与观测层"]
        direction TB
        KS["KyokuState 多平台状态机
            Tenhou · Majsoul · riichi.dev · M-League"]
        O1["v1: PublicObs [96,34]+[64]
            46 维动作 & 二步微状态"]
        O2["v2: V2EntityObs (K=39, ≤96 帧/局)
            16 役种容量 DP & 684 原子动作"]
        OR["OracleHandsView (仅训练期)
            三家暗手与振听 · 编译期隔绝牌山"]
        KS --> O1
        KS --> O2
        KS -. "防牌山剧透借用" .-> OR
    end

    subgraph Net["2. 等变网络与时序缓存 (janri-nn)"]
        direction TB
        N1["ModelGeneration::V1 (21.71M)
            12 层 SuitCleanConv + 35×35 Attn"]
        N2["ModelGeneration::V2 (48.15M 部署)
            6 层二维 FTT (D=512) + W=128 RingHistory
            AdaRMSNorm(Δw) + log(α) 温度旋转"]
        CR["独立训练 Critic: 6 层 OD=512 Q_oracle[684][4][4]
            & 跨小局无手牌 TableValueHead"]
        O2 --> CR
    end

    subgraph Out["3. 搜索、评测与终端"]
        direction TB
        PS["janri-search 盲后验推演
            136 牌守恒采样 & RingHistory::probe"]
        EV["janri-arena 跨代复式 AIVAT
            & <12 KB/局 分布式采样"]
        CL["janri bot | riichi-dev | review
            train-v1-* | train-v2-sl | train-v2-vrpo"]
        PS --> CL
        EV --> CL
    end

    O1 --> N1 --> PS
    O2 --> N2 --> PS
    OR -.-> CR --> EV
    N1 --> EV
    N2 --> EV
```

---

## 工程规格与实测基准速查

| 维度 | 指标项 | 规格与实测数据 |
| :--- | :--- | :--- |
| **状态机校验** | 天凤凤凰桌半庄 (`00a9`) 全量重放 | `100,000` 半庄 / `1,059,491` 小局 / `65,022,658` 步决策，`0` 掩码误差、`0` 点数偏差 |
| **底层原语耗时** | `janri-shanten` & `janri-core` (`9950X3D`) | 向听查询 `~41 ns` / 34-bit 进张 `~216 ns` / 高点法结算 `~128 ns` / 状态步进 `~2.34 µs` |
| **`Janri v1` 规格** | 无状态混合等变骨干 | `L = 12, d_model = 320`，`46` 维动作，总参数量 `21,711,875` (`21.71M`) |
| **`Janri v2` 规格** | 有状态二维 `FTT` + `RingHistory` | `L = 6, D = 512, FFN = 1536 ReLU², W = 128, K = 39`，`684` 维原子动作（四麻/三麻同构）；部署参数 `48,154,545` (`48.15M`, `197` 张量)，含独立 6 层 `Q_oracle` 为 `69,839,253` (`69.84M`, `310` 张量) |
| **多规则条件化** | `AdaRMSNorm(x, Δw)` 单权重支持赛制 | 四麻：天凤 `(2,1,0,-3)`、雀魂 `(1.80,0.95,0.15,-2.90)`、`riichi.dev` `(1.5,0.5,-0.5,-1.5)`、`M-League` `(2.5,0.5,-0.5,-2.5)`；三麻：天凤三麻 `(1.80,0.45,-2.25,0)`、雀魂三麻 `(1.65,0.45,-2.10,0)`、`sanma-openskill` `(1.5,0,-1.5,0)` |
| **双后端一致性** | `libtorch` (`FP32`) vs `pure-cpu` 前向对齐 | `v1` 全头最大绝对误差 `< 1e-5`；`v2` 序列与增量 `RingHistory` 最大绝对误差 `< 1e-4` |
| **分布式通信开销** | `v2` 紧凑自博弈轨迹回传包 | 仅传牌山种子、`α`、`u16` 动作流与 `old_log_prob`，实测 `< 2 KB/半庄`（无展开观测张量传输） |

---

## 算法参考与学术文献

`Janri` 的网络模块与强化学习管线基于以下公开文献与开源参考构建：

- **二维 Field-Time Transformer 与原子动作牌理表征**：参考 `FTT`（*arXiv:2611.35759*）与 `Mikiri`（MIT License）的实体-时间分解注意力、原子立直/红五副露动作定义及容量感知役种距离 DP，并在此基础上补充了负分无损连续编码、严格去花色编号的 $S_3$ 硬等变注意力偏置、单小局 `W = 128` 零截断滑窗以及跨小局 `TableValueHead`；
- **方差缩减策略优化 (`VRPO`)**：参考 *VRPO* (*NeurIPS 2026*) 的动作依赖控制变量多步回溯估计器，结合策略加权零均值 Dueling $Q_{\text{oracle}}$ 与闭环温度 $\alpha$ QRE 正则项构成无偏 `Soft-VRPO`；
- **正交化矩阵动量优化器 (`Muon`)**：Jordan et al. (2024)，对 FTT 内部二维权重动量执行 5 步 Newton-Schulz 正交化迭代（拼接 `QKV` 按子矩阵分块正交化）；
- **最大后验策略优化 (`MPO`)**：Abdolmaleki et al., *"Maximum a Posteriori Policy Optimisation"* (*ICLR*, 2018)，用于 `Janri v1` 离线阶段基于收缩优势头的策略倾斜投影；
- **非对称暗手 Critic 与 PFSP 历史对手池**：Vinyals et al., *"Grandmaster level in StarCraft II using multi-agent reinforcement learning"* (*AlphaStar*, *Nature*, 2019) 与 Li et al., *"Suphx: Mastering Mahjong with Deep Reinforcement Learning"* (2020)；
- **零初始化自适应条件归一化 (`AdaLN-Zero` $\to$ `AdaRMSNorm`)**：Peebles & Xie, *"Scalable Diffusion Models with Transformers"* (*DiT*, *ICCV*, 2023)；
- **贪心模型汤 (`Greedy Model Soups`) 与多智能体降方差评测 (`AIVAT`)**：Wortsman et al. (*ICML*, 2022) 与 Burch et al. (*AAAI*, 2018)；
- **不完美信息博弈搜索防策略融合 (`Strategy Fusion Avoidance`)**：Frank & Basin (*Artificial Intelligence*, 1998) 与 Brown et al. (*ReBeL*, *NeurIPS*, 2020)。

---

## 阅读路线建议

1. **运行对局 Bot、接入 `riichi.dev` 或使用牌谱复盘工具**：阅读 **[第一卷：快速开始与部署指南](./getting-started/installation.md)**。
2. **了解麻将状态机、`46` / `684` 动作层、向听查表与 `16` 役种容量 DP**：阅读 **[第二卷：多规则麻将引擎与牌理算法](./engine/state-machine.md)**。
3. **了解 `K = 39` 实体特征、$S_3$ 等变 `FTT + RingHistory` 架构与盲后验搜索**：阅读 **[第三卷：特征规范、神经网络与盲后验搜索](./architecture/observation-spec.md)**。
4. **复现 `v1` 训练或 `v2` 序列预训练 + `Soft-VRPO + Muon` 多卡训练**：阅读 **[第四卷：训练管线与优化算法](./training/v1-pipeline.md)** 与 **[第五卷：复式评测、不变量校验与模型卡](./evaluation/duplicate-methodology.md)**。
