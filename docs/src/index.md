# Janri 技术概览与架构设计

**Janri** 是一个以 `MIT` 协议开源的日本立直麻将规则引擎、强化学习训练框架与在线对局系统。从五进制向听查表、16 役种容量 DP、多平台状态机、特征编码器，到 C++20 `libtorch` `BF16` 混合精度算子、纯 Rust CPU 推理后端、分布式采样器与 `riichi.dev` 排位客户端，全部由 8 个 Rust Crate 实现。

---

## 核心设计

立直麻将是四人非完美信息零和博弈，具有高摸牌方差、非线性顺位与素点收益，以及万/筒/索三花色 $S_3$ 置换对称性。项目围绕这些特征做了以下设计：

### 1. 双代模型并存与双后端执行 (`v1` & `v2`, `libtorch` & `pure-cpu`)
- **自动路由**：同一个 `janri` 二进制通过 `.safetensors` 文件头元数据自动选择后端路径：
  1. **`Janri v1` (`ModelGeneration::V1`, `21.71M` 参数)**：无状态 `PublicObs`（`[96, 34] + [64]`）输入、`46` 维动作与 12 层混合卷积-注意力网络，保留已发布权重推理与四阶段复现管线。
  2. **`Janri v2` (`ModelGeneration::V2`, `v2_arch_version = 3`, 部署 `48.17M` / 训练 `69.91M` 参数)**：有状态 `684` 维原子动作、`K = 39` 实体特征（`cells [39, 76]` + `cont [39, 24]`）、6 层二维 Field-Time Transformer（`FTT`, `D = 512`）Actor、独立 6 层全桌中心化 `Q_oracle` Critic（`OD = 512`）以及 `W = 128` 环形 KV 缓存 `RingHistory`。通过 `ModelConfig.num_players`（`4` 或 `3`）在不改张量形状的前提下同时支持四麻（`136` 张牌）与三麻（`108` 张牌，槽位 `682` 为 `V2Action::KITA`，空间注意力屏蔽 `2m..8m` 和哑席位实体 `37`）。
- **双计算后端**：
  1. **`--features libtorch`**：C++20 FFI 调用 PyTorch `scaled_dot_product_attention`、自适应激活重计算与 `BF16` 矩阵乘，用于训练与 GPU 批量评测。
  2. **`--features pure-cpu`**：纯 Rust 前向实现，不依赖 `libtorch.so` 或 CUDA，与 `libtorch` `FP32` 输出误差为 `v1 < 1e-5`、`v2 < 1e-4`。

### 2. 花色置换等变性 ($S_3$ / $S_2$)
万（`0..9`）、筒（`9..18`）、索（`18..27`）在规则与收益上具有 $S_3$ 对称性（真实和牌结算 `janri-core` 保留绿一色役满，仅在 `v2` 的 `16` 类观测距离 DP 中不单列绿一色分支，以维持观测等变）：
- `v1` 使用花色隔离卷积 `SuitCleanConv(k=5)`、`HonorMixer` 与共享序数嵌入。
- `v2` 在 `K = 39` 实体上对 `0..27` 数牌共享 `1..9` 序数键嵌入，席位特征不写花色编号（染手倾向投影在对应数牌实体行），`39×39` 空间注意力注入 `70` 桶相对结构偏置，并通过 `[34, 20]` 共享牌头与 `[4]` 全局头输出 `684` 维 logits。单测验证四麻 $S_3$ 与三麻筒/索 $S_2$ 多步 `RingHistory` 置换误差均 `< 1e-5`。

### 3. 解耦 5 列价值头与防牌山剧透 `Q_oracle`
- **顺位与素点分离**：`Janri v2` 的 `pub_value`、`TableValueHead` 与 `Q_oracle` 统一输出 `5` 列：前 `4` 列为纯顺位零和概率残差（$p_{s,r} - 1/P$），第 `5` 列为席位中心化素点差（$(S_s - \bar{S}) / 10\,000$）。任意赛制 `(w, κ)` 的标量效用由 $U_{w,\kappa}(v_5) = \sum_{r=0}^{P-1} w_r v_5[r] + \kappa v_5[4]$ 合成，并用含顺位-素点协方差（$\rho_P = 0.90$）的 $\mathrm{rms}_{\text{total}}(w, \kappa, P)$ 归一化。
- **物理隔绝牌山**：训练期 Critic 借用 `OracleHandsView<'a>`（`v1`）与 `V2OracleHandsView<'a>`（`v2`），结构体不持有 `Wall` 引用，仅读对手暗手、副露、振听与公开死牌计数。`v2` 的独立 6 层 `Q_oracle` 输出 `[684, 4_rel, 5]` 并采用与策略无关的合法动作均匀均值 Dueling 中心化；导出部署权重时剥离 `ftt.q_oracle.*`（保留 `ftt.critic_cond.*` 供 `pub_value` 与 `TableValueHead` 使用）。

### 4. 全 `684` 动作双重鲁棒 `VRPO` 与 `Muon + AdamW`
- **双阶段训练**：Stage 1 `train-v2-sl` 在凤凰牌谱 `.jv2shard` 上预训练 `FTT` 与 `Q_oracle`；Stage 2 `train-v2-vrpo` 先冻结 Actor 预热 Critic（Stage B，默认 `48` 轮），再进入四赛制 + Dirichlet 联合自博弈与 `20%` PFSP 历史快照联赛池训练（Stage C）。
- **低方差梯度与回溯**：Step 1 使用全 `684` 动作双重鲁棒逐帧多温度 QRE 梯度，主项对当前所有合法动作同时求期望梯度，残差项纠正 `Q_oracle` 近似误差，并由仅依赖公开观测 $o_t$ 的 Pearson $\chi^2 \le 0.015$ 门控控制信赖域。整半庄回溯取 `lambda_kyoku = 1.0`、`gae_lambda = 0.99`。Step 2 在当轮新局与 `1,024` 场紧凑回放池（`JV2CRPL3`）上更新 Critic。
- **混合优化器**：禁用 `TF32` 的 IEEE `FP32` `Muon(match_rms_adamw, wd = 0.01)` 仅更新 Actor 6 层内部 `72` 个二维矩阵与 `Q_oracle` 6 层内部 `36` 个二维矩阵（`QKV` 按子块正交化）；嵌入、归一化、偏置、条件层与全部读出头使用 `AdamW(wd = 0.0)`，Actor 与 Critic 各自独立按范数 `1.0` 裁剪。

---

## 系统数据流

```mermaid
flowchart LR
    subgraph Env["1. 规则与观测层"]
        direction TB
        KS["KyokuState 多平台状态机
            Tenhou · Majsoul · riichi.dev · M-League"]
        O1["v1: PublicObs [96,34]+[64]
            46 维动作 & 二步微状态"]
        O2["v2: V2EntityObs (K=39, ≤96 帧/局)
            cells [39,76] + cont [39,24] & 684 动作"]
        OR["OracleHandsView (仅训练期)
            三家暗手与振听 · 无 Wall 引用"]
        KS --> O1
        KS --> O2
        KS -. "防牌山剧透借用" .-> OR
    end

    subgraph Net["2. 等变网络与时序缓存 (janri-nn)"]
        direction TB
        N1["ModelGeneration::V1 (21.71M)
            12 层 SuitCleanConv + 35×35 Attn"]
        N2["ModelGeneration::V2 (48.17M 部署)
            6 层二维 FTT (D=512) + W=128 RingHistory
            cond_in[6] AdaRMSNorm + Multi-α QRE 旋转"]
        CR["独立训练 Critic: 6 层 OD=512 Q_oracle[684][4][5]
            & ftt.critic_cond 驱动 pub_value / TableValueHead"]
        O2 --> CR
    end

    subgraph Out["3. 搜索、评测与终端"]
        direction TB
        PS["janri-search 盲后验推演
            136/108 牌守恒 Gibbs & RingHistory::probe"]
        EV["janri-arena 对称复式 AIVAT
            & 紧凑轨迹分布式采样"]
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

## 规格与基准速查

| 维度 | 指标项 | 当前取值 |
| :--- | :--- | :--- |
| **状态机校验** | 天凤凤凰桌半庄 (`00a9`) 重放 | `100,000` 半庄 / `1,059,491` 小局 / `65,022,658` 步，`0` 掩码误差、`0` 点数偏差 |
| **底层原语耗时** | `janri-shanten` & `janri-core` (`9950X3D`) | 向听 `~41 ns` / 34-bit 进张 `~216 ns` / 高点法结算 `~128 ns` / 状态步进 `~2.34 µs` |
| **`Janri v1` 规格** | 无状态混合等变骨干 | `L = 12, d_model = 320`，`46` 维动作，`21,711,875` 参数 (`21.71M`, `278` 张量) |
| **`Janri v2` 规格** | 有状态二维 `FTT` + `RingHistory` | `L = 6, D = 512, FFN = 1536 ReLU², W = 128, K = 39, cont = 24`，`684` 维动作；部署 `48,167,795` (`48.17M`, `198` 张量)，含 `Q_oracle` 为 `69,914,616` (`69.91M`, `311` 张量) |
| **多赛制条件 `(w, κ)`** | `V2RewardCond` (`cond_in[6]`) | 四麻：天凤 `(2.0,1.0,0.0,-3.0), κ=0`、雀魂 `(1.80,0.95,0.15,-2.90), κ=0.12`、`riichi.dev` `(1.5,0.5,-0.5,-1.5), κ=0`、`M-League` `(2.25,0.25,-0.75,-1.75), κ=0.50`；三麻：天凤三麻 `(1.80,0.45,-2.25,0)`、雀魂三麻 `(1.65,0.45,-2.10,0)`、`sanma-openskill` `(1.5,0,-1.5,0)` |
| **双后端误差** | `libtorch` (`FP32`) vs `pure-cpu` | `v1 < 1e-5`；`v2` 序列与 `RingHistory` `< 1e-4` |
| **分布式协议** | `DISTRIBUTED_PROTOCOL_VERSION = 3` | 仅传牌山种子、`V2RewardCond`、`α`、`u16` 动作流与 `old_log_prob`（`< 2 KB/半庄`） |

---

## 参考资料

- **Field-Time Transformer 与原子动作牌理表征**：`FTT`（*arXiv:2611.35759*）与 `Mikiri`（MIT License）；
- **VRPO 与 Q-boosting**：*Variance-Reduced Policy Optimization*（*arXiv:2605.19235*, *NeurIPS 2026*）；
- **Muon 优化器**：Jordan et al. (2024)；
- **MPO（用于 `Janri v1` 离线阶段）**：Abdolmaleki et al. (*ICLR*, 2018)；
- **非对称暗手 Critic 与 PFSP 联盟**：*AlphaStar* (*Nature*, 2019)、*Suphx* (2020)；
- **条件归一化、模型汤与评测**：*DiT* (*ICCV*, 2023)、*Greedy Model Soups* (*ICML*, 2022)、*AIVAT* (*AAAI*, 2018)；
- **不完美信息博弈搜索**：Frank & Basin (*AI*, 1998)、*ReBeL* (*NeurIPS*, 2020)。

---

## 阅读路线

1. **部署 Bot、接入 `riichi.dev` 或复盘牌谱**：阅读 [第一卷：快速开始与部署指南](./getting-started/installation.md)。
2. **了解状态机、向听查表、16 役种 DP 与平台规则**：阅读 [第二卷：多规则麻将引擎与牌理算法](./engine/state-machine.md)。
3. **了解 `K = 39` 实体特征、`FTT` 架构与盲后验搜索**：阅读 [第三卷：特征规范、神经网络与盲后验搜索](./architecture/observation-spec.md)。
4. **复现 `v1` / `v2` 训练与复式评测**：阅读 [第四卷：训练管线与优化算法](./training/v1-pipeline.md) 与 [第五卷：复式评测、不变量校验与模型卡](./evaluation/duplicate-methodology.md)。
