# 超参数规范总表

本页汇总 `Janri v1`、`Janri v2`（`FTT + Soft-VRPO + Muon`）以及 `janri-search` 盲后验搜索的核心结构参数与训练超参数。

---

## 1. `Janri v2` 网络结构与混合优化器规格 (`ModelGeneration::V2`)

| 参数名称 | 取值 | 说明 |
| :--- | :---: | :--- |
| `num_entities` ($K$) | `39` | `34` 种牌实体 + `4` 相对席位实体 + `1` 全局寄存器实体 |
| `entity_obs_shape` (`V2EntityObs`) | `cells [39, 76] i16` + `cont [39, 16] f32` + `alpha` | 含 `16` 类容量感知役种 DP、`15` 档有符号逆转表、负分连续分差与跨局风格画像 |
| `num_layers` ($L$) / `d_model` ($D$) | `6` / `512` | 每层含 6 个对称子层：`pre_spatial -> FFN -> temporal -> FFN -> post_spatial -> FFN` |
| `spatial_attention` | `8` 头 × `64` 维 | `QK-RMSNorm` + `70` 类 $S_3$ 等变有向序数差/三色/席位结构偏置 |
| `temporal_gqa` / `ring_window` ($W$) | `Q = 6×64`, `KV = 2×64` / `W = 128` | `RoPE` (`base = 10000`) + `QK-RMSNorm`；完整覆盖单小局 $\le 96$ 帧零截断 |
| `ffn_dim` / `activation` | `1536` / `ReLU²` | 平方修正线性激活 $\max(0, x)^2$，无 BatchNorm，配零初始化 `AdaRMSNorm(x, Δw)` |
| `num_v2_actions` | `684` (`34 × 20 + 4`) | 一步原子立直、显式手切/摸切、消耗本家暗手红五副露、`PASS / KYUUSHU / KITA / NOOP`（`682: KITA` 为三麻拔北） |
| `q_oracle` (仅训练期) | `2` 层 `D_ora = 256` (`Spatial 4×64 + Temporal GQA Q=4×64, KV=2×64`) | 拼接 `detach(H_final)` 与 `HandsOnlyOracleObs`，经空间 + 因果时序交互输出 $\pi_{\text{old}}$ 中心化 Dueling $Q_{\text{oracle}}[684][4]$ |
| `param_count` | 部署 `48,154,545` / 训练 `50,436,933` | 部署导出时自动剥离 `ftt.q_oracle.*`（`43` 个张量共 `2,282,388` 参数，占 `4.53%`） |
| `backward_memory_control` | 逐块激活重计算 + `BF16` + `264 B/小局` 紧凑流式重放 | 开启 FTT Per-Block Gradient Checkpointing、有界当轮展开缓存与 Rayon 微批流式重放 |

---

## 2. `Janri v2` 序列预训练与自博弈超参数 (`train-v2-sl` & `train-v2-vrpo`)

### 2.1 多卡牌谱序列预训练 (`make-v2-shards` & `train-v2-sl`)

| 超参数名称 | 默认 / 生产推荐取值 | 说明 |
| :--- | :---: | :--- |
| `max_train_year` / `games_per_shard` | `2025` / `16,384` | `<= 2025` 凤凰卓牌谱为训练集（独立计算经验贝叶斯收缩分 $\hat{\mu}_p$），`2026` 为时间留出验证集 |
| `microbatch_kyokus` × `grad_accum_per_gpu` | `16 × 2`（单 24GB 卡）/ `24 × 2`（双 32GB 卡） | 双 `RTX 5090`（`--cuda-devices 0,1`）每步更新 `96` 条整小局序列（约 `4,400` 帧/步） |
| `max_steps` / `warmup_steps` | `36,000 ~ 60,000` / `1,000 ~ 1,500` | 余弦学习率退火，开启 $S_3$ 6 倍随机花色置换增广，每小局随机抽 `1` 个席位防记分牌过拟合 |
| `peak_muon_lr` -> `min_muon_lr` | `1.2e-3` -> `5.0e-5` | FTT 骨干 `72` 个二维矩阵的 `Muon` 峰值与末态学习率 |
| `peak_lr_actor` / `peak_lr_critic` | `5.0e-4` / `8.0e-4` | `AdamW` Actor 嵌入/读出头（`wd = 1e-2`）与 Critic/Aux（`wd = 1e-4`）峰值学习率 |
| `elite_tail_fraction` / `elite_mix_prob` | `0.25` / `0.70` | 最后 `25%` 步数以 `70%` 概率抽取 `2019+` 且 $\hat{\mu}_p \ge +1.0\text{pt}$ 的现代高水平子集 |
| `ema_decay` / `tail_ema_decay` | `0.9992` / `0.9998` | 周期性在 `2026` 验证集上评估 EMA 权重并保留 `v2.oracle_critic.*` 供 Stage 2 热启动 |

### 2.2 自博弈强化学习 (`train-v2-vrpo`)

| 超参数名称 | 默认 / 生产推荐取值 | 说明 |
| :--- | :---: | :--- |
| `distill_epochs` (Stage A) | `45 ~ 54`（无预热源时为 `0`） | 在线 `v1_ppo Teacher -> FTT` 序列蒸馏轮数（开启 $S_3$ 随机花色置换增广，结束后切入 `0%` 老师锚点） |
| `warmup_critic_epochs` (Stage B) | `6 ~ 8` | 冻结 Actor（`freeze_actor = true`），仅校准时序 $Q_{\text{oracle}}$、`pub_value`、`TableValueHead` 与 `AuxHidden` |
| `games_per_epoch` × `epochs` | `224 × 3,000`（可扩至 `2,500` 半庄/轮） | 每轮生成的四麻（或 `--sanma` 三麻）多规则半庄数（`224` 半庄约 `7,650` 条席位小局序列/轮，紧凑句柄仅占数 MB 内存） |
| `microbatch_kyokus` × `grad_accum_steps` | `8 × 192`（单 24GB 卡）/ `14 × 110`（双 32GB 卡） | 每步 `Muon + AdamW` 更新聚合约 `1,536 ~ 1,540` 条整小局序列（约 `8.5 万` 帧/步，每遍约 `M = 5` 步） |
| `critic_epochs` / `critic_replay_kyokus` | **`2` / `16,384`** | Step ① 冻结 Actor，混合当轮序列与主机内存紧凑回放池执行离策 `Retrace(λ)` Critic 更新 |
| `ppo_epochs` / `q_boost_mix` | **`2` / `0.50`** | Step ③ 在策遍历遍数，以及 `Q-boosting` 凸组合系数 $\beta_q = 0.50$ |
| `distill_muon_lr` (Stage A) | `1.2e-3` | 序列蒸馏预热期 FTT 内部二维矩阵 `Muon` 学习率 |
| `muon_lr` / `muon_critic_lr` (Stage C) | **`3.5e-4` / `4.5e-4`** | 大 Batch（`~1,540` 小局/步）下 FTT 骨干 `72` 矩阵与 `Q_oracle` `12` 矩阵的 5 步 Newton-Schulz 分块正交化学习率 |
| `lr_actor` / `wd_actor` | **`2.0e-4` / `0.01`** | Actor 嵌入、一维归一化/偏置、条件层与 `684` 维读出头的 `AdamW` 学习率与二维矩阵解耦权重衰减 |
| `lr_critic` / `wd_critic` | **`3.8e-4` / `0.01`** | `Q_oracle` 读出头、`pub_value`、`TableValueHead` 与 `AuxHidden` 的 `AdamW` 学习率与权重衰减 |
| `alpha_min` / `alpha_max` / `eval_alpha` | **`0.002` / `0.020` / `0.003`** | 训练期按 `(小局, 席位)` 对数均匀采样 QRE 温度 $\alpha$ 并闭环耦合进 Soft-VRPO 优势；评测与实战固定 `0.003` |
| `gamma` / `gae_lambda` | **`1.0` / `0.95`** | 多步无偏 VRPO / `Retrace(λ)` 回溯参数；被动强制帧（`legal_count == 1`）强制取 $\gamma_t = 1.0, \lambda_t = 1.0$ |
| `kyoku_bootstrap_mix` | **`0.70`** | 跨小局边界使用 `70%` 双零和 `TableValueHead` + `30%` 终局顺位软截断 |
| `clip_eps` / `max_grad_norm` | **`0.18` / `1.0`** | PPO 比率裁剪半径与全局梯度 L2 范数裁剪阈值 |
| `q_loss_coef` / `aux_loss_coef` | `1.0` / `0.25` | $Q_{\text{oracle}}$ 价值损失与旁路 `AuxHidden` 损失系数 |
| `rulesets` (`ruleset_probs`) | `tenhou-hanchan,riichi-dev-openskill,mahjong-soul,m-league,dirichlet` | 四麻默认配比 `0.30, 0.25, 0.25, 0.10, 0.10`（`--sanma` 三麻默认混合天凤三麻、雀魂三麻、丸取、`sanma-openskill` 与 `dirichlet`） |
| `pfsp_ratio` / `active_league_cohort` | **`0.15` / `2`** | 约 `15%` 对手席位按 PFSP 抽取历史快照，容量上限 `10 ~ 24` 枚 |
| `ema_decay` / `tail_ema_decay` | **`0.996` / `0.9992`** | 适配大 Batch 每轮 `~10` 步更新的 EMA 半衰期；最后 `15%` 轮次余弦降学习率至 `0.20x` 并导出尾段模型汤候选 |

---

## 3. `Janri v1` 网络与四阶段超参数 (`ModelGeneration::V1`)

| 阶段 / 模块 | 核心锁定参数 | 说明 |
| :--- | :---: | :--- |
| **`v1` 网络主干** | `L = 12, d_model = 320, H = 5×64, SwiGLU = 896` | `PublicObs [96, 34] + [64]`，`46` 维动作 + `kan_select_head`，总参数 `21,711,875` |
| **Stage 1: `train-v1-sl`** | `B = 1024, max_steps = 200,000, peak_lr = 6e-4 -> 6e-5` | `AdamW (wd = 0.05 2D / 0.0 1D)`，$S_3$ 6 倍花色增广，`wait_pos_weight = 6.0`，`EMA = 0.9998` |
| **Stage 2: `train-v1-mpo`** | `B = 1024, max_steps = 50,000, beta_mpo = 4.0, lambda_shrink = 4e-4` | `peak_lr = 1.5e-4 -> 3e-5`，`LLRD = 0.88`，`EMA = 0.9995`，产出 `janri_v1_offline.safetensors` |
| **Stage 3: `train-v1-ppo`** | `384 games/ep × 1,200 ep, B = 1024, lr = 1.5e-5 / 1.2e-4` | `LLRD = 0.88, clip_eps = 0.18, beta_kl = 0.015, pfsp_ratio = 0.45, examiner_floor = 0.35` |

---

## 4. 选择性盲后验搜索超参数 (`janri-search`)

| 参数名称 | 默认推荐值 | 说明 |
| :--- | :---: | :--- |
| `max_skip_top1_prob` / `min_entropy_nats` / `top2_prob_gap_max` | `0.85` / `0.85` / `0.22` | 除 `MinogashiCheck` 外，$\pi(a_{(1)}) \ge 0.85$ 直接快跳；高熵、双优胶着或 All-Last `8000` 点分差内触发推演 |
| `num_worlds` ($M$) / `gibbs_sweeps` | `32 ~ 48` / `2` | 136 张物理牌与 3 张红五守恒采样世界数及成对交换 Gibbs 精化轮数 |
| `search_depth` / `top_k_candidates` | `2` 巡 / `4`（+ 和/Pass/立直） | `v1` 无状态 `PublicObs` 推演或 `v2` `RingHistory::probe` 零拷贝分支盲推演 |
| `prior_utility_blend` | `0.15` | 盲推演平均叶节点效用叠加根节点先验项的混合权重 |
