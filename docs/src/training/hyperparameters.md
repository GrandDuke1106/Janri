# 超参数规范总表

本页汇总 `Janri v1`、`Janri v2`（`FTT + Soft-VRPO + Muon`）以及 `janri-search` 盲后验搜索的核心结构参数与训练超参数。

---

## 1. `Janri v2` 网络结构与混合优化器规格 (`ModelGeneration::V2`)

| 参数名称 | 取值 | 说明 |
| :--- | :---: | :--- |
| `num_entities` ($K$) | `39` | `34` 种牌实体 + `4` 相对席位实体 + `1` 全局寄存器实体 |
| `entity_obs_shape` (`V2EntityObs`) | `cells [39, 76] i16` + `cont [39, 16] f32` + `alpha` | 含 `16` 类容量感知役种 DP、`15` 档有符号逆转表、负分连续分差与跨局风格画像 |
| `num_layers` ($L$) / `d_model` ($D$) | `6` / `512` | 每层含 6 个对称子层：`pre_spatial -> FFN -> temporal -> FFN -> post_spatial -> FFN`（`FP32` 主残差流） |
| `spatial_attention` | `8` 头 × `64` 维 | `QK-RMSNorm` + `70` 类 $S_3$ 等变有向序数差/三色/席位结构偏置（三麻对 `1..=7, 37` 施加 `-1e9f` 列掩码） |
| `temporal_gqa` / `ring_window` ($W$) | `Q = 6×64`, `KV = 2×64` / `W = 128` | `RoPE` (`base = 10000`) + `QK-RMSNorm`；完整覆盖单小局 $\le 96$ 帧零截断 |
| `ffn_dim` / `activation` | `1536` / `ReLU²` | `FP32` 精确平方修正线性激活 $\max(0, x)^2$，无 BatchNorm，配零初始化 `AdaRMSNorm(x, Δw)` |
| `num_v2_actions` | `684` (`34 × 20 + 4`) | 一步原子立直、显式手切/摸切、消耗本家暗手红五副露、`PASS / KYUUSHU / KITA / NOOP`（`682: KITA` 为三麻拔北） |
| `q_oracle` (仅训练期) | 独立 `6` 层 `OD = 512` (`Spatial 8×64 + Temporal GQA Q=6×64, KV=2×64 + ReLU² 1536`) | 独立嵌入 + 容量感知防剧透 `V2OracleObs (72×34 + 72)`，输出全桌 `[684][4_rel][4_rank]` 双向零和 $\pi$ Dueling $Q_{\text{oracle}}$ |
| `param_count` | 部署 `48,154,545` / 训练 `69,839,253` | 部署导出时自动剥离 `ftt.q_oracle.*`（零残留 `48.15M` 参数，与 `Mikiri` 同代同规模） |
| `backward_memory_control` | 双主干逐块激活重计算 + `BF16` 计算/`FP32` 残差 + 整半庄紧凑重放 | Actor/Critic 逐层检查点、解耦反传与 `~6 KB/场` 紧凑半庄流式展开（`critic_replay.bin` 断点持久化） |

---

## 2. `Janri v2` 序列预训练与自博弈超参数 (`train-v2-sl` & `train-v2-vrpo`)

### 2.1 多卡牌谱序列预训练 (`make-v2-shards` & `train-v2-sl`)

| 超参数名称 | 默认 / 生产推荐取值 | 说明 |
| :--- | :---: | :--- |
| `max_train_year` / `games_per_shard` | `2025` / `16,384` | `<= 2025` 凤凰卓牌谱为训练集（独立计算经验贝叶斯收缩分 $\hat{\mu}_p$），`2026` 为时间留出验证集 |
| `microbatch_kyokus` × `grad_accum_per_gpu` | `8 × 6`（单 24GB 卡）/ `16 × 3`（双 32GB 卡） | 全局帧等权分母 `(W_active, N_valid, B_tbl)`，消除长短局微批权重偏差 |
| `max_steps` / `warmup_steps` | `36,000` / `1,000` | 余弦学习率退火，开启 $S_3$ 6 倍随机花色置换增广，每小局随机抽 `1` 个席位防记分牌过拟合 |
| `peak_lr` -> `min_lr` | `1.5e-3` -> `5.0e-5` | `Muon(match_rms_adamw, wd = 0.01)` 内部二维矩阵 + `AdamW(wd = 0.0)` 嵌入/归一化/读出头统一调度 |
| `elite_tail_fraction` / `elite_mix_prob` | `0.25` / `0.70` | 互斥双池流式刷新；最后 `25%` 步数精确按 `70% : 30%` 抽取 `2019+` 且 $\hat{\mu}_p \ge +1.0\text{pt}$ 的现代高水平子集 |
| `ema_decay` / `tail_ema_decay` | `0.9992` / `0.9998` | 从零初始化冷启动斜坡 `min(decay, (1 + 9*step)/(10 + 9*step))`（`--init-weights` 热启动直接取 `decay`），保留 `ftt.q_oracle.*` 供 Stage 2 热启动 |

### 2.2 全桌联合自博弈强化学习 (`train-v2-vrpo`)

| 超参数名称 | 默认 / 生产推荐取值 | 说明 |
| :--- | :---: | :--- |
| `warmup_critic_epochs` (Stage B) | `12` | 冻结 Actor，仅校准 6 层全桌 $Q_{\text{oracle}}$、`pub_value`、`TableValueHead` 与 `AuxHidden` |
| `games_per_epoch` × `macro_steps` | `224` 半庄/轮 × `16` 宏步/轮 | 100% 4 席位纯当前策略零滞后自博弈（每轮约 `8,500` 席位小局 $\approx 38$ 万帧） |
| `actor_lr` / `critic_lr` | **`1.5e-4` / `2.5e-4`** | **Step 1 先更 Actor（1 遍 16 步）**，**Step 2 后更 Critic（2 遍：当轮 + `8,192` 局持久化回放池）**；Actor/Critic 永远独立裁剪 `max_grad_norm = 1.0` |
| `alpha_min` / `alpha_max` / `eval_alpha` | **`0.0024` / `0.0038` / `0.003`** | 每半庄开局采样 1 次整桌共享 `table_alpha`，投影 $C_{\text{mikiri,4P}} = \frac{9\sqrt{14}}{16}$（`0.003` = `0.120 pt_7d/nat`） |
| `gamma` / `gae_lambda` / `lambda_kyoku` | **`1.0` / `0.95` / `0.25`** | 同步 `table_tick` 全桌联合 `Q-boosting` + 同时鸣牌双重稳健反事实修正（$\bar{\rho}=4.0$）+ 跨小局低方差计分板自举 |
| `clip_eps` / `reverse_kl_kappa` | **`0.10` / `0.02`** | 全轮无偏 `N-1` 标准差 $\sigma_{\text{epoch}}$ 归一化（无 `[-4,4]` 截断），$c_t = \mathrm{detach}(\tilde{A}_t - \kappa\log\rho_t)$ + 解析 $\frac{\alpha_t}{\sigma_{\text{epoch}}}\mathrm{KL}(\pi\|\mathrm{Unif})$ |
| `pfsp_ratio` | **`0.0`** | 默认 100% 纯当前策略自博弈（开启联赛/异步滞后时自动启用离策略 `Retrace` 修正并拦截非 V2 考官） |
| `ema_decay` / `tail_ema_decay` | **`0.990` / `0.997`** | **每轮结束仅执行 1 次**固定衰减 EMA 更新（无冷启动重置）；按 `FTT` Eq. (C.3) $f(i)=\min(1, T_{\text{stable}}/i)$ 退火 |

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
