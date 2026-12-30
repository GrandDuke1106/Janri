# 超参数规范总表

本页汇总 `Janri v2`（`v2_arch_version = 3`）、`Janri v1` 与 `janri-search` 的默认结构参数与训练超参数。

---

## 1. `Janri v2` 网络结构 (`ModelGeneration::V2`, `v2_arch_version = 3`)

| 参数 | 取值 | 说明 |
| :--- | :---: | :--- |
| `num_entities` ($K$) | `39` | `34` 种牌 + `4` 相对席位 + `1` 全局寄存器 |
| `entity_obs_shape` (`V2EntityObs`) | `cells [39, 76] i16` + `cont [39, 24] f32` + `alpha` | 含 `16` 类容量感知役种 DP、`15` 档逆转表、跨筋/里筋/牌距、保底番档、`8` 项规则开关与 `8` 项跨局牌风统计 |
| `cond_in` | `6` 维 `[Δw_0..3, ||Δw||_1, κ̃]` | 拆分为 Actor `ftt.cond`、公开/局间价值头 `ftt.critic_cond` 与训练期 `ftt.q_oracle.cond` 三组 `[64, 6]` 投影 |
| `num_layers` ($L$) / `d_model` ($D$) | `6` / `512` | 每层 6 子层：`pre_spatial -> FFN -> temporal -> FFN -> post_spatial -> FFN`（`FP32` 主残差流） |
| `spatial_attention` | `8` 头 × `64` 维 | `QK-RMSNorm` + `70` 桶 $S_3$ 等变结构偏置（三麻对 `1..=7, 37` 施加 `-1e9f` Key 列掩码） |
| `temporal_gqa` / `ring_window` ($W$) | `Q = 6×64`, `KV = 2×64` / `W = 128` | `RoPE` (`base = 10000`) + `QK-RMSNorm`；覆盖单小局 $\le 96$ 帧 |
| `ffn_dim` / `activation` | `1536` / `ReLU²` | `FP32` 平方计算，无 BatchNorm |
| `num_v2_actions` | `684` (`34 × 20 + 4`) | 原子立直、手/摸切、显式红五副露、`PASS / KYUUSHU / KITA / NOOP`（`682: KITA` 为三麻拔北） |
| `value_heads` | `[5]` (`pub_value`, `TableValueHead`) | 列 `0..4` 纯顺位零和残差；列 `4` 席位中心化素点差 `(S - S̄)/10000` |
| `q_oracle` (仅训练期) | 独立 `6` 层 `OD = 512` | 融合 `V2OracleObs (72×34 + 72)`，输出 `[684, 4_rel, 5]`，均匀合法均值 Dueling |
| `param_count` | 部署 `48,167,795` / 训练 `69,914,616` | 部署 `198` 张量（剥离 `ftt.q_oracle.*`，保留 `ftt.critic_cond.*`）；训练 `311` 张量 |
| `max_uncheckpointed_bt` | `480` | `B * T > 480` 时自动启用逐块激活重计算；`B * T <= 480` 直接反传提速 |

---

## 2. `Janri v2` 训练超参数 (`train-v2-sl` & `train-v2-vrpo`)

### 2.1 Stage 1 序列预训练 (`make-v2-shards` & `train-v2-sl`)

| 参数 | 默认 / 推荐值 | 说明 |
| :--- | :---: | :--- |
| `max_train_year` / `games_per_shard` | `2025` / `16,384` | `<= 2025` 凤凰牌谱训练，`2026` 留出验证 |
| `microbatch_kyokus` × `grad_accum_per_gpu` | `16 × 3`（双 32GB）/ `8 × 12`（单 24GB） | 全局帧等权分母 `(W_active, N_valid, B_tbl)` |
| `max_steps` / `warmup_steps` | `36,000` / `1,000` | 余弦退火，`S_3` 6 倍花色置换增广，每小局随机抽 `1` 席位 |
| `peak_lr` -> `min_lr` | `1.5e-3` -> `5.0e-5` | `Muon(match_rms_adamw, wd = 0.01)` + `AdamW(wd = 0.0)` |
| `alpha_min` / `alpha_max` | `0.0010` / `0.0030` | 对数均匀采样；SL 权重保存几何中心 `v2_eval_alpha ≈ 0.00173` |
| `elite_tail_fraction` / `elite_mix_prob` | `0.25` / `0.70` | 互斥双池流式刷新；尾段 `25%` 步按 `70:30` 混入 `2019+` 且 $\hat{\mu}_p \ge +1.0\text{pt}$ 子集 |
| `ema_decay` / `tail_ema_decay` | `0.9992` / `0.9998` | 冷启动斜坡 `min(decay, (1 + 9*step)/(10 + 9*step))`，热启动直接取 `decay` |

### 2.2 Stage 2 全动作双重鲁棒 `VRPO` (`train-v2-vrpo`)

| 参数 | 默认值 | 说明 |
| :--- | :---: | :--- |
| `warmup_critic_epochs` (Stage B) | `48`（CLI 可覆写） | 冻结 Actor 预热 Critic / `ftt.critic_cond` / `pub_value` / `TableValueHead`；末轮 `ema(0.0, false)` 硬同步 |
| `games_per_epoch` / `max_concurrent_tables` | `128` / `128` | 单卡 24GB 可满并发运行 1 波 128 桌 `RingPool` 自博弈 |
| `actor_macro_steps` / `critic_macro_steps` | `4` / `16` | Step 1 Actor 切 `4` 宏步（`1` 遍）；Step 2 Critic 每遍切 `16` 宏步（`critic_passes = 2`） |
| `microbatch_kyokus` | `16` | 双缓冲流式打包，按帧数控制单微批显存 |
| `critic_replay_games` | `1,024` | 紧凑整半庄回放池（`JV2CRPL3`），保持 `8` 轮历史窗口 |
| `ruleset_mix` (4P) | `30 / 20 / 20 / 20 / 10` | 天凤 / OpenSkill / 雀魂(`κ=0.12`) / M-League(`κ=0.50`) / Dirichlet(`κ ~ U(0.05, 0.60)`) |
| `actor_lr` / `critic_lr` | `1.5e-4` / `2.5e-4` | Stage C 前 `12` 轮对 `actor_lr` 做 `0.1 -> 1.0` 线性软启动；`muon_wd = 0.01`, `max_grad_norm = 1.0` |
| `alpha_min` / `alpha_max` / `v2_eval_alpha` | `0.0010` / `0.0030` / `0.0012` | 原生多温度逐帧 QRE 正则；零牌谱从零直训建议 `0.0010 .. 0.0100`。`v2_eval_alpha = min(1.2 * alpha_min, alpha_max)` 持久化于模型配置 |
| `gamma` / `gae_lambda` / `lambda_kyoku` | `1.0` / `0.99` / `1.0` | 全半庄端到端回溯；`sim_claim_rho_max = 4.0`（回溯迹 `<= 1.0`） |
| `trust_region` | Pearson $\chi^2 \le 0.015$ | 仅依赖公开观测 $o_t$；域内全 `684` 动作 DR 梯度，域外平滑拉回 $\pi_{\text{old}}$ |
| `pfsp_ratio` / `max_league_snapshots` | `0.20`（CLI 默认 `0.0`） / `8` | 难度权重 `(1 - win_score_ema)^2`，活跃分群 `active_league_cohort = 2` |
| `t_stable` / `ema_decay` / `tail_ema_decay` | `600` / `0.996` / `0.9985` | `i > t_stable` 后按 `f(i) = min(1, t_stable / i)` 退火并每 `20` 轮存 `tail_epoch_*.safetensors` |
| `q_loss_coef` / `aux_loss_coef` | `1.0` / `0.25` | 价值头素点列加权系数 `w_score = 0.25` |

---

## 3. `Janri v1` 网络与训练超参数 (`ModelGeneration::V1`)

| 阶段 / 模块 | 取值 | 说明 |
| :--- | :---: | :--- |
| **`v1` 主干** | `L = 12, d_model = 320, H = 5×64, SwiGLU = 896` | `PublicObs [96, 34] + [64]`，`46` 动作 + `kan_select_head`，`21,711,875` 参数 |
| **Stage 1: `train-v1-sl`** | `B = 1024, max_steps = 200,000, peak_lr = 6e-4 -> 6e-5` | `AdamW (wd = 0.05 / 0.0)`，$S_3$ 增广，`wait_pos_weight = 6.0`，`EMA = 0.9998` |
| **Stage 2: `train-v1-mpo`** | `B = 1024, max_steps = 50,000, beta_mpo = 4.0, lambda_shrink = 4e-4` | `peak_lr = 1.5e-4 -> 3e-5`，`LLRD = 0.88`，`EMA = 0.9995` |
| **Stage 3: `train-v1-ppo`** | `384 games/ep × 1,200 ep, B = 1024, lr = 1.5e-5 / 1.2e-4` | `LLRD = 0.88, clip_eps = 0.18, beta_kl = 0.015, pfsp_ratio = 0.45, examiner_floor = 0.35` |

---

## 4. 选择性盲后验搜索 (`janri-search`)

| 参数 | 默认值 | 说明 |
| :--- | :---: | :--- |
| `max_skip_top1_prob` / `min_entropy_nats` / `top2_prob_gap_max` | `0.85` / `0.85` / `0.22` | 除 `MinogashiCheck` 外，$\pi(a_{(1)}) \ge 0.85$ 快跳；高熵、胶着或 All-Last `8000` 点内触发 |
| `num_worlds` / `gibbs_sweeps` | `32 ~ 48` / `2` | 136/108 牌守恒世界数与成对交换 Gibbs 轮数 |
| `search_depth` / `top_k_candidates` | `2` 巡 / `4`（+ 和/`Pass`/立直） | `v1` 无状态推演或 `v2` `RingHistory::probe` 分支推演 |
| `prior_utility_blend` | `0.15` | 根节点先验优势混合系数（`v2` 按 `0.05 * (alpha / 0.003) * rms_total / sqrt(3.5)` 缩放） |
