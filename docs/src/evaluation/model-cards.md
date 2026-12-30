# 发布权重模型卡与推理接口契约

本页列出 `Janri v1` 与 `Janri v2` 标准 `.safetensors` 权重规格、推理接口字段及使用说明。

---

## 1. 模型权重一览

所有权重采用 **SafeTensors (`.safetensors`)** 格式，以 `MIT` 协议发布，兼容 `--features pure-cpu` 与 `--features libtorch`，`janri` 根据文件头 `__metadata__` 自动路由代际。

| 模型文件名 | 架构代际 | 训练管线 | 支持规则范围 | 剥离 `Q_oracle` | 用途 |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **`janri_v1_offline.safetensors`** | `Janri v1` | 离线 `Foundation SL` + `MPO` | 天凤半庄 `(2,1,0,-3)` | 无 | 离线基准 (`B0`)、`v1` 自博弈考官 |
| **`janri_v1_ppo.safetensors`** | `Janri v1` | 在线 `KL-PPO` + `EMA` | 天凤半庄 `(2,1,0,-3)` | 无 | 单规则天凤权重、跨代评测锚点 |
| **`janri_v2_ftt.safetensors`** | `Janri v2` | 凤凰牌谱序列 `SL` + 全动作 `DR-VRPO + Muon` | 全规则单权重 (`Tenhou` / `Majsoul` / `riichi.dev` / `M-League`) | **是** | `v2` 单检查点参考权重 |
| **`janri_v2_soup.safetensors`** | `Janri v2` | 退火尾段 `EMA(0.9985)` `Greedy Model Soup` | 全规则单权重 (`Tenhou` / `Majsoul` / `riichi.dev` / `M-League`) | **是** | 多规则在线对局、`riichi.dev` 排位与复盘推荐权重 |

---

## 2. 推理接口契约 (`InferenceEngine`)

### 2.1 `Janri v2` 有状态推理 (`v2_forward_with_ring` / `v2_pool_forward_batch`)

- **输入**：
  - `V2RingHistory`（或 `RingPool` `slot_id`）：窗口 `W = 128`，每小局 `start_kyoku` 重置，每发射一帧推进 1 步（`commit = true`）或零拷贝试算（`commit = false`）；
  - `V2EntityObs`：`cells: [[i16; 76]; 39]`、`cont: [[f32; 24]; 39]`、`alpha: f32`（默认读取模型配置 `ModelConfig.v2_eval_alpha`，旧权重缺省回退至 `0.003`）；
  - `V2LegalMask([u64; 11])`：`684` 维合法动作掩码；
  - `V2RewardCond { rank_weights, point_bonus_per_10k }`：生成 `6` 维条件向量 `[Δw_0..3, ||Δw||_1, κ̃]`。
- **输出 (`V2InferenceOutput`)**：
  - `policy_logits`、`masked_log_probs`、`probs`（`[f32; 684]`）：合法动作归一化分布（非法位 `probs[a] == 0.0`）；
  - `v_dp: [f32; 5]` 与 `expected_utility: f32`：前 `4` 列为纯顺位零和残差，第 `5` 列为席位中心化素点差 `(S_hero - S̄) / 10_000`；`expected_utility = U_{w,κ}(v_dp)`；
  - `opp_wait_probs`、`opp_owns_probs`、`opp_danger_probs`（`[[f32; 34]; 3]`）与 `ending_probs: [f32; 8]`：去偏后的三家待牌、持牌、放铳危险度与终局形态分布；
  - `forward_table_values`：评估无手牌局首记分牌势函数 `TableValueHead`（输出 `[5]`）。

### 2.2 `Janri v1` 无状态推理 (`forward_single` / `forward_batch`)

- **输入**：`PublicObs`（`spatial [96, 34]` + `global [64]`，`global[62]` 为 `at_kan_select` 标志）、`LegalActionMask(u64)` 与 `RankWeights`。
- **输出 (`InferenceOutput`)**：`46` 维 `policy_logits / masked_log_probs / probs`、零和 `v_dp[4]`、收缩 `advantages[46]` 以及去偏 `opp_wait_probs[3][34]` 与 `opp_owns_probs[3][34]`。

---

## 3. 参数量与文件体积

| 模型版本 | 张量数 | 参数量 | `FP32` 体积 | `BF16` 体积 |
| :--- | :---: | :---: | :---: | :---: |
| **`Janri v1`** (`janri_v1_offline` / `janri_v1_ppo`) | `278` | **`21,711,875`** (`21.71M`) | `82.9 MiB` (`86.9 MB`) | `41.4 MiB` (`43.4 MB`) |
| **`Janri v2` 部署版**（剥离 `ftt.q_oracle.*`，保留 `ftt.critic_cond.*`） | `198` | **`48,167,795`** (`48.17M`) | `183.7 MiB` (`192.7 MB`) | `98.0 MiB` (`102.8 MB`) |
| **`Janri v2` 训练态**（含独立 6 层 `ftt.q_oracle.*`） | `311` | **`69,914,616`** (`69.91M`) | `266.7 MiB` (`279.7 MB`) | —（建议存 `FP32`） |

---

## 4. 开源许可与使用范围

`Janri` 代码、文档与权重均以 **`MIT License`** 发布，适用于非完美信息博弈研究、允许 AI 接入的竞技平台（如 `riichi.dev` 与本地 `mjai` 评测）以及赛后牌谱复盘。请勿用于任何禁止 AI 辅助的在线对局平台。
