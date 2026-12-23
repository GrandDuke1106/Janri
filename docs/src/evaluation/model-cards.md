# 发布权重模型卡与推理接口契约

本页列出 `Janri v1` 与 `Janri v2` 标准 `.safetensors` 权重文件的规格参数、两代推理引擎的输入/输出契约以及开源使用规范。

---

## 1. 标准模型权重一览

所有权重均采用 **SafeTensors (`.safetensors`)** 格式，以 `MIT` 协议发布，同时兼容 `--features pure-cpu` 与 `--features libtorch` 后端，`janri` 二进制通过文件头 `__metadata__` 自动识别代际并路由。

| 模型文件名 | 架构代际 | 训练管线 | 支持规则范围 | 是否剥离上帝 Critic | 用途说明 |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **`janri_v1_offline.safetensors`** | `Janri v1` | 离线 `Foundation SL` + `MPO` | 天凤半庄 `(2,1,0,-3)` | 无上帝 Critic | 离线基座评测基准 (`B0`)、`v1` 自博弈置顶考官 |
| **`janri_v1_ppo.safetensors`** | `Janri v1` | 在线 `KL-PPO` + `EMA` | 天凤半庄 `(2,1,0,-3)` | 无上帝 Critic | 单规则天凤在线权重、`Janri v2` 序列蒸馏 Teacher 与跨代评测锚点 |
| **`janri_v2_ftt.safetensors`** | `Janri v2` | 离线凤凰牌谱序列 `SL` + 全桌联合 `VRPO + Muon` | 全规则单权重通用 (`Tenhou` / `Majsoul` / `riichi.dev` / `M-League`) | **是**（已剥离 `ftt.q_oracle.*`） | `v2` 单检查点参考权重 |
| **`janri_v2_soup.safetensors`** | `Janri v2` | `FTT` Eq. (C.3) 退火尾段 + `EMA(0.997)` 复式验证 `Greedy Model Soup` | 全规则单权重通用 (`Tenhou` / `Majsoul` / `riichi.dev` / `M-League`) | **是**（已剥离 `ftt.q_oracle.*`） | 多规则在线对局、`riichi.dev` 排位与牌谱复盘推荐权重 |

---

## 2. 两代推理接口契约 (`InferenceEngine`)

### 2.1 `Janri v2` 有状态推理契约 (`v2_forward_with_ring` / `v2_pool_forward_batch`)

- **前向输入**：
  - `V2RingHistory`（或内部 `RingPool` 的 `slot_id`）：窗口容量 `W = 128`，每小局 `start_kyoku` 时调用 `reset()`，每发射一帧推进 1 步（`commit = true`）或通过 `V2RingHistory::probe` 零拷贝试算（`commit = false`）；
  - `V2EntityObs`：`cells: [[i16; 76]; 39]`（离散词表槽）、`cont: [[f32; 16]; 39]`（有符号连续特征）与 `alpha: f32`（推理与评测默认固定 `V2_DEFAULT_EVAL_ALPHA = 0.003`）；
  - `V2LegalMask([u64; 11])`：来自 `KyokuState::legal_v2_actions` 的 `684` 维合法动作掩码（至少 1 位为 `true`）；
  - `RankWeights`：导出 5 维规则条件输入 $c_{\text{rule}} = [\Delta w_0, \Delta w_1, \Delta w_2, \Delta w_3, \lVert\Delta w\rVert_1]$，其中 $\Delta w = w - (2, 1, 0, -3)$。
- **前向输出 (`V2InferenceOutput`)**：
  - `policy_logits: [f32; 684]`、`masked_log_probs: [f32; 684]`、`probs: [f32; 684]`：`FP32` 掩码归一化后的 `684` 维原子动作分布（非法位 `probs[a] == 0.0`）；
  - `v_dp: [f32; 4]` 与 `expected_utility: f32`：零和中心化四顺位价值向量（$\sum_{r=0}^3 v_{\text{dp}}[r] = 0$）及目标顺位权重下的标量期望效用 $\langle w, v_{\text{dp}}\rangle$；
  - `opp_wait_probs: [[f32; 34]; 3]`、`opp_owns_probs: [[f32; 34]; 3]`、`opp_danger_probs: [[f32; 34]; 3]` 与 `ending_probs: [f32; 8]`：已执行对数赔率去偏校准至 `[0, 1]` 的三家对手待牌、持牌、放铳危险度及小局终局形态分布；
  - 另可通过 `forward_table_values(&[table_obs], &[rank_weights])` 独立评估无手牌局首记分牌势函数 `TableValueHead`。

### 2.2 `Janri v1` 无状态推理契约 (`forward_single` / `forward_batch`)

- **前向输入**：`PublicObs`（`spatial [96, 34]` + `global [64]`，其中 `global[62]` 为 `at_kan_select` 路由标志）、`LegalActionMask(u64)`（`46` 维合法掩码）与 `RankWeights`。
- **前向输出 (`InferenceOutput`)**：`46` 维 `policy_logits / masked_log_probs / probs`（`at_kan_select == 1.0` 时 `0..=33` 自动替换为 `kan_select_head` 输出）、零和 `v_dp[4]`、策略中心化且经验贝叶斯收缩后的 `advantages[46]` 以及去偏校准后的 `opp_wait_probs[3][34]` 与 `opp_owns_probs[3][34]`。

---

## 3. 参数量与存储体积对照

| 模型版本 | 张量数量 | 精确参数量 | `FP32` `.safetensors` 体积 | `BF16` `.safetensors` 体积 |
| :--- | :---: | :---: | :---: | :---: |
| **`Janri v1`** (`janri_v1_offline` / `janri_v1_ppo`) | `278` | **`21,711,875`** (`21.71M`) | `82.9 MiB` (`86.9 MB`) | `41.4 MiB` (`43.4 MB`) |
| **`Janri v2` 部署版**（已剥离 `ftt.q_oracle.*`，四麻 / 三麻同构） | `197` | **`48,154,545`** (`48.15M`) | `183.7 MiB` (`192.6 MB`) | `91.9 MiB` (`96.3 MB`) |
| **`Janri v2` 完整训练态**（含独立 6 层全桌 `ftt.q_oracle.*`） | `310` | **`69,839,253`** (`69.84M`) | `266.4 MiB` (`279.4 MB`) | `133.2 MiB` (`139.7 MB`) |

---

## 4. 开源许可与公平竞技声明

1. **开源协议**：`Janri` 的全部源代码、文档及模型权重均基于 **`MIT` License** 开源。
2. **合规适用范围**：
   - 非完美信息博弈强化学习、等变网络与博弈搜索算法研究；
   - 明确允许 AI 接入的专用竞技平台（如 `riichi.dev` 在线 AI 排位赛与本地 `mjai` 对局评测）；
   - 赛后离线牌谱复盘与战术分析（`janri review`）。
3. **禁止违规代打**：请勿将本项目挂载于任何禁止 AI 辅助的人类在线麻将对局平台进行实时辅助或自动代打。
