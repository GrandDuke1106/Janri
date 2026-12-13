# 发布权重模型卡与推理契约 (Model Cards)

本页定义 `Janri` 系列公开发布的四款标准 `.safetensors` 模型权重的元数据模型卡（Model Cards）、精确输入/输出张量推理契约（Inference Tensor Contracts）以及合规使用规范。

---

## 1. 标准发布权重总览

所有发布权重均采用 **SafeTensors (`.safetensors`)** 格式（默认以**无损 `FP32`** 存储以完整保留 `EMA(0.9999)` 与 `Model Soup` 尾数精度，亦支持 `--save-bf16` 导出半体积部署文件），以 **`MIT` License** 开源，同时兼容 `--features pure-cpu`（零外部动态库纯 Rust 引擎）与 `--features libtorch`（C++20 CUDA/CPU 引擎）。

| 模型文件名 | 架构代际 | 训练算法与数据来源 | 支持规则范围 | 是否剥离 `V_oracle` | 推荐用途 |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **`janri_v1_offline.safetensors`** | `Janri v1` | 离线监督 (`Foundation SL`) + 离线 `MPO` 经验贝叶斯收缩 `AdvHead` (`0%` 在线自博弈) | 天凤半庄 `(2,1,0,-3)` | 天然无 `V_oracle` | 离线基座评测锚点 (`Anchor B0`)、在线自博弈置顶考官与常规牌理参考 |
| **`janri_v1_ppo.safetensors`** | `Janri v1` | 在线自博弈 `KL-PPO` (`llrd=0.88, clip=0.18`) + `EMA` | 天凤半庄 `(2,1,0,-3)` | 天然无 `V_oracle` | 单规则天凤基线、`Janri v2` 零损失热启动源检查点 |
| **`janri_v2_rnad.safetensors`** | `Janri v2` | 零损失热启动 + `0.0%` 人类锚点多规则 `R-NaD` + PFSP 联盟 | **全规则单权重通用** (`Tenhou` / `Majsoul` / `riichi.dev` / `M-League`) | **是**（推理纯净版） | 单模型动态特性研究、Model Soup 融合对比基准 |
| **`janri_v2_soup.safetensors`** | **`Janri v2` (旗舰)** | 尾段 `0.20x` LR 退火 + `EMA(0.9999)` 复式验证贪心模型汤 (`janri soup`) | **全规则单权重通用** (`Tenhou` / `Majsoul` / `riichi.dev` / `M-League`) | **是**（推理纯净版） | **`riichi.dev` 24/7 在线排位守护、`mjai` 实战竞技、高精度多规则牌谱复盘首选** |

---

## 2. 精确推理输入/输出张量契约 (Inference I/O Contract)

无论通过 Rust 统一推理入口 `janri_nn::InferenceEngine::forward_single` / `janri_nn::InferenceEngine::forward_batch` 调用，还是由第三方引擎直接加载 `.safetensors` 权重，推理接口严格遵循以下确定性张量与 `InferenceOutput` 契约：

### 2.1 前向输入张量 (Inputs)

| 输入名称 | 形状 (Shape) | 数据类型 | 取值与物理契约 |
| :--- | :---: | :---: | :--- |
| `public_spatial` & `v2_spatial` | `[B, 96, 34]` + `[B, 24, 34]` | `f32` | 由 `PublicObs::encode` 生成的 96 通道核心空间特征与 `v2` 24 通道赤五/副露鸣入几何特征 |
| `public_global` & `v2_global` & `table_obs` | `[B, 64]` + `[B, 32]` + `[B, 48]` | `f32` | 64 维全局场况（`global[:, 62]` 为 `at_kan_select` 硬路由位）、32 维 `v2` 跨局风格/一发特征与 48 维无手牌记分牌向量 |
| `events` & `event_len` (`v2` 专用) | `[B, 128]` (`u32`) + `[B]` (`u8`) | `u32` / `u8` | 本小局最多 `128` 步 4 字节打包公开原子事件流（驱动 $S_3$ 等变 `EventHistory` 注意力） |
| `legal_mask` | `[B, 46]` (或 `[B]` `u64`) | `bool` / `u64` | 来自 `KyokuState::legal_actions` 的 46 维合法动作掩码（至少 1 位为 `true`，且严守单赤五排他规则） |
| `rule_cond` (`v2` 专用) | `[B, 5]` (由 `RankWeights` 导出) | `f32` | 顺位效用偏移 $\Delta w = w - (2.0, 1.0, 0.0, -3.0)$ 及其 $L_1$ 范数 $\lVert\Delta w\rVert_1 = \sum_{r=0}^3 \lvert\Delta w_r\rvert$，即 $c_{\text{rule}} = [\Delta w_0, \Delta w_1, \Delta w_2, \Delta w_3, \lVert\Delta w\rVert_1]$（对于 `v1` 模型忽略此项，天凤规则下恒为全零） |

### 2.2 `InferenceOutput` 输出字段与后处理不变量 (Outputs & Post-Processing Invariants)

| `InferenceOutput` 字段 | 单样本形状 / 批形状 | 数据类型 | 数学不变量与调用方契约 |
| :--- | :---: | :---: | :--- |
| **`policy_logits`** | `[46]` / `[B, 46]` | `f32` | **未掩码原始策略 logits**：当 `public_global[b, 62] == 1.0` (`at_kan_select`) 时，槽位 `0..=33` 已由内部硬路由替换为 **`kan_select_head`** 输出。 |
| **`masked_log_probs`** & **`probs`** | `[46]` / `[B, 46]` | `f32` | 经 `legal_mask` 合法掩码（非法位屏蔽为极小值）后在 `FP32` 下归一化计算的对数策略概率 $\ln \pi(a \mid s)$ 与概率分布 $\pi(a \mid s)$（非法动作 `probs[a] == 0.0`）。 |
| **`v_dp`** & **`expected_utility`** | `[4]` & `f32` | `f32` | **严格零和中心化四顺位价值向量**（$\sum_{r=0}^3 v_{\text{dp}}[r] = 0$）及目标顺位权重 $w$ 下的标量期望效用 $\sum_r w_r v_{\text{dp}}[r]$。 |
| **`table_v_dp`** & **`table_expected_utility`** | `[4]` & `f32` | `f32` | (`v2` 专用) 严格无手牌记分牌势函数 `TableValueHead` 的零和四顺位偏移与标量势效用（`v1` 模型恒为 `0`）。 |
| **`kyoku_delta_ev`** | `f32` / `[B]` | `f32` | (`v2` 专用) `51`-bin `HL-Gauss` (`[-32000, +32000]`) 预测的本局期望净得失点数（`v1` 模型恒为 `0`）。 |
| **`advantages`** | `[46]` / `[B, 46]` | `f32` | 经当前策略 $\pi(\cdot \mid s)$ 加权中心化（$\sum_a \pi(a \mid s) A(s,a) = 0$）及经验贝叶斯收缩（$\lambda_{\text{shrink}} = 4 \times 10^{-4}$）后的动作优势 $A(s, a)$；动作 Q 值为 $Q(s, a; w) = \text{expected\_utility} + \text{advantages}[a]$。 |
| **`opp_wait_probs`** & **`opp_owns_probs`** | `[3][34]` / `[B, 3, 34]` | `f32` | 对手 `[0: 下家, 1: 对家, 2: 上家]` 在 `0..34` 种牌上**已校准至 `[0, 1]` 区间**的后验概率：`opp_wait_probs` 已在内部执行精确解析去偏 $\sigma(\ell_{\text{wait}} - \ln 6.0)$（消除训练期 `wait_pos_weight = 6.0` 先验偏移），`opp_owns_probs` 为 $\sigma(\ell_{\text{owns}})$ 暗手持牌后验概率。 |

---

## 3. 模型规模与资源占用指标

- **精确参数量统计**：
  - **`Janri v1`** (`janri_v1_offline.safetensors` / `janri_v1_ppo.safetensors`)：**`21,711,875`**（`21.71M`）参数；
  - **`Janri v2` 纯推理部署版**（`janri_v2_rnad.safetensors` / `janri_v2_soup.safetensors`，已剥离 `v2.oracle_critic.*`）：**`25,136,131`**（`25.14M`）参数（在 `v1` 基础上新增 `V2ExtraStem`、2 层 `d_event = 192` $S_3$ 等变 `EventHistory` 注意力编码器、`AdaRMSNorm` 条件调制层 `v2.cond.*`、全动作等变残差头 `v2.act_eq.*`、`TableValueHead` 与 `51`-bin `HL-Gauss`）；
  - **`Janri v2` 完整训练态检查点**（保留 `v2.oracle_critic.*` 零初始化残差双头 Critic + Oracle `HL-Gauss` 分支）：**`25,291,706`**（`25.29M`）参数（其中 `v2.oracle_critic.*` 仅占 `155,575` 参数，即 `0.62%`）。
- **磁盘 `.safetensors` 文件体积**：
  - **`Janri v1`**：**`86.9 MB (82.9 MiB)`**（默认无损 `FP32`） / **`43.4 MB (41.4 MiB)`**（`--save-bf16`）；
  - **`Janri v2`（推理部署版）**：**`100.5 MB (95.9 MiB)`**（默认无损 `FP32`） / **`50.3 MB (47.9 MiB)`**（`--save-bf16`）。
- **运行时内存 / 显存占用**：
  - `--features pure-cpu` 单实例常驻物理内存（RSS，含 `janri-shanten` 静态五进制表 + 权重 + 零分配激活工作区）：**`< 140 MB`**；
  - `--features libtorch` GPU 推理显存占用（`B = 1..64`）：**`< 450 MB`**。

---

## 4. 开源许可与公平竞技声明 (License & Fair-Play Policy)

1. **开源许可**：`Janri` 的全部源代码、文档规范及模型权重均在 **`MIT` License** 下授权开源发布。
2. **授权使用场景**：
   - 学术界与工业界关于非完美信息多智能体强化学习（`R-NaD`、等变神经网络、非剧透价值估计、盲后验搜索）的科学研究；
   - 明确允许并专为 AI 设立的自动化竞技平台（例如 **`riichi.dev`** 在线 AI 排位赛与本地 `mjai` 锦标赛）；
   - 赛后离线个人牌谱复盘与战术教学分析（`janri review`）。
3. **禁止违规代打（Strict Fair-Play Clause）**：严禁将 `Janri` 挂载于任何禁止 AI 辅助的人类在线麻将对局大厅进行实时作弊或自动化代打。请共同维护立直麻将社区与 AI 竞技生态的健康秩序。
