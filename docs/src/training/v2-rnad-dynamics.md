# `Janri v2` 序列预训练、`Soft-VRPO` 与 `Muon` 优化

`Janri v2` 的训练管线由序列预热（`v2_shard.rs` + `v2_sl.rs`，或内置在线蒸馏）与无锚点自博弈强化学习（`v2_vrpo.rs`）两部分组成：
1. **阶段一（底座预热，三选一）**：
   - **路线 1（牌谱序列监督预训练 `make-v2-shards -> train-v2-sl`）**：对天凤凤凰卓 `.zip / .mjson` 牌谱做 136 张牌山还原与状态机校验、掉线局屏蔽及经验贝叶斯玩家分段加权，打包为紧凑 `.jv2shard` 分片（约 `2.5 KB/半庄`），在单机多卡数据并行下联合预训练 `FTT` 策略头、Dueling $Q_{\text{oracle}}$、`pub_value`、`TableValueHead` 与 `AuxHidden`；
   - **路线 2（无牌谱在线蒸馏 `train-v2-vrpo --distill-teacher`）**：由 `janri_v1_ppo.safetensors` 在线生成整小局帧序列并执行 `46 -> 684` 对称手/摸切映射；
   - **路线 3（零先验直训）**：设 `--distill-epochs 0` 直接从随机初始化进入自博弈。
2. **阶段二（Critic 冻结校准）**：冻结 Actor 主干与 `684` 动作头，在多赛制实时 `v2` 自博弈分布上校准防牌山剧透 Dueling $Q_{\text{oracle}}$、`pub_value` 与 `TableValueHead`；
3. **阶段三（0% 锚点纯自博弈）**：不保留任何人类或 `v1` 模型的 KL 惩罚与常驻陪练，通过内存 `264 B/小局` 紧凑句柄跨轮 `Retrace(λ)` Critic 回放、局内多步无偏 `Soft-VRPO` 与凸组合 `Q-boosting` 优势、跨小局双零和 `TableValueHead` 软截断、Actor/Critic 分离 `Muon / AdamW` 混合优化器与 `~15% ~ 20%` PFSP 历史快照联盟自由演化，并在尾段执行 `Greedy Model Soup` 融合。

```mermaid
flowchart LR
    subgraph Pre["1. 序列预热 (v2_sl / 蒸馏 / 4麻迁3麻)"]
        direction TB
        SH["make-v2-shards / Teacher 采样
            牌谱校验 · 经验贝叶斯玩家权重"]
        SL["train-v2-sl 多卡序列预训练
            花色置换增广 · 现代高分段退火"]
        CW["Stage B: 冻结 Actor 校准 Critic
            对齐时序 Q_oracle 与 TableValueHead"]
        SH --> SL --> CW
    end

    subgraph RL["2. 0% 锚点 Soft-VRPO (Q-boosting)"]
        direction TB
        SP["多赛制 RingHistory 增量采样
            264 B/小局紧凑句柄 · 对数采样温度 α"]
        CR["Step ① 跨轮 Critic Replay (冻结 Actor)
            离策 Retrace(λ) 更新时序 Q_oracle"]
        MU["Step ②/③ 刷新 Q-boost 优势 & 大批更新
            逐块重计算 + BF16 · 分离 Muon + AdamW"]
        SP --> CR --> MU
    end

    subgraph Soup["3. 尾段退火与部署"]
        direction TB
        TL["尾段 15% 余弦降学习率 (0.20x)
            高衰减 EMA 保存 tail_epoch_*"]
        MS["janri soup 复式牌山贪心平均
            剥离 ftt.q_oracle.* 导出 48.15M"]
        TL --> MS
    end

    CW --> SP
    MU --> TL
```

---

## 1. 序列预训练 (`make-v2-shards -> train-v2-sl`) 与在线蒸馏 (`Stage A`)

由于 `Janri v2` 采用 `K = 39` 实体输入、`L = 6, D = 512` 二维 `FTT` 与 `684` 维原子动作空间，无法直接加载 `Janri v1`（`46` 维动作）的参数张量。为使主干时序 KV、`AuxHidden` 三家暗手推断与 $Q_{\text{oracle}}$ 快速建立牌理表征，同时不限制后续自博弈的策略上限，`Janri v2` 提供两种预热入口：

### 1.1 天凤凤凰卓紧凑序列分片与多卡监督预训练 (`v2_shard.rs` & `v2_sl.rs`)
1. **状态机全量回放校验与掉线屏蔽 (`make-v2-shards`)**：
   - 直接流式读取标准 `.zip`（兼容 `ZIP64`）或 `.mjson(.gz)` 牌谱，还原 136 张物理牌山并通过 `KyokuState` + `V2TableStepper` 逐帧核验 `684` 维合法动作掩码与终局点数；任何掩码或点数不一致的对局直接丢弃；
   - 若单小局内某席位在非立直状态下连续 $\ge 6$ 巡仅有纯摸切且无吃碰杠立直与和牌，则将该席位小局标记为疑似掉线并从策略监督掩码中剔除；单半庄出现 $\ge 2$ 小局疑似掉线则整场过滤；
   - 严格仅在训练集年份（如 $\le 2025$ 年，将 $2026$ 年留作时间外推验证集）上统计每位玩家的天凤七段配点经验贝叶斯收缩均值 $\hat{\mu}_p = \frac{\sum \text{pt}_{7\text{d}}}{N_p + 120}$，结合对局年代权重生成采样先验（每小局仅按先验抽取 `1` 个席位入批，避免同一记分牌背诵多席位终局顺位）。
2. **两阶段课程与稀疏单热序列更新 (`train-v2-sl`)**：
   - 支持单机多卡数据并行（`--cuda-devices 0,1`），按小局帧长排序交错分发微批以平衡各卡计算负载；上传稀疏动作下标（免去 `[BT, 684]` 稠密分布传输），并用当前策略分布 `probs.detach()` 对 Dueling $Q_{\text{oracle}}$ 做零均值中心化；
   - 前 `75%` 步数在全量经验贝叶斯加权池上训练，后 `25%` 步数（`--elite-tail-fraction 0.25`）切换为 `70%` 现代高水平子集（`year >= 2019` 且 $\hat{\mu}_p \ge +1.0\text{pt}$）与 `30%` 全量池混合退火，保留 `v2.oracle_critic.*` 权重直接移交 `train-v2-vrpo --init-weights`。

### 1.2 无牌谱环境下的在线 `Teacher -> FTT` 序列蒸馏
若无人类牌谱，可通过 `train-v2-vrpo --distill-teacher models/janri_v1_ppo.safetensors` 在线预热：
- 由 `v1_ppo` Teacher 在多规则并行牌桌上对弈生成 `V2EntityObs` 小局序列，并将 `46` 维策略概率投影至 `684` 维合法动作掩码（同种牌的手切与摸切同时合法时赋予 `50% / 50%` 对称概率先验），配合 $S_3$ 随机花色置换增广；
- 无论采用 `train-v2-sl`、四麻向三麻权重热迁移（`adapt-4p-to-3p-sanma`）还是在线蒸馏，进入 Stage C 自博弈后均**不施加任何 KL 散度锚点或常驻人类/V1 对手约束（`0%` 锚点）**，使策略分布可自由偏离人类定式。

---

## 2. Stage C：跨轮 `Retrace(λ)` Critic 回放、多步无偏 VRPO 与 `Q-boosting`

在立直麻将中，单小局内未摸牌山与他家出牌具有较高随机性，而整场半庄又跨越多个独立洗牌的小局。`Janri v2` 通过 **紧凑句柄跨轮 Critic 经验回放**、**局内动作依赖控制变量（VRPO + `Q-boosting`）** 与 **跨小局无手牌势函数（`TableValueHead`）** 降低梯度方差，且严格保持策略梯度无偏。

### 2.1 `264 B/小局` 紧凑动作流存储与三步更新循环
为支持大批量更新而不造成主机内存膨胀，主节点在 `epoch_kyokus` 与跨轮 `critic_replay_buf` 中仅存储 `264 B/小局` 的紧凑动作流句柄 `V2CompactSeatKyoku`（辅以按当前可用物理内存 `<= 25%` 自适应上界的当轮临时展开缓存与 `16 × num_gpus` 微批流式 Rayon 即时重放，同时 `PreparedKyokuTargets` 仅保存稀疏合法动作概率 `legal_old_probs`）。每轮 Stage C 按以下三步顺序更新：
1. **Step ① 跨轮 Critic 经验回放（`freeze_actor = true`）**：将当轮新采样小局与 `critic_replay_buf`（默认容量 `16,384` 小局）中随机抽样的历史小局合并，在完全冻结 Actor 主干、读出头及其 EMA 影子权重的前提下，利用带重要性截断系数 $\bar{c}_t = \lambda_t \min\bigl(1,\, \frac{\pi_{\text{cur}}(a_t \mid I_t)}{\pi_{\text{beh}}(a_t \mid I_t)}\bigr)$ 的离策 **Retrace($\lambda$)** 靶值更新时序 $Q_{\text{oracle}}$、`pub_value` 与 `TableValueHead`；
2. **Step ② 刷新在策 VRPO 靶值与 `Q-boosting` 优势**：在刚更新完毕的时序 $Q_{\text{oracle}}$ 下对当轮序列跑一次 `no_grad` 因果前向，缓存每一帧的旧策略合法分布 $\pi_{\text{old}}(\cdot \mid I_t)$、策略香农熵 $\mathcal{H}_t = -\sum_{a'} \pi_{\text{old}}(a' \mid I_t)\ln\pi_{\text{old}}(a' \mid I_t)$、状态基线 $V_{\text{base}}(s_t) \in \mathbb{R}^4$ 以及已执行动作价值 $Q_{\text{oracle}}(s_t, a_t) \in \mathbb{R}^4$；
3. **Step ③ 大批量在策 Actor + Critic 联合更新（`freeze_actor = false`）**：使用大微批累加（如每步 `1,500+` 小局序列）执行 PPO 裁剪更新与价值回归。

对单小局帧序列 $t = T-1, T-2, \dots, 0$ 逆序计算四顺位零和回溯靶值 $G_{4,t}^{\text{VRPO},\lambda} \in \mathbb{R}^4$（在策阶段 $\pi_{\text{cur}} = \pi_{\text{beh}}$，故 $\bar{c}_{t+1} = \lambda_t$）：

$$
G_{4,t}^{\text{VRPO},\lambda} = r_{4,t} + \gamma_t \Bigl[V_{\text{base}}(s_{t+1}) + \bar{c}_{t+1} \bigl(G_{4,t+1}^{\text{VRPO},\lambda} - Q_{\text{oracle}}(s_{t+1}, a_{t+1})\bigr)\Bigr]
$$

其中边界与步进规则定义为：
1. **小局末帧跨局锚点**：若该小局为整场半庄终局，终局边界值直接取真实结算零和四顺位 `terminal_v_dp`；若半庄尚未结束，则对下一小局开局四家 `table_obs[48]` 同步评估 `TableValueHead` 并投影至行、列双零和子空间 $\hat{V}_{\text{table}}^{(4)}(s_{\text{table}, j+1})$，以混合系数 $\beta_{\text{boot}} = 0.70$ 构造跨局锚点：
   $$
   V_{\text{end}, j} = \beta_{\text{boot}}\,\hat{V}_{\text{table}}^{(4)}(s_{\text{table}, j+1}) + (1 - \beta_{\text{boot}})\,v_{\text{dp}}^{\text{term}}
   $$
2. **被动强制帧无损透传**：当帧 $t+1$ 满足 `legal_count == 1`（他家公开事件下的强制 `NOOP` 帧或本家立直后的强制 `Tsumogiri` 帧）时，强制设 **$\gamma_t = 1.0,\; \lambda_t = 1.0$**（此时该帧唯一合法动作概率为 $1$，由 Dueling 中心化性质有 $Q_{\text{oracle}}(s_{t+1}, a_{t+1}) \equiv V_{\text{base}}(s_{t+1})$，中间被动帧估值精确代数相消，不引入人为 $\lambda$ 截断偏差）；活跃决策帧取 $\gamma_t = 1.0,\; \lambda_t = 0.95$。
3. **严格无偏性与 GAE 退化性质**：
   - 因 $Q_{\text{oracle}}$ 采用 $\pi_{\text{old}}$ 加权零均值 Dueling 合成，对任意 $t+1$ 恒有 $\mathbb{E}_{a_{t+1} \sim \pi_{\text{old}}(\cdot \mid I_{t+1})}\bigl[V_{\text{base}}(s_{t+1}) - \lambda_t Q_{\text{oracle}}(s_{t+1}, a_{t+1})\bigr] = (1 - \lambda_t)V_{\text{base}}(s_{t+1})$，故控制变量项条件期望严格吻合无偏多步回报（不能用有偏的纯零步 $Q_{\text{oracle}}(s_t, a_t) - V_{\text{base}}(s_t)$ 替代多步回溯！）；
   - 当动作优势分支恒为零（$A_{\text{raw}} \equiv 0 \implies Q_{\text{oracle}} \equiv V_{\text{base}}$）时，上式在代数上逐位退化为标准 GAE($\gamma, \lambda$)。

在价值监督侧，用回溯靶值 $G_{4,t}^{\text{VRPO},\lambda}$ 直接回归拟合已执行动作的 $Q_{\text{oracle}}(s_t, a_t)$ 与公开价值头 `pub_value`。

### 2.2 凸组合 `Q-boosting` 与采样温度 $\alpha$ 闭环耦合的优势函数
训练采样期按 `(小局, 席位)` 在对数均匀区间 $\alpha \in [\alpha_{\min}, \alpha_{\max}]$（默认 $[0.002, 0.020]$）独立抽取熵正则温度 $\alpha$（既经保范旋转编码喂入 Actor 输入层，又随紧凑轨迹回传主节点）。在所有 `legal_count >= 2` 的活跃决策帧上，将低方差直接动作估值 $Q_{\text{oracle}}(s_t, a_t)$ 与低偏差多步回溯值 $G_{4,t}^{\text{VRPO},\lambda}$ 按系数 $\beta_q \in [0, 1]$（`--q-boost-mix`，默认 `0.50`）做凸组合（`Q-boosting`），构造与输入温度 $\alpha$ 闭环耦合的无量纲 Soft-VRPO 优势：

$$
\tilde{Q}_{4,t} = \beta_q \, Q_{\text{oracle}}(s_t, a_t) + (1 - \beta_q) \, G_{4,t}^{\text{VRPO},\lambda}
$$

$$
\tilde{A}(s_t, a_t; \alpha) = \frac{\langle w, \tilde{Q}_{4,t} - V_{\text{base}}(s_t) \rangle}{\text{rms}(w)} - \alpha \Bigl(\max\bigl(\ln \pi_{\text{old}}(a_t \mid I_t),\, -12.0\bigr) + \mathcal{H}_t\Bigr)
$$

其中 $\text{rms}(w) = \sqrt{\frac{1}{P}\sum_{r=0}^{P-1} w_r^2}$（四麻 $P = 4$，三麻 $P = 3$）为当前桌赛制权重的物理均方根尺度：
- 因 Dueling 合成满足 $\sum_{a'} \pi_{\text{old}}(a' \mid I_t)\bigl(Q_{\text{oracle}}(s_t, a') - V_{\text{base}}(s_t)\bigr) \equiv 0$，且熵中心化项 $-\alpha(\ln \pi_{\text{old}}(a_t \mid I_t) + \mathcal{H}_t)$ 在 $\pi_{\text{old}}$ 下的条件期望恒等于 $0$，任意 $\beta_q \in [0, 1]$ 均保持零基线中心化性质，并在不动点处对应温度为 $\alpha$ 的量化响应均衡（QRE）；
- 高 $\alpha$ 采样局自然维持宽广探索熵，低 $\alpha$ 采样局（及固定 $\alpha = 0.003$ 的实战推理路径）自然收敛至低熵决策。

---

## 3. Actor / Critic 分离 `Muon + AdamW` 混合正交化优化器

`Janri v2` 在 `libtorch_bridge.cpp` 中实现了按张量几何角色与 Actor / Critic 归属严格分离的 **`Muon + AdamW` 混合优化器**：

| 参数分组 | 覆盖张量范围 | 更新算子与大 Batch RL 推荐学习率 |
| :--- | :--- | :--- |
| **`Muon` Actor 骨干矩阵组**（`72` 个二维张量） | **严格仅限 `ftt.blocks.{0..5}.*` 骨干内部的二维线性投影矩阵**（每层 `12` 个：`pre_spatial`、`temporal`、`post_spatial` 的 `qkv / output` 及三个 `ReLU² FFN` 的 `up / down`，不含 `cond_gb`） | Nesterov 动量（$\mu = 0.95$）+ **5 步 Newton-Schulz 正交化迭代** + $\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$ 尺度缩放 + 解耦权重衰减 `wd_actor = 0.01`；其中 `18` 个拼接 `QKV` 按 `Q / K / V` 分块独立正交化；大 Batch（`~1,540` 小局/步）推荐 `muon_lr = 3.5e-4` |
| **`Muon` Critic 时序块矩阵组**（`12` 个二维张量） | **严格仅限 `ftt.q_oracle.blocks.{0..1}.*` 内部的二维线性投影矩阵**（每层 `6` 个：`spatial`、`temporal` 的 `qkv / output` 及 `FFN` 的 `up / down`） | 独立学习率 `muon_critic_lr`（推荐 `4.5e-4`）+ `wd_critic = 0.01`；拼接 `QKV` 同样按 `Q / K / V` 分块独立正交化，Step ① 冻结 Actor 时仅更新 Critic 组 |
| **`AdamW` Actor 非矩阵与读出组** | 输入嵌入 `ftt.embed.*`、一维 `RMSNorm` 增益与空间关系偏置 `rel_bias`、`AdaRMSNorm` 条件投射 `cond_gb`、以及 **Actor `684` 维末层输出读出头 `ftt.readout.*`** | `AdamW`（$\beta_1 = 0.9, \beta_2 = 0.999$），大 Batch 推荐 `lr_actor = 2.0e-4`（二维读出矩阵应用 `wd_actor = 0.01`，一维归一化与偏置零衰减），冻结 Actor 时 EMA 影子权重同步锁定不变 |
| **`AdamW` Critic & Aux 非块矩阵组** | `ftt.q_oracle.*` 输入/输出读出头、`ftt.pub_value.*`、`ftt.table_value.*` 与 `stop_gradient` 旁路 `ftt.aux.*` | `AdamW`（$\beta_1 = 0.9, \beta_2 = 0.999$），大 Batch 推荐 `lr_critic = 3.8e-4`，`wd_critic = 0.01` |

---

## 4. `~15%` PFSP 历史对手联盟与尾段 `Greedy Model Soup`

1. **PFSP 历史对手池 (`OpponentLeague`)**：为抑制多人博弈中的非传递性循环克制，Stage C 默认配置 `--pfsp-ratio 0.15`（即每桌约 `85%` 席位运行当前学习者、约 `15%` 席位从历史 EMA 快照池按困难度权重 $w_{\text{PFSP}}(i) = \text{clamp}(1 - p_i, 0.05, 0.98)^2$ 抽取，每轮激活 `--active-league-cohort 2` 个历史分群合批推理）。
2. **尾段退火与模型汤融合 (`janri soup`)**：训练最后 `15%` 轮次按余弦日程将 `Muon` 与 `AdamW` 学习率同步降至 `0.20x`，并将 EMA 衰减系数提升至高平滑档（如 `0.9992 ~ 0.9999`），落盘无损 `FP32` 尾段候选 `tail_epoch_*.safetensors`。训练结束后由 `janri soup` 在对称复式验证牌山上执行贪心算术平均，并剥离 `ftt.q_oracle.*` 导出部署权重 `janri_v2_soup.safetensors`。
