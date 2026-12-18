# `Janri v2` 在线序列蒸馏、`Soft-VRPO` 与 `Muon` 优化

`crates/janri-train/src/v2_vrpo.rs`（CLI 命令 `janri train-v2-vrpo`）实现了 `Janri v2` 的三阶段训练管线：
1. **Stage A（可选极速预热）：纯 Rust 在线 `V1 Teacher -> FTT-Student` 整小局序列蒸馏**（同时兼容 `.mjson` 离线序列行为克隆，或省略预热直接从零直训）；
2. **Stage B（Critic 冻结预热）：冻结 Actor 主干与动作头**，在多赛制实时 V2 自博弈序列上预热防牌山剧透 Dueling $Q_{\text{oracle}}$、公开价值头 `pub_value` 与跨小局 `TableValueHead`；
3. **Stage C（零老师锚点纯自博弈）：局内多步无偏 `Soft-VRPO` 控制变量回溯 × 跨小局双零和 `TableValueHead` 软截断 + `Muon / AdamW` 混合优化器 + `~20%` PFSP 历史联盟 + 尾段 `Greedy Model Soup`**。

```mermaid
flowchart LR
    subgraph Warm["Stage A & B: 序列预热"]
        direction TB
        SA["Stage A: 在线 Teacher -> FTT 序列蒸馏
            46->684 对称手/摸切映射 + S₃ 花色增广"]
        SB["Stage B: 冻结 Actor 预热 Critic
            校准 Q_oracle[684][4] & TableValueHead"]
        SA --> SB
    end

    subgraph RL["Stage C: 0% 老师锚点 Soft-VRPO 自博弈"]
        direction TB
        SP["多赛制 RingHistory 增量采样
            按 (小局, 席位) 对数采样温度 α"]
        VR["no_grad 整小局前向缓存 π_old, H_t, Q_oracle
            逆序计算多步无偏 G_4(VRPO, λ) 靶值"]
        MU["分块激活重计算 + BF16 微批累加
            FTT 内部矩阵 Muon + 读出头/嵌入 AdamW"]
        SP --> VR --> MU
    end

    subgraph Soup["收官融合与部署"]
        direction TB
        TL["尾段 15% 余弦降 LR (0.20x)
            + EMA(0.9999) 保存 tail_epoch_*"]
        MS["janri soup 复式牌山贪心平均
            剥离 ftt.q_oracle.* -> 48.15M 部署权重"]
        TL --> MS
    end

    SB --> SP
    MU --> TL
```

---

## 1. Stage A：在线 `Teacher -> FTT-Student` 序列蒸馏与 `.mjson` 兼容

由于 `Janri v2` 采用全新的 `K = 39` 实体输入、`L = 6, D = 512` 二维 `FTT` 与 `684` 维原子动作空间，无法直接拷贝 `Janri v1`（`46` 维动作）的参数张量。为缩短早期盲目探索周期，训练器内置纯 Rust 在线序列蒸馏模式（`--distill-teacher models/janri_v1_ppo.safetensors`）：

1. **高速整小局序列生成与 `46 -> 684` 对称概率映射**：
   - 由 `v1_ppo` Teacher 在多规则并行牌桌上对弈，同时按帧发射契约记录完整的 `V2EntityObs` 小局帧序列（$T_j \le 96$）、防牌山剧透 `HandsOnlyOracleObs`、`AuxHidden` 真值标签以及半庄终局四顺位回报 `terminal_v_dp[4]`；
   - 将 Teacher 的 `46` 维策略概率精确投影到 `v2` 当前合法的 `684` 维原子动作掩码上：当同一张牌的手切（`Tedashi`）与摸切（`Tsumogiri`）在 `684` 掩码中同时合法时，赋予 **`50% / 50%` 对称概率先验**，不人为偏向摸切或空切；
2. **$S_3$ 花色置换序列增广与零锚点切换**：
   - 训练微批对整小局序列（含全部帧的 `V2EntityObs`、`HandsOnlyOracleObs`、`AuxHidden` 标签与 `684` 维目标分布）同步施加随机 $S_3$ 花色置换增广，同时监督策略交叉熵、$Q_{\text{oracle}}$、`pub_value`、`TableValueHead` 与 `AuxHidden`；
   - Stage A（默认 `4 ~ 6` 个 Epoch）与 Stage B（默认 `2 ~ 3` 个 Epoch，冻结 Actor 仅在 `v2` 自身策略分布上校准 Critic）结束后，**Teacher 权重不再参与任何策略损失计算（`0%` 老师锚点）**，完全交由 `Soft-VRPO` 自博弈自由演化。此外也可通过 `--mjson-bc` 传入牌谱目录做离线序列预热，或不传任何预热源直接从随机初始化直训。

---

## 2. Stage C：多步无偏 `Soft-VRPO` 控制变量回溯与闭环 $\alpha$ 温度耦合

在四人麻将中，单小局内未摸牌山与他家出牌具有较高随机性，而整场半庄又跨越 `8 ~ 12` 个独立洗牌的小局。`Janri v2` 通过 **局内动作依赖控制变量（VRPO）** 与 **跨小局无手牌势函数（`TableValueHead`）** 两级机制降低梯度方差，且严格保持策略梯度无偏。

### 2.1 多步无偏 VRPO 四顺位回溯靶值
每轮收集完重放小局序列后，在进入多趟（`--ppo-epochs`）微批更新之前，主节点先用当轮初始权重对全部重放序列跑一次 `no_grad` 因果前向，缓存每一帧的旧策略完整合法分布 $\pi_{\text{old}}(\cdot \mid I_t)$、策略香农熵 $\mathcal{H}_t = -\sum_{a'} \pi_{\text{old}}(a' \mid I_t)\ln\pi_{\text{old}}(a' \mid I_t)$、状态基线 $V_{\text{base}}(s_t) \in \mathbb{R}^4$ 以及已执行动作价值 $Q_{\text{oracle}}(s_t, a_t) \in \mathbb{R}^4$。

对单小局帧序列 $t = T-1, T-2, \dots, 0$ 逆序计算四顺位零和回溯靶值 $G_{4,t}^{\text{VRPO},\lambda} \in \mathbb{R}^4$：

$$
G_{4,t}^{\text{VRPO},\lambda} = r_{4,t} + \gamma_t \Bigl[V_{\text{base}}(s_{t+1}) + \lambda_t \bigl(G_{4,t+1}^{\text{VRPO},\lambda} - Q_{\text{oracle}}(s_{t+1}, a_{t+1})\bigr)\Bigr]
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

### 2.2 与采样温度 $\alpha$ 严格闭环的 `Soft-VRPO` 优势函数
训练采样期按 `(小局, 席位)` 在对数均匀区间 $\alpha \in [\alpha_{\min}, \alpha_{\max}]$（默认 $[0.002, 0.040]$）独立抽取熵正则温度 $\alpha$（既经保范旋转编码喂入 Actor 输入层，又随紧凑轨迹回传主节点）。在所有 `legal_count >= 2` 的活跃决策帧上，构造与该帧输入温度 $\alpha$ 闭环耦合的无量纲 Soft-VRPO 优势（对 $\ln \pi_{\text{old}}(a_t \mid I_t)$ 施加 $\ge -12.0$ 的数值下界保护）：

$$
\tilde{A}(s_t, a_t; \alpha) = \frac{\langle w, G_{4,t}^{\text{VRPO},\lambda} - V_{\text{base}}(s_t) \rangle}{\text{rms}(w)} - \alpha \Bigl(\max\bigl(\ln \pi_{\text{old}}(a_t \mid I_t),\, -12.0\bigr) + \mathcal{H}_t\Bigr)
$$

其中 $\text{rms}(w) = \sqrt{\frac{1}{4}\sum_{r=0}^3 w_r^2}$ 为当前桌赛制权重的确定性物理均方根尺度：
- 熵中心化项 $-\alpha(\ln \pi_{\text{old}}(a_t \mid I_t) + \mathcal{H}_t)$ 在 $\pi_{\text{old}}$ 下的条件期望恒等于 $0$（因为 $\sum_a \pi_{\text{old}}(a)\ln\pi_{\text{old}}(a) = -\mathcal{H}_t$），在固定不动点处精确对应温度为 $\alpha$ 的量化响应均衡（QRE / 玻尔兹曼策略 $\pi^\star(a) \propto \exp(Q^\star(a) / (\alpha\,\text{rms}(w)))$）；
- 由此无需外部磁铁门控或人工 `entropy_floor` 硬回拉：高 $\alpha$ 采样局自然维持宽广探索熵，低 $\alpha$ 采样局（及固定 $\alpha = 0.003$ 的实战推理路径）自然收敛至低熵锐利决策。

---

## 3. `Muon + AdamW` 混合正交化优化器

`Janri v2` 在 `libtorch_bridge.cpp` 中实现了严格按张量几何角色划分的 **`Muon + AdamW` 混合优化器**：

| 参数分组 | 覆盖张量范围 | 更新算子与默认 RL 学习率 |
| :--- | :--- | :--- |
| **`Muon` 内部矩阵组**（共 `72` 个二维张量） | **严格仅限 `ftt.blocks.{0..5}.*` 骨干内部的二维线性投影矩阵**（每层 `12` 个：`pre_spatial`、`temporal`、`post_spatial` 的 `qkv / proj` 及三个 `ReLU² FFN` 的 `w1 / w2`，不含 `cond_gb`） | Nesterov 动量（$\mu = 0.95$）+ **5 步 Newton-Schulz 奇异值正交化迭代** + $\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$ 尺度缩放；其中 **`18` 个拼接 `QKV` 权重按 `Q / K / V` 三个子矩阵分块独立正交化**（空间 MHA 按 `512 / 512 / 512`，时序 GQA 按 `384 / 128 / 128`）；Stage C 默认 `muon_lr = 3.5e-5`，使 PPO `clip_fraction` 稳定落在 `2% ~ 12%` 信任域区间 |
| **`AdamW` Actor 非矩阵与读出组** | 输入嵌入 `ftt.embed.*`、全部一维 `RMSNorm` 增益与空间注意力关系偏置 `rel_bias`、`AdaRMSNorm` 条件投射 `cond_gb`、以及 **Actor `684` 维末层输出读出头 `ftt.readout.*`** | `AdamW`（$\beta_1 = 0.9, \beta_2 = 0.999$），Stage C 默认 `lr_actor = 2.0e-5`，`wd_actor = 0.0` |
| **`AdamW` Critic & Aux 组** | `ftt.q_oracle.*`、`ftt.pub_value.*`、`ftt.table_value.*` 与 `stop_gradient` 旁路 `ftt.aux.*` | `AdamW`（$\beta_1 = 0.9, \beta_2 = 0.999$），Stage C 默认 `lr_critic = 1.5e-4`，`wd_critic = 1e-4` |

---

## 4. `~20%` PFSP 历史对手联盟与尾段 `Greedy Model Soup`

1. **PFSP 历史对手池 (`OpponentLeague`)**：为抑制四人博弈中的非传递性循环克制，Stage C 默认保留 `--pfsp-ratio 0.20`（即每桌约 `80%` 席位运行当前学习者、约 `20%` 席位从历史 EMA 快照池按困难度权重 $w_{\text{PFSP}}(i) = \text{clamp}(1 - p_i, 0.05, 0.98)^2$ 抽取，每轮激活 `--active-league-cohort 3` 个历史分群集中合批推理；若配置了初始 `v1_ppo` 过渡陪练，默认在 `80` 轮后自动退役释放显存）。
2. **尾段退火与模型汤融合 (`janri soup`)**：训练最后 `15%` 轮次按余弦日程将 `Muon` 与 `AdamW` 学习率同步降至 `0.20x`，并将 EMA 衰减系数提升至 `0.9999`，落盘无损 `FP32` 尾段候选 `tail_epoch_*.safetensors`。训练结束后由 `janri soup` 在 4 座对称复式验证牌山上执行贪心算术平均，并剥离 `ftt.q_oracle.*` 导出部署权重 `janri_v2_soup.safetensors`。
