# `Janri v2` 序列预训练、全动作双重鲁棒 `VRPO` 与 `Muon` 优化

`Janri v2`（`v2_arch_version = 3`）的标准管线为两阶段训练：**Stage 1 离线凤凰牌谱序列监督预训练 (`train-v2-sl`)** $\to$ **Stage 2 多赛制全动作双重鲁棒 `VRPO` 自博弈强化学习 (`train-v2-vrpo`)**。Stage 1 属于可选热启动：在 `train-v2-vrpo` 中省略 `--init-weights` 并传入 `--warmup-critic-epochs 0`，即可由 `JanriWeights::init` 随机初始化 `v2_arch_version = 3` 权重，直接在不依赖人类牌谱的条件下从零开始纯自对弈训练。

```mermaid
flowchart LR
    subgraph S1["Stage 1: 离线牌谱序列 SL (train-v2-sl)"]
        direction TB
        SH["凤凰牌谱 .jv2shard
            全桌 [4_rel, 5] 终局靶值 + V2OracleObs"]
        JSL["JointSl 36,000 步 (96 席位小局/步, α ∈ [0.0010, 0.0030])
            全局 (W_active, N_valid, B_tbl) 分母归一
            冷启动斜坡 EMA (0.9992 -> 0.9998)"]
        SH --> JSL
    end

    subgraph S2["Stage 2: 多赛制全动作 DR-VRPO (train-v2-vrpo)"]
        direction TB
        SP["Step 0: 128 桌并发 RingPool 自博弈
            80% 同策略 + 20% PFSP 历史快照
            α ∈ [0.0010, 0.0030] · 紧凑整半庄回放池 (seat_alphas)"]
        ACT["Step 1: 更新 Actor (ActorOnly, 4 宏步)
            Pearson χ² ≤ 0.015 公开信任域门控
            全 684 动作稠密梯度 + 采样残差 + KL(π || Unif)"]
        CRT["Step 2: 更新 Critic (2 遍 × 16 宏步)
            当轮新局 CriticWithPubAux
            1,024 场回放池 CriticOnlyNoAux"]
        EMA["Step 3: 每轮 1 次 EMA (0.996 / 尾段 0.9985)
            FTT Eq.(C.3) 学习率退火 (无温度坍缩)"]
        SP --> ACT --> CRT --> EMA
    end

    JSL --> SP
```

---

## 1. IEEE `FP32` `Muon (match_rms_adamw)` 与参数分组

1. **禁用 `TF32` 的 `FP32` 正交化**：C++ 引擎初始化时关闭 cuBLAS/cuDNN `TF32`（显式 `BF16` 前向仍走 Tensor Core）。`step_v2_muon_adamw` 在 `FP32` 下执行 5 步 Newton-Schulz 正交化（系数 `(3.4445, -4.7750, 2.0315)`，Nesterov 动量 `0.95`），并使用 `match_rms_adamw` 缩放 $\sqrt{\max(\text{rows}, \text{cols}) / 19}$。
2. **参数分组**：
   - **`Muon` 组（`muon_wd = 0.01`）**：仅包含 Actor 6 层 `ftt.blocks.{0..5}.*` 内部 `72` 个二维权重矩阵和 `Q_oracle` 6 层 `ftt.q_oracle.blocks.{0..5}.*` 内部 `36` 个二维权重矩阵（融合 `QKV` 按 `Q/K/V` 分块独立正交化）。
   - **`AdamW` 组（`wd = 0.0`）**：其余全部参数，包括嵌入、一维归一化、偏置、`rel_bias`、`ftt.cond.*`、`ftt.critic_cond.*`、`ftt.q_oracle.cond.*` 与全部读出头。
   - **独立裁剪**：Actor 与非 Actor 参数永远分别计算 L2 梯度范数并裁剪至 `1.0`。

---

## 2. Stage 1：离线序列预训练 (`train-v2-sl`)

- 重放 `.jv2shard` 时对活跃席位生成 `[4_rel, 5]` 终局靶值（前 4 列纯顺位概率残差，第 5 列终局素点差）和 `72` 通道 `V2OracleObs`，每小局从 `[alpha_min, alpha_max]`（默认 `[0.0010, 0.0030]`）对数均匀采样 $\alpha$ 并开启 $S_3$（三麻 $S_2$）花色置换增广；权重元数据保存几何中心 `v2_eval_alpha`。
- 全局分母 `(W_active, N_valid, B_tbl)` 跨微批累加对齐；冷启动 `EMA` 衰减取 $\min(\text{decay}, (1 + 9\cdot\text{step})/(10 + 9\cdot\text{step}))$，热启动直接取 `decay`。最后 `25%` 步数按 `70:30` 从互斥精英池抽取 `2019+` 且 $\hat{\mu}_p \ge +1.0\text{pt}$ 的现代高水平子集。

---

## 3. Stage 2：全动作双重鲁棒 `VRPO` (`train-v2-vrpo`)

### 3.1 整半庄回溯与非学习者席位隔离 (`lambda_kyoku = 1.0, gae_lambda = 0.99`)
每半庄按小局 $m = M - 1 \dots 0$ 逆序回溯（终局 $G_{\text{after}} = \text{terminal\_v5\_all}$；跨局取 `lambda_kyoku = 1.0` 直接传回下一局开局价值）。在小局内同步 `table_tick` 上，仅将满足 `is_learner[s]` 的活跃决策席位纳入集合 $M_k$（混桌历史对手自动视作环境转移）：
- **$M_k = \varnothing$**：$G_{\text{before}} = \gamma G_{\text{after}}$；
- **$|M_k| = 1$（单学习者 `Retrace(λ)`）**：$c_k = \exp(\mathrm{clamp}(\delta\ell_{k,j}, -20, 0))$，$Y_{k,j} = G_{\text{after}}$，$G_{\text{before}} = \gamma(\bar{V}_k^{(j)} + \lambda c_k(G_{\text{after}} - Q_{k,\text{exec}}^{(j)}))$；
- **$|M_k| \ge 2$（多人同巡鸣牌双重稳健反事实修正）**：单席位目标 $Y_{k,j}$ 保留留一法重要性比率 $\tilde{\rho}_{k,-j} \le \bar{\rho} = 4.0$，回传 `g_before` 的迹权重截断在 $\rho_{\text{trace}} \le 1.0$。

标量优势经 `V2RewardCond` 含协方差总尺度 $\mathrm{rms}_{\text{total}}(w, \kappa, P)$ 投影到物理回报尺度（四麻 $C_{\text{scale}}(4) = \frac{9\sqrt{14}}{16} \approx 2.1047$，`1.0` 单位对应天凤七段 `40 pt`；三麻 $C_{\text{scale}}(3) = \frac{12\sqrt{14}}{19} \approx 2.3628$）：

$$
\hat{A}_{\text{phys}}(v_5; w, \kappa, P) = C_{\text{scale}}(P) \cdot \frac{\sum_{r=0}^{P-1} w_r v_5[r] + \kappa v_5[4]}{\mathrm{rms}_{\text{total}}(w, \kappa, P)}
$$

### 3.2 三个价值头的加权 L2 损失 (`w_score = 0.25`)
对误差 $E = \hat{Y} - G$ 使用每席位同尺度的无偏加权 L2：
- **`TableValueHead`**：$\frac{1}{2 B_{\text{tbl}}}\sum\bigl(\sum_{r<P} E_r^2 + 0.25\,E_4^2\bigr)$；
- **`pub_value`**：顺位列仅监督本家 `rel = 0`，素点列联合监督全部活跃席位 `0..P` 的席位中心化输出（保留 `t_valid = 1` 全帧，不屏蔽被动截胡帧）：
  $$\mathcal{L}_{\text{pub}} = \frac{1}{N_{\text{pub}}}\sum t_{\text{valid}}\cdot \frac{1}{2}\Bigl(\sum_{r<P} E_{0,r}^2 + \frac{0.25}{P}\sum_{s<P} E_{s,4}^2\Bigr)$$
- **`Q_oracle`**：`q_mse` 监督执行动作 $Q_\theta(s, a_t)$；`v_mse` 仅在强制单动作帧（`|A_legal| == 1`）监督 $V_{\text{head}}(s)$，避免回放期行为策略偏置。

### 3.3 Pearson $\chi^2$ 公开信任域门控的全 `684` 动作双重鲁棒梯度
Step 1 导出本家全合法动作优势 $A_Q^{\text{scalar}}(s_t, a)$（以策略期望 $\bar{V}_{\pi_{\text{old}}}$ 中心化）与 `old_probs` $\pi_{\text{old}}(\cdot \mid o_t)$，计算残差 $R_t = \hat{A}_{\text{phys}}(Y_t[0] - Q_\theta(s_t, a_t)[0])$（不减全局均值）和总优势 $A_t^{\text{total}} = A_Q^{\text{scalar}}(s_t, a_t) + R_t$，用全轮活跃帧无偏标准差 $\sigma_{\text{epoch}}$ 归一化得 $\tilde{A}_Q$ 与 $\tilde{R}_t$。

在 4 个 `ActorOnly` 宏步中，对活跃帧定义仅依赖公开观测 $o_t$ 的 Pearson $\chi^2$ 门控：

$$
g_{\text{tr}}(o_t) = \mathbb{I}\!\left[\sum_{a \in A_{\text{legal}}(o_t)} \frac{\bigl(\pi_\theta(a \mid o_t) - \pi_{\text{old}}(a \mid o_t)\bigr)^2}{\max\bigl(\pi_{\text{old}}(a \mid o_t),\, 10^{-8}\bigr)} \le 0.015\right]
$$

- **域内（$g_{\text{tr}}(o_t) = 1$）**：
  $$\ell_t(\theta) = -\sum_{a \in A_{\text{legal}}(o_t)} \pi_\theta(a \mid o_t)\,\tilde{A}_Q(s_t, a) - \exp\!\bigl(\mathrm{clamp}(\ln\pi_\theta(a_t) - \ln\pi_{\text{old}}(a_t), -20, 8)\bigr)\cdot \text{beh\_corr}_t \cdot \tilde{R}_t + \frac{\alpha_t}{\sigma_{\text{epoch}}}\,\mathrm{KL}\!\bigl(\pi_\theta \,\|\, \mathrm{Unif}(A_{\text{legal}})\bigr)$$
  门控仅依赖 $o_t$，且对 $a_t \sim \pi_{\text{old}}$ 取期望时两项中的 $Q_\theta(s_t, a)$ 精确抵消，不引入对手暗手泄漏；正则项直接使用该帧自身观测温度 $\alpha_t$，单次优化同时对齐整个温度区间上的量化响应均衡。
- **域外（$g_{\text{tr}}(o_t) = 0$）**：切换为平滑回拉项 $-0.25 \sum_{a \in A_{\text{legal}}(o_t)} \pi_{\text{old}}(a \mid o_t)\ln\pi_\theta(a \mid o_t)$，避免推向均匀分布引起熵膨胀。

### 3.4 训练日程、PFSP 联赛池与退火
1. **Stage B（牌谱热启动默认 `48` 轮；从零直训传 `0`）**：冻结 Actor，全桌 4v0 预热 `Q_oracle`、`ftt.critic_cond`、`pub_value` 与 `TableValueHead`；末轮调用 `v2_update_ema(0.0, false)` 将预热权重同步至 `ema_params` 并归档 `stage_b_warmed_v3.safetensors`。若省略 `--init-weights` 从零开始纯自对弈，需将 `--warmup-critic-epochs` 设为 `0`，让 Actor 与 `Q_oracle` 从第 1 轮起同步演化。
2. **Stage C（`80%` 同策略 + `20%` V2 历史快照池）**：`games_per_epoch = 128`、`actor_macro_steps = 4`、`critic_macro_steps = 16`、`critic_replay_games = 1024`。前 `12` 轮对 `actor_lr` 做 `0.1 -> 1.0` 线性预热。Step 2 先从旧回放池抽样再压入当轮新局，`aux_loss` 仅统计 `CriticWithPubAux` 步。
3. **原生多温度采样、学习率退火与续训**：每场半庄的活跃学习者席位共享一次对数均匀采样的温度 $\alpha \in [\alpha_{\min}, \alpha_{\max}]$（保证同桌 `Q_oracle` 20 维靶值与回溯迹温度自洽），而混桌 PFSP 历史对手座位各自使用其快照持久化的 `v2_eval_alpha`，并统一以 `seat_alphas: [f32; 4]` 写入轨迹包。SL 热启动默认 `[0.0010, 0.0030]`（上界 `0.0030` 锚定牌谱门清牌效，`LogUniform` 天然有 `36.9%` 落在 `[0.0010, 0.0015]`、`50.0%` 落在 `[0.0010, 0.00173]`）；零牌谱从零直训建议放宽至 `[0.0010, 0.0100]` 以兼顾早期探索。模型持久化评估温度取低温内点 `v2_eval_alpha = min(1.2 * alpha_min, alpha_max)`（默认 `0.0012`）。记 `i = max(1, epoch - warmup)`，当 `i > T_stable` 时仅按 $f(i) = \min(1, T_{\text{stable}}/i)$ 缩放学习率（Actor $\propto f(i)$，Critic $\propto \sqrt{f(i)}$），不对熵温度做不可逆降温，因此高温主干与后续续训无需重设课程即可无缝延续；每轮结束更新 1 次 EMA（高原期 `0.996`，退火尾段 `0.9985`），并周期性保存 `tail_epoch_*.safetensors` 供 `janri soup` 融合。
