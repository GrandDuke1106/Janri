# `Janri v2`（`v2_arch_version = 3`）：$S_3$ 等变 `FTT`、`RingHistory` 与解耦 5 列 `Q_oracle`

`Janri v2`（`ModelGeneration::V2`, `v2_arch_version = 3`）使用围绕 `K = 39` 个实体的 6 层 6 子层二维 **Field-Time Transformer (`FTT`, `D = 512`)** Actor、`W = 128` 环形 KV 缓存 `RingHistory` 以及独立的 6 层 3 子层 `Q_oracle` Critic（`OD = 512`），输出 `684` 维原子动作分布，并在同一张量形状下兼容四麻（`num_players = 4`）与三麻（`num_players = 3`）。

完整训练态模型含 **`311` 个张量、`69,914,616`（`69.91M`）** 参数；剥离训练期专用的 `ftt.q_oracle.*`（`113` 个张量、`21,746,821` 参数）后，部署模型保留 **`198` 个张量、`48,167,795`（`48.17M`）** 参数（含独立的 `ftt.critic_cond.fc1.weight`）。

---

## 1. 整体拓扑

```mermaid
flowchart LR
    subgraph Emb["1. 公开实体与条件嵌入"]
        direction TB
        IN["V2EntityObs (K = 39)
            cells [39,76] i16 + cont [39,24] f32
            α ∈ [alpha_min, alpha_max]"]
        KEY["共享序数 Key 嵌入 [21, 512]
            + in_norm + ln(α) 旋转"]
        ACND["Actor 条件: ftt.cond.fc1 [64,6]
            cond_in = [Δw, ||Δw||₁, κ̃]"]
        CCND["Critic 条件: ftt.critic_cond.fc1 [64,6]
            驱动 pub_value 与 TableValueHead"]
        IN --> KEY
    end

    subgraph FTT["2. 6 层 6 子层 FTT Actor (D = 512)"]
        direction TB
        S1["Pre-Spatial MHA (8×64, QK-RMSNorm + 70 桶 rel_bias)
            -> ReLU² FFN (512 -> 1536 -> 512)"]
        TM["Temporal GQA (Q=6×64, KV=2×64, RoPE, W = 128)
            -> ReLU² FFN (512 -> 1536 -> 512)"]
        S2["Post-Spatial MHA (8×64, QK-RMSNorm + 70 桶 rel_bias)
            -> ReLU² FFN (512 -> 1536 -> 512)"]
        S1 --> TM --> S2
    end

    subgraph Ora["3. 独立 6 层 3 子层 Q_oracle (OD = 512)"]
        direction TB
        OIN["独立 q_oracle.embed(V2EntityObs)
            + V2OracleObs (72×34 + 72)
            -> in_norm + ln(α) 旋转"]
        OBLK["6 × [Spatial MHA (8×64) -> Temporal GQA (Q=6,KV=2,W=128) -> ReLU² FFN]
            独立 q_oracle.cond.fc1 [64,6]"]
        ODUEL["全桌 [684, 4_rel, 5] 读出
            前 4 列顺位双向零和 + 第 5 列席位零和素点
            均匀合法均值 Dueling"]
        OIN --> OBLK --> ODUEL
    end

    subgraph Head["4. 部署读出头与辅助头"]
        direction TB
        ACT["Actor 读出头 (684 维)
            34 牌共享 [20] + 全局寄存器 [4]"]
        VAL["pub_value [5] (4 席位共享读出居中素点)
            & TableValueHead [5]"]
        AUX["stop_gradient AuxHidden
            wait / own / danger [3,34] + ending [8]"]
    end

    KEY --> S1
    ACND -.-> FTT
    S2 --> ACT
    S2 -. "detach h" .-> VAL
    CCND -.-> VAL
    S2 -. "detach" .-> AUX
```

---

## 2. $S_3 / S_2$ 等变嵌入、温度旋转与条件拆分

### 2.1 `21` 行共享实体键嵌入 (`ftt.embed.key.weight [21, 512]`)
- 数牌实体 `k in 0..27`：索引第 `k % 9` 行（`0..9`）；
- 字牌实体 `k in 27..34`：索引第 `9..16` 行；
- 相对席位实体 `k in 34..38`：索引第 `16..20` 行（本/下/对/上家）；
- 全局寄存器实体 `k = 38`：索引第 `20` 行。

### 2.2 原生多温度旋转 ($\alpha \in [\alpha_{\min}, \alpha_{\max}]$)
`Janri v2` 将 QRE 熵温度 $\alpha$ 直接作为逐帧输入条件编码：全局寄存器连续通道 `cont[38][14]` 写入 $\ln(\alpha) - \ln(0.003)$，同时嵌入经 `in_norm` 后对通道对 $(x_j, x_{j + D/2})$ 施加保范旋转：

$$
\theta_j = \ln(\alpha) \cdot 10000^{-2j / D}, \qquad
\begin{bmatrix} x'_j \\ x'_{j + D/2} \end{bmatrix} =
\begin{bmatrix} \cos\theta_j & -\sin\theta_j \\ \sin\theta_j & \cos\theta_j \end{bmatrix}
\begin{bmatrix} x_j \\ x_{j + D/2} \end{bmatrix}
$$

- **训练期**：每小局（Stage 1 SL）或每半庄（Stage 2 VRPO 学习者席位）从 `[alpha_min, alpha_max]` 对数均匀采样一次 $\alpha$（默认 `[0.0010, 0.0030]`，对应天凤四麻七段 `0.040 ~ 0.120 pt_7d / nat`；零牌谱从零直训可放宽上界至 `0.0100`），策略损失严格使用该帧自身温度 $\alpha_t$ 对应的 QRE 正则项，保证输入条件与优化目标完全自洽。
- **评测与实盘**：模型权重通过 `ModelConfig.v2_eval_alpha` 持久化评估温度（SL 取几何中心 $\sqrt{\alpha_{\min}\alpha_{\max}}$，RL 取低温内点 $\min(1.2\,\alpha_{\min}, \alpha_{\max})$，默认 `[0.0010, 0.0030]` 下为 `0.0012`）；所有推理端（复式评测、实盘 `bot`、牌谱复盘与盲后验搜索）统一读取该字段，无需手动传参。

### 2.3 `6` 维条件向量与 `ftt.critic_cond` 解耦
`V2RewardCond` 构造 6 维向量 `cond_in = [Δw_0, Δw_1, Δw_2, Δw_3, ||Δw||_1, κ̃]`（天凤四麻精确为 `[0; 6]`），并拆为三个互不耦合的条件投影：
- `ftt.cond.fc1 [64, 6]`：仅服务 Actor 主干 `AdaRMSNorm` 与 `output_cond_gb`；
- `ftt.critic_cond.fc1 [64, 6]`：仅服务 `pub_value` 与 `TableValueHead`（归入非 Actor `AdamW` 组，冻结 Actor 预热期正常更新，部署导出时保留）；
- `ftt.q_oracle.cond.fc1 [64, 6]`：仅服务训练期 `Q_oracle`。

---

## 3. 解耦 `5` 列价值头与均匀合法均值 Dueling `Q_oracle`

### 3.1 `4 顺位 + 1 素点` 精确线性分解
三个价值头每席位均输出 `5` 列：
- **列 `0..4`**：纯顺位概率零和残差 $p_{s,r} - 1/P$（三麻 `r = 3` 或 `s = 3` 为 `0.0`），不混入素点项；
- **列 `4`**：零和终局素点差期望 $(S_s - \bar{S}) / 10\,000$（$S_s$ 含按规则分配的剩余供托棒）。

任意赛制 `(w, κ)` 的效用直接按线性内积合成：

$$
U_{w,\kappa}(v_5) = \sum_{r=0}^{P-1} w_r\,v_5[r] + \kappa\,v_5[4]
$$

各头的零和处理方式：
- **`pub_value`**：用同一组 `fc1 -> SiLU -> fc2` 对 4 个相对席位 `[34..38]` 共享读出 `pv_raw4 [N, 4_rel, 5]`（入参拼接 `h_det` 与未 detach 的 `critic_e_cond`）。顺位列 `0..4` 仅取本家 `rel = 0` 做活跃顺位 1D 减均值；素点列 `4` 在活跃席位 `0..P` 上减席位均值（三麻先屏蔽 `rel = 3` 再减均值，减完再乘 `[1,1,1,0]`）。训练期对全部活跃席位 `0..P` 的素点列联合监督，消除因实体 `34` 含私有槽而产生的偏置；推理期导出 `[rank[0..4], score[0]]`。
- **`TableValueHead`**：输入 `table_obs[48]` 与 `critic_e_cond`，输出 `[5]`；前 4 列做活跃顺位 1D 减均值，第 5 列在整桌 `0..P` 席位拼合时减均值。
- **`Q_oracle`**：`v_fc2 [5, 512]`、`a_tile [400, 512]`、`a_global [80, 512]`。前 4 列在活跃子矩阵 `[0..P, 0..P]` 上做行、列双向零和；第 5 列在活跃席位 `0..P` 上减均值。三麻空间注意力同步对 `2m..8m` 与哑席位实体 `37` 的 Key 列施加 `-1e9f` 掩码。

### 3.2 与策略无关的合法动作均匀均值 Dueling
`Q_oracle` 读出接收显式合法掩码 `mask [BT, 684]`（非法槽掩零，分母取 `max(|A_legal|, 1)`），用均匀合法均值中心化优势：

$$
\tilde{A}(s, a) = A_{\text{raw}}(s, a) - \frac{1}{|A_{\text{legal}}(s)|} \sum_{a' \in A_{\text{legal}}(s)} A_{\text{raw}}(s, a'), \qquad
Q_\theta(s, a) = V_{\text{head}}(s) + \tilde{A}(s, a)
$$

$$
\bar{V}_\pi(s) = V_{\text{head}}(s) + \sum_{a \in A_{\text{legal}}(s)} \pi(a \mid s)\,\tilde{A}(s, a)
$$

这样 $Q_\theta(s, a)$ 仅依赖 `(state, action)`，在 Actor 多大步更新和 Critic 跨轮回放期间不随评估策略 $\pi$ 漂移；策略更新后仅需与 $\pi_{\text{new}}$ 做点积即可得到精确的 $\bar{V}_{\pi_{\text{new}}}(s)$。

### 3.3 `W = 128` 滑窗与自适应激活重计算
Actor 与 `Q_oracle` 在序列长度 $T > 128$ 时施加带状因果掩码 $0 \le t - \tau < 128$，与在线 `V2RingHistory` 逐帧一致。训练反向中当 `B * T > 480`（可由 `--max-uncheckpointed-bt` 配置）时启用逐块激活重计算，小微批跳过重计算以减少前向开销。
