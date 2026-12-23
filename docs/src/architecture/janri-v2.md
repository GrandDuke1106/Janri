# `Janri v2`（`v2_arch_version = 2`）：$S_3$ 等变 `FTT`、`RingHistory` 与独立 6 层全桌 $Q_{\text{oracle}}$

`Janri v2`（`ModelGeneration::V2`, `v2_arch_version = 2`）严格对齐 `FTT`（`arXiv:2611.35759v1`）、`VRPO`（`arXiv:2605.19235v2`）与 `Mikiri` 物理温度/回报量纲，采用围绕 `K = 39` 个持久化实体的 6 层 6 子层二维 **Field-Time Transformer (`FTT`, `D = 512`)** Actor 主干、`W = 128` 时序环形缓存 `RingHistory`、以及**完全独立无共享的 6 层 3 子层全宽全桌中心化 `Q_oracle` Critic (`OD = 512`)**，直接输出 `684` 维单步原子动作分布，并在同一张量形状下同时兼容四人麻将（`num_players = 4`）与三人麻将（`num_players = 3`）。完整训练态模型共 `310` 个张量、**`69,839,253`（`69.84M`）** 参数；剥离仅训练期使用的 `ftt.q_oracle.*`（`113` 个张量、`21,684,708` 参数）后，线上部署模型严格保留 `197` 个张量共 **`48,154,545`（`48.15M`）** 参数。在加载权重与 `ensure_oracle_critic` 中强制校验 `v2_arch_version == 2`，直接硬拦截任何旧版 V2 权重。

---

## 1. 整体架构拓扑

```mermaid
flowchart LR
    subgraph Emb["1. 公开实体与条件嵌入 (Actor)"]
        direction TB
        IN["V2EntityObs (K = 39)
            cells [39,76] i16 + cont [39,16] f32
            rc[14] = ln(α) - ln(0.003)"]
        KEY["共享序数 Key 嵌入 [21, 512]
            + in_norm + Mikiri ln(α) 旋转"]
        CND["多规则条件向量 c_rule = [Δw, ||Δw||₁]
            -> AdaRMSNorm(x, c) 调制"]
        IN --> KEY
    end

    subgraph FTT["2. 6 层 6 子层 FTT Actor (D = 512)"]
        direction TB
        S1["Pre-Spatial MHA (8×64, QK-RMSNorm + 70 桶 rel_bias)
            -> ReLU² FFN (512 -> 1536 -> 512)"]
        TM["Temporal GQA (Q=6×64, KV=2×64, RoPE, W = 128 滑窗掩码)
            -> ReLU² FFN (512 -> 1536 -> 512)"]
        S2["Post-Spatial MHA (8×64, QK-RMSNorm + 70 桶 rel_bias)
            -> ReLU² FFN (512 -> 1536 -> 512)"]
        S1 --> TM --> S2
    end

    subgraph Ora["3. 独立 6 层 3 子层全桌 Q_oracle (OD = 512)"]
        direction TB
        OIN["独立 q_oracle.embed(V2EntityObs)
            + 容量感知 V2OracleObs (72×34 + 72)
            -> in_norm + Mikiri ln(α) 旋转"]
        OBLK["6 × [Spatial MHA (8×64) -> Temporal GQA (Q=6,KV=2,W=128) -> ReLU² FFN]
            独立 q_oracle.cond AdaRMSNorm(Δw)"]
        ODUEL["全桌 [684, 4_rel, 4_rank] 读出
            活跃 [0..P, 0..P] 双向零和 + π 加权 Dueling"]
        OIN --> OBLK --> ODUEL
    end

    subgraph Head["4. 部署读出头与旁路辅助头"]
        direction TB
        ACT["Actor 读出头 (684 维)
            34 牌共享 [20] + 全局寄存器 [4]"]
        VAL["公开价值头 pub_value [4]
            & 局首计分板 TableValueHead [4]"]
        AUX["stop_gradient 旁路 AuxHidden
            wait / own / danger [3,34] + ending [8]"]
    end

    KEY --> S1
    CND -.-> FTT
    S2 --> ACT
    S2 --> VAL
    S2 -. "detach" .-> AUX
```

---

## 2. $S_3 / S_2$ 花色硬等变嵌入与 `Mikiri` `ln(α)` 旋转编码

### 2.1 `21` 角色共享实体键嵌入 (`ftt.embed.key.weight [21, 512]`)
为确保万（`0..9`）、筒（`9..18`）、索（`18..27`）三门数牌在网络输入端不含任何区分花色编号的静态分量，39 个实体按对称等价类映射到 `21` 行共享键嵌入：
- **数牌实体 `k in 0..27`**：统一索引第 `k % 9` 行（`0..9`）；
- **字牌实体 `k in 27..34`**：分别索引第 `9..16` 行（`E, S, W, N, P, F, C`）；
- **相对席位实体 `k in 34..38`**：分别索引第 `16..20` 行（本/下/对/上家）；
- **全局寄存器实体 `k = 38`**：索引第 `20` 行，且连续特征 `cont[38][14]` 编码中心化对数温度 $\ln(\alpha) - \ln(0.003)$。

### 2.2 对齐 `Mikiri` 的输入层保范旋转温度编码
在实战与评测中默认采用低温 $\alpha_{\text{eval}} = 0.003$（在天凤四麻七段配点下精确对应 $0.120\text{ pt}_{7\text{d}} / \text{nat}$）；自博弈训练期每场半庄开局采样一次整桌共享温度 $\alpha \in [0.0024, 0.0038]$。Actor 与 `Q_oracle` 嵌入层经 `in_norm` 后，对前后半切分通道对 $(x_j, x_{j + D/2})$（$j \in \{0, \dots, D/2 - 1\}$）统一施加 `Mikiri` 旋转：

$$
\theta_j = \ln(\alpha) \cdot 10000^{-2j / D}, \qquad
\begin{bmatrix} x'_j \\ x'_{j + D/2} \end{bmatrix} =
\begin{bmatrix} \cos\theta_j & -\sin\theta_j \\ \sin\theta_j & \cos\theta_j \end{bmatrix}
\begin{bmatrix} x_j \\ x_{j + D/2} \end{bmatrix}
$$

---

## 3. Actor 6 层 6 子层 `FTT` 与防剧透容量感知独立 6 层全桌 $Q_{\text{oracle}}$

### 3.1 Actor 6 层对称主干与 `W = 128` 滑窗因果一致性
Actor 主干由 `L = 6` 个 `D = 512`、`FFN = 1536` 的 6 子层 `FTT` Block 组成（`Pre-Spatial MHA -> ReLU² FFN -> Temporal GQA -> ReLU² FFN -> Post-Spatial MHA -> ReLU² FFN`）。当序列前向长度 $T > W$（`ftt_window = 128`）时，Actor 与 `Q_oracle` 的时序注意力同步施加带状因果窗口掩码 $0 \le t - \tau < W$，确保序列并行前向与在线 `V2RingHistory` 逐位一致。双 6 层主干均开启逐层激活重算（Per-Block Gradient Checkpointing），反传时逐层精确回传并累加 `e_cond` / `ora_e_cond` 对 `ftt.cond.fc1` 与 `ftt.q_oracle.cond.fc1` 的梯度。

### 3.2 容量感知防剧透 `V2OracleObs`（`72×34` 空间 + `72` 全局，编译期零 `Wall` 访问）
保持 `Janri v1` 的 `HandsOnlyOracleObs (24×34 + 24)` 完全不动，为 `Janri v2` 独立定义 `V2OracleObs`：
- **编译期零牌山剧透 (`V2OracleHandsView<'a>`)**：仅借用活跃对手的 `(&HandCounts, &[MeldInfo], FuritenState, seat_wind)`、本家持牌掩码 `hero_held_mask`、场风与观察者无关的公开死牌计数 `public_dead_counts: [u8; 34]`，物理上无法访问 `Wall` / `yama` / `rinshan` / 未翻宝牌；整桌重放时每个 `table_tick` 对每个活跃席位 `s in 0..P` **仅调用 1 次** `compute_private_distances_public_capped`，同时复用于席位 `s` 的 `V2EntityObs` 与其余 $P - 1$ 家的 `V2OracleObs`。
- **统一剩余最少摸牌数解码 `decode_dp_prox(d)`**：对 `janri-shanten` 的 `d = kind * 9 + v.min(8)`（`d < 0` 缺失，`d >= 18` 物理不可达如副露后七对子），当 `d < 0 || d >= 18`（或三麻 `2m..8m`）时严格返回 `0.0`，当 `0 <= d < 18` 时返回 $(9 - (d \bmod 9)) / 9.0 \in \{1/9, \dots, 1.0\}$。
- **容量感知与空听振听规则**：记公开残余容量 $c_{\text{rem}}(t) = \max(0, 4 - \text{opp\_hand}[t] - \text{public\_dead}[t])$。每家 `24` 个空间通道包含手牌张数温度计（`4`）、赤五（`1`）、容量加权进张（`1`）、容量感知有效真待牌（`1`）、滤除 4 张全死空听且非振听的本家持牌直击荣和危险（`1`）以及 `16` 个 $S_3$ 等变 `tile_struct` 役种接近度通道；**振听判定**继续使用无死牌扣减的静态待牌掩码 `raw_waits_mask`（严格保留“打过 4 张全死空听牌仍触发真舍牌振听”的官方规则）。每家 `24` 维全局特征包含 `5` 桶向听 one-hot、`3` 振听标志与 `16` 个 $S_3$ 不变 `seat_yaku` 标量。

### 3.3 独立 6 层全宽 `Q_oracle` 与 `[N, 684, 4_rel, 4_rank]` 活跃维双向零和读出
1. **输入层暗手早期融合**：`ftt.q_oracle.embed.*` 独立编码 `V2EntityObs` 得 `raw [N, 39, 512]`；牌实体 `0..34` 叠加 `ora_tile_proj(72 -> 512)`，对手席位实体 `35..38`（`rel = 1, 2, 3`）叠加**无偏置 `ora_seat_proj(24 -> 512, bias = false)`** 并对 `rel >= P` 显式掩零（确保三麻哑席位实体 `37` 零泄漏），随后统一经过 `q_oracle.embed.in_norm` 与 `Mikiri` `ln(α)` 旋转，送入 6 层 3 子层时空交互块（`Spatial MHA 8×64 -> Temporal GQA Q=6×64, KV=2×64, W=128 -> ReLU² FFN 512->1536->512`）与独立 `q_oracle.cond` `AdaRMSNorm(Δw)`。
2. **全桌 4 席位 × 4 顺位双向零和 Dueling 合成**：
   - 状态基线 `v_base [N, 4_rel, 4_rank]` 由 `[z_out[:, 34+rel, :], z_out[:, 38, :], ora_e_cond]` 经共享 `v_fc1 -> SiLU -> v_fc2` 读出；动作优势 `a_raw [N, 684, 4_rel, 4_rank]` 由 `a_tile(512 -> 20×16)` 与 `a_global(512 -> 4×16)` 读出；
   - 对四麻 $P = 4$ / 三麻 $P = 3$（三麻在 `39×39` 空间注意力上同步对 `2m..8m` 与哑席位实体 `37` 共 8 个死实体 Key 列施加 `-1e9f` 掩码，确保死列权重严格为 `0` 且保持 `$S_2$` 等变），先将 `rel >= P` 与 `rank >= P` 置 `0.0`，仅在活跃子矩阵 `[0..P, 0..P]` 上依次减去顺位均值（`/ P`）与相对席位均值（`/ P`），再按当前评估策略 $\pi$ 做 Dueling 中心化（主动多动作帧仅监督执行动作 $Q_{\text{oracle}}(s, a_t)$ 以保持离策略不动点无偏，强制单动作帧保留 `0.25 * v_base_mse` 锚定长序列基线）：

$$
Q_{\text{oracle}}(s, a)[\text{rel}, r] = V_{\text{base}}(s)[\text{rel}, r] + A_{\text{raw}}(s, a)[\text{rel}, r] - \sum_{a' \in \mathcal{A}_{\text{legal}}(s)} \pi(a' \mid I)\,A_{\text{raw}}(s, a')[\text{rel}, r]
$$
