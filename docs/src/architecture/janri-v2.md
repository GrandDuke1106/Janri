# `Janri v2`：$S_3$ 等变二维 `FTT`、`RingHistory` 与 Dueling $Q_{\text{oracle}}$

`Janri v2`（`ModelGeneration::V2`）采用围绕 `K = 39` 个持久化实体的二维 **Field-Time Transformer (`FTT`)** 主干与 **`W = 128` 时序环形缓存 `RingHistory`**，直接输出 `684` 维单步原子动作分布，并在同一张量形状下同时支持四人麻将（`num_players = 4`）与三人麻将（`num_players = 3`）。完整训练态模型含 `240` 个张量共 **`50,436,933`**（`50.44M`）参数；剥离仅训练期使用的 `ftt.q_oracle.*` 后，线上部署模型含 `197` 个张量共 **`48,154,545`**（`48.15M`）参数。

---

## 1. 整体架构拓扑

```mermaid
flowchart LR
    subgraph Emb["1. 实体与条件嵌入"]
        direction TB
        IN["V2EntityObs (K = 39)
            cells [39,76] i16 + cont [39,16] f32"]
        KEY["共享序数 Key 嵌入 [21, 512]
            + log(α) 保范旋转温度编码"]
        CND["多规则条件向量 c_rule = [Δw, ||Δw||₁]
            -> AdaRMSNorm(x, c) 调制"]
        IN --> KEY
    end

    subgraph FTT["2. 6 层对称 Field-Time Transformer (D = 512)"]
        direction TB
        S1["Pre-Spatial MHA (8×64, QK-RMSNorm)
            70 类 39×39 有向序数差/三色/席位偏置
            -> ReLU² FFN (512 -> 1536 -> 512)"]
        TM["Temporal GQA (Q=6×64, KV=2×64, RoPE)
            读写 W = 128 RingHistory 时序滑窗
            -> ReLU² FFN (512 -> 1536 -> 512)"]
        S2["Post-Spatial MHA (8×64, QK-RMSNorm)
            -> ReLU² FFN (512 -> 1536 -> 512)"]
        S1 --> TM --> S2
    end

    subgraph Head["3. 等变读出头与旁路辅助头"]
        direction TB
        ACT["Actor 读出头 (684 维)
            34 牌共享 [20] + 全局寄存器 [4]"]
        VAL["公开价值头 pub_value [4]
            & 局首无手牌 TableValueHead [4]"]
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

## 2. $S_3$ 花色硬等变嵌入与 `log(α)` 温度旋转编码 (`ftt.embed.*`)

### 2.1 `21` 角色共享实体键嵌入 (`ftt.embed.key.weight [21, 512]`)
为确保万（`0..9`）、筒（`9..18`）、索（`18..27`）三门数牌在网络输入端不含任何区分花色编号的静态分量，39 个实体按对称等价类映射到 `21` 行共享键嵌入：
- **数牌实体 `k in 0..27`**：统一索引第 `k % 9` 行（`0..9`，即三门花色的 `1..9` 严格共享同一组序数几何向量）；
- **字牌实体 `k in 27..34`**：分别索引第 `9..16` 行（`E, S, W, N, P, F, C`）；
- **相对席位实体 `k in 34..38`**：分别索引第 `16..20` 行（本/下/对/上家）；
- **全局寄存器实体 `k = 38`**：索引第 `20` 行。

离散槽位矩阵 `cells[39, 76]` 通过全局偏移词表 `ftt.embed.cell.weight [V2_CELL_VOCAB, 512]` 对所有非 `-1` 激活槽求和，再叠加连续特征投影 MLP（`16 -> 512`）与上述共享键嵌入。

### 2.2 保范旋转温度编码 (`log(α)` Rotary Conditioning)
在量化响应均衡（QRE）探索与 `Soft-VRPO` 训练中，不同小局/席位在对数均匀区间采样熵温度 $\alpha \in [\alpha_{\min}, \alpha_{\max}]$（实战与评测固定低温 $\alpha = 0.003$）。输入层令 $u = \ln(\alpha / 0.01)$，利用固定频率组 $\omega_m$ 对嵌入向量的相邻偶数/奇数维通道对 $(x_{2m}, x_{2m+1})$ 施加正交二维平面旋转：

$$
\begin{bmatrix} x'_{2m} \\ x'_{2m+1} \end{bmatrix} = \begin{bmatrix} \cos(u\,\omega_m) & -\sin(u\,\omega_m) \\ \sin(u\,\omega_m) & \cos(u\,\omega_m) \end{bmatrix} \begin{bmatrix} x_{2m} \\ x_{2m+1} \end{bmatrix}
$$

该旋转变换严格保持特征向量的欧氏范数不变（$\lVert x' \rVert_2 \equiv \lVert x \rVert_2$），无需调节后续 `RMSNorm` 尺度即可将当前探索温度精确传递给策略网络。

---

## 3. 对称 6 子层 `FTT` 主干与 `W = 128` `RingHistory`

主干由 `L = 6` 个同构 `FTT` Block 串联组成（隐层宽度 `D = 512`，前馈激活函数采用稀疏性良好的平方修正线性单元 $\text{ReLU}^2(z) = (\max(0, z))^2$，中间维度 `1536`）。每个 Block 包含 **6 个对称子层**：

1. **`Pre-Spatial MHA`（`8` 头 × `64` 维，`QK-RMSNorm`）**：在同一时间帧的 `39` 个实体之间交换空间信息。注意力 logit 叠加 **`70` 类有向结构关系偏置表 `rel_bias [8, 70]`**（对 `39×39` 实体对预计算拓扑关系 ID）：
   - 数牌对数牌：同花色有向序数差 $\Delta r = r_j - r_i \in [-8, +8]$（共 `17` 类，显式区分 `2->3` 上顺与 `3->2` 下顺）、异花色同序数三色边（`1` 类）、异花色异序数边（`1` 类）；
   - 字牌内部关系（同字牌、风牌间、三元牌间、风-三元间）及牌-席位、席位间（`4×4` 有向相对座次）、全局寄存器交互边。
   由于所有 `70` 类关系仅依赖“是否同花色”与“序数差”，完全不依赖花色编号 `0/1/2`，`39×39` 空间注意力严格满足 $S_3$ 花色置换等变。
2. **`Pre-Spatial ReLU² FFN`（`512 -> 1536 -> 512`）**。
3. **`Temporal GQA`（分组查询时序注意力：`Q = 6` 头 × `64` 维，`KV = 2` 头 × `64` 维，`RoPE` + `QK-RMSNorm`）**：对每个持久化实体 $k \in \{0..38\}$ 独立沿时间轴 $t \le t_{\text{cur}}$ 聚合历史轨迹，读写窗口长度 **`W = 128`** 的环形缓存 `RingHistory`（因帧发射契约下单小局总帧数 $\le 96 < 128$，整小局零截断、零失忆）。
4. **`Temporal ReLU² FFN`（`512 -> 1536 -> 512`）**。
5. **`Post-Spatial MHA`（`8` 头 × `64` 维，`QK-RMSNorm` + `70` 类关系偏置）**：在融合时序记忆后再次执行跨牌/跨席位空间推理（例如将对手第 3 巡手切 `5p`、第 6 巡手切 `2p` 的时序特征与当前牌面壁牌/安牌特征联合交互）。
6. **`Post-Spatial ReLU² FFN`（`512 -> 1536 -> 512`）**。

所有子层前置归一化均采用零初始化多赛制 **`AdaRMSNorm(x, Δw)`**：

$$
\text{AdaRMSNorm}(x, c) = \frac{x}{\text{RMS}(x)} \odot g \odot \bigl(1 + \gamma_l(c)\bigr) + \beta_l(c), \qquad c = e_{\text{cond}}\bigl([\Delta w \parallel \lVert\Delta w\rVert_1]\bigr)
$$

### 三种 `RingHistory` 执行模式与显存控制
- **在线单步增量推理 (`T = 1`)**：每发射一帧仅计算当前帧 `[B, 39, 512]`，将 `2` 个 KV 头写入环形缓冲区槽位 `step % 128`；
- **零拷贝分支探测 (`V2RingHistory::probe`)**：在盲后验搜索或受限动作重评时，只读借用父环已提交的历史 KV，在轻量级覆写分支上试算候选帧而绝不污染主环状态；
- **整小局序列并行训练 (`[B_kyoku, T_pad, 39]`)**：训练期将整小局帧序列打包，调用 PyTorch 原生因果掩码 `scaled_dot_product_attention` 一次性并行完成前向与反向传播，并默认开启 **逐块激活重计算（Per-Block Gradient Checkpointing）+ `BF16` 混合精度 + 微批梯度累加**，使 `24GB RTX 3090 Ti` 峰值训练显存稳定在 `~9 GiB` 以内。

---

## 4. 等变 `684` 动作头、旁路 `AuxHidden` 与 Dueling $Q_{\text{oracle}}$

```mermaid
flowchart LR
    HF["FTT 末层实体表征
        H_final [B, 39, 512]"] --> ACT["共享逐牌动作头 [34, 20]
        + 全局寄存器头 [4] -> 684 Logits"]
    HF --> PV["公开价值头 pub_value
        零和中心化 v_dp [4]"]
    HF -. "stop_gradient (detach)" .-> AUX["AuxHidden 辅助解码器
        wait / own / danger [3,34] + ending [8]"]

    HF -. "detach(H_final)" .-> CAT["拼接三家防剧透暗手特征
        HandsOnlyOracleObs -> [B, 39, 256]"]
    ORA["OracleHandsView<'a>
        (无牌山 Wall 引用)"] --> CAT
    CAT --> QBLK["2 层等变空间 + 因果时序 GQA 交互层
        (D_ora = 256, RoPE + QK-RMSNorm)"]
    QBLK --> DUEL["π_old 加权零均值 Dueling 合成
        Q_oracle(s, a) [684, 4] & V_base(s) [4]"]
```

### 4.1 严格等变 `684` 维 Actor 读出头 (`ftt.readout.*`)
末层经 `AdaRMSNorm` 后拆出 `34` 个牌实体表征 $H_{\text{tiles}} \in \mathbb{R}^{B \times 34 \times 512}$ 与全局寄存器表征 $h_{\text{reg}} \in \mathbb{R}^{B \times 512}$：
- 对每个牌实体 $t \in \{0..33\}$，使用**同一组共享线性权重**作用于牌表征（融合全局寄存器上下文）直接输出该牌对应的 `20` 个动作族 logits（对应 `action_id = 20t + f`）；
- 对全局寄存器 $h_{\text{reg}}$ 输出 `4` 个全局动作 logits（`680..=683`：`PASS / KYUUSHU / KITA / NOOP`，其中 `682: KITA` 仅在三人麻将下按规则开放，四人麻将下恒掩码禁用）。
在任意万/筒/索花色置换 $\sigma \in S_3$（三人麻将下为保持万子 `1m/9m` 不动的筒/索置换 $\sigma \in S_2$）下，数牌实体表征按 $\sigma$ 置换，因此 `684` 维输出 logits 与动作空间严格共变。

### 4.2 `stop_gradient` 旁路辅助头 (`ftt.aux.*`)
为给 `janri-search` 与 `janri review` 提供校准的暗手后验概率，同时避免辅助分类任务干扰策略主干梯度，`AuxHidden` 对末层实体特征执行 **`detach()`（`stop_gradient`）** 后解码四组预测：三家对手待牌 `wait[3, 34]`、暗手持牌 `own[3, 34]`、铳牌危险度 `danger[3, 34]` 以及本小局 `8` 类终局形态分布 `ending[8]`。

### 4.3 轻量 2 层时序 Mini-FTT Dueling $Q_{\text{oracle}}$ (`ftt.q_oracle.*`)
训练期为给多步无偏 `Soft-VRPO` 与 `Q-boosting` 提供含历史出牌轨迹记忆的动作依赖控制变量，模型将 `detach(H_final) [39, 512]` 与三家当前暗手特征 `HandsOnlyOracleObs` 拼接投影至 `[39, 256]`，经过 **`2` 层 `D_ora = 256` 的轻量等变 Mini-FTT 交互块**（每层依次执行 `70` 类关系偏置空间 MHA $\to$ 带 `RoPE` 与 `QK-RMSNorm` 的因果时序 GQA `Q=4×64, KV=2×64` $\to$ `ReLU² FFN 256->768->256`），分别读出四顺位零和状态基线 $V_{\text{base}}(s_t) \in \mathbb{R}^4$ 与逐动作原始四顺位优势 $A_{\text{raw}}(s_t, a) \in \mathbb{R}^{684 \times 4}$，并以**当轮旧策略 $\pi_{\text{old}}(\cdot \mid I_t)$ 加权零均值中心化**合成动作价值：

$$
Q_{\text{oracle}}(s_t, a) = V_{\text{base}}(s_t) + \left(A_{\text{raw}}(s_t, a) - \sum_{a' \in \mathcal{A}_{\text{legal}}(s_t)} \pi_{\text{old}}(a' \mid I_t)\,A_{\text{raw}}(s_t, a')\right)
$$

该合成形式在代数上严格保证：
1. 对任意状态与任意顺位分量 $r \in \{0..3\}$，策略加权期望恒等式 $\sum_{a' \in \mathcal{A}_{\text{legal}}} \pi_{\text{old}}(a' \mid I_t)\,Q_{\text{oracle}}(s_t, a') \equiv V_{\text{base}}(s_t)$ 精确成立，使 VRPO 控制变量差项条件期望严格为零；
2. 未被采样的低概率合法动作围绕 $V_{\text{base}}(s_t)$ 中心化，不会发生自由漂移；
3. 导出部署权重时，`ftt.q_oracle.*`（`43` 个张量共 `2,282,388` 参数）被整体移除，推理期仅保留纯公开模型。
