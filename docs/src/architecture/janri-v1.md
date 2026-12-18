# `Janri v1`：花色置换等变混合骨干与四头输出

`Janri v1`（`ModelGeneration::V1`）是 `Janri` 的第一代无状态等变神经网络架构（基准规则为天凤半庄顺位权重 $w = (2, 1, 0, -3)$，参数量 `21,711,875`）。全网不采用 BatchNorm，由局部花色隔离卷积与全局牌图结构注意力交替堆叠构成。

---

## 1. 网络拓扑与维度规格

- **骨干参数**：层数 $L = 12$，隐层维度 $d_{\text{model}} = 320$，注意力头数 $H = 5$（单头维度 $d_{\text{head}} = 64$），`SwiGLU` 中间维度 $d_{\text{ffn}} = 896$，多查询池化输出维度 `MultiQueryPool = 1024`。
- **无 BatchNorm 归一化**：全网统一使用 `Pre-RMSNorm + LayerScale`（残差分支乘以初始值为 `0.1` 的可学习通道缩放向量 $\gamma_{\text{ls}} \in \mathbb{R}^{320}$），避免小批量 RL 与单样本推理（`B = 1`）之间的统计量偏移。

```mermaid
flowchart LR
    subgraph In["1. 输入编码 (InputStem)"]
        direction TB
        SP["PublicObs.spatial [B, 96, 34]
            共享线性层 + 角色嵌入 [16, 320]"]
        GL["PublicObs.global [B, 64]
            两层 SiLU MLP -> CLS [B, 1, 320]"]
        CAT["拼接序列 X⁰ [B, 35, 320]
            (34 牌 Token + 1 全局 CLS)"]
        SP --> CAT
        GL --> CAT
    end

    subgraph Mid["2. 12 层混合等变骨干"]
        direction TB
        B1["子层 1: Pre-RMSNorm
            SuitCleanConv(k=5) + HonorMixer"]
        B2["子层 2: Pre-RMSNorm
            35×35 QK-RMSNorm 牌图注意力"]
        B3["子层 3: Pre-RMSNorm
            SwiGLU 前馈层 (320 -> 896 -> 320)"]
        B1 --> B2 --> B3
    end

    subgraph Out["3. 池化与四头输出"]
        direction TB
        PL["Final RMSNorm & MultiQueryPool
            H_tiles [B,34,320] + h_pool [B,1024]"]
        H1["PolicyHead (46 维 + kan_select_head)
            & 经验贝叶斯收缩 AdvHead (46 维)"]
        H2["零和 ValueHead (v_dp[4])
            & 去偏 AuxHiddenHead [B, 3, 34]"]
        PL --> H1
        PL --> H2
    end

    CAT --> B1
    B3 --> PL
```

---

## 2. 输入层与 12 层混合骨干细节

### 2.1 保持 $S_3$ 对称的 `InputStem` (`stem.tile_role_emb`)
1. **34 个牌 Token (`0..34`)**：将 `[B, 96, 34]` 转置为 `[B, 34, 96]`，经共享权重 $W_{\text{tile}} \in \mathbb{R}^{96 \times 320}$ 投影后加上角色嵌入表 `stem.tile_role_emb [16, 320]`：其中索引 `0..=8` 由万、筒、索三门数牌的 `1..9` 序数共享（不赋予区分花色的静态嵌入 ID），索引 `9..=15` 对应 `E, S, W, N, P, F, C` 七种字牌。
2. **全局 Token (`34`)**：将 `[B, 64]` 全局特征投射为 `[B, 1, 320]`，拼接得到 `[B, 35, 320]` 序列。

### 2.2 花色隔离卷积 `SuitCleanConv(k=5)` 与 `HonorMixer`
- **`SuitCleanConv(k=5)`**：将万子 `[B, 9, 320]`、筒子 `[B, 9, 320]`、索子 `[B, 9, 320]` 拆为三个独立长度 `9` 的子序列（折叠为 `[3B, 9, 320]`），共享同一组 `k = 5, padding = 2` 一维卷积核，消除 `9m-1p`、`9p-1s`、`9s-E` 处的跨花色边界耦合。
- **`HonorMixer`**：7 种字牌无序数邻接关系，使用可学习的 `[7, 7]` 混合矩阵 $M_{\text{honor}}$ 与通道缩放向量 $s_{\text{honor}} \in \mathbb{R}^{320}$ 计算 $Y_{\text{honor}} = (M_{\text{honor}} X_{\text{honor}}) \odot s_{\text{honor}}$。
- **全局门控**：由第 35 个全局 Token 生成 `Sigmoid` 通道门控，广播回 34 个牌 Token。

### 2.3 `35×35 QK-RMSNorm` 牌图结构注意力
跨花色与跨字牌交互由 `35×35` 多头注意力完成。点积前对每个头的 Query 与 Key 独立施加 `RMSNorm`，并在注意力分数上叠加基于牌图拓扑关系的对称偏置矩阵 $B_{\text{graph}} \in \mathbb{R}^{5 \times 35 \times 35}$：

$$
\text{Attn}(Q, K, V) = \text{softmax}\Bigl(\frac{\text{RMSNorm}(Q)\,\text{RMSNorm}(K)^\top}{\sqrt{64}} + B_{\text{graph}}\Bigr)V
$$

其中 $B_{\text{graph}}(i, j)$ 按自环、同花色邻牌（$|r_i - r_j| \in \{1, 2\}$）、同花色筋牌（$|r_i - r_j| = 3$）、异花色同序数三色边（$r_i = r_j$）、字牌边与全局 `[CLS]` 交互边共享可学习偏置参数，严格保持 $S_3$ 花色置换不变。

---

## 3. 四个输出头规范

### 3.1 策略头 `PolicyHead` 与独立 `kan_select_head`
1. **常规切牌 (`0..=33`)**：由共享逐牌打分器作用于 `[H_tiles[t] || ctx(h_pool)]` 输出切牌 logit $\ell_{\text{disc}}[t]$；
2. **红五切牌残差 (`34..=36`)**：对三张五（`t = 4, 13, 22`）计算红宝牌残差 $\Delta \ell_{\text{aka}}[s]$，令 $\ell[34 + s] = \ell_{\text{disc}}[9s + 4] + \Delta \ell_{\text{aka}}[s]$；
3. **全局动作 (`37..=45`)**：由 `h_pool` 经 MLP 输出立直、三类吃、碰、杠、和、流局、Pass 共 9 个动作的 logits；
4. **独立杠选头 `kan_select_head`**：当处于多候选开杠微状态 `DecisionPhase::KanSelect`（`at_kan_select = obs.global[62] == 1.0`）时，槽位 `0..=33` 语义从“舍弃该牌”变为“以该牌开杠”，网络自动将 `0..=33` 硬路由至独立的 `kan_select_head`：
   $$
   \ell_{0..34} = (1 - \mathbb{I}_{\text{kan\_sel}})\,\ell_{\text{disc}} + \mathbb{I}_{\text{kan\_sel}}\,\ell_{\text{kan\_sel}}
   $$

### 3.2 零和中心化价值头 `ValueHead` (`v_dp[4]`)
从 `h_pool (1024D)` 输出 4 个原始顺位分量 $z \in \mathbb{R}^4$ 并减去均值：

$$
v_{\text{dp}}[r] = z_r - \frac{1}{4}\sum_{k=0}^{3} z_k, \qquad V(s, w) = \sum_{r=0}^{3} w_r \cdot v_{\text{dp}}[r]
$$

### 3.3 策略中心化与经验贝叶斯收缩优势头 `AdvHead`
`AdvHead` 采用与 `PolicyHead` 同构的逐牌等变结构输出原始动作优势，在输出侧施加策略加权中心化（$\sum_{a \in \mathcal{A}_{\text{legal}}} \pi(a \mid s) A(s, a) = 0$）以及向零收缩因子 $\kappa(s, a) = \frac{\pi(a \mid s)}{\pi(a \mid s) + 4 \times 10^{-4}}$，抑制低概率合法动作在离线数据上的过估计。

### 3.4 去偏对手隐手牌辅助头 `AuxHiddenHead` (`[3, 34]`)
从 34 个牌 Token 预测下家、对家、上家对每种牌的暗手持牌概率与非振听 `0` 向听待牌概率。因训练期待牌正类采用了 `wait_pos_weight = 6.0` 加权 BCE，推理期统一执行对数赔率去偏：

$$
\hat{p}_{\text{wait}}(\text{opp}, t) = \sigma\bigl(\ell_{\text{wait}}(\text{opp}, t) - \ln(6.0)\bigr)
$$
