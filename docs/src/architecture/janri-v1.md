# `Janri v1`：花色置换等变骨干与四头输出设计

`Janri v1` 是 `Janri` 系列的基础等变深度架构（默认规则基准为天凤半庄顺位效用 $w = (2, 1, 0, -3)$）。该架构从立直麻将的组合对称性与强化学习微批训练稳定性出发，构建了一套 **全网 Zero-BatchNorm、局部花色隔离卷积与全局牌图结构注意力混合（Hybrid Conv-Attention）的四头架构**。

---

## 1. 宏观网络拓扑与核心规格

- **模型维度参数**：层数 $L = 12$，隐层宽度 $d_{\text{model}} = 320$，注意力头数 $H = 5$，单头维度 $d_{\text{head}} = 64$，`SwiGLU` 前馈中间维度 $d_{\text{ffn}} = 896$，多查询汇聚池化维度 `MultiQueryPool = 1024D`。
- **全网络 Zero-BatchNorm 准则**：在强化学习微批自博弈（Micro-Batched Self-Play）与单局在线推理（`B = 1`）中，BatchNorm 的批统计量抖动与训练/推理滑动均值偏移会严重破坏策略熵与零和价值头的校准精度。`Janri v1` 全网统一采用 **`Pre-RMSNorm + LayerScale`**（每个残差分支输出乘以可学习逐通道缩放因子 $\gamma_{\text{ls}} \in \mathbb{R}^{320}$，初始值 **`0.1`**），在 `BF16` 混合精度下无需繁琐的热身技巧即可保持深层梯度范数高度稳定。

```mermaid
flowchart TD
    SP["PublicObs.spatial [B, 96, 34]"] --> STEM_T["Tile Token Stem / Per-Tile Linear(96 -> 320) + Equivariant Category Emb"]
    GL["PublicObs.global [B, 64]"] --> STEM_G["Global CLS Stem / Linear(64 -> 320) + SiLU + Linear(320 -> 320)"]
    STEM_T --> CAT["Concat Sequence [B, 35, 320] / (Tokens 0..33 = 34 Tiles, Token 34 = Global CLS)"]
    STEM_G --> CAT

    subgraph Backbone["12x Hybrid Equivariant Block (d_model=320)"]
        B1["Sub-block 1: Pre-RMSNorm -> SuitCleanConv(k=5) + HonorMixer + Global Gate -> LayerScale"]
        B2["Sub-block 2: Pre-RMSNorm -> 35x35 QK-RMSNorm Tile-Graph Attention (5 Heads, dim=64) -> LayerScale"]
        B3["Sub-block 3: Pre-RMSNorm -> SwiGLU FFN (320 -> 896 -> 320) -> LayerScale"]
        B1 --> B2 --> B3
    end

    CAT --> Backbone
    Backbone --> TOK["Final RMSNorm Tile Tokens [B, 34, 320]"]
    Backbone --> POOL["MultiQueryPool (4 Queries x 256 + CLS) -> [B, 1024]"]

    TOK --> PH["1. Equivariant PolicyHead (46D) / discard_tile_head + aka_residual + pooled(37..45) / + at_kan_select -> kan_select_head"]
    POOL --> PH
    POOL --> VH["2. Zero-Sum ValueHead (4D) / v_dp[4] = raw - mean(raw)"]
    TOK --> ADV["3. Policy-Centered & EB-Shrunk AdvHead (46D) / lambda_shrink = 4e-4"]
    POOL --> ADV
    TOK --> AUX["4. Debiased AuxHiddenHead [B, 3, 34] / wait_pos_weight = 6.0"]
```

---

## 2. `InputStem` 与 12 层混合等变骨干细节

### 2.1 保持 $S_3$ 对称性的 `InputStem` (`stem.tile_role_emb`)
1. **34 个牌面 Token (`0..34`)**：将输入 `[B, 96, 34]` 转置为 `[B, 34, 96]`，通过共享权重的线性投影 $W_{\text{tile}} \in \mathbb{R}^{96 \times 320}$ 映射为 `[B, 34, 320]`，并加上**花色置换等变角色嵌入表 `stem.tile_role_emb`（形状 `[16, 320]`）**：
   - **索引 `0..=8`（9 行数牌序数嵌入）**：万、筒、索的 `1..9` 序数严格共享同一组 `0..8` 几何嵌入向量（三门花色绝不赋予任何破坏对称性的静态花色 ID，从而保证 $S_3$ 花色置换精确等变！）；
   - **索引 `9..=15`（7 行独立字牌嵌入）**：分别对应 `E, S, W, N, P, F, C` 七种独立字牌（字牌在三门数牌置换下天然保持不动点不变性）。
2. **全局桌面 Token (`34`)**：将 `[B, 64]` 全局特征经两层 `SiLU` MLP 投射为 `[B, 1, 320]`，拼接到第 35 个位置，得到统一序列张量 $X^{(0)} \in \mathbb{R}^{B \times 35 \times 320}$。

### 2.2 子块一：花色隔离卷积 `SuitCleanConv(k=5)` + `HonorMixer`
立直麻将的顺子、连坎、两面与一气通贯等局部牌理严格发生于**同一花色的连续数字 `1..9` 内部**（核半径 $\pm 2$ 即 $k = 5$ 恰可覆盖 `t-2, t-1, t, t+1, t+2` 的全部一步搭子与嵌张吃牌邻域）：
- **`SuitCleanConv(k=5)`**：将万子 `[B, 9, 320]`、筒子 `[B, 9, 320]`、索子 `[B, 9, 320]` **物理切开为三个独立子序列**（即折叠为 `[3B, 9, 320]`），独立执行零填充 `padding = 2`、核大小 `k = 5` 的一维卷积（共享同一组卷积核权重！）。`9m` 与 `1p`、`9p` 与 `1s`、`9s` 与 `E` 之间 **绝对不存在跨花色边界泄漏**。
- **`HonorMixer`（`[7, 7]` Token 混合 + `[320]` `honor_scale`）**：7 种字牌 `[B, 7, 320]`（位置 `27..34`）之间不存在数牌的连续邻接序关系，采用可学习的 **`[7, 7]` 字牌间 Token 混合矩阵** $M_{\text{honor}} \in \mathbb{R}^{7 \times 7}$ 搭配逐通道缩放向量 **`honor_scale`** $s_{\text{honor}} \in \mathbb{R}^{320}$：
  $$
  Y_{\text{honor}} = \bigl(M_{\text{honor}}\, X_{\text{honor}}\bigr) \odot s_{\text{honor}}
  $$
  既允许四风牌与三元牌之间捕获役牌联动关系，又对万/筒/索的 $S_3$ 花色置换保持 100% 严格不变。
- **全局上下文门控 (`Global Token Gate`)**：由第 35 个全局 Token 生成 `Sigmoid` 通道门控，将巡目、点差与立直场况实时广播回全部 34 个牌 Token。

### 2.3 子块二：`35×35 QK-RMSNorm` 牌图结构注意力 (Tile-Graph Attention)
跨花色与跨字牌的全局协同（如三色同顺 `Sanshoku`、三色同刻、混一色花色权衡、多筋安全度联动）由全连接 `35×35` 多头自注意力建模：
- **`QK-RMSNorm`**：对每个注意力头的 Query 与 Key 在点积前施加独立的 `RMSNorm`（$d_{\text{head}} = 64$），彻底杜绝深层 Transformer 在长周期 RL 训练中常见的 Attention Logit 爆炸。
- **对称牌图结构偏置矩阵 $B_{\text{graph}} \in \mathbb{R}^{5 \times 35 \times 35}$**：注意力分数计算为
  $$
  \text{Attn}(Q, K, V) = \text{softmax}\Bigl(\frac{\text{RMSNorm}(Q)\,\text{RMSNorm}(K)^\top}{\sqrt{64}} + B_{\text{graph}}\Bigr)V
  $$
  其中 $B_{\text{graph}}(i, j)$ 由牌图拓扑关系索引的可学习标量参数生成（严格满足花色置换不变性）：
  1. 自环边 ($i = j$)；
  2. 同花色紧邻边 ($|r_i - r_j| = 1$) 与隔一嵌张边 ($|r_i - r_j| = 2$)；
  3. **同花色筋牌边 (`Suji`, $|r_i - r_j| = 3$)**：显式连接 `1-4-7`、`2-5-8`、`3-6-9` 防守与复合搭子通路；
  4. **跨花色同序数三色边 (`Sanshoku`, 花色不同且 $r_i = r_j$)**：一步直连 `3m-3p-3s` 等三色同顺/同刻对称节点；
  5. 同花色远距边、跨花色异序数边、字牌间边以及牌-全局 `[CLS]` 双向交互边。

### 2.4 子块三：`SwiGLU` 前馈网络与 `MultiQueryPool (1024D)`
每个 Block 末尾接无偏置 `SwiGLU`（$\text{SwiGLU}(x) = (\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})) W_{\text{down}}$，中间维 `896`）。12 层结束后，除了保留逐牌精细表征 $H_{\text{tiles}} \in \mathbb{R}^{B \times 34 \times 320}$ 外，使用 4 组正交可学习查询向量对 34 个牌 Token 做注意力汇聚并与 `[CLS]` Token 拼接映射，输出 **`1024` 维全局桌面摘要表征 $h_{\text{pool}} \in \mathbb{R}^{B \times 1024}$**。

---

## 3. 四大专用输出头详解

### 3.1 动作等变策略头 `PolicyHead` 与独立 `kan_select_head` 路由
为了保证切牌动作随花色置换严格共变，`Janri v1` **绝不使用 `Linear(1024 -> 46)` 直接预测切牌**，而是按动作物理属性分路打分：

1. **常规切牌分支 (`0..=33`)**：用共享权重的逐 Token 打分头 `discard_tile_head` 作用于 `[H_tiles[t] || ctx(h_pool)]`，直接为每种牌 $t \in \{0..33\}$ 生成切牌 logit $\ell_{\text{disc}}[t]$。
2. **赤五切牌残差分支 (`34..=36`)**：提取三张五（`t = 4, 13, 22`）的牌 Token 表征送入 `aka_residual_head` 得到赤宝牌留存/舍弃残差 $\Delta \ell_{\text{aka}}[s]$，令 $\ell[34 + s] = \ell_{\text{disc}}[9s + 4] + \Delta \ell_{\text{aka}}[s]$。当手中同时握有黑五与赤五时，该残差精确编码“保留 1 番宝牌 vs 切赤迷彩/规避赤宝牌放铳”的边际差值。
3. **全局动作分支 (`37..=45`)**：在 `v1` 中由 `h_pool` 经 MLP 输出 `Reach, ChiLow, ChiMid, ChiHigh, Pon, Kan, Hora, Ryukyoku, Pass` 9 个动作 logits（在 `Janri v2` 中进一步升级为全动作 Token 等变残差头）。
4. **独立杠选头 `kan_select_head`（根除极性反转！）**：
   - **问题根源**：在普通 `SelfTurn` 中，`0..=33` 的高 logit 意味着“这张牌最没用/最安全，应当**扔掉**”；而在多候选暗杠/加杠的第二步微状态 `DecisionPhase::KanSelect`（`global[62] == 1.0`, `at_kan_select = true`）中，`0..=33` 的高 logit 意味着“这四张牌应当**优先开杠**”。如果两者共用同一个 `discard_tile_head`，模型在面对“一组高价值役牌暗刻+第四张 vs 一组破坏顺子延展的暗杠”时会出现严重的梯度极性冲突。
   - **路由机制**：`PolicyHead` 读取 `at_kan_select = obs.global[62]`，通过硬路由（张量掩码混合）：
     $$
     \ell_{0..34} = (1 - \mathbb{I}_{\text{kan\_sel}})\,\ell_{\text{disc}} + \mathbb{I}_{\text{kan\_sel}}\,\ell_{\text{kan\_sel}}
     $$
     并将所有非法动作（`!legal_mask`）统一掩蔽为 `-1e9`（`FP32` softmax 计算，防止 `BF16` 下溢）。

### 3.2 零和均值中心化价值头 `ValueHead` (`v_dp[4]`)
四人立直麻将的终局顺位权重 $w$ 满足零和性质。`ValueHead` 从 `h_pool (1024D)` 输出 4 个原始顺位收益分量 $z \in \mathbb{R}^4$，并在输出层强制执行**零均值投影**：

$$
v_{\text{dp}}[r] = z_r - \frac{1}{4}\sum_{k=0}^{3} z_k, \qquad \sum_{r=0}^{3} v_{\text{dp}}[r] \equiv 0
$$

给定顺位权重 $w = (2, 1, 0, -3)$（或任意零和权重向量），当前局面的标量期望效用直接由内积给出：

$$
V(s, w) = \sum_{r=0}^{3} w_r \cdot v_{\text{dp}}[r]
$$

这种结构化分解不仅令模型能同时预测完整的四顺位分布结构，更为 `Janri v2` 跨规则迁移提供了天然的线性基底。

### 3.3 策略加权中心化与经验贝叶斯收缩优势头 `AdvHead`
`AdvHead` 采用与 `PolicyHead` 同构的等变打分架构输出各动作原始优势 $\tilde{a}(s, a)$，用于离线 MPO 策略投影、复盘 EV 诊断与搜索叶节点快速排序。为防止在策略概率极低 $\pi(a|s) \approx 0$ 的边缘合法动作上产生虚高优势幻觉（Out-of-Distribution Q Overestimation），施加双重正则化契约：
1. **策略加权零均值中心化**：强制满足优势定义恒等式 $\sum_{a \in \mathcal{A}_{\text{legal}}} \pi(a \mid s) A(s, a) \equiv 0$；
2. **经验贝叶斯向零收缩 (`lambda_shrink = 4e-4`)**：训练回归目标与推理校准确认低频动作优势按收缩系数 $\frac{\pi(a|s)}{\pi(a|s) + \lambda_{\text{shrink}}}$ 平滑收缩（详见第四卷离线 MPO 章节），消除冷门动作的噪声尖峰。

### 3.4 去偏隐信息辅助头 `AuxHiddenHead` (`[3, 34]`)
从 34 个牌 Token 表征 `[B, 34, 320]` 投影预测三家对手（`0: Shimocha`, `1: Toimen`, `2: Kamicha`）各自对 34 种牌的隐状态（暗手持牌分布与非振听 `0` 向听有效待牌分布 `opp_wait[3, 34]`）：
- 由于任意时刻某名对手恰好处于听牌且等待某张特定牌的先验正样本率较低（约 `2% ~ 4%`），训练期采用带正样本权重 **`wait_pos_weight = 6.0`** 的二元交叉熵损失以放大危险牌梯度分辨率；
- **精确解析去偏（Analytical Log-Odds Debiasing）**：根据贝叶斯赔率缩放定理，使用正类权重 $\omega_+ = 6.0$ 训练出的最优 logit 为 $\ell^\star(x) = \ln \frac{p(x)}{1 - p(x)} + \ln(6.0)$。因此在推理期（包括 `janri review` 放铳率展示、All-Last 见逃/兜牌风险门控以及 `janri-search` 隐手牌后验世界采样），**必须减去 $\ln(6.0) \approx 1.7917595$**：
  $$
  \hat{p}_{\text{wait}}(\text{opp}, t) = \sigma\bigl(\ell_{\text{wait}}(\text{opp}, t) - \ln(6.0)\bigr)
  $$
  从而恢复零校准偏差的真实放铳条件概率！
