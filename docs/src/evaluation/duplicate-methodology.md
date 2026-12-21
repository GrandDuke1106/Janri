# 4 座对称复式牌山与无偏 `AIVAT` 评测方法

立直麻将单场半庄的配牌与摸牌随机方差较大，且在天凤、雀魂与 `riichi.dev` 采用的东一局起家座次破平规则（`InitialSeatOrder: 0 > 1 > 2 > 3`）下，起家东家天然享有同分顺位优先权。`crates/janri-arena` 实现了 **对称复式牌山评测器（`janri eval-duplicate`）**，支持四人麻将 4 座对称轮换（同代 `v1 vs v1`、`v2 vs v2` 及**跨代同桌对打 `v2 684 动作 RingHistory` vs `v1 46 动作 PublicObs`**）与三人麻将 3 座对称轮换（`v2 vs v2`），并集成首摸前 13 张配牌轮换无偏 `AIVAT` 控制变量。

---

## 1. 4 座对称复式牌山设计

设待测挑战者模型为 **Challenger ($A$)**，基准锚点模型为 **Anchor ($B$)**，独立牌山种子簇数量为 $N$。对每个种子 $s \in \{1, \dots, N\}$：
1. 由确定性随机数发生器 `ChaCha8Rng::seed_from_u64(s)` 生成各小局按 `(round_wind, kyoku_idx, honba)` 索引的 136 张牌山序列；
2. 展开 4 场轮换对称子半庄 $c \in \{0, 1, 2, 3\}$（挑战者 $A$ 依次坐初始座位 `0, 1, 2, 3`，其余三个座位由锚点 $B$ 坐镇；跨代评测时由 `V2TableStepper` 在同一局面上分别为 `v2` 席位维护 `V2RingHistory` 发射帧、为 `v1` 席位编码无状态 `PublicObs`）：

```mermaid
flowchart LR
    SEED["牌山簇种子 Seed s
        锁定各小局 136 张确定性牌山"]

    subgraph Games["4 场对称轮换子半庄 (1v3)"]
        direction TB
        G0["c = 0: Seat 0 (东起) 为 A, 其余为 B"]
        G1["c = 1: Seat 1 (南起) 为 A, 其余为 B"]
        G2["c = 2: Seat 2 (西起) 为 A, 其余为 B"]
        G3["c = 3: Seat 3 (北起) 为 A, 其余为 B"]
    end

    AGG["单簇配对净效用
        D_s = (u₀ + u₁ + u₂ + u₃) / 4
        对冲首局配牌与起家破平偏差"]

    SEED --> G0 & G1 & G2 & G3
    G0 & G1 & G2 & G3 --> AGG
```

当挑战者与锚点策略相同时（原假设 $H_0: A \equiv B$），利用四人终局效用零和性 $\sum_{i=0}^3 u_i \equiv 0$，无论赛制采用起家破平还是同分平分，单簇均值严格满足零偏性质：

$$
\mathbb{E}_{H_0}[D_s] = \frac{1}{4}\sum_{c=0}^{3} \mathbb{E}_{H_0}\bigl[u_A^{(s, c)}\bigr] \equiv 0
$$

---

## 2. 配对簇标准误 (Paired Cluster SE) 与 `AIVAT` 控制变量

### 2.1 配对簇标准误与 95% 置信区间
同一牌山种子 $s$ 内的 4 场子对局之间存在结构性负相关，不能将总场数 $4N$ 当作独立样本计算标准误。统计独立的随机变量为 $N$ 个种子簇的簇均值 $\{D_1, \dots, D_N\}$：

$$
D_s = \frac{1}{4}\sum_{c=0}^{3} u_A^{(s, c)}, \qquad \bar{D} = \frac{1}{N}\sum_{s=1}^{N} D_s
$$

$$
s_D^2 = \frac{1}{N - 1}\sum_{s=1}^{N} (D_s - \bar{D})^2, \qquad \text{SE}_{\text{paired}} = \frac{s_D}{\sqrt{N}}, \qquad \text{CI}_{95\%}(\bar{D}) = \bigl[\,\bar{D} - 1.96\,\text{SE}_{\text{paired}},\; \bar{D} + 1.96\,\text{SE}_{\text{paired}}\,\bigr]
$$

### 2.2 首摸前 13 张配牌四手轮换无偏控制变量 (`AIVAT`)
在第 1 局之后，4 场子对局通常进入不同的分数与连庄分支，后续小局仍存在残余配牌运气方差。参考 Burch et al. (*AAAI*, 2018) 的 AIVAT 方法，`eval-duplicate` 在每小局 $k$ **亲家摸入第 14 张牌之前**，提取牌山发出的四副对等 13 张初始配牌 $\{H_0^{(13)}, H_1^{(13)}, H_2^{(13)}, H_3^{(13)}\}$，使用基准锚点模型 $B$ 的价值头在同一局首场况 $\mathcal{F}_{k-}$ 下评估挑战者席位分别持有这 4 副配牌的期望效用，构造零均值鞅差控制变量：

$$
c_k = \hat{V}_B\bigl(\mathcal{F}_{k-}, H_{\text{cand}}^{(13)}\bigr) - \frac{1}{4}\sum_{j=0}^{3} \hat{V}_B\bigl(\mathcal{F}_{k-}, H_j^{(13)}\bigr), \qquad \mathbb{E}[c_k \mid \mathcal{F}_{k-}] \equiv 0
$$

由可选停时定理，无论半庄经历多少次连庄或提前击飞，累积校正量 $\sum_{k=1}^\tau c_k$ 的期望恒等于 `0`。从单场终局效用中减去该配牌运气项即得到无偏降方差指标 `aivat_utility`（及对应的 `aivat_tenhou_7dan_pt_ev`）。

---

## 3. 各平台竞技指标换算关系

| 平台与规则集 | 零和顺位权重 $w$（及 $\lVert\Delta w\rVert_1$） | 平台指标换算公式 | 对等基准值 ($A \equiv B$) |
| :--- | :--- | :--- | :---: |
| **天凤凤凰桌半庄 (`00a9`)** | $w_{\text{TH}} = (2.0, 1.0, 0.0, -3.0)$，$\lVert\Delta w\rVert_1 = 0.0$ | 天凤七段配点 $(+90, +45, 0, -135)$：$\Delta \text{pt}_{\text{7dan}} = 45.0 \times \bar{D}_{\text{TH}}$<br/>凤凰安定段位：$\text{Dan}_{\text{phoenix}} = \frac{6.0\,p_1 + 3.0\,p_2}{p_4} - 2.0$ | `0.00 pt`<br/>(`Dan = 7.00`) |
| **雀魂玉/王座半庄 (`mahjong-soul`)** | $w_{\text{MS}} = (1.80, 0.95, 0.15, -2.90)$，$\lVert\Delta w\rVert_1 = 0.5$ | 雀圣净胜配点（含终局素点差 $\Delta S$）：$\Delta \text{pt}_{\text{MS}} = 80.0 \times \langle w_{\text{MS}}, p\rangle + \frac{\overline{\Delta S}}{1000}$ | `0.00 pt` |
| **`riichi.dev` OpenSkill** | $w_{\text{OS}} = (1.5, 0.5, -0.5, -1.5)$，$\lVert\Delta w\rVert_1 = 3.0$ | 平均顺位：$\bar{R} = 2.50 - \bar{D}_{\text{OS}}$ | $\bar{R} = 2.500$ |
| **`M-League` 联赛规则** | $w_{\text{ML}} = (2.5, 0.5, -0.5, -2.5)$，$\lVert\Delta w\rVert_1 = 2.0$ | 零和马点 $(+50, +10, -10, -50)$：$\Delta \text{pt}_{\text{ML}} = 20.0 \times \bar{D}_{\text{ML}}$ | `0.00 ML pt` |

---

## 4. 常用评测命令 (`janri eval-duplicate`)

```bash
# 1. 跨代评测：新版 Janri v2 (684 动作 FTT) 对阵 Janri v1 (v1_ppo / v1_offline)
./target/release/janri eval-duplicate \
  --challenger models/janri_v2_soup.safetensors \
  --anchor models/janri_v1_ppo.safetensors \
  --ruleset tenhou-hanchan \
  --duplicate-seeds 2500 \
  --base-seed 20261211 \
  --cuda --bf16 \
  --output eval_v2_soup_vs_v1_ppo_tenhou.json \
  --markdown-out eval_v2_soup_vs_v1_ppo_tenhou.md

# 2. 同权重搜索增益对比 (--challenger-search-worlds)
./target/release/janri eval-duplicate \
  --challenger models/janri_v2_soup.safetensors \
  --anchor models/janri_v2_soup.safetensors \
  --ruleset m-league \
  --challenger-search-worlds 32 \
  --challenger-search-depth 2 \
  --duplicate-seeds 2500 \
  --base-seed 20261211 \
  --cuda --bf16 \
  --output eval_search32_vs_nosearch_mleague.json \
  --markdown-out eval_search32_vs_nosearch_mleague.md

# 3. 零重训 AdaRMSNorm(Δw) 条件向量消融 (--anchor-zero-cond)
./target/release/janri eval-duplicate \
  --challenger models/janri_v2_soup.safetensors \
  --anchor models/janri_v2_soup.safetensors \
  --ruleset m-league \
  --anchor-zero-cond \
  --duplicate-seeds 2500 \
  --base-seed 20261211 \
  --cuda --bf16 \
  --output eval_cond_vs_zerocond_mleague.json \
  --markdown-out eval_cond_vs_zerocond_mleague.md
```
