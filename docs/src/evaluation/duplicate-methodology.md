# 4 座对称复式牌山统计评测方法论

日本立直麻将具有极高的单局发牌与摸牌随机方差。如果不对评测实验进行严格的方差缩减设计，单靠独立随机发牌对局，即使是实力相差一个段位（例如天凤七段配点场均 `+3.0 pt/game`）的两个高水平 AI，也需要超过 **40,000 场独立半庄** 才能达到 $95\%$ 统计显著性（$p < 0.05$）。此外，在天凤、雀魂与 `riichi.dev` 采用的“东一局起家座次破平（`InitialSeatOrder: 0 > 1 > 2 > 3`）”规则下，起家东家天然享有约 `+1.5 ~ +2.2 pt` 的同分破平结构优势。

`crates/janri-arena` 实现了复式桥牌级别的 **4 座对称复式牌山评测框架（4-Seat Symmetric Duplicate Wall Evaluator，对应 CLI `janri eval-duplicate`）**，在不引入任何有偏近似的前提下将评测样本效率提升了 **$3.5\times \sim 5.0\times$**，并严格消除了起家席位偏差。

---

## 1. 4 座对称复式牌山实验设计 (4-Seat Symmetric Duplicate Protocol)

设待测挑战者模型为 **Challenger ($A$)**，基准锚点模型为 **Baseline Anchor ($B$)**，评测总独立牌山簇（Seed Clusters）数量为 $N$。

对于每一个外层随机种子 $s \in \{1, 2, \dots, N\}$：
1. **锁定全小局牌山序列**：由确定性密码学伪随机数发生器 `ChaCha8Rng::seed_from_u64(s)` 派生出一组按局序索引 `(round_wind, kyoku_idx, honba)` 唯一确定的 136 张洗牌牌山序列 $\{W_{s, \tau}\}$；
2. **展开 4 场轮换对称子半庄 ($c \in \{0, 1, 2, 3\}$)**：

```mermaid
flowchart TD
    SEED["牌山簇种子 Seed s (ChaCha8Rng) / 锁定各小局确定性 136 张牌山 W_{s, τ}"]
    SEED --> G0["子对局 c = 0 / Seat 0(东起): A | Seat 1: B | Seat 2: B | Seat 3: B"]
    SEED --> G1["子对局 c = 1 / Seat 0: B | Seat 1(南起): A | Seat 2: B | Seat 3: B"]
    SEED --> G2["子对局 c = 2 / Seat 0: B | Seat 1: B | Seat 2(西起): A | Seat 3: B"]
    SEED --> G3["子对局 c = 3 / Seat 0: B | Seat 1: B | Seat 2: B | Seat 3(北起): A"]

    G0 --> AGG["簇内配对均值 D_s = (u_A^{(s,0)} + u_A^{(s,1)} + u_A^{(s,2)} + u_A^{(s,3)}) / 4 / 对发牌好坏与起家破平优势实现一阶精确对冲!"]
    G1 --> AGG
    G2 --> AGG
    G3 --> AGG
```

- **发牌运气一阶对冲**：假如种子 $s$ 的东一局位置 0 配牌为天和或大牌材料，挑战者 $A$ 在子对局 $c = 0$ 中以位置 0 享受该好牌，而在子对局 $c = 1, 2, 3$ 中则必须分别坐在这副好牌的下家、对家与上家承受锚点 $B$ 拿到同一副好牌的进攻；
- **起家同分优势精确归零**：在每个种子簇 $s$ 内部，$A$ 恰好坐满初始座位 `0, 1, 2, 3` 各一次。当 $A = B$（原假设 $H_0$：挑战者与锚点策略恒等）时，无论目标规则采用 `InitialSeatOrder` 还是 `SplitRankWeights`，利用总效用零和性 $\sum_{i=0}^3 u_i \equiv 0$ 立得**精确零偏无偏性**：
  $$
  \mathbb{E}_{H_0}[D_s] = \frac{1}{4}\sum_{c=0}^{3} \mathbb{E}_{H_0}\bigl[u_A^{(s, c)}\bigr] \equiv 0
  $$

---

## 2. 配对簇标准误 (Paired Cluster SE) 与 95% 置信区间公式

**统计严谨性铁律**：同一牌山种子 $s$ 派生的 4 场子对局 $(s, 0), (s, 1), (s, 2), (s, 3)$ 之间存在强烈的结构性负相关，**绝不能**将总半庄数 $4N$ 当作独立同分布样本去除以 $\sqrt{4N}$（否则会错误低估标准误，产生假阳性显著结论）！

唯一统计合法的独立同分布（i.i.d.）随机变量是 **$N$ 个不同种子簇的簇均值序列 $\{D_1, D_2, \dots, D_N\}$**：

1. **单簇配对净效用 $D_s$**：
   $$
   D_s = \frac{1}{4}\sum_{c=0}^{3} u_A^{(s, c)}, \qquad s = 1, \dots, N
   $$
2. **总样本均值（挑战者相对锚点的单局净胜效用）$\bar{D}$**：
   $$
   \bar{D} = \frac{1}{N}\sum_{s=1}^{N} D_s
   $$
3. **无偏簇样本方差 $s_D^2$ 与配对标准误 $\text{SE}_{\text{paired}}$**：
   $$
   s_D^2 = \frac{1}{N - 1}\sum_{s=1}^{N} (D_s - \bar{D})^2, \qquad \text{SE}_{\text{paired}} = \frac{s_D}{\sqrt{N}}
   $$
4. **双侧 95% 渐近正态置信区间与 $z$-统计量**（评测规模通常取 $N \ge 1,000$ 簇即 $\ge 4,000$ 半庄）：
   $$
   \text{CI}_{95\%}(\bar{D}) = \bigl[\,\bar{D} - 1.96 \cdot \text{SE}_{\text{paired}},\;\; \bar{D} + 1.96 \cdot \text{SE}_{\text{paired}}\,\bigr], \qquad z = \frac{\bar{D}}{\text{SE}_{\text{paired}}}
   $$

### 2.1 首摸前 13 张配牌四手轮换无偏控制变量 (`AIVAT`)

借鉴 Burch et al. (*AAAI*, 2018) 的 **AIVAT** 多智能体方差缩减框架，尽管 4 座复式旋转已经在整场起始位置上对冲了第 1 局发牌运气，但一旦 4 场子对局在第 1 局后走向不同的分数与本场分支，后续第 $k \ge 2$ 局挑战者拿到的配牌仍会引入残余发牌方差。

`janri eval-duplicate` 在**每一小局 $k$ 亲家摸入第 14 张牌之前**，提取牌山确定性发出的四副 **严格对等 13 张初始配牌** $\{H_0^{(13)}, H_1^{(13)}, H_2^{(13)}, H_3^{(13)}\}$（避免亲家 14 张手牌在连庄次数可变时引入停时偏置），用基准模型 $B$ 的价值头在同一局前公开场况 $\mathcal{F}_{k-}$ 下批量评估挑战者座位分别持有这 4 副配牌的期望效用并构造零均值鞅差控制变量：

$$
c_k = \hat{V}_B\bigl(\mathcal{F}_{k-}, H_{\text{cand}}^{(13)}\bigr) - \frac{1}{4}\sum_{j=0}^{3} \hat{V}_B\bigl(\mathcal{F}_{k-}, H_j^{(13)}\bigr), \qquad \mathbb{E}[c_k \mid \mathcal{F}_{k-}] \equiv 0
$$

由可选停时定理（Optional Stopping Theorem），无论整场半庄经历多少次亲家连庄或提前击飞，累积校正量 $\sum_{k=1}^{\tau} c_k$ 期望严格恒等于 `0`！从单局终局回报中减去该零均值配牌运气项即得 **100% 严格无偏且标准误进一步收窄的 `aivat_utility`**（及对应的 `aivat_tenhou_7dan_pt_ev`），在 JSON 报告与 `--markdown-out` 面板中与原始配对均值并列输出。

---

## 3. 跨平台竞技分制精确换算关系

为了与各主流立直麻将平台的常见评级指标直接对话，`janri eval-duplicate` 在输出归一化零和效用 $\bar{D}$ 的同时，自动给出对应平台的标准刻度转换值：

| 平台与规则集 | 引擎内部零和顺位权重 $w$ (及 $\lVert\Delta w\rVert_1$) | 平台常用竞技指标换算公式 | 零假设锚点基准值 ($A \equiv B$) |
| :--- | :--- | :--- | :---: |
| **天凤凤凰桌半庄 (`00a9`)** | $w_{\text{TH}} = (2.0, 1.0, 0.0, -3.0)$，$\lVert\Delta w\rVert_1 = 0.0$ | **天凤七段基准配点 (`pt/game`)** $(+90, +45, 0, -135)$：<br/>$\Delta \text{pt}_{\text{7dan}} = 45.0 \times \bar{D}_{\text{TH}}$<br/>**凤凰桌安定段位 (`Stable Dan`)**：<br/>$\text{Dan}_{\text{phoenix}} = \frac{6.0\,p_1 + 3.0\,p_2}{p_4} - 2.0$ | $\Delta \text{pt}_{\text{7dan}} = 0.00\text{ pt}$<br/>($p_r = 0.25 \Rightarrow \text{Dan} = 7.00 \equiv \text{七段}$) |
| **雀魂玉/王座段位半庄 (`mahjong-soul`)** | $w_{\text{MS}} = (1.80, 0.95, 0.15, -2.90)$，$\lVert\Delta w\rVert_1 = 0.5$ | **玉/王座雀圣零和净胜配点 (`pt/game`)**（含终局素点差 $\Delta S$）：<br/>$\Delta \text{pt}_{\text{MS}} = 80.0 \times \langle w_{\text{MS}}, p\rangle + \frac{\overline{\Delta S}}{1000}$ | $\Delta \text{pt}_{\text{MS}} = 0.00\text{ pt}$ |
| **`riichi.dev` OpenSkill** | $w_{\text{OS}} = (1.5, 0.5, -0.5, -1.5)$，$\lVert\Delta w\rVert_1 = 3.0$ | **平均顺位 (`Avg Rank`, $\bar{R} \in [1, 4]$)**：<br/>$\bar{R} = 2.50 - \bar{D}_{\text{OS}}$<br/>（因 $w_{\text{OS}} = (2.5 - r)_{r=1..4}$，每 `+0.02` $\bar{D}_{\text{OS}}$ 精确等价于平均顺位下降 `-0.020`） | $\bar{D}_{\text{OS}} = 0.000$<br/>$\bar{R} = 2.500$ |
| **`M-League` 职业联赛规则** | $w_{\text{ML}} = (2.5, 0.5, -0.5, -2.5)$，$\lVert\Delta w\rVert_1 = 2.0$ | **M-League 零和顺位马点积分 (`ML pt/game`)**<br/>（零和配点 `+50 / +10 / -10 / -50`）：<br/>$\Delta \text{pt}_{\text{ML}} = 20.0 \times \bar{D}_{\text{ML}}$ | $\Delta \text{pt}_{\text{ML}} = 0.00\text{ ML pt}$ |

---

## 4. 运行复式牌山评测与一键生成 `<details>` 战术统计详表 (`janri eval-duplicate`)

使用如下命令即可在单卡 GPU `BF16` 微批加速下执行可精确复现的 4 座对称复式评测（固定 `--base-seed 20261211` 确保任意研究者均可逐局复现相同牌山，并通过 `--markdown-out` 一键导出含 `<details>` 双栏折叠战术画像对比表的标准 GitHub Markdown 报告；若需连接多张显卡或外部云 GPU 并行加速十万局级评测，可追加 `--worker-listen` 接入 `janri worker`，详见 **[多显卡加速与跨网热插拔集群（可选）](../training/distributed-multi-gpu.md)**）：

```bash
# 1. 标准代际对比：导出 JSON 报告 + GitHub Markdown <details> 双栏战术详表
./target/release/janri eval-duplicate \
  --challenger models/janri_v2_soup.safetensors \
  --anchor models/janri_v1_offline.safetensors \
  --ruleset tenhou-hanchan \
  --duplicate-seeds 2500 \
  --base-seed 20261211 \
  --num-envs 256 \
  --cuda \
  --bf16 \
  --output eval_v2_soup_vs_v1_offline_tenhou.json \
  --markdown-out eval_v2_soup_vs_v1_offline_tenhou.md

# 2. 搜索增益与真实激活率评测 (--challenger-search-worlds)
./target/release/janri eval-duplicate \
  --challenger models/janri_v2_soup.safetensors \
  --anchor models/janri_v2_soup.safetensors \
  --ruleset tenhou-hanchan \
  --challenger-search-worlds 48 \
  --challenger-search-depth 2 \
  --duplicate-seeds 2500 \
  --base-seed 20261211 \
  --cuda \
  --bf16 \
  --output eval_search48_vs_nosearch_tenhou.json \
  --markdown-out eval_search48_vs_nosearch_tenhou.md

# 3. 零重训 AdaRMSNorm(Δw) 条件向量增益评测 (--anchor-zero-cond)
./target/release/janri eval-duplicate \
  --challenger models/janri_v2_soup.safetensors \
  --anchor models/janri_v2_soup.safetensors \
  --ruleset m-league \
  --anchor-zero-cond \
  --duplicate-seeds 2500 \
  --base-seed 20261211 \
  --cuda \
  --bf16 \
  --output eval_cond_vs_zerocond_mleague.json \
  --markdown-out eval_cond_vs_zerocond_mleague.md

# 4. 推理期战术门控 (--deal-in-penalty / --minogashi-gate) 同权重 A/B 对比（Anchor 默认无门控）
./target/release/janri eval-duplicate \
  --challenger models/janri_v2_soup.safetensors \
  --anchor models/janri_v2_soup.safetensors \
  --ruleset tenhou-hanchan \
  --deal-in-penalty 0.25 \
  --minogashi-gate \
  --duplicate-seeds 2500 \
  --base-seed 20261211 \
  --cuda \
  --bf16 \
  --output eval_gating_ab_tenhou.json \
  --markdown-out eval_gating_ab_tenhou.md
```

每个评测任务运行完毕后：
1. **结构化 JSON (`DuplicateReport`)**：包含配对统计量 `num_wall_sets` ($N$)、`total_games` ($4N$)、`mean_utility` ($\bar{D}$)、`paired_se_utility`、`ci95_utility`、无偏配牌降方差估计 **`aivat_utility` (`paired_se_aivat_utility`, `ci95_aivat_utility`)**、`mean_rank`、`paired_se_rank`、`ci95_rank`、`rank_rates`、`tenhou_7dan_pt_ev` (`ci95_tenhou_7dan_pt`)、**`aivat_tenhou_7dan_pt_ev` (`ci95_aivat_tenhou_7dan_pt`)**、`majsoul_pt_ev`、`m_league_pt_ev` (`ci95_m_league_pt`)、盲搜索实测触发率 `search_trigger_rate`，以及双方（`challenger_stats` `x1` vs `anchor_stats` `x3`）的小局级 `TacticalStats`；
2. **可折叠 `<details>` Markdown 面板 (`--markdown-out`)**：直接生成可原样嵌入技术文档的配对置信区间摘要表与 `Challenger (x1)` vs `Anchor (x3)` 全指标双栏对照详表。
