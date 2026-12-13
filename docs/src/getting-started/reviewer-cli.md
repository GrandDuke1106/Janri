# 牌谱复盘与恶手分析 CLI (`janri review`)

`janri review` 是内置于单二进制中的多格式牌谱转换与定量决策复盘工具。它原生支持自动检测并直接解析 **天凤 `<mjloggm>` XML 牌谱**、**天凤原始 JSON (`tenhou.net/6`)**、**雀魂原始对局 JSON (`Mahjong Soul`)** 以及 **标准 `mjai` JSONL (`.mjson` / `.jsonl`)**（所有格式均通过文件头 `0x1f 0x8b` 魔数透明支持 `gzip` 流式解压），为指定视角玩家生成 **顺位期望效用损失（Rank-EV Loss）**、**候选动作策略概率与 Q 值分布** 以及 **三家对手隐手牌听牌危险度诊断**。

---

## 1. 复盘数学指标定义

`janri review` 同时联合 **零均值四顺位价值头 (`ValueHead`)**、**经验贝叶斯收缩优势头 (`AdvHead`)** 与 **去偏对手听牌预测头 (`AuxHiddenHead`)** 提供三维定量诊断：

### 1.1 顺位效用期望值 $V(s, w)$ 与优势损失 $\Delta Q(s, a)$
给定目标规则集的顺位效用权重向量 $w = (w_0, w_1, w_2, w_3)$（满足 $\sum_{r=0}^3 w_r = 0$），模型首先预测当前局面四顺位零和中心化分布偏置 $v_{\text{dp}}[0..4]$，基准局面价值为：

$$
V(s, w) = \sum_{r=0}^{3} w_r \cdot v_{\text{dp}}[r]
$$

对于所有合法候选动作 $a \in \mathcal{A}_{\text{legal}}(s)$，`AdvHead` 输出经过策略加权中心化（$\sum_a \pi(a|s) A(s, a) = 0$）与经验贝叶斯收缩（$\lambda_{\text{shrink}} = 4 \times 10^{-4}$）的优势估计 $A(s, a)$（若加载的是尚未经过 MPO/RL 优势头校准的纯监督预训练权重，`review.rs` 会自动回退为策略中心化并经经验贝叶斯收缩的隐式玻尔兹曼对数优势 $\tau \cdot (\ln \pi(a|s) - \mathbb{E}_\pi[\ln \pi])$），从而得到动作条件 Q 值：

$$
Q(s, a; w) = V(s, w) + A(s, a; w)
$$

设模型最优推荐动作为 $a^\star = \arg\max_{a} Q(s, a; w)$，实战玩家采取的动作为 $a_{\text{played}}$，则单步 **顺位效用损失 ($\Delta Q$, 单位：归一化顺位效用)** 定义为：

$$
\Delta Q(s, a_{\text{played}}) = Q(s, a^\star; w) - Q(s, a_{\text{played}}; w) \ge 0
$$

### 1.2 恶手严重度分级 (`BlunderSeverity`)

`review.rs` 按单步效用损失 $\Delta Q$ 将每次非强制决策严格划分为四档 `BlunderSeverity`：

| 分级枚举 (`BlunderSeverity`) | 判定阈值 ($\Delta Q$) | 实战战术含义 |
| :--- | :--- | :--- |
| **`Optimal` (最优 / 等价最优)** | $\Delta Q \le 0.03$ | 与模型最优推荐一致，或处于微差等价候选区间内 |
| **`Inaccuracy` (疑问手 / 微损)** | $0.03 < \Delta Q \le 0.08$ | 存在明确牌效枚数损失、过早副露/弃和或顺位场况微瑕 |
| **`Mistake` (明显失误)** | $0.08 < \Delta Q \le 0.18$ | 显著偏离最优攻防阈值（如错误拆搭损失关键改良、不当押引） |
| **`Blunder` (重大恶手)** | $\Delta Q > 0.18$ | 严重损毁半庄顺位期望（如对立直切无筋高危牌、All-Last 错失逆转立直/和牌导致掉顺） |

### 1.3 去偏对手听牌危险度 (`AuxHiddenHead` Debiased Deal-In Risk)
由于训练期为克服正负样本稀疏性对听牌正样本施加了 `wait_pos_weight = 6.0` 加权，`janri review` 在输出下家（Shimocha）、对家（Toimen）、上家（Kamicha）对 34 种牌的真实听牌后验概率时，严格执行解析去偏变换：

$$
\hat{p}_{\text{wait}}(\text{opp}, t) = \sigma\bigl(\text{logit}_{\text{wait}}(\text{opp}, t) - \ln(6.0)\bigr)
$$

从而为每一张候选舍牌给出校准后的精确放铳概率百分比。

---

## 2. 命令行用法与输出格式

### 2.1 终端彩色摘要 (`--format text`)

```bash
janri review \
  --weights models/janri_v2_soup.safetensors \
  --input logs/20260501_phoenix_00a9.mjson.gz \
  --seat 2 \
  --ruleset tenhou-hanchan \
  --format text
```

终端输出将汇总：
- **整局一致率 (Top-1 / Top-2 Match Rate)** 与 **平均单步 EV 损失 (Mean EV Loss)**；
- **综合实力评级 (Rating Score, 0~100)**；
- 按单步效用损失 $\Delta Q$ 降序排列的**重点失误/恶手巡目详单**（展示当前手牌、宝牌指示牌、实战动作 vs AI 最优候选动作的概率、优势、$Q$ 值与放铳率）。

### 2.2 结构化 JSON 导出 (`--format json`)
适用于批量统计人类选手或对比不同版本 AI 的决策分歧：

```bash
janri review \
  --weights models/janri_v2_soup.safetensors \
  --input match.mjson \
  --seat 0 \
  --format json \
  --output match_review.json
```

导出的 JSON 报告对应 `ReviewReport` 结构体，顶层包含 `source_format`（自动识别的源牌谱类型）、`ruleset_name`、`rank_weights`、`reviewed_seat`、`player_names`、`total_kyokus`、整局统计对象 `summary`（含 `top1_match_rate`、`top2_match_rate`、`mean_ev_loss`、`rating_score` 等）、各小局汇总 `kyokus[]` 以及逐非强制步诊断数组 **`decisions[]`**。每条 `DecisionReview` 元素记录局号、巡目、`at_kan_select` 与 `at_reach_discard` 微状态标记、零和四顺位价值向量 `v_dp[4]`、顺位概率 `rank_probs[4]`、单步效用损失 `ev_loss`、严重度分级 `severity`、去偏对手待牌概率 `opp_wait_probs[3][34]`、搜索推演世界数 `search_worlds_evaluated`，以及按 $Q$ 值排序的候选动作数组 **`candidates[]`**（每项为 `{action_id, label, prob, advantage, q_value, deal_in_risk}`）。

### 2.3 独立单文件 HTML 复盘表格报告 (`--format html`)
生成零外部资源依赖、无需联网即可在任意浏览器直接打开的单文件 HTML 决策诊断表格报告（清晰呈现整局一致率摘要、按 `ev_loss` 排序的重点恶手速览表以及逐巡 `decisions[].candidates` 概率、优势、$Q$ 值、放铳危险度与 `BlunderSeverity` 高亮标签）：

```bash
janri review \
  --weights models/janri_v2_soup.safetensors \
  --input match.mjson \
  --seat 0 \
  --search-worlds 48 \
  --search-depth 2 \
  --search-budget-ms 400 \
  --format html \
  --output match_review.html
```

（同样支持 `--search-max-top1-skip`、`--search-min-entropy`、`--search-max-gap`、`--search-close-points`、`--search-top-k`、`--search-gibbs-sweeps`、`--search-prior-blend`、`--search-force` 与 `--deal-in-penalty` / `--minogashi-gate` 参数定制复盘搜索粒度。）

---

## 3. 进阶技巧：同一局面的跨规则对比复盘 (Cross-Ruleset Counterfactual Review)

借助 `Janri v2` 的单权重 `AdaRMSNorm(x, Δw)` 多规则条件化能力，你可以对**完全相同的牌谱局面**分别指定 `--ruleset tenhou-hanchan` 与 `--ruleset m-league` 进行对比复盘：

```bash
# 天凤规则视角：严厉规避四位 (-3.0)，大劣势或平局边缘更倾向兜牌保三争二
janri review --weights models/janri_v2_soup.safetensors \
  --input south4_critical.mjson --seat 3 --ruleset tenhou-hanchan

# M-League 规则视角：一位高额奖励 (+2.5)，头跳且无击飞，积极寻求高打点直击逆转
janri review --weights models/janri_v2_soup.safetensors \
  --input south4_critical.mjson --seat 3 --ruleset m-league
```

这一功能直观展示了模型能够根据目标赛事的终局顺位效用张量实时重塑攻防阈值与副露倾向。
