# 牌谱复盘与恶手分析 CLI (`janri review`)

`janri review` 支持解析 **天凤 `<mjloggm>` XML 牌谱**、**天凤 JSON (`tenhou.net/6`)**、**雀魂对局 JSON (`Mahjong Soul`)** 以及 **标准 `mjai` JSONL (`.mjson` / `.jsonl`)**（自动识别 `0x1f 0x8b` 文件头透明解压 `.gz`），根据所加载的 `Janri v1` 或 `Janri v2` 权重对指定座位玩家生成逐巡决策对比、顺位效用损失估计与对手听牌危险度报告。

---

## 1. 复盘评估指标

### 1.1 期望效用 $V(s; w, \kappa)$ 与单步损失 $\Delta Q(s, a)$
给定目标赛制的零和顺位权重 $w$ 与素点系数 $\kappa$（`V2RewardCond`），`Janri v1` 输出四顺位偏移 $v_{\text{dp}}[0..4]$，`Janri v2` 额外输出席位中心化素点差 $v_{\text{dp}}[4]$（复盘 JSON 中的 `DecisionReview::v_dp` 保留前 4 列顺位偏移，`expected_utility` 使用完整 5 列合成）：

$$
V(s; w, \kappa) = \sum_{r=0}^{P-1} w_r \cdot v_{\text{dp}}[r] + \kappa \cdot v_{\text{dp}}[4]
$$

对于当前合法候选动作 $a \in \mathcal{A}_{\text{legal}}(s)$：
- **`Janri v1`**：由策略中心化并经经验贝叶斯收缩的 `AdvHead` 给出动作优势 $A(s, a; w)$；
- **`Janri v2`**：`review` 按帧发射契约逐事件推进 `V2RingHistory`，默认仅基于公开信息与 `684` 维策略分布（或开启 `--search-worlds` 后通过 `V2RingHistory::probe` 盲推演得到的候选评估值；仅在显式附加 `--omniscient-oracle` 时读取三家真实暗手并用 `Q_oracle` 的 5 列估值合成）计算动作优势 $A(s, a; w, \kappa)$。

动作条件价值为 $Q(s, a; w, \kappa) = V(s; w, \kappa) + A(s, a; w, \kappa)$。设首选动作为 $a^\star = \arg\max_a Q(s, a; w, \kappa)$，实战动作为 $a_{\text{played}}$，则单步效用损失为：

$$
\Delta Q(s, a_{\text{played}}) = Q(s, a^\star; w, \kappa) - Q(s, a_{\text{played}}; w, \kappa) \ge 0
$$

### 1.2 失误分级 (`BlunderSeverity`)

| 分级 (`BlunderSeverity`) | 判定区间 ($\Delta Q$) | 含义说明 |
| :--- | :--- | :--- |
| **`Optimal`（一致或等价）** | $\Delta Q \le 0.03$ | 与模型首选一致，或与首选期望差距极小 |
| **`Inaccuracy`（微损）** | $0.03 < \Delta Q \le 0.08$ | 存在细微进张枚数损失、副露时机偏差或场况微瑕 |
| **`Mistake`（失误）** | $0.08 < \Delta Q \le 0.18$ | 明显偏离当前场况下的攻防或拆搭选择 |
| **`Blunder`（重大恶手）** | $\Delta Q > 0.18$ | 显著降低整场顺位期望（如对立直切出高危无筋牌、All-Last 错失关键逆转条件） |

### 1.3 去偏对手听牌与铳牌危险度 (`AuxHidden`)
训练期对稀疏正样本施加了正类加权 $\omega_+ = 6.0$，推理与复盘输出下家、对家、上家对 34 种牌的待牌概率时统一执行解析对数赔率去偏：

$$
\hat{p}_{\text{wait}}(\text{opp}, t) = \sigma\bigl(\ell_{\text{wait}}(\text{opp}, t) - \ln(6.0)\bigr)
$$

在 `Janri v2` 中，辅助头还额外输出同样经去偏校准的三家逐牌放铳危险度预测 `opp_danger_probs[3][34]`。

---

## 2. 命令行用法与输出格式

### 2.1 终端文本摘要 (`--format text`)

```bash
janri review \
  --weights models/janri_v1_ppo.safetensors \
  --input logs/20260501_phoenix_00a9.mjson.gz \
  --seat 2 \
  --ruleset tenhou-hanchan \
  --format text
```

输出包含整场 Top-1 / Top-2 一致率、平均单步 EV 损失、综合评分（`0~100`）以及按 $\Delta Q$ 降序排列的重点分歧巡目列表。

### 2.2 结构化 JSON 导出 (`--format json`)

```bash
janri review \
  --weights models/janri_v2_soup.safetensors \
  --input match.mjson \
  --seat 0 \
  --format json \
  --output match_review.json
```

JSON 顶层对应 `ReviewReport` 结构，包含 `source_format`、`ruleset_name`、`rank_weights`、`reviewed_seat`、`summary`、各小局统计 `kyokus[]` 以及逐决策步数组 `decisions[]`（含 `v_dp[4]`、`ev_loss`、`severity`、`opp_wait_probs[3][34]` 与按 $Q$ 值排序的 `candidates[]`）。

### 2.3 单文件离线 HTML 报告 (`--format html`)

```bash
janri review \
  --weights models/janri_v2_soup.safetensors \
  --input match.mjson \
  --seat 0 \
  --search-worlds 32 \
  --search-depth 2 \
  --search-budget-ms 400 \
  --format html \
  --output match_review.html
```

生成的 HTML 文件无外部脚本或字体依赖，可直接在本地浏览器打开查看各小局摘要与逐巡候选动作对比表。

---

## 3. 同一牌谱的跨规则对比复盘

使用 `Janri v2` 多规则权重时，可对同一份牌谱切换 `--ruleset` 参数，对比不同顺位奖惩体系下的推荐动作差异：

```bash
# 天凤半庄规则：四位重罚 (-3.0) 且有和了止/击飞
janri review --weights models/janri_v2_soup.safetensors \
  --input south4_critical.mjson --seat 3 --ruleset tenhou-hanchan

# M-League 规则：重争一 (+2.25, κ=0.50)、切上满贯、允许箱下立直、无击飞无和了止
janri review --weights models/janri_v2_soup.safetensors \
  --input south4_critical.mjson --seat 3 --ruleset m-league
```
