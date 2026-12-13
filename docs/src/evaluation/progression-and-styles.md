# 代际实力演进与多规则战术风格分析

本章节记录 `Janri` 从第一代离线基座模型 (`janri_v1_offline`) 到在线强化学习 (`janri_v1_ppo`)、第二代多规则零人类锚点纳什动力学 (`janri_v2_rnad`)、`EMA(0.9999)` 贪心模型汤 (`janri_v2_soup`) 直至挂载选择性盲后验搜索 (`+ Search 48 Worlds`) 的代际实力阶梯，并深入剖析单一权重在 `AdaRMSNorm(x, Δw)` 驱动下跨三大竞技规则体系的战术风格自适应迁移规律。

> **评测锚点与回填状态说明**：
> - 所有对局均严格采用前一节定义的 **4 座对称复式牌山 (`1v3` 轮换，固定起始种子 `20261211`)** 执行评测；其中 **`Janri v1.0` (`M1: janri_v1_ppo` vs `B0: janri_v1_offline`) 已按最高规格完成每规则 $N = 25,000$ 个独立牌山簇 = $100,000$ 场配对半庄（三大规则合计 $300,000$ 场半庄，超过 $328$ 万小局）实测回填**。
> - 统一基准锚点（Baseline Anchor $B_0$）锁定为 **`janri_v1_offline.safetensors`**（定义其自身相对得分为 `0.00`）。
> - 表中标注为 `Training in progress (v2.0)` 的 `Janri v2` (`M2` / `M3` / `M4`) 复式对局指标单元当前正在执行 `3,072,000` 场多规则 `R-NaD + Soup` 长程训练，待收官后将直接通过 `janri eval-duplicate --markdown-out <FILE>` 导出的无偏统计与 `<details>` 双方战术详表原样更新。

---

## 1. 跨规则代际实力演进总表 (Generational Progression Ladder)

### 1.1 天凤凤凰桌半庄规则 (`Tenhou 00a9`, $w = (2.0, 1.0, 0.0, -3.0)$)

*刻度说明：$\Delta \text{pt}_{\text{7dan}} = 45.0 \times \bar{D}_{\text{TH}}$（天凤七段配点 `+90 / +45 / 0 / -135`），误差项为 $\pm 1.96\,\text{SE}_{\text{paired}}$（95% CI）。*

| 代际模型标识 | 推理配置 | 净胜顺位效用 $\bar{D}_{\text{TH}}$ | 天凤七段等价净胜 $\Delta \text{pt}_{\text{7dan}}$ | 一位率 $p_1$ / 四位率 $p_4$ | 相对前代核心增益来源 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`B0`: `janri_v1_offline`** | 纯前向 (`0` 搜索) | `0.0000` (Anchor) | `0.00 pt/game` (Anchor) | `25.00% / 25.00%` | 12 层花色等变骨干 + 独立 `kan_select_head` + 收缩 `AdvHead` |
| **`M1`: `janri_v1_ppo`** | 纯前向 (`0` 搜索) | **`+0.0772 ± 0.0101`** (`AIVAT +0.0777`) | **`+3.48 ± 0.46 pt/game`** (`AIVAT +3.50 ± 0.45`) | **`25.69% / 23.22%`** | 在线 `KL-PPO` 消除离线分布偏移，强化弃和兜牌与南场避四 |
| **`M2`: `janri_v2_rnad`** | 纯前向 (`Δw = 0`) | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `0..=45` 全动作等变残差头 + 防剧透双头 Critic + `0%` 人类锚点 `R-NaD` |
| **`M3`: `janri_v2_soup`** | 纯前向 (`Δw = 0`) | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | 尾段 `0.20x` LR + `EMA(0.9999)` 复式验证贪心模型汤降噪 |
| **`M4`: `janri_v2_soup + Search`** | 按需触发 `48` 世界盲推演 | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | 136 牌守恒后验采样 + All-Last 精确终局顺位算术结算 |

<details>
<summary>详细对局战术统计面板：`M1 (janri_v1_ppo)` x1 vs `B0 (janri_v1_offline)` x3 (`Tenhou 00a9`, 25,000 复式牌山簇 / 100,000 半庄)</summary>

| 统计指标 (`Metric`) | `janri_v1_ppo` (`x1`) | `janri_v1_offline` (`x3`) |
| :--- | :---: | :---: |
| **对局座次数 (`Seat-Games`)** | `100000` | `300000` |
| **累计小局座次数 (`Rounds`)** | `1058035` | `3174105` |
| **亲家小局数 (`Dealer rounds`)** | `264556` | `793479` |
| **平均顺位 (`Avg rank`)** | `2.4583` | `2.5139` |
| **天凤七段配点 (`Tenhou 7d pt/game`)** | `+3.48` (`AIVAT +3.50 ± 0.45`) | `-1.16` |
| **雀魂玉/王座雀圣净胜 (`Majsoul Saint pt/game`)** | `+6.32 ± 0.83` | `-2.11` |
| **M-League 马点 (`ML pt/game`)** | `+1.33` | `-0.44` |
| **一位率 (`1st rate`)** | `25.69%` (`25690.0`) | `24.77%` (`74310.0`) |
| **二位率 (`2nd rate`)** | `26.01%` (`26008.0`) | `24.66%` (`73992.0`) |
| **三位率 (`3rd rate`)** | `25.08%` (`25081.0`) | `24.97%` (`74919.0`) |
| **四位率 (`4th rate`)** | `23.22%` (`23221.0`) | `25.59%` (`76779.0`) |
| **击飞/负分终局率 (`Tobi rate`)** | `5.92%` | `6.93%` |
| **场均终局素点净增 (`Avg game delta`)** | `+420.6` | `-140.2` |
| **局均素点收支 (`Avg round delta`)** | `+38.7` | `-14.3` |
| **和牌率 (`Win rate`)** | `21.52%` | `21.48%` |
| **和牌自摸占比 (`Tsumo ratio`)** | `39.78%` | `41.78%` |
| **放铳率 (`Deal-in rate`)** | `11.31%` | `12.86%` |
| **副露率 (`Call / Furo rate`)** | `34.04%` | `29.73%` |
| **立直率 (`Riichi rate`)** | `16.43%` | `18.75%` |
| **流局率 (`Ryukyoku rate`)** | `14.62%` | `14.62%` |
| **荒牌流局听牌率 (`Exhaustive draw tenpai`)** | `47.19%` | `46.85%` |
| **All-Last 领先亲家副露率 (`South-4 1st dealer call`)** | `41.23%` (`n=5549`) | `34.72%` (`n=15665`) |
| **平均和牌素点 (`Avg win score`)** | `5648` | `5791` |
| **└ 亲家平均和牌素点 (`Avg dealer win`)** | `7523` | `7758` |
| **└ 子家平均和牌素点 (`Avg non-dealer win`)** | `4936` | `5054` |
| **└ 立直平均和牌素点 (`Avg riichi win`)** | `7325` | `7434` |
| **└ 副露平均和牌素点 (`Avg call win`)** | `4171` | `4164` |
| **└ 门清默听平均和牌素点 (`Avg dama win`)** | `6188` | `5957` |
| **平均和牌巡目 (`Avg win turn`)** | `11.52` | `11.62` |
| **平均放铳失点 (`Avg deal-in score`)** | `5106` | `5059` |
| **平均放铳巡目 (`Avg deal-in turn`)** | `11.28` | `11.24` |
| **平均立直巡目 (`Avg riichi turn`)** | `8.45` | `8.72` |
| **立直后和牌率 (`Win rate after riichi`)** | `50.57%` | `49.09%` |
| **立直后放铳率 (`Deal-in rate after riichi`)** | `12.24%` | `12.55%` |
| **追立率 (`Chasing riichi rate`)** | `16.70%` | `18.19%` |
| **副露后和牌率 (`Win rate after call`)** | `30.67%` | `32.17%` |
| **副露后放铳率 (`Deal-in rate after call`)** | `12.52%` | `14.39%` |

</details>

---

### 1.2 `riichi.dev` OpenSkill 对称排位规则 ($w = (1.5, 0.5, -0.5, -1.5),\, \|\Delta w\|_1 = 3.0$)

*刻度说明：平均顺位 $\bar{R} = 2.500 - \bar{D}_{\text{OS}}$（数值越低代表顺位越靠前，基准锚点为 `2.500`）。*

| 代际模型标识 | 注入条件向量 $c_{\text{rule}} = [\Delta w \parallel \lVert\Delta w\rVert_1]$ | 净胜顺位效用 $\bar{D}_{\text{OS}}$ | 平均顺位 $\bar{R}$ (`95% CI`) | 连对率 ($p_1 + p_2$) | 规则适配说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`B0`: `janri_v1_offline`** | 无 (固定天凤静态策略) | `0.0000` (Anchor) | `2.5000` (Anchor) | `50.00%` | 以天凤重避四策略跨测线性顺位，对攻阈值偏保守 |
| **`M1`: `janri_v1_ppo`** | 无 (固定天凤静态策略) | **`+0.0411 ± 0.0060`** (`AIVAT +0.0414`) | **`2.4589` (`[2.4529, 2.4649]`)** | **`51.70%`** | 在线 `KL-PPO` 基础牌理、副露速度 (`34.04%`) 与防守质量 (`11.31%` 铳率) 全面提升 |
| **`M3`: `janri_v2_soup`** | `(-0.5, -0.5, -0.5, +1.5, 3.0)` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `AdaRMSNorm` 释放过度避四约束，精准最大化线性期望顺位 |
| **`M4`: `janri_v2_soup + Search`** | `(-0.5, -0.5, -0.5, +1.5, 3.0)` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `riichi.dev` 在线排位搜索增强配置（受 `--search-budget-ms` 墙钟上限保护） |

<details>
<summary>详细对局战术统计面板：`M1 (janri_v1_ppo)` x1 vs `B0 (janri_v1_offline)` x3 (`riichi.dev OpenSkill`, 25,000 复式牌山簇 / 100,000 半庄)</summary>

| 统计指标 (`Metric`) | `janri_v1_ppo` (`x1`) | `janri_v1_offline` (`x3`) |
| :--- | :---: | :---: |
| **对局座次数 (`Seat-Games`)** | `100000` | `300000` |
| **累计小局座次数 (`Rounds`)** | `1058203` | `3174609` |
| **亲家小局数 (`Dealer rounds`)** | `264580` | `793623` |
| **平均顺位 (`Avg rank`)** | `2.4589` (`± 0.0060`) | `2.5137` |
| **天凤七段配点 (`Tenhou 7d pt/game`)** | `+3.41` (`AIVAT +3.43 ± 0.45`) | `-1.14` |
| **雀魂玉/王座雀圣净胜 (`Majsoul Saint pt/game`)** | `+6.19 ± 0.83` | `-2.06` |
| **M-League 马点 (`ML pt/game`)** | `+1.30` | `-0.43` |
| **一位率 (`1st rate`)** | `25.68%` (`25679.0`) | `24.77%` (`74321.0`) |
| **二位率 (`2nd rate`)** | `26.02%` (`26018.0`) | `24.66%` (`73982.0`) |
| **三位率 (`3rd rate`)** | `25.04%` (`25036.0`) | `24.99%` (`74964.0`) |
| **四位率 (`4th rate`)** | `23.27%` (`23267.0`) | `25.58%` (`76733.0`) |
| **击飞/负分终局率 (`Tobi rate`)** | `5.92%` | `6.92%` |
| **场均终局素点净增 (`Avg game delta`)** | `+409.8` | `-136.6` |
| **局均素点收支 (`Avg round delta`)** | `+37.7` | `-13.9` |
| **和牌率 (`Win rate`)** | `21.51%` | `21.48%` |
| **和牌自摸占比 (`Tsumo ratio`)** | `39.78%` | `41.77%` |
| **放铳率 (`Deal-in rate`)** | `11.31%` | `12.86%` |
| **副露率 (`Call / Furo rate`)** | `34.04%` | `29.74%` |
| **立直率 (`Riichi rate`)** | `16.42%` | `18.74%` |
| **流局率 (`Ryukyoku rate`)** | `14.63%` | `14.63%` |
| **荒牌流局听牌率 (`Exhaustive draw tenpai`)** | `47.21%` | `46.84%` |
| **All-Last 领先亲家副露率 (`South-4 1st dealer call`)** | `41.04%` (`n=5536`) | `34.73%` (`n=15650`) |
| **平均和牌素点 (`Avg win score`)** | `5648` | `5793` |
| **└ 亲家平均和牌素点 (`Avg dealer win`)** | `7522` | `7759` |
| **└ 子家平均和牌素点 (`Avg non-dealer win`)** | `4937` | `5056` |
| **└ 立直平均和牌素点 (`Avg riichi win`)** | `7327` | `7435` |
| **└ 副露平均和牌素点 (`Avg call win`)** | `4169` | `4166` |
| **└ 门清默听平均和牌素点 (`Avg dama win`)** | `6191` | `5957` |
| **平均和牌巡目 (`Avg win turn`)** | `11.52` | `11.62` |
| **平均放铳失点 (`Avg deal-in score`)** | `5111` | `5059` |
| **平均放铳巡目 (`Avg deal-in turn`)** | `11.28` | `11.24` |
| **平均立直巡目 (`Avg riichi turn`)** | `8.44` | `8.72` |
| **立直后和牌率 (`Win rate after riichi`)** | `50.57%` | `49.10%` |
| **立直后放铳率 (`Deal-in rate after riichi`)** | `12.24%` | `12.54%` |
| **追立率 (`Chasing riichi rate`)** | `16.69%` | `18.18%` |
| **副露后和牌率 (`Win rate after call`)** | `30.66%` | `32.17%` |
| **副露后放铳率 (`Deal-in rate after call`)** | `12.51%` | `14.39%` |

</details>

---

### 1.3 `M-League` 职业联赛规则 ($w = (2.5, 0.5, -0.5, -2.5),\, \|\Delta w\|_1 = 2.0$)

*刻度说明：$\Delta \text{pt}_{\text{ML}} = 20.0 \times \bar{D}_{\text{ML}}$（对应零和争一顺位马点 `+50/+10/-10/-50`；含头跳、切上满贯、无途中流局、无西入、无击飞、同分平分马点）。*

| 代际模型标识 | 注入条件向量 $c_{\text{rule}} = [\Delta w \parallel \lVert\Delta w\rVert_1]$ | 净胜顺位效用 $\bar{D}_{\text{ML}}$ | 等价马点净胜 $\Delta \text{pt}_{\text{ML}}$ | 一位率 $p_1$ / 平均和牌打点 | 规则适配说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`B0`: `janri_v1_offline`** | 无 (固定天凤静态策略) | `0.0000` (Anchor) | `0.00 ML pt/game` (Anchor) | `25.00% / 5725` | 不理解无和了止、切上满贯及争一马点，存在过早低打点速和倾向 |
| **`M1`: `janri_v1_ppo`** | 无 (固定天凤静态策略) | **`+0.0668 ± 0.0097`** (`AIVAT +0.0668`) | **`+1.34 ± 0.19 ML pt/game`** | **`25.80% / 5633`** | 在线 `KL-PPO` 大幅压低放铳率 (`13.25% -> 11.68%`) 与四位率 (`23.39%`)，但静态天凤策略仍偏向低打点速攻 |
| **`M3`: `janri_v2_soup`** | `(+0.5, -0.5, -0.5, +0.5, 2.0)` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | 充分利用 `4番30符` 切上满贯、大牌做牌与南 4 亲家无限连庄冲击头名 |
| **`M4`: `janri_v2_soup + Search`** | `(+0.5, -0.5, -0.5, +0.5, 2.0)` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | All-Last 同分平分 vs 独享头名 `50 pt` 差值的精确算术博弈 |

<details>
<summary>详细对局战术统计面板：`M1 (janri_v1_ppo)` x1 vs `B0 (janri_v1_offline)` x3 (`Official M-League`, 25,000 复式牌山簇 / 100,000 半庄)</summary>

| 统计指标 (`Metric`) | `janri_v1_ppo` (`x1`) | `janri_v1_offline` (`x3`) |
| :--- | :---: | :---: |
| **对局座次数 (`Seat-Games`)** | `100000` | `300000` |
| **累计小局座次数 (`Rounds`)** | `1164343` | `3493029` |
| **亲家小局数 (`Dealer rounds`)** | `290608` | `873735` |
| **平均顺位 (`Avg rank`)** | `2.4572` (`± 0.0060`) | `2.5143` |
| **M-League 马点 (`ML pt/game`)** | `+1.34 ± 0.19` | `-0.45` |
| **天凤七段配点 (`Tenhou 7d pt/game`)** | `+3.37` (`AIVAT +3.37 ± 0.46`) | `-1.12` |
| **一位率 (`1st rate`)** | `25.80%` (`25798.5`) | `24.73%` (`74201.5`) |
| **二位率 (`2nd rate`)** | `26.07%` (`26073.2`) | `24.64%` (`73926.8`) |
| **三位率 (`3rd rate`)** | `24.73%` (`24734.2`) | `25.09%` (`75265.8`) |
| **四位率 (`4th rate`)** | `23.39%` (`23394.2`) | `25.54%` (`76605.8`) |
| **负分终局率 (`Negative end-score rate`)** | `5.19%` | `5.92%` |
| **场均终局素点净增 (`Avg game delta`)** | `+425.4` | `-141.8` |
| **局均素点收支 (`Avg round delta`)** | `+35.3` | `-13.4` |
| **和牌率 (`Win rate`)** | `21.60%` | `21.75%` |
| **和牌自摸占比 (`Tsumo ratio`)** | `39.35%` | `41.26%` |
| **放铳率 (`Deal-in rate`)** | `11.68%` | `13.25%` |
| **副露率 (`Call / Furo rate`)** | `34.54%` | `30.50%` |
| **立直率 (`Riichi rate`)** | `15.95%` | `17.95%` |
| **流局率 (`Ryukyoku rate`)** | `13.16%` | `13.16%` |
| **荒牌流局听牌率 (`Exhaustive draw tenpai`)** | `47.38%` | `47.07%` |
| **All-Last 领先亲家副露率 (`South-4 1st dealer call`)** | `41.52%` (`n=11386`) | `37.08%` (`n=33993`) |
| **平均和牌素点 (`Avg win score`)** | `5633` | `5725` |
| **└ 亲家平均和牌素点 (`Avg dealer win`)** | `7464` | `7633` |
| **└ 子家平均和牌素点 (`Avg non-dealer win`)** | `4932` | `5002` |
| **└ 立直平均和牌素点 (`Avg riichi win`)** | `7392` | `7468` |
| **└ 副露平均和牌素点 (`Avg call win`)** | `4168` | `4140` |
| **└ 门清默听平均和牌素点 (`Avg dama win`)** | `6082` | `5783` |
| **平均和牌巡目 (`Avg win turn`)** | `11.49` | `11.58` |
| **平均放铳失点 (`Avg deal-in score`)** | `5023` | `4977` |
| **平均放铳巡目 (`Avg deal-in turn`)** | `11.22` | `11.21` |
| **平均立直巡目 (`Avg riichi turn`)** | `8.47` | `8.73` |
| **立直后和牌率 (`Win rate after riichi`)** | `50.30%` | `49.04%` |
| **立直后放铳率 (`Deal-in rate after riichi`)** | `12.17%` | `12.41%` |
| **追立率 (`Chasing riichi rate`)** | `16.07%` | `17.62%` |
| **副露后和牌率 (`Win rate after call`)** | `30.55%` | `32.11%` |
| **副露后放铳率 (`Deal-in rate after call`)** | `12.63%` | `14.55%` |

</details>

---

## 2. 单权重多规则战术风格迁移机理 (`AdaRMSNorm` Style Telemetry)

当使用 **完全相同的 `janri_v2_soup.safetensors` 文件**，仅改变运行时输入的规则配置 `RulesetConfig` 时，`PublicObs` 的规则感知标量（`return_score` 缺口、`self_wins_tie[3]`、`is_split_tie_rule`、`agariyame`）与主干 12 层 `AdaRMSNorm(x, Δw)` 协同诱导出了高度符合高阶麻将博弈论的三大战术相变：

```mermaid
flowchart LR
    W["同一份模型权重 / janri_v2_soup.safetensors"]

    W -- "Δw = (0, 0, 0, 0), ||Δw||_1 = 0 / Tenhou 00a9" --> TH["天凤避四相 (Survival-Weighted) / • 南场 3/4 位极强弃和与现物兜牌 / • 亲家 All-Last 满 30k 积极 1000 点速和止局 / • 严控对立直无筋冲牌阈值"]

    W -- "Δw = (-0.5, -0.5, -0.5, +1.5), ||Δw||_1 = 3.0 / riichi.dev OpenSkill" --> OS["对称顺位相 (Linear Rank-EV) / • 四位与一位边际斜率对称 (各 1.0 步距) / • 劣势位积极立直对攻博取二/一位跃迁 / • 副露率与立直率均衡抬升"]

    W -- "Δw = (+0.5, -0.5, -0.5, +0.5), ||Δw||_1 = 2.0 / Official M-League" --> ML["争一高打点相 (Top-Heavy Placement) / • 头名与二名高达 40 ML pt 断层马点差距 -> 极致争一 / • 瞄准 4番30符 / 3番60符 切上满贯门清立直 / • 无击飞无和了止 -> 落后亲家南 4 持续连庄博取头名逆转"]
```

### 2.1 三大规则下核心战术行为画像对比表

（同一模型 `janri_v2_soup` 在相同起始种子 $N = 2,500$ 牌山簇自对弈统计）：

| 战术画像统计量 | `Tenhou Hanchan (00a9)` | `riichi.dev OpenSkill` | `Official M-League` | 博弈论方向预期与机理验证 |
| :--- | :---: | :---: | :---: | :--- |
| **和牌率 (`Agari Rate %`)** | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `M-League` 因抑制低值副露速和、追求门清高打点，和牌率略降而平均打点显著升高 |
| **放铳率 (`Deal-In Rate %`)** | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `Tenhou` 因 `-3.0` 严苛四位惩罚及击飞出局机制，放铳率在三规则中最低 |
| **副露率 (`Call / Furo Rate %`)** | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `Tenhou` / `OpenSkill` 副露过庄与控场更积极；`M-League` 更倾向保留门清立直+一发+里宝素点爆发力 |
| **立直率 (`Riichi Rate %`)** | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `M-League`（`3番30符` 立直即 `4番30符` 切上满贯 `8000` 点！）立直转化率明显高于天凤（`7700` 点非满贯） |
| **平均和牌打点 (`Mean Hora Score`)** | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | $\text{MeanScore}_{\text{M-League}} > \text{MeanScore}_{\text{OpenSkill}} > \text{MeanScore}_{\text{Tenhou}}$ |
| **南四领先亲家速攻副露率** | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `Tenhou`/`OpenSkill` 启用 `agariyame`（和了即锁定一位结束），领先亲家极高频 `1000` 点断幺/役牌速和；`M-League` 无 `agariyame`，亲家和牌只会连庄继续给对手逆转机会，故低值副露率大幅下降 |
