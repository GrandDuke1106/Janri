# 多平台规则矩阵 (`Tenhou` / `Mahjong Soul` / `riichi.dev` / `M-League`)

不同竞技平台与职业联赛虽然共享日本立直麻将的核心牌理，但在**终局顺位收益分布、多人荣和裁决、途中流局、击飞、西入、同分破平（Tie-Break）以及满贯/役满细则**上存在决定性的战术差异。例如：在天凤凤凰桌中，四位惩罚极重（`-3.0`）且严守起家顺位破平；而在 `M-League` 职业联赛规则中，一位享有巨额头名赏（Oka + Uma），没有击飞与西入，且同分玩家平分顺位马点。

`janri-core::ruleset::RulesetConfig` 将这些差异完整参数化为编译期零开销结构体，并与 `janri-obs` 及 `Janri v2` 的 `AdaRMSNorm(x, Δw)` 构成端到端联动。

---

## 1. 五大内置规则集全参数对照矩阵

| 规则维度 / 字段 | `tenhou_hanchan()` (`00a9` 凤凰半庄) | `tenhou_tonpu()` (`00a1` 凤凰东风) | `mahjong_soul_hanchan()` (雀魂段位半庄) | `riichi_dev_openskill()` (`riichi.dev` 排位) | `m_league()` (M-League 联赛) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **配给原点 (`start_score`)** | `25,000` | `25,000` | `25,000` (无头名赏精算原点) | `25,000` | `25,000` |
| **完场必要点数 (`return_score`)** | `30,000` | `30,000` | `30,000` (1 位完场线) | `30,000` | `30,000` |
| **基准局数 (`base_rounds`)** | `8` (东南战) | `4` (东风战) | `8` (东南战) | `8` (东南战) | `8` (东南战) |
| **西入延长 (`west_extension`)** | `true` (全员 `< 30k`) | `true` (南入 `< 30k`) | `true` (全员 `< 30k`) | `true` (全员 `< 30k`) | **`false`** (南 4 必完赛) |
| **击飞结束 (`bust_ends_game`)** | `true` (`< 0` 点即终局) | `true` (`< 0` 点即终局) | `true` (`< 0` 点即终局) | `true` | **`false`** (负分继续打) |
| **亲家和了止/听牌止 (`agariyame` / `tenpaiyame`)** | `true` / `true` | `true` / `true` | `true` / `true` | `true` / `true` | **`false` / `false`** |
| **途中流局 (`abortive_draws`)** | `true` (九种/四风/四杠/四立直) | `true` | `true` | `true` | **`false`** (无途中流局) |
| **流局满贯 (`nagashi_mangan`)** | `true` | `true` | `true` | `true` | **`false`** |
| **多人荣和策略 (`multi_ron`)** | 双响有效，三家和流局 (`DoubleRonTripleAbort`) | 双响有效，三家和流局 | **允许三家和** (`AllowTripleRon`) | 双响有效，三家和流局 | **严格头跳** (`Atamahane`) |
| **双响本场棒归属 (`double_ron_honba_atamahane`)** | `true` (仅头跳位拿本场棒) | `true` | **`false`** (每位赢家均拿本场棒) | `true` | `true` (单人头跳) |
| **切上满贯 (`kiriage_mangan`)** | `false` (`4番30符 = 7700/11600`) | `false` | `false` | `false` | **`true`** (`4番30符 = 8000/12000`) |
| **数え役満 (`kazoe_yakuman`, `13+ han`)** | `true` | `true` | `true` | `true` | **`false`** (最高三倍满封顶) |
| **单牌型双倍役满 (`single_pattern_double_yakuman`)** | `false` (四暗单骑等计 1 倍) | `false` | **`true`** (四暗单骑/国士十三面等计 2 倍) | `false` | `false` |
| **复合役满叠加 (`composite_yakuman`)** | `true` (字一色+大四喜叠加) | `true` | `true` | `true` | `false` |
| **立直暗杠严苛面子检查 (`strict_riichi_ankan_mentsu`)** | `false` (听牌集不变即可) | `false` | **`true`** (禁改任何备选面子拆解) | `false` | **`true`** |
| **终局同分破平 (`tie_break`)** | 起家席位优先 (`InitialSeatOrder`: `0>1>2>3`) | 起家席位优先 | 起家席位优先 | 起家席位优先 | **同分平分马点** (`SplitRankWeights`) |
| **归一化零和顺位权重 $w$** | `(2.0, 1.0, 0.0, -3.0)` | `(2.0, 1.0, 0.0, -3.0)` | **`(1.80, 0.95, 0.15, -2.90)`**<br/>*(玉/王座段位战强避四；另附 `mahjong_soul_tournament()` 对称 `(1.5, 0.5, -0.5, -1.5)`)* | `(1.5, 0.5, -0.5, -1.5)` | `(2.5, 0.5, -0.5, -2.5)` |
| **素点线性奖励 (`point_bonus_per_10k`)** | `0.0` (纯顺位闭合) | `0.0` | `0.0` (可配置扩展) | `0.0` (纯 OpenSkill 顺位) | `0.0` (默认与四顺位 `v_dp` 严格零残差闭合，可选配自定义素点斜率) |

---

## 2. 终局顺位与同分效用结算公式 (`settle_final_game`)

当半庄（或东风战）进入终局时，`RulesetConfig::settle_final_game(raw_scores, leftover_kyotaku)` 按如下精确算术计算四位玩家的零和收益向量 $u \in \mathbb{R}^4$（始终满足 $\sum_{i=0}^3 u_i = 0$）：

### 2.1 桌面残留供托（立直棒）归属
若最后一局以荒牌流局（听牌止或南 4 亲不听流局）结束，桌面上可能遗留 $K_{\text{left}} > 0$ 根未收回的 `1000` 点立直棒：
- 在 `TieBreakPolicy::InitialSeatOrder`（天凤 / 雀魂 / `riichi.dev`）下，$1000 \cdot K_{\text{left}}$ 点全额判给按 `(raw_score DESC, initial_seat ASC)` 排序的第一名；
- 在 `TieBreakPolicy::SplitRankWeights`（`M-League` 规则）下，若有多名玩家并列最高分，则残留供托点数在并列头名之间均分。

### 2.2 顺位权重分配与同分平分机制
设顺位基准权重为 $w = (w_0, w_1, w_2, w_3)$（对应第 1、2、3、4 名，且 $\sum_{r=0}^3 w_r = 0$）：
- **`InitialSeatOrder` 模式**：按东一局初始座次 `0 > 1 > 2 > 3`（东 > 南 > 西 > 北）严格打破所有同分，四名玩家严格获得唯一顺位 $r_i \in \{0, 1, 2, 3\}$，其顺位部分效用为 $u_i^{\text{rank}} = w_{r_i}$。
- **`SplitRankWeights` 模式 (`M-League`)**：若名次区间 $[a, b]$ 内的 $(b - a + 1)$ 名玩家终局点数完全相等，则他们共同平分这些名次对应的顺位权重之和：
  $$
  u_i^{\text{rank}} = \frac{1}{b - a + 1} \sum_{r=a}^{b} w_r
  $$
  例如在 `M-League` $w = (2.5, 0.5, -0.5, -2.5)$ 下，若两人并列第一名，每人获得 $(2.5 + 0.5)/2 = +1.5$ 的顺位效用。

### 2.3 可选零和素点加成接口 (`point_bonus_per_10k`)
`RulesetConfig` 同时保留了可选的线性素点奖励字段 $\kappa = \text{point\_bonus\_per\_10k}$。为保证所有预设赛制下的终局回报与四顺位价值头 $v_{\text{dp}}[4]$ 严格满足无残差恒等式 $u_i \equiv \langle w, v_{\text{dp}, i}^{\text{term}}\rangle$，内置预设默认令 $\kappa = 0.0$；当用户在自定义实验中显式开启 $\kappa > 0$ 时，设调整后四家点数均值为 $\bar{S} = \frac{1}{4}\sum_{j=0}^3 S_j$，每位玩家的总终局效用为：

$$
u_i = u_i^{\text{rank}} + \kappa \cdot \frac{S_i - \bar{S}}{10000}
$$

由于 $\sum_{i=0}^3 (S_i - \bar{S}) = 0$ 且 $\sum_{i=0}^3 u_i^{\text{rank}} = 0$，合成后的总奖励向量 $\sum_{i=0}^3 u_i \equiv 0$ **在任意规则集下均保持严格的四人零和博弈性质**，从而可以直接无缝喂入零和中心化的 `ValueHead` 与 `R-NaD` 训练器！

---

## 3. 特征层与网络层如何完整感知规则差异？

为了让**同一套神经网络权重**在不同规则集下做出截然不同且数学最优的决策，`Janri` 构建了“输入显式编码 + 主干条件调制”的双重感知通路：

1. **`PublicObs` 全局特征显式编码（`global[35..50]`）**：
   - `global[35..39]`：相对当前规则完场必要点数 `return_score`（默认四大预设均为 `30,000`，同时向自定义规则集开放参数化）的完场缺口；
   - `global[43..46]` (`self_wins_tie[3]`)：本家与下家、对家、上家同分时的胜出关系（起家优先规则下按初始座次取 `1.0` 或 `0.0`；`M-League` 平分规则下恒取 **`0.5`**）；
   - `global[46]` (`is_split_tie_rule`)：是否为同分平分规则（`1.0` 或 `0.0`）；
   - `global[47..50]`：是否处于当前 `base_rounds` 定义的 All-Last、西入延长局，以及当前亲家是否满足 `agariyame` 和了止终局条件（在 `M-League` 下 `global[49]` 恒为 `0.0`，模型据此知道亲家即使超 `30,000` 点连庄也不会提前结束比赛，必须继续争夺更高打点或主动过庄）。
2. **`Janri v2` 主干与池化层的 `AdaRMSNorm(x, c)` 实时调制**：
   - 将规则效用偏移向量 $\Delta w = w - (2, 1, 0, -3)$ 及其 $L_1$ 范数 $\|\Delta w\|_1$ 构成的 5 维条件向量 $c_{\text{rule}}$ 注入 12 层主干、`final_norm` 与 `pool.out_norm` 的乘法自适应归一化层，直接重塑隐层特征激活增益。
