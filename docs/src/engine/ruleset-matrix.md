# 多平台规则矩阵 (`Tenhou` / `Mahjong Soul` / `riichi.dev` / `M-League`)

不同竞技平台与联赛在终局顺位权重、多人荣和裁决、途中流局、击飞、西入、同分破平（Tie-Break）以及切上满贯/役满细则上存在明显差异。`janri-core::ruleset::RulesetConfig` 将这些差异参数化为结构体字段，并与观测编码器及 `Janri v2` 的 `AdaRMSNorm(x, Δw)` 条件归一化层联动。

---

## 1. 四类主流平台规则集对照表

| 规则维度 / 字段 | `tenhou_hanchan()` (`00a9` 凤凰半庄) | `mahjong_soul_hanchan()` (雀魂段位半庄) | `riichi_dev_openskill()` (`riichi.dev` 排位) | `m_league()` (`M-League` 联赛) |
| :--- | :---: | :---: | :---: | :---: |
| **配给原点 (`start_score`)** | `25,000` | `25,000` | `25,000` | `25,000` |
| **完场必要点数 (`return_score`)** | `30,000` | `30,000` | `30,000` | `30,000` |
| **基准局数 (`base_rounds`)** | `8`（东南战；另有 `tenhou_tonpu` 为 `4`） | `8`（东南战） | `8`（东南战） | `8`（东南战） |
| **西入延长 (`west_extension`)** | `true`（全员 `< 30k`） | `true`（全员 `< 30k`） | `true`（全员 `< 30k`） | **`false`**（南 4 必完赛） |
| **击飞结束 (`bust_ends_game`)** | `true`（`< 0` 点即终局） | `true`（`< 0` 点即终局） | `true` | **`false`**（负分继续对局） |
| **亲家和了止/听牌止 (`agariyame` / `tenpaiyame`)** | `true` / `true` | `true` / `true` | `true` / `true` | **`false` / `false`** |
| **途中流局 (`abortive_draws`)** | `true`（九种/四风/四杠/四立直） | `true` | `true` | **`false`**（无途中流局） |
| **流局满贯 (`nagashi_mangan`)** | `true` | `true` | `true` | **`false`** |
| **多人荣和策略 (`multi_ron`)** | 双响有效，三家和流局 | **允许三家和** (`AllowTripleRon`) | 双响有效，三家和流局 | **头跳** (`Atamahane`) |
| **双响本场棒归属 (`double_ron_honba_atamahane`)** | `true`（仅头跳位获本场棒） | **`false`**（各赢家均计本场棒） | `true` | `true`（单人头跳） |
| **切上满贯 (`kiriage_mangan`)** | `false`（`4番30符 = 7700/11600`） | `false` | `false` | **`true`**（`4番30符 = 8000/12000`） |
| **数え役満 (`kazoe_yakuman`, `13+ han`)** | `true` | `true` | `true` | **`false`**（三倍满封顶） |
| **单牌型双倍役满 (`single_pattern_double_yakuman`)** | `false` | **`true`**（四暗单骑/国士十三面等计 2 倍） | `false` | `false` |
| **复合役满叠加 (`composite_yakuman`)** | `true` | `true` | `true` | `false` |
| **立直暗杠严苛面子检查 (`strict_riichi_ankan_mentsu`)** | `false` | **`true`** | `false` | **`true`** |
| **终局同分破平 (`tie_break`)** | 起家优先 (`0 > 1 > 2 > 3`) | 起家优先 | 起家优先 | **同分平分马点** (`SplitRankWeights`) |
| **归一化零和顺位权重 $w$** | `(2.0, 1.0, 0.0, -3.0)` | `(1.80, 0.95, 0.15, -2.90)`<br/>*(另附大会场 `1.5, 0.5, -0.5, -1.5`)* | `(1.5, 0.5, -0.5, -1.5)` | `(2.5, 0.5, -0.5, -2.5)` |

---

## 2. 终局顺位与同分效用结算 (`settle_final_game`)

当半庄达到终局条件时，`RulesetConfig::settle_final_game(raw_scores, leftover_kyotaku)` 计算四名玩家的零和效用向量 $u \in \mathbb{R}^4$（满足 $\sum_{i=0}^3 u_i = 0$）：

1. **桌面残留供托立直棒归属**：若末局流局遗留 $K_{\text{left}} > 0$ 根 `1000` 点立直棒，在 `InitialSeatOrder` 规则下全额归属按 `(raw_score DESC, initial_seat ASC)` 排序的头名；在 `SplitRankWeights`（`M-League`）规则下若多人并列头名，则在并列头名间均分。
2. **顺位权重分配**：
   - **`InitialSeatOrder` 模式**：按起家顺序 `0 > 1 > 2 > 3` 打破同分，每位玩家获得唯一名次 $r_i \in \{0, 1, 2, 3\}$，$u_i^{\text{rank}} = w_{r_i}$；
   - **`SplitRankWeights` 模式（`M-League`）**：若名次区间 $[a, b]$ 内的 $(b - a + 1)$ 名玩家终局分数相同，则平分对应顺位权重：
     $$
     u_i^{\text{rank}} = \frac{1}{b - a + 1} \sum_{r=a}^{b} w_r
     $$
3. **可选零和素点加成（`point_bonus_per_10k`）**：预设规则默认 $\kappa = 0.0$，使终局标量效用与四顺位分布偏移向量 $v_{\text{dp}}^{\text{term}}[4]$ 严格满足 $u_i \equiv \langle w, v_{\text{dp}, i}^{\text{term}}\rangle$。若自定义实验启用 $\kappa > 0$，则叠加中心化素点项：
   $$
   u_i = u_i^{\text{rank}} + \kappa \cdot \frac{S_i - \bar{S}}{10000}, \qquad \bar{S} = \frac{1}{4}\sum_{j=0}^{3} S_j
   $$

---

## 3. 观测层与网络层的规则感知通路

同一份 `Janri v2` 权重通过两条路径感知赛制差异：
1. **观测层显式输入**：
   - 在 `V2EntityObs` 的全局寄存器实体（Entity `38`）与席位实体（Entities `34..38`）中，编码当前规则的 `base_rounds`、西入/击飞/途中流局/切上满贯/头跳/同分平分开关、有符号连续分差以及基于当前赛制同分破平规则算出的 `15` 档逆转番符表；
2. **网络层 `AdaRMSNorm(x, Δw)` 调制**：
   - 将顺位权重偏移 $\Delta w = w - (2, 1, 0, -3)$ 及其 $L_1$ 范数 $\lVert\Delta w\rVert_1 = \sum_{r=0}^3 \lvert\Delta w_r\rvert$ 组成的 5 维向量输入条件编码层，对 FTT 各子层的 `AdaRMSNorm` 及输出层进行乘法增益与偏置调制。
