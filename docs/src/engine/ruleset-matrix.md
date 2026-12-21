# 多平台规则矩阵 (`Tenhou` / `Mahjong Soul` / `riichi.dev` / `M-League`)

不同竞技平台与联赛在终局顺位权重、多人荣和裁决、途中流局、击飞、西入、同分破平（Tie-Break）以及切上满贯/役满细则上存在明显差异。`janri-core::ruleset::RulesetConfig` 将这些差异参数化为结构体字段，并与观测编码器及 `Janri v2` 的 `AdaRMSNorm(x, Δw)` 条件归一化层联动。

---

## 1. 四人麻将与三人麻将规则集对照表

### 1.1 四人麻将主流平台规则 (`num_players = 4`, `136` 张牌)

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

### 1.2 三人麻将平台规则 (`num_players = 3`, `108` 张牌，去除 `2m..8m`)

三人麻将使用 `108` 张牌（万子仅保留 `1m` 与 `9m`，王牌固定保留 `14` 张，最多支持 `4` 次拔北 + `4` 次开杠共 `8` 次岭上摸牌），禁用吃牌（`Chi`），`1m` 宝牌指示牌跳转指向 `9m`，`4z`（北风）可作为拔北宝牌（`V2Action::KITA`，`3z` 西风指示牌翻出 `4z` 时拔北张数同步叠加表/里宝牌；立直后仅允许拔当巡新摸到的 `4z`，暗手原有的 `4z` 锁定不可拔；抢北按无枪杠一番的普通荣和判定，无役不可抢北，有役放弃抢北计同巡/立直振听），并禁用三家立直与三风连打途中流局。

| 规则维度 / 字段 | `tenhou_sanma_hanchan()` (`00b9` 天凤三麻半庄) | `mahjong_soul_sanma_hanchan()` (雀魂三麻段位) | `mahjong_soul_sanma_marudori()` (雀魂三麻丸取友人场) | `sanma_openskill()` (对称三麻基准) |
| :--- | :---: | :---: | :---: | :---: |
| **配给原点 / 返点** | `35,000` / `40,000` | `35,000` / `40,000` | `35,000` / `40,000` | `35,000` / `40,000` |
| **基准局数 (`base_rounds`)** | `6`（东 1~3 + 南 1~3；另有 `tenhou_sanma_tonpu` 为 `3`） | `6`（东南战） | `6`（东南战） | `6`（东南战） |
| **自摸损 (`tsumo_loss`)** | **`true`**（少一家子家份额，俗称“自摸损”） | **`true`**（自摸损） | **`false`**（丸取，按四麻总打点由两家分摊） | `true` |
| **本场棒 (`honba_points`)** | `200` 点/本场（自摸每家 `+100`） | `200` 点/本场 | **`1,000` 点/本场**（自摸每家 `+500`） | `200` 点/本场 |
| **流局不听总罚符 (`noten_bappu_total`)** | `2,000` 点（1 听 `+2000/-1000`，2 听 `+1000/-2000`） | `2,000` 点 | `2,000` 点 | `2,000` 点 |
| **红五配置 (`aka_fives`)** | `[false, true, true]`（`0` 赤 `5m`，各 `1` 张赤 `5p`/`5s`） | `[false, true, true]` | `[false, true, true]` | `[false, true, true]` |
| **多人荣和与双响本场棒** | 双响有效 / 头跳位获本场棒 | 双响有效 / **各赢家均计本场棒** | 双响有效 / 各赢家均计本场棒 | 双响有效 / 头跳位获本场棒 |
| **单牌型双倍役满 / 立直暗杠严苛检查** | `false` / `false` | **`true` / `true`** | `true` / `true` | `false` / `false` |
| **零和三顺位权重 $w$ (`w[3] = 0`)** | `(1.80, 0.45, -2.25, 0.0)` | `(1.65, 0.45, -2.10, 0.0)` | `(1.65, 0.45, -2.10, 0.0)` | `(1.50, 0.0, -1.50, 0.0)` |

---

## 2. 终局顺位与同分效用结算 (`settle_final_game`)

当半庄达到终局条件时，`RulesetConfig::settle_final_game(raw_scores, leftover_kyotaku)` 计算 $P \in \{4, 3\}$ 名有效玩家的零和效用向量 $u$（满足 $\sum_{i=0}^{P-1} u_i = 0$，三麻下第 4 虚拟席位恒为 $u_3 = 0$）：

1. **桌面残留供托立直棒归属**：若末局流局遗留 $K_{\text{left}} > 0$ 根 `1000` 点立直棒，在 `InitialSeatOrder` 规则下全额归属按 `(raw_score DESC, initial_seat ASC)` 排序的头名；在 `SplitRankWeights`（`M-League`）规则下若多人并列头名，则在并列头名间均分。
2. **顺位权重分配**：
   - **`InitialSeatOrder` 模式**：按起家顺序 `0 > 1 > 2 > 3` 打破同分，每位玩家获得唯一名次 $r_i \in \{0, 1, 2, 3\}$，$u_i^{\text{rank}} = w_{r_i}$；
   - **`SplitRankWeights` 模式（`M-League`）**：若名次区间 $[a, b]$ 内的 $(b - a + 1)$ 名玩家终局分数相同，则平分对应顺位权重：
     $$
     u_i^{\text{rank}} = \frac{1}{b - a + 1} \sum_{r=a}^{b} w_r
     $$
3. **可选零和素点加成（`point_bonus_per_10k`）**：预设规则默认 $\kappa = 0.0$，使终局标量效用与四顺位分布偏移向量 $v_{\text{dp}}^{\text{term}}[4]$ 严格满足 $u_i \equiv \langle w, v_{\text{dp}, i}^{\text{term}}\rangle$。若自定义实验启用 $\kappa > 0$，则叠加中心化素点项：
   $$
   u_i = u_i^{\text{rank}} + \kappa \cdot \frac{S_i - \bar{S}}{10000}, \qquad \bar{S} = \frac{1}{P}\sum_{j=0}^{P-1} S_j
   $$

---

## 3. 观测层与网络层的规则感知通路

同一份 `Janri v2` 权重通过两条路径感知赛制差异：
1. **观测层显式输入**：
   - 在 `V2EntityObs` 的全局寄存器实体（Entity `38`）与席位实体（Entities `34..38`）中，编码当前规则的 `base_rounds`、西入/击飞/途中流局/切上满贯/头跳/同分平分开关、有符号连续分差以及基于当前赛制同分破平规则算出的 `15` 档逆转番符表；
2. **网络层 `AdaRMSNorm(x, Δw)` 调制**：
   - 将顺位权重偏移 $\Delta w = w - (2, 1, 0, -3)$ 及其 $L_1$ 范数 $\lVert\Delta w\rVert_1 = \sum_{r=0}^3 \lvert\Delta w_r\rvert$ 组成的 5 维向量输入条件编码层，对 FTT 各子层的 `AdaRMSNorm` 及输出层进行乘法增益与偏置调制。
