# 多平台规则矩阵 (`Tenhou` / `Mahjong Soul` / `riichi.dev` / `M-League`)

不同竞技平台与联赛在顺位权重、素点系数、多人荣和、途中流局、击飞、西入、同分破平及役满细则上存在差异。`janri-core::ruleset::RulesetConfig` 将这些差异参数化，并与 `V2RewardCond` 条件输入及 `V2EntityObs` 的静态规则开关联动。

---

## 1. 四人麻将与三人麻将规则集对照表

### 1.1 四人麻将 (`num_players = 4`, `136` 张牌)

| 规则维度 / 字段 | `tenhou_hanchan()` (`00a9` 凤凰半庄) | `mahjong_soul_hanchan()` (雀魂玉/王座半庄) | `riichi_dev_openskill()` (`riichi.dev` 排位) | `m_league()` (`M-League` 联赛) |
| :--- | :---: | :---: | :---: | :---: |
| **配给原点 / 返点** | `25,000` / `30,000` | `25,000` / `30,000` | `25,000` / `30,000` | `25,000` / `30,000` |
| **基准局数 (`base_rounds`)** | `8`（`tenhou_tonpu` 为 `4`） | `8` | `8` | `8` |
| **西入延长 (`west_extension`)** | `true`（全员 `< 30k`） | `true` | `true` | **`false`**（南 4 完赛） |
| **击飞结束 (`bust_ends_game`)** | `true` | `true` | `true` | **`false`**（负分继续） |
| **箱下 / `<1000` 立直 (`allow_riichi_below_1000`)** | `false` | `false` | `false` | **`true`** |
| **亲家和了止 / 听牌止 (`agariyame` / `tenpaiyame`)** | `true` / `true` | `true` / `true` | `true` / `true` | **`false` / `false`** |
| **途中流局 (`abortive_draws`)** | `true` | `true` | `true` | **`false`** |
| **流局满贯 (`nagashi_mangan`)** | `true` | `true` | `true` | **`false`** |
| **多人荣和 (`multi_ron`)** | 双响有效，三家和流局 | **允许三家和** (`AllowTripleRon`) | 双响有效，三家和流局 | **头跳** (`Atamahane`) |
| **双响本场棒归属 (`double_ron_honba_atamahane`)** | `true`（仅头跳位） | **`false`**（各赢家均计） | `true` | `true`（单人头跳） |
| **国士抢暗杠 (`allow_kokushi_ankan_chankan`)** | `true` | `true` | `true` | **`false`** |
| **切上满贯 (`kiriage_mangan`)** | `false` | `false` | `false` | **`true`** |
| **数え役満 (`kazoe_yakuman`, `13+ han`)** | `true` | `true` | `true` | **`false`**（三倍满封顶） |
| **单牌型双倍役满 (`single_pattern_double_yakuman`)** | `false` | **`true`** | `false` | `false` |
| **复合役满叠加 (`composite_yakuman`)** | `true` | `true` | `true` | `false` |
| **立直暗杠严苛面子检查 (`strict_riichi_ankan_mentsu`)** | `false` | **`true`** | `false` | **`true`** |
| **四杠子包牌 (`suukantsu_pao`)** | `true` | **`false`** | `true` | `true` |
| **终局同分破平 (`tie_break`)** | 起家优先 (`0 > 1 > 2 > 3`) | 起家优先 | 起家优先 | **同分平分** (`SplitRankWeights`) |
| **零和顺位权重 $w$** | `(2.0, 1.0, 0.0, -3.0)` | `(1.80, 0.95, 0.15, -2.90)` | `(1.5, 0.5, -0.5, -1.5)` | `(2.25, 0.25, -0.75, -1.75)` |
| **素点系数 `point_bonus_per_10k` ($\kappa$)** | `0.0` | **`0.12`**（`1 unit = 83.33 pt`） | `0.0` | **`0.50`**（`1 unit = 20 pt`） |
| **总效用标准差 $\mathrm{rms}_{\text{total}}(w, \kappa, 4)$** | `1.8708` | `1.9037` | `1.1180` | `2.0359` |

`mahjong_soul_hanchan()` 对应雀魂玉之间雀圣 3 / 王座之间雀圣 2 的段位战配点（`+135/+65/-5/-255 pt` 去均值后与 `[+150,+80,+10,-240]` 一致，叠加 `+10 pt / 10k` 素点）；另提供 `mahjong_soul_tournament()`（`w = (1.5, 0.5, -0.5, -1.5), κ = 1.0`）。`m_league()` 对应官方 `25k/30k`（`+20 pt` Oka）+ `[+30, +10, -10, -30] pt` Uma = `[+45, +5, -15, -35] pt` 与 `+10 pt / 10k` 素点。

### 1.2 三人麻将 (`num_players = 3`, `108` 张牌，去除 `2m..8m`)

三麻去除 `2m..8m`，王牌保留 `14` 张（最多 `4` 次拔北 + `4` 次开杠共 `8` 次岭上摸牌），禁用吃牌，`1m` 宝牌指示牌指向 `9m`，`4z` 支持拔北（`V2Action::KITA`；`3z` 指示牌翻出 `4z` 时叠加宝牌；立直后仅能拔当巡新摸到的 `4z`；抢北按无枪杠一番的普通荣和判定），并禁用三家立直与三风连打。

| 规则维度 / 字段 | `tenhou_sanma_hanchan()` (`00b9`) | `mahjong_soul_sanma_hanchan()` | `mahjong_soul_sanma_marudori()` | `sanma_openskill()` |
| :--- | :---: | :---: | :---: | :---: |
| **配给原点 / 返点** | `35,000` / `40,000` | `35,000` / `40,000` | `35,000` / `40,000` | `35,000` / `40,000` |
| **基准局数 (`base_rounds`)** | `6`（`tenhou_sanma_tonpu` 为 `3`） | `6` | `6` | `6` |
| **自摸损 (`tsumo_loss`)** | **`true`** | **`true`** | **`false`**（丸取） | `true` |
| **本场棒 (`honba_points`)** | `200` | `200` | `200` | `200` |
| **流局不听总罚符 (`noten_bappu_total`)** | `2,000` | `2,000` | `2,000` | `2,000` |
| **红五配置 (`aka_fives`)** | `[false, true, true]` | `[false, true, true]` | `[false, true, true]` | `[false, true, true]` |
| **双响本场棒归属** | 头跳位 | **各赢家均计** | 各赢家均计 | 头跳位 |
| **单牌型双倍役满 / 严苛立直暗杠 / 四杠包牌** | `false` / `false` / `true` | `true` / `true` / `false` | `true` / `true` / `false` | `false` / `false` / `true` |
| **零和三顺位权重 $w$ (`w[3] = 0`)** | `(1.80, 0.45, -2.25, 0.0)` | `(1.65, 0.45, -2.10, 0.0)` | `(1.65, 0.45, -2.10, 0.0)` | `(1.50, 0.0, -1.50, 0.0)` |
| **素点附加系数 $\kappa$ (`point_bonus_per_10k`)** | `0.0` | **`0.08`** | **`0.08`** | `0.0` |

---

## 2. 终局结算 (`settle_final_game`)

终局时 `RulesetConfig::settle_final_game(raw_scores, leftover_kyotaku)` 计算 $P \in \{4, 3\}$ 名活跃玩家的零和效用 $u$（三麻 `u[3] = 0`）：

1. **残留供托立直棒**：`InitialSeatOrder` 下归属按 `(raw_score DESC, initial_seat ASC)` 排序的头名；`SplitRankWeights` 下在并列头名间均分。
2. **顺位权重**：`InitialSeatOrder` 按起家顺序破同分；`SplitRankWeights` 在同分区间 $[a, b]$ 上取权重均值 $\frac{1}{b-a+1}\sum_{r=a}^b w_r$。
3. **零和素点项**：当 `point_bonus_per_10k`（$\kappa$）非零时，叠加中心化素点项：

$$
u_i = u_i^{\text{rank}} + \kappa \cdot \frac{S_i - \bar{S}}{10\,000}, \qquad \bar{S} = \frac{1}{P}\sum_{j=0}^{P-1} S_j
$$

---

## 3. 条件归一化与 `V2RewardCond`

`Janri v2`（`v2_arch_version = 3`）通过 `V2RewardCond { rank_weights, point_bonus_per_10k }` 统一携带赛制收益参数。计入顺位与终局素点强正相关性（$\rho_P = 0.90$，四麻 $\sigma_{S,4} = 1.20$，三麻 $\sigma_{S,3} = 1.65$），定义总尺度与归一化素点占比（$\kappa_+ = \max(\kappa, 0)$）：

$$
\mathrm{rms}_{\text{total}}(w, \kappa, P) = \sqrt{\mathrm{rms}_P(w)^2 + 2\rho_P \sigma_{S,P}\,\mathrm{rms}_P(w)\,\kappa_+ + (\sigma_{S,P}\kappa_+)^2}, \qquad
\tilde{\kappa} = \frac{\sigma_{S,P}\kappa_+}{\mathrm{rms}_{\text{total}}(w, \kappa, P)}
$$

条件编码层接收 `6` 维输入向量 `cond_in = [Δw_0, Δw_1, Δw_2, Δw_3, ||Δw||_1, κ̃]`（四麻减去 `(2, 1, 0, -3)`，三麻减去 `(1.80, 0.45, -2.25, 0.0)`，使四麻天凤与三麻天凤均精确映射至全零原点 `[0, 0, 0, 0, 0, 0]`）。同时，`V2EntityObs` 全局寄存器实体 `38` 的连续通道 `cont[38][16..24]` 显式编码 8 个静态规则开关（西入、和了止、听牌止、流局满贯、途中流局、头跳、切上满贯、数え役満），让网络在东一至南四全过程中感知当前桌面规则。
