# 特征工程规范：`PublicObs` 与防剧透 `OracleHandsView`

`crates/janri-obs` 负责将麻将桌面状态 `KyokuState` 零堆分配地映射为定长浮点张量。整套特征体系围绕两大数学与软件工程原则构建：
1. **严格花色置换对称性（Exact $S_3$ Suit-Permutation Symmetry）**：对万（Man）、筒（Pin）、索（Sou）施加任意置换 $\sigma \in S_3$ 时，空间特征张量严格沿牌维按 $\sigma$ 共变置换，而全局标量向量保持 100% 逐位不变；
2. **编译期防牌山剧透（Compile-Time Anti-Spoiler Invariance）**：训练期双头 Critic 所用的上帝视角特征由受限类型 `OracleHandsView<'a>` 编码，在 Rust 类型系统层面物理阻断了任何指向未摸牌山 `Wall`、岭上牌或里宝牌的访问路径。

---

## 1. 公开观测张量 `PublicObs` (`[96, 34]` + `[64]`)

`PublicObs` 是推理期唯一被神经网络与盲后验搜索读取的输入，包含一个行主序二维空间张量 `spatial: [f32; 96 * 34]`（共 `3,264` 个浮点数，`spatial[ch * 34 + tile]`）与一个全局场况向量 `global: [f32; 64]`。所有相对玩家顺序均以当前决策者 `hero_seat` 为基准按逆时针编码：$r = 0$（本家 Self）、$r = 1$（下家 Shimocha）、$r = 2$（对家 Toimen）、$r = 3$（上家 Kamicha）。

### 1.1 空间特征通道详表 (`Spatial [96, 34]`)

34 个牌列索引严格对应：`0..9` 万子 (`1m..9m`)、`9..18` 筒子 (`1p..9p`)、`18..27` 索子 (`1s..9s`)、`27..34` 字牌 (`E, S, W, N, P, F, C`)。

| 通道分组 | 通道区间 | 通道数 | 逐通道精确物理定义与取值范围 |
| :--- | :---: | :---: | :--- |
| **Group 1：本家暗手与战术几何** | **`0..4`** | 4 | 本家暗手牌张数温度计编码（Thermometer Encoding）：当 `counts[t] >= 1, 2, 3, 4` 时对应通道置 `1.0` |
| | **`4`** | 1 | 本家暗手赤宝牌指示：持有 `5mr / 5pr / 5sr` 时分别在牌列 `4 / 13 / 22` 置 `1.0` |
| | **`5`** | 1 | 当前合法切牌掩码（普通切牌或赤五切牌对应牌种置 `1.0`；在 `KanSelect` 微状态下全置 `0.0`） |
| | **`6`** | 1 | **精确有效进张位掩码 (`ukeire_mask`)**：`3m+1` 张手牌下使向听下降的进张牌种；`3m+2` 张手牌下为打出任一最优向听切牌后的进张并集（由 `janri-shanten` `~216 ns` 实时算出） |
| | **`7`** | 1 | **精确听牌待牌掩码 (`waits_mask`)**：`0` 向听（或 `14` 张牌切出可听牌张后）的和牌待牌并集 |
| **Group 2：四家副露与杠态** (`r = 0..4`, 基址 `8 + 7r`) | **`+0..+4`** | 4×4 | 玩家 `r` 所有已亮明副露（吃/碰/明杠/暗杠）中各牌种累计张数温度计 `>= 1..4` |
| | **`+4`** | 4×1 | 玩家 `r` 副露中的赤五标记（含赤副露在对应 `4 / 13 / 22` 列置 `1.0`） |
| | **`+5`** | 4×1 | 玩家 `r` 的**暗杠 (`Ankan`)** 牌种标记 |
| | **`+6`** | 4×1 | 玩家 `r` 的**明杠 (`Daiminkan` / `Kakan`)** 牌种标记 |
| **Group 3：四家牌河与时间动力学** (`r = 0..4`, 基址 `36 + 9r`) | **`+0..+4`** | 4×4 | 玩家 `r` 累计打入牌河的张数温度计 `>= 1..4`（含曾打出后被他家鸣走的牌，保障舍牌振听完备可观测） |
| | **`+4`** | 4×1 | **手切 (`Tedashi`)** 历史标记：该牌曾被玩家 `r` 非摸切（`!tsumogiri`）打出 |
| | **`+5`** | 4×1 | **最新副露后手切标记**：在玩家 `r` 完成最后一次鸣牌之后发生的手切（`d.meld_count_at_discard == cur_meld_cnt`），直接刻画对手换听与有效搭子拆解 |
| | **`+6`** | 4×1 | **短期时间衰减核**：$\max \exp(-\Delta t / 6.0)$，其中 $\Delta t = t_{\text{now}} - t_{\text{discard}}$ |
| | **`+7`** | 4×1 | **长期时间衰减核**：$\max \exp(-\Delta t / 18.0)$，平滑还原完整牌河先后次序 |
| | **`+8`** | 4×1 | **立直宣言与立直后舍牌**：立直宣言牌本身置 **`1.0`**，立直成立后打出的安牌置 **`0.5`** |
| **Group 4：可见枚数、防守几何与宝牌** | **`72..76`** | 4 | **全局公开可见枚数温度计 `>= 1..4`**（汇总本家暗手 + 四家副露 + 未被鸣走的牌河 + 已翻开宝牌指示牌） |
| | **`76..79`** | 3 | 对手 `r = 1, 2, 3`（下/对/上家）的 **完全现物 (`Genbutsu`)** 安全牌掩码（含其本人全部舍牌及立直/同巡跟打安牌） |
| | **`79..82`** | 3 | 对手 `r = 1, 2, 3` 的 **筋牌安全度 (`Suji`)** 连续评分（单筋 `0.5`，中张两面双筋皆现 `1.0`） |
| | **`82`** | 1 | **完全壁牌 (`No-Chance Kabe`)**：因某中张 4 枚全现而物理阻断顺子两面搭子的外侧安全度 |
| | **`83`** | 1 | **薄壁 (`One-Chance Kabe`)**：某关键联络牌已公开可见 3 枚形成的单机会壁障 |
| | **`84`** | 1 | 已翻开**宝牌指示牌**重数：$\min(1.0, 0.5 \times \text{ind\_mult}[t])$ |
| | **`85..87`** | 2 | 实际**表宝牌 (`Dora`)** 重数温度计：`ch 85` 表示 `dora_mult[t] >= 1`，`ch 86` 表示 `dora_mult[t] >= 2` |
| | **`87..90`** | 3 | 役牌标识：`ch 87` 本家自风牌、`ch 88` 当前场风牌、`ch 89` 三元牌（白 `P`、发 `F`、中 `C`） |
| **Group 5：当前决策与微状态上下文** | **`90`** | 1 | **当前焦点牌 (`Active Target Tile`)**：`Claim` 阶段为他人刚打出/加杠的待响应牌；`SelfTurn` 阶段为本家刚摸入的 `last_drawn` |
| | **`91`** | 1 | `ChiLow (38)` 合法时，高亮本家手牌中将被消耗的两张搭子牌 `[t+1, t+2]` |
| | **`92`** | 1 | `ChiMid (39)` 合法时，高亮本家手牌中将被消耗的两张嵌张搭子牌 `[t-1, t+1]` |
| | **`93`** | 1 | `ChiHigh (40)` 合法时，高亮本家手牌中将被消耗的两张搭子牌 `[t-2, t-1]` |
| | **`94`** | 1 | **`kan_candidate_mask`**：在 `Claim`（大明杠）、`SelfTurn`（暗杠/加杠）与 `KanSelect` 微状态下，高亮所有合法可杠牌种 |
| | **`95`** | 1 | **立直听牌宣言候选掩码**：当 `37: Reach` 合法或处于 `ReachDiscard` 微状态时，高亮切出后可保持 `0` 向听听牌的所有牌种 |

---

### 1.2 全局上下文向量详表 (`Global [64]`)

| 索引区间 | 维数 | 字段名称与精确归一化公式 |
| :---: | :---: | :--- |
| **`0..3`** | 3 | 场风 One-Hot（东场 `0`、南场 `1`、西入延长 `2`） |
| **`3..7`** | 4 | 局序 `kyoku_idx % 4` One-Hot（东一~东四 / 南一~南四） |
| **`7..11`** | 4 | 本家当前自风 `hero_seat_wind` One-Hot（东 `0`、南 `1`、西 `2`、北 `3`） |
| **`11..15`** | 4 | 本家东一局起家初始座次 `initial_seat` One-Hot（用于判定起家破平优先级） |
| **`15`** | 1 | 本场棒数归一化：$\min(2.0, \text{honba} / 5.0)$ |
| **`16`** | 1 | 桌面供托立直棒归一化：$\min(2.0, \text{kyotaku} / 4.0)$ |
| **`17`** | 1 | 牌山剩余可摸张数比例：$\text{live\_remaining} / 70.0$ |
| **`18..22`** | 4 | 终盘海底警戒阶跃指示：`live_remaining <= 16`, `<= 8`, `<= 4`, `== 0` |
| **`22..26`** | 4 | 四家相对原点归一化分数：$(\text{score}_r - 25000) / 25000$（$r = 0..4$） |
| **`26..35`** | 9 | **多尺度双曲正切分差矩阵 (`3 Opponents × 3 Scales`)**：对 $r \in \{1, 2, 3\}$，设 $\Delta_r = S_{\text{hero}} - S_r$，依次编码 $\tanh(\Delta_r / 2000)$（直击/流局听牌罚符敏感区）、$\tanh(\Delta_r / 8000)$（满贯逆转区）、$\tanh(\Delta_r / 20000)$（倍满/大势区） |
| **`35..39`** | 4 | 四家相对目标规则完场必要点数（`return_score`：天凤/雀魂/`riichi.dev`/M-League 均为 `30k`，雀魂无头名赏马点精算另以 `start_score = 25k` 为原点）缺口：$\text{clamp}\bigl((S_r - S_{\text{ret}}) / 15000, -2.0, 2.0\bigr)$ |
| **`39..43`** | 4 | 本家当前实时桌面顺位分布（起家优先规则下为第 1~4 名 One-Hot；`M-League` 同分平分规则下为并列顺位均匀概率分布） |
| **`43..46`** | 3 | **同分占优向量 `self_wins_tie[3]`**：与对手 $r \in \{1, 2, 3\}$ 同分时本家是否占优（起家优先规则下若 `hero_seat < opp_seat` 为 `1.0` 否则 `0.0`；`M-League` 同分平分规则下恒为 **`0.5`**） |
| **`46`** | 1 | **`is_split_tie_rule`**：当前规则是否采用同分平分顺位马点（`M-League` 为 `1.0`，其余为 `0.0`） |
| **`47..50`** | 3 | 终局赛制标志：`47` 是否处于 All-Last 或延长局；`48` 是否处于西入延长局；`49` 当前亲家是否已满足 `agariyame` 和了止终局条件 |
| **`50..54`** | 4 | 四家立直状态标志（已宣言或已成立立直置 `1.0`） |
| **`54..58`** | 4 | 四家明副露组数归一化：$\text{open\_meld\_count}_r / 4.0$ |
| **`58`** | 1 | 本家当前向听数缩放：$\text{clamp}(\text{shanten} + 1, 0, 7) / 7.0$（和牌形 `-1 -> 0.0`，听牌 `0 -> 1/7`） |
| **`59..62`** | 3 | 本家三重振听状态：`59` 舍牌振听、`60` 同巡临时振听、`61` 立直永久振听 |
| **`62..64`** | 2 | **二步微状态路由标志**：`62` 为 **`at_kan_select`**（激活独立杠选头），`63` 为 **`at_reach_declare`**（立直宣言切牌微步） |

### 1.3 `Janri v2` 零损失扩展特征流（`v2_spatial`、`v2_global`、`EventHistory` 与无手牌 `table_obs`）

为了在不破坏 `Janri v1` 原始 `[96, 34] + [64]` 输入茎权重的前提下补足高段位实战中极细粒度的因果信息，`PublicObs` 同时内联编码了仅供 `Janri v2` 零初始化侧支读取的四组严格 $S_3$ 花色置换等变特征：

1. **`v2_spatial: [24, 34]` 与 `v2_global: [32]`（接入零初始化 `V2ExtraStem`）**：
   - **空间精细通道 (`[24, 34]`)**：包括 `Claim` 待鸣赤五位（`ch 0`）、本家刚摸入赤五位（`ch 1`）、已翻开赤五宝牌指示牌位（`ch 2`）、四家未被鸣走的赤宝牌河位（`ch 3..7`）、各门花色未知赤五是否仍在暗处可摸（`ch 7`，牌列 `4 / 13 / 22`）、四家 `ChiLow / ChiMid / ChiHigh` 副露实际**被鸣入那张牌 (`called_tile`)** 的精确位置（`ch 8..20`，精确区分食延、两面与嵌张鸣入方向）以及按相对供牌家（本/下/对/上家）分组的全部明副露（吃/碰/大明杠）被鸣入牌位（`ch 20..24`）；
   - **全局精细标量 (`[32]`)**：包括当前 `Claim` 待响应牌是否为赤五（`pending_claim_is_aka`）、抢杠响应细分窗口（任意抢杠 / 加杠抢杠 / 国士暗杠抢杠）或岭上自摸巡（`is_rinshan_turn`）、第一巡无鸣牌天和/地和/双立直/九种九牌有效窗口、四家实时**一发 (`is_ippatsu[4]`)** 与**双立直 (`is_double_riichi[4]`)** 激活标志、未知赤五总数比例（`unseen_aka / 3`）、全局已开杠总数比例（`total_kans / 4`）、四维**包牌责任标志 (`Pao liability`, `16..20`)**，以及 **12 维同半庄跨小局对手公开风格统计**（`20..32`：对 3 家对手分别统计已进行局数与经经验贝叶斯 Laplace 收缩 $\frac{n}{n + 4}$ 后的副露率偏移、立直率偏移与净和铳差，在 `GameState`、线上 `bot` / `riichi-dev` 会话与 `review` 中 100% 同构维护）。
2. **`events: [u32; 128]` 与 `event_len: u8`（公开原子事件流 `MAX_PUBLIC_EVENTS = 128`）**：
   - 每小局维护最多 `128` 步（足以完整覆盖多副露与海底牌局，无截断溢出）的 4 字节紧凑打包 `PublicAtomicEvent`（记录相对行动者 `0..3`、`14` 类公开动作 `DoraReveal / Tedashi / Tsumogiri / RiichiTedashi / RiichiTsumogiri / ChiLow / ChiMid / ChiHigh / PonFromShimo / PonFromToimen / PonFromKami / Daiminkan / Kakan / Ankan`、目标牌 `0..33`、赤宝标志与巡目分桶）；
   - 通过三花色共享序数角色 `tile_role_index (0..16)` 与 **17 桶有向同花色数字差偏置 $\Delta r = r_a - r_b \in [-8, +8]$** 喂入 `EventHistory` 注意力层，在严格满足 $S_3$ 花色置换等变性的同时精确区分 `1->2` 边张拆解与 `2->1` 里筋迷彩！
3. **`table_obs: [48]`（严格无手牌、无牌山、无宝牌的局首记分牌场况向量）**：
   - 仅由 `(RulesetConfig, round_wind, kyoku_idx, honba, start_kyotaku, start_scores, hero_seat)` 编码每小局开局锁定的场风/局序/起家同分占优、多尺度 `tanh` 分差与 All-Last / 西入返点缺口（严格屏蔽局中立直 `-1000` 点供托造成的顺位阶跃伪相关），专供 `TableValueHead` ($V_{\text{table}}$) 在跨小局洗牌边界执行四家双零和中心化势函数评估。

---

## 2. 编译期防剧透上帝视角特征 `HandsOnlyOracleObs` (`[24, 34]` + `[24]`)

### 2.1 为什么“全知牌山 Critic”在麻将 RL 中是有害的？
在非完美信息博弈的非对称 Actor-Critic 训练中，若向中心化 Critic 直接输入包含**未来未摸牌山 `Wall`、岭上牌 `rinshan` 与里宝牌 `uradora`** 的完整环境状态，会引入显著的**伪因果泄露（Spoiler Leakage）与模 4 鸣牌相位噪声（Mod-4 Call-Shift Noise）**：
- 假设牌山第 12 张是一张绝张役满牌，全知 Critic 会在第 1 巡就提前判定某家大概率获胜；
- 然而一旦中间任何一家发生一次吃或碰，后续所有玩家的摸牌顺序发生模 4 错位，全知 Critic 的价值估计会在一瞬间发生数万点的剧烈跳变，给优势函数 $A_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ 注入极高方差且不可被公开观测策略学习的伪梯度。

### 2.2 `OracleHandsView<'a>` 的 Rust 类型级隔离保证
`janri-obs::oracle_obs` 定义了只读受限视图结构体：

```rust
#[derive(Clone, Copy, Debug)]
pub struct OpponentHandRef<'a> {
    pub hand: &'a HandCounts,
    pub num_melds: usize,
    pub furiten: FuritenState,
}

#[derive(Clone, Copy, Debug)]
pub struct OracleHandsView<'a> {
    pub hero_held_mask: u64,
    pub opponents: [OpponentHandRef<'a>; 3], // [Shimocha, Toimen, Kamicha]
}
```

可以看到，`OracleHandsView<'a>` **在内存布局上物理持有的信息严格仅限于三名对手当前的 13 张暗手计数、副露数与振听标志**，完全不持有 `&Wall` 或 `&KyokuState`。单元测试 `test_oracle_wall_non_spoiler_invariance_and_kan_select_flag` 明确验证：两局拥有相同四家当前手牌/牌河但未来牌山随机种子完全不同的对局，其 `HandsOnlyOracleObs` **100% 逐比特恒等**。

### 2.3 `HandsOnlyOracleObs` 通道规范
对三家对手 `opp_idx = 0, 1, 2`（下家、对家、上家）：
- **空间张量 `Spatial [24, 34]`**（每位对手 8 个通道，基址 `8 * opp_idx`）：
  - `+0..+4`：该对手当前暗手张数温度计 `>= 1..4`；
  - `+4`：该对手暗手隐藏赤宝牌（`5mr / 5pr / 5sr`）；
  - `+5`：该对手真实有效进张位掩码 `ukeire_mask`；
  - `+6`：该对手真实 `0` 向听待牌掩码 `waits_mask`；
  - `+7`：**直接放铳威胁通道**：当该对手处于 `0` 向听、**无任何振听**（`!is_any_furiten`）且本家手牌中正持有该待牌（`hero_held_mask` 命中）时置 `1.0`。
- **全局向量 `Global [24]`**（每位对手 8 维，基址 `8 * opp_idx`）：
  - `+0..+5`：该对手真实向听数分桶 One-Hot（`0, 1, 2, 3, >=4`）；
  - `+5..+8`：该对手真实的舍牌振听、同巡振听、立直振听标志。

---

## 3. 花色置换等变性数学契约 ($S_3$ Equivariance Contract)

令 $\Pi_\sigma$ 为任意三花色置换 $\sigma \in S_3$（例如互换万子 `0..9` 与筒子 `9..18`，保持索子 `18..27` 与字牌 `27..34` 不变）作用在 34 种牌上的置换算子。`janri-obs::symmetry` 通过单元测试严格锁定如下交换图恒等式：

$$
\text{PublicObs}_{\text{spatial}}(\Pi_\sigma(s)) \equiv \Pi_\sigma\bigl(\text{PublicObs}_{\text{spatial}}(s)\bigr), \qquad \text{PublicObs}_{\text{global}}(\Pi_\sigma(s)) \equiv \text{PublicObs}_{\text{global}}(s)
$$

$$
\text{OracleObs}_{\text{spatial}}(\Pi_\sigma(s)) \equiv \Pi_\sigma\bigl(\text{OracleObs}_{\text{spatial}}(s)\bigr), \qquad \text{OracleObs}_{\text{global}}(\Pi_\sigma(s)) \equiv \text{OracleObs}_{\text{global}}(s)
$$

这一底层特征等变性为 `Janri v1` 与 `Janri v2` 神经网络主干实现端到端动作置换等变奠定了坚实的代数基础。
