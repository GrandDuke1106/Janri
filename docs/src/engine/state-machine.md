# 状态机、46 维动作空间与双步微状态

`crates/janri-core` 是 `Janri` 的纯内存无堆碎片规则状态机。它在完全不依赖动态多态或外部脚本的前提下，统一承载了实时自博弈采样（`GameState` 驱动随机牌山 `Wall`）、在线流式协议同步（`KyokuState::new_from_stream` 驱动 `mjai` 未知牌流）以及 100,000 局真实牌谱逐步合规审计。

---

## 1. 决策阶段有限状态机 (`DecisionPhase`)

立直麻将的一个完整小局（`KyokuState`）并非简单的轮流单步马尔可夫过程：摸牌后的立直宣言与多候选开杠包含**回合内二步微决策（Intra-Turn Micro-States）**，而舍牌或加杠/暗杠后的他家响应则构成**多玩家并发优先级裁决（Multi-Claimant Priority Arbitration）**。

`janri-core` 将小局内的任意瞬间精确建模为**六种互斥决策阶段 `DecisionPhase`**（涵盖标准自摸回合、三类回合内后续微状态、统一的多人并发响应/抢杠窗口以及小局终态）：

1. **`SelfTurn { actor }`**：发牌首巡、常规摸牌（`tsumo`）或开杠摸入岭上牌（`rinshan`）后的自摸主决策阶段（可切牌 `0..=36`、宣布立直 `37`、暗杠/加杠 `42`、自摸和牌 `43` 或九种九牌流局 `44`）；
2. **`ReachDiscard { actor }`**：在 `SelfTurn` 选择 `37: Reach` 后进入的立直宣言切牌微状态（仅允许打出维持 `0` 向听的牌 `0..=36`）；
3. **`MeldDiscard { actor }`**：在 `Claim` 完成吃（`38..=40`）或碰（`41`）后进入的无摸牌副露切牌微状态（由 `KyokuState::kuikae_forbidden: u64` 维护 34-bit 食替禁切位掩码，屏蔽现物与筋食替禁手牌，仅允许打出非禁切手牌 `0..=36`）；
4. **`KanSelect { actor }`**：在 `SelfTurn` 手握 $\ge 2$ 种可暗杠/加杠候选并选择 `42: Kan` 后进入的杠牌选择微状态（置 `at_kan_select = 1.0` 路由至独立 `kan_select_head`，在 `0..=33` 中选定具体开杠牌种）；
5. **`Claim { discarder, tile, is_aka, is_kakan, is_ankan }`（统一舍牌响应与抢杠窗口）**：当 `is_kakan == false && is_ankan == false` 时为常规舍牌响应窗口（其余具备合法荣和 `43`、碰 `41`、大明杠 `42` 或下家吃 `38..=40` 资格的玩家并发提交响应或 `45: Pass`）；当 `is_kakan == true` 或 `is_ankan == true` 时为加杠枪杠或国士无双抢暗杠窗口（具备枪杠资格的玩家选择 `43: Hora` 或 `45: Pass`）；
6. **`Finished`（小局终态）**：和牌（`Hora`）或流局（`Ryukyoku`）结算完毕，等待推进下一小局或终局结算。

```mermaid
stateDiagram-v2
    [*] --> SelfTurn: "发牌结束 / 摸牌 (tsumo)"

    SelfTurn --> Finished: "Action 43 (Hora 自摸) / Action 44 (Ryukyoku 九种九牌)"
    SelfTurn --> Claim: "Action 0..=36 (普通切牌 / 赤五切牌)"
    SelfTurn --> ReachDiscard: "Action 37 (Reach 立直宣言)"
    SelfTurn --> Claim: "Action 42 (Kan 单候选直接开杠, is_kakan/is_ankan 抢杠窗口或直摸岭上)"
    SelfTurn --> KanSelect: "Action 42 (Kan 多候选进入杠选微步)"

    ReachDiscard --> Claim: "Action 0..=36 (打出维持听牌的宣言牌)"
    MeldDiscard --> Claim: "Action 0..=36 (打出非 kuikae_forbidden 食替合法牌)"
    KanSelect --> Claim: "Action 0..=33 (选定杠牌, 触发抢杠窗口或直摸岭上)"

    Claim --> Finished: "最高优先级：荣和 / 枪杠荣和 (Atamahane / 双响 / 三家和)"
    Claim --> MeldDiscard: "次优先级：碰 (41) / 下家吃 (38..=40)"
    Claim --> SelfTurn: "大明杠 (42) 或加杠/暗杠无人枪杠 -> 摸岭上牌 (Rinshan)"
    Claim --> SelfTurn: "常规舍牌全员 Pass (45) -> 下家摸牌 (无牌则转 Finished 荒牌流局)"

    Finished --> [*]
```

### `is_micro_followup()` 状态不变量
在六种 `DecisionPhase` 中，全部三类回合内后续微状态——**`ReachDiscard { actor }`**、**`MeldDiscard { actor }`** 与 **`KanSelect { actor }`**——返回 `phase.is_micro_followup() == true`：
- 它们与其前驱触发步（`Reach`、`Chi/Pon`、`Kan`）共享同一个物理巡目；
- 在强化学习训练（特别是 `Janri v2` 的 `R-NaD` 轨迹回溯）中，跨步纯胜负 GAE 在跨越 `is_micro_followup() == true` 及强制步时强制置 $\gamma_t = 1.0, \lambda_t = 1.0$ 且**跨步 `r_reg` 反向累加恒为零**（防止前一步 `Chi/Pon/Reach/Kan` 承受双重 KL 惩罚），同时在所有非强制状态（`is_kl_active = !is_forced`）上保留局部解析磁铁 $D_{\text{KL}}(\pi_\theta(\cdot \mid s) \parallel \pi_{\text{reg}}(\cdot \mid s))$，确保 `ReachDiscard`、`MeldDiscard` 与 `KanSelect` 始终稳固锚定于磁铁策略。

---

## 2. 规范 46 维动作空间 (`0..=45`) 完整契约

`janri-core::action::Action` 将所有可能的玩家操作编码为紧凑的 `u8` 索引 `0..=45`（合法性掩码为单寄存器位集 `LegalActionMask(u64)`，位操作均为 $O(1)$ 指令）：

| 动作索引 | 标识符常量 | 适用阶段 (`DecisionPhase`) | 精确语义与消费规则 |
| :---: | :--- | :--- | :--- |
| **`0..=8`** | `1m .. 9m` | `SelfTurn` / `MeldDiscard` / `ReachDiscard` / `KanSelect` | 常态为打出**非赤**万子 `1m..9m`（其中 `4` 严格指代**普通黑五万**）；在 `KanSelect` 阶段指代对万子 `1m..9m` 执行暗杠/加杠 |
| **`9..=17`** | `1p .. 9p` | `SelfTurn` / `MeldDiscard` / `ReachDiscard` / `KanSelect` | 常态为打出**非赤**筒子 `1p..9p`（其中 `13` 严格指代**普通黑五筒**）；在 `KanSelect` 阶段指代对筒子 `1p..9p` 执行暗杠/加杠 |
| **`18..=26`** | `1s .. 9s` | `SelfTurn` / `MeldDiscard` / `ReachDiscard` / `KanSelect` | 常态为打出**非赤**索子 `1s..9s`（其中 `22` 严格指代**普通黑五索**）；在 `KanSelect` 阶段指代对索子 `1s..9s` 执行暗杠/加杠 |
| **`27..=33`** | `E, S, W, N, P, F, C` | `SelfTurn` / `MeldDiscard` / `ReachDiscard` / `KanSelect` | 常态为打出字牌（东南西北白发中）；在 `KanSelect` 阶段指代对该字牌执行暗杠/加杠 |
| **`34`** | `DISCARD_AKA_5M` | `SelfTurn` / `MeldDiscard` / `ReachDiscard` | 打出**赤五万 (`5mr`)**（`KanSelect` 下恒为 `false`） |
| **`35`** | `DISCARD_AKA_5P` | `SelfTurn` / `MeldDiscard` / `ReachDiscard` | 打出**赤五筒 (`5pr`)**（`KanSelect` 下恒为 `false`） |
| **`36`** | `DISCARD_AKA_5S` | `SelfTurn` / `MeldDiscard` / `ReachDiscard` | 打出**赤五索 (`5sr`)**（`KanSelect` 下恒为 `false`） |
| **`37`** | `REACH` | `SelfTurn` | 宣布立直（需门前清、1000 点以上、牌山剩余 `>= 4` 张且存在切牌后向听数为 `0` 的选择），下一步进入 `ReachDiscard` |
| **`38`** | `CHI_LOW` | `Claim`（仅下家） | **低位吃**：被鸣之牌 `t` 作为顺子 `[t, t+1, t+2]` 中**最小（Lowest）**的一张，消耗手牌中的 `[t+1, t+2]`，下一步进入 `MeldDiscard` |
| **`39`** | `CHI_MID` | `Claim`（仅下家） | **嵌张吃**：被鸣之牌 `t` 作为顺子 `[t-1, t, t+1]` 中**中间（Middle）**的一张，消耗手牌中的 `[t-1, t+1]`，下一步进入 `MeldDiscard` |
| **`40`** | `CHI_HIGH` | `Claim`（仅下家） | **高位吃**：被鸣之牌 `t` 作为顺子 `[t-2, t-1, t]` 中**最大（Highest）**的一张，消耗手牌中的 `[t-2, t-1]`，下一步进入 `MeldDiscard` |
| **`41`** | `PON` | `Claim` | 碰牌：消耗手牌中两张同种牌组成明刻（优先保留手牌赤宝牌，协议回放时对齐 `consumed`），下一步进入 `MeldDiscard` |
| **`42`** | `KAN` | `Claim` / `SelfTurn` | 在 `Claim` 阶段为**大明杠 (`Daiminkan`)**；在 `SelfTurn` 阶段为**暗杠/加杠触发器**：当可杠候选数 $\lvert K_{\text{cand}}\rvert = 1$ 时单步直接完成开杠，当 $\lvert K_{\text{cand}}\rvert \ge 2$ 时进入 `KanSelect` 微状态 |
| **`43`** | `HORA` | `SelfTurn` / `Claim` | 和牌：`SelfTurn` 下为**自摸 (Tsumo)**，`Claim` 常态下为**荣和 (Ron)**，`Claim { is_kakan / is_ankan }` 窗口下为**枪杠 (Chankan)**（必须满足 `0` 向听、有役且在荣和/枪杠时无任何振听） |
| **`44`** | `RYUKYOKU` | `SelfTurn` | **九种九牌 (Kyushu Kyuhai)** 途中流局宣言（仅限第一巡无人鸣牌前、手牌含 `>= 9` 种不同幺九字牌且规则启用 `abortive_draws = true`） |
| **`45`** | `PASS` | `Claim` | 放弃当前鸣牌或荣和机会（若放弃了可荣和的牌，立即触发同巡振听 `temp_furiten = true`，若已立直则触发永久立直振听 `riichi_furiten = true`） |

---

## 3. 关键合法性掩码不变量 (Critical Masking Invariants)

在 100,000 局真实天凤牌谱审计中，以下四项极易在普通麻将实现中出错的边界规则均被 `janri-core` 严格锁定：

### 3.1 单赤五排他掩码规则 (Single-Aka Exclusivity Rule)
手牌数据结构 `HandCounts` 以 `counts[34]` 记录每种牌总张数（含赤五），并以 `aka: [bool; 3]` 记录是否持有 `5mr / 5pr / 5sr`。在生成切牌掩码时：
- **仅持有赤五**（例如 `counts[4] == 1 && aka[0] == true`）：此时手中没有普通黑五万，动作 `4`（切黑五万）必须严格设为 **`false`**，唯有动作 `34`（`DISCARD_AKA_5M`）为 **`true`**！
- **仅持有黑五**（`counts[4] >= 1 && aka[0] == false`）：动作 `4` 为 **`true`**，动作 `34` 严格为 **`false`**。
- **同时持有黑五与赤五**（`counts[4] >= 2 && aka[0] == true`）：动作 `4` 与动作 `34` **同时为 `true`**，允许模型自主决定保留赤宝牌还是因防守/迷彩切出赤宝牌。

### 3.2 食替禁手与死锁前置拦截 (Kuikae & Deadlock Prevention)
日本立直麻将禁止“食替”（鸣牌后同一巡立刻打出与所鸣面子构成完全等价替换的现物或筋牌，例如用 `4m, 5m` 执行 `ChiLow` 吃 `3m` 后当巡禁切 `3m` 与 `6m`；碰牌后当巡禁切第四张同种牌）。
更微妙的是**鸣牌死锁前置拦截**：
- 假设玩家已有 3 组副露，暗手仅剩 4 张牌 `4m, 5m, 6m, 6m`，此时上家打出 `3m`。
- 如果允许其执行 `ChiLow`（消耗 `4m, 5m`），玩家手中将只剩下两张 `6m`，而 `6m` 恰为本次吃牌的筋食替禁切牌，导致玩家陷入无牌可打的死锁！
- `janri-core::meld::can_chi` 与 `can_pon` 在生成 `Claim` 阶段合法动作掩码时，**预先模拟扣除副露牌并检查剩余暗手中是否至少存在 1 张非食替合法切牌**；若剩余牌全部被食替锁死，则直接将该 `Chi` / `Pon` 动作在 `Claim` 阶段屏蔽为 `false`。

### 3.3 立直后暗杠结构不变性 (Post-Riichi Ankan Invariance)
玩家宣布立直并成立后，摸入第四张同种牌能否暗杠遵循严格约束：
1. **禁止送杠 (No Okurikan)**：拟暗杠的牌种必须包含**本巡刚刚自摸的那张牌**（不能把以前留在手里的四张牌延后开杠），且不能包含原本的听牌和牌张；
2. **听牌集合严格不变 (`Tenhou` 标准)**：开杠前后手牌的 34-bit 听牌集合 `tenpai_waits_mask` 必须 100% 相同，且不破坏任何潜在役种成立性；
3. **全分解面子严格不变 (`Mahjong Soul` / `M-League` 扩展开关 `strict_riichi_ankan_mentsu = true`)**：当手牌存在多种拆解（例如 `111234m` 既可看作刻子+顺子，也可参与三杯口/一气通贯等备选顺子拆解）时，只要该四张牌在**任意一种**有效听牌面子/七对子分解中充当了顺子或雀头的一部分，即禁止立直暗杠。

### 3.4 四杠散了、第五杠禁令与枪杠优先级
- 全场累计开杠数已达 4 次时：若 4 个杠由 **2 名及以上不同玩家**开出，则在第四次开杠翻宝/弃牌落地且**无人荣和（枪杠或舍牌荣和）**的瞬间判定 `Suukaikan`（四杠散了）途中流局（M-League 规则无途中流局时则禁止全场开出第 5 杠）；若 4 个杠由同一名玩家独自包办（四杠子预备态），则游戏继续，但全场任何玩家（包括该玩家本人）均被禁止开出第 5 杠（`legal_actions` 屏蔽 `42: Kan`）。
- 暗杠正常情况下不可被枪杠，**唯一例外为国士无双听牌抢暗杠**（由 `allow_kokushi_ankan_chankan` 控制，在天凤、雀魂与 M-League 中均默认开启）。

---

## 4. 三重振听状态机 (`FuritenState`)

`janri-core::furiten::FuritenState` 实时维护每位玩家的三种振听标志（并在 `PublicObs` 的 `global[59..62]` 与 `HandsOnlyOracleObs` 中完整暴露）：

1. **舍牌振听 (`Sutehai` Furiten, `discarded_mask: u64`)**：以 34-bit 位集 `discarded_mask` 累积记录本家曾打出的全部牌种（**包括打出后被他家吃、碰、大明杠鸣走的牌**）。只要玩家当前的 34-bit 听牌掩码 `waits_mask`（含无役听牌张！）与之存在非空交集 `(waits_mask & discarded_mask) != 0`，即处于舍牌振听，禁止荣和（允许有役自摸）。
2. **同巡振听 (`temp_furiten: bool`)**：未立直状态下，他家打出本家听牌范围内的牌（无论是否有役可和）而本家选择 `Pass` 未荣和，立刻置 `temp_furiten = true`；直至本家下一次摸牌或完成吃碰切牌（`MeldDiscard`）时自动清零。
3. **立直永久振听 (`riichi_furiten: bool`)**：立直宣言成立后（含宣言牌本身被放过或立直后见逃任意一张本家听牌张，即便该张无役如后附片听），永久置 `riichi_furiten = true` 直至本小局结束。
