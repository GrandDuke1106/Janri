# `mjai` 标准协议对局 Bot 部署

`janri bot` 子命令实现了完整的日本立直麻将通用 AI 通信协议 **`mjai` (`mjsonp`, JSON Lines)**。无论是接入本地多 AI 竞技场（如 `mjai-reviewer`、各类瑞士轮/复式对局调度器），还是作为 TCP 微服务挂载到第三方客户端桥接器，`janri bot` 都能在纯 CPU（单步约 `~100 ms`）或 C++ `libtorch`（毫秒级）下稳定运行。

---

## 1. 启动模式：标准流 (`stdio`)、TCP 监听服务 (`--tcp-listen`) 与 TCP 客户端 (`--tcp`)

### 模式 A：默认标准输入输出行流 (`stdio`)
当既未指定 `--tcp-listen` 也未指定 `--tcp` 参数时，`janri bot` 默认以标准 `stdio` 行流模式运行：每行从 `stdin` 读取一个 UTF-8 JSON 事件，并在同一行向 `stdout` 输出一个 JSON 响应并立刻 `flush`（所有运行日志均严格输出至 `stderr`，绝不污染 `stdout` 协议流）：

```bash
janri bot \
  --weights models/janri_v2_soup.safetensors \
  --ruleset tenhou-hanchan \
  --seat 0
```

> **提示**：当上层调度器在 `{"type":"start_game","id":2,...}` 事件中动态下发玩家座位号 `id`（`0..=3`）时，`janri bot` 会自动以 `start_game.id` 覆盖 `--seat` 初始值。

### 模式 B：TCP 常驻监听服务 (`--tcp-listen`)
支持通过 `--tcp-listen` 作为常驻进程监听本地或内网端口，避免每次半庄重启进程带来的向听表构建（`~55 ms`）与 `.safetensors` 映射开销：

```bash
# 监听 127.0.0.1:23500，按连接维护独立对局状态机 KyokuState
janri bot \
  --weights models/janri_v2_soup.safetensors \
  --ruleset m-league \
  --search-worlds 48 \
  --tcp-listen 127.0.0.1:23500
```

### 模式 C：主动连接外部 `mjsonp` 对局服务器 (`--tcp` / `--connect`)
当外部竞技场作为服务端开放 `mjai` TCP 房间端口时，可通过 `--tcp <HOST:PORT>`（别名 `--connect`，配合 `--name` 与 `--room` 握手参数）主动发起连接：

```bash
janri bot \
  --weights models/janri_v2_soup.safetensors \
  --ruleset tenhou-hanchan \
  --name Janri \
  --room default \
  --tcp 127.0.0.1:11600
```

---

## 2. 多规则切换与单权重 `AdaRMSNorm` 动态条件化

使用 `Janri v2` 权重时，无需为不同平台更换模型文件。通过 `--ruleset` 参数指定目标规则集，`janri-core` 与 `janri-nn` 会同步切换 **状态机细则** 与 **神经网络顺位效用条件向量 $\Delta w = w - (2, 1, 0, -3)$**：

| `--ruleset` 参数值 | 对应引擎配置 (`RulesetConfig`) | 顺位效用权重 $w$ | 注入 `AdaRMSNorm` 的偏移量 $\Delta w$ | 核心规则特征 |
| :--- | :--- | :--- | :--- | :--- |
| `tenhou-hanchan` | `RulesetConfig::tenhou_hanchan()` | $(2.0, 1.0, 0.0, -3.0)$ | $(0.0, 0.0, 0.0, 0.0)$ | 25k/30k，重四位惩罚，双响三家和流局，有西入/击飞/和了止 |
| `tenhou-tonpu` | `RulesetConfig::tenhou_tonpu()` | $(2.0, 1.0, 0.0, -3.0)$ | $(0.0, 0.0, 0.0, 0.0)$ | 4 局东风战 (`base_rounds = 4`)，快节奏防守与速攻平衡 |
| `mahjong-soul` | `RulesetConfig::mahjong_soul_hanchan()` | $(1.80, 0.95, 0.15, -2.90)$ | $(-0.20, -0.05, +0.15, +0.10)$ | 25k/25k，玉/王座段位战强避四（3位仅 `-5pt`、4位重罚），允许三家和，单型双倍役满，严苛立直暗杠 |
| `mahjong-soul-tournament` | `RulesetConfig::mahjong_soul_tournament()` | $(1.5, 0.5, -0.5, -1.5)$ | $(-0.5, -0.5, -0.5, +1.5)$ | 雀魂桌面细则 + 大会/友人场对称马点 `+15/+5/-5/-15` |
| `riichi-dev-openskill` | `RulesetConfig::riichi_dev_openskill()` | $(1.5, 0.5, -0.5, -1.5)$ | $(-0.5, -0.5, -0.5, +1.5)$ | 天凤半庄桌面细则 + OpenSkill 线性对称顺位效用 |
| `m-league` | `RulesetConfig::m_league()` | $(2.5, 0.5, -0.5, -2.5)$ | $(+0.5, -0.5, -0.5, +0.5)$ | 25k/30k，头跳 (`Atamahane`)，切上满贯，无途中流局/无西入/无击飞，同分平分马点 |

---

## 3. `mjai` 协议事件支持矩阵与赤宝牌编码规范

`janri-core::mjai` 模块实现了完整的双向无损编解码器，支持全部 17 类标准 `mjai` 事件：

| 方向 | 事件类型 (`"type"`) | 状态机行为与响应语义 |
| :--- | :--- | :--- |
| 入站 | `hello` / `start_game` | 初始化整场半庄 `GameState`，绑定本家 `hero_seat` (`0..=3`) |
| 入站 | `start_kyoku` | 解析场风 `bakaze`、局数 `kyoku`、本场 `honba`、供托 `kyotaku`、亲家 `oya`、宝牌指示牌 `dora_marker` 及四家初始 13 张配牌 `tehais`（对手暗牌通常为 `["?","?",...]`） |
| 入站 | `tsumo` | 若 `actor == hero_seat`，将摸入牌写入 `last_drawn` 并进入 `DecisionPhase::SelfTurn`，触发神经网络/搜索决策输出切牌、暗杠、加杠、立直、自摸或九种九牌 |
| 入站 | `dahai` | 更新舍牌河、`tsumogiri` 手摸切标志、立直振听/同巡振听；若本家存在合法鸣牌或荣和，进入 `DecisionPhase::Claim` 评估吃/碰/大明杠/荣和/Pass |
| 入站 | `reach` / `reach_accepted` | 标记立直宣言与立直成立（扣除 1000 点供托，锁定一发与立直后暗杠规则校验） |
| 入站 | `chi` / `pon` / `daiminkan` | 校验并扣减副露消耗牌 `consumed`；若本家刚完成吃/碰，自动在 `KyokuState::kuikae_forbidden` 记录食替禁切位掩码并进入 `DecisionPhase::MeldDiscard { actor }` 切牌微状态 |
| 入站 | `ankan` / `kakan` | 更新杠子状态；若对手暗杠（国士无双抢暗杠）或加杠触发本家枪杠（Chankan）机会，立即评估 `43: Hora` vs `45: Pass` |
| 入站 | `dora` | 追加新翻开的杠宝牌指示牌，实时刷新 `PublicObs` 的 `ch 84..86` 宝牌重数通道 |
| 入站 | `hora` / `ryukyoku` / `end_kyoku` / `end_game` | 同步小局点数变动与终局顺位结算，返回 `{"type":"none"}` |

### 牌面字符串规范 (`MjaiTile`)
- 万子：`1m..9m`，赤五万：`5mr`
- 筒子：`1p..9p`，赤五筒：`5pr`
- 索子：`1s..9s`，赤五索：`5sr`
- 字牌：`E` (东), `S` (南), `W` (西), `N` (北), `P` (白), `F` (发), `C` (中)

---

## 4. 内部 46 维规范动作与双步微状态的协议缓冲桥接

在 `Janri` 内部，决策空间严格固定为 46 维离散动作 (`0..=45`)。部分复合决策在引擎内部拆分为两步微状态（Two-Step Micro-States），而对外的 `mjai` 协议接口通过状态缓冲器将其无缝映射为标准事件序列：

```mermaid
sequenceDiagram
    participant S as "mjai 协调器 (Server)"
    participant B as "janri bot (协议桥接层)"
    participant N as "Janri v2 (Policy + kan_select_head)"

    Note over S,N: 场景 1：自摸回合决定立直 (Two-Step Reach -> ReachDiscard)
    S->>B: {"type":"tsumo","actor":0,"pai":"4s"}
    B->>N: Step 1: PublicObs (at_reach_declare=0)
    N-->>B: 选择 Action 37 (Reach)
    B->>N: Step 2 (缓存或等下一步): PublicObs (at_reach_declare=1)
    N-->>B: 选择 Action 6 (7m) 作为立直宣言牌
    B-->>S: {"type":"reach","actor":0}
    S->>B: {"type":"reach","actor":0} (广播确认进入宣言切牌)
    B-->>S: {"type":"dahai","actor":0,"pai":"7m","tsumogiri":false}

    Note over S,N: 场景 2：同时持有两组可杠牌 (2222m 与 7777p) 决定暗杠
    S->>B: {"type":"tsumo","actor":0,"pai":"3s"}
    B->>N: Step 1: PublicObs (at_kan_select=0)
    N-->>B: 选择 Action 42 (Kan)
    B->>N: Step 2 (内部微状态展开): PublicObs (at_kan_select=1, 路由至 kan_select_head)
    N-->>B: 选择 Action 15 (7p)
    B-->>S: {"type":"ankan","actor":0,"consumed":["7p","7p","7p","7p"]}
```

这种微状态缓冲设计兼具两大工程优势：
1. **模型动作空间极简紧致**：无需把 34 种立直切牌与 34 种暗杠/加杠拼成上百维稀疏动作头，保持 `0..=45` 紧凑分类；
2. **对外 100% 协议兼容**：对于 `Kan`（`mjai` 要求单条消息直接携带 `consumed` 四张杠牌），`janri bot` 在同一轮入站 `tsumo` 响应周期内自动串联两步微状态前向推理，一次性输出完整的 `ankan` 或 `kakan` JSON 消息；对于 `Reach`（`mjai` 要求先发 `reach` 等广播后再发 `dahai`），桥接器精确遵循协议两阶段握手，并在广播回传后立即输出对应的合法宣言牌。

---

## 5. 开启选择性盲后验搜索 (`janri-search`)

在对时延预算较为充裕的对局环境（例如每步允许 `500 ms ~ 2000 ms` 的在线排位赛或高规格锦标赛）中，可通过命令行参数激活 `janri-search`：

```bash
janri bot \
  --weights models/janri_v2_soup.safetensors \
  --ruleset riichi-dev-openskill \
  --search-worlds 48 \
  --search-depth 2 \
  --search-budget-ms 350
```

- **常规低熵巡目**：当最高置信动作满足 `p_top1 >= 0.85` 快跳条件或策略熵较低且不处于 All-Last 紧迫分差边界时，直接采用 `Janri v2` 主干 + `AdvHead` 单次前向决策（`libtorch` 后端数毫秒内返回，`pure-cpu` 零外部依赖后端单核约 `~100 ms`；亦支持通过 `--deal-in-penalty` 与 `--minogashi-gate` 开启轻量级推理期放铳风险调节与 All-Last 見逃し门控）；
- **高熵胶着与终局临界巡目**：默认当未触发 `0.85` 快跳（`--search-max-top1-skip`）且策略熵 $\ge 0.85\text{ nats}$（`--search-min-entropy`）、Top-2 候选概率差 $\le 0.22$（`--search-max-gap`）、处于 All-Last `8,000` 点分差逆转区间（`--search-close-points`，设为 `0` 可关闭）、或遇到非头名是否默听放过（Minogashi，无条件优先核查）决策点时，自动在 `--search-budget-ms` 墙钟预算硬限内基于 136 张牌守恒与 `AuxHiddenHead` 采样一致隐手牌世界（支持 `--search-top-k`、`--search-gibbs-sweeps`、`--search-prior-blend`、`--search-force` 自定义微调），执行 `1~2` 巡纯 `PublicObs` 盲推演。
