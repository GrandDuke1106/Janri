# `mjai` 标准协议对局 Bot 部署

`janri bot` 实现了日本立直麻将 AI 通用行流协议 **`mjai` (`mjsonp`, JSON Lines)**，支持加载 `Janri v1` 或 `Janri v2` 权重，可在本地对局竞技场（如 `mjai-reviewer` 或瑞士轮/复式调度器）中以 `stdio` 或 `TCP` 方式运行。

---

## 1. 三种启动模式：`stdio`、`--tcp-listen` 与 `--tcp`

### 模式 A：标准输入输出行流 (`stdio`)
当未指定 `--tcp-listen` 与 `--tcp` 时，`janri bot` 默认从 `stdin` 按行读取 UTF-8 JSON 事件，并向 `stdout` 逐行输出响应后立即 `flush`（日志统一写往 `stderr`）：

```bash
janri bot \
  --weights models/janri_v1_ppo.safetensors \
  --ruleset tenhou-hanchan \
  --seat 0
```

若服务端在 `{"type":"start_game","id":2,...}` 中下发了座位号 `id`（`0..=3`），客户端会自动以 `start_game.id` 更新本家座次。

### 模式 B：TCP 监听服务 (`--tcp-listen`)
以常驻进程监听端口，避免每场半庄重复初始化五进制向听表（约 `55 ms`）与重新映射权重文件：

```bash
janri bot \
  --weights models/janri_v2_soup.safetensors \
  --ruleset m-league \
  --search-worlds 32 \
  --tcp-listen 127.0.0.1:23500
```

### 模式 C：主动连接 `mjsonp` 对局服务器 (`--tcp`)
当外部对局平台开放 TCP 房间端口时，可通过 `--tcp <HOST:PORT>`（别名 `--connect`）主动发起连接并完成 `join` 握手：

```bash
janri bot \
  --weights models/janri_v1_ppo.safetensors \
  --ruleset tenhou-hanchan \
  --name Janri \
  --room default \
  --tcp 127.0.0.1:11600
```

---

## 2. 多规则切换与 `V2RewardCond` 条件输入

加载 `Janri v2` 权重时，`--ruleset` 同时切换底层状态机规则和 6 维条件向量 `cond_in = [Δw_0, Δw_1, Δw_2, Δw_3, ||Δw||_1, κ̃]`（其中 $\Delta w = w - (2, 1, 0, -3)$，$\tilde{\kappa}$ 为归一化素点占比；推理温度自动读取模型元数据 `ModelConfig.v2_eval_alpha`）：

| `--ruleset` 取值 | 引擎配置 (`RulesetConfig`) | 顺位权重 $w$ | 素点系数 $\kappa$ | 条件偏移 $\Delta w$ | 主要规则特征 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `tenhou-hanchan` | `tenhou_hanchan()` | $(2.0, 1.0, 0.0, -3.0)$ | `0.0` | $(0.0, 0.0, 0.0, 0.0)$ | 25k/30k，双响有效、三家和流局，有西入/击飞/和了止 |
| `tenhou-tonpu` | `tenhou_tonpu()` | $(2.0, 1.0, 0.0, -3.0)$ | `0.0` | $(0.0, 0.0, 0.0, 0.0)$ | 东风战（`base_rounds = 4`），南入延长 |
| `mahjong-soul` | `mahjong_soul_hanchan()` | $(1.80, 0.95, 0.15, -2.90)$ | `0.12` | $(-0.20, -0.05, +0.15, +0.10)$ | 玉/王座雀圣半庄（`1 unit = 83.33 pt`），允许三家和，单牌型双倍役满，严苛立直暗杠，四杠无包牌 |
| `mahjong-soul-tournament` | `mahjong_soul_tournament()` | $(1.5, 0.5, -0.5, -1.5)$ | `1.0` | $(-0.5, -0.5, -0.5, +1.5)$ | 雀魂桌面规则 + 大会场对称马点 `+15/+5/-5/-15` 与 `+10 pt / 10k` |
| `riichi-dev-openskill` | `riichi_dev_openskill()` | $(1.5, 0.5, -0.5, -1.5)$ | `0.0` | $(-0.5, -0.5, -0.5, +1.5)$ | 天凤半庄桌面规则 + OpenSkill 线性顺位权重 |
| `m-league` | `m_league()` | $(2.25, 0.25, -0.75, -1.75)$ | `0.50` | $(+0.25, -0.75, -0.75, +1.25)$ | 25k/30k（`1 unit = 20 pt`），`+45/+5/-15/-35 pt` + `+10 pt / 10k`，头跳、切上满贯，禁国士抢暗杠，允许箱下立直，无途中流局/西入/击飞，同分平分 |
| `tenhou-sanma-hanchan` | `tenhou_sanma_hanchan()` | $(1.80, 0.45, -2.25, 0.0)$ | `0.0` | $(-0.20, -0.55, -2.25, +3.0)$ | 108 牌三麻（35k/40k，东 1~3+南 1~3，拔北宝牌，自摸损，2 赤五） |
| `mahjong-soul-sanma` | `mahjong_soul_sanma_hanchan()` | $(1.65, 0.45, -2.10, 0.0)$ | `0.0` | $(-0.35, -0.55, -2.10, +3.0)$ | 雀魂三麻段位半庄（单牌型双倍役满，严苛立直暗杠，四杠无包牌，另有丸取 `mahjong-soul-sanma-marudori`） |
| `sanma-openskill` | `sanma_openskill()` | $(1.50, 0.0, -1.50, 0.0)$ | `0.0` | $(-0.50, -1.0, -1.50, +3.0)$ | 对称顺位权重三麻基准规则 |

---

## 3. `v1` 与 `v2` 模型的协议会话行为差异

`LiveMjaiSession` 会根据加载模型的 `ModelGeneration` 自动维护对应的会话状态：

```mermaid
flowchart LR
    EV["入站 mjai 事件流
        start_kyoku / tsumo / dahai / chi / pon ..."] --> KS["更新本地 KyokuState
        & 同半庄跨小局对手统计"]
    KS --> RT{"模型代际路由"}

    RT -- "ModelGeneration::V1 (无状态)" --> V1["仅在本家有合法动作时编码 PublicObs
        二步微状态缓冲 Reach -> Dahai & Kan -> KanSelect"]
    RT -- "ModelGeneration::V2 (有状态 FTT)" --> V2["每次公开出牌/鸣牌及自身回合均推进 RingHistory
        684 维单步原子决策直接映射为 mjai 动作"]

    V1 --> OUT["输出单行 mjai JSON 响应"]
    V2 --> OUT
```

1. **`Janri v1`（46 维动作 + 二步微状态缓冲）**：
   - 无跨步时序 KV 缓存，仅在本家需要决策时编码 `PublicObs`；
   - 立直拆分为 `37: Reach` 与 `ReachDiscard` 两步（先回传 `reach`，收到广播确认后输出宣言 `dahai`）；多候选暗杠/加杠拆分为 `42: Kan` 与 `KanSelect` 两步，在同一响应周期内内部串联推理后输出带 `consumed` 的 `ankan`/`kakan` 事件。
2. **`Janri v2`（684 维原子动作 + `W = 128` `RingHistory`）**：
   - 每小局开始（`start_kyoku`）时重置 `V2RingHistory`；
   - 遵循**帧发射契约**：对手暗摸（`"?"`）不发帧；全场任何公开舍牌、吃碰开杠事件（若本家无鸣牌资格则以强制 `NOOP` 帧推进）及本家自身回合均编码一帧 `V2EntityObs` 写入 `RingHistory` KV 缓存，保证对手每次手切/摸切的先后顺序完整进入时序注意力；
   - `684` 维原子动作在一步内同时决定立直与具体手切/摸切普通牌或红五（协议层暂存原子立直对应的 `dahai` 并在 `reach` 广播后立即发出），吃/碰动作直接按是否消耗本家暗手红五生成精确 `consumed` 列表。

---

## 4. 开启选择性盲后验搜索 (`janri-search`)

在对单步耗时允许数百毫秒的对局中，可附加 `--search-worlds` 参数启用盲后验搜索：

```bash
janri bot \
  --weights models/janri_v2_soup.safetensors \
  --ruleset riichi-dev-openskill \
  --search-worlds 32 \
  --search-depth 2 \
  --search-budget-ms 350
```

- 当最高概率合法动作满足 `p_top1 >= 0.85`（且非见逃核查点）或局面策略熵较低时，直接返回单次前向结果；
- 当触发高策略熵、Top-2 概率接近、All-Last 临界分差或见逃门控时，在 `--search-budget-ms` 墙钟预算内采样 136 牌守恒隐世界，对 `v1` 执行无状态 `PublicObs` 盲推演，对 `v2` 通过 `V2RingHistory::probe` 零拷贝分支在不污染真实对局环形缓存的前提下完成盲推演。
