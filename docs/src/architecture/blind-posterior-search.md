# 选择性盲后验搜索 (`janri-search`)

大多数常规巡目直接采用前向策略网络输出；在南四局分差胶着、多候选策略熵高或非头名见逃（Minogashi）等局面下，`crates/janri-search` 按需执行 `1~2` 巡公开盲推演，补充单次前向在离散顺位边界上的估值精度。模块同时支持无状态的 `Janri v1` 与有状态的 `Janri v2`。

---

## 1. 防策略融合约束

确定化采样搜索（PIMC）在采样出隐藏世界 $m$ 后，若在后续推演中让策略读取世界 $m$ 的他家暗手或未摸牌山，会高估冒险冲牌的收益（策略融合）。`janri-search` 遵循两条约束：
1. 采样的隐藏世界 $m \in \{1..M\}$ 仅作物理裁判（决定摸牌、他家是否荣和及真实番符）；
2. 推演内各席位策略仅使用各自视角的公开历史与自身手牌（`v1` 调 `PublicObs::encode`，`v2` 基于 `V2RingHistory` 编码 `V2EntityObs`）。

---

## 2. 触发门控 (`trigger.rs`)

当合法动作数 $\lvert\mathcal{A}_{\text{legal}}\rvert \ge 2$ 且满足任一条件时触发搜索（受 `--search-budget-ms` 墙钟预算限制）：

1. **非头名见逃核查 (`MinogashiCheck`)**：荣和/自摸与 `Pass` 同时合法且本家尚未稳锁头名；
2. **高置信快跳 (`max_skip_top1_prob = 0.85`)**：除 `MinogashiCheck` 外，若最高概率动作满足 $\pi(a_{(1)} \mid I_t) \ge 0.85$，直接跳过搜索；
3. **All-Last / 西入临界分差 (`AllLastRankBoundary`)**：南四或延长局且与相邻顺位分差在 `8,000` 点以内；
4. **高策略熵或双候选胶着**：策略熵 $\mathcal{H}(\pi) \ge 0.85\text{ nats}$，或 $\pi(a_{(1)}) - \pi(a_{(2)}) \le 0.22$。

---

## 3. 守恒 Gibbs 采样与 `RingHistory::probe` 盲推演

```mermaid
flowchart LR
    subgraph Sample["1. 136/108 牌守恒隐世界采样"]
        direction TB
        PUB["公开状态 KyokuState
            + 去偏 AuxHidden 待牌/持牌概率"] --> POOL["精确未知牌池与未知红五"]
        POOL --> GIB["立直现物振听约束分配
            + 2 轮成对 Gibbs 交换"]
        GIB --> WLD["生成 M = 32..48 个隐世界
            (对手暗手 + 活牌山 + 王牌)"]
    end

    subgraph Roll["2. 公开盲推演与叶估值"]
        direction TB
        CAND["选取根节点 Top-K 合法候选
            (v2 使用 RingHistory::probe)"] --> SIM["在 M 个世界上并行推演 1~2 巡
            (各席位仅读自身公开观测)"]
        SIM --> LEAF["叶节点结算:
            • 半庄终局 -> settle_final_game
            • 跨小局边界 -> TableValueHead [P, 5]
            • 局中达深度上限 -> pub_value [5]"]
    end

    WLD --> SIM
```

### 3.1 物理牌数守恒
- 每个采样世界中，本家手牌、对手采样暗手、副露、牌河、活牌山与 14 张王牌在每种牌上之和等于 `4`（三麻去除 `2m..8m`），各花色红五总数等于规则配置；
- 已立直对手优先采样 `0` 向听且无振听手牌；多副露进攻对手在成对 Gibbs 交换中按待牌概率施加软听牌权重。

### 3.2 `Janri v2` 分支推演与效用合成
1. **根节点不污染主环**：通过 `V2RingHistory::probe()` 检查触发条件并选取 Top-$K$ 候选（默认 $K = 4$，和牌/`Pass`/立直合法时始终纳入）；
2. **叶节点 5 列效用投影**：
   - 半庄终局直接调用 `settle_final_game`；
   - 局间边界使用 `TableValueHead` 输出 `[P, 5]`（前 `P` 列做双向零和，第 `5` 列跨活跃席位 `0..P` 减均值），按 $U_{w,\kappa}(v_5) = \sum_{r<P} w_r v_5[r] + \kappa v_5[4]$ 合成；
   - 局中截断叶直接读取 `pub_value` 输出 `[5]` 合成 $U_{w,\kappa}(v_5)$。
3. **先验混合评分**：根节点先验优势按当前赛制尺度 $0.05 \cdot \mathrm{rms}_{\text{total}}(w, \kappa, P) / \sqrt{3.5}$ 缩放，最终取平均叶效用与先验的加权最大值：

$$
\text{Score}_{\text{search}}(I_0, a_k; w, \kappa) = \frac{1}{M}\sum_{m=1}^{M} U^{(m)}(a_k; w, \kappa) + \lambda_{\text{prior}}\,A_{\text{prior}}(I_0, a_k), \qquad \lambda_{\text{prior}} = 0.15
$$
