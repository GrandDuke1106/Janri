# 选择性盲后验搜索 (`janri-search`)

在大多数早中盘常规巡目中，前向策略网络已能直接给出明确动作；而在南四局（All-Last）顺位分差胶着、多候选高策略熵或非头名是否见逃（Minogashi）等局面下，显式推演 `1~2` 巡后的点数与顺位结算可以补充单次前向推理在离散点差边界上的分辨率。

`crates/janri-search` 实现了遵循非完美信息博弈信息集约束的**选择性盲后验搜索**，同时支持无状态的 `Janri v1` 与带 `RingHistory` 时序缓存的 `Janri v2`。

---

## 1. 公开观测盲推演与防策略融合原则

在确定化采样搜索（如朴素完美信息蒙特卡洛 PIMC）中，常见的理论错误是**策略融合（Strategy Fusion）**：先采样一套对手暗手与未知牌山构成确定化世界 $m$，却在后续第 1、2 巡推演中让模拟策略直接读取世界 $m$ 的真实他家暗手，或允许本家在不同世界 $m$ 的未来节点采取依赖未知信息的分叉动作，从而系统性高估冲危险牌的期望收益。

`janri-search` 的推演约束如下：
1. 每个采样的隐世界 $m \in \{1..M\}$ 仅作为**物理环境裁判**（决定后续摸牌、他家舍牌是否命中荣和以及和牌真实番符点数）；
2. 推演树内任意玩家在任意节点的策略输入，**严格仅由该玩家视角下的公开历史与自身手牌生成**（`v1` 调用 `PublicObs::encode`，`v2` 基于 `V2RingHistory` 编码 `V2EntityObs`），不读取世界 $m$ 中他家的采样暗手或未摸牌山。

---

## 2. 触发门控条件 (`trigger.rs`)

当合法动作数 $\lvert\mathcal{A}_{\text{legal}}\rvert \ge 2$ 且满足下列任一条件时激活搜索（受单步墙钟预算 `--search-budget-ms` 限制）：

1. **非稳居头名见逃核查 (`MinogashiCheck`)**：当荣和/自摸与放弃（`Pass`）同时合法且本家尚未稳锁第一名时，优先触发推演比较立即和牌与见逃博取更高顺位的期望效用；
2. **高置信快跳保护 (`max_skip_top1_prob = 0.85`)**：除 `MinogashiCheck` 外，若前向网络最高概率动作满足 $\pi(a_{(1)} \mid I_t) \ge 0.85$，直接跳过搜索返回单次前向动作；
3. **All-Last / 西入临界分差 (`AllLastRankBoundary`)**：处于南四局或延长局、$\pi(a_{(1)}) < 0.85$ 且与相邻顺位分差在 `8,000` 点以内；
4. **高策略熵或双候选胶着 (`HighPolicyEntropy` / `CloseTop2Margin`)**：策略香农熵 $\mathcal{H}(\pi) \ge 0.85\text{ nats}$，或前两名合法候选动作概率差 $\pi(a_{(1)}) - \pi(a_{(2)}) \le 0.22$。

---

## 3. 136 牌守恒后验采样与 `RingHistory::probe` 盲推演流程

```mermaid
flowchart LR
    subgraph Sample["1. 136 牌守恒隐世界采样"]
        direction TB
        PUB["当前公开状态 KyokuState
            + 去偏 AuxHidden 待牌/持牌概率"] --> POOL["统计精确未知牌池与未知红五
            (136 - 本家手牌 - 副露 - 牌河 - 指示牌)"]
        POOL --> GIB["带现物振听约束的重要性分配
            + 2 轮牌池守恒成对 Gibbs 交换精化"]
        GIB --> WLD["生成 M = 32..48 个相容隐世界
            (三家采样暗手 + 剩余牌山 + 王牌)"]
    end

    subgraph Roll["2. 零策略融合盲推演与叶估值"]
        direction TB
        CAND["选取根节点 Top-K 合法候选动作
            (v2 使用 RingHistory::probe 零拷贝评估)"] --> SIM["在 M 个隐世界上并行盲推演 1~2 巡
            (各席位仅消费自身视角公开观测)"]
        SIM --> LEAF["叶节点双模态估值:
            • 半庄终局 -> settle_final_game 精确顺位结算
            • 非终局跨小局 -> TableValueHead 势函数
            • 局中达深度上限 -> 公开价值头 v_dp"]
    end

    WLD --> SIM
```

### 3.1 物理牌数守恒与听牌先验融合
- 在每个采样世界 $m$ 中，本家手牌、三家采样暗手、四家副露、留存牌河、活牌山与 14 张王牌在全部 34 种牌上的计数之和恒等于 `4`，三张红五（`5mr, 5pr, 5sr`）总计数恒等于 `1`；
- 对已立直对手，结合去偏 `AuxHidden` 待牌概率与该对手牌河现物禁集，优先生成 `0` 向听且无振听的手牌；对拥有 $\ge 2$ 组副露的进攻对手，在成对 Gibbs 交换中按待牌概率施加软听牌似然权重。

### 3.2 `Janri v2` 的 `V2RingHistory::probe` 分支推演适配
在有状态的 `Janri v2` 中（`PosteriorSearchEngine::search_v2_with_ring`）：
1. **根节点零污染**：本家当前真实对局的 `V2RingHistory` 通过零拷贝 `probe()` 检查触发条件并选取 Top-$K$ 根候选动作（默认 $K = 4$，若和牌、放弃或立直合法则始终并入候选集），不改变主环历史；
2. **分支环形缓存推进**：对每个候选动作 $a_k$ 与每个采样世界 $m$，本家从当前 `V2RingHistory` 克隆分支继续推进，三家模拟对手从各自视角执行纯公开观测贪心推进，到达深度上限或小局/半庄结束时按上述三类叶节点规则结算期望效用 $U^{(m)}(a_k; w)$。

最终评分为 $M$ 个隐世界平均叶节点效用与根节点网络先验项的线性组合：

$$
\text{Score}_{\text{search}}(I_0, a_k; w) = \frac{1}{M} \sum_{m=1}^{M} U^{(m)}(a_k; w) + \lambda_{\text{prior}} \, A_{\text{prior}}(I_0, a_k), \qquad \lambda_{\text{prior}} = 0.15
$$

取 $\arg\max_{a_k} \text{Score}_{\text{search}}(I_0, a_k; w)$ 作为最终执行动作。
