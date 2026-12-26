# 100,000 局天凤牌谱验证与性能基准

为保证状态机合法动作掩码、振听状态转移与和牌/流局点数结算与实战平台规则一致，`janri-core::replay` 提供并发牌谱校验器（CLI 子命令 `janri verify-logs`），同时在单元测试中对新版 `Janri v2` 的 `684` 维原子动作掩码、`16` 役种容量 DP 与 `15` 档逆转表进行了随机半庄跨实现对拍。

---

## 1. 100,000 局天凤凤凰桌半庄重放校验结果

在天凤四麻凤凰桌东南战（规则码 `00a9`）历史 `.mjson` / `.mjson.gz` 牌谱库上，使用 8 个 CPU 线程（`Rayon` 并行）执行逐步校验的结果如下：

| 校验指标 | 实测数值 | 说明 |
| :--- | :---: | :--- |
| **完整校验半庄数** | `100,000` 局 | 覆盖四麻凤凰桌完整半庄 |
| **累计小局数** | `1,059,491` 小局 | 含连庄、西入与途中流局 |
| **累计玩家决策步数** | `65,022,658` 步 | 含切牌、立直、副露、开杠、放弃与和牌 |
| **触发多候选 `KanSelect` 次数** | `332` 次 | 全部匹配 `42: Kan -> 0..=33` 二步掩码 |
| **合法动作掩码错误数** | `0` 次 | 无漏判或误判 |
| **点数结算或状态转移偏差** | `0` 次 | 与牌谱记录逐点一致 |
| **8 线程总耗时** | `51.77` 秒 | 平均吞吐 `1,932 games/sec`（`1.256M decisions/sec`） |

---

## 2. 逐步校验流程与 `Janri v2` 对拍覆盖

```mermaid
flowchart LR
    subgraph StepA["1. 动作合法性校验"]
        direction TB
        E["读取下一条 mjai 事件"] --> M["计算当前四家合法动作掩码
            v1 (46 维) / v2 (684 维)"]
        M --> C1{"实战动作在掩码中为 true?"}
        C1 -- "否" --> ERR["报告局号/巡目/手牌并中止"]
    end

    subgraph StepB["2. 状态推进与独立计分核对"]
        direction TB
        AP["推进 KyokuState 状态转移
            (含隐式 Pass 合成与三重振听更新)"] --> C2{"小局是否到达结算?"}
        C2 -- "是 (hora / ryukyoku)" --> SC["独立运行 score_agari 高点法
            核对四家 deltas / 供托 / 包牌分摊"]
        C2 -- "否" --> NEXT["继续下一事件"]
        SC --> NEXT
    end

    C1 -- "是" --> AP
```

主要校验覆盖点包括：
1. **红五与黑五排他切牌/副露校验**：验证仅持红五时普通五动作必为 `false`，同时持有黑五与红五时两类动作均合法；在 `v2` 下进一步校验 `Tedashi / Tsumogiri` 与消耗本家暗手红五的 `PonRed / Chi*Red` 掩码精确对齐。
2. **隐式 `Pass` 与振听封锁校验**：他家舍牌后未被高优先级鸣走时，自动为具备合法响应资格的玩家合成并执行 `Pass`，检验后续巡目中同巡振听与立直永久振听对 `Hora / Ron` 的封锁。
3. **独立计分核对**：不直接使用牌谱自带的 `deltas`，而是由 `janri-shanten::score_agari` 根据实时维护的手牌、副露、宝牌指示牌、一发/海底/岭上/抢杠标记与包牌责任独立结算，要求四家增减点数完全相等。
4. **`Janri v2` 随机半庄跨实现一致性校验**：在本地测试集（2,000 副随机手牌与 25 场完整随机半庄、超过 12,000 个发射帧）上，对 `684` 维合法动作掩码、扣除公开死牌容量的 `16` 类役种距离 DP（非绿一色用例）与 `15` 档有符号逆转番符表进行了逐帧对齐验证。

---

## 3. 底层原语微基准 (`janri bench`)

以下为 `AMD Ryzen 9 9950X3D`（`cargo build --release`，`opt-level = 3, lto = "thin"`）上运行 `janri bench --threads 8 --games 2000` 的实测数据：

| Crate | 函数 / 原语 | 单核耗时 | 内存分配特性 |
| :--- | :--- | :---: | :--- |
| `janri-shanten` | 首次五进制向听表构建 (`tables()`) | `53.9 ~ 55.9 ms`（仅首次） | `OnceLock` 静态只读表 |
| `janri-shanten` | `compute_shanten(&counts, num_melds)` | `41.1 ~ 48.8 ns/call` | 0 堆分配 |
| `janri-shanten` | `compute_shanten_and_ukeire`（含 34-bit 掩码） | `215.7 ~ 224.1 ns/call` | 0 堆分配 |
| `janri-shanten` | `score_agari`（高点法全拆解 + 番符结算） | `125.4 ~ 128.5 ns/call` | `SmallVec` 栈内联，0 堆分配 |
| `janri-core` | `legal_actions + apply_action` 状态步进 | `2.34 µs/decision` | 0 堆分配 |
| `janri-obs` | `PublicObs::encode` (`[96, 34] + [64]`) | `4.15 ~ 4.21 µs/call` | 栈结构体 / 预分配切片 |
| `janri-obs` | `HandsOnlyOracleObs::encode` (`[24, 34] + [24]`) | `1.14 µs/call` | 栈结构体 / 预分配切片 |

---

## 4. 本地复现基准与牌谱校验命令

```bash
# 运行 CPU 状态机原语基准
./target/release/janri bench --threads 8 --games 2000

# 在 libtorch 后端下测试 v2 FTT 模型批量 RingPool 前向吞吐 (B=256)
./target/release/janri bench \
  --weights models/janri_v2_soup.safetensors \
  --cuda \
  --bf16 \
  --batch-size 256 \
  --infer-steps 200

# 对本地牌谱目录运行状态机校验
./target/release/janri verify-logs \
  --dir /data/tenhou/phoenix_00a9 \
  --ruleset tenhou-hanchan \
  --limit 100000 \
  --threads 8
```
