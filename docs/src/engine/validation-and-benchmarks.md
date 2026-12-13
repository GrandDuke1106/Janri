# 100,000 局真实天凤牌谱验证与性能基准

对于深度强化学习麻将 AI 而言，规则引擎的**绝对正确性（Zero Discrepancy）**与**单核内存吞吐率（Throughput）**是整个系统的生命线：哪怕百万分之一概率出现的立直暗杠掩码漏判、双响本场棒头跳偏差或食替死锁，都会在数亿步自博弈放大下引发训练崩溃或线上比赛非法动作判负。

`janri-core::replay` 模块内置了工业级并发牌谱校验器（对应命令行 `janri verify-logs`），并在 **100,000 局真实天凤凤凰桌半庄 (`00a9`)** 牌谱上完成了零误差全量审计。

---

## 1. 100,000 局真实天凤凤凰桌半庄全量审计报告

### 1.1 测试数据集与解析管线
- **数据源**：真实天凤四麻凤凰桌东南战喰断赤（规则标识码 `00a9`）历史对局 `.mjson` 牌谱库。
- **流式自适应解压 (`open_mjai_reader`)**：自动嗅探文件头前 2 字节魔数——若为 `0x1f 0x8b` 则透明挂载 `flate2::read::GzDecoder` 流式解压，否则按原始 UTF-8 JSONL 直接零拷贝行扫描，无需预先在磁盘解压海量小文件。
- **规则筛选 (`collect_phoenix_hanchan_files`)**：通过天凤标准文件名元数据解析器精确过滤出四麻凤凰半庄对局。

### 1.2 核心审计实测结果

在 8 个 CPU 工作线程（`Rayon` 并行调度）下执行全量逐步比对，实测指标如下：

| 审计指标项 | 实测精确数值 | 结果判定 |
| :--- | :---: | :---: |
| **完整校验半庄总数 (Complete Games)** | **`100,000` 局** | 100% 完赛覆盖 |
| **累计校验小局总数 (Total Kyokus)** | **`1,059,491` 小局** | 含本场连庄、西入与各类途中流局 |
| **累计校验玩家决策总步数 (Player Decisions)** | **`65,022,658` 步** | 含自摸切牌、立直、鸣牌、Pass 与和牌 |
| **实战触发双步 `KanSelect` 微状态次数** | **`332` 次** | 全部精确匹配二步掩码 (`42: Kan` -> `0..=33`) |
| **合法动作掩码漏判 / 误判次数 (Illegal-Mask Errors)** | **`0` 次** | **0.000000% 误差率** |
| **小局/终局点数结算或状态转移偏差 (Score Discrepancies)** | **`0` 次** | **100% 逐点精确吻合** |
| **8 线程总墙钟耗时 (Wall-Clock Time)** | **`51.77` 秒** | **平均吞吐 `1,932 games/sec` (`1.256M decisions/sec`)** |

---

## 2. 逐步审计到底校验了哪些严格不变量？

在全部 **65,022,658** 次玩家决策步中，`verify_mjai_stream` 并非仅仅回放牌谱，而是对每一步执行双向严格断言：

```mermaid
flowchart LR
    E["读入下一条 mjai 事件"] --> M["计算当前四家精确合法掩码 / KyokuState::legal_actions(0..4)"]
    M --> C1{"实战动作是否在 / legal_actions 中为 true?"}
    C1 -- "否" --> ERR["立即报错中止! / 记录局号/巡目/手牌快照"]
    C1 -- "是" --> C2{"是否涉及 Reach 或 / 多候选 KanSelect?"}
    C2 -- "是" --> MS["展开二步微状态: / 校验 Step 1 触发器 + Step 2 宣言/杠选掩码"]
    C2 -- "否" --> AP["执行 KyokuState::apply_action"]
    MS --> AP
    AP --> C3{"小局结束 hora / ryukyoku?"}
    C3 -- "是" --> SC["独立运行 janri-shanten 高点法 / 比对番/符/供托/本场/包牌四家 deltas"]
    C3 -- "否" --> E
    SC --> E
```

具体覆盖的高难边界场景包括：
1. **单赤五切牌排他性验证**：每当实战玩家打出 `5mr / 5pr / 5sr` 时，断言 `34..=36` 为 `true`，且当其手中无对应黑五时 `4 / 13 / 22` 必为 `false`；反之打出黑五时断言手中确有黑五。
2. **全量 `Pass (45)` 隐式决策验证**：每当任意玩家打出一张牌而其他具备吃、碰、大明杠或荣和资格的玩家在牌谱中没有鸣牌（下一条事件为下家 `tsumo` 或低优先级副露），校验器会自动为所有拥有合法响应权的玩家显式合成并执行 `Action::PASS (45)`，由此完整触发并验证**同巡振听 (`temp_furiten`)** 与**立直见逃永久振听 (`riichi_furiten`)** 在后续巡目中对 `43: Hora` 的精确封锁！
3. **332 次实战多候选暗杠/加杠 (`KanSelect`) 真实检验**：在 100,000 局真实人类凤凰桌牌谱中，共出现了 **332 次**玩家在同一自摸巡目手握 `>= 2` 种可暗杠/加杠牌并选择开杠的罕见局面；校验器在全部 332 次实例上均成功验证了 `SelfTurn (Action 42)` -> `DecisionPhase::KanSelect (is_micro_followup = true)` -> `Action 0..=33` 的二步转换闭环。
4. **独立计分核对**：不信任牌谱自带的 `deltas` 字段，而是由 `janri-shanten::score_agari` 与 `settle_hora_deltas` 根据本局实时维护的手牌、副露、表里宝牌指示牌、一发/海底/河底/岭上/枪杠上下文及包牌记录独立算出四家点数增减，要求与天凤服务器结算结果 **逐位相等（0 点偏差）**。

---

## 3. 核心原语微基准性能剖析 (`janri bench` 实测)

以下是在 `AMD Ryzen 9 9950X3D`（标准 `cargo build --release -p janri-cli --no-default-features --features pure-cpu`，`opt-level = 3, lto = "thin"`）上通过内置 `janri bench --threads 8 --games 2000` 实测得到的单核纯内存操作延迟与多线程状态机吞吐：

| 子系统 Crate | 核心函数 / 原语 | 本机实测单核耗时 (`janri bench`) | 内存分配行为 |
| :--- | :--- | :---: | :--- |
| `janri-shanten` | 进程首次五进制表构建 (`tables()`) | **`53.9 ~ 55.9 ms`** (进程启动仅执行一次) | 静态 `OnceLock` 只读共享表 |
| `janri-shanten` | `compute_shanten(&counts, num_melds)` | **`41.1 ~ 48.8 ns/call`** | 0 堆分配（纯栈寄存器） |
| `janri-shanten` | `compute_shanten_and_ukeire` (含 34-bit 掩码) | **`215.7 ~ 224.1 ns/call`** | 0 堆分配 |
| `janri-shanten` | `score_agari` (8 类复合牌型高点法全拆解 + 番符结算) | **`125.4 ~ 128.5 ns/call`** | `SmallVec` 栈内联，0 堆分配 |
| `janri-core` | `KyokuState::legal_actions` + `apply_action` (含四家响应窗口、振听与局间洗牌) | **`2.34 µs/decision`** (`~427k decisions/s` 单核；8 线程 `2,039 ~ 3,009 games/s`) | 0 堆分配 |
| `janri-obs` | `encode_public_obs_into` (`[96, 34]` + `[64]`) | **`4.15 ~ 4.21 µs/call`** | 写入预分配切片，0 堆分配 |
| `janri-obs` | `encode_oracle_obs_into` (`[24, 34]` + `[24]`) | **`1.14 µs/call`** | 写入预分配切片，0 堆分配 |

这意味着在 `janri-arena` 的 Rayon 多线程自博弈采样器中，8~32 核并行驱动的纯内存麻将状态机与特征编码器每秒可吞吐数百万次状态步进与数十万次特征编码，使整套强化学习流水线的算力瓶颈牢牢锁定在 GPU `BF16` 矩阵运算上，避免了 CPU 环境饥饿（Environment Bottleneck）。

---

## 4. 在本地复现微基准与 100,000 局牌谱审计

无需任何外部数据集，编译后即可直接运行 `janri bench` 复测上述全部单核原语微基准与多线程状态机吞吐：

```bash
# 纯 CPU 状态机原语与单步前向微基准
./target/release/janri bench --threads 8 --games 2000

# 可选：在 libtorch 后端下评测 GPU BF16 批量推理吞吐 (B=256)
./target/release/janri bench \
  --weights models/janri_v2_soup.safetensors \
  --cuda \
  --bf16 \
  --batch-size 256 \
  --infer-steps 200
```

若你本地存有天凤 `.mjson` / `.mjson.gz` 或任意标准 `mjai` 牌谱目录，可随时使用 `janri verify-logs` 运行全量回归验证：

```bash
janri verify-logs \
  --dir /data/tenhou/phoenix_00a9 \
  --ruleset tenhou-hanchan \
  --limit 100000 \
  --threads 8
```

命令结束时将打印详细的 `BatchVerifyReport`（包含校验局数、小局数、总决策步数、`KanSelect` 微状态触发计数、耗时与吞吐率），若发现哪怕 1 例掩码或分数异常将以非零退出码立即报告具体文件与事件行号。
