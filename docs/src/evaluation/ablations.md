# 架构不变量单测与推理期消融方案

本页汇总两类验证：
1. **单元测试锁定的数学与系统不变量**（通过 `cargo test` 运行）；
2. **零重训推理期消融实验**（训练完成后通过 `janri eval-duplicate` 复测）。

---

## 1. `cargo test` 已验证的核心不变量

### 1.1 $S_3$ / $S_2$ 花色置换等变性
在 `janri-shanten`、`janri-obs` 与 `janri-nn` 中，包含 `24` 维连续特征（跨筋/里筋/手切牌距/保底番档）、全绿牌姿、负分、跨局统计和红五窗口的输入经万/筒/索全部 $3! = 6$ 种置换（三麻筒/索 $S_2$）并连续推进 `V2RingHistory` 后，`684` 维策略 logits、$Q_{\text{oracle}}[684][4_{\text{rel}}][5]$、$V_{\text{base}}[4_{\text{rel}}][5]$、`pub_value[5]`、`TableValueHead[5]` 与 `AuxHidden` 置换误差均 `< 1e-5`。

### 1.2 防牌山剧透与均匀合法均值 Dueling 性质
- **无 `Wall` 访问**：`OracleHandsView<'a>`（`v1`）与 `V2OracleHandsView<'a>`（`v2`）不含 `&Wall` 引用；构造两局公开状态与暗手完全一致但牌山/里宝牌不同的状态，`V2OracleObs` 与 `Q_oracle` 逐位相等。
- **双向零和与策略无关 Dueling**：活跃子矩阵 `[0..P, 0..P]` 顺位和与席位和均为 `0`；第 `5` 列素点跨活跃席位 `0..P` 零和。固定权重下改变评估策略 $\pi_1 \neq \pi_2$，`q_taken [4, 5]` 误差 `< 1e-6`，且 $\bar{V}_{\pi_2} - \bar{V}_{\pi_1} = \sum_a (\pi_2(a) - \pi_1(a)) Q_\theta(s, a)$（误差 `< 1e-5`）；含全 `false` Padding 掩码微批前反向梯度保持有限无 NaN。

### 1.3 双重鲁棒梯度、四赛制校准与 `Muon` 分组
- **Pearson $\chi^2$ 门控零暗手泄漏**：在含合成暗手偏差项且覆盖域内/域外离策略点的环境中采样 `50,000` 次，验证总梯度中暗手泄漏投影趋近 `0`，域内梯度与真值余弦相似度 `> 0.999` 且方差显著低于单动作采样。
- **四赛制结算与尺度校准**：在含同分与残留供托棒的守恒终局分数集上，验证 `U_{w,κ}(target_v5) == settle_final_game.utilities`（误差 `< 1e-6`），且经 $\mathrm{rms}_{\text{total}}(w, \kappa, P)$ 归一化后四赛制标准差均位于 `[0.90, 1.10]`。
- **冻结隔离与 `Muon` 分区**：验证 `CriticWithPubAux` 步不改 Actor 参数且 `ftt.critic_cond` / `q_oracle.cond` 梯度非零；`ActorOnly` 步不改非 Actor 参数且 `ftt.cond` 在 `cond_gb` 更新后梯度非零。`Muon(match_rms_adamw, wd = 0.01)` 仅覆盖 Actor 6 层 `72` 个二维矩阵与 `Q_oracle` 6 层 `36` 个二维矩阵，其余参数归入 `AdamW(wd = 0.0)`。

### 1.4 双后端对齐、RingPool 预分配与紧凑重放
- **双后端前向与微批损失对齐**：在非对称 `M-League` 与三麻下，`libtorch`（`FP32`）与 `pure-cpu` 前向误差在 `v1 < 1e-5`、`v2 < 1e-4`。
- **RingPool 与重放确定性**：验证 `V2MultiEngineRingPool` 单波次预分配、空闲快清与活跃扩容不破坏历史 KV；Worker 端紧凑包在主节点 CPU 重放后掩码与动作逐步一致。

---

## 2. 推理期与融合消融矩阵（零重训可测）

在 `Janri v2` 长程训练完成后，可使用固定起始种子 `20261211` 的对称复式牌山运行以下对照：

| 编号 | 对比设置 (`Challenger` vs `Anchor`) | 评测规则集 | 结果 | 命令要点 |
| :---: | :--- | :---: | :---: | :--- |
| **`E1-OS`** | 注入真实 `V2RewardCond` vs 强制 `cond_in = 0` | `riichi.dev OpenSkill` | `Training in progress (v2)` | `--challenger janri_v2_soup.safetensors --anchor janri_v2_soup.safetensors --ruleset riichi-dev-openskill --anchor-zero-cond` |
| **`E1-ML`** | 注入真实 `V2RewardCond` vs 强制 `cond_in = 0` | `M-League` | `Training in progress (v2)` | `--challenger janri_v2_soup.safetensors --anchor janri_v2_soup.safetensors --ruleset m-league --anchor-zero-cond` |
| **`E2`** | 退火尾段 `EMA(0.9985)` 模型汤 (`janri_v2_soup`) vs 单检查点 (`janri_v2_ftt`) | `Tenhou` / `OpenSkill` / `M-League` | `Training in progress (v2)` | `--challenger janri_v2_soup.safetensors --anchor janri_v2_ftt.safetensors` |
| **`E3`** | 开启 `RingHistory::probe` 盲后验搜索 (`32` 世界) vs 纯前向 (`0` 搜索) | `Tenhou` & `M-League` | `Training in progress (v2)` | `--challenger janri_v2_soup.safetensors --anchor janri_v2_soup.safetensors --challenger-search-worlds 32` |
