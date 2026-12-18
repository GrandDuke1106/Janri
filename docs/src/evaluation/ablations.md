# 架构不变量单测与推理期消融方案

本节汇总两类验证机制：
1. **已通过 `cargo test` 锁定的代数与系统不变量**：无需重训对照网络，直接由单元测试验证的结构性质；
2. **零重训推理与融合消融方案**：在 `Janri v2` 主训练完成后，基于同一组检查点通过 `janri eval-duplicate` 即可复测的对照实验。

---

## 1. `cargo test` 已验证的核心不变量

### 1.1 全网与多步时序 $S_3$ 花色置换硬等变性
- **测试覆盖**：`janri-shanten`（`test_16_family_dp_s3_equivariance_even_on_all_green_tiles`）、`janri-obs`（`PublicObs`、`V2EntityObs` 与 `HandsOnlyOracleObs` 置换单测）以及 `janri-nn`（`test_v1_s3_suit_equivariance_end_to_end`、`test_gate2_v2_ftt_s3_hard_equivariance_multi_step_ring_and_anti_spoiler`）。
- **验证内容**：
  - 在 `Janri v2` 中，即使输入包含全绿牌姿、负分、跨局对手风格统计、红五鸣牌窗口与非默认温度 $\alpha$，对万/筒/索施加全部 $3! = 6$ 种置换并连续推进多帧 `V2RingHistory` 及 `V2RingHistory::probe` 后，`684` 维策略 logits、$Q_{\text{oracle}}[684][4]$、$V_{\text{base}}[4]$、`pub_value[4]`、`TableValueHead` 与 `AuxHidden` 的置换误差均 `< 1e-5`。

### 1.2 编译期防牌山剧透与 $\pi_{\text{old}}$ 加权 Dueling 期望恒等式
- **防牌山剧透**：`OracleHandsView<'a>` 不含 `&Wall` 引用。单元测试构造四家手牌、副露、牌河与已翻宝牌完全相同但未摸活牌山、岭上牌与里宝牌随机种子完全不同的两局状态，验证 `HandsOnlyOracleObs` 与 $Q_{\text{oracle}}$ 逐位相等。
- **Dueling 策略加权零均值**：单测逐帧验证对任意顺位分量 $r \in \{0..3\}$ 恒有
  $$
  \sum_{a \in \mathcal{A}_{\text{legal}}(s_t)} \pi_{\text{old}}(a \mid I_t)\,Q_{\text{oracle}}(s_t, a)[r] \equiv V_{\text{base}}(s_t)[r]
  $$
  误差 `< 1e-5`，确保 VRPO 控制变量差项的条件期望为零。

### 1.3 多步无偏 `Soft-VRPO` 回溯与 `Muon` 分块正交化更新
- **`Soft-VRPO` 代数性质（`janri-train` 单测）**：
  - 验证当 $A_{\text{raw}}(s, a) \equiv 0$（即 $Q_{\text{oracle}} \equiv V_{\text{base}}$）时，多步 VRPO 回溯靶值 $G_{4,t}^{\text{VRPO},\lambda}$ 精确退化为标准 GAE($\gamma, \lambda$)；
  - 验证被动强制帧（`legal_count == 1`）在 $\gamma_t = 1.0, \lambda_t = 1.0$ 下不引入中间估值偏差，且闭环温度项 $-\alpha(\ln \pi_{\text{old}}(a_t \mid I_t) + \mathcal{H}_t)$ 在旧策略分布下的加权期望精确为 `0`。
- **`Muon` 参数分区与分块正交化（`janri-nn` 单测）**：
  - 验证 `Muon` 严格仅覆盖 `ftt.blocks.{0..5}.*` 内部的 `72` 个二维矩阵（其中 `18` 个拼接 `QKV` 按空间 `512/512/512` 与时序 `384/128/128` 独立分块执行 5 步 Newton-Schulz 正交化），所有嵌入、一维归一化、条件层与末层读出头严格归入 `AdamW`。

### 1.4 双后端数值对齐与紧凑分布式轨迹无损重放
- **双后端前向一致性**：对相同 `.safetensors` 权重与输入序列，`libtorch`（CPU 与 CUDA `FP32`）同 `pure-cpu` 纯 Rust 实现的前向误差在 `v1` 上 `< 1e-5`、在 `v2` 多步 `RingHistory` 与整小局序列评估上 `< 1e-4`。
- **分布式紧凑重放一致性**：`janri-arena` 单测验证 Worker 端 `T = 1` 增量采样回传的 `< 2 KB/局` `CompactV2SelfPlayGame` 在主节点 CPU 重放后，每一帧的合法动作掩码与已执行动作与采样端逐步一致。

---

## 2. 推理期与融合消融评测矩阵（零重训可测）

待 `Janri v2` 长程训练完成后，可在固定起始种子 `20261211` 的 4 座对称复式牌山上直接对比以下三组设置：

| 编号 | 对比设置 (`Challenger` vs `Anchor`) | 评测规则集 | 净胜顺位效用差 $\Delta \bar{D}$ | 评测命令要点 |
| :---: | :--- | :---: | :---: | :--- |
| **`E1-OS`** | `AdaRMSNorm` 注入真实 $\Delta w$ vs 强制 $\Delta w = \mathbf{0}$ | `riichi.dev OpenSkill` | `Training in progress (v2)` | `--challenger janri_v2_soup.safetensors --anchor janri_v2_soup.safetensors --ruleset riichi-dev-openskill --anchor-zero-cond` |
| **`E1-ML`** | `AdaRMSNorm` 注入真实 $\Delta w$ vs 强制 $\Delta w = \mathbf{0}$ | `M-League` | `Training in progress (v2)` | `--challenger janri_v2_soup.safetensors --anchor janri_v2_soup.safetensors --ruleset m-league --anchor-zero-cond` |
| **`E2`** | `EMA(0.9999)` 模型汤 (`janri_v2_soup`) vs 单检查点 (`janri_v2_ftt`) | `Tenhou` / `OpenSkill` / `M-League` | `Training in progress (v2)` | `--challenger janri_v2_soup.safetensors --anchor janri_v2_ftt.safetensors` |
| **`E3`** | 开启 `RingHistory::probe` 盲后验搜索 (`32` 世界) vs 纯前向 (`0` 搜索) | `Tenhou` & `M-League` | `Training in progress (v2)` | `--challenger janri_v2_soup.safetensors --anchor janri_v2_soup.safetensors --challenger-search-worlds 32` |
