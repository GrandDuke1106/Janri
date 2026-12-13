# `Janri v1` 四阶段训练流水线

`crates/janri-train` 通过一套 **100% 自包含的四阶段训练流水线**，从原始 `.mjson` 高段位对局牌谱出发构建单规则基座模型 `Janri v1`（依次产出离线基座 `janri_v1_offline.safetensors` 与在线自博弈基座 `janri_v1_ppo.safetensors`，基准规则为天凤凤凰半庄 $w = (2, 1, 0, -3)$）：

1. **编年分片与免训练解析顺位平滑（`make-shards` / `shard.rs`）**：按牌谱时间戳严格切分训练/验证集，校验全部合法动作位掩码，并预计算解析双随机 Plackett-Luce 全局顺位平滑目标（`GRP`）；
2. **第一阶段：基础监督学习（`train-v1-sl` / `v1_sl.rs`）**：在固定内存上限（`< 1.5 GB`）流式分块混洗采样器与 $S_3$ 6 倍花色置换增广下，联合训练策略、零和四顺位价值与对手隐状态辅助头 `AuxHiddenHead`；
3. **第二阶段：离线最大后验策略优化（`train-v1-mpo` / `v1_mpo.rs`）**：通过策略加权零均值中心化与经验贝叶斯向零收缩（`lambda_shrink = 4e-4`）校准优势头 `AdvHead`，并以指数策略倾斜（`beta_mpo = 4.0`）投影改进 `PolicyHead`，导出 `janri_v1_offline.safetensors`；
4. **第三阶段：在线滚动锚点 `KL-PPO` 自博弈强化（`train-v1-ppo` / `v1_ppo.rs`）**：在 `janri-arena` 并行内存环境中运行四人同桌自博弈，结合逐层学习率衰减 `LLRD(0.88)`、4 座对称复式门控滚动 KL 锚点、单线程多模型 GPU 合批对手池（`MultiModelBatchQueue`）以及可调离线考官保底抽样下限（`--examiner-floor-prob`），导出 `janri_v1_ppo.safetensors`。

---

## 1. 四阶段基座构建全景图

```mermaid
flowchart TD
    N0["天凤凤凰半庄 .mjson 牌谱 / 按时间戳严格编年切分 Train / Val"] --> N1["Stage 0: make-shards (shard.rs) / 100% 合法掩码审计 + 解析 Plackett-Luce GRP 价值目标"]
    N1 --> N2["Stage 1: train-v1-sl (v1_sl.rs, ~200,000 steps) / 流式混洗采样 + S3 6× 花色增广 + AuxHiddenHead"]
    N2 --> N3["Stage 2: train-v1-mpo (v1_mpo.rs, ~50,000 steps) / 策略中心化 + EB 收缩 AdvHead (β_mpo=4.0, λ_eb=4e-4)"]
    N3 --> W_OFF["janri_v1_offline.safetensors / (离线基座 & 在线考官守门员)"]
    W_OFF --> N4["Stage 3: train-v1-ppo (v1_ppo.rs, ~460,000+ 半庄) / 复式门控滚动 KL 锚点 + 置顶离线考官保底抽样 + LLRD(0.88)"]
    N4 --> W_PPO["janri_v1_ppo.safetensors / (供 Janri v2 零损失热启动)"]
```

---

## 2. 各阶段数据规范与数学目标详解

### 2.1 Stage 0：`.jshard` 编年时间切分与免训练解析 `GRP` (`shard.rs`)

- **严格编年时间切分（Chronological Split）**：禁止按随机小局打散切分训练/验证集（否则同一场半庄的前后局会同时出现在训练集与验证集中造成场况记忆泄漏）。分片器严格按牌谱年份/时间戳将早期对局划入训练集目录（如 `/data/tenhou/jshards/train`），将独立年份窗口划为无泄漏验证集目录（如 `/data/tenhou/jshards/val`）。
- **紧凑二进制非强制步记录**：仅对 `legal_mask.count_ones() >= 2` 的有自由度决策步写出 `ShardRecord`（涵盖常规平切、并发副露/荣和响应、立直后 `ReachDiscard`、鸣牌后食替约束 `MeldDiscard` 以及多候选杠选 `KanSelect` 微状态）。
- **免训练解析 GRP（Global Rank Predictor，`shard.rs::compute_grp_v_dp`）价值平滑目标**：单场半庄的终局离散顺位 One-Hot 具有较高的摸牌方差。`make-shards` 无需额外预训练独立神经网络，直接调用**解析双随机 Plackett-Luce 积分-剩余局数平滑公式**：以尺度因子 $4000\sqrt{R_{\text{rem}}}$（$R_{\text{rem}} = \max(1, R_{\text{base}} - r_{\text{cur}})$ 为剩余基准局数，并在起家优先规则下计入座次破平偏置）精确遍历 $4! = 24$ 种名次排列求得当前分数的解析顺位概率分布，再按局序进度权重 $w_{\text{term}} = \text{clamp}(r_{\text{cur}} / R_{\text{base}},\, 0.35,\, 1.0)$ 与本半庄真实终局零和顺位偏移 `terminal_v_dp[4]` 凸组合并重新零均值中心化（$\sum_{r=0}^3 v_r = 0$），作为离线阶段低方差且与在线整场 GAE 尺度 100% 一致的 `ValueHead` 回归目标。
- **双缓冲流式混洗采样器（`StreamingShardSampler`）**：`v1_sl` 与 `v1_mpo` 采用 Rayon 多线程分块解码 + 后台预取线程双缓冲设计，纯 CPU 模式默认驻留 `65,536` 条混洗样本（开启 `--cuda` 时自动扩容至 `131,072` 条以喂饱大 Batch 吞吐），主机内存峰值严格控制在 **`< 2 GB`**，即便面对数百万局 `.jshard` 语料也不会产生内存膨胀或磁盘 I/O 饥饿。

### 2.2 Stage 1：基础监督学习 (`v1_sl.rs`) 与 $S_3$ 花色置换增广

在每一个非强制决策步上，开启 **6 倍在线随机花色置换增广**（从对称群 $S_3$ 的 6 种万/筒/索排列中等概率采样 $\sigma$，同步置换 `PublicObs.spatial`、`AuxHiddenTargets` 与 46 维动作标签），在 `batch_size = 1024`（生产推荐 `max_steps = 200,000`，累计覆盖约 `2.05 亿` 决策样本）与设备端原位 `EMA(0.9998)` 下联合最小化多任务损失：

$$
\mathcal{L}_{\text{SL}} = \mathcal{L}_{\text{CE}}^{\text{masked}}(\pi_\theta, a^\star) + c_v \cdot \frac{1}{4}\left\| v_{\text{dp},\theta}(s) - v_{\text{target}} \right\|_2^2 + c_{\text{wait}}\Bigl(\mathcal{L}_{\text{BCE}}^{\omega_+=6.0}\bigl(\ell_{\text{wait},\theta}, y_{\text{wait}}\bigr) + 0.5\,\mathcal{L}_{\text{BCE}}\bigl(\ell_{\text{own},\theta}, y_{\text{own}}\bigr)\Bigr)
$$

其中：
- 当样本处于多候选杠选微状态（`at_kan_select == true`）时，前向计算图通过 `global[62]` 硬路由自动将梯度导向独立的 `kan_select_head`，彻底隔离“选杠”与“舍牌”的相反价值极性；
- `AuxHiddenHead` 同时监督三家对手的非振听 `0` 向听有效待牌 $y_{\text{wait}}$（正样本加权 $\omega_+ = 6.0$，推理期严格以 `sigmoid(logit - ln(6.0))` 还原无偏概率）与真实暗手持牌位掩码 $y_{\text{own}}$，为推理期控铳门控与 `janri-search` 136 牌守恒后验采样提供精确先验。

### 2.3 Stage 2：离线 `MPO` 与经验贝叶斯收缩 `AdvHead` (`v1_mpo.rs`)

纯行为克隆（Behavioral Cloning）只能拟合人类牌谱平均策略，难以区分高期望选牌与偶发失误。借鉴离线最大后验策略优化（*MPO*, Abdolmaleki et al., 2018），`v1_mpo`（生产推荐 `max_steps = 50,000`）以冻结的 `v1_sl` 检查点为参考先验 $\pi_{\text{SL}}$，校准动作优势头 `AdvHead` 并执行非参数化指数倾斜（Exponential Tilting）策略投影：

1. **策略加权中心化与经验贝叶斯收缩（Empirical-Bayes Shrinkage）**：
   对于行为策略概率 $\pi_{\text{SL}}(a \mid s)$ 极低的罕见合法动作，离线数据中的经验回报样本极少，直接回归极易产生分布外过估计（OOD Overestimation）。为此定义经验贝叶斯收缩因子（`lambda_shrink` $\lambda_{\text{eb}} = 4 \times 10^{-4}$）：
   $$
   \kappa(s, a) = \frac{\pi_{\text{SL}}(a \mid s)}{\pi_{\text{SL}}(a \mid s) + \lambda_{\text{eb}}}
   $$
   对策略中心化优势施加收缩校正 $A_{\text{eb}}(s, a) = \kappa(s, a)\Bigl(\tilde{A}_\theta(s, a) - \sum_{a'} \pi_{\text{SL}}(a' \mid s)\tilde{A}_\theta(s, a')\Bigr)$：
   - 当某动作是主流候选（如 $\pi_{\text{SL}} = 0.20 \gg 4 \times 10^{-4}$）时，$\kappa \approx 0.998$，优势信号无损保留；
   - 当某动作是极冷门合法动作（如 $\pi_{\text{SL}} = 10^{-5} \ll 4 \times 10^{-4}$）时，$\kappa \approx 0.024$，优势平滑收缩回零均值基准，彻底消除冷门动作的噪声尖峰。
2. **MPO 策略投影 (`beta_mpo = 4.0`)**：
   构造改进目标分布
   $$
   q_{\text{MPO}}(a \mid s) = \frac{\pi_{\text{SL}}(a \mid s)\,\exp\bigl(\beta_{\text{mpo}}\, A_{\text{eb}}(s, a)\bigr)}{\sum_{a' \in \mathcal{A}_{\text{legal}}(s)} \pi_{\text{SL}}(a' \mid s)\,\exp\bigl(\beta_{\text{mpo}}\, A_{\text{eb}}(s, a')\bigr)}, \qquad \beta_{\text{mpo}} = 4.0
   $$
   通过最小化前向相对熵 $D_{\text{KL}}(q_{\text{MPO}}(\cdot \mid s) \parallel \pi_\theta(\cdot \mid s))$ 将优势增益写回 `PolicyHead`，导出离线基座权重 **`janri_v1_offline.safetensors`**。

### 2.4 Stage 3：在线滚动锚点 `KL-PPO` 与置顶考官防退化自博弈 (`v1_ppo.rs`)

在 `janri-arena` 并行内存自博弈池上启动天凤半庄四人同桌在线强化学习（生产推荐 `--num-envs 384 --epochs 1200`，累计约 `460,800` 场半庄）：
- **逐层学习率衰减 `LLRD(0.88)`**：顶层池化与策略头取 `1.5e-5`，Critic 取 `1.2e-4`（`8×` 快速跟踪），骨干网络按深度以 $0.88^{12-l}$ 逐层递减（`InputStem` 为 $0.88^{13}$），保护底层牌理几何特征不被 RL 梯度方差冲毁；
- **4 座复式门控滚动 KL 重锚定（`--magnet-update-interval 50 --magnet-eval-wall-sets 128`）**：若全程将参考锚点 $\pi_{\text{ref}}$ 死锁在初始离线权重上，策略改进到一定幅度后会被固定 KL 拉力锁在局部弹簧平衡点。`v1_ppo` 每隔 `50` 轮在 `128` 组复式牌山（`512` 场半庄）上对当前 `EMA` 与当期锚点执行无偏对测，仅当净胜效用 $\overline{\Delta u} \ge -10^{-4}$ 时滚动推进 $\pi_{\text{ref}} \leftarrow \pi_{\text{EMA}}$（同时保留 `t=0` 离线权重作为独立冻结标尺供周期评测面板打分）；
- **单线程多模型 GPU 合批对手池与可调离线考官保底抽样（`--examiner-floor-prob`）**：`OpponentLeague` 通过共享的 `MultiModelBatchQueue` 与每轮活跃对手分群（`--active-league-cohort 4`）将全部历史对手推理合并为大 Batch GPU 矩阵乘；同时为永久置顶的离线基座 `janri_v1_offline` 赋予可配置保底抽样下限（默认 `--examiner-floor-prob 0.35`，亦可通过 `--examiner-floor-end-prob` 随轮次线性退火），确保即便后期学习者对离线基座胜率超过 `80%`，牌桌上仍有约 `15% ~ 20%` 的对手席位稳定由常规人类风格守门员坐镇，防止自博弈陷入非传递性循环内卷；
- **全状态无损断点续训（`--resume`）与尾段退火**：支持周期原子保存 `master / ema / magnet / AdamW 二阶动量 / 对手联盟胜率表`；最后 `15%` 轮次切换 `0.20×` 学习率与 `EMA(0.9999)`，最终导出 **`janri_v1_ppo.safetensors`** 供 `Janri v2` 零损失热启动。
