# `Janri v2` 多规则 `R-NaD` 与 Model Soup

从单规则基座 `janri_v1_ppo.safetensors` 零损失热启动后，`Janri v2` 进入 **`0.0%` 人类交叉熵权重** 的纯自博弈多规则博弈论后训练阶段（`crates/janri-train/src/v2_rnad.rs`）。本阶段结合了 **桌面一致多规则正则化纳什动力学（Table-Coherent Multi-Ruleset `R-NaD`）**、**二步微动作免双重惩罚回溯机制（Micro-Step Unpenalized Credit Assignment）**、**优先虚拟自我对弈联盟（PFSP League）** 以及 **复式牌山验证的贪心模型汤（Duplicate-Validated Greedy Model Soup）**。

---

## 1. 为什么采用 `0.0%` 人类锚点的正则化纳什动力学 (`R-NaD`)？

在多智能体强化学习自博弈中，虽然在策略损失里长期保留 `5% ~ 20%` 的人类牌谱交叉熵正则（Human SL Anchor）能够抑制策略循环（Cyclic Non-Transitivity），但固定的人类先验锚点同时会引入两方面理论局限：
1. **跨规则效用偏移失真**：人类天凤牌谱是在 `(2, 1, 0, -3)` 重避四效用下产生的。若在 `M-League` `(2.5, 0.5, -0.5, -2.5)` 或 `riichi.dev` OpenSkill `(1.5, 0.5, -0.5, -1.5)` 自博弈时仍约束策略贴近天凤人类分布，模型在 All-Last 与高打点对攻中会受到额外的“伪避四拉力”；
2. **限制博弈均衡上限**：人类牌手在多副露换听读牌、弃和兜牌精细度与赤宝牌迷彩上存在固有认知偏差。

借鉴 *DeepNash*（Perolat et al., *Science*, 2022）在不完美信息军棋博弈中验证的 **`R-NaD`（Regularized Nash Dynamics）** 框架，`Janri v2` 采用纯粹基于博弈论不动点迭代的收敛路径：
- **零静态人类监督损失（`human_ce_weight = 0.0`）**；
- 引入随世代演进的博弈论磁铁策略序列（Magnet Policies）$\pi_{\text{reg}}^{(0)}, \pi_{\text{reg}}^{(1)}, \dots, \pi_{\text{reg}}^{(K)}$，其中第一代磁铁 $\pi_{\text{reg}}^{(0)}$ 即为零损失热启动点 `janri_v1_ppo`；
- 在第 $k$ 代动力学内，将原四人零和博弈的奖励函数通过磁铁相对熵进行正则化凸化，使动力学唯一吸引向第 $k$ 代熵正则化纳什不动点 $\pi^{\star,(k)}$；当策略充分收敛后，将平滑 `EMA` 模型晋升为下一代磁铁 $\pi_{\text{reg}}^{(k+1)} \leftarrow \pi_{\text{EMA}}^{(k)}$，逐代逼近无偏纳什均衡！

---

## 2. 桌面一致多规则采样 (Table-Coherent Multi-Ruleset Sampling)

在 `janri-arena` 的并行自博弈环境中，每一桌新开启的对局首先从多规则分布 $\mathcal{D}_{\text{rules}}$ 中抽取一套完整配置 `RulesetConfig`（涵盖 `tenhou-hanchan`、`riichi-dev-openskill`、`mahjong-soul`、`m-league`，以及可选的连续顺位效用单纯形插值项 `dirichlet`）：

- **桌面规则与对称零和结算一致性（Table Coherence）**：同一张麻将桌上的四个席位与终局顺位结算默认共享 100% 相同的规则配置 `rules` 与顺位权重 $\Delta w$（`--exploiter-prob 0.0`，确保四家博弈目标严格对称零和；亦支持按需开启可选的极端条件扰动陪练参数 `--exploiter-prob`）；
- **默认全平台课程配比**：内置 `RulesetMixConfig::v2_multi_ruleset()` 默认覆盖 **天凤 `30%` / `riichi.dev` OpenSkill `25%` / 雀魂 `15%` / `M-League` `20%` / `Dirichlet` 连续零和单纯形 `10%`**；
- **微批异构并行（Cross-Table Batch Heterogeneity）**：GPU Micro-Batcher 在同一轮 `B = 1024` 前向/训练批次中自由混合来自不同桌面的不同 `(PublicObs, Δw)` 样本，令 `AdaRMSNorm(x, Δw)` 在每个梯度更新步同时接收到全部规则集的对比梯度，实现平滑零干扰的多任务收敛。

---

## 3. 针对麻将微状态的领域适配：微步无损胜负 GAE 与局部解析磁铁 KL 锚定 (`is_micro_followup`)

在标准单步 `R-NaD` 中，智能体在状态 $s_t$ 执行动作 $a_t$ 时，朴素实现往往将磁铁 KL 惩罚作为负向步奖励 $r_{\text{reg}, t} = -\eta_{\text{rnad}} \ln \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{reg}}(a_t \mid s_t)}$ 混入环境回报并沿轨迹反向累加：

$$
\tilde{r}_t = r_t + r_{\text{reg}, t}
$$

然而，在 `Janri` 的 46 维规范动作空间与六阶段状态机中：
- 普通摸牌后平切仅需 **1 个时间步**（`SelfTurn` 直接打出 `0..=36`）；
- **宣布立直**需要 **2 个回合内微步**：第 $t$ 步在 `SelfTurn` 选择 `37: Reach`，紧接着第 $t+1$ 步在 `DecisionPhase::ReachDiscard`（`is_micro_followup == true`）选择具体宣言牌 `0..=36`；
- **吃/碰副露**需要 **2 个回合内微步**：第 $t$ 步在 `Claim` 选择 `38..=40: Chi` 或 `41: Pon`，紧接着第 $t+1$ 步在 `DecisionPhase::MeldDiscard`（`is_micro_followup == true`，受 `KyokuState::kuikae_forbidden` 食替掩码约束）打出副露后舍牌 `0..=36`；
- **多候选暗杠/加杠**同样需要 **2 个回合内微步**：第 $t$ 步在 `SelfTurn` 选择 `42: Kan`，紧接着第 $t+1$ 步在 `DecisionPhase::KanSelect`（`is_micro_followup == true`）通过 `kan_select_head` 选择杠牌 `0..=33`；
- 此外，当某一步玩家仅存在唯一合法动作（`legal_mask.count_ones() == 1`，如立直后自动摸切或唯一合法宣言牌）时，属于无自由度强制步（`is_forced == true`）。

### 3.1 为什么跨步反向累加 `r_reg` 会造成“双重 KL 惩罚偏差”？
如果将磁铁 KL 惩罚 $r_{\text{reg}}$ 写入 TD/GAE 回报跨步反向传播，或者在回合内微步之间施加折扣 $\gamma < 1, \lambda < 1$：
1. 二步复合动作（`Reach -> ReachDiscard`、`Chi/Pon -> MeldDiscard`、`Kan -> KanSelect`）相比单步平切多经历了一次 $\gamma$ 价值衰减与一次 GAE $\lambda$ 截断，人为压低了立直、鸣牌和开杠的远期价值回传；
2. 更致命的是，第 $t+1$ 步微状态（如 `ReachDiscard` 或 `MeldDiscard`）产生的负向正则项 $r_{\text{reg}, t+1}$ 会通过跨步价值回溯反向叠加到第 $t$ 步的触发动作（`Reach` / `Chi` / `Pon` / `Kan`）的 Q 值上，使第 $t$ 步同时承受自身局部 KL 与下一步回传 KL 的**双重惩罚**，导致训练出的 AI 系统性压低立直率、副露率与多选开杠率；
3. 反之，如果为了避开双重惩罚而粗暴关闭第 $t+1$ 步微状态自身的局部 KL 正则，那么 `ReachDiscard`、`MeldDiscard` 与 `KanSelect` 在策略更新时将失去磁铁锚定，极易在低频分支上发生策略坍缩！

### 3.2 `Janri v2` 的跨步纯胜负 GAE 与全非强制状态局部解析 KL 法则
`v2_rnad.rs` 与 C++ `janri_torch_train_rl_step` 通过严格解耦 **跨步信用分配（Cross-Step GAE）** 与 **状态内局部磁铁锚定（Per-State Local Analytical KL）**，同时解决了上述两难问题：

```mermaid
flowchart TD
    S3["Step t+2：下一物理巡目
非后续微步 · 非强制状态施加局部磁铁 KL"]
    S2["Step t+1：回合内后续微步 (ReachDiscard / MeldDiscard / KanSelect)
微步标志开启 · 非强制状态独立施加局部磁铁 KL"]
    S1["Step t：复合动作触发步 (Reach / Chi / Pon / Kan)
非后续微步 · 非强制状态独立施加局部磁铁 KL"]

    S3 -- "回传纯胜负混合价值 V(t+2)
γ = 1.0, λ = 0.95, 跨步正则回报恒为 0" --> S2
    S2 -- "微步无损透传: γ = 1.0, λ = 1.0, 跨步正则回报恒为 0
中间步估值 V(t+1) 正负代数相消，彻底消除双重 KL 惩罚" --> S1
```

1. **跨步纯胜负无偏 GAE 与零跨步 `r_reg` 反向累加（微步/强制步 $\gamma_t = 1.0,\; \lambda_t = 1.0$）**：
   双头混合价值 $V_{\text{mix}}(s_t) = (1 - \alpha_t)V_{\text{public}}(s_t) + \alpha_t V_{\text{oracle}}(s_t)$（$\alpha_0 = 0.5 \to 0.2$）严格仅回归纯粹的终局零和顺位效用 $\langle w, v_{\text{dp}}^{\text{term}}\rangle$，**跨步 GAE 反向递推中 `r_reg` 累加恒为零**（绝不把恒为非正数的磁铁 KL 混入跨步 TD 回报）。当跨越回合内后续微步（`Reach -> ReachDiscard`、`Chi/Pon -> MeldDiscard`、`Kan -> KanSelect`，即下一状态 `is_micro_followup == true`）以及强制步（`is_forced == true`）时，强制令 **$\gamma_t = 1.0,\; \lambda_t = 1.0$**，使中间微状态的价值估计 $V_{\text{mix}}(s_{t+1})$ 在相邻差分中精确正负抵消，第 $t$ 步的 `Chi / Pon / Reach / Kan` 仅由真实终局胜负效用评估，彻底免除跨步双重 KL 惩罚！
2. **全非强制状态局部解析磁铁 KL 锚定 (`is_kl_active = !is_forced`)**：
   向当期磁铁策略 $\pi_{\text{reg}}^{(k)}$ 的正则化在每个具有决策自由度的状态上独立以**局部全分布解析相对熵**施加，激活条件严格定义为 `is_kl_active = !is_forced`（即 `legal_mask.count_ones() >= 2`）：
   $$
   \mathcal{L}_{\text{RL}} = \mathcal{L}_{\text{PPO-Clip}}(\hat{A}_t) + \eta_{\text{eff}} \cdot \overline{D}_{\text{KL}}^{\text{active}}(\pi_\theta \parallel \pi_{\text{reg}}^{(k)}) + \mathcal{L}_{V_{\text{pub}}} + \mathbb{I}_{\text{ora}}\mathcal{L}_{V_{\text{ora}}} + \mathcal{L}_{V_{\text{table}}} + 0.10\,\mathcal{L}_{\text{HL-Gauss}} + 0.25\,\mathcal{L}_{\text{Adv}} + 0.05\,\mathcal{L}_{\text{Aux}}^{\text{online}} - c_{\text{ent}}\,\mathcal{H}^{\text{active}}(\pi_\theta)
   $$
   其中 $\overline{D}_{\text{KL}}^{\text{active}}(\pi_\theta \parallel \pi_{\text{reg}}^{(k)}) = \frac{\sum_t \mathbb{I}[\neg\text{is\_forced}_t]\, D_{\text{KL}}(\pi_\theta(\cdot \mid s_t) \parallel \pi_{\text{reg}}^{(k)}(\cdot \mid s_t))}{\max(1,\, \sum_t \mathbb{I}[\neg\text{is\_forced}_t])}$：
   - 由于局部解析 KL 仅对当前状态 $s_t$ 自身的策略分布 $\pi_\theta(\cdot \mid s_t)$ 求梯度而不反向注入前一步的 GAE 回报：一方面第 $t$ 步触发 `Chi / Pon / Reach / Kan` 不会受到第 $t+1$ 步 KL 的跨步叠加惩罚；另一方面所有非强制的 `ReachDiscard`（多听牌宣言选择）、`MeldDiscard`（副露后切牌选择）与 `KanSelect`（多杠牌选择）自身依然保持对磁铁策略 $\pi_{\text{reg}}^{(k)}$ 的稳固局部锚定！
   - 立直后自动摸切等强制步（`is_forced == true`）既不计入策略/KL 损失，也在 Critic 损失中自动降权至 `0.25x`，把价值网络容量集中于活跃决策局面；
   - 利用训练期已加载的零牌山剧透 `HandsOnlyOracleObs` 同步施加 `0.05` 权重的在线 `AuxHiddenHead`（待牌 + 三家暗手持牌）防遗忘 BCE 监督，确保长程自博弈后 `janri-search` 的后验读牌校准度依然锐利。
3. **跨规则确定性物理尺度对齐 ($\text{rms}(w)$) 与不动点梯度收敛**：
   在单规则 PPO 中常见的“除以每轮动态残差标准差 $\text{std}(\hat{A})$”会把趋近纳什均衡时自然衰减的微小优势波动 $\Delta Q \to 0$ 重新放大至单位方差 `1.0`，打破策略优势与磁铁相对熵 $\eta_{\text{rnad}} D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{reg}}^{(k)})$ 之间的不动点力学平衡。因此，`Janri v2` 在 `v2_rnad.rs`（以及 C++ 三价值头与 `AdvHead` 的标量效用均方误差项）中**严禁除以动态残差方差**，而是用每条样本所属赛制权重向量 $w$ 的确定性理论均方根常数做无量纲物理尺度对齐（仅做活跃步批次均值归零）：
   $$
   \text{rms}(w) = \sqrt{\frac{1}{4}\sum_{r=0}^3 w_r^2}, \qquad \hat{A}_t^{\text{aligned}} = \frac{\hat{A}_t}{\text{rms}(w_t)} - \overline{\left(\frac{\hat{A}}{\text{rms}(w)}\right)}_{\text{active}}
   $$
   其中天凤 $\text{rms}(w) \approx 1.871$、雀魂 $\approx 1.773$、`M-League` $\approx 1.803$、`OpenSkill` $\approx 1.118$。该变换既保证当 $\Delta Q \to 0$ 时策略梯度真实衰减并锁死在 `R-NaD` 不动点上，又令单一 `--eta-rnad 0.018` 在全部四套平台规则及 Dirichlet 随机权重上施加 100% 一致的物理正则力度！
4. **跨小局四家双零和 `TableValueHead` ($V_{\text{table}}$) 软截断引导与按局等权监督**：
   在开局 `warmup_critic_epochs`（生产推荐 `4` 轮，CLI 缺省 `3` 轮）预热完成后，每当轨迹跨越小局洗牌边界（`step[t].kyoku_seq != step[t+1].kyoku_seq`），系统对下一局局首记分牌同步评估四家 `TableValueHead` 并投影至四家双零和子空间，以默认 `--kyoku-bootstrap-mix 0.70`（`70%` 双零和 $V_{\text{table}}$ + `30%` 下游真实 TD($\lambda$) 回报）软截断跨局递推（削减 `91%` 后续配牌随机噪声且保留 `30%` 真实终局锚点）；同时 `TableValueHead` 与 `51`-bin `HL-Gauss` 严格按单局逆步数权重 $1/K$ 等权聚合损失，彻底消除立直后自动摸切快进导致的步数存活偏差。
5. **自适应策略熵下限护栏 (`--entropy-floor 0.26`) 与双锚点多赛制 `AIVAT` 磁铁晋升门控**：
   - 实时跟踪活跃决策步策略熵 EMA：一旦策略熵低于 `0.26` nats，自动按缺口比例温和上调当步有效 $\eta_{\text{eff}}$（最高 `2.0x`）并同步激活最高 `0.015` 权重的直接策略熵奖励项 $c_{\text{ent}}\,\mathcal{H}^{\text{active}}(\pi_\theta)$，彻底防止数百万局长程无人值守自博弈中的策略过早硬化坍缩；
   - 每隔 `magnet_update_interval`（生产推荐 `120` 轮，CLI 缺省 `25` 轮）准备晋升新一代纳什磁铁 $\pi_{\text{reg}}^{(k+1)}$ 前，自动在课程内各活跃赛制的 4 座对称复式牌山上运行 **双锚点 13 张配牌四手轮换无偏 `AIVAT`** 门控校验（同时对当前滚动磁铁 $\pi_{\text{reg}}^{(k)}$ 与初始热启动/固定基准锚点 $\pi^{(0)}$ 检验跨赛制加权净胜效用 $\overline{\Delta u}_{\text{AIVAT}} \ge -10^{-4}$），从物理上阻断任何非传递性循环漂移污染磁铁序列。

---

## 4. PFSP 历史对手联盟与 `EMA(0.9999)` 贪心模型汤 (`soup.rs`)

### 4.1 多模型 GPU 合批 PFSP 历史联盟与过渡种子退役机制 (`OpponentLeague`)
这里需注意区分 **“损失函数零人类锚点”** 与 **“桌面自博弈对手池”** 两个正交概念：`--human-ce-weight 0.0` 指在策略梯度更新中**彻底移除人类牌谱交叉熵辅助损失**，使学习者不再向人类牌谱中的次优俗手妥协；而在自博弈采样端，借鉴 *AlphaStar*（Vinyals et al., *Nature*, 2019）的联盟训练机制，为防止四人非完美信息博弈出现非传递性循环克制（石头剪刀布效应），`janri-arena` 维护一个支持 GPU 动态微批聚合的内存历史检查点联盟池（`league.rs`，默认容量 `24` 个快照）：
- **单线程多模型 GPU 合批与每轮活跃分群（`MultiModelBatchQueue` + `--active-league-cohort 4`）**：联盟池内所有在役历史快照共享单一后台批推理工作线程，按模型指针自动聚合并发请求执行 `BF16` `forward_batch`；同时每轮开头按 PFSP 权重无放回抽取 `4` 个活跃历史快照（过渡期内含热启动种子）组成当轮陪练团，既保留跨轮次 24 快照的完整博弈多样性，又消除了 `Batch = 1` 的锁竞争与批尺寸碎片化；
- **席位采样与困难度优先权重**：按席位独立采样（默认学习者席位概率 `pfsp_self_play_prob = 0.75`，且每桌利用无东家偏置的随机置换保证至少 `min_learner_seats = 1` 个学习者席位）；非学习者席位从当轮活跃池中按优先虚拟自我对弈（PFSP）困难度幂次权重抽取（设 $p_i = \text{win\_score\_ema}_i \in [0, 1]$ 为当前学习者对该快照的成对胜率 EMA，幂次 `pfsp_power = 2.0`）：
  $$
  w_{\text{PFSP}}(i) = \bigl(\text{clamp}(1 - p_i,\; 0.05,\; 0.98)\bigr)^{2}
  $$
- **热启动种子过渡扶手与到期物理退役（`--examiner-retire-epochs 120`）**：
  - 从 `janri_v1_ppo` 热启动训练 `Janri v2` 时，**不引入较弱的离线人类监督模型**，仅将起跑点这颗在线模型 `janri_v1_ppo` 注册为开局过渡陪练种子：在前 `120` 轮过渡期内免受容量淘汰，并将其保底抽样率从 `0.25` 线性退火至 `0.0`，防止开局新侧支与 Critic 刚解冻时对手池过于单一；
  - 一旦满 `120` 轮（且池内已积累至少 `active_league_cohort = 4` 枚纯 `v2` 历史快照），训练器立即调用 `retire_examiners()` 将该初始 `v1` 种子**从对手池物理移除并释放显存**，此后直至收官全程均为 **100% 纯 `Janri v2` 跨纪元历史快照自博弈**（若采用无 `--warm-start` 的从零直训模式，则开局即无过渡种子；底层共享的 `OpponentLeague` 仅在第一代单规则 `train-v1-ppo` 中才开启不退役的常驻考官保底模式）；
- **分层纪元里程碑保留、新快照 `32` 场保护期与最高胜率冗余淘汰**：当联盟达到容量上限（默认 `24`）时，淘汰选择器绝不采用会遗忘早期战术的朴素 FIFO，而是锚定最多 `4` 个均匀跨度的历史纪元里程碑快照（及尚未到期退役的过渡种子）、为刚入池未满 `32` 场对局的新快照提供公平评估保护期，并在其余成熟快照中优先淘汰 **`win_score_ema` 最高（已被学习者彻底击穿、陪练价值最低）** 的冗余快照。

### 4.2 尾段退火与复式验证贪心模型汤 (Duplicate-Validated Greedy Model Soup)
在 `R-NaD` 训练的**最后 `15%` 步数（Tail Cooldown Phase）**：
1. 学习率按余弦曲线平滑退火至基础学习率的 **`0.20x`**（例如顶层骨干与策略头从 `1.5e-5` 降至 `3.0e-6`）；
2. 指数移动平均衰减率从常规期的 `ema_decay = 0.9995` 提升至超长平滑窗口 **`ema_decay = 0.9999`**，并在尾段轨迹上按 `--tail-save-interval`（默认每 `25` 轮，含首轮与末轮，且由 `--max-tail-checkpoints 24` 自动执行最小间隔内点稀疏化封顶，防止超长训练占满磁盘）保存一组处于同一局部极小值盆地（Same Loss Basin）的候选检查点 $\{\theta_1, \theta_2, \dots, \theta_M\}$。
3. **流式贪心模型汤融合 (`janri soup`)**：
   借鉴 *Model Soups*（Wortsman et al., *ICML*, 2022）在平坦损失盆地内对多检查点求参数平均的思想，并针对多智能体博弈将录取准则从静态验证集交叉熵替换为 **4 座对称复式牌山（4-Seat Symmetric Duplicate）跨规则总净胜效用 $\overline{\Delta u}$**（按需从磁盘流式读取并以 `FP64` 精确累加参数，常驻 RAM `< 300 MB`，默认通过 `--max-candidates 16` 控制最大精选候选数防多重比较过拟合）：
   - 按单模型复式评测得分降序排列候选集，以第一名 $\theta_{(1)}$ 初始化模型汤 $\mathcal{S} = \{\theta_{(1)}\}$；
   - 依次尝试将下一个候选 $\theta_{(j)}$ 以均匀权重并入参数算术平均 $\bar{\theta}_{\mathcal{S} \cup \{\theta_{(j)}\}} = \frac{1}{|\mathcal{S}|+1}\sum_{\theta \in \mathcal{S} \cup \{\theta_{(j)}\}} \theta$（得益于全网 **Zero-BatchNorm** 与零初始化 `AdaRMSNorm` 线性仿射结构，参数空间凸组合无需重算任何批统计量！）；
   - 当且仅当并入后在保留复式验证种子集上的多规则平均顺位效用严格提升（$\overline{\Delta u}_{\text{new}} > \overline{\Delta u}_{\text{cur}}$）时保留该检查点，最终默认剥离 `v2.oracle_critic.*` 导出旗舰推理权重 **`janri_v2_soup.safetensors`**。
