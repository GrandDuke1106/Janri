# 核心超参数规范总表 (Hyperparameter Specification)

本页汇总 `Janri v1` 与 `Janri v2` 在架构定义、基础监督学习、离线 `MPO`、在线 `KL-PPO` / 多规则 `R-NaD` 后训练以及盲后验搜索中锁定的全部生产级超参数。所有参数均在单卡高吞吐混合精度（`BF16` 计算 + `FP32` 主权重与归约）环境下经过严格数值稳定性验证。

---

## 1. 骨干网络与混合精度算术规格 (`janri-nn`)

| 参数名称 | 锁定取值 | 设计说明与精度规范 |
| :--- | :---: | :--- |
| `spatial_in_channels` (`PublicObs`) | `96` (`[96, 34]`) + `v2_spatial` `[24, 34]` | 34 种牌空间等变特征通道（`v2_spatial` 接入零初始化 `V2ExtraStem`） |
| `global_in_dim` (`PublicObs`) | `64` (`[64]`) + `v2_global` `[32]` + `table_obs` `[48]` | 全局场况、多尺度 `tanh` 分差、跨局 Laplace 收缩风格统计与无手牌 `V_table` 场况 |
| `event_history` (`v2` `EventHistory`) | `MAX_EVENTS = 128`, `d_event = 192`, `2` 层 `3` 头 (`head_dim = 64`) | 严格 $S_3$ 花色等变原子事件流因果自注意力（`3 × 64`）+ `35 <- L` 零初始化门控交叉注意力（`5 × 64`） |
| `oracle_in_shape` (`HandsOnlyOracleObs`) | `[24, 34]` + `[24]` | 仅训练期双头 Critic $V_{\text{oracle}}$ 使用，编译期隔绝 `Wall` |
| `num_layers` ($L$) | `12` | 混合等变残差层（`SuitCleanConv` + `35×35 Attn` + `SwiGLU`） |
| `d_model` | `320` | 主干 Token 嵌入维度（序列总长度 `35 = 34 Tiles + 1 CLS`） |
| `num_heads` / `head_dim` | `5` / `64` | $5 \times 64 = 320$，启用逐头 `QK-RMSNorm` 与牌图拓扑偏置 |
| `suit_conv_kernel` ($k$) | `5` (`padding = 2`) | 三花色物理隔离共享卷积核，字牌采用等变 `HonorMixer` |
| `ffn_dim` (`SwiGLU`) | `896` | 无偏置门控前馈中间维度 |
| `multi_query_pool_dim` | `1024` | 桌面全局多查询汇聚特征维度 |
| `norm_type` | `Pre-RMSNorm` / `AdaRMSNorm` | **全网 Zero-BatchNorm**，`rms_eps = 1e-6`，配 `LayerScale`（初始值 **`0.1`**） |
| `num_actions` | `46` (`0..=45`) | 含单赤五排他掩码与 `at_kan_select` 独立 `kan_select_head` 路由 |
| `compute_dtype` / `save_dtype` | `BF16` 计算 / **默认无损 `FP32` 存储** | `--cuda --bf16` 下线性层/卷积/注意力矩阵乘用 `BF16`，`RMSNorm`、Masked Softmax、零和 `v_dp`、损失与 AdamW 主权重用 `FP32`；`.safetensors` 默认保存**无损 `FP32`**（保留 `EMA(0.9999)` 尾数供 Model Soup 融合，可选 `--save-bf16` 导出半体积部署权重） |

---

## 2. 基础监督学习 (`Foundation SL`) 超参数

适用于 `v1_sl.rs`（从 `.jshard` 分片预训练 `Janri v1` 主干与四头基础表征）：

| 超参数名称 | 生产级推荐取值 | 作用范围与细节 |
| :--- | :---: | :--- |
| `batch_size` / `max_steps` | **`1024` / `200,000` 步** | 累计训练约 `2.05 亿` 个非强制决策步样本（`warmup_steps = 6,000`） |
| `optimizer` | `AdamW` | 全阶段统一 **`betas = (0.9, 0.999)`**（$\beta_1 = 0.9,\; \beta_2 = 0.999,\; \epsilon = 10^{-8}$） |
| `peak_lr` $\to$ `min_lr` | **`6e-4` $\to$ `6e-5`** | 线性 Warmup（前 `3%` 步）后接单周期余弦退火（Cosine Annealing） |
| `weight_decay` (2D Matrices) | **`0.05`** | **严格仅作用于二维权重矩阵**（Linear / Conv 核权重） |
| `weight_decay` (1D Params) | **`0.0`** | `RMSNorm`、`LayerScale`、图结构偏置与所有一维向量免权重衰减 |
| `grad_clip_norm` | `1.0` | 全局 L2 梯度范数裁剪 |
| `suit_perm_augmentation` | `$S_3$ (6×)` | 在线等概率随机采样 6 种万/筒/索置换同步变换空间张量与动作标签 |
| `wait_pos_weight` ($\omega_+$) | **`6.0`** | `AuxHiddenHead` 听牌正样本加权；**推理期严格执行 `sigmoid(logit - ln(6.0))` 去偏** |
| `ema_decay` | **`0.9998`** | 监督预训练阶段长周期指数移动平均权重 |

---

## 3. 离线 `MPO` 与经验贝叶斯收缩 `AdvHead` 超参数

适用于 `v1_mpo.rs`（产出离线基座 `janri_v1_offline.safetensors`）：

| 超参数名称 | 生产级推荐取值 | 数学机制说明 |
| :--- | :---: | :--- |
| `batch_size` / `max_steps` | **`1024` / `50,000` 步** | `peak_lr = 1.5e-4 -> 3e-5`（`warmup_steps = 1,500`，`LLRD = 0.88`，`ema_decay = 0.9995`） |
| `optimizer` | `AdamW` | **`betas = (0.9, 0.999)`**（$\beta_1 = 0.9,\; \beta_2 = 0.999,\; \epsilon = 10^{-8}$） |
| `beta_mpo` ($\beta_{\text{mpo}}$) | **`4.0`** | 非参数化指数策略倾斜逆温度 $q(a \mid s) \propto \pi_{\text{SL}}(a \mid s)\exp(\beta_{\text{mpo}} A_{\text{eb}}(s,a))$ |
| `adv_centering` | 策略加权零均值 | 强制满足 $\sum_{a \in \mathcal{A}_{\text{legal}}} \pi(a \mid s) A(s, a) \equiv 0$ |
| `lambda_shrink` ($\lambda_{\text{eb}}$) | **`4e-4`** | 经验贝叶斯向零收缩因子 $\kappa(s,a) = \frac{\pi(a \mid s)}{\pi(a \mid s) + 4 \times 10^{-4}}$，抑制极低频动作 OOD 过估计 |

---

## 4. 在线强化学习超参数 (`v1 KL-PPO` & `v2 Multi-Ruleset R-NaD`)

适用于 `v1_ppo.rs`（产出 `janri_v1_ppo.safetensors`）与 `v2_rnad.rs`（产出 `janri_v2_rnad.safetensors` 及 `janri_v2_soup.safetensors`）：

| 超参数名称 | 锁定取值 | 工程与博弈动力学说明 |
| :--- | :---: | :--- |
| `batch_size` | **`1024`** | 跨并行牌桌混洗采样时间步小批次 |
| `games_per_epoch` × `epochs` | **`384 × 1,200` (`v1`) / `512 × 6,000` (`v2`)** | 生产级训练规模：`v1 KL-PPO` 约 **`460,800`** 场天凤半庄；`v2 R-NaD` 约 **`3,072,000`** 场多规则半庄（CLI `--num-envs` 指定每轮生成局数，内部并发桌池上限 `512`） |
| `optimizer` | `AdamW` | **`betas = (0.9, 0.999)`**，维护逐参数独立步数计数器 `param_step[i]` |
| `warmup_critic_epochs` (`v2`) | **`4`（CLI 缺省 `3`，从零直训自动置 `0`）** | 从 `v1` 热启动时前 `4` 轮冻结 Actor 主干与策略头，零干扰预热零初始化残差 `V_oracle` 与无手牌势函数 `V_table` |
| `lr_top_backbone` | **`1.5e-5`** | 顶层池化汇聚模块 `MultiQueryPool` (`pool.*`) 基准学习率（衰减指数 `0`，倍率 `1.0`） |
| `llrd_decay` | **`0.88`** | 逐层学习率衰减：汇聚池 `Pool = 1.0`（$0.88^0$），骨干第 $l \in \{0..11\}$ 层 `blocks.{l}` 为 **$0.88^{12 - l}$** 倍，`InputStem` (`stem.*`) 为 **$0.88^{13}$** 倍，精细保护底层牌理几何卷积 |
| `lr_policy` / `v2_side_lr_mult` | **`1.5e-5` / `3.5x` (`5.25e-5`)** | 已有 `PolicyHead` 为 `1.0x`；新接入零初始化 `v2` 侧支（`V2ExtraStem`、`EventHistory`、`AdaRMSNorm`、等变残差头）默认 `3.5x` 倍率快速破除对称性 |
| `lr_critic` | **`1.2e-4`** | `ValueHead`（含 `V_public`、`V_oracle`、`TableValueHead`、`51`-bin `HL-Gauss`）、`AdvHead` 与 `AuxHiddenHead` 学习率（Critic $8\times$ 快速跟踪策略演化） |
| `wd_backbone_and_policy` | **`0.0`** | **RL 阶段主干与策略头零权重衰减**！防止 L2 权重衰减破坏零损失热启动特征或将策略参数盲目拉向原点 |
| `wd_value_adv_aux` | **`1e-4`** | 仅对 `ValueHead`、`AdvHead`、`AuxHiddenHead` 及 `v2` 的 `TableValueHead`、`HL-Gauss`、`OracleCritic` 二维非零门控矩阵施加轻微正则防过拟合 |
| `discount_gamma` ($\gamma_t$) | **`1.0`** | 终局顺位零和博弈无时间折扣（含微步 $\gamma_t = 1.0$） |
| `gae_lambda` ($\lambda_{\text{gae}}$) | **`0.95`** | 常规巡目间纯胜负 GAE 迹衰减（跨步零 `r_reg` 累加）；**跨越后续微步 (`is_micro_followup`) 或强制步时强制置 $\lambda_t = 1.0$** |
| `clip_eps` ($\epsilon_{\text{clip}}$) | **`0.18`** | 近端重要性采样比率裁剪区间 $[0.82, 1.18]$ |
| `beta_kl` / `eta_rnad` / `entropy_floor` | **`0.015` (`v1`) / `0.018` (`v2`, 配 $\text{rms}(w)$ 物理尺度对齐), `0.26` nats** | `v2` 优势按确定性常数 $\text{rms}(w)$ 对齐而不除以动态残差 `std`（保证 $\Delta Q \to 0$ 不动点收敛与跨赛制等强度正则）；策略熵低于 `0.26` nats 时激活自适应熵护栏 |
| `kyoku_bootstrap_mix` / `exploiter_cond_prob` (`v2`) | **`0.70` / `0.0`** | 跨小局边界以 `70%` 四家双零和 $V_{\text{table}}$ + `30%` 下游真实 TD($\lambda$) 回报软截断；默认 `0.0` 保持全桌四家对称同规则零和博弈 |
| `human_anchor_ce_weight` (`v2`) | **`0.0` (`0.0%`)** | **`Janri v2` 零人类牌谱交叉熵权重**，纯博弈论不动点驱动 |
| `dual_critic_alpha` ($\alpha_t$, `v2`) | **`0.5` $\to$ `0.2`** | $V_{\text{mix}} = (1-\alpha_t)V_{\text{public}} + \alpha_t V_{\text{oracle}}$ 从 `0.5` 线性退火至 `0.2` |
| `pfsp_league_ratio` | **`0.45` (`v1`) / `0.25` (`v2`)** | 学习者席位概率分别为 `55%` (`v1`) 与 `75%` (`v2`)；非学习者席位走共享单线程 `MultiModelBatchQueue` GPU 合批推理 |
| `examiner_floor_prob` / `examiner_retire_epochs` | **`0.35` 常驻 (`v1`) / `0.20 -> 0.05` 或第 `120` 轮退役 (`v2`)** | `v1 KL-PPO` 常驻保留 `35%` 离线基座考官防遗忘；`v2 R-NaD` 支持长尾保留 `20% -> 5%` 初始在线种子陪练（`--no-examiner-retire`）或在过渡期后物理退役 |
| `active_league_cohort` / `league_snapshot_interval` | **`4` 个活跃分群 / 每 `10` (`v1`) 或 `30` (`v2`) 轮入池** | 每轮从上限 `24` 枚的分层历史联盟中按 PFSP 无放回激活 `4` 个历史快照集中陪练，大幅提升对手模型 GPU 微批尺寸 |
| `magnet_update_interval` / `wall_sets` | **`50` 轮 × `128` 簇 (`v1`) / `120` 轮 × 每赛制 `1250` 簇双门控 (`v2`)** | `v2` 生产级每次在四活跃赛制各跑 `5,000` 场（合计 **`20,000` 场 `AIVAT`**），同时对上一代滚动磁铁与初始 `t=0` 锚点通过双门控不退化检验（$\overline{\Delta u}_{\text{AIVAT}} \ge -10^{-4}$）后晋升 |
| `ema_decay` (Main Phase) | **`0.999` (`v1`) / `0.9995` (`v2`)** | 常规在线自博弈期 EMA 平滑系数（`v2` 采用 `0.9995` 稳态半衰期生成候选磁铁与评测权重） |
| `tail_cooldown_fraction` / `tail_save_interval` | **最后 `15%` 步数，每 `25` 轮存盘（上限 `24` 枚）** | 余弦退火将全网各组学习率同步降至 **`0.20x`**，同时将 EMA 提升至 **`ema_decay = 0.9999`**，每 `25` 轮（含首尾轮，最多保留 `24` 枚均匀跨度快照）保存无损 `FP32` 候选供 `janri soup --max-candidates 16` 流式融合 |

---

## 5. 选择性盲后验搜索超参数 (`janri-search`)

| 参数名称 | 默认推荐值 | 适用范围与行为 |
| :--- | :---: | :--- |
| `max_skip_top1_prob` / `min_entropy_nats` / `top2_prob_gap_max` | **`0.85` / `0.85` / `0.22`** | 除 `MinogashiCheck` 外，$\pi(a_{(1)}) \ge 0.85$ 直接快跳免搜；否则在策略熵 $\ge 0.85\text{ nats}$、Top-2 概率差 $\le 0.22$ 或 All-Last `8000` 点胶着区按需激活搜索 |
| `num_worlds` ($M$) | **`32`** (CLI 竞技推荐 `32 ~ 48`) | 满足 136 张牌与 3 赤五严格守恒 + 去偏 `AuxHiddenHead` 后验采样世界数 |
| `gibbs_sweeps` | `2` (`--search-gibbs-sweeps`) | 序列重要性分配后的牌池成对交换 Gibbs 精化轮数 |
| `horizon_decisions` | **`8` 步 (`1.5 ~ 2` 巡)** | **100% `PublicObs`-only 严格盲推演**（零策略融合），终局叶节点调用精确顺位算术结算 |
| `top_k_candidates` ($K$) | `4` (`--search-top-k`, + `HORA`/`PASS`/`REACH`) | 根节点按 `PolicyHead` 对数概率进入多世界推演的最高评分合法动作数（若 `HORA`、`PASS` 或 `REACH` 合法则始终并入） |
| `prior_utility_blend` | `0.15` (`--search-prior-blend`) | 盲推演平均叶节点效用叠加根节点 `AdvHead` 先验优势的决胜融合系数 |
