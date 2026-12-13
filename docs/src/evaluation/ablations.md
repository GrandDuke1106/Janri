# 架构不变量验证与推理期消融评测 (Design Invariants & Inference Ablations)

本章将 `Janri` 的核心领域工程适配分为两部分记录：
1. **结构与博弈不变量设计动机及单元测试验证**：无需重训残缺骨干网络，直接通过代数对称性、Rust 类型系统与 `cargo test` 确定性测试锁定的五项工程性质；
2. **零重训推理与后处理消融评测矩阵**：在 `Janri v2` 主训练完成后，无需额外耗费算力从头重训降级模型，即可直接使用 `janri eval-duplicate` 在 4 座对称复式牌山上实测对比的三组推理/融合机制。

---

## 1. 核心领域工程设计与 `cargo test` 已验证不变量

### 1.1 物理级 $S_3$ 花色置换等变性与边界隔离 (`SuitCleanConv` + `HonorMixer`)
- **设计动机**：立直麻将的万子（`0..9`）、筒子（`9..18`）、索子（`18..27`）满足严格的对称群 $S_3$ 置换等变性，而 7 种字牌（`27..34`）无连续序数邻接关系。若直接对长度 `34` 的展平序列施加一维卷积，卷积核会在 `8m-9m-1p-2p`、`8p-9p-1s-2s` 与 `8s-9s-E-S` 处跨越花色边界产生伪局部耦合；若输出端仅采用全连接线性头 `Linear(1024 -> 46)`，则无法在架构层面保证花色对调前后的切牌与吃碰动作分布严格共变。
- **工程实现与确定性验证**：`Janri` 将三门数牌物理切分为三个独立长度为 `9` 的序列共享 `SuitCleanConv(k=5, padding=2)` 卷积核，字牌采用 `[7, 7]` Token 混合矩阵与通道缩放构成的 `HonorMixer`，配合逐牌角色嵌入 `stem.tile_role_emb [16, 320]`（三花色共享 `0..8` 序数嵌入）与动作等变输出头。单元测试 `test_suit_permutation_equivariance_of_public_and_oracle_obs` 与 `test_s3_suit_equivariance_end_to_end_v1_and_v2` 对随机权重与任意花色置换施加严格断言，验证了全链路（特征编码 + 12 层骨干 + 策略/优势/辅助头）的花色置换对称偏差在 `FP32` 浮点舍入精度内（`< 1e-5`）。

### 1.2 双步杠选极性分离 (`at_kan_select` $\to$ `kan_select_head`)
- **设计动机**：当自摸回合手牌同时存在两组及以上可暗杠/加杠候选（如 `2222m 7777p 68p 456s 1z`）并执行 `42: Kan` 进入 `DecisionPhase::KanSelect` 微状态时，槽位 `0..=33` 的物理含义从常规巡目的“舍弃该牌（低留存价值）”反转为“用该四张牌开杠”。在上述牌姿中，`2222m` 为孤立暗杠材料，而暗杠 `7777p` 会将邻接的 `68p` 锁死为 `0` 枚绝张死搭；若 `KanSelect` 与常规切牌共享同一组打分头，常规切牌中“稳固暗刻极低切牌意愿”的负向 logit 极易与选杠正向偏好产生梯度极性冲突。
- **工程实现与确定性验证**：`PublicObs` 在 `global[62]` 显式编码 `at_kan_select` 标志，`PolicyHead` 据此将 `0..=33` 硬路由至独立的 `kan_select_head`（`AdvHead` 则基于路由后的策略分布执行零均值中心化与经验贝叶斯收缩）。在 **100,000 局真实天凤凤凰半庄审计** 中，全部 **332 次** 实战多候选开杠局面均 100% 无歧义通过了 `42: Kan -> DecisionPhase::KanSelect -> 0..=33` 的二步掩码与路由校验。

### 1.3 编译期防牌山剧透的非对称双头 Critic (`OracleHandsView<'a>`)
- **设计动机**：借鉴 *AlphaStar*（Vinyals et al., 2019）与 *Suphx*（Li et al., 2020）在非完美信息博弈中利用训练期额外隐状态降低 Critic 方差的思路，但针对麻将鸣牌特性做了严格裁剪：若向训练期 Critic 暴露未摸牌山 `Wall`、岭上牌或未翻开里宝牌，一旦桌面发生吃、碰或大明杠导致后续摸牌顺序发生模 4 移位（Mod-4 Call-Shift），依赖固定未来牌山序列的价值目标会产生非因果跳变。
- **工程实现与确定性验证**：`janri-obs` 定义受限借用视图 `OracleHandsView<'a>`，结构体在内存布局上仅借用三名对手当前的暗手 `HandCounts`、副露数与 `FuritenState`，物理上不持有任何指向 `Wall` 的引用；`OracleCritic` 以零初始化残差形式 $V_{\text{oracle}} = \text{detach}(V_{\text{public}}) + (\text{raw} - \text{mean}(\text{raw}))$ 挂载，并对共享骨干特征施加 `detach` 梯度隔离。单元测试 `test_oracle_wall_non_spoiler_invariance_and_kan_select_flag` 验证了：固定四家当前手牌与牌河、任意更换未来牌山随机种子时，`HandsOnlyOracleObs` 输出 **100% 逐比特恒等**，且热启动第 0 步严格满足 $V_{\text{oracle}}^{(0)} \equiv V_{\text{public}}^{(0)}$。

### 1.4 回合内微步零跨步 `r_reg` 累加与局部解析 KL 锚定 (`is_micro_followup`)
- **设计动机**：在 `Janri` 的六阶段状态机中，平切仅占 1 步，而立直（`Reach -> ReachDiscard`）、吃碰（`Chi/Pon -> MeldDiscard`）与多选开杠（`Kan -> KanSelect`）均拆分为同一巡目内的 2 个微步。若在 `R-NaD`（Perolat et al., 2022）实现中将每步负向磁铁正则项 $r_{\text{reg}}$ 写入跨步 GAE 回报反向累加，第 $t+1$ 步微状态的负向 KL 会叠加回传至第 $t$ 步的触发动作，使立直、鸣牌与开杠承受相对单步平切的双倍正则惩罚；反之若直接关闭微状态的局部 KL，多选宣言牌与副露后切牌又会失去磁铁锚定。
- **工程实现与确定性验证**：`v2_rnad.rs` 将跨步信用分配与局部磁铁正则解耦——跨步 GAE 仅回传纯粹终局胜负回报（零跨步 `r_reg` 累加），且在跨越 `is_micro_followup == true` 与强制步时置 $\gamma_t = 1.0, \lambda_t = 1.0$ 使中间状态价值精确代数相消；同时在全部非强制状态（`is_kl_active = !is_forced`）上独立计算局部全分布解析 $D_{\text{KL}}(\pi_\theta(\cdot \mid s) \parallel \pi_{\text{reg}}(\cdot \mid s))$。该代数透传性质由 `janri-train` 单元测试 `test_3_rnad_gae_micro_step_invariance_proof` 直接锁定。

### 1.5 严格盲后验推演与零策略融合 (`PublicObs`-Only Rollouts)
- **设计动机**：如不完美信息博弈搜索文献（Frank & Basin, 1998；Brown et al., *ReBeL*, 2020）所指出，确定化采样若在未来推演节点中允许模拟策略窥视该采样世界内的他家暗牌，会产生严重的**策略融合（Strategy Fusion）**偏差（高估危险冲牌后的灵活急停能力）。
- **工程实现与确定性验证**：`janri-search` 在采样出严格满足 136 张物理牌与 3 张赤宝牌守恒（含宝牌指示牌赤五掩码 `dora_indicator_aka_mask`）的后验世界后，推演树内所有玩家的每一步决策严格仅调用 `PublicObs::encode(&sim_kyoku, actor)`，将采样隐世界严格限制为决定摸牌与荣和结算的物理环境裁判。

---

## 2. 推理与后处理消融复式评测表（零重训直接可测）

以下三组对比均基于同一套训练产出的模型检查点，无需从头重训残缺对照网络。待 `Janri v2.0` 全周期长程训练完成后，统一在 **4 座对称复式牌山（固定起始种子 `20261211`，$N = 2,500$ 个独立牌山簇 = $10,000$ 场配对半庄）** 上使用 `janri eval-duplicate` 实测并更新净胜顺位效用差 $\Delta \bar{D} = \bar{D}_{\text{Full}} - \bar{D}_{\text{Variant}}$（`± 1.96 SE`）：

| 对比编号 | 评测因子 (`Full` vs `Variant`) | 评测规则集 | 净胜顺位效用差 $\Delta \bar{D}$ (`± 1.96 SE`) | 平台等价分差 | 复测方式说明 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **`E1-OS`** | `AdaRMSNorm` 注入真实 $\Delta w$ vs 强制 $\Delta w = \mathbf{0}$ | `riichi.dev OpenSkill` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `janri eval-duplicate --challenger janri_v2_soup.safetensors --anchor janri_v2_soup.safetensors --ruleset riichi-dev-openskill --anchor-zero-cond` |
| **`E1-ML`** | `AdaRMSNorm` 注入真实 $\Delta w$ vs 强制 $\Delta w = \mathbf{0}$ | `Official M-League` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `janri eval-duplicate --challenger janri_v2_soup.safetensors --anchor janri_v2_soup.safetensors --ruleset m-league --anchor-zero-cond` |
| **`E2`** | `EMA(0.9999)` Greedy Model Soup (`janri_v2_soup`) vs 尾段单检查点 (`janri_v2_rnad`) | `Tenhou` / `OpenSkill` / `M-League` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `janri eval-duplicate --challenger janri_v2_soup.safetensors --anchor janri_v2_rnad.safetensors` |
| **`E3`** | 开启 `PublicObs` 选择性盲后验搜索 (`48` 世界) vs 纯前向网络 (`0` 搜索) | `Tenhou` & `Official M-League` | `Training in progress (v2.0)` | `Training in progress (v2.0)` | `janri eval-duplicate --challenger janri_v2_soup.safetensors --anchor janri_v2_soup.safetensors --challenger-search-worlds 48`（同时输出实测 `search_trigger_rate`） |
