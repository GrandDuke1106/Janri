# `Janri v2`：零损失热启动、`AdaRMSNorm` 与双头 Critic

`Janri v2` 是在 `Janri v1` (`janri_v1_ppo.safetensors`) 基础上扩展的第二代多规则自适应与全事件流架构。它在**不改变已习得 `v1` 初始输出分布**（即满足严格的 **Zero-Loss Warm-Start** 零损失热启动恒等性质，第 0 步误差 `< 1e-6`）的前提下，集成了五项核心架构升级：
1. **零初始化精细因果扩展茎 `V2ExtraStem` (`[24, 34] + [32]`) 与 `128` 步 $S_3$ 等变公开原子事件流注意力 `EventHistory`**；
2. **零初始化全动作 `0..=45` 等变残差头（Full Action-Equivariant Residual Head）**；
3. **零初始化顺位效用条件归一化层 `AdaRMSNorm(x, Δw)`（单权重多规则自适应）**；
4. **无手牌记分牌势函数头 `TableValueHead` ($V_{\text{table}}$) 与 `51`-bin 单局净分差 `HL-Gauss` 双尺度 Critic**；
5. **编译期防剧透双头价值网络（Wall-Free Dual-Head Critic $V_{\text{mix}}$）与推理期无痕剥离机制**。

---

## 1. 零损失热启动恒等性质 (Zero-Loss Warm-Start Identity)

在深度强化学习从单规则基座模型向扩展架构迁移时，若新增模块在 $t = 0$ 注入了随机噪声，策略微小的扰动就会导致早期 Critic 估计失准并引发灾难性遗忘（Catastrophic Forgetting）。

`Janri v2` 的所有结构扩展均以**零初始化残差投射（Zero-Initialized Output Projections）**挂载在 `janri_v1_ppo.safetensors` 之上。在热启动步 $t = 0$ 时，对任意规则条件向量 $\Delta w$ 与任意输入状态 $s$ 严格成立：

$$
\pi_{v2}^{(t=0)}(a \mid s, \Delta w) \equiv \pi_{v1}(a \mid s), \qquad V_{\text{public}, v2}^{(t=0)}(s, \Delta w) \equiv V_{v1}(s)
$$

即初始 KL 散度 $D_{\text{KL}}(\pi_{v2}^{(0)} \parallel \pi_{v1}) = 0.0$，使多规则 `R-NaD` 后训练在第一步就拥有凤凰桌高段位基座水平。为确保这些新接入的零初始化侧支（`v2.extra_stem.*`、`v2.event_enc.*`、`v2.act_eq.*`、`v2.cond.*`）在极低骨干学习率下仍能快速破除对称性吸收新特征，优化器专门为其分配独立的 `V2SideBranch` 参数组（默认 `3.5x` 顶层学习率倍率）。

---

## 1.5 升级零：`V2ExtraStem` 与 `128` 步 $S_3$ 花色等变 `EventHistory` 注意力编码器

静态汇总牌河虽然保留了指数时间衰减核，但对于“对手先手切 `2m` 再手切 `1m`（里筋高危）”与“先手切 `1m` 再手切 `2m`（普通边张拆搭）”、以及“对手副露前手切 vs 副露后立刻手切赤五”的精细因果顺序仍有信息压缩损失。`Janri v2` 在 12 层牌图主干前挂载了两条零初始化残差侧支：

1. **`V2ExtraStem` (`v2.extra_stem.*`)**：将 `v2_spatial [24, 34]`（赤五精确河位、各吃碰副露被鸣入牌位置与供牌家、未知赤五存活位）与 `v2_global [32]`（待鸣牌赤宝属性、一发/双立直/抢杠/首巡窗口，以及经 $\frac{n}{n+4}$ 收缩的同半庄对手副露/立直风格偏移）编码后，经全零初始化的 `tile_fc2` 与 `glob_fc2` 残差注入 `35` 个主干 Token；
2. **`EventHistory` 2 层因果自注意力 + 门控交叉注意力 (`v2.event_enc.*`, `MAX_EVENTS = 128`, `d_event = 192`)**：
   - **严格 $S_3$ 花色置换不变嵌入**：事件流绝不使用破坏花色置换对称的普通 `34` 牌独立 ID 嵌入，而是将每个 4 字节原子事件拆解为花色无关的 `(rel_actor × 14 + kind)` 嵌入、三花色共享序数角色 `tile_role_index (0..16)` 嵌入与 `(is_aka × 16 + turn_bucket)` 嵌入之和；
   - **带 `17` 桶有向数字差 $\Delta r = r_a - r_b \in [-8, +8]$ 的成对关系偏置**：在 2 层因果 `QK-RMSNorm` 自注意力（`3` 头 × `64` 维）与 `35 <- L` 交叉注意力（`5` 头 × `64` 维，向 34 个牌 Token 与 1 个 Global Token 聚合完整出牌因果链）中，注入基于同花色有向序数差 $\Delta r$、同牌/三色/同字牌关系的离散偏置表（`22` 类自注意力关系 + 同行动者偏置，`24` 类牌-事件交叉关系），并通过全零初始化的 `cross_out.weight` 残差汇入主干！单元测试严格证明：激活全部事件注意力层后，万/筒/索任意置换下的全网 46 维策略输出误差恒 `< 1e-5`！

---

## 2. 升级一：全动作 `0..=45` 等变残差头 (Full Action-Equivariant Residual Head)

在 `Janri v1` 中，切牌 `0..=36` 与杠选头已经实现了严格的逐 Token 花色置换等变，但动作 `37..=45`（立直、低/中/高位吃、碰、杠、和、流局、Pass）仍直接从汇聚后的 `MultiQueryPool(1024D)` 读取。尽管 `MultiQueryPool` 可以聚合全局特征，但在发生 `ChiLow (38)`、`ChiMid (39)`、`ChiHigh (40)`、`Pon (41)` 或 `Kan (42)` 时，显式绑定**被鸣焦点牌与手牌被消耗搭子牌的有序 Token 表征**能大幅提升副露判断的局部几何锐度与严格 $S_3$ 等变性。

`Janri v2` 为 `37..=45` 构建了专门的 Token 索引等变残差打分器 $\Delta \ell_{\text{eq}}[37..=45]$（末层线性层权重与偏置均初始化为 `0`），叠加在基础输出上：

```mermaid
flowchart LR
    T["骨干末层 34 牌表征 H_tiles [B, 34, 320]"]
    P["桌面全局摘要 h_pool [B, 1024]"]

    T --> CHI["吃牌搭子等变评分器 (38, 39, 40) / 抽取 [tok_target || partner_mean_pool || h_ctx] / ch90 目标牌 + ch91/92/93 被消耗搭子均值池化 (3×d_model)"]
    P --> CHI

    T --> PK["碰 / 杠目标牌评分器 (41, 42) / 抽取 ch90/ch94 激活 Token [tok_assoc || h_ctx]"]
    P --> PK

    T --> RH["立直 / 和牌 / 流局 / Pass 评分器 (37, 43, 44, 45) / 汇聚 ch95 听牌宣言候选 / 13 幺九均值 / ch90 目标牌 + h_ctx"]
    P --> RH

    CHI --> OUT["Zero-Init Linear -> Δℓ_eq[37..=45] / ℓ_v2[37..=45] = ℓ_base[37..=45] + Δℓ_eq[37..=45]"]
    PK --> OUT
    RH --> OUT
```

- **吃牌搭子均值池化等变评分器 (`ChiLow=38, ChiMid=39, ChiHigh=40`)**：
  当处于 `DecisionPhase::Claim` 且目标牌为数牌 $t$（激活通道 `ch90`）时，`PublicObs` 在通道 `ch91`（`ChiLow` 消耗 $[t+1, t+2]$）、`ch92`（`ChiMid` 消耗 $[t-1, t+1]$）、`ch93`（`ChiHigh` 消耗 $[t-2, t-1]$）分别编码各吃法实际消耗的手牌搭子掩码：
  - 提取目标牌表征 $\text{tok\_target} = \text{Pool}_{\text{ch90}}(H_{\text{tiles}}) \in \mathbb{R}^{320}$；
  - 对每种吃法 $k \in \{38, 39, 40\}$，提取被消耗搭子 Token 均值 $\text{partner\_mean\_pool}_k = \text{Pool}_{\text{ch}(91 + k - 38)}(H_{\text{tiles}}) \in \mathbb{R}^{320}$；
  - 拼接三段向量 $[\text{tok\_target} \parallel \text{partner\_mean\_pool}_k \parallel h_{\text{ctx}}] \in \mathbb{R}^{960}$ 输入两层 SiLU MLP（末层零初始化 `v2.act_eq.chi_fc2`）。
  由于三门数牌 `0..9`、`9..18`、`18..27` 内部均为 `1..9` 升序排列，对万/筒/索做任意花色置换 $\sigma \in S_3$ 时，$\text{tok\_target}$ 与 $\text{partner\_mean\_pool}_k$ 严格保持不变，从而令 `38, 39, 40` 的吃牌决策在物理结构上严格满足 $S_3$ 花色置换不变性！

---

## 3. 升级二：零初始化乘法 `AdaRMSNorm(x, c)` 单权重多规则条件化

借鉴 *DiT*（Peebles & Xie, *ICCV*, 2023）的 `AdaLN-Zero` 零初始化条件调制设计，为了用**同一份模型权重**同时适配重避四的天凤 `(2, 1, 0, -3)`、强避四保三的雀魂玉/王座段位战 `(1.80, 0.95, 0.15, -2.90)`、线性对称的 `riichi.dev` OpenSkill `(1.5, 0.5, -0.5, -1.5)` 以及重争一的 `M-League` `(2.5, 0.5, -0.5, -2.5)`，`Janri v2` 将 12 层骨干各子块的前置归一化层以及末层 `final_norm` 与池化层 `pool.out_norm` 全部升级为乘法自适应条件归一化层 **`AdaRMSNorm`**。

### 3.1 乘法调制公式与零锚点设计
定义相对于天凤基准效用的四维规则偏移向量 $\Delta w$，并附加其 $L_1$ 幅度范数 $\|\Delta w\|_1 = \sum_{r=0}^3 |\Delta w_r|$ 构成 5 维条件输入向量 $c_{\text{rule}} = [\Delta w \parallel \|\Delta w\|_1] \in \mathbb{R}^5$：

$$
\Delta w = w - (2.0,\; 1.0,\; 0.0,\; -3.0), \qquad c_{\text{rule}} = \bigl[\Delta w_0,\; \Delta w_1,\; \Delta w_2,\; \Delta w_3,\; \|\Delta w\|_1\bigr]
$$

先经无偏置条件主干编码得到条件嵌入 $c = e_{\text{cond}}(c_{\text{rule}})$（满足 $e_{\text{cond}}(\mathbf{0}) = \mathbf{0}$），再在每一处归一化层 $l$ 生成逐通道相对增益调制 $\gamma_l(c)$ 与加性偏置调制 $\beta_l(c)$（末层 `final_norm` `[320]` 与全局多查询池化输出归一化 `pool.out_norm` `[1024]` 由联合零初始化投射权重 **`v2.cond.final_and_pool.weight`** 同步调制）：

$$
\text{AdaRMSNorm}(x, c) = \frac{x}{\text{RMS}(x)} \odot g \odot \bigl(1 + \gamma_l(c)\bigr) + \beta_l(c), \qquad \text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}
$$

其中：
1. $g \in \mathbb{R}^d$ 直接无损继承自 `janri_v1_ppo.safetensors` 对应层的静态 `RMSNorm` 增益权重；
2. 乘法相对缩放与偏移投射矩阵（生成 $\gamma_l(c), \beta_l(c)$，包括 `v2.cond.blocks.{l}.gamma_beta.weight`、`v2.cond.final_and_pool.weight` 以及条件价值残差头 `v2.cond.value_residual.weight`）在热启动时**全零初始化**（且无常数偏置）。

这种**乘法相对增益调制 $g \odot (1 + \gamma_l(c))$** 相比直接加性叠加 $g + \gamma_l(c)$ 具备更优的尺度协变性（按各通道原有的特征幅值 $g_i$ 等比例缩放），同时严格保持双重不变性：
- 在 $t = 0$ 时，对任意规则输入均有 $\gamma_l(c) = \mathbf{0}, \beta_l(c) = \mathbf{0}$，全网精确退化为 $(x / \text{RMS}(x)) \odot g$，与 `Janri v1` 逐位恒等；
- 在多规则训练过程中，当输入天凤规则（$c_{\text{rule}} = \mathbf{0}$）时，$c = \mathbf{0} \implies \gamma_l(\mathbf{0}) = \mathbf{0}, \beta_l(\mathbf{0}) = \mathbf{0}$，条件调制分支精确归零，消除跨规则负迁移（Negative Transfer）。

---

## 4. 升级三：零初始化残差防剧透双头 Critic (`OracleCritic`)

在四人麻将在线 RL 后训练中，纯公开特征 Critic $V_{\text{public}}(s_{\text{pub}})$ 由于看不见三家暗手是否已经默默听牌倍满，单局回报方差较高；反之，若新挂载一个随机初始化的上帝视角 Critic $V_{\text{oracle}}$ 并在第 0 步直接按 $\alpha_0 = 0.5$ 混入 GAE，未收敛的 Critic 噪声会立刻引发冷启动优势冲击（Cold-Start Shock），甚至通过共享层梯度污染已训练成熟的 Actor 主干。

借鉴 *AlphaStar*（Vinyals et al., 2019）与 *Suphx*（Li et al., 2020）在训练期引入额外隐状态特征以降低价值估计方差的非对称 Actor-Critic 思路，同时为规避未摸牌山泄露引发的鸣牌模 4 移位伪方差，`Janri v2` 基于编译期防牌山剧透特征 `HandsOnlyOracleObs`（来自 `OracleHandsView<'a>`，物理隔绝 `Wall`），设计了**梯度单向隔离、零初始化残差建模（Zero-Initialized Residual Formulation）**的紧凑型 `OracleCritic`（含 `51`-bin `HL-Gauss` 分支共 `155,575` 参数，仅占完整训练模型的 `0.62%`）：

```mermaid
flowchart TD
    HF["共享骨干末层公开序列 detach(h_final) [B, 35, 320]"]
    EC["规则条件嵌入 detach(e_cond)"]
    ORA["HandsOnlyOracleObs (零牌山剧透) / Spatial [B, 24, 34] + Global [B, 24]"]
    VP["公开价值头 V_public(s_pub, c) / 零均值 v_dp_pub[4]"]

    ORA --> STEM_O["Oracle Stem (oracle_dim = 160) / 34 Tile Tokens + 1 Global Token -> [B, 35, 160]"]
    HF --> FUSE["35 Token 拼接融合投影 / [B, 35, 320 + 160] -> [B, 35, 160]"]
    STEM_O --> FUSE
    EC --> BLK_O["轻量等变残差交互 & 池化头 / (head_fc2.weight = 0 全零初始化)"]
    FUSE --> BLK_O
    VP -. "detach(V_public) 残差基座" .-> RES["V_oracle = detach(V_public) + (raw - mean(raw))"]
    BLK_O --> RES

    VP --> MIX["训练期纯胜负 GAE 混合价值 / V_mix = (1 - α_t) V_public + α_t V_oracle / (α_0 = 0.5 -> α_end = 0.2)"]
    RES --> MIX

    VP ==> EXP["导出推理权重 (.safetensors, 25.14M) / 100% 物理剥离 v2.oracle_critic.* (0.62%)!"]
```

### 4.1 零初始化残差结构与冷启动零冲击保证
`OracleCritic`（宽度 `oracle_dim = 160`）在结构上严格遵循三项核心设计：
1. **35 Token 对齐拼接融合与 Stop-Gradient 隔离**：将 `HandsOnlyOracleObs`（`[24, 34]` 空间特征 + `[24]` 全局特征）映射为 `35` 个 `160` 维 Token，与截断梯度的公开骨干末层序列 **`detach(h_final)`**（`[35, 320]`）逐位置拼接并线性投影回 `[35, 320 + 160] -> [35, 160]`，同时接入截断梯度的条件向量 **`detach(e_cond)`**。因此 `OracleCritic` 既能直接对比“公开牌河预期 vs 三家真实暗手差异”，又**绝不向共享 Actor 主干或条件编码器回传任何非对称私有梯度**。
2. **相对 `detach(V_public)` 的零和残差预测**：输出层权重 **`v2.oracle_critic.head_fc2.weight = 0`**（全零初始化），仅学习上帝暗手信息相对于公开价值估计的零均值修正量：
   $$
   V_{\text{oracle}} = \text{detach}(V_{\text{public}}) + \bigl(\text{raw} - \text{mean}(\text{raw})\bigr)
   $$
   在热启动第 $0$ 步，$\text{raw} \equiv \mathbf{0} \implies V_{\text{oracle}}^{(0)} \equiv V_{\text{public}}^{(0)}$，混合价值 $V_{\text{mix}}^{(0)} = (1 - \alpha_0)V_{\text{public}}^{(0)} + \alpha_0 V_{\text{oracle}}^{(0)} \equiv V_{v1}$ **完全消除了冷启动跳变冲击**！
3. **`--warmup-critic-epochs` 冻结预热与逐参数 `param_step[i]`**：
   从 `v1` 热启动运行 `train-v2-rnad` 时，开局前 **`4` 个 Epoch（生产推荐 `--warmup-critic-epochs 4`，CLI 缺省 `3`；无热启动从零直训时自动置 `0`）** 冻结 Actor 主干与策略头，仅在多规则在线自博弈轨迹上预热残差 `V_oracle` 与无手牌势函数 `V_table`（优化器维护逐参数独立步数计数器 `param_step[i]`，确保解冻时 Actor 参数的 AdamW 一/二阶动量偏差校正精确从第 1 步开始）。

### 4.2 混合系数退火日程 ($\alpha_0 = 0.5 \to 0.2$) 与推理期干净剥离
在训练步 $t$，用于计算跨步纯胜负 GAE 的基准价值定义为：

$$
V_{\text{mix}}(s_t, w) = (1 - \alpha_t)\,V_{\text{public}}(s_t^{\text{pub}}, w) + \alpha_t\,V_{\text{oracle}}(s_t^{\text{pub}}, s_t^{\text{hands}}, w)
$$

- **训练早中期 ($\alpha_0 = 0.5$)**：利用残差 `V_oracle` 对三家暗手真实向听、隐藏赤五及直接放铳威胁的清晰修正，显著压低多规则探索初期的价值估计方差；
- **训练后期线性退火至 $\alpha_{\text{end}} = 0.2$**：将 80% 权重回归到与 Actor 处于完全同一公开信息集的 $V_{\text{public}}$ 上，同时两个价值头全程各自独立拟合真实终局零和顺位效用；
- **推理期干净剥离 (`25,291,706 -> 25,136,131`)**：当训练完成导出线上部署 `.safetensors`（如 `janri_v2_rnad.safetensors` 与 `janri_v2_soup.safetensors`）时，序列化器自动剥离所有 **`v2.oracle_critic.*`** 键（仅减少 `0.62%` 共 `155,575` 参数），在二进制层面彻底隔绝任何非公开特征接口。

---

## 5. 升级四：双尺度价值架构（无手牌记分牌势函数 `TableValueHead` + `51`-bin `HL-Gauss`）

半庄麻将通常跨越 `8 ~ 12` 个独立洗牌的小局。若直接从第 $J$ 局终局顺位跨越多局反向传播 TD($\lambda$)，第 1 局一次精准弃和的策略梯度会被后续第 $2 \dots J$ 局重新洗牌产生的配牌运气噪声淹没。`Janri v2` 引入两项协同双尺度价值头：

1. **无手牌记分牌势函数 `TableValueHead` ($V_{\text{table}}(s_{\text{table}}, \Delta w)$, `v2.table_value.*`)**：
   - 严格仅读取与手牌、牌山、宝牌完全无关的 `48` 维公开记分牌场况 `table_obs` 与截断梯度的条件嵌入 `detach(e_cond)`，输出零和中心化四顺位偏移 `table_v_dp[4]`；
   - 在开局 `warmup_critic_epochs`（生产推荐 `4` 轮）期间独立拟合无偏半庄终局顺位 `terminal_v_dp`，预热完成后在每个跨小局洗牌边界 $j \to j+1$ 以 $V_{\text{table}}(s_{\text{table}, j+1}, \Delta w)$ 精确截断跨局 GAE（$\hat{A}_{\text{end}, j} = \langle w, V_{\text{table}}(s_{j+1})\rangle - V_{\text{mix}}(s_{t})$），同时在 `janri-search` 非终局小局叶节点直接替代虚拟中性配牌估值！
2. **`51`-bin 高斯直方图单局净得失点分布头 (`HL-Gauss`, `v2.hl_gauss.*`)**：
   - 在公开池化特征 `h_pool`（及训练期 `OracleCritic` 池化特征）上预测当局结束时本家净点数变化 $\Delta S_{\text{kyoku}} \in [-32000, +32000]$（步长 `1280` 点，$\sigma = 960$ 点高斯平滑软直方图交叉熵，权重 `0.10`），为主干提供高信噪比的局内打点与失点表征监督。
