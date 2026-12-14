# Janri 技术概览与设计哲学

**Janri** 是一个以 `MIT` 协议开源的日本立直麻将（Japanese Riichi Mahjong）深度强化学习与博弈搜索系统。从底层的 34 种牌五进制向听数查表器、多平台麻将状态机、栈内联特征编码器，到直接桥接 C++20 `<torch/torch.h>` 的 `BF16` 混合精度神经网络骨干、无外部动态库依赖的纯 Rust CPU 前向推理引擎、桌面一致正则化纳什动力学（Table-Coherent `R-NaD`）自博弈训练器以及 **`riichi.dev`** 在线排位守护进程，全部由 8 个模块化 Rust Crate 统一承载。

---

## 为什么构建 Janri？ (Core Design Philosophy)

非完美信息四人零和博弈（4-Player Imperfect-Information Zero-Sum Game）是博弈论与强化学习的经典难题。立直麻将兼具极高的随机性（每次摸牌与王牌里宝牌）、漫长的顺位非线性收益结构（All-Last 逆转、西入、击飞、头跳或同分平分顺位马点）以及精细的局部组合几何结构（万/筒/索三花色置换对称性、筋牌与壁牌防守推理、多暗杠与立直宣言的二步微决策）。

围绕四人非完美信息麻将的工程吞吐、表示对称性与博弈收敛性，`Janri` 在架构层面构建了四项核心支柱：

### 1. 原生双后端架构：高吞吐 `BF16` 训练与单二进制轻量部署
为了同时兼顾单机大规模自博弈的 GPU 矩阵吞吐与线上无显卡环境的极简分发，`janri-nn` 围绕同一 `.safetensors` 权重命名空间设计了两套互补后端：
  1. **`--features libtorch`**：通过 C++20 FFI 直接调用 `<torch/torch.h>` 原生算子，以 `BF16` 计算 + `FP32` 归约与梯度累加驱动内存自博弈采样与反向传播；
  2. **`--features pure-cpu`**：100% 纯安全 Rust 前向计算内核，**零 `libtorch.so` 依赖**，编译产物仅为数 MB 的独立可执行文件，与 `libtorch` 后端的逐层输出数值误差严格 `< 1e-5`。

### 2. 物理级花色置换等变性 (Exact Suit-Permutation Equivariance)
立直麻将中万子（Manzu）、筒子（Pinzu）、索子（Souzu）在规则与收益上具有严格的对称群 $S_3$ 等变性。普通 1D CNN（把 34 种牌拼成连续一维序列做跨边界卷积）会在 `9m-1p`、`9p-1s`、`9s-E` 边界处引入伪空间相关性，同时传统全连接分类头无法保证切牌与副露动作随花色置换严格共变。
- **Janri 方案**：
  - `janri-obs` 的 `[96, 34]` 空间特征与 `[64]` 全局特征满足严格的数学对称契约：`global` 对花色置换完全不变（Suit-Invariant），`spatial` 对花色置换严格等变（Suit-Equivariant）。
  - `Janri v1` 与 `Janri v2` 主干采用 `stem.tile_role_emb`（`[16, 320]`：三花色共享 `0..8` 序数嵌入 + `9..15` 独立字牌嵌入）、**花色隔离卷积 `SuitCleanConv(k=5)`** + **字牌混合器 `HonorMixer`（`[7, 7]` 混合 + `[320]` `honor_scale`）** + **牌图结构偏置注意力（Sanshoku / Suji / Adjacency Bias）**，配合直接从对应牌 Token 表征打分的动作等变策略头，在物理结构上消除了跨花色边界污染并带来 $3! = 6$ 倍隐式样本效率增益。

### 3. 编译期防剧透上帝视角 Critic (`OracleHandsView<'a>`)
在非完美信息麻将强化学习中，如果向训练期 Critic 暴露完整的游戏状态（包含未摸牌山 `Wall`、岭上牌 `rinshan` 与未翻开的里宝牌 `uradora`），Critic 会退化为预测“本局随机种子已经注定的未来摸牌序列”。一旦发生吃/碰/大明杠导致摸牌模 4 相位偏移（Mod-4 Call-Shift），全知 Critic 就会产生剧烈的伪因果方差，甚至误导策略网络。
- **Janri 方案**：在 Rust 类型系统层面定义受限借用视图 `OracleHandsView<'a>`，**结构体物理上不包含任何指向 `Wall` 的引用或指针**，仅借用三名对手当前的暗手 `HandCounts`、副露数与振听状态 `FuritenState`。任何试图向 Critic 泄露牌山未来信息的改动均无法通过 Rust 编译器检查。

### 4. 根除微状态双重 KL 惩罚与二步杠选极性反转
当玩家手牌同时持有两组及以上可暗杠/加杠牌（例如同时持有四张 `2m` 与四张 `7p`）时，46 维动作空间需要先执行 `42: Kan`，再进入 `DecisionPhase::KanSelect` 在 `0..=33` 中选择具体杠哪一种牌；立直宣言同理（先 `37: Reach`，再 `ReachDiscard` 选择立直宣言牌）。
- **极性反转修复**：普通回合中 `0..=33` 代表“将这张牌**舍弃**（低留牌价值）”，而在 `KanSelect` 微状态中 `0..=33` 代表“将这组牌**开杠**”。`Janri` 引入显式 `at_kan_select` 标志路由至独立的 `kan_select_head`，彻底避免复用切牌头引发的 logit 极性倒置。
- **微步无损 GAE 与局部解析 KL (`is_micro_followup`)**：在 `Janri v2` 的 `R-NaD` 后训练中，若将后续微步的参考策略 KL 惩罚 $r_{\text{reg}}$ 沿轨迹跨步反向累加进 GAE 回报，则 `Reach -> ReachDiscard`、`Chi/Pon -> MeldDiscard` 与 `Kan -> KanSelect` 的第一步触发动作会比单步平切白白承受 **两倍** 正则惩罚。`Janri` 在跨步纯胜负 GAE 中对所有后续微步（`is_micro_followup == true`）及强制动作步（`legal_mask.count_ones() == 1`）设置 $\gamma_t = 1.0, \lambda_t = 1.0$ 且**零跨步 `r_reg` 反向累加**，同时在全部非强制状态（`is_kl_active = !is_forced`）上施加局部解析 $D_{\text{KL}}(\pi_\theta(\cdot \mid s) \parallel \pi_{\text{reg}}(\cdot \mid s))$，既彻底消除双重惩罚，又保证 `ReachDiscard / MeldDiscard / KanSelect` 始终稳固锚定于磁铁策略。

---

## 系统全景数据流 (End-to-End Architecture Overview)

```mermaid
flowchart TD
    subgraph Env["1. 状态机与特征层 (janri-core & janri-obs)"]
        GS["KyokuState 多平台状态机
(Tenhou / Majsoul / riichi.dev / M-League)"]
        PO["PublicObs 公开观测
Spatial [96, 34] + Global [64]"]
        OO["OracleHandsView (仅训练期)
Spatial [24, 34] + Global [24]"]
        GS --> PO
        GS -. "编译期物理隔绝 Wall" .-> OO
    end

    subgraph Model["2. 等变神经网络层 (janri-nn · Janri v2)"]
        ST["InputStem + V2ExtraStem
+ 128-Event Cross-Attn -> [B, 35, 320]"]
        BB["12x Hybrid Equivariant Blocks
AdaRMSNorm(Δw) + SuitCleanConv(k=5)
+ 35x35 QK-RMSNorm Attn + SwiGLU"]
        PH["Equivariant PolicyHead (0..=45)
+ 独立杠选头 kan_select_head"]
        VH["双尺度防剧透价值网络
V_public · V_oracle · V_table · 51-bin HL-Gauss"]
        AH["收缩优势头 AdvHead
& 去偏读牌头 AuxHiddenHead"]
        PO --> ST --> BB
        BB --> PH
        BB --> VH
        BB --> AH
        OO -. "α_t 退火融合" .-> VH
    end

    subgraph Deploy["3. 推演与部署层 (janri-search & janri-cli)"]
        BPS["Selective Blind Posterior Search
(按阈值触发高熵 / All-Last 纯公开盲推演)"]
        CLI["janri bot  |  janri riichi-dev  |  janri review"]
        PH --> BPS
        AH --> BPS
        VH --> BPS
        BPS --> CLI
    end
```

---

## 核心技术指标速查 (Verified Engineering Metrics)

| 维度 | 指标名称 | 实测 / 锁定规格 |
| :--- | :--- | :--- |
| **规则引擎吞吐** | 真实天凤凤凰桌半庄 (`00a9`) 全量重放审计 | **100,000 半庄** / **1,059,491 小局** / **65,022,658 决策** |
| **规则引擎精度** | 合法动作掩码误差 / 终局点数转移误差 | **0 误差 / 0 偏差**（覆盖 332 次双步 `KanSelect` 微状态） |
| **查表与结算延迟** | `janri-shanten` 单核微基准 (`janri bench`) | `~55 ms` 首次表构建 / `~41 ns` 向听 / `~216 ns` 34-bit 进张 / `~128 ns` 高点法结算 |
| **状态与特征延迟** | `janri-core` & `janri-obs` 单核微基准 | `~2.34 µs` 完整状态步进 / `~4.15 µs` `PublicObs` / `~1.14 µs` `HandsOnlyOracleObs` |
| **网络规模** | `Janri v1` / `Janri v2` 主干规格 | 12 层 `d_model = 320`（`v1`: `21.71M`；`v2` 含 2 层 `d_event = 192` 事件编码器，部署 `25.14M`） |
| **多规则条件化** | `AdaRMSNorm(x, Δw)` 单权重覆盖范围 | 天凤 `(2,1,0,-3)`、雀魂 `(1.80,0.95,0.15,-2.90)`、`riichi.dev` `(1.5,0.5,-0.5,-1.5)`、`M-League` `(2.5,0.5,-0.5,-2.5)` |
| **跨后端一致性** | `libtorch` (`FP32`) vs `pure-cpu` 前向数值对齐 | 相同 `.safetensors` 输入下全头最大绝对偏差 `< 1e-5` |
| **盲后验搜索** | `janri-search` 按需后验世界推演 | 按策略熵 / Top-2 概率差 / All-Last 分差阈值按需激活，`32~64` 个守恒隐世界，`1~2` 巡纯 `PublicObs` 推演 |

---

## 学术先驱与工程定位 (Academic Precursors & Engineering Positioning)

`Janri` 的核心定位是**面向四人日本立直麻将的领域工程适配与 100% 纯 Rust / C++20 `libtorch` MIT 开源系统集成**，其算法积木建立在以下公开同行评审文献与博弈论先驱工作的基础之上：

- **正则化纳什动力学 (`R-NaD`)**：Perolat et al., *"Mastering the game of Stratego with model-free multiagent reinforcement learning"* (*DeepNash*, *Science*, 2022) —— 提供零人类监督锚点下的熵正则化不动点迭代框架；
- **最大后验策略优化 (`MPO`)**：Abdolmaleki et al., *"Maximum a Posteriori Policy Optimisation"* (*ICLR*, 2018) —— 提供离线阶段基于优势指数倾斜的非参数化策略改进投影；
- **非对称训练期隐状态 Critic 与 PFSP 联盟**：Vinyals et al., *"Grandmaster level in StarCraft II using multi-agent reinforcement learning"* (*AlphaStar*, *Nature*, 2019) 与 Li et al., *"Suphx: Mastering Mahjong with Deep Reinforcement Learning"* (2020) —— 启发了训练期引入对手暗手特征以降低价值估计方差，以及优先虚拟自我对弈（PFSP）历史联盟机制（`Janri` 进一步通过 `OracleHandsView<'a>` 在编译期剔除未摸牌山以消除鸣牌模 4 移位噪声）；
- **零初始化自适应条件归一化 (`AdaLN-Zero` $\to$ `AdaRMSNorm`)**：Peebles & Xie, *"Scalable Diffusion Models with Transformers"* (*DiT*, *ICCV*, 2023) —— 启发了以全零初始化条件调制投影实现从单规则 `v1` 到多规则 `v2` 的零损失热启动；
- **贪心模型汤 (`Greedy Model Soups`)**：Wortsman et al., *"Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time"* (*ICML*, 2022) —— 启发了在全网 Zero-BatchNorm 平坦盆地内以 4 座对称复式牌山净胜效用为准绳的多检查点算术融合；
- **高斯直方图分类价值回归 (`HL-Gauss`) 与多智能体无偏降方差评测 (`AIVAT`)**：Imani & White (*ICML*, 2018)、Farebrother et al., *"Stop Regressing: Training Value Functions via Classification for Scalable Deep RL"* (*ICML*, 2024) 与 Burch et al., *"AIVAT: A New Variance Reduction Technique for Agent Evaluation in Imperfect Information Games"* (*AAAI*, 2018) —— 分别启发了 `Janri v2` 的 `51`-bin 单局净得失点分布价值头与 `eval-duplicate` 的 13 张配牌四手轮换零偏控制变量；
- **不完美信息搜索与零策略融合 (`Strategy Fusion Avoidance`)**：Frank & Basin, *"Search in games with incomplete information: A case study using Bridge card play"* (*Artificial Intelligence*, 1998) 与 Brown et al., *"Combining Deep Reinforcement Learning and Search for Imperfect-Information Games"* (*ReBeL*, *NeurIPS*, 2020) —— 指导 `janri-search` 在确定化采样世界上严格执行纯公开观测 `PublicObs` 盲推演。

---

## 阅读路线建议 (Reading Guide)

1. **希望立刻运行 Bot、接入 `riichi.dev` 排位赛或复盘牌谱的用户**：请直接阅读 **[第一卷：快速开始与部署指南](./getting-started/installation.md)**。
2. **研究麻将状态机、向听数算法与天凤/雀魂/M-League 细则差异的引擎开发者**：请阅读 **[第二卷：纯内存多规则麻将引擎](./engine/state-machine.md)**。
3. **关注深度神经网络特征设计、等变注意力架构、条件归一化与博弈搜索的研究者**：请阅读 **[第三卷：神经网络架构与盲后验搜索](./architecture/observation-spec.md)**。
4. **希望复现离线预训练、`R-NaD` 自博弈后训练与模型汤融合的算法工程师**：请阅读 **[第四卷：训练流水线与后训练动力学](./training/v1-pipeline.md)** 与 **[第五卷：复式评测、消融实验与模型卡](./evaluation/duplicate-methodology.md)**。
