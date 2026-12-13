# Summary

[Janri 技术概览与设计哲学](./index.md)

# 第一卷：快速开始与部署指南

- [安装与运行环境配置](./getting-started/installation.md)
- [mjai 标准协议对局 Bot 部署](./getting-started/mjai-bot.md)
- [riichi.dev 在线排位守护进程](./getting-started/riichi-dev.md)
- [牌谱复盘与恶手分析 CLI](./getting-started/reviewer-cli.md)
- [从源码编译：pure-cpu 与 libtorch 双后端](./getting-started/build-from-source.md)

# 第二卷：纯内存多规则麻将引擎

- [状态机、46 维动作空间与双步微状态](./engine/state-machine.md)
- [一维可分离 Base-5 向听查表与高点法结算](./engine/shanten-and-scoring.md)
- [多平台规则矩阵 (Tenhou / Majsoul / riichi.dev / M-League)](./engine/ruleset-matrix.md)
- [100,000 局真实天凤牌谱验证与性能基准](./engine/validation-and-benchmarks.md)

# 第三卷：神经网络架构与盲后验搜索

- [特征工程规范：PublicObs 与防剧透 OracleHandsView](./architecture/observation-spec.md)
- [Janri v1：花色置换等变骨干与四头输出](./architecture/janri-v1.md)
- [Janri v2：零损失热启动、AdaRMSNorm 与双头 Critic](./architecture/janri-v2.md)
- [选择性盲后验搜索 (janri-search)](./architecture/blind-posterior-search.md)

# 第四卷：训练流水线与后训练动力学

- [Janri v1 四阶段训练流水线](./training/v1-pipeline.md)
- [Janri v2 多规则 R-NaD 与 Model Soup](./training/v2-rnad-dynamics.md)
- [核心超参数规范总表](./training/hyperparameters.md)
- [端到端训练与复现操作手册](./training/reproduction-guide.md)
- [多显卡加速与跨网热插拔集群（可选）](./training/distributed-multi-gpu.md)

# 第五卷：复式评测、消融实验与模型卡

- [4 座对称复式牌山统计评测方法论](./evaluation/duplicate-methodology.md)
- [代际实力演进与多规则战术风格分析](./evaluation/progression-and-styles.md)
- [架构不变量验证与推理期消融评测](./evaluation/ablations.md)
- [发布权重模型卡与推理契约](./evaluation/model-cards.md)
