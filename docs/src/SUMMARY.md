# Summary

[Janri 技术概览与架构设计](./index.md)

# 第一卷：快速开始与部署指南

- [安装与运行环境配置](./getting-started/installation.md)
- [mjai 标准协议对局 Bot 部署](./getting-started/mjai-bot.md)
- [riichi.dev 在线排位守护进程](./getting-started/riichi-dev.md)
- [牌谱复盘与恶手分析 CLI](./getting-started/reviewer-cli.md)
- [从源码编译：pure-cpu 与 libtorch 双后端](./getting-started/build-from-source.md)

# 第二卷：多规则麻将引擎与牌理算法

- [状态机：v1 46 维微状态与 v2 684 维原子动作层](./engine/state-machine.md)
- [五进制向听查表、16 役种容量 DP 与高点法结算](./engine/shanten-and-scoring.md)
- [多平台规则矩阵 (Tenhou / Majsoul / riichi.dev / M-League)](./engine/ruleset-matrix.md)
- [100,000 局天凤牌谱验证与性能基准](./engine/validation-and-benchmarks.md)

# 第三卷：特征规范、神经网络与盲后验搜索

- [观测特征规范：v1 PublicObs、v2 39 实体与 OracleHandsView](./architecture/observation-spec.md)
- [Janri v1：花色置换等变混合骨干与四头输出](./architecture/janri-v1.md)
- [Janri v2：S3 等变 FTT、RingHistory 与 Dueling Q_oracle](./architecture/janri-v2.md)
- [选择性盲后验搜索 (janri-search)](./architecture/blind-posterior-search.md)

# 第四卷：训练管线与优化算法

- [Janri v1 四阶段训练管线](./training/v1-pipeline.md)
- [Janri v2 在线序列蒸馏、Soft-VRPO 与 Muon 优化](./training/v2-rnad-dynamics.md)
- [超参数规范总表](./training/hyperparameters.md)
- [端到端训练与复现操作手册](./training/reproduction-guide.md)
- [多显卡加速与紧凑轨迹分布式采样](./training/distributed-multi-gpu.md)

# 第五卷：复式评测、不变量校验与模型卡

- [4 座对称复式牌山与无偏 AIVAT 评测方法](./evaluation/duplicate-methodology.md)
- [代际实力对比与多规则战术风格分析](./evaluation/progression-and-styles.md)
- [架构不变量单测与推理期消融方案](./evaluation/ablations.md)
- [发布权重模型卡与推理接口契约](./evaluation/model-cards.md)
