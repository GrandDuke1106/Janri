# 端到端训练与复现操作手册

本手册提供从原始牌谱数据校验、`Janri v1` 四阶段基座构建、`Janri v2` 多规则 `R-NaD` 自博弈后训练，直至复式牌山验证的贪心模型汤（Greedy Model Soup）融合、断点续训与实时可视化监控的完整单卡生产级命令流。

> **三条标准复现路线（按需任选其一）**：
> - **路线 A（推荐快速冲顶：基于 `v1` 在线基座零损失热启动 `Janri v2`）**：直接使用仓库 Releases 页面提供的 `models/janri_v1_ppo.safetensors`，跳过 `Step 1`，按 **`Step 2 (2.1) -> Step 3`** 执行多规则 `R-NaD` 后训练与 `Greedy Model Soup` 导出（单张 24GB GPU 生产规模 `307.2 万` 场多规则半庄）。
> - **路线 B（完整全链路复现：从人类 `.mjson` 牌谱构建 `v1` 到 `v2`）**：依次执行 **`Step 0 -> Step 1 (SL -> MPO -> KL-PPO) -> Step 2 (2.1) -> Step 3`**，完整复现从人类牌谱预训练到零人类锚点多规则博弈收敛的全过程。
> - **路线 C（零人类数据纯自博弈：Tabula Rasa 从随机初始化直训 `Janri v2`）**：完全不依赖任何人类牌谱或 `v1` 权重，省略 `--warm-start` 直接在 `25.29M` 完整 `Janri v2` 架构上从零启动纯自博弈（详见 **`Step 2 (2.2)`** 专属超参数与算力说明）。
>
> **前置准备、精度契约与可选多卡加速**：
> - 训练与大规模 GPU 复式评测需以 `--features libtorch` 编译 `janri-cli`（详见 **[从源码编译：pure-cpu 与 libtorch 双后端](../getting-started/build-from-source.md)**）。以下全部命令默认面向**单张支持 `BF16` 的 24GB GPU**（如 RTX 3090 Ti / RTX 4090）与 16~32 线程 CPU；若拥有多张本地 GPU 或远端 GPU 计算节点，可随时结合 **[多显卡加速与跨网热插拔集群（可选）](./distributed-multi-gpu.md)** 线性扩展采样与评测吞吐。
> - **计算精度 vs 存储精度（Lossless `FP32` Default Storage）**：所有 GPU 训练与融合命令通过 `--cuda --bf16` 开启 GPU `BF16` 混合精度 TensorCore 运算（搭配 `FP32` 主权重与归约），而导出的 `.safetensors` 检查点**默认以无损 `FP32` 精度落盘**——完整保留尾段 `EMA(0.9999)` 约 `~1e-4` 量级的精细权重更新，确保后续 `Greedy Model Soup` 参数空间算术平均不因 `BF16` 尾数截断损失融合增益；若在最终部署时需要半体积权重文件，可显式追加可选的 `--save-bf16` 标志。
> - **注意显式传入生产级 `--max-steps` 与 `--epochs`**：CLI 子命令的内置缺省步数/轮数（如 `--max-steps 20000`、`--epochs 100`）仅用于单机快速功能冒烟验证；**正式完整复现请务必显式传入下方命令中的生产级步数与轮数**。

---

## Step 0：环境构建与牌谱零误差预审计

在启动训练前，首先确认 `libtorch` 编译产物健康，并在输入牌谱库上运行 `verify-logs` 以确保数据无损坏且 100% 通过状态机合法动作掩码校验：

```bash
export LIBTORCH=/opt/libtorch/libtorch
export LD_LIBRARY_PATH="${LIBTORCH}/lib:${LD_LIBRARY_PATH}"

RUSTFLAGS="-C target-cpu=native" \
  cargo build --release -p janri-cli --features libtorch

# 对天凤凤凰半庄牌谱目录执行多核零误差预检
./target/release/janri verify-logs \
  --dir /data/tenhou/phoenix_00a9 \
  --ruleset tenhou-hanchan \
  --limit 100000 \
  --threads 16
```

确认终端报告 `illegal_mask_errors: 0` 且 `score_discrepancies: 0`。

---

## Step 1：从原始牌谱构建 `Janri v1` 基座权重 (`janri_v1_offline` & `janri_v1_ppo`)

从原始 `.mjson` / `.mjson.gz` 牌谱从零启动完整四阶段原生训练：

```bash
mkdir -p checkpoints/v1_sl checkpoints/v1_mpo checkpoints/v1_ppo models \
         /data/tenhou/jshards/train /data/tenhou/jshards/val

# 1. 按年份严格编年切分训练/验证分片（--require-phoenix 严格过滤凤凰桌完整半庄）
# 重要提示：由于此处已按年份显式分两次写出独立的 train/ 与 val/ 目录，务必传入 --val-split-ratio 0.0
# 以避免在每个目录内部再产生嵌套的 train/ 与 val/ 子目录（分片加载器亦内置了防 train+val 混合泄漏拦截器）。
./target/release/janri make-shards \
  --mjson-dir /data/tenhou/phoenix_00a9 \
  --out-dir /data/tenhou/jshards/train \
  --max-year 2023 \
  --val-split-ratio 0.0 \
  --chronological \
  --require-phoenix

./target/release/janri make-shards \
  --mjson-dir /data/tenhou/phoenix_00a9 \
  --out-dir /data/tenhou/jshards/val \
  --min-year 2024 \
  --val-split-ratio 0.0 \
  --chronological \
  --require-phoenix

# 2. Stage 1: Foundation SL (200,000 steps @ B=1024 ≈ 2.05 亿样本, 6x S3 花色增广, EMA 0.9998)
# 每 2,500 步自动评测验证集并更新 best_val_ema.safetensors，每 2,000 步保存无损断点 (--resume)
./target/release/janri train-v1-sl \
  --jshard-dir /data/tenhou/jshards/train \
  --val-jshard-dir /data/tenhou/jshards/val \
  --batch-size 1024 \
  --max-steps 200000 \
  --warmup-steps 6000 \
  --peak-lr 6e-4 \
  --min-lr 6e-5 \
  --weight-decay 0.05 \
  --ema-decay 0.9998 \
  --wait-pos-weight 6.0 \
  --val-interval 2500 \
  --checkpoint-interval 2000 \
  --resume \
  --suit-augment \
  --cuda \
  --bf16 \
  --save-dir checkpoints/v1_sl \
  --output checkpoints/v1_sl/v1_sl.safetensors

# 3. Stage 2: Offline MPO & EB-Shrunk AdvHead (50,000 steps @ B=1024, beta_mpo=4.0, lambda_shrink=4e-4)
./target/release/janri train-v1-mpo \
  --jshard-dir /data/tenhou/jshards/train \
  --init-weights checkpoints/v1_sl/v1_sl.safetensors \
  --batch-size 1024 \
  --max-steps 50000 \
  --warmup-steps 1500 \
  --peak-lr 1.5e-4 \
  --min-lr 3e-5 \
  --beta-mpo 4.0 \
  --lambda-shrink 4e-4 \
  --llrd-decay 0.88 \
  --wd-backbone 0.0 \
  --wd-critic 1e-4 \
  --ema-decay 0.9995 \
  --checkpoint-interval 2000 \
  --resume \
  --suit-augment \
  --cuda \
  --bf16 \
  --save-dir checkpoints/v1_mpo \
  --output models/janri_v1_offline.safetensors

# 4. Stage 3: Online Self-Play KL-PPO (384 games/ep × 1,200 epochs = 460,800 半庄)
# 启用每 50 轮 128 组复式牌山门控滚动重锚定、35% 离线考官保底抽样、尾段退火快照与每 10 轮原子断点 (--resume)
./target/release/janri train-v1-ppo \
  --init-weights models/janri_v1_offline.safetensors \
  --num-envs 384 \
  --epochs 1200 \
  --batch-size 1024 \
  --ppo-epochs 2 \
  --lr-top-backbone 1.5e-5 \
  --lr-policy 1.5e-5 \
  --lr-critic 1.2e-4 \
  --llrd-decay 0.88 \
  --wd-backbone 0.0 \
  --wd-critic 1e-4 \
  --gae-lambda 0.95 \
  --clip-eps 0.18 \
  --beta-kl 0.015 \
  --pfsp-ratio 0.45 \
  --examiner-floor-prob 0.35 \
  --active-league-cohort 4 \
  --magnet-update-interval 50 \
  --magnet-eval-wall-sets 128 \
  --ema-decay 0.999 \
  --tail-fraction 0.15 \
  --tail-lr-scale 0.20 \
  --tail-ema-decay 0.9999 \
  --tail-save-interval 25 \
  --eval-anchor models/janri_v1_offline.safetensors \
  --eval-interval 25 \
  --eval-wall-sets 128 \
  --checkpoint-interval 10 \
  --resume \
  --cuda \
  --bf16 \
  --save-dir checkpoints/v1_ppo \
  --output models/janri_v1_ppo.safetensors
```

---

## Step 2：`Janri v2` 多规则 `R-NaD` 自博弈后训练（热启动路线 A/B 与从零直训路线 C）

### 2.1 路线 A / B：基于 `janri_v1_ppo` 零损失热启动（标准生产配置）

获得 `models/janri_v1_ppo.safetensors` 后，直接从在线强化学习模型启动 `train-v2-rnad`（无需再将离线模型放入对手池，避免中后期算力浪费在针对低段离线漏洞的剥削上）。训练器会自动执行零损失热启动升级：
- 注入零初始化精细扩展茎 `V2ExtraStem`、`128` 步 $S_3$ 等变 `EventHistory` 注意力编码器与全动作等变残差头（`37..=45`，含有序搭子吃牌评分器），并以 `--v2-side-lr-mult 3.5` 加速新侧支特征吸收；
- 将全网 `RMSNorm` 升级为零初始化 `AdaRMSNorm(x, Δw)`；
- 挂载编译期防剧透 `OracleHandsView` 驱动的零初始化残差双头 Critic $V_{\text{oracle}}$、局首无污染四家双零和记分牌势函数头 `TableValueHead` ($V_{\text{table}}$) 与按局等权 `51`-bin `HL-Gauss` 单局净分差头，在前 `4` 轮（`--warmup-critic-epochs 4`）冻结 Actor 平稳预热 Critic 后启用 `--kyoku-bootstrap-mix 0.70` 跨局软截断引导；
- 以确定性赛制常数 $\text{rms}(w)$ 对齐跨规则物理优势尺度并配 `--eta-rnad 0.018` 锁死纳什不动点，同时结合双锚点磁铁不退化门控（同时对上一代磁铁与初始 `janri_v1_ppo` 校验 `AIVAT >= 0`）与长尾 `20% -> 5%` 锚点陪练保底防止非传递性风格漂移：

```bash
mkdir -p checkpoints/v2_rnad

# 大规模多规则冲顶示例：512 games/ep × 6,000 epochs = 3,072,000 场多规则对局
./target/release/janri train-v2-rnad \
  --warm-start models/janri_v1_ppo.safetensors \
  --examiner-floor-prob 0.20 \
  --examiner-floor-end-prob 0.05 \
  --no-examiner-retire \
  --active-league-cohort 4 \
  --warmup-critic-epochs 4 \
  --rulesets tenhou-hanchan,riichi-dev-openskill,mahjong-soul,m-league,dirichlet \
  --ruleset-probs 0.30,0.25,0.15,0.20,0.10 \
  --human-ce-weight 0.0 \
  --num-envs 512 \
  --epochs 6000 \
  --ppo-epochs 2 \
  --batch-size 1024 \
  --lr-top-backbone 1.5e-5 \
  --lr-policy 1.5e-5 \
  --lr-critic 1.2e-4 \
  --v2-side-lr-mult 3.5 \
  --llrd-decay 0.88 \
  --wd-backbone 0.0 \
  --wd-critic 1e-4 \
  --gae-lambda 0.95 \
  --clip-eps 0.18 \
  --eta-rnad 0.018 \
  --entropy-floor 0.26 \
  --entropy-coef-max 0.015 \
  --exploiter-prob 0.0 \
  --kyoku-bootstrap-mix 0.70 \
  --oracle-alpha-start 0.5 \
  --oracle-alpha-end 0.2 \
  --pfsp-ratio 0.25 \
  --magnet-update-interval 120 \
  --magnet-eval-wall-sets 1250 \
  --league-snapshot-interval 30 \
  --max-league-snapshots 24 \
  --ema-decay 0.9995 \
  --tail-fraction 0.15 \
  --tail-lr-scale 0.20 \
  --tail-ema-decay 0.9999 \
  --tail-save-interval 25 \
  --max-tail-checkpoints 24 \
  --eval-anchor models/janri_v1_ppo.safetensors \
  --eval-rulesets tenhou-hanchan,riichi-dev-openskill,mahjong-soul,m-league \
  --eval-interval 100 \
  --eval-wall-sets 1250 \
  --checkpoint-interval 10 \
  --threads 32 \
  --resume \
  --cuda \
  --bf16 \
  --save-dir checkpoints/v2_rnad \
  --output models/janri_v2_rnad.safetensors
```

### 2.2 路线 C：零人类数据从零直训 `Janri v2`（Tabula Rasa Pure Self-Play）

若希望完全不接触任何人类牌谱或 `v1` 预训练权重、直接从随机初始化的 `25.29M` `Janri v2` 网络靠纯自博弈涌现棋力，只需省略 `--warm-start` 启动 `train-v2-rnad`。

> **⚠️ 从零直训（Tabula Rasa）与 `v1` 热启动的 4 项核心超参数差异**：
> 1. **关闭分层衰减与侧支倍增，提高主干初始学习率**：热启动使用 `1.5e-5` 与 `--llrd-decay 0.88` 是为了保护已习得特征（底层茎干仅 `~3.2e-6`）；随机初始化时全网亟待从零构建牌效表征，应设 **`--llrd-decay 1.0 --v2-side-lr-mult 1.0`** 并将学习率提高至 **`--lr-top-backbone 1e-4 --lr-policy 1e-4 --lr-critic 3e-4`**；
> 2. **零 Actor 冻结预热、零随机初始考官保底**：省略 `--warm-start` 时，引擎内部已自动跳过 Actor 冻结预热（`effective_warmup_epochs = 0`）且绝不会将 `t=0` 随机策略设为保底考官；命令行中同样建议显式指定 **`--warmup-critic-epochs 0 --examiner-floor-prob 0.0 --examiner-retire-epochs 0`**；
> 3. **加快早期磁铁拔桩频率**：从随机策略向基础向听牌效跃迁阶段策略进化极快，建议将磁铁更新周期缩短为 **`--magnet-update-interval 30 --magnet-eval-wall-sets 250 --league-snapshot-interval 15`**，避免旧随机磁铁的 KL 拉力拖慢早期爬升；
> 4. **算力预算预期（`5× ~ 10×`）**：在无人类先验引导下纯靠半庄终局顺位奖励从零涌现复合形牌效、副露判断与弃和读牌，通常需要 **`1,500 万 ~ 3,000 万` 场多规则半庄**（如 `--num-envs 512 --epochs 30000` 起，建议搭配 **[多显卡加速与跨网热插拔集群](./distributed-multi-gpu.md)** 并行采样）。

```bash
mkdir -p checkpoints/v2_tabula_rasa models

# 零人类数据纯自博弈示例：512 games/ep × 30,000 epochs = 15,360,000 场多规则半庄
./target/release/janri train-v2-rnad \
  --warmup-critic-epochs 0 \
  --examiner-floor-prob 0.0 \
  --examiner-retire-epochs 0 \
  --active-league-cohort 4 \
  --rulesets tenhou-hanchan,riichi-dev-openskill,mahjong-soul,m-league,dirichlet \
  --ruleset-probs 0.30,0.25,0.15,0.20,0.10 \
  --human-ce-weight 0.0 \
  --num-envs 512 \
  --epochs 30000 \
  --ppo-epochs 2 \
  --batch-size 1024 \
  --lr-top-backbone 1e-4 \
  --lr-policy 1e-4 \
  --lr-critic 3e-4 \
  --v2-side-lr-mult 1.0 \
  --llrd-decay 1.0 \
  --wd-backbone 0.01 \
  --wd-critic 1e-4 \
  --gae-lambda 0.95 \
  --clip-eps 0.18 \
  --eta-rnad 0.012 \
  --entropy-floor 0.26 \
  --entropy-coef-max 0.015 \
  --exploiter-prob 0.0 \
  --kyoku-bootstrap-mix 0.70 \
  --oracle-alpha-start 0.5 \
  --oracle-alpha-end 0.2 \
  --pfsp-ratio 0.25 \
  --magnet-update-interval 30 \
  --magnet-eval-wall-sets 250 \
  --league-snapshot-interval 15 \
  --max-league-snapshots 24 \
  --ema-decay 0.9995 \
  --tail-fraction 0.15 \
  --tail-lr-scale 0.15 \
  --tail-ema-decay 0.9999 \
  --tail-save-interval 50 \
  --max-tail-checkpoints 24 \
  --eval-rulesets tenhou-hanchan,riichi-dev-openskill,mahjong-soul,m-league \
  --eval-interval 250 \
  --eval-wall-sets 500 \
  --checkpoint-interval 20 \
  --threads 32 \
  --resume \
  --cuda \
  --bf16 \
  --save-dir checkpoints/v2_tabula_rasa \
  --output models/janri_v2_tabula_rasa.safetensors
```

### 2.3 全状态无损断点续训 (`--resume`) 与中途动态调参指南（加钟 / 提前退火收官）

对于持续数小时至数十小时的百万局级训练，`Janri` 全套管线均内置了纯 `.safetensors` + `.json` 全状态原子断点恢复机制（零外部运行时或动态代码反序列化依赖）：
- **离线监督与 MPO 管线（`train-v1-sl` / `train-v1-mpo`）**：每隔 `--checkpoint-interval`（默认 `2,000` 步）向 `<save_dir>/resume/` 原子保存 `master.safetensors`、`ema.safetensors`、完整 `FP32` AdamW 一阶/二阶动量与 `step_resume.json`；
- **在线强化学习管线（`train-v1-ppo` / `train-v2-rnad`）**：每隔 `--checkpoint-interval` 轮（及每次磁铁门控检查点）向 `<save_dir>/resume/` 原子保存：
  - `master.safetensors`、`ema.safetensors`、`magnet.safetensors` 与固定评测标尺 `eval_anchor.safetensors`；
  - `optim_exp_avg.safetensors` 与 `optim_exp_avg_sq.safetensors`（完整 `FP32` AdamW 动量 + 逐参数 `param_steps`）；
  - `league/*.safetensors`（`OpponentLeague` 全部历史快照与置顶考官权重、成对胜率 `win_score_ema`、动态 `Elo` 与对局场数）。
- 命令中携带 `--resume` 标志时：若 `<save_dir>/resume/` 尚不存在则自动从头开跑；若中途断电或手动 `Ctrl+C` 调整调度参数后重跑，自动无损恢复全部动量、磁铁、评测锚点与对手池，并在原有 `metrics.jsonl` 与 `dashboard.html` 曲线上无缝续写。

#### 核心调度与退火超参数速查表（`train-v1-ppo` 与 `train-v2-rnad` 通用）

| CLI 参数 | CLI 缺省值 | 生产推荐值与实战自定义语义 |
| :--- | :---: | :--- |
| `--epochs` / `--num-envs` | `100` / `64` | 生产推荐：`v1` 为 `1200 × 384`（`460,800` 场），`v2` 热启动为 `6000 × 512`（`3,072,000` 场；内部滚动桌池并发上限 `512`） |
| `--ppo-epochs` / `--temperature` | `2` / `1.0` | 每批自博弈轨迹的优化复用遍数与采样温度 |
| `--magnet-update-interval` / `--magnet-eval-wall-sets` | `50` (`v1`) / `25` (`v2`)，每赛制 `128` | 生产推荐 `v2` 设 **`120` 轮 + 每赛制 `1250` 簇**（四活跃赛制合计 **`20,000` 场对称复式 `AIVAT`** 双锚点不退化门控校验后滚动晋升磁铁） |
| `--examiner-floor-prob` / `--no-examiner-retire` | `0.35` (`v1`) / `0.25` & `120` 轮退役 (`v2`) | `v1` 常驻 `35%` 离线考官；`v2` 热启动生产推荐 `--examiner-floor-prob 0.20 --examiner-floor-end-prob 0.05 --no-examiner-retire` 长尾保留锚点防风格漂移（或省略 `--no-examiner-retire` 按指定轮次自动退役） |
| `--league-snapshot-interval` / `--max-league-snapshots` | `10` (`v1`) / `20` (`v2`)，`24` | 生产推荐 `v2` 每 **`30` 轮**向 PFSP 历史对手池压入新 EMA 快照，保留跨纪元分层快照上限 `24` 枚 |
| `--tail-fraction` | `0.15` | 最后多少比例的轮次进入尾段余弦退火收官期（当 `epoch / epochs >= 1 - tail_fraction` 时激活） |
| `--tail-lr-scale` / `--tail-ema-decay` | `0.20` / `0.9999` | 尾段退火期的终末学习率缩放倍率与超长窗口 EMA 衰减系数（常规期 `v2` 默认 `--ema-decay 0.9995`） |
| `--tail-save-interval` / `--max-tail-checkpoints` | `25` / `24` | 尾段退火期内每隔多少轮落盘一枚 `tail_epoch_XXXX.safetensors` 及磁盘最大保留快照上限（超限时自动最小间隔稀疏化，首尾必留） |
| `--eta-rnad` / `--kyoku-bootstrap-mix` / `--v2-side-lr-mult` | `0.018` / `0.70` / `3.5` | (`v2` 专用) 配合 $\text{rms}(w)$ 物理尺度对齐的纳什磁铁 KL 系数、跨小局双零和 $V_{\text{table}}$ 软截断比例与新增零初始化 `v2` 侧支学习率倍率 |

#### 实战技巧 1：如何提前切入尾段退火收官（Early Cooldown & Soup Harvest）
因为退火进度按当前轮次占比 $p = E / \text{epochs} \ge 1 - \text{tail\_fraction}$ 动态计算，当你在 `janri board` 实时看板上观察到第 $E$ 轮（例如第 `850` 轮）对固定锚点的 `+pt` 曲线已经充分收敛横盘、希望**立刻切入尾段退火收官攒 `tail_*.safetensors` 做 Model Soup** 时：
1. 按 `Ctrl+C` 中断训练进程（自动保留最近一次 `--checkpoint-interval` 原子断点 $E_{\text{ckpt}}$）；
2. 保持 `--resume` 与 `--save-dir` 不变，将 `--epochs` 改为：
   $$
   \text{epochs}_{\text{new}} = \left\lceil \frac{E_{\text{ckpt}}}{1 - \text{tail\_fraction}} \right\rceil
   $$
   例如在 $E_{\text{ckpt}} = 850$、$\text{tail\_fraction} = 0.15$ 时，将 `--epochs` 设为 `1000`（`850 / 0.85 = 1000`）并搭配 `--tail-save-interval 15` 重启：进程恢复后的第 1 轮即处于 `85.0%` 进度，**零损失原地激活 `0.20x` 余弦降学习率与 `EMA(0.9999)` 尾段快照采集**，跑完最后 `150` 轮即可直接执行 `janri soup`！

#### 实战技巧 2：如何中途动态延长训练（加钟 / Dynamic Horizon Extension）
反之，若训练跑到中后段（甚至刚跨入退火期）发现看板上的 `tenhou_7dan_pt_ev` 与 `m_league_pt_ev` 仍在陡峭爬升：
- 只需中断进程，保持 `--resume` 直接**将 `--epochs` 调大**（例如从 `1500` 调大至 `2500`）重新运行即可；
- 若调大 `--epochs` 后当前恢复轮次重新落回新总轮次的 `1 - tail_fraction` 之前，训练器会自动重置退火状态位并自动清理旧退火期提前生成的 `tail_epoch_*.safetensors` 文件，确保最终 `janri soup` 仅融合新总轮次真正收官阶段的尾段快照。

---

## Step 3：复式牌山验证的贪心模型汤与纯净推理权重导出 (`janri soup`)

在 `train-v2-rnad` 最后 `15%` 尾段退火期间，`checkpoints/v2_rnad/tail_*.safetensors` 中默认以无损 `FP32` 精度保存了一系列 `EMA(0.9999)` 候选快照。运行 `janri soup` 在保留的 4 座对称复式验证牌山种子上以 GPU `BF16` 高吞吐执行跨规则贪心融合，并自动剥离训练专用的 `V_oracle` 分支参数（默认输出无损 `FP32` 权重；如需导出半体积 `BF16` 部署文件可追加 `--save-bf16`）：

```bash
./target/release/janri soup \
  --candidates-dir checkpoints/v2_rnad \
  --pattern "tail_*.safetensors" \
  --max-candidates 16 \
  --eval-rulesets tenhou-hanchan,riichi-dev-openskill,mahjong-soul,m-league \
  --duplicate-seeds 500 \
  --strip-oracle-critic \
  --cuda \
  --bf16 \
  --output models/janri_v2_soup.safetensors
```

> **提示**：`janri soup` 采用**流式按需加载 + `FP64` 累加平均**（常驻内存 `< 300 MB`），并通过 `--max-candidates 16`（设为 `0` 则评测目录内全部匹配文件）在候选数过多时按轮次均匀抽样，兼顾统计显著性与约 20~30 分钟的快速融合耗时。同样也可对 `checkpoints/v1_ppo` 下的尾段快照运行 `--eval-rulesets tenhou-hanchan` 执行单规则贪心融合。

完成导出后，建议最后运行一次跨后端数值一致性校验，即可将 `models/janri_v2_soup.safetensors` 直接分发给 `--features pure-cpu` 生产服务器或 `janri riichi-dev` 在线守护进程。

---

## Step 4：纯 Rust 实时折线图看板 (`janri board`)、离线 `dashboard.html` 与健康度监控指南

`Janri` 内置了 **100% 纯 Rust 原生、零外部服务/CDN 依赖** 的可视化遥测看板系统。所有训练命令（`train-v1-sl`、`train-v1-mpo`、`train-v1-ppo`、`train-v2-rnad`）在运行过程中均会自动向 `--save-dir`（若未指定则写至 `<output_stem>.telemetry/`）实时写出两类文件：
- **`metrics.jsonl`**：按行追加的结构化时序记录，包含 `meta`（实验元数据）、`train`（每步/每轮优化指标与吞吐 ETA）、`eval`（周期性对固定基准的 4 座对称复式战力、`95% CI` 置信上下限及 `TacticalStats` 雀风攻防指标）与 `event`（`warmup_unfreeze`、`magnet_accept`、`magnet_reject`、`tail_cooldown_start` 里程碑标记）；
- **`dashboard.html`**：随训练原子更新的单文件离线交互式 SVG 折线图看板，无需启动任何服务、无需联网即可直接在浏览器双击打开。

### 4.1 启动 `janri board` 多实验实时交互看板

训练启动后，在另一终端运行内置的轻量级 HTTP 看板服务（内存占用 `< 5 MB`，自动递归发现目录下全部实验，每 2 秒按字节偏移增量拉取新增记录无闪烁刷新）：

```bash
# 实时监控 checkpoints/ 下所有训练实验，浏览器访问 http://127.0.0.1:6006
./target/release/janri board \
  --logdir checkpoints \
  --port 6006

# 可选：训练结束后将多个实验打包为单个离线对比网页
./target/release/janri board \
  --logdir checkpoints \
  --export-static checkpoints/comparison_dashboard.html
```

看板原生提供四大监控分区（支持左侧多实验同屏叠图、EMA 平滑滑块、鼠标悬停十字准星精确读数、里程碑竖线标注以及一键导出矢量 `.svg` 图表）：
1. **战力爬升与 `95% CI` 置信阴影带**：对固定锚点（`--eval-anchor`，省略时默认锁定 `t=0` 初始权重）在固定种子复式牌山上的各赛制原生净胜效用 `mean_utility ± 95% CI`、天凤七段净胜 `tenhou_7dan_pt_ev ± 95% CI`、凤凰桌等价安定段位 `tenhou_phoenix_stable_dan`、雀魂玉/王座雀圣含素点净胜 `majsoul_pt_ev ± 95% CI`、`riichi.dev` OpenSkill `mean_rank ± 95% CI`、零和 `M-League` 马点 `m_league_pt_ev ± 95% CI` 以及一位/四位/击飞率演变（顶栏胶囊与侧边栏支持按 `tenhou-hanchan`、`mahjong-soul`、`riichi-dev-openskill`、`m-league` 或任意动态发现的评测赛制一键切换）；
2. **雀风攻防与多规则分叉监控**：和牌率 `win_rate`、放铳率 `deal_in_rate`、副露率 `call_rate`、立直率 `riichi_rate`、流局听牌率、All-Last 首位亲家速攻副露率以及平均和牌素点 vs 平均放铳失点（直观观察 `AdaRMSNorm(Δw)` 在天凤与 M-League 之间的风格分化）；
3. **强化学习与监督训练深度健康度**：`policy_loss`（含验证集曲线）、双头价值损失（$V_{\text{public}}$ vs $V_{\text{oracle}}$）、磁铁相对熵 `kl_div`、策略香农熵 `policy_entropy`、PPO 裁剪触发率 `clip_fraction`、梯度范数 `grad_norm`、离线 `top1_acc` 与联盟动态 `learner_elo`；
4. **算力吞吐与退火日程**：实时 `games/sec` 或 `samples/sec`、学习率曲线与预计剩余时间 `ETA`。

### 4.2 核心健康度指标诊断速查表

| 指标字段名 (`metrics.jsonl` / `V2RnadReport`) | 正常健康区间 | 物理含义与异常排查提示 |
| :--- | :---: | :--- |
| `tenhou_7dan_pt_ev` (`ci95_tenhou_7dan_pt`) | 随轮次稳步抬升，置信下界跨过 `0` | 相对固定基准锚点的 4 座对称复式净胜天凤七段配点（含 `AIVAT` 降方差值）及 `95% CI` 上下限，直接衡量真实棋力增长 |
| `kl_div` | `0.005 ~ 0.08` nats | 当前策略与当期磁铁 $\pi_{\text{reg}}^{(k)}$ 在所有非强制决策状态（`is_kl_active = !is_forced`）上的解析全分布平均 KL 散度（在 `120` 轮磁铁周期内平缓爬升，磁铁晋升后回落） |
| `policy_entropy` | `0.25 ~ 0.38` nats（平缓演进） | 活跃决策步上的平均策略香农熵（高段位模型多数巡目牌效方向明确，并由 `--entropy-floor 0.26` 护栏托底；若持续跌破 `< 0.18` 则提示过早坍缩） |
| `clip_fraction` | `2% ~ 15%` (`0.02 ~ 0.15`) | 活跃决策步中重要性比率触发 `abs(ratio - 1) > 0.18` 裁剪的比例；过高代表单步更新过猛，恒为 `0` 代表学习率过小 |
| `value_loss` vs `oracle_value_loss` | `oracle_value_loss < value_loss` (`~0.065 ~ 0.11`) | 非剧透残差头 $V_{\text{oracle}}$ 在前 `4` 轮预热期内从 `V_public` 基准迅速下探并稳定低于 `value_loss` |
| `table_value_loss` (`v2`) | `~0.88 ~ 1.05` | 无手牌纯记分牌势函数 $V_{\text{table}}$ 拟合半庄终局顺位的固有配牌方差物理底噪（预热完成后用于跨局洗牌边界 GAE 截断） |
| `hl_gauss_loss` (`v2`) | `~4.4 ~ 4.8` | 公开特征与 `OracleCritic` 双头 `51`-bin 高斯平滑单局净分差软交叉熵之和（`2 × CE`）的正常收敛区间 |
| `top1_acc` (`SL` / `MPO`) | 随步数稳步上升 | 网络合法动作 `argmax` 与人类实战动作或 MPO 倾斜目标策略的 Top-1 一致率 |
| `magnet_updates` & `learner_elo` | 磁铁稳步晋升，`Elo ≈ 1480 ~ 1600+` | 通过 4 座复式牌山不退化门控（$\overline{\Delta u}_{\text{AIVAT}} \ge -10^{-4}$）的累计晋升次数与相对 PFSP 历史联盟池的动态 Elo |
