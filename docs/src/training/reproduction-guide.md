# 端到端训练与复现操作手册

本手册列出从牌谱预校验、`Janri v1` 四阶段复现到 `Janri v2`（`FTT + RingHistory + Soft-VRPO + Muon`）训练、断点续训、模型汤融合与实时看板监控的完整命令。

> **复现路线选择**：
> - **路线 A（推荐：天凤凤凰卓序列预训练 + `0%` 锚点纯自博弈）**：依次执行 **`Step 2 (2.1 make-v2-shards + train-v2-sl -> 2.2 train-v2-vrpo) -> Step 3`**，先用紧凑 `.jv2shard` 分片在多卡上训练 `FTT` 底座，再进入无任何人类/V1 锚点的纯自博弈强化学习。
> - **路线 B（无牌谱环境：用已发布 `janri_v1_ppo.safetensors` 在线蒸馏预热 `Janri v2`）**：跳过牌谱打包，直接按 **`Step 2 (2.3) -> Step 3`** 执行 `train-v2-vrpo` 与 `janri soup`。
> - **路线 C（复现 `Janri v1` 基座或零先验直训 `Janri v2`）**：`Janri v1` 全链路复现见 **`Step 1`**；`Janri v2` 零先验从随机初始化直训见 **`Step 2 (2.3)`**。
>
> **精度说明**：训练时通过 `--cuda --bf16` 开启 `BF16` 混合精度计算（内部保留 `FP32` 主权重、主残差流、`ReLU²` 平方归约与 `AdamW / Muon` 状态）；落盘检查点默认采用 `FP32` 以保留尾段 `EMA` 精度供 `janri soup` 算术平均，若需直接导出半体积 `BF16` 权重可附加 `--save-bf16`。

---

## Step 0：编译 `libtorch` 后端与牌谱校验

```bash
export LIBTORCH=/opt/libtorch/libtorch
export LD_LIBRARY_PATH="${LIBTORCH}/lib:${LD_LIBRARY_PATH}"

RUSTFLAGS="-C target-cpu=native" \
  cargo build --release -p janri-cli --features libtorch

# 可选：若使用本地牌谱构建 v1 或离线 BC，先运行状态机合法掩码与计分校验
./target/release/janri verify-logs \
  --dir /data/tenhou/phoenix_00a9 \
  --ruleset tenhou-hanchan \
  --limit 100000 \
  --threads 16
```

---

## Step 1：复现 `Janri v1` 基座权重 (`janri_v1_offline` & `janri_v1_ppo`)

```bash
mkdir -p checkpoints/v1_sl checkpoints/v1_mpo checkpoints/v1_ppo models \
         /data/tenhou/jshards/train /data/tenhou/jshards/val

# 1. 按年份编年切分训练与验证 .jshard 分片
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

# 2. Stage 1: Foundation SL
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

# 3. Stage 2: Offline MPO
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

# 4. Stage 3: Online Self-Play KL-PPO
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

## Step 2：训练 `Janri v2` (`make-v2-shards -> train-v2-sl -> train-v2-vrpo`)

### 2.1 路线 A（阶段一）：打包 `.jv2shard` 序列分片与多卡监督预训练 (`train-v2-sl`)

`make-v2-shards` 直接读取天凤 `.zip`（支持 `ZIP64`）或 `.mjson(.gz)` 目录，完成 136 张牌山还原、全动作状态机校验、掉线过滤与经验贝叶斯玩家权重统计，并将 `2026` 年牌谱划分为时间外推验证集；随后 `train-v2-sl` 支持单卡或多卡数据并行（`--cuda-devices 0,1`）预训练整网与 $Q_{\text{oracle}}$：

```bash
mkdir -p /data/tenhou/v2_shards checkpoints/v2_sl

# 1. 清洗校验并打包紧凑 .jv2shard 序列分片（约 2.5 KB/半庄）
./target/release/janri make-v2-shards \
  --mjson-dir /data/tenhou/phoenix_zips \
  --out-dir /data/tenhou/v2_shards \
  --games-per-shard 16384 \
  --max-train-year 2025 \
  --threads 32

# 2. 双卡数据并行 FTT 序列预训练（单 24GB 卡可改用 --cuda-devices 0 --microbatch-kyokus 8 --grad-accum-per-gpu 6）
./target/release/janri train-v2-sl \
  --shard-dir /data/tenhou/v2_shards/train \
  --val-shard-dir /data/tenhou/v2_shards/val \
  --microbatch-kyokus 16 \
  --grad-accum-per-gpu 3 \
  --max-steps 36000 \
  --warmup-steps 1000 \
  --peak-muon-lr 1.5e-3 \
  --min-muon-lr 5e-5 \
  --peak-lr-actor 1.5e-3 \
  --peak-lr-critic 1.5e-3 \
  --ema-decay 0.9992 \
  --tail-ema-decay 0.9998 \
  --elite-tail-fraction 0.25 \
  --elite-mix-prob 0.70 \
  --elite-min-year 2019 \
  --elite-min-eb-pt 1.0 \
  --val-interval 1500 \
  --max-val-kyokus 2048 \
  --eval-anchor models/janri_v1_ppo.safetensors \
  --eval-interval 9000 \
  --eval-wall-sets 125 \
  --checkpoint-interval 1500 \
  --resume \
  --cuda \
  --cuda-devices 0,1 \
  --bf16 \
  --save-dir checkpoints/v2_sl \
  --output checkpoints/v2_sl/v2_sl_best.safetensors
```

### 2.2 路线 A（阶段二）：全桌联合 `Q-Boosting` 纯自博弈 (`train-v2-vrpo`)

加载 `v2_sl_best.safetensors`（包含已预热的独立 6 层 `ftt.q_oracle.*`），先运行 `12` 轮冻结 Actor 的 Critic 对齐（`CRITIC_WARMUP`），随后进入 `100%` 纯当前策略零滞后自博弈（`--pfsp-ratio 0.0`、`1 pass × 16 macro-steps`、`C_mikiri` 锁温 QRE、`FP32 Muon + AdamW`），每 `100` 轮在 4 个主流赛制上与 `janri_v1_ppo` 运行复式 `AIVAT` 评测：

```bash
mkdir -p checkpoints/v2_vrpo models

./target/release/janri train-v2-vrpo \
  --init-weights checkpoints/v2_sl/v2_sl_best.safetensors \
  --distill-epochs 0 \
  --warmup-critic-epochs 12 \
  --t-stable 500 \
  --epochs 1000 \
  --games-per-epoch 224 \
  --macro-steps 16 \
  --microbatch-kyokus 14 \
  --ppo-epochs 1 \
  --critic-passes 2 \
  --critic-replay-games 8192 \
  --raw-score-bonus 0.0 \
  --actor-lr 1.5e-4 \
  --critic-lr 2.5e-4 \
  --muon-wd 0.01 \
  --max-grad-norm 1.0 \
  --alpha-min 0.0024 \
  --alpha-max 0.0038 \
  --lambda-kyoku 0.25 \
  --gamma 1.0 \
  --gae-lambda 0.95 \
  --clip-eps 0.10 \
  --reverse-kl-kappa 0.02 \
  --sim-claim-rho-max 4.0 \
  --q-loss-coef 1.0 \
  --aux-loss-coef 0.25 \
  --rulesets tenhou-hanchan,riichi-dev-openskill,mahjong-soul,m-league,dirichlet \
  --ruleset-probs 0.30,0.25,0.25,0.10,0.10 \
  --pfsp-ratio 0.0 \
  --ema-decay 0.990 \
  --tail-ema-decay 0.997 \
  --tail-save-interval 10 \
  --eval-anchor models/janri_v1_ppo.safetensors \
  --eval-rulesets tenhou-hanchan,riichi-dev-openskill,mahjong-soul,m-league \
  --eval-interval 100 \
  --eval-wall-sets 125 \
  --checkpoint-interval 10 \
  --threads 20 \
  --resume \
  --cuda \
  --cuda-devices 0,1 \
  --bf16 \
  --save-dir checkpoints/v2_vrpo \
  --output models/janri_v2_ftt.safetensors
```

### 2.3 路线 B / C / 三麻迁移：无牌谱在线蒸馏、零先验直训或三人麻将训练

- **三人麻将（Sanma）热迁移与自博弈训练**：直接在 `train-v2-sl` 或 `train-v2-vrpo` 中同时传入 `--sanma --init-weights checkpoints/v2_sl/v2_sl_best.safetensors`（或 `models/janri_v2_ftt.safetensors`），加载器会自动调用 `JanriWeights::adapt_4p_to_3p_sanma()` 将同构四麻 `Janri v2` 基座无损热迁移为三麻权重（切换 `num_players = 3`，初始化拔北槽位 `682: KITA` 读出头，或使用 `make-v2-shards --sanma` 打包天凤三麻 `00b9` 牌谱跑 `train-v2-sl --sanma`），随后运行三麻多赛制自博弈；
- **无牌谱在线序列蒸馏预热**：将 `2.2` 中的 `--init-weights ... --distill-epochs 0` 替换为 `--distill-teacher models/janri_v1_ppo.safetensors --distill-epochs 54 --distill-muon-lr 1.2e-3`；
- **直接读取少量 `.mjson(.gz)` 做 Stage A 预热**：使用 `--mjson-bc /path/to/mjson_dir --distill-epochs 8`；
- **零先验从随机初始化直训**：省略 `--init-weights`、`--distill-teacher` 与 `--mjson-bc`，显式传入 `--distill-epochs 0 --warmup-critic-epochs 0`，并将 `--t-stable` 与 `--epochs` 相应调大。

### 2.4 原子断点续训 (`--resume`) 与动态退火窗口调整

每隔 `--checkpoint-interval` 轮，`train-v2-vrpo` 向 `<save_dir>/resume/` 原子写出 `master.safetensors`、`ema.safetensors`、`optim_exp_avg.safetensors`、`optim_exp_avg_sq.safetensors`、`critic_replay.bin`、`league/*.safetensors` 与 `resume_state.json`（支持 `--resume-dir A --save-dir B` 跨机/跨目录无损迁移 `8,192` 场回放池），并在 `<save_dir>/` 同步更新 `latest_ema.safetensors`（无损 `FP32`）与 `latest_deploy_bf16.safetensors`（已剥离 `ftt.q_oracle.*` 的半体积部署权重）。

携带 `--resume` 重启时：
- **进入 `FTT` Eq. (C.3) 逆比例退火尾段**：当纯自博弈轮次 $i > T_{\text{stable}}$（`--t-stable`，默认 `500`）时，Actor 学习率与裁剪阈值按 $f(i) = \min(1, T_{\text{stable}} / i)$ 退火、Critic 学习率按 $\sqrt{f(i)}$ 退火，同时切换为每轮单次 `--tail-ema-decay 0.997` 并每隔 `--tail-save-interval` 轮落盘 `tail_epoch_*.safetensors`；
- **中途调大 `--t-stable`**：若续训时调大 `--t-stable` 使当前轮次重新落回新退火起点之前，训练器会自动清理早产的旧 `tail_epoch_*.safetensors` 快照，保证候选目录仅包含新退火窗口内的检查点。

---

## Step 3：贪心模型汤融合与部署权重导出 (`janri soup`)

在 `train-v2-vrpo` 进入 $i > T_{\text{stable}}$ 退火尾段（`--tail-ema-decay 0.997`）并生成 `tail_epoch_*.safetensors` 后，运行 `janri soup` 在 4 座对称复式牌山上筛选并算术平均能严格提升跨规则平均顺位效用的检查点，同时默认剥离 `ftt.q_oracle.*` 导出部署权重：

```bash
./target/release/janri soup \
  --candidates-dir checkpoints/v2_vrpo \
  --pattern "tail_*.safetensors" \
  --max-candidates 16 \
  --anchor models/janri_v1_ppo.safetensors \
  --eval-rulesets tenhou-hanchan,riichi-dev-openskill,mahjong-soul,m-league \
  --duplicate-seeds 250 \
  --strip-oracle-critic \
  --cuda \
  --bf16 \
  --output models/janri_v2_soup.safetensors
```

---

## Step 4：实时看板 (`janri board`) 与训练日志指标说明

所有训练命令均实时写出 `<save_dir>/metrics.jsonl` 与单文件离线网页 `<save_dir>/dashboard.html`。也可启动内置轻量 HTTP 看板服务：

```bash
./target/release/janri board --logdir checkpoints --port 6006
```

`train-v2-vrpo` 每轮终端日志（`[v2-vrpo] ep ...`）与 `metrics.jsonl` 关键指标含义如下：

| 日志 / JSON 字段 | 参考健康表现 | 物理含义 |
| :--- | :---: | :--- |
| `sp` vs `grad` | 无 OOM，耗时稳定 | 当轮分布式/本地采样重放耗时与整小局序列反向更新耗时 |
| `clip` (`clip_fraction`) | **`0.8% ~ 6.0%`**（Stage C） | 活跃决策帧触发 $\lvert r_t(\theta) - 1 \rvert > 0.18$ 裁剪的平均比例（反映大 Batch `muon_lr` 步长处于信任域内） |
| `ent (lo_a / hi_a)` | **`lo_a < hi_a`**（Stage C） | 活跃帧平均策略香农熵，以及低 $\alpha$ 小局与高 $\alpha$ 小局的分层策略熵（验证闭环 QRE 温度条件化生效） |
| `q_ora` vs `pub_v` | `q_ora <= pub_v` | $Q_{\text{oracle}}(s_t, a_t)$ 与公开价值头 `pub_value` 对多步 VRPO 靶值 $G_{4,t}^{\text{VRPO},\lambda}$ 的均方误差 |
| `tbl_v` (`table_value_loss`) | `~0.28 ~ 0.35` | 局首无手牌 `TableValueHead` 拟合整场终局四顺位分布的残差 |
| `aux` (`aux_loss`) | 随轮次平稳下降 | `stop_gradient` 旁路 `AuxHidden`（待牌、持牌、危险度与终局形态）联合损失 |
| `AIVAT_u` / `7dan_AIVAT` | 随轮次逐步抬升 | 周期性跨代/同代 4 座对称复式评测相对固定 `--eval-anchor` 的无偏 `AIVAT` 净胜效用与天凤七段配点差 |
