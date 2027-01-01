# 端到端训练与复现操作手册

本手册列出三条完整训练路径：
- **路线 A（牌谱预训练 + 自博弈，四麻/三麻通用）**：`make-v2-shards -> train-v2-sl -> train-v2-vrpo -> soup`（Step 0 + Step 2.1 + Step 2.2 + Step 3）；
- **路线 B（零牌谱从零开始纯自对弈，四麻/三麻通用）**：不依赖人类牌谱，直接 `train-v2-vrpo --warmup-critic-epochs 0 -> soup`（Step 0 + Step 2.3 + Step 3）；
- **路线 C（复现 `Janri v1`）**：`make-shards -> train-v1-sl -> train-v1-mpo -> train-v1-ppo`（Step 0 + Step 1）。

> **精度说明**：训练使用 `--cuda --bf16` 开启 `BF16` 矩阵乘（主权重、残差流、`ReLU²` 平方归约与优化器状态保持 `FP32`）。检查点默认存 `FP32` 以便 `EMA` 与模型汤平均；部署导出可用 `--save-bf16 --strip-oracle-critic`。

---

## Step 0：编译 `libtorch` 后端与校验牌谱

```bash
export LIBTORCH=/opt/libtorch/libtorch
export LD_LIBRARY_PATH="${LIBTORCH}/lib:${LD_LIBRARY_PATH}"

RUSTFLAGS="-C target-cpu=native" \
  cargo build --release -p janri-cli --features libtorch

./target/release/janri verify-logs \
  --dir /data/tenhou/phoenix_00a9 \
  --ruleset tenhou-hanchan \
  --limit 100000 \
  --threads 16
```

---

## Step 1：复现 `Janri v1` (`janri_v1_offline` & `janri_v1_ppo`)

```bash
mkdir -p checkpoints/v1_sl checkpoints/v1_mpo checkpoints/v1_ppo models \
         /data/tenhou/jshards/train /data/tenhou/jshards/val

# 1. 按年份切分训练与验证 .jshard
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

# 2. Foundation SL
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
  --cuda --bf16 \
  --save-dir checkpoints/v1_sl \
  --output checkpoints/v1_sl/v1_sl.safetensors

# 3. Offline MPO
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
  --cuda --bf16 \
  --save-dir checkpoints/v1_mpo \
  --output models/janri_v1_offline.safetensors

# 4. Online KL-PPO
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
  --cuda --bf16 \
  --save-dir checkpoints/v1_ppo \
  --output models/janri_v1_ppo.safetensors
```

---

## Step 2：训练 `Janri v2` (`make-v2-shards -> train-v2-sl -> train-v2-vrpo`)

### 2.1 Stage 1：打包 `.jv2shard` 与序列预训练 (`train-v2-sl`)

```bash
mkdir -p /data/tenhou/v2_shards checkpoints/v2_sl

# 1. 清洗、校验并打包天凤 .zip / .mjson(.gz)
./target/release/janri make-v2-shards \
  --mjson-dir /data/tenhou/phoenix_zips \
  --out-dir /data/tenhou/v2_shards \
  --games-per-shard 16384 \
  --max-train-year 2025 \
  --threads 32

# 2. 双卡序列预训练（单 24GB 卡改用 --cuda-devices 0 --microbatch-kyokus 8 --grad-accum-per-gpu 12）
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
  --cuda --cuda-devices 0,1 --bf16 \
  --save-dir checkpoints/v2_sl \
  --output checkpoints/v2_sl/v2_sl_best.safetensors
```

### 2.2 Stage 2：全动作双重鲁棒 `VRPO` (`train-v2-vrpo`)

先执行 `48` 轮冻结 Actor 的 Critic 预热（Stage B，结束时自动硬同步 Critic EMA 并落盘 `stage_b_warmed_v3.safetensors`），随后进入四赛制 + Dirichlet 联合自博弈与 `20%` PFSP 联赛池（Stage C），每 `100` 轮执行天凤 `10,000` 局与其余三赛制各 `1,000` 局复式 `AIVAT` 评测。

单张 24GB 卡（如 RTX 3090 Ti）启动命令：

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p checkpoints/v2_vrpo models

./target/release/janri train-v2-vrpo \
  --init-weights checkpoints/v2_sl/v2_sl_best.safetensors \
  --warmup-critic-epochs 48 \
  --t-stable 600 \
  --epochs 848 \
  --games-per-epoch 128 \
  --max-concurrent-tables 128 \
  --actor-macro-steps 4 \
  --critic-macro-steps 16 \
  --microbatch-kyokus 16 \
  --ppo-epochs 1 \
  --critic-passes 2 \
  --critic-replay-games 1024 \
  --actor-lr 1.5e-4 \
  --critic-lr 2.5e-4 \
  --muon-wd 0.01 \
  --max-grad-norm 1.0 \
  --alpha-min 0.0010 \
  --alpha-max 0.0030 \
  --lambda-kyoku 1.0 \
  --gamma 1.0 \
  --gae-lambda 0.99 \
  --sim-claim-rho-max 4.0 \
  --q-loss-coef 1.0 \
  --aux-loss-coef 0.25 \
  --rulesets tenhou-hanchan,riichi-dev-openskill,mahjong-soul,m-league,dirichlet \
  --ruleset-probs 0.30,0.20,0.20,0.20,0.10 \
  --pfsp-ratio 0.20 \
  --ema-decay 0.996 \
  --tail-ema-decay 0.9985 \
  --tail-save-interval 20 \
  --eval-anchor models/janri_v1_ppo.safetensors \
  --eval-rulesets tenhou-hanchan:2500,riichi-dev-openskill:250,m-league:250,mahjong-soul:250 \
  --eval-interval 100 \
  --checkpoint-interval 10 \
  --resume \
  --cuda --bf16 \
  --save-dir checkpoints/v2_vrpo \
  --output models/janri_v2_ftt.safetensors
```

### 2.3 路线 B：从零开始纯自对弈训练（无人类牌谱）

`train-v2-vrpo` 不强制要求人类牌谱预训练。省略 `--init-weights` 时，训练器调用 `JanriWeights::init` 从零创建一个全新的 `v2_arch_version = 3` 模型（`311` 个张量、`69.91M` 参数；主干与 Actor 读出权重采用 Xavier 随机初始化，`pub_value.fc2`、`table_value.fc3` 与 `cond_gb` 零初始化），完全依赖自对弈终局奖励学习：

- 必须显式传入 `--warmup-critic-epochs 0`（CLI 默认值为 `48`），跳过冻结 Actor 的 Critic 预热阶段，让 Actor 与 `Q_oracle` 从第 1 轮起同步演化；
- **建议放宽温度区间至 `--alpha-min 0.0010 --alpha-max 0.0100`**：牌谱热启动默认 `[0.0010, 0.0030]` 旨在锚定人类牌效，而从零纯自对弈没有预设牌谱先验，把上界放宽到 `0.0100`（`0.40 pt_7d / nat`）可以让高 $\alpha$ 牌桌在早期维持充足的玻尔兹曼探索，尽快发现立直、役种与副露结构；同时低 $\alpha$ 牌桌同步收敛到精细博弈均衡，评估与部署仍自动取内点 `v2_eval_alpha = min(1.2 * 0.0010, 0.0100) = 0.0012`；
- 从随机策略起步时建议适当加大每轮对局数与训练总步数（例如 `--games-per-epoch 256`、`--t-stable 3000 --epochs 6000`），多卡或配合 `janri worker` 可进一步提高吞吐；单张 24GB 显卡可保持 `--max-concurrent-tables 128` 以限制 KV 缓存显存；
- 保留 `--pfsp-ratio 0.20`，使早期策略与历史快照池持续对弈避免循环遗忘；
- `--eval-anchor` 可省略（默认以 `t = 0` 初始随机权重为复式评测锚点，保持其原始 `v2_eval_alpha`），也可传入已有权重路径作为固定标尺；
- 若要从零训练三人麻将，直接追加 `--sanma` 即可。

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p checkpoints/v2_zero models

./target/release/janri train-v2-vrpo \
  --warmup-critic-epochs 0 \
  --t-stable 3000 \
  --epochs 6000 \
  --games-per-epoch 256 \
  --max-concurrent-tables 128 \
  --actor-macro-steps 4 \
  --critic-macro-steps 16 \
  --microbatch-kyokus 16 \
  --alpha-min 0.0010 \
  --alpha-max 0.0100 \
  --pfsp-ratio 0.20 \
  --checkpoint-interval 20 \
  --tail-save-interval 50 \
  --cuda --bf16 \
  --save-dir checkpoints/v2_zero \
  --output models/janri_v2_zero.safetensors
```

### 2.4 三人麻将迁移（四麻权重热启动）

同时传入 `--sanma --init-weights <未剥离 Q_oracle 的 4P 权重>`（例如四麻 `<save_dir>/latest_ema.safetensors` 或 `janri soup --keep-oracle-critic` 导出的全量权重，避免 `Q_oracle` 被随机重置），加载器自动调用 `adapt_4p_to_3p_sanma()` 切换到 `num_players = 3`、克隆 33 对未训词向量（`kita_count = 1..=8` 与 `east_only = 1`）、折叠四麻基准并清零价值头条件切片、初始化 `682: KITA` 相对偏置；也可先用 `make-v2-shards --sanma` 打包天凤三麻 `00b9` 牌谱跑 `train-v2-sl --sanma`。

### 2.5 断点续训与退火窗口调整

每 `--checkpoint-interval` 轮在 `<save_dir>/resume/` 原子保存 `master.safetensors`、`ema.safetensors`、`optim_exp_avg.safetensors`、`optim_exp_avg_sq.safetensors`、`critic_replay.bin`（魔数 `JV2CRPL3`；读到旧格式 `JV2CRPL1` / `JV2CRPL2` 时会提示并平滑以空缓冲启动）、`league/*.safetensors` 与 `resume_state.json`，同时更新 `<save_dir>/latest_ema.safetensors`（`FP32`）和 `latest_deploy_bf16.safetensors`（剥离 `ftt.q_oracle.*`）。

携带 `--resume` 重启时：
- 当 `stage_c_idx <= t_stable` 时，$f(i) = 1.0$；在到达 `t_stable` 前调大 `--t-stable` 和 `--epochs` 不改变此前任何一轮的更新数值；
- 当 `stage_c_idx > t_stable` 时，进入退火尾段（`tail_ema_decay = 0.9985`），每 `--tail-save-interval` 轮写出 `tail_epoch_*.safetensors`。若续训时调大 `--t-stable` 使当前轮次退回高原期，会自动清理早产的 `tail_epoch_*.safetensors`。

---

## Step 3：模型汤融合与部署导出 (`janri soup`)

*(三麻汤融合需额外传入 `--sanma` 并省略四麻 V1 `--anchor`，或传入四麻 `v2` `--anchor`；若需保留 6 层 `ftt.q_oracle.*` 供下游迁移续训，请显式加上 `--keep-oracle-critic`。)*

```bash
./target/release/janri soup \
  --candidates-dir checkpoints/v2_vrpo \
  --pattern "tail_epoch_*.safetensors" \
  --max-candidates 16 \
  --anchor models/janri_v1_ppo.safetensors \
  --eval-rulesets tenhou-hanchan,riichi-dev-openskill,mahjong-soul,m-league \
  --duplicate-seeds 250 \
  --strip-oracle-critic \
  --cuda --bf16 \
  --output models/janri_v2_soup.safetensors
```

---

## Step 4：看板与日志指标 (`janri board`)

训练实时写出 `<save_dir>/metrics.jsonl` 与离线 `<save_dir>/dashboard.html`，也可启动本地 Web 看板：

```bash
./target/release/janri board --logdir checkpoints --port 6006
```

| 日志字段 | 含义 |
| :--- | :--- |
| `sp` / `grad` | 自博弈采样耗时与序列评估/反向耗时（秒） |
| `clip1` / `clip2+` | 大步 1 与大步 2..M 触发 Pearson $\chi^2 > 0.015$ 门控的活跃帧比例 |
| `ent` / `ent_lo` / `ent_hi` | 活跃帧平均策略香农熵；当 `alpha_min < alpha_max` 时额外打印低/高温度子集熵（正常应满足 `ent_lo < ent_hi`） |
| `q_ora` / `pub_v` / `tbl_v` | `Q_oracle`、`pub_value` 与 `TableValueHead` 的加权 L2 损失（第 5 列素点权重 `0.25`） |
| `aux` | `detach` 旁路 `AuxHidden` 联合损失（仅在 `CriticWithPubAux` 步上求均值，用于观察主干表征是否稳定） |
| `gn_a` / `gn_c` | Actor 与 Critic 独立裁剪前的 L2 梯度范数 |
| `AIVAT_u` / `7dan_AIVAT` | 周期性复式评测相对 `--eval-anchor` 的净胜效用与天凤七段配点差 |
