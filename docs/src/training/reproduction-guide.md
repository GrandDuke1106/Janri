# 端到端训练与复现操作手册

本手册列出从牌谱预校验、`Janri v1` 四阶段复现到 `Janri v2`（`FTT + RingHistory + Soft-VRPO + Muon`）训练、断点续训、模型汤融合与实时看板监控的完整命令。

> **复现路线选择**：
> - **路线 A（推荐：用已发布 `janri_v1_ppo.safetensors` 在线蒸馏预热 `Janri v2`）**：跳过 `Step 1`，直接按 **`Step 2 (2.1) -> Step 3`** 执行 `train-v2-vrpo` 与 `janri soup`。
> - **路线 B（全链路复现：从 `.mjson` 牌谱训练 `v1` 再训练 `v2`）**：依次执行 **`Step 0 -> Step 1 -> Step 2 (2.1) -> Step 3`**。
> - **路线 C（从 `.mjson` 离线序列 BC 预热或零先验直训 `Janri v2`）**：在 `train-v2-vrpo` 中改用 `--mjson-bc` 或设 `--distill-epochs 0` 从随机初始化启动（见 **`Step 2 (2.2)`**）。
>
> **精度说明**：训练时通过 `--cuda --bf16` 开启 `BF16` 混合精度计算（内部保留 `FP32` 主权重、归约与 `AdamW / Muon` 状态）；落盘检查点默认采用 `FP32` 以保留 `EMA(0.9999)` 尾段精度供 `janri soup` 算术平均，若需直接导出半体积 `BF16` 权重可附加 `--save-bf16`。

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

## Step 2：训练 `Janri v2` (`train-v2-vrpo`)

### 2.1 路线 A / B：在线序列蒸馏预热 + `Soft-VRPO + Muon`（标准配置）

下方命令首先由 `models/janri_v1_ppo.safetensors` 运行 `54` 轮带 $S_3$ 花色增广的在线整小局序列蒸馏预热（Stage A），再运行 `6` 轮冻结 Actor 的 Critic 预热（Stage B），随后进入 **0% 老师锚点** 的多赛制 `Soft-VRPO + TableValueHead + Muon` 自博弈（Stage C），并在每 `100` 轮与 `v1_ppo` 运行 `2,000` 半庄跨代 4 座对称复式 `AIVAT` 评测（24GB 显卡推荐 `--microbatch-kyokus 8`，32GB 显卡可设为 `12`）：

```bash
mkdir -p checkpoints/v2_vrpo models

./target/release/janri train-v2-vrpo \
  --distill-teacher models/janri_v1_ppo.safetensors \
  --distill-epochs 54 \
  --warmup-critic-epochs 6 \
  --epochs 3000 \
  --games-per-epoch 112 \
  --microbatch-kyokus 12 \
  --grad-accum-steps 4 \
  --ppo-epochs 1 \
  --muon-lr 3.5e-5 \
  --distill-muon-lr 1.2e-3 \
  --lr-actor 2.0e-5 \
  --lr-critic 1.5e-4 \
  --wd-actor 0.0 \
  --wd-critic 1e-4 \
  --alpha-min 0.002 \
  --alpha-max 0.020 \
  --kyoku-bootstrap-mix 0.70 \
  --gamma 1.0 \
  --gae-lambda 0.95 \
  --clip-eps 0.18 \
  --q-loss-coef 0.50 \
  --aux-loss-coef 0.20 \
  --rulesets tenhou-hanchan,riichi-dev-openskill,mahjong-soul,m-league,dirichlet \
  --ruleset-probs 0.30,0.25,0.25,0.10,0.10 \
  --pfsp-ratio 0.20 \
  --examiner-floor-prob 0.25 \
  --examiner-retire-epochs 100 \
  --active-league-cohort 3 \
  --league-snapshot-interval 15 \
  --max-league-snapshots 24 \
  --ema-decay 0.9995 \
  --tail-fraction 0.15 \
  --tail-lr-scale 0.20 \
  --tail-ema-decay 0.9999 \
  --eval-anchor models/janri_v1_ppo.safetensors \
  --eval-rulesets tenhou-hanchan,riichi-dev-openskill,mahjong-soul,m-league \
  --eval-interval 100 \
  --eval-wall-sets 125 \
  --checkpoint-interval 5 \
  --threads 16 \
  --resume \
  --cuda \
  --bf16 \
  --save-dir checkpoints/v2_vrpo \
  --output models/janri_v2_ftt.safetensors
```

### 2.2 路线 C：`.mjson` 序列行为克隆预热或从零直训

- **使用 `.mjson` / `.mjson.gz` 牌谱做 Stage A 序列预热**：将上式中的 `--distill-teacher ...` 替换为 `--mjson-bc /path/to/mjson_dir --distill-epochs 8`；
- **零先验从随机初始化直训**：省略 `--distill-teacher` 与 `--mjson-bc`，显式传入 `--distill-epochs 0 --warmup-critic-epochs 0 --examiner-floor-prob 0.0`，并将总轮次相应调大。

### 2.3 原子断点续训 (`--resume`) 与动态总轮数调整

每隔 `--checkpoint-interval` 轮，`train-v2-vrpo` 向 `<save_dir>/resume/` 原子写出 `master.safetensors`、`ema.safetensors`、`optim_exp_avg.safetensors`、`optim_exp_avg_sq.safetensors`、`league/*.safetensors` 与 `resume_state.json`，并在 `<save_dir>/` 同步更新 `latest_ema.safetensors`（无损 `FP32`）与 `latest_deploy_bf16.safetensors`（已剥离 `ftt.q_oracle.*` 的半体积部署权重）。

携带 `--resume` 重启时：
- **提前进入尾段退火**：若在第 $E_{\text{ckpt}}$ 轮观察到评测净胜曲线已趋于平稳，可将 `--epochs` 调整为 $\lceil E_{\text{ckpt}} / (1 - \text{tail\_fraction}) \rceil$ 重启，立即进入 `0.20x` 余弦降学习率与 `EMA(0.9999)` 尾段候选采集；
- **中途延长总轮数**：若将 `--epochs` 调大后当前轮次重新落回新尾段起点 `tail_start_epoch` 之前，训练器会自动清理此前提前生成的旧 `tail_epoch_*.safetensors` 快照，保证尾段目录仅包含新收官窗口内的候选文件。

---

## Step 3：贪心模型汤融合与部署权重导出 (`janri soup`)

在 `train-v2-vrpo` 最后 `15%` 尾段期间生成 `tail_epoch_*.safetensors` 后，运行 `janri soup` 在 4 座对称复式牌山上筛选并算术平均能严格提升跨规则平均顺位效用的检查点，同时默认剥离 `ftt.q_oracle.*` 导出部署权重：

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
| `clip` (`clip_fraction`) | **`2% ~ 12%`**（Stage C） | 活跃决策帧触发 $\lvert r_t(\theta) - 1 \rvert > 0.18$ 裁剪的比例（反映 `muon_lr` 步长处于信任域内） |
| `ent (lo_a / hi_a)` | **`lo_a < hi_a`**（Stage C） | 活跃帧平均策略香农熵，以及低 $\alpha$ 小局与高 $\alpha$ 小局的分层策略熵（验证闭环 QRE 温度条件化生效） |
| `q_ora` vs `pub_v` | `q_ora <= pub_v` | $Q_{\text{oracle}}(s_t, a_t)$ 与公开价值头 `pub_value` 对多步 VRPO 靶值 $G_{4,t}^{\text{VRPO},\lambda}$ 的均方误差 |
| `tbl_v` (`table_value_loss`) | `~0.28 ~ 0.35` | 局首无手牌 `TableValueHead` 拟合整场终局四顺位分布的残差 |
| `aux` (`aux_loss`) | 随轮次平稳下降 | `stop_gradient` 旁路 `AuxHidden`（待牌、持牌、危险度与终局形态）联合损失 |
| `AIVAT_u` / `7dan_AIVAT` | 随轮次逐步抬升 | 周期性跨代/同代 4 座对称复式评测相对固定 `--eval-anchor` 的无偏 `AIVAT` 净胜效用与天凤七段配点差 |
