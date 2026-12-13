# 多显卡加速与跨网热插拔集群（可选）

`Janri` 的全部训练（`train-v1-sl`、`train-v1-mpo`、`train-v1-ppo`、`train-v2-rnad`）与 4 座对称复式评测（`eval-duplicate`、`soup`）管线**默认在单张 GPU 上即可完整闭环运行**，无需配置任何集群组件。

当你拥有单机多张显卡、局域网多台工作站，或希望临时借用无公网 IP 环境外的云端 GPU / Colab 实例加速百万局级自博弈采样与十万局级复式评测时，`Janri` 在**零新增外部第三方依赖**（直接复用仓内 `libtorch` C++20 多线程桥、`tungstenite + rustls` 与 `flate2`）的前提下提供了两套原生扩展机制。

---

## 1. 显式设备绑定与离线单机多卡数据并行 (`--cuda-device` & `--cuda-devices`)

- **单卡显式选卡 (`--cuda-device <ID>`)**：所有接受 `--cuda` 的 CLI 子命令（`bot`、`riichi-dev`、`review`、`eval-duplicate`、`train-*`、`soup`、`bench`、`worker`）均支持 `--cuda-device <ID>`（默认 `0`），可在多卡主机上将不同任务隔离绑定至指定物理显卡；
- **离线监督与 MPO 单机多卡数据并行 (`--cuda-devices 0,1,...`)**：`train-v1-sl`、`train-v1-mpo` 与推理吞吐基准 `janri bench` 原生支持 `--cuda-devices` 多卡并行。无需安装外部 `NCCL` 动态库，C++20 `libtorch_bridge` 自动在各卡初始化参数副本、多线程切分 sub-batch 并行执行 `BF16` 前向与反向传播，将梯度汇总至主卡精确加权平均后原位执行 `AdamW + GPU EMA` 并广播同步参数：

```bash
# 双卡 (GPU 0 + GPU 1) 数据并行加速 Stage 1 Foundation SL (全局 batch-size 2048，每卡 1024)
./target/release/janri train-v1-sl \
  --jshard-dir /data/tenhou/jshards/train \
  --val-jshard-dir /data/tenhou/jshards/val \
  --batch-size 2048 \
  --max-steps 200000 \
  --warmup-steps 6000 \
  --peak-lr 6e-4 \
  --min-lr 6e-5 \
  --cuda \
  --cuda-devices 0,1 \
  --bf16 \
  --suit-augment \
  --resume \
  --save-dir checkpoints/v1_sl \
  --output checkpoints/v1_sl/v1_sl.safetensors
```

---

## 2. 在线自博弈与复式评测的热插拔分布式 Worker 池 (`ws://` & `wss://`)

在 `train-v2-rnad`、`train-v1-ppo`、`eval-duplicate` 与 `soup` 阶段，算力瓶颈主要集中在多桌麻将状态机推演与神经网络批量前向采样。主节点可通过可选的 `--worker-listen <HOST:PORT>`（搭配 `--worker-token <TOKEN>` 或环境变量 `JANRI_WORKER_TOKEN`）开启轻量级 WebSocket 协调器，允许任意数量的 `janri worker` 节点在训练或评测途中**随时热插入、随时热拔出**：

- **无 Worker 零空等 + 接入零尾延迟（`max_lag <= 1` Rollover）**：
  - 未接入外部 Worker 时，主卡本地 100% 满速独立推进，零网络等待；
  - Worker 连入后在本地维护 `--num-envs`（默认 `256` 桌）滚动补位并发池以喂饱大显卡 TensorCore，并在水位线以下异步续领下一批 `32` 个确定性种子租约；
  - 当主节点收满本轮目标局数进入梯度更新时，Worker 尚未打完的在途自博弈牌局携带真实采样期 `behavior_log_prob` 自动滚入下一轮消费（严格限制策略滞后 `max_lag <= 1` 轮，且在 `Warmup 解冻` 与 `Magnet 拔桩晋升` 世代边界自动作废旧世代在途租约），彻底消除快卡等待慢卡的同步屏障尾延迟；
- **随时热拔零崩溃**：Worker 进程随时 `Ctrl+C` 退出、机器休眠断网或心跳超时，协调器自动将其未完成的确定性 `game_idx` / `wall_set` 种子退回待跑队列，主训练或评测循环零报错、零中断；
- **无损 `FP32` 紧凑重放包（主卡 `0` 重复前向推理）+ `SHA-256` 权重缓存**：
  - 权重同步采用 `2 MiB` 二进制帧分块流式传输，历史联盟快照与固定评测锚点按 `SHA-256` 内容哈希缓存在 Worker 本地 `--cache-dir`（默认 `.janri_worker_cache`，每个快照仅首次拉取一次）；
  - 自博弈回传包绝不跨网传输数 MB 的展开特征张量，而是采用 `flate2` 压缩的紧凑动作序列（约 `6 ~ 8 KB/半庄`）附加 Worker 已算出的学习者步无损 `FP32` 标量输出（`behavior_log_prob`、`v_public_pred[4]`、`v_oracle_pred[4]`、`post_kyoku_table_v_dp[4]` 及合法掩码 `ref_log_probs`）。主节点由多核 CPU 在毫秒级完成确定性状态重放还原 `PublicObs` / `HandsOnlyOracleObs`，**主卡 GPU 无需重复执行任何前向推理**即可直接进入 GAE 与反向传播。

---

### 2.1 场景 A：本机多卡或局域网多机直连 (`ws://`)

```bash
# 1. 主节点 (GPU 0)：在 train-v2-rnad (或 train-v1-ppo) 上开启 --worker-listen
#    提示：若单卡训练已在运行，只需在整 10 轮断点落盘后 Ctrl+C 带 --resume 追加 --worker-listen 重启即可 5 秒无损热开启
export JANRI_WORKER_TOKEN="replace_with_your_secret_token"

./target/release/janri train-v2-rnad \
  --resume \
  --save-dir checkpoints/v2_rnad \
  --worker-listen 0.0.0.0:7878 \
  --cuda --cuda-device 0 --bf16 \
  ... # 其余训练参数与单卡复现手册完全一致

# 2. 本机第二张显卡 (GPU 1) 或局域网工作站随时热插入（断线自动指数退避重连，随时可 Ctrl+C 热拔出）
JANRI_WORKER_TOKEN="replace_with_your_secret_token" \
./target/release/janri worker \
  --connect ws://127.0.0.1:7878 \
  --cuda \
  --cuda-device 1 \
  --bf16 \
  --num-envs 256 \
  --cache-dir .janri_worker_cache_gpu1
```

### 2.2 场景 B：免公网 IP 跨网接入云端 GPU / Colab (`cloudflared tunnel` `wss://`)

当主训练机位于家庭或实验室 NAT 内网、无公网 IP，希望随时挂接外部云 GPU 或 Colab 实例助跑时，主节点仅需监听本地回环 `127.0.0.1:7878` 并开启一条免注册 Cloudflare Quick Tunnel（`janri worker` 内置纯 Rust `rustls` TLS 客户端与 `2 MiB` 分帧协议，原生直连 `wss://` 隧道）：

```bash
# 1. 主机侧：将本地回环 127.0.0.1:7878 暴露为临时加密 wss:// 隧道（跨公网务必启用 --worker-token 鉴权！）
cloudflared tunnel --url http://127.0.0.1:7878
# 终端输出形如 https://random-words-example.trycloudflare.com 的公网隧道地址

# 2. 远端云 GPU / Colab 侧：将 https:// 替换为 wss:// 即可热接入助跑
./target/release/janri worker \
  --connect wss://random-words-example.trycloudflare.com \
  --worker-token "replace_with_your_secret_token" \
  --cuda \
  --cuda-device 0 \
  --bf16 \
  --num-envs 256 \
  --threads 8
```

### 2.3 场景 C：分布式多卡加速大规模复式评测与模型汤 (`eval-duplicate` & `soup`)

同一套 `janri worker` 节点无需重启，也可直接为十万局级 4 座对称复式牌山评测（含 13 张配牌四家轮换 `AIVAT`）与 `Greedy Model Soup` 提供近似线性的多卡吞吐扩展，且评测结果与单机运行保持逐种子统计一致：

```bash
# 主节点启动 100,000 场（25,000 组对称复式牌山簇）评测并开放 Worker 协同端口
./target/release/janri eval-duplicate \
  --challenger models/janri_v2_soup.safetensors \
  --anchor models/janri_v1_offline.safetensors \
  --ruleset tenhou-hanchan \
  --duplicate-seeds 25000 \
  --base-seed 20261211 \
  --num-envs 256 \
  --worker-listen 0.0.0.0:7878 \
  --worker-token "replace_with_your_secret_token" \
  --cuda \
  --bf16 \
  --output eval_100k_tenhou.json \
  --markdown-out eval_100k_tenhou.md
```
