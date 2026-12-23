# 多显卡加速与紧凑轨迹分布式采样

`Janri` 的全部训练（`train-v1-*`、`train-v2-vrpo`）与 4 座对称复式评测（`eval-duplicate`、`soup`）默认在单张 GPU 上即可独立运行。当存在本机多卡或跨网远端 GPU 节点时，可通过内置的设备绑定、离线多卡数据并行以及热插拔 WebSocket 采样 Worker 池扩展吞吐。

---

## 1. 显式选卡与离线单机多卡数据并行 (`--cuda-device` & `--cuda-devices`)

- **单卡绑定 (`--cuda-device <ID>`)**：所有支持 `--cuda` 的 CLI 子命令均接受 `--cuda-device <ID>`（默认 `0`），可将主训练进程与本地采样 Worker 分别绑定到同一台主机的不同物理显卡（如 `CUDA:0` 跑主训练、`CUDA:1` 跑同机采样 Worker）。
- **单机多卡数据并行 (`--cuda-devices 0,1,...`)**：`train-v2-vrpo`、`train-v2-sl`、`train-v1-sl`、`train-v1-mpo` 与 `janri bench` 支持在不依赖外部 `NCCL` 的前提下由 C++20 `libtorch_bridge` 多线程切分微批并行计算前向与反向梯度，汇总至主卡更新后同步参数：

```bash
./target/release/janri train-v1-sl \
  --jshard-dir /data/tenhou/jshards/train \
  --val-jshard-dir /data/tenhou/jshards/val \
  --batch-size 2048 \
  --max-steps 200000 \
  --cuda \
  --cuda-devices 0,1 \
  --bf16 \
  --suit-augment \
  --save-dir checkpoints/v1_sl \
  --output checkpoints/v1_sl/v1_sl.safetensors
```

---

## 2. 热插拔分布式采样 Worker 池 (`ws://` & `wss://`)

在 `train-v2-vrpo`（Stage B/C）、`train-v1-ppo`、`eval-duplicate` 与 `soup` 中，主节点可通过 `--worker-listen <HOST:PORT>`（配合 `--worker-token` 或环境变量 `JANRI_WORKER_TOKEN`）启动 WebSocket 协调器，支持任意数量的 `janri worker` 节点在运行途中动态连入或断开：

```mermaid
flowchart LR
    subgraph Master["主训练节点 (CUDA:0)"]
        direction TB
        COORD["WorkerCoordinator (ws://0.0.0.0:10100)
            BF16 XOR 差分权重下发 (~2.3 MiB/轮)"]
        REPLAY["多核 CPU 确定性高速重放
            还原整小局 V2EntityObs + OracleHandsView"]
        GRAD["no_grad 预计算 π_old & Q_oracle
            Soft-VRPO 回溯 + Muon/AdamW 反向更新"]
        COORD --> REPLAY --> GRAD
    end

    subgraph Workers["热插拔 GPU 采样节点 (本地 CUDA:1 / 远端 GPU)"]
        direction TB
        W1["同机 Worker (ws://127.0.0.1:10100)
            有状态 RingHistory T=1 批量前向"]
        W2["跨网 Worker (wss:// 或 SSH 隧道)
            动态回收空闲模型 RingPool 显存"]
    end

    COORD -- "种子租约 + BF16 XOR 增量权重" --> Workers
    Workers -- "紧凑轨迹包 (< 2 KB/半庄, 零展开张量)" --> REPLAY
```

### 核心通信与显存管理机制

1. **零张量紧凑轨迹回传协议（`< 12 KB/半庄`，实测 `< 2 KB/半庄`）**：
   - 在 `Janri v2` 中，采样 Worker 在本地 GPU 上维护有状态 `RingHistory` 池执行单步（`T = 1`）批量增量前向打牌；
   - **跨网回传严禁传输展开后的帧观测张量**：每打完一场半庄，Worker 仅回传经过压缩的 `CompactV2SelfPlayGame`（包含确定性牌山种子、规则集配置、各小局四席位采样的温度 `alpha`、已执行 `u16` 原子动作 ID 流与采样期 `old_log_prob`）；
   - 主节点收到紧凑包后，仅在主机内存中驻留 `~6 KB/半庄` 的紧凑整半庄重放记录 `V2CompactHanchanReplay`（不预先在内存中铺开全部 `FP32` 观测张量，`8,192` 场持久化跨轮 Critic 回放池 `critic_replay.bin` 仅占用 `~50 MB` 内存），并在优化阶段由多核 `Rayon` CPU 流式微批确定性重放还原 `V2EntityObs` 与容量感知防剧透 `V2OracleObs`（双端逐位一致性由单测严格验证）。
2. **`BF16` 高低字节平面 `XOR` 无损增量权重同步**：
   - 首次连接下发完整压缩权重后，后续轮次协调器将相邻轮次 `BF16` 权重按位 `XOR` 拆分为高/低字节平面再经 `flate2` 压缩传输（`48.15M` 参数的 `Janri v2` 每轮增量包仅约 **`2.3 MiB`**），Worker 解压后执行 `SHA-256` 校验确保逐比特一致；历史 PFSP 联盟快照自动落盘缓存于 `--cache-dir`。
3. **按活跃席位按需分配与 `v2_pool_clear()` 动态显存回收**：
   - `V2MultiEngineRingPool` 仅按每个模型实际控制的活跃席位数以 `32` 槽为粒度分配 `RingHistory` KV 缓存；
   - 当上一轮旧学习者模型或轮换出活跃分群的 PFSP 快照在途牌桌归零时，自动调用 `v2_pool_clear()` 立即释放其 GPU `RingPool` 缓存，使长程数千轮训练中的 Worker 显存保持平稳（建议 `24GB` 显卡设 `--num-envs 24~32`，`32GB` 显卡设 `--num-envs 64~80`）。
4. **断线无损租约回收**：任意 Worker 中途断开或重启时，协调器自动将其未完成的种子退回待采样队列，主训练循环不中断。

---

## 3. 命令行部署示例

### 3.1 同机双卡 + 远端工作站混合并网 (`train-v2-vrpo`)

```bash
export JANRI_WORKER_TOKEN="replace_with_your_secret_token"

# 1. 主节点：运行 train-v2-vrpo 并监听 10100 协调端口（支持 --cuda-devices 0,1 双卡梯度累加或 --cuda-device 0 单卡）
./target/release/janri train-v2-vrpo \
  --init-weights checkpoints/v2_sl/v2_sl_best.safetensors \
  --distill-epochs 0 \
  --resume \
  --save-dir checkpoints/v2_vrpo \
  --worker-listen 0.0.0.0:10100 \
  --worker-sync-every 1 \
  --cuda --cuda-devices 0,1 --microbatch-kyokus 14 --bf16 \
  --output models/janri_v2_ftt.safetensors

# 2. 主节点同机 GPU 1（32GB 显卡示例）：连接本地回环地址参与采样
./target/release/janri worker \
  --connect ws://127.0.0.1:10100 \
  --worker-token "${JANRI_WORKER_TOKEN}" \
  --name node0-gpu1 \
  --num-envs 80 \
  --threads 12 \
  --cache-dir .janri_worker_cache_gpu1 \
  --cuda --cuda-device 1 --bf16

# 3. 远端工作站 GPU（24GB RTX 3090 Ti 示例）：通过加密 wss:// 或 SSH 端口转发随时热接入
./target/release/janri worker \
  --connect wss://worker.example.com \
  --worker-token "${JANRI_WORKER_TOKEN}" \
  --name remote-3090ti \
  --num-envs 24 \
  --threads 16 \
  --cache-dir .janri_worker_cache \
  --cuda --cuda-device 0 --bf16
```

### 3.2 分布式加速跨代复式评测与模型汤 (`eval-duplicate` & `soup`)

同一组在线 `janri worker` 节点无需重启，可直接承接主节点发起的跨代或同代 4 座对称复式评测任务：

```bash
./target/release/janri eval-duplicate \
  --challenger models/janri_v2_soup.safetensors \
  --anchor models/janri_v1_ppo.safetensors \
  --ruleset tenhou-hanchan \
  --duplicate-seeds 5000 \
  --base-seed 20261211 \
  --worker-listen 0.0.0.0:10100 \
  --worker-token "${JANRI_WORKER_TOKEN}" \
  --cuda --bf16 \
  --output eval_v2_vs_v1_tenhou.json \
  --markdown-out eval_v2_vs_v1_tenhou.md
```
