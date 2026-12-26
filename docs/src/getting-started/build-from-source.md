# 从源码编译：`pure-cpu` 与 `libtorch` 双后端

`crates/janri-nn` 通过 Cargo Feature Flags 提供两套计算后端。两套后端共享完全相同的 `.safetensors` 权重格式与元数据解析逻辑，支持按运行环境分别编译 GPU 训练/批评测版本或无外部动态库依赖的纯 CPU 部署版本。

---

## 1. 双后端结构对比

```mermaid
flowchart LR
    ST[".safetensors 统一权重
        ModelGeneration::V1 (21.71M)
        ModelGeneration::V2 (48.17M)"]

    subgraph PureCPU["--features pure-cpu (纯安全 Rust)"]
        direction TB
        PC1["手写 GEMM / Conv1D / RoPE / GQA"]
        PC2["支持 v1 前向 & v2 FTT + RingHistory::probe"]
        PC3["无外部 .so/.dll 依赖，适合轻量容器部署"]
        PC1 --> PC2 --> PC3
    end

    subgraph LibTorch["--features libtorch (C++20 FFI)"]
        direction TB
        LT1["cc 编译 libtorch_bridge.cpp (<torch/torch.h>)"]
        LT2["原生 SDPA · FTT 逐块重计算 · BF16 混合精度"]
        LT3["支持批量 GPU 推理、AdamW 与 Muon 混合训练"]
        LT1 --> LT2 --> LT3
    end

    ST --> PureCPU
    ST --> LibTorch
```

| 对比项 | `--features pure-cpu` | `--features libtorch` |
| :--- | :--- | :--- |
| **外部 C++ / CUDA 库依赖** | 无（0 外部动态库） | 需要 PyTorch C++ `libtorch`（CPU 或 CUDA 12.x） |
| **支持反向传播与训练** | 否（仅前向推理与搜索） | 是（Autograd、逐块激活重计算、`Muon + AdamW`、`BF16`） |
| **适用负载** | 单桌 `bot`、`riichi-dev`、单局 `review` | 自博弈采样 Worker、大规模 `eval-duplicate`、`train-v1-*`、`train-v2-vrpo`、`soup` |
| **双后端前向数值一致性** | `FP32` 参考实现 | 与 `pure-cpu` 在 `FP32` 下的最大绝对误差：`v1 < 1e-5`、`v2 < 1e-4` |

---

## 2. 编译方式一：纯 Rust 后端 (`pure-cpu`)

### 2.1 本机编译

```bash
RUSTFLAGS="-C target-cpu=native" \
  cargo build --release -p janri-cli --no-default-features --features pure-cpu
```

根 `Cargo.toml` 的 `release` 配置默认启用 `opt-level = 3`、`lto = "thin"` 与 `codegen-units = 1`。

### 2.2 静态 `musl` 构建

由于网络通信使用纯 Rust `rustls` 而非系统 `OpenSSL`，可交叉编译静态 Linux 二进制：

```bash
rustup target add x86_64-unknown-linux-musl

RUSTFLAGS="-C target-feature=+avx2,+fma" \
  cargo build --release \
    --target x86_64-unknown-linux-musl \
    -p janri-cli \
    --no-default-features \
    --features pure-cpu
```

若容器内需发起出站 `wss://` 连接（如 `janri riichi-dev` 或远端 `janri worker`），请确保容器镜像内包含系统根证书文件（如 `alpine` 的 `ca-certificates` 包）。

---

## 3. 编译方式二：C++20 `libtorch` 后端 (`libtorch`)

`crates/janri-nn/build.rs` 使用 `cc` Crate 以 `C++20` 标准直接编译 `csrc/libtorch_bridge.cpp` 并链接 `<torch/torch.h>`（兼容 PyTorch `2.4+` 至 `2.10+` 的 `cxx11 ABI` 分发包，也可直接指向 Conda/pip 环境中的 `site-packages/torch`）。

### 3.1 配置 `LIBTORCH` 路径

使用独立解压的 `libtorch` 或 Python 环境内自带的 PyTorch C++ 库均可：

```bash
# 方式 A：指向独立解压的 cxx11-abi libtorch 目录
export LIBTORCH=/opt/libtorch/libtorch
export LD_LIBRARY_PATH="${LIBTORCH}/lib:${LD_LIBRARY_PATH}"

# 方式 B：指向现有 Python / Conda 环境中的 torch 目录
# export LIBTORCH=$(python3 -c "import torch, os; print(os.path.dirname(torch.__file__))")
```

### 3.2 编译并验证动态库链接

```bash
g++ --version   # 需支持 C++20 (g++ >= 11 或 clang++ >= 14)

RUSTFLAGS="-C target-cpu=native" \
  cargo build --release -p janri-cli --features libtorch

ldd ./target/release/janri | grep -E "torch|c10"
```

---

## 4. 运行单元测试与双后端对齐测试

```bash
# 1. 运行全套纯 Rust 工作区测试（含向听表、16 役种容量 DP、v1/v2 状态机、S3 等变与全动作 DR-VRPO 回溯测试）
cargo test --workspace

# 2. 在配置好 LIBTORCH 后，运行包含 C++20/CUDA 双后端对齐、逐块重计算与 Muon 正交化更新的全量测试
LD_LIBRARY_PATH="${LIBTORCH}/lib:${LD_LIBRARY_PATH}" \
  cargo test --workspace --features libtorch
```

其中双后端对齐单测验证：
- **`Janri v1`**：`libtorch` 与 `pure-cpu` 在相同输入下 46 维策略、`v_dp[4]`、`AdvHead` 与 `AuxHiddenHead` 最大绝对误差 `< 1e-5`；
- **`Janri v2`**：`libtorch`（CPU/CUDA `FP32`）与 `pure-cpu` 在多步 `RingHistory` 增量推进、`RingHistory::probe` 探测及整小局序列前向上的 `684` 维策略、`v_dp[5]`、`Q_oracle[684][4][5]`、`TableValueHead[5]` 与 `AuxHidden` 最大绝对误差 `< 1e-4`。
