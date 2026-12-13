# 从源码编译：`pure-cpu` 与 `libtorch` 双后端

`Janri` 的神经网络模块 `crates/janri-nn` 采用双后端特征门控（Cargo Feature Flags）架构。两套后端读取 **100% 相同的 `.safetensors` 张量键名与内存布局**，让你可以在开发工作站上用 C++20 `libtorch` 榨干 GPU `BF16` Tensor Core 算力，而在生产服务器上编译出零外部动态库依赖的纯 Rust 静态程序。

---

## 1. 双后端架构对比

```mermaid
flowchart TD
    ST[".safetensors 统一权重文件 / (Janri v1 / Janri v2)"]
    subgraph PureCPU["--features pure-cpu (100% Pure Safe Rust)"]
        PC1["纯安全 Rust 8 路展开序列 GEMM / Conv1D"]
        PC2["精确 RMSNorm / AdaRMSNorm / LayerScale / SwiGLU"]
        PC3["零外部 .so/.dll 依赖，单二进制直接分发"]
        PC1 --> PC2 --> PC3
    end
    subgraph LibTorch["--features libtorch (C++20 (torch/torch.h) FFI)"]
        LT1["cc Crate 编译原生 C++20 FFI 桥接层"]
        LT2["CUDA BF16 矩阵乘 + FP32 归约与 Autograd"]
        LT3["支持高吞吐 Micro-Batch 自博弈、复式评测与训练"]
        LT1 --> LT2 --> LT3
    end
    ST --> PureCPU
    ST --> LibTorch
```

| 对比维度 | `--features pure-cpu` | `--features libtorch` |
| :--- | :--- | :--- |
| **外部 C++ / CUDA 依赖** | **无（0 外部动态库）** | 需要 PyTorch C++ `libtorch` (`CPU` 或 `CUDA 12.x`) |
| **支持反向传播与训练** | 否（专注前向推理） | **是**（完整 Autograd、AdamW、LLRD、BF16 AMP） |
| **单样本前向延迟 (`B=1`, 12 层 `25.14M` `v2` 模型)** | `~100 ms`（通用 x86_64 单核，零外部 BLAS，远低于线上 `2000 ms` 步时限） | 数毫秒级 (CPU MKL/OneDNN 或 GPU 含 PCIe 往返) |
| **大批量吞吐 (`B=256..1024`)** | 中等（适合单桌对局与单牌谱复盘） | **极高**（RTX 3090 Ti `BF16` 每秒数万次前向评估） |
| **数值一致性保证** | 基准 `FP32` 精确算术 | 与 `pure-cpu` 在 `FP32` 模式下全头误差 `< 1e-5` |

---

## 2. 编译方式一：零依赖纯 Rust 后端 (`pure-cpu`)

### 2.1 标准本机编译
适用于日常运行 `janri bot`、`janri riichi-dev`、`janri review` 与 `janri verify-logs`：

```bash
RUSTFLAGS="-C target-cpu=native" \
  cargo build --release -p janri-cli --no-default-features --features pure-cpu
```

Workspace 根 `Cargo.toml` 已预置生产级编译优化参数：
- `opt-level = 3`
- `lto = "thin"`（跨 Crate 内联 `janri-shanten`、`janri-core`、`janri-obs` 与 `janri-nn` 热点循环）
- `codegen-units = 1`

### 2.2 全静态 `musl` 容器化构建（适用于极简云端部署）
由于 `janri-cli` 的网络栈采用纯 Rust `rustls`（而非系统 `OpenSSL`），你可以轻松交叉编译出 **零 glibc 版本耦合** 的完全静态二进制：

```bash
rustup target add x86_64-unknown-linux-musl

RUSTFLAGS="-C target-feature=+avx2,+fma" \
  cargo build --release \
    --target x86_64-unknown-linux-musl \
    -p janri-cli \
    --no-default-features \
    --features pure-cpu
```

生成的 `target/x86_64-unknown-linux-musl/release/janri` 可直接放入 `FROM alpine:3.20`（若需连接 `wss://` 出站 TLS 如 `janri riichi-dev` 或跨网 `janri worker`，请保留系统根证书包 `ca-certificates`；若使用 `FROM scratch` 则一并拷入 `/etc/ssl/certs/ca-certificates.crt`）极简容器镜像中运行。

---

## 3. 编译方式二：C++20 `libtorch` 高性能训练与评测后端 (`libtorch`)

`janri-nn` 不依赖第三方重型封装，而是通过 `build.rs` 调用 `cc` 编译器以 `C++20` 标准直接链接 PyTorch C++ 分发包 `<torch/torch.h>`（要求支持 C++20 与 `cxx11 ABI`，同时兼容 PyTorch `2.4+` 至强制要求 C++20 的 PyTorch `2.10+`）。

### 3.1 下载并配置 `libtorch` (Linux CUDA 12.x 示例)

从 PyTorch 发布渠道下载 **cxx11 ABI** 版本的 `libtorch`（支持 PyTorch `2.4+` 至 `2.10+`）：

```bash
mkdir -p /opt/libtorch && cd /opt/libtorch
# 示例：下载 cxx11-abi shared with deps 版本并解压至 /opt/libtorch/libtorch
unzip libtorch-cxx11-abi-shared-with-deps-2.5.1+cu124.zip

# 配置编译与运行期环境变量（建议写入 ~/.bashrc 或训练启动脚本）
export LIBTORCH=/opt/libtorch/libtorch
export LD_LIBRARY_PATH="${LIBTORCH}/lib:${LD_LIBRARY_PATH}"
```

> **ABI 兼容性提示**：请确保所选 `libtorch` 发行包的 `_GLIBCXX_USE_CXX11_ABI` 与系统 C++ 编译器一致（现代 Linux 发行版 `g++ >= 11` 默认均采用 `CXX11_ABI=1`）。

### 3.2 编译支持 GPU 训练与评测的全功能套件

```bash
# 确保系统具备支持 C++20 的 g++ (>= 11) 或 clang++ (>= 14)
g++ --version

# 编译包含全阶段训练器 (train-*)、模型汤融合器 (soup) 与 GPU 复式评测器的 janri CLI
RUSTFLAGS="-C target-cpu=native" \
  cargo build --release -p janri-cli --features libtorch
```

使用 `ldd` 检查动态库解析是否正常：

```bash
ldd ./target/release/janri | grep -E "torch|cuda"
```

输出中 `libtorch.so`、`libtorch_cpu.so`、`libtorch_cuda.so` 与 `libc10.so` 均指向 `${LIBTORCH}/lib/...` 且无 `not found` 即代表链接成功。

---

## 4. 运行单元测试与跨后端精度对齐校验

编译代码库后，可在纯 CPU 环境下运行全部规则、特征等变性与跨后端前向精度对齐测试（无需触碰 GPU）：

```bash
# 1. 验证向听表、高点法结算器、多规则状态机与花色置换等变性
cargo test --release -p janri-shanten -p janri-core -p janri-obs

# 2. 验证 pure-cpu 神经网络前向推理与权重序列化
cargo test --release -p janri-nn --no-default-features --features pure-cpu
```

当同时启用 `libtorch`（CPU 设备）与 `pure-cpu` 对同一份随机或训练好的 `.safetensors` 权重喂入相同的 `PublicObs` 批次时，内置对齐测试严格断言：
- 46 维 `PolicyHead`（含 `at_kan_select = false` 与 `at_kan_select = true` 两条路由分支，以及 `Janri v2` 的 `V2ExtraStem`、`128` 步 `EventHistory` 与全动作等变残差头）最大绝对误差 $\max_i |\text{logit}_i^{\text{torch}} - \text{logit}_i^{\text{rust}}| < 10^{-5}$；
- 4 维零和 `ValueHead` (`v_dp[4]`)、`TableValueHead` (`table_v_dp[4]`)、`51`-bin `HL-Gauss` (`kyoku_delta_ev`)、`AdvHead` (`adv[46]`) 与 `AuxHiddenHead` (`opp_wait[3, 34]`) 最大绝对误差均 `< 1e-5`。
