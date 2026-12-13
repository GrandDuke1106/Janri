# 安装与运行环境配置

`Janri` 将规则引擎、特征编码器、神经网络推理与命令行客户端高度整合于单一可执行程序 `janri` 中。得益于双后端架构设计，你可以根据使用场景在 **零外部依赖的纯 Rust 部署模式 (`pure-cpu`)** 与 **高吞吐 C++20 `libtorch` GPU/CPU 模式 (`libtorch`)** 之间自由选择。

---

## 1. 硬件与操作系统要求

| 运行模式 | 推荐适用场景 | CPU / 内存需求 | GPU / 外部动态库需求 |
| :--- | :--- | :--- | :--- |
| **`pure-cpu` 模式** | `riichi.dev` 24/7 在线排位守护进程、本地 `mjai` 单桌对局、日常牌谱复盘 (`janri review`)、云原生无服务器容器 | 任意支持 x86_64 (推荐 AVX2) 或 ARM64 (Apple Silicon / Graviton) 的双核以上 CPU；内存 `>= 256 MB` | **零外部动态库依赖**（无需安装 CUDA 或 `libtorch`） |
| **`libtorch` (CPU) 模式** | 多线程批量牌谱复盘、无独立显卡工作站上的中等规模复式评测 | 8 核以上现代 CPU；内存 `>= 4 GB` | 需链接 C++20 `libtorch` (CPU 版) |
| **`libtorch` (CUDA) 模式** | 4 座对称复式牌山大规模评测 (`janri eval-duplicate`)、`Janri v1` 监督/MPO/KL-PPO 训练与 `Janri v2` `R-NaD` 自博弈训练 | 8~32 核 CPU（驱动 `Rayon` 并行麻将环境）；内存 `>= 32 GB` | NVIDIA Ampere / Ada / Hopper 架构 GPU（原生支持 `BF16`，如 RTX 3090 Ti / RTX 4090 / A100，显存 `>= 16 GB`） |

支持的操作系统：
- **Linux**：Ubuntu 22.04 / 24.04 LTS、Debian 12+、Arch Linux、Rocky Linux 9+（主力开发、训练与生产守护平台）。
- **macOS**：macOS 13+（Apple Silicon M1/M2/M3/M4 原生支持 `pure-cpu` 极速推理）。
- **Windows**：强烈建议在 **WSL2 (Ubuntu 24.04)** 中运行以获得最佳文件系统与 `rustls` 网络吞吐；亦支持原生 MSVC `pure-cpu` 编译。

---

## 2. 安装 Rust 工具链 (Edition 2024)

`Janri` 全量 Workspace 使用 **Rust 2024 Edition** 构建，要求 `rustc >= 1.85.0`：

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"
rustup update stable
rustc --version
```

校验 `Cargo.toml` Workspace 依赖安全性与许可证合规性（项目内置 `deny.toml`，严格仅使用 MIT / Apache-2.0 / BSD 兼容生态组件）：

```bash
# 可选：安装 cargo-deny 与 mdbook（用于本地构建技术文档）
cargo install --locked cargo-deny mdbook
```

---

## 3. 快速编译与安装 `janri`

克隆代码仓库后，对于 90% 的在线对局、复盘与牌谱验证需求，推荐直接编译 **`pure-cpu` 发行版二进制**：

```bash
cd /path/to/Janri

# 启用本机 SIMD 指令集优化（如 AVX2 / FMA / NEON）编译零依赖单二进制
RUSTFLAGS="-C target-cpu=native" \
  cargo build --release -p janri-cli --no-default-features --features pure-cpu

# 验证编译产物
./target/release/janri --version
```

编译完成后，可将 `./target/release/janri` 直接拷贝至 `/usr/local/bin/janri` 或任意精简容器镜像（如 `debian:bookworm-slim` 甚至静态 `alpine`）中独立运行。

> **提示**：如果你需要构建带 CUDA `BF16` 加速的 `libtorch` 后端以执行自博弈训练或大规模复式评测，请参阅本章第五节 **[从源码编译：pure-cpu 与 libtorch 双后端](./build-from-source.md)**。

---

## 4. 模型权重目录规范 (`.safetensors`)

`Janri` 统一采用标准内存映射 **[SafeTensors (`.safetensors`)](https://github.com/huggingface/safetensors)** 格式存储与加载模型参数，具备零反序列化代码执行风险与快速加载特性。同一份 `.safetensors` 权重文件可被 `pure-cpu` 后端与 `libtorch` 后端无缝共享加载。

建议在工作区建立如下权重目录结构：

```text
Janri/
└── models/
    ├── janri_v1_offline.safetensors   # [v1 权重 · 已发布] v1 离线监督 + MPO 基座模型 (Tenhou 2,1,0,-3)
    ├── janri_v1_ppo.safetensors       # [v1 权重 · 已发布] v1 在线 KL-PPO 强化模型 (当前立即可用)
    ├── janri_v2_rnad.safetensors      # [v2 权重 · 训练中] v2 多规则 R-NaD 主干单检查点
    └── janri_v2_soup.safetensors      # [v2 权重 · 旗舰] v2 EMA(0.9999) Greedy Model Soup 旗舰推荐权重
```

> **软件版本与模型代际说明**：`janri` 代码与二进制文件采用标准语义化版本号（如 `v1.0.0`，同一二进制同时兼容 `v1` 与 `v2` 权重），模型权重则按架构代际直接称为 **`v1`** 与 **`v2`**。当前已发布 **`v1` 权重**（**`janri_v1_ppo.safetensors`** 与 **`janri_v1_offline.safetensors`**）；在 **`v2` 权重**（`janri_v2_soup.safetensors`）长程训练完成并发布前，所有 `bot`、`riichi-dev` 与 `review` 命令均可直接传入 `--weights models/janri_v1_ppo.safetensors`（或设置环境变量 `JANRI_WEIGHTS=models/janri_v1_ppo.safetensors`）立即运行。

### 权重文件校验与双头 Critic 自动剥离机制
在 `Janri v2` 训练阶段，检查点（`25,291,706` 参数）内部同时包含公开特征价值头 $V_{\text{public}}$ 与仅训练期使用的非剧透残差上帝视角价值头 $V_{\text{oracle}}$（`v2.oracle_critic.*`，共 `155,575` 参数）。当导出发布级推理权重（如 `janri_v2_soup.safetensors`，默认无损 `FP32` **`100.5 MB (95.9 MiB)`** / `--save-bf16` **`50.3 MB (47.9 MiB)`**）时，导出器自动物理剥离 `v2.oracle_critic.*` 分支参数（参数量精简 **`0.62%`** 至 **`25,136,131`**）：
1. 消除推理期冗余参数加载开销；
2. 从物理层面确保线上部署二进制仅消费 100% 合法公开观测 `PublicObs`（`[96, 34] + [64]` 及 `v2` 公开事件流与记分牌特征）。

---

## 5. 常用环境变量速查

`janri` 编译与运行时支持以下标准环境变量：

| 环境变量 | 默认值 | 作用说明 |
| :--- | :--- | :--- |
| `JANRI_WEIGHTS` | `models/janri_v2_soup.safetensors` | 为 `janri bot`、`janri riichi-dev` 与 `janri review` 提供默认 `.safetensors` 模型权重路径（命令行显式传入 `--weights` 时优先使用命令行参数） |
| `LIBTORCH` | 无 | 仅 `--features libtorch` 编译与链接时需要，指向 C++20 `libtorch` 根目录（运行期配合 `LD_LIBRARY_PATH=$LIBTORCH/lib`） |
| `RIICHI_DEV_TOKEN` | 无（`riichi-dev` 必填） | 连接 `riichi.dev` 沙盒校验与正式排位 WebSocket 所需的 Bearer JWT 令牌（避免在进程命令行参数中暴露密钥） |
| `JANRI_WORKER_TOKEN` | 无（跨网集群强烈建议配置） | 热插拔分布式多 GPU 协调端口（`--worker-listen`）与工作节点（`janri worker`）之间的共享鉴权密钥 |
| `RAYON_NUM_THREADS` | 系统逻辑核心数 | 控制 `verify-logs`、`make-shards`、`eval-duplicate` 及自博弈环境池的 CPU 并行工作线程数 |
| `CUDA_VISIBLE_DEVICES` | 系统可见 GPU | 指定 `--cuda` 训练/评测使用的 GPU 设备索引；设为空字符串 `""` 时强制纯 CPU 运行 |

---

## 6. 冒烟自检 (Smoke Verification)

安装并准备好模型权重后，可通过一条标准 `mjai` 握手指令验证推理管线与向听查表器是否正常初始化（省略 `--tcp-listen` 时默认即为 `stdio` 模式，`janri-shanten` 五进制查表首次初始化耗时约 `~55 ms`）：

```bash
printf '{"type":"hello","protocol":"mjsonp","protocol_version":3}\n' | \
  ./target/release/janri bot \
    --weights models/janri_v2_soup.safetensors \
    --ruleset tenhou-hanchan
```

当终端立即返回标准 `mjai` 响应行（例如 `{"type":"join","name":"Janri","room":"default"}` 或 `{"type":"none"}`）且进程零报错退出时，即表明你的 `Janri` 运行环境已就绪。
