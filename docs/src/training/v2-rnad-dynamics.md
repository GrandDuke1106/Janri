# `Janri v2` 两阶段论文对齐训练：Stage 1 牌谱序列 SL 与 Stage 2 全桌联合 `VRPO`

`Janri v2`（`v2_arch_version = 2`）严格遵循 `VRPO`（`arXiv:2605.19235v2`）、`FTT`（`arXiv:2611.35759v1` Appendix C）、`AtaraxosAI/doudizhu`（`marvel`）源码与 `Mikiri` 物理回报/温度量纲，采用 **Stage 1 离线凤凰牌谱序列监督预训练 (`train-v2-sl`) $\to$ Stage 2 100% 纯当前策略全桌联合 `VRPO` (`train-v2-vrpo`)** 两阶段架构。

```mermaid
flowchart LR
    subgraph S1["Stage 1: 离线牌谱序列 SL (train-v2-sl)"]
        direction TB
        SH["248 万场天凤凤凰 .jv2shard
            全桌 [4_rel,4_rank] % P 靶值 + 72ch V2OracleObs"]
        JSL["JointSl 36,000 步 (96 席位小局/步, α = 0.003)
            全局 (W_active, N_valid, B_table) 等权累加
            (1+9*step)/(10+9*step) 冷启动去偏 EMA (0.9992 -> 0.9998)"]
        CB["2,000 场复式评测熔断门禁 vs v1_ppo
            -5.5 ~ -3.0 pt · 熵 0.60~0.72 · 铳率 12.0%~12.8%"]
        SH --> JSL --> CB
    end

    subgraph S2["Stage 2: 全桌纯自博弈 VRPO (train-v2-vrpo)"]
        direction TB
        SP["Step 0: 100% 纯当前策略零滞后采样 (224 半庄/轮)
            整桌共享 table_alpha ∈ [0.0024, 0.0038]
            V2CompactHanchanReplay (~6KB/场) + 即时清 KV 池"]
        ACT["Step 1: 先更新 Actor (ActorOnly, 1 epoch × 16 大步)
            旧 Q_oracle + π_old 无偏回溯 · 全轮 N-1 σ_epoch
            严禁 [-4,4] 优势截断 · κ=0.02 反向 KL + α/σ_epoch 均匀 KL"]
        CRT["Step 2: 后更新 Critic (2 遍 × 16 大步, π_new Dueling)
            第 1 遍新轨迹 CriticWithPubAux
            第 2 遍 8192 场回放池 CriticOnlyNoAux (跳过 Actor 前向)"]
        EMA["Step 3: 每轮 1 次固定 EMA (0.990 / 尾段 0.997)
            FTT Eq.(C.3) f(i) = min(1, T_stable / i) 退火"]
        SP --> ACT --> CRT --> EMA
    end

    CB --> SP
```

---

## 1. 真 IEEE `FP32` `Muon (match_rms_adamw)` 与零过冲参数分组

1. **全程真 IEEE `FP32` 正交化（禁用 `TF32`）**：
   - 对齐 `marvel/optim/muon.py`（`cast_dtype = torch.float32`, `eps = 1e-7`, `nesterov = true`, 系数 `(3.4445, -4.7750, 2.0315)`），C++ 引擎在进程初始化阶段永久关闭 cuBLAS/cuDNN `TF32`（`setAllowTF32CuBLAS(false)`，无跨线程全局标志竞争，显式 `BF16` 前向仍正常走 Tensor Core），使 `step_v2_muon_adamw` 在 `--bf16` 混合精度训练下全程保持真 IEEE `FP32` Newton-Schulz 迭代，并内置 `match_rms_adamw` 尺度因子：
     $$\mathrm{scale} = \sqrt{\max(\mathrm{rows}, \mathrm{cols})} \cdot \sqrt{\frac{1 - 0.9}{1 + 0.9}} = \sqrt{\max(\mathrm{rows}, \mathrm{cols})} \cdot \sqrt{\frac{1}{19}}$$
2. **零过冲参数分组与双组永远独立梯度裁剪**：
   - **`Muon` 组（且仅此组启用解耦权重衰减 `muon_wd = 0.01`）**：严格限定为 Actor 6 层 `ftt.blocks.{0..5}.*`（`72` 个二维矩阵）与 Critic 6 层 `ftt.q_oracle.blocks.{0..5}.*`（`36` 个二维矩阵）内部的全部注意力/FFN 权重矩阵（拼接 `QKV` 按 `Q/K/V` 分块独立正交化）；
   - **`AdamW` 组（强制 `wd = 0.0`）**：其余全部参数，含输入 Embedding、连续投影、`cond.fc1`、`cond_gb`、`RMSNorm`、偏置、`rel_bias` 以及**包括 Actor 动作读出头 `ftt.readout.{tile,global}.*` 在内的全部读出头**（彻底杜绝低频稀疏动作行的 Newton-Schulz 过冲与低温 QRE 尖锐防守 logit 压缩）；
   - **双组独立裁剪**：在全部训练模式（含 `JointSl`）下，Actor 参数与非 Actor 参数永远各自独立计算 L2 梯度范数并分别裁剪至 `max_grad_norm = 1.0`。

---

## 2. Stage 1：离线凤凰牌谱序列 SL (`train-v2-sl`)

- **全桌 `[4_rel, 4_rank]` 终局靶值与容量感知 `V2OracleObs`**：重放 `.jv2shard` 时对 `rel in 0..P` 取 `target_g16[rel] = term_v_all[(hero + rel) % P]`（三麻 `rel = 3` 恒为 `0`），按 `P` 席位共享 DP 编码并按 $S_3 / S_2$ 增广 `72` 通道 `V2OracleObs`，固定实战温度 `alpha = 0.003`（`rc[14] = 0.0`）。
- **跨硬件同构大步（`96` 席位小局/步）与全局分母归一**：双 `RTX 5090` 采用 `--cuda-devices 0,1 --microbatch-kyokus 16 --grad-accum-per-gpu 3`，单卡 `RTX 3090 Ti` 采用 `--cuda-devices 0 --microbatch-kyokus 8 --grad-accum-per-gpu 12`；微批梯度与验证集损失统一除以大步预统计全局分母 $(W_{\text{active}}, N_{\text{valid}}, B_{\text{table\_samples}})$。
- **冷启动去偏 EMA**：`max_steps = 36,000`，`warmup_steps = 1,000`，余弦退火 `1.5e-3 -> 5.0e-5`；每步调用独立 `janri_torch_v2_update_ema`，从零初始化时有效衰减采用 $\min\bigl(\text{target\_decay},\, \frac{1 + 9\cdot\text{step}}{10 + 9\cdot\text{step}}\bigr)$（避免第 `0` 步吞入随机初始化权重；`--init-weights` 热启动直接取 `target_decay`；前 `75%` 步目标 `0.9992`，后 `25%` 现代高分凤凰 `70/30` 退火期目标 `0.9998`）。

---

## 3. Stage 2：紧凑整半庄、双重稳健同时鸣牌 `Q-boosting` 与 `FTT` Appendix C 闭环

### 3.1 紧凑整半庄驻留、首巡 `0` 帧闲家护栏与零滞后清池
1. **紧凑整半庄 (`V2CompactHanchanReplay`, `~6 KB`/场)**：自博弈轨迹与 `critic_replay_buf`（`8,192` 场仅 `~50 MB`）统一保存整半庄紧凑重放记录（每半庄开局仅采样 1 次整桌共享 `table_alpha`），完整保留每一个已发生桌小局 `0..M`（含首巡天和/九种流局/首巡荣和的 `0` 帧闲家，保证跨局计分板 $S_{m+1}$ 对齐且全桌 $P$ 个活跃席位计分板样本完整喂给解耦 `table_batch_size = B_tbl` 的 `TableValueHead`），仅在送入序列张量时过滤 `seat_frame_count > 0`。
2. **严格零滞后与即时清池**：分布式握手升级至 `DISTRIBUTED_PROTOCOL_VERSION = 2`，强制 `allow_rollover_overshoot = false`；每轮 Step 0 采样一结束立即排空本地与远程 Worker 环形池并调用 `v2_pool_clear()`（同步清空多卡 `replicas` 环形池）。

### 3.2 固定 $\lambda_{\text{kyoku}} = 0.25$ 跨局自举与同步 `table_tick` 双重稳健全桌 `Q-boosting`
对半庄小局 $m = M-1 \dots 0$ 逆序回溯：终局 $m = M - 1$ 取 $G_{\text{after}} = \text{terminal\_v\_dp\_all}$，非终局取固定 $\lambda_{\text{kyoku}} = 0.25$ 的低方差计分板自举 $G_{\text{after}} = (1 - \lambda_{\text{kyoku}}) V_{\text{table}}(S_{m+1}) + \lambda_{\text{kyoku}} G_{\text{before }(m+1, 0)}$。在小局内同步 `table_tick` $k = K_m - 1 \dots 0$ 上，设非强制活跃决策席位集为 $M_k \subseteq \{0, \dots, P-1\}$，$\Delta_k^{(j)} = Q_{k,\text{exec}}^{(j)} - \bar{V}_k^{(j)}$，$\delta\ell_{k,j} = \log\pi_{\text{eval}, j}(a_{k,j}) - \log\pi_{\text{beh}, j}(a_{k,j})$：
- **被动帧 ($M_k = \varnothing$)**：$G_{\text{before } k} = G_{\text{after}}$，优势为 `0.0`；
- **单人决策帧 ($|M_k| = 1, M_k = \{j\}$，对数安全 `Retrace(λ)`)**：$c_k = \exp(\mathrm{clamp}(\delta\ell_{k,j}, -20.0, 0.0))$，$Y_{k,j} = G_{\text{after}}$，$G_{\text{before } k} = \gamma\bigl(\bar{V}_k^{(j)} + \lambda c_k(G_{\text{after}} - Q_{k,\text{exec}}^{(j)})\bigr)$；
- **多人同时鸣牌帧 ($|M_k| \ge 2$，双重稳健反事实修正，上界 $\bar{\rho} = 4.0$)**：
  $$Y_{k,j} = Q_{k,\text{exec}}^{(j)} + \tilde{\rho}_{k,-j}\!\left(G_{\text{after}} - Q_{k,\text{exec}}^{(j)} - \sum_{j' \in M_k,\, j' \neq j} \Delta_k^{(j')}\right), \qquad G_{\text{before } k} = \gamma\!\left(\bar{V}_k^{\text{avg}} + \lambda \tilde{\rho}_k \Bigl(G_{\text{after}} - \bar{V}_k^{\text{avg}} - \sum_{j \in M_k} \Delta_k^{(j)}\Bigr)\right)$$
- **`Mikiri` 物理量纲优势投影**：对每个 $j \in M_k$，将 $\hat{A}_{4,k,j} = Y_{k,j}[\text{abs}=j] - \bar{V}_k^{(j)}[\text{abs}=j]$ 投影至 `Mikiri` 物理回报单位（四麻 $C_{\text{mikiri,4P}} = \frac{9\sqrt{14}}{16}$ 对应 `1 unit = 40.0 pt_7d`；三麻 $C_{\text{mikiri,3P}} = \frac{12\sqrt{14}}{19}$）：
  $$\hat{A}_{k,j} = C_{\text{mikiri}}(P) \cdot \frac{\langle w,\, \hat{A}_{4,k,j}\rangle}{\mathrm{rms}_P(w)}$$

### 3.3 每轮先 Actor 后 Critic 闭环与 `FTT` Eq. (C.3) 退火
1. **Step 1（先更 Actor，`ActorOnly`）**：在更新前旧 `Q_oracle` 与 $\pi_{\text{old}}$ 下一次性计算全轮无偏优势，在当轮全部活跃帧上用 `N - 1` 无偏样本标准差计算全局 $(\mu_{\text{epoch}}, \sigma_{\text{epoch}})$ 标准化为 $\widetilde{A}_t$（**严禁做 `[-4, 4]` 截断**，完整保留倍满放铳重尾负优势与精确 QRE 不动点），跨 `224` 场全局随机打乱切成 `16` 个大步跑 `1` 个 Actor epoch，最小化：
   $$\mathcal{L}_{\text{actor}} = \frac{1}{W_{\text{active}}} \sum_{t \in \text{active}} \left[ -\min\bigl(\rho_t c_t,\, \mathrm{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon)c_t\bigr) + \frac{\alpha_t}{\sigma_{\text{epoch}}}\,\mathrm{kl\_unif}_t \right], \quad c_t = \mathrm{detach}(\widetilde{A}_t - \kappa\log\rho_t)$$
2. **Step 2（后更 Critic，2 遍 × `16` 大步）**：第 1 遍在当轮 `224` 场新轨迹上跑 `CriticWithPubAux`；第 2 遍从 `8,192` 场回放池均匀抽样 `224` 场历史半庄跑 `CriticOnlyNoAux`（完全跳过 6 层 Actor 前向），两遍均在最新 $\pi_{\text{new}}$ 下重算离策略靶值并以最新 $\pi_{\text{new}}$ 做 `Q_oracle` Dueling 中心化。
3. **Step 3（每轮 1 次固定 EMA 与 `FTT` Eq. (C.3) 退火）**：Stage B 预热期（`12` 轮）跳过 Step 1 并调 `update_ema(0.990, include_actor = false)`；Stage C 按 $i = \max(1, \text{epoch} - \text{warmup})$ 执行 $f(i) = \min(1, T_{\text{stable}}/i)$、$\eta_{\text{actor}}(i) = \eta_{\text{actor},0} f(i)$、$\eta_{\text{critic}}(i) = \eta_{\text{critic},0}\sqrt{f(i)}$、$\varepsilon(i) = \varepsilon_0 f(i)$，每轮结束调 1 次 `update_ema(..., include_actor = true)`（$i \le T_{\text{stable}}$ 用 `0.990`，$i > T_{\text{stable}}$ 用 `0.997` 并导出 `tail_epoch_*.safetensors` 供 `janri soup` 融合）。
