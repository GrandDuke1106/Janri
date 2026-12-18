# `Janri v1` 四阶段训练管线

`crates/janri-train` 保留完整的 `Janri v1` 四阶段训练管线，从天凤凤凰桌 `.mjson` 牌谱出发构建单规则 `v1` 模型（基准规则为天凤半庄 $w = (2, 1, 0, -3)$，依次产出 `janri_v1_offline.safetensors` 与 `janri_v1_ppo.safetensors`）：

1. **分片与解析顺位平滑（`make-shards` / `shard.rs`）**：按牌谱年份编年切分训练/验证集，校验合法动作掩码，并预计算 Plackett-Luce 全局顺位平滑目标（`GRP`）；
2. **基础监督学习（`train-v1-sl` / `v1_sl.rs`）**：使用流式混洗采样器与 $S_3$ 6 倍花色置换增广联合训练策略、零和价值与 `AuxHiddenHead`；
3. **离线最大后验策略优化（`train-v1-mpo` / `v1_mpo.rs`）**：通过策略中心化与经验贝叶斯向零收缩（`lambda_shrink = 4e-4`）校准优势头 `AdvHead`，并以指数倾斜（`beta_mpo = 4.0`）更新策略头，输出 `janri_v1_offline.safetensors`；
4. **在线滚动锚点 `KL-PPO`（`train-v1-ppo` / `v1_ppo.rs`）**：运行四人同桌自博弈，结合逐层学习率衰减 `LLRD(0.88)`、4 座复式门控滚动 KL 锚点与离线考官保底抽样，输出 `janri_v1_ppo.safetensors`（同时可作为 `Janri v2` 在线序列蒸馏预热的 Teacher 与跨代复式评测基准）。

---

## 1. 四阶段流程结构

```mermaid
flowchart LR
    subgraph Offline["离线监督与 MPO 阶段"]
        direction TB
        S0["Stage 0: make-shards
            编年切分 Train/Val + GRP 顺位平滑"]
        S1["Stage 1: train-v1-sl (~200k 步)
            流式采样 + S₃ 花色增广 + AuxHidden"]
        S2["Stage 2: train-v1-mpo (~50k 步)
            EB 收缩 AdvHead (β=4.0, λ=4e-4)"]
        S0 --> S1 --> S2
    end

    subgraph Online["在线自博弈强化阶段"]
        direction TB
        W1["janri_v1_offline.safetensors
            (离线基座 & 考官锚点)"]
        S3["Stage 3: train-v1-ppo (~460k 半庄)
            复式门控滚动 KL 锚点 + LLRD(0.88)"]
        W2["janri_v1_ppo.safetensors
            (v1 在线权重 & v2 蒸馏 Teacher)"]
        W1 --> S3 --> W2
    end

    S2 --> W1
```

---

## 2. 各阶段数学目标与实现细节

### 2.1 Stage 0：`.jshard` 编年切分与解析 `GRP` (`shard.rs`)
- **编年时间切分**：按牌谱年份将早期牌谱划入训练集、后续年份划入验证集，避免同一场半庄的前后小局跨集泄漏。
- **非强制步记录**：仅对 `legal_mask.count_ones() >= 2` 的有自由度决策步写入 `ShardRecord`。
- **解析 GRP 价值目标（`compute_grp_v_dp`）**：以尺度因子 $4000\sqrt{R_{\text{rem}}}$（$R_{\text{rem}} = \max(1, R_{\text{base}} - r_{\text{cur}})$）遍历 $4! = 24$ 种名次排列计算当前分数的解析顺位分布，再按局序进度权重 $w_{\text{term}} = \text{clamp}(r_{\text{cur}} / R_{\text{base}},\, 0.35,\, 1.0)$ 与真实终局顺位 `terminal_v_dp[4]` 线性混合并零均值中心化。
- **双缓冲流式混洗采样（`StreamingShardSampler`）**：后台预取分块解压并维护 `65,536`~`131,072` 条混洗缓冲区，主机内存占用控制在 `2 GB` 以内。

### 2.2 Stage 1：基础监督学习 (`v1_sl.rs`)
开启 6 倍在线随机花色置换增广，在 `batch_size = 1024` 与 `EMA(0.9998)` 下最小化联合损失：

$$
\mathcal{L}_{\text{SL}} = \mathcal{L}_{\text{CE}}^{\text{masked}}(\pi_\theta, a^\star) + c_v \cdot \frac{1}{4}\left\lVert v_{\text{dp},\theta}(s) - v_{\text{target}} \right\rVert_2^2 + c_{\text{wait}}\Bigl(\mathcal{L}_{\text{BCE}}^{\omega_+=6.0}\bigl(\ell_{\text{wait},\theta}, y_{\text{wait}}\bigr) + 0.5\,\mathcal{L}_{\text{BCE}}\bigl(\ell_{\text{own},\theta}, y_{\text{own}}\bigr)\Bigr)
$$

当样本处于多候选开杠微状态（`at_kan_select == true`）时，前向图通过 `global[62]` 将梯度路由至独立 `kan_select_head`。

### 2.3 Stage 2：离线 `MPO` 与经验贝叶斯收缩 `AdvHead` (`v1_mpo.rs`)
以冻结的 `v1_sl` 检查点作为先验 $\pi_{\text{SL}}$，对低概率合法动作定义向零收缩系数（$\lambda_{\text{eb}} = 4 \times 10^{-4}$）：

$$
\kappa(s, a) = \frac{\pi_{\text{SL}}(a \mid s)}{\pi_{\text{SL}}(a \mid s) + \lambda_{\text{eb}}}, \qquad A_{\text{eb}}(s, a) = \kappa(s, a)\Bigl(\tilde{A}_\theta(s, a) - \sum_{a'} \pi_{\text{SL}}(a' \mid s)\tilde{A}_\theta(s, a')\Bigr)
$$

随后构造指数倾斜目标分布（逆温度 $\beta_{\text{mpo}} = 4.0$）：

$$
q_{\text{MPO}}(a \mid s) = \frac{\pi_{\text{SL}}(a \mid s)\,\exp\bigl(\beta_{\text{mpo}}\, A_{\text{eb}}(s, a)\bigr)}{\sum_{a' \in \mathcal{A}_{\text{legal}}(s)} \pi_{\text{SL}}(a' \mid s)\,\exp\bigl(\beta_{\text{mpo}}\, A_{\text{eb}}(s, a')\bigr)}
$$

通过最小化 $D_{\text{KL}}(q_{\text{MPO}}(\cdot \mid s) \parallel \pi_\theta(\cdot \mid s))$ 更新策略头，导出 **`janri_v1_offline.safetensors`**。

### 2.4 Stage 3：在线滚动锚点 `KL-PPO` (`v1_ppo.rs`)
在并行内存环境中运行天凤半庄自博弈（推荐 `--num-envs 384 --epochs 1200`）：
- **逐层学习率衰减 `LLRD(0.88)`**：顶层池化与策略头取 `1.5e-5`，Critic 取 `1.2e-4`，第 $l$ 层骨干按 $0.88^{12-l}$ 衰减；
- **复式门控滚动重锚定**：每隔 `50` 轮在 `128` 组 4 座对称复式牌山上对比当前 `EMA` 与当期参考锚点，当净胜效用 $\overline{\Delta u} \ge -10^{-4}$ 时推进参考锚点 $\pi_{\text{ref}} \leftarrow \pi_{\text{EMA}}$；
- **置顶离线考官保底抽样**：在 `OpponentLeague` 中为 `janri_v1_offline` 保留 `--examiner-floor-prob 0.35` 的非学习者抽样下限，抑制自博弈循环退化；最后 `15%` 轮次切换 `0.20x` 学习率与 `EMA(0.9999)` 导出 **`janri_v1_ppo.safetensors`**。
