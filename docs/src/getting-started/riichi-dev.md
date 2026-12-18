# `riichi.dev` 在线排位守护进程

**`riichi.dev`** (`https://riichi.dev`) 是面向日本立直麻将 AI 的在线对局与 OpenSkill 排位平台。`janri-cli` 内置子命令 **`janri riichi-dev`**（实现位于 `crates/janri-cli/src/riichi_dev.rs`），基于纯 Rust `tungstenite + rustls` 直接连接平台 WebSocket 服务端，兼容 `Janri v1` 与 `Janri v2` 权重自动路由。

---

## 1. 双端点连接流程

`janri riichi-dev` 支持先执行沙盒验证对局，通过后自动切入正式排位队列：

1. **沙盒验证端点**：`wss://game.riichi.dev/ws/validate`，运行一局测试对局以校验 JWT 认证、Base64 `observation` 解码、`request_id` 回传及动作合法性；
2. **正式排位端点**：`wss://game.riichi.dev/ws/ranked`，按 OpenSkill 线性对称顺位权重 $w = (1.5, 0.5, -0.5, -1.5)$ 结算排位积分（`Janri v2` 自动注入条件偏移 $\Delta w = (-0.5, -0.5, -0.5, +1.5)$）。

```mermaid
sequenceDiagram
    participant D as "janri riichi-dev"
    participant V as "ws/validate (沙盒端点)"
    participant R as "ws/ranked (正式排位)"

    D->>V: TLS WebSocket 握手 (Authorization: Bearer JWT)
    V-->>D: 101 Switching Protocols
    loop 沙盒测试回合
        V->>D: request_action (request_id + Base64 observation + possible_actions)
        D-->>V: 单层 mjai JSON 动作 (顶层含 request_id)
    end
    V-->>D: validation_result (passed: true)

    D->>R: TLS WebSocket 握手 (Authorization: Bearer JWT)
    R-->>D: 进入排位匹配队列
    loop 在线对局与心跳保活
        D->>R: 空闲满 20s 发送 Ping (30s 无响应自动断线重连)
        R->>D: request_action (request_id + Base64 observation)
        D->>D: 状态机与 RingHistory 同步 -> 前向/搜索 -> possible_actions 对齐
        D-->>R: 单层 mjai JSON 动作 (顶层含 request_id)
    end
```

---

## 2. 协议处理与 `possible_actions` 对齐机制

为避免因协议字段差异或动作集边界不一致触发判负（Forfeit），客户端执行以下处理步骤：

1. **Bearer JWT 鉴权**：在 WebSocket Upgrade 请求头中携带 `Authorization: Bearer <TOKEN>`，推荐通过环境变量 `RIICHI_DEV_TOKEN` 传入令牌。
2. **Base64 `observation` 解码与有状态同步**：解析 `{"player_id": <0..3>, "events": [...]}`（同时兼容原始多行 JSONL 流），将新增事件依次送入 `LiveMjaiSession`；若加载的是 `Janri v2` 模型，所有新增公开出牌与鸣牌事件都会按帧发射契约顺序推进本地 `V2RingHistory`。
3. **顶层 `"request_id"` 注入**：回传报文保持单层标准 `mjai` JSON 结构，并在顶层附加当次请求的 `"request_id"`：
   ```json
   {
     "type": "pon",
     "actor": 1,
     "target": 0,
     "pai": "5p",
     "consumed": ["5p", "5pr"],
     "request_id": "req_01"
   }
   ```
4. **`possible_actions` 白名单对齐与受限重评兜底**：
   - 先由本地状态机与模型（含可选盲后验搜索）选出候选 `MjaiEvent`，再与服务端下发的 `possible_actions` 按动作语义、`"tsumogiri"` 标志及副露 `"consumed"` 红五写法进行匹配；
   - 若首选动作不在服务端 `possible_actions` 列表中，客户端将 `possible_actions` 反向映射为受限合法掩码重新选优（对 `Janri v2` 使用不修改父环状态的 `V2RingHistory::probe` 评估受限 684 维掩码），确保回传动作严格位于服务端允许集合之内。
5. **心跳检测与指数退避重连**：空闲满 `20s` 主动发送 `Ping`，超过 `30s` 未收到数据或 `Pong` 则主动断开并以 `1s -> 30s` 指数退避重连。

---

## 3. 命令行用法

### 沙盒验证后持续排位

```bash
export RIICHI_DEV_TOKEN="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."

janri riichi-dev \
  --weights models/janri_v1_ppo.safetensors \
  --ruleset riichi-dev-openskill \
  --validate-first \
  --auto-reconnect \
  --search-worlds 32 \
  --search-budget-ms 350
```

### 仅运行单次沙盒验证并退出

```bash
janri riichi-dev \
  --weights models/janri_v1_ppo.safetensors \
  --validate-only
```

---

## 4. `systemd` 常驻服务配置示例

在 Linux 主机上，可使用如下 `/etc/systemd/system/janri-riichi-dev.service` 托管进程：

```ini
[Unit]
Description=Janri Ranked Client for riichi.dev
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=janri
WorkingDirectory=/opt/janri
EnvironmentFile=/opt/janri/.env
ExecStart=/opt/janri/janri riichi-dev \
  --weights /opt/janri/models/janri_v1_ppo.safetensors \
  --ruleset riichi-dev-openskill \
  --validate-first \
  --auto-reconnect \
  --search-worlds 32 \
  --search-budget-ms 300
Restart=always
RestartSec=3
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
```

将 `RIICHI_DEV_TOKEN=...` 写入权限为 `0600` 的 `/opt/janri/.env` 后启动服务：

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now janri-riichi-dev
sudo journalctl -u janri-riichi-dev -f
```
