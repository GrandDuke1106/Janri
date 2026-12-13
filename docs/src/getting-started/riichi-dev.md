# `riichi.dev` 在线排位守护进程接入指南

**`riichi.dev`** (`https://riichi.dev`) 是面向日本立直麻将 AI 的标准化在线竞技与 OpenSkill 排位评测平台。`Janri` 在 `janri-cli` 中内置了专用的原生生产级守护子命令 **`janri riichi-dev`**（核心模块位于 `riichi_dev.rs`），使用纯 Rust `tungstenite + rustls` TLS 栈直接与平台服务器通信，单二进制即可实现 7×24 小时无人值守稳定冲分。

---

## 1. 连接生命周期与双端点工作流

根据 `riichi.dev` 平台规范，AI 客户端在进入正式排位队列前应通过沙盒端点完成协议合规与响应延迟校验。`janri riichi-dev` 原生支持从验证端点到排位端点的全自动切换：

1. **沙盒验证端点 (`Validate Endpoint`)**：`wss://game.riichi.dev/ws/validate`
   - 用于快速运行一局受控测试对局，验证 JWT 认证、Base64 `observation` 解码、`request_id` 回传以及全部鸣牌/切牌/加杠格式是否 100% 符合服务器规范。
2. **正式排位端点 (`Ranked Endpoint`)**：`wss://game.riichi.dev/ws/ranked`
   - 接入全球 AI 实时匹配池，采用 **OpenSkill 对称顺位权重 $w = (1.5, 0.5, -0.5, -1.5)$** 结算排名积分（`Janri v2` 在此模式下自动注入 $\Delta w = (-0.5, -0.5, -0.5, +1.5)$）。

```mermaid
sequenceDiagram
    participant D as "janri riichi-dev (rustls Daemon)"
    participant V as "wss://game.riichi.dev/ws/validate"
    participant R as "wss://game.riichi.dev/ws/ranked"

    Note over D,V: 阶段 1：准入沙盒自检 (--validate-first)
    D->>V: WebSocket TLS Handshake (Authorization: Bearer {JWT})
    V-->>D: 101 Switching Protocols + Match Validation Stream
    loop 沙盒测试手数
        V->>D: {"type":"request_action", "request_id":"req_...", "observation":"{Base64 JSON}", "possible_actions":[...]}
        D-->>V: {"type":"dahai","actor":1,"pai":"3p","tsumogiri":false,"request_id":"req_..."}
    end
    V-->>D: {"type":"validation_result", "passed":true}

    Note over D,R: 阶段 2：24/7 OpenSkill 正式排位守护
    D->>R: WebSocket TLS Handshake (Authorization: Bearer {JWT})
    R-->>D: 101 Switching Protocols (Queued for Ranked Hanchan)
    par 心跳保活监控
        D->>R: 每 20s 空闲发送 WebSocket Ping 帧
        R-->>D: 30s 超时窗口内返回 Pong 帧
    and 实时对局推演循环
        R->>D: 下发 request_action (Base64 observation + request_id + possible_actions)
        D->>D: Base64 解码 {"player_id", "events"} -> KyokuState 同步 -> 推理/盲搜索 -> possible_actions 零判负对齐
        D-->>R: 单层 mjai JSON 动作 (顶层注入 "request_id")
    end
```

---

## 2. 协议实现细节与“零判负 (Zero-Forfeit)”安全机制

在线排位赛中，任何格式偏差、超时或非法动作都会导致整局直接判负（Forfeit）并损失大量 OpenSkill 评分。`riichi_dev.rs` 针对平台线上通信契约实现了四重防御级保障：

### 2.1 Bearer JWT 头部鉴权
在发起 `rustls` WebSocket HTTP Upgrade 握手时，`janri riichi-dev` 自动构造标准 `Authorization: Bearer <TOKEN>` HTTP 请求头，并直接通过环境变量 `RIICHI_DEV_TOKEN` 读取令牌，避免密钥泄露于系统进程参数表。

### 2.2 Base64 `observation` 结构化解码与宽容事件同步
服务器在 `"request_action"` 帧中下发的 `observation` 字段标准主格式为 **Base64 编码的 UTF-8 JSON 包裹对象 `{"player_id": <0..3>, "events": [...]}`**（其中 `events` 为本步新增的 `mjai` JSON 事件字符串或对象数组；解码器同时向后兼容原始多行 `mjai` JSONL 文本流，并对未知扩展 `"type"` 事件自动安全跳过而不断线）。客户端解码后将新增事件依次推入本地 `KyokuState` 状态机，最后一条事件触发我方推理或盲后验搜索。

### 2.3 单层 `mjai` JSON 响应与顶层 `"request_id"` 注入
**关键协议约定**：向 `riichi.dev` 回传动作时，响应报文**绝不能包裹在多余的嵌套外层对象中**，而必须是标准单层 `mjai` 动作 JSON 对象，并在该 JSON 对象的顶层直接注入服务器当次请求携带的 `"request_id"` 字符串：

```json
{
  "type": "chi",
  "actor": 2,
  "target": 1,
  "pai": "4p",
  "consumed": ["5p", "6p"],
  "request_id": "9f8c2a1e-4b77-4d1a-a92e-71c803f1204b"
}
```

当选择跳过鸣牌（内部动作 `45: Pass`）或仅需确认非决策通知事件时，同样输出带顶层 `"request_id"` 的单层 `none` 事件：

```json
{
  "type": "none",
  "request_id": "9f8c2a1e-4b77-4d1a-a92e-71c803f1204b"
}
```

### 2.4 本地推理/搜索决策后的 `possible_actions` 零判负对齐与失配兜底
`janri riichi-dev` **首先基于本地完整 `KyokuState` 完成神经网络前向推理与可选的 `janri-search` 盲后验推演**，随后将选定的候选 `MjaiEvent` 与服务端 `possible_actions`（或 `observation` 内嵌完整合法动作列表，支持标准 `mjai` 动作与 `16/52/88` 赤五映射的 `riichienv` `Tile136` 动作对象）执行多级零判负对齐（`match_chosen_against_allowed`）：
- **`"hora" | "reach" | "ryukyoku" | "none"` 语义对齐**：按 `"type"`（及双方均存在时的 `"actor"`）直接匹配服务端对象，避免因服务端 `"hora"` 省略 `"pai"` 或 `"ryukyoku"` 携带平台自定义 `"reason"` 而误推翻盲搜索决策；
- **`"dahai"` 与副露 `"consumed"` 精确对齐**：对切牌自动对齐服务端 `"tsumogiri"` 布尔标记与赤五字符串表示；对吃、碰、大明杠、暗杠、加杠自动对齐 `possible_actions` 中列出的 `"consumed"` 数组顺序与赤五牌面写法；
- **失配掩码重评兜底 (`select_best_allowed_fallback`)**：仅当本地选定动作未在白名单中命中任何匹配项时，才将 `possible_actions` 映射回规范动作掩码 `allowed_mask` 执行受限掩码重评（多杠候选时自动经 `kan_select_head` 消歧），从而在保留搜索决策精度的同时确保 **0.00% 协议判负率**。

### 2.5 20s/30s 双阈值心跳与指数退避重连
排位匹配等待或对手长考期间，NAT 网关或负载均衡器可能静默掐断空闲 TCP 连接。守护进程内置：
- **20 秒周期性主动 Ping**：若距离上次收发帧满 `20s`，主动发送 WebSocket `Ping` 控制帧；
- **30 秒 Pong 死链熔断**：若发出 `Ping` 后超过 `30s` 未收到任何数据帧或 `Pong` 帧，立即判定底层连接假死并主动断开重连；
- **带抖动指数退避 (`1s -> 2s -> 4s -> ... -> max 30s`)**：网络闪断或平台滚动更新期间自动恢复连接，无需人工干预。

---

## 3. 命令行启动示例

### 首次接入（先跑沙盒验证，通过后自动进入排位）

```bash
export RIICHI_DEV_TOKEN="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."

janri riichi-dev \
  --weights models/janri_v2_soup.safetensors \
  --ruleset riichi-dev-openskill \
  --validate-first \
  --auto-reconnect \
  --search-worlds 48 \
  --search-budget-ms 400
```

> **可选搜索与战术门控微调**：`janri riichi-dev` 同样完整支持 `--search-max-top1-skip`（默认 `0.85`）、`--search-min-entropy`（默认 `0.85`）、`--search-max-gap`（默认 `0.22`）、`--search-close-points`、`--search-top-k`、`--search-gibbs-sweeps`、`--search-prior-blend`、`--search-force` 以及单步推理门控 `--deal-in-penalty` / `--minogashi-gate`。在无 GPU 轻量云主机（`pure-cpu` 模式）上开启多世界搜索时，可将 `--search-min-entropy` 调高至 `1.05`、`--search-max-gap` 收窄至 `0.12` 以仅在最胶着的关键巡目触发推演。

### 仅运行一次 `ws/validate` 冒烟测试并退出（CI/CD 部署前自检）

```bash
janri riichi-dev \
  --weights models/janri_v2_soup.safetensors \
  --endpoint wss://game.riichi.dev/ws/validate \
  --validate-only
```

---

## 4. 生产环境 `systemd` 7×24 守护配置模板

在云服务器（即便是一台无 GPU 的 2 核 1GB 轻量 Linux 主机，使用 `--features pure-cpu` 编译的 `janri`）上，可通过如下 `/etc/systemd/system/janri-riichi-dev.service` 实现开机自启与崩溃秒级拉起：

```ini
[Unit]
Description=Janri v2 Ranked Daemon for riichi.dev
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=janri
WorkingDirectory=/opt/janri
EnvironmentFile=/opt/janri/.env
ExecStart=/opt/janri/janri riichi-dev \
  --weights /opt/janri/models/janri_v2_soup.safetensors \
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

将 `RIICHI_DEV_TOKEN=...` 写入权限为 `0600` 的 `/opt/janri/.env` 后执行：

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now janri-riichi-dev
sudo journalctl -u janri-riichi-dev -f
```

即可在实时日志中观察每局配牌、每步推理响应耗时（`pure-cpu` 单步前向约 `~100 ms`，或按 `--search-budget-ms` 控制搜索墙钟上限，均远低于平台超时限制）、终局顺位与 `matches.jsonl` 累计战绩统计。
