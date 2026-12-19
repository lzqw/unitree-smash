# ETH 派发机制与首单

**当前状态　PREPARED / NOT_SENT**　2026-12-15。本机只核验了 CLI、接入条件和首单文件。尚未发送任何消息，未开启 Sidecar、未修改 Antigravity 配置、未执行搜索或启动物理实验。当前未建立后台自动派单或监控。

唯一接收窗口为 `ETH`，ID `3beec21c-c111-4b32-842b-ae1ae22316a5`。禁用最近窗口、通配或新建会话作为替代。子答疑窗口不接单。

## 1　查验结论

| 本机证据 | 结论 |
|---|---|
| `~/.local/share/applications/antigravity.desktop` 与已安装应用 `~/.local/opt/antigravity/resources/app.asar` 包元数据 | 桌面版 2.34.0。桌面入口和语言服务在运行。应用能打开 URL 不代表能给指定会话发提示词 |
| 当前 PATH、常用安装目录与应用资源 | 未发现可直接使用的独立 `agy`。`~/.config/Antigravity/bin/agy-node` 是 Node 包装器。[Google CLI 说明](https://antigravity.google/docs/cli/commands/resume/) 介绍按 ID 恢复 CLI 会话。此处未验证它共享桌面 ETH 后端，不安装、不用 `-c` 猜目标 |
| `/home/autodrive/.gemini/antigravity/bin/agentapi --help` | 随应用安装的包装器实际调用 `/home/autodrive/.local/opt/antigravity/resources/bin/language_server agentapi`。本机帮助列出 `get-conversation-metadata`、`new-conversation`、`send-message`。Google [Sidecars 官方说明](https://antigravity.google/docs/sidecars/) 明确支持向已有会话按 ID 发送消息 |
| 仅运行 `agentapi get-conversation-metadata 3beec21c-c111-4b32-842b-ae1ae22316a5` | 退出 1，返回 `ANTIGRAVITY_LS_ADDRESS is not set`。本终端没有应用注入的连接上下文，用户配置中启用的 Sidecar 数为 0。未验证收件身份和空闲状态，不能声称已打通或已投递 |

官方能力存在。外部终端仅有文件访问权时不会自动获得应用的消息上下文。不要从其他进程抽取地址或凭据、猜端口、调用未公开 RPC、编辑 SQLite/数据库/转录、模拟键盘或重启进程。不要在确认送达前自动重发。此轮按“先报告、备好首单”停在发送之前。

## 2　首单短消息

以下代码块内原文可直接投入指定 ETH 窗口。只发送这段，避免整份方案占用上下文。它同时是后面发送命令读取的唯一正文。

```text
ETH，仅执行首单 ETH-20261215-T00-v1 一次。若本会话已有该单结果，请复述并停止。只读 /home/autodrive/LZQW/experiments/eth_normal_hit/plan_20261215/T00_MCTS_CPU.md，确认 SHA-256 为 457bd82bf396c300cb47e5a40be56c9c8012127a3927d69f445db50e6d2aa98d 后，原样执行其中唯一 Bash 块。仅 CPU 单线程，固定 32 个宏状态、28 次模拟、同权重配对 D1/D2。禁止训练、GPU、Isaac、改文件、改质量、动其他进程或续跑。禁止访问 /home/autodrive/LZQW 下 EXP.1、EXP2、EXP-paper/EXP.1、EXP-paper/EXP.2、unitree_smash/configs/shuttle_physics_v2.json、experiments/eth_normal_hit/runs/champion_physx_v2 及任何冻结归档。只回末行 JSON、退出码和一句判断。指纹不符或有阻塞时仅报原因并停止。
```

## 3　官方通道的分步用法

**第一步只查目标。** 在由 Antigravity 正常提供连接上下文的环境中执行下列只读查询。核对确切 ID、ETH 名称或项目关联、当前是否空闲、同单是否已执行。未返回必要信息时在原窗口核对。查询成功不构成投递。

```bash
id='3beec21c-c111-4b32-842b-ae1ae22316a5'
api='/home/autodrive/.gemini/antigravity/bin/agentapi'
"$api" get-conversation-metadata "$id"
```

官方接入可采用应用管理的一次性 command Sidecar。Google 规定每个 Sidecar 在 `~/.gemini/config/sidecars/<id>/sidecar.json` 定义，并在 `~/.gemini/config/config.json` 的对应 `sidecars` 项显式启用。下列仅为**查询用配置示例**，本轮未安装或启用，也不包含发送动作。它只适用于后续明确选择使用该机制时。命令型任务选 `restart_policy=never`，避免默认重启引发多次处理。应用会自行维护运行数据，严禁手工改会话存储。

```json
{
  "display_name": "ETH 单次会话核验",
  "command": "agentapi",
  "args": ["get-conversation-metadata", "3beec21c-c111-4b32-842b-ae1ae22316a5"],
  "restart_policy": "never"
}
```

**第二步才可单次发送。** 在前述检查完成且进入正式派发阶段后，使用受支持环境的 `agentapi send-message <conversation_id> <prompt>`。下面的 Bash 从本文件精确抽取第 2 节正文，并检查首单哈希。必须在同一授权连接环境中显式提供本次派单号 `ETH_CONFIRMED_JOB=ETH-20261215-T00-v1`，且已通过第一步核验。普通 Codex 当前 shell 即使设置派单号也缺少连接上下文。此命令未执行。

```bash
set -eu
id='3beec21c-c111-4b32-842b-ae1ae22316a5'
api='/home/autodrive/.gemini/antigravity/bin/agentapi'
p='/home/autodrive/LZQW/experiments/eth_normal_hit/plan_20261215'
test -n "$ANTIGRAVITY_LS_ADDRESS"
test "$ETH_CONFIRMED_JOB" = 'ETH-20261215-T00-v1'
test ! -L "$p" && test ! -L "$p/T00_MCTS_CPU.md" && test ! -L "$p/04_DISPATCH.md" || exit 1
msg=$(python3 -IB - "$p" "$id" <<'PY'
import hashlib, pathlib, sys
p = pathlib.Path(sys.argv[1])
assert p.resolve() == p
assert sys.argv[2] == "3beec21c-c111-4b32-842b-ae1ae22316a5"
body = (p/"04_DISPATCH.md").read_text(encoding="utf-8")
sep = chr(96)*3
parts = body.split(sep + "text\n")
assert len(parts) == 2
msg = parts[1].split("\n" + sep, 1)[0].strip()
digest = hashlib.sha256((p/"T00_MCTS_CPU.md").read_bytes()).hexdigest()
assert digest == "457bd82bf396c300cb47e5a40be56c9c8012127a3927d69f445db50e6d2aa98d"
assert digest in msg and msg.startswith("ETH，仅执行首单 ETH-20261215-T00-v1 一次。")
assert len(msg) < 1000 and "\n" not in msg
print(msg)
PY
)
test -n "$msg"
"$api" send-message "$id" "$msg"
```

若不能提供官方环境，直接将第 2 节送进已核对的 ETH 窗口即可。无须安装另一个 CLI 或改变 Agent 权限。不得把查询失败当成“会话不存在”。

## 4　流水与下一步

- `PREPARED` 表示任务文字和指纹就绪。`SUBMITTED` 要有发送命令成功响应。`ACK` 要有指定窗口确认收到同一任务号。`DONE` 要有退出码和实验回执。若只有超时或结果不明，记 `UNKNOWN`，先按任务号查收件记录，禁止自动重发。未通过校验记 `BLOCKED`。
- T00 的分母固定为 32 对和 896 次根模拟。若回放不确定，先核进程与数值；若最终动作 D2 覆盖不足，优先修访问分配；若覆盖高但慢，优先做 T20–21 剖析和批量求解。二者可并存。后续由 Codex 根据回执下发 [任务库](03_ETH_TASKS.md) 中的单一编号，禁止 ETH 自动连续跑完任务库。
- 独立于 T00，首个 GPU 批次只做 T01 通过后的 T02 小规模采证。未经真实适配器、同球时间连续和物理裁判验真，不发布“真实 16 kHz 双技能胜率”。
