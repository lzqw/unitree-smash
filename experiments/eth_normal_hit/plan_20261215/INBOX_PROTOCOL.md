# ETH 收件箱接单协议

仅限 ETH 窗口 `3beec21c-c111-4b32-842b-ae1ae22316a5`。根目录 `/home/autodrive/LZQW/experiments/eth_normal_hit/plan_20261215/`，下列路径均相对该目录。Codex 投单，ETH 执行。每轮最多一单，每个任务号最多执行一次。

## 启动与静默巡检

收到启动口令后，使用 Antigravity 官方 `schedule` 注册**唯一**巡检，参数为 `CronExpression: "*/2 * * * *"`、`IsDaemon: true`。已有同一巡检就复用。每 2 分钟在本窗口按本协议巡检一次，只扫描 `inbox/*.task.md`。若无法注册，仅在启动时如实报告，不以常驻脚本代替。

- 无任务、已有运行单、认领冲突或全部任务号已在 `done/`、`in_progress/` 中时，立即静默结束。无消息、无心跳文件、不复述旧结果。
- 以文件名去掉 `.task.md` 得到 `JOB_ID`，仅允许字母、数字、下划线和连字符。跳过已有同号任务单或 `done/<JOB_ID>.done.json` 的任务。按文件名字典序仅处理第一份新单，结束后等待下一轮。禁止扫描规划文档找任务、补跑前序、自动续跑或派生其他任务。

## 校验与原子认领

1. Codex 将原单逐字节复制到同一文件系统的非匹配暂存名，写入文件扩展属性 `user.job_id`、`user.source`（根目录下的原单文件名）、`user.sha256`（原单完整字节的 SHA-256）、`user.protocol=INBOX_PROTOCOL.md`，再原子发布为 `inbox/<JOB_ID>.task.md`。不得覆盖或复用旧号。ETH 用 Python `os.getxattr(path, "user.sha256", follow_symlinks=False).decode()` 读取标注，其他属性同理。
2. 先核对文件名、属性、正文任务号、目标窗口、执行范围与下方红线。只接受本地普通文件，拒绝软链接、越界路径与多重硬链接。原单须为本目录直接子文件。用 `hashlib.sha256(path.read_bytes()).hexdigest()` 核对任务单、原单和标注三者一致。**首单** `ETH-20261215-T00-v1` 的原单是 `T00_MCTS_CPU.md`，还必须等于 `457bd82bf396c300cb47e5a40be56c9c8012127a3927d69f445db50e6d2aa98d`。
3. 在短暂持有 `inbox/` 目录文件描述符的非阻塞排他锁（`fcntl.flock`）时复查运行单、同号归档与回执。用同盘 `renameat2(RENAME_NOREPLACE)` 将原文件移至 `in_progress/<JOB_ID>.task.md`，释放锁。仅成功认领者可执行。禁止复制后删除、覆盖或并发执行。认领后复核文件身份、哈希及同号回执，始终使用已核验内容。
4. 只运行本单指定执行块一次。校验失败的普通任务单仅按相同互斥规则隔离并回执 `BLOCKED`，不执行正文。遇链接或路径风险不跟随、不执行。中断或执行状态不明时保留认领记录，禁止自动重试、超时抢回或重新入队。新尝试必须由 Codex 另发新号。

## 标准回执与归档

执行完毕先将 UTF-8 JSON 写入 `done/` 的唯一临时文件，刷新后同盘原子发布为 `done/<JOB_ID>.done.json`，不得覆盖。然后原子移动认领单至 `done/<JOB_ID>.task.md`。若回执已存在，绝不重跑。归档失败只修复归档，不重新执行。回执结构如下，示例为未启动的阻塞情形。

```json
{
  "job_id": "ETH-20261215-T00-v1",
  "status": "BLOCKED",
  "exit_code": null,
  "last_json": null,
  "metrics": {},
  "artifacts": [],
  "reason": "未执行时填写具体原因"
}
```

退出码为 0 且结果完整时写 `DONE`，实验指标不达目标仍如实记录。校验失败、超时、非零退出或结果缺失写 `BLOCKED`，保留实际退出码和首个错误，未启动才用 `null`。`last_json` 保存标准输出末行解析得到的完整 JSON，缺失用 `null`。`metrics` 提取关键指标，`artifacts` 仅列真实产物绝对路径。T00 记录 D1/D2 延迟、二层覆盖、改判和回放差异，无实验文件时填 `[]`。

本协议统一接管队列流转与回执，替代原单中聊天回复和复述结果的要求。T00 的只读限制对实验本身不变，仅允许上述队列移动和回执写入。

## 不可越过的红线

绝不访问、遍历、修改或间接加载 `/home/autodrive/LZQW/` 下的 `EXP.1/`、`EXP2/`、`EXP-paper/EXP.1/`、`EXP-paper/EXP.2/`、`experiments/eth_normal_hit/runs/champion_physx_v2/`，以及任何 `shuttle_physics_v2.json` 和其他冻结区。不得修改原项目代码、既有权重、质量参数、USD、会话存储或干扰其他进程。冲突即停止，禁止越权。
