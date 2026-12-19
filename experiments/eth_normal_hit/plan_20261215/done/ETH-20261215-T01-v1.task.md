# T01　R7 高阻球配置绑定与 CPU 加载自检

派单号 `ETH-20261215-T01-v1`　｜　唯一目标 `ETH / 3beec21c-c111-4b32-842b-ae1ae22316a5`　｜　只执行 T01 默认批次一次

依照本目录 INBOX_PROTOCOL.md 校验、认领、回执和归档。前置单 `done/ETH-20261215-T00-v1.done.json` 已 DONE，退出码 0，SHA-256 为 `60c15ba61b2c29cd3b16f64008258ae44dd6646bdd1e1b5e6bf56eeae0df27f7`。D2 最终动作二层覆盖 32/32，P95 26.614 ms，改判 0/32。先锁定配置与加载口径，后续由 Codex 单独安排 T20。本单不运行任何搜索、训练、仿真或后续任务。

## 边界

工作根 E 为 `/home/autodrive/LZQW/experiments/eth_normal_hit`，D 为 E 下 `runs/champion_physx_real_L41`。仅 CPU 单线程。严禁读取、列举、写入或间接加载 `/home/autodrive/LZQW/` 下的 `EXP.1/`、`EXP2/`、`EXP-paper/EXP.1/`、`EXP-paper/EXP.2/`、`experiments/eth_normal_hit/runs/champion_physx_v2/`、任何 `shuttle_physics_v2.json` 及其他冻结区。不得全仓扫描、跟随 checkpoint 中的其他路径、改原项目文件/质量/USD/权重/旧报告、装包、联网、调用 GPU/Isaac 或干扰进程。先检查路径组件，遇链接、冲突或越界即停止。

除队列操作，只准新建 E 下 `next_l41/contract.py`、`tests/next_l41/test_contract.py` 和 `runs/next_l41/T01/ETH-20261215-T01-v1/` 中的产物及必要父目录。都是本单新增文件，禁止覆盖已有文件或复用已有输出目录。代码可在本单新文件内完成，勿修改任何原模块。实施前可只读 E 下 config.py、models.py、deployment_adapter.py、shuttle_perception.py、eth_normal_hit_env.py、eval_eth_normal_hit.py、embodied_alphazero 包内相关源码。仅用 CPU 安全加载函数，禁用主程序与默认路径回退。

## 指定输入与 SHA-256

逐个校验后再加载。前四项相对 D，后两项相对 E。资产只做文件摘要，禁止解析外部 USD 依赖。

- `champion_physx_real_L41.pt`　`3c33b0f53d286a0d5ac2b6b1642bc19b21b50c5cf32c8b6f7e7116f09d16e431`
- `policy_numpy_champion_physx_real_L41.npz`　`644adf5ea4dd867e669a9c1e800958d5620105fb0fc2872b9531fa6cbb6a792a`
- `stage_r7/resolved_config.json`　`ae9f7f1b356208f6570337c466b8f29af0e0909fab4e2c5d027e99d796dc0c41`
- `embodied_alphazero/embodied_alphazero_champion.pt`　`6bc1cc291ab9ff7591643f3a9da5361d5dfce8da4767e255ea7e0c5a0621049f`
- `assets/measured_weights.json`　`e90488ad5bd4cda3b042ecd91dd72b954b3fcd8166803b4470f6a0b84e75d2e3`
- `assets/Go2_Piper_measured_calibrated.usda`　`01a3d1f499b60a158d5799eedb695f7d90c72367b350030c40e5e02e035fe83d`

## 唯一执行任务

由 ETH 在以上两个新 Python 文件中实现本单，再按下方唯一命令执行自检一次。无需等待再次确认，不创建额外脚本。

1. 在 contract.py 提供可复用的版本化配置清单生成、严格校验和高阻球 NPZ 加载入口。核对 NPZ 的 source_sha256 与 LIVE PT，使用 allow_pickle=False。绑定默认关节角、规范化统计摘要、104→18 维度、关节顺序/单位、动作缩放、控制周期、执行边界、战术中心、碰撞参数、球场、资产与模型指纹。旧 NPZ 缺球型时只可通过源哈希明确匹配 R7 旁置配置，禁止静默采用低阻预设。关节证据不足的字段显式标未知、禁止作部署通过，不能猜。
2. 以 R7 LIVE 配置为参考，输出原 NPZ 运行时预设、PT、resolved_config、AZ 配置和路由有效值的差异表，标出各自来源。重点核对 eth_real、L=4.1 m、k=1/4.1、e=0.584、切向保留 0.730、100 Hz、0.75/2.65 rad、速度 [−1.2,3.8] m/s、工作区 x=[−0.18,1.08]、|y|≤1.45、z=[0.78,1.34] m。区分路由器现有 4.35 上限、解算器有效夹限和配置值。保留原 25 A 复现信息，不修改或宣称已满足 8.5 A。已知旧路径差异须报告，不要以此中断本次诊断。
3. test_contract.py 作为独立测试入口。固定 np.random.default_rng(20261215)，生成同一批 32×104 标准正态 float32 观测，使用原 PT LIVE mean_action 和 NPZ act 独立推理，依各自实际默认角、缩放与裁剪算出 q_des。核对形状、有限性、两路动作及 q_des 最大绝对差是否分别 <1e-5。仅在内存变异，逐项测试错误哈希、缺物理模式且无可信绑定、旧低阻回退、速度上限冲突、交换关节顺序必须拒绝。记录每项实测结果，禁止改原输入。无需回放物理历史。
4. 在指定独占输出目录生成 manifest.json、config_diff.json、metrics.json。测试脚本自行从 __file__ 定位 E 并将 E 的父目录加入 sys.path，使隔离模式可导入。输出末行 JSON 至少含 job_id、输入校验、两种 max_abs_diff、五项拒绝测试、差异摘要、下游可否采用及未核验项。诊断完整但指标未达标也须诚实保留结果，不能以业务不达标为由再跑一次。

```bash
cd /home/autodrive/LZQW/experiments/eth_normal_hit || exit 1
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 timeout 120s /home/autodrive/Isaac/env_isaaclab/bin/python -IB tests/next_l41/test_contract.py
```

## 回执后停止

按 INBOX_PROTOCOL.md 写入同号 done.json 并归档任务单。artifacts 列出实际新文件绝对路径，metrics 含新清单哈希、对齐误差、拒绝测试通过数和差异项。实测指纹不符、无法执行或输出不完整则 BLOCKED 并给出最小原因。本单结束，不动 T02、T20 或其他任务。
