# ETH-20261215-T02-v1　S3 终止与自动重置取证

唯一接收人 ETH 窗口 `3beec21c-c111-4b32-842b-ae1ae22316a5`。B1 共识 `8adba3aea7cb1de8`。本单仅限 R7 LIVE，Isaac Lab 机体物理 1 kHz，默认 8 环境 × 1310 tick，单一向量批次。禁止扩到 512、补做 S1/S2、预跑仿真、延时追加、别的候选、原单重跑、重训、接实机和任何后续单。

`R=/home/autodrive/LZQW`，`E=R/experiments/eth_normal_hit`，`D=E/runs/champion_physx_real_L41`，`N=E/next_l41`，`P=E/plan_20261215`，`V=P/collab_v2`，`Q=/home/autodrive/supermimic_e1_v2_recovery_scale`。本次唯一运行号与 JOB_ID 同值，`OUT=E/runs/next_l41/T02/ETH-20261215-T02-v1`。以下路径按上述根展开。

## 认领与许可

1. 只响应 B1 定向事件。遵守 `P/INBOX_PROTOCOL.md`、`P/03_ETH_TASKS.md` 统一约束及 T02、`P/01_MASTER_PLAN.md` 第 2、3 节及 `V/PROTOCOL_B.md`。不恢复轮询。核 `user.job_id`、`user.source=T02_MULTIHIT_GPU.md`、`user.sha256`、`user.protocol=INBOX_PROTOCOL.md`，任务单、P 下原单、标注与事件 SHA-256 四方一致。仅普通文件、单硬链接、路径逐级无软链。非阻塞排他锁锁住 inbox 目录描述符，查空闲、同号回执与归档，同盘 `renameat2(RENAME_NOREPLACE)` 到 `P/in_progress/<JOB_ID>.task.md`，释放锁并复核身份、哈希和唯一性。冲突按协议停。
2. ETH 先复述目标，独立复核下述动机、判据、反例、配置与现场风险，特别检查跨环境碰撞过滤、传感器时序、资源及隐式加载。有疑问时在 V 下通过 `python3 -IB partner.py` 的 `ask` 提交 NEEDS_CONSULT 或 CHALLENGE，写出问题、方法和现场证据，保留认领，结束回合等定向答复。无分歧才用 `agree --method … --site …` 提交独立证据。仅同一任务同一哈希双方 ALIGNED，且 `python3 -IB partner.py begin` 明确返回 `START_ONCE`，才可新增下述两个文件、审查实现、执行唯一命令块一次。超时、状态不明、STOP、HALTED、内容变化或证据不全均不得启动。变更执行内容须另批。
3. 只可新建 `N/termination_audit.py` 与 `E/tests/next_l41/test_termination_audit.py`，以及 OUT 内本单产物。发现已有文件或运行号即停，禁止覆盖。禁止访问、枚举、链接绕入、间接加载或修改 `R/EXP.1/`、`R/EXP2/`、`R/EXP-paper/EXP.1/`、`R/EXP-paper/EXP.2/`、`E/runs/champion_physx_v2/`、任意 `shuttle_physics_v2.json` 及其他冻结区。禁止全仓扫描、旧默认回退、跟随历史路径、修改项目原码、权重、冠军目录、资产、质量、惯量、USD、全局配置、桌面或会话存储，不动其他进程。

## 独立核验一　动机、假设与反证

- `E/eval_mjx_benchmark.py:160–236,466–528` 的 `fallen_ever |= term` 统计每条环境是否曾终止。历史 76/512 是环境占比，不给出事件数或物理成因。`hit_mask & ~term` 排除同拍终止。这里检验信息能否完整关联。批量、初态和随机数历史已不同，严禁宣称复现或排除 76/512，不能据本批推断改善。
- `/home/autodrive/Isaac/IsaacLab/source/isaaclab/isaaclab/envs/direct_rl_env.py:345–380` 在 10 个原生子步后递增回合时钟，先判终止、再算奖励、再按并集重置。`E/eth_normal_hit_env.py:887–905,978–990,1072–1209` 的奖励会推进槽位，重置会重采样并清触地、动作、动捕和 BMS。只读 step 返回后的状态会把新回合混入旧事件。预测逐环境逐 tick 的原生 term 等于独立位图并集，原生 trunc 等于独立超时，自动重置 ID 集合恰为二者并集，且每 ID 仅一次。任一不等保留首个反例并停。
- 预期回合上限 3.2 + 5×2 + 1 = 14.2 s，高于观测窗 13.1 s。核实实际 max_episode_length，预期零原生超时。首拍 1.2–3.2 s，后五拍各有 ±0.12 s 抖动，第六拍可晚于窗口。若发生超时，保留其前后计数并核对时钟，不能把批次结束强标为 trunc。对触地独有事件，比较终止前 0.5 s 内触地力连续时长、姿态裕度、支撑和换向。若已有持续越限或共现姿态位，单尖峰解释受反证。零事件或无匹配对照则写证据不足。

## 独立核验二　输入、现场与风险

Codex 已核 T01 回执、清单、输入指纹、原判据、调度与重置调用顺序，未探测 GPU 或启动仿真。ETH 在许可前只读复核，启动前再核实现与现场。先按词法拒绝禁区、越界与父目录跳转，逐级 lstat 防软链，核普通文件身份和 SHA-256 后才读内容或导入。只查已知路径。不得让 Python、原生加载器或 USD 解析器试探未核实的路径。

| 原始输入 | 锁定的 SHA-256 |
| --- | --- |
| P/done/ETH-20261215-T01-v1.done.json | 1f715e706a17216a6b1d9ff3b6be90994a31b337aad05faac0f54bb7d47f6491 |
| E/runs/next_l41/T01/ETH-20261215-T01-v1/manifest.json | 4169c0bd6b1467462a7c8048493ec354c81de77f754e84b9284a205d914edddc |
| N/contract.py | f90b47debc96edce590895415e670859dedb65c93adb9eb97595f248a8fb66fa |
| D/champion_physx_real_L41.pt | 3c33b0f53d286a0d5ac2b6b1642bc19b21b50c5cf32c8b6f7e7116f09d16e431 |
| D/stage_r7/resolved_config.json | ae9f7f1b356208f6570337c466b8f29af0e0909fab4e2c5d027e99d796dc0c41 |
| E/eth_normal_hit_env.py | 9acdd7bbb01d48f26926460703e0a1c652b27f241b0a7d7476bb6a102e847cc6 |
| E/eval_mjx_benchmark.py | 078f84132331daff7d56f1959c1645cf0320b0775d373767fa46229124c678b2 |
| E/assets/measured_weights.json | e90488ad5bd4cda3b042ecd91dd72b954b3fcd8166803b4470f6a0b84e75d2e3 |
| E/assets/Go2_Piper_measured_calibrated.usda | 01a3d1f499b60a158d5799eedb695f7d90c72367b350030c40e5e02e035fe83d |
| R/Go2_Piper_v2_Isaac/with_dock/measured/Go2_Piper_measured.usdc | cca44221a66023d1c666bc6b8c59091a431b42feee53f324bfef9e61ce1b0d38 |
| R/unitree_smash/configs/full_racket_reset_v4.json | 0d5246e0b39daabd0c0cb15f5259c7c61df455ccb191835932cc83f4886df25b |
| Q/configs/evaluation_protocol_v2.json | 421497aa51eecac023c70b200e8a75ecafff01527dcf215665d5d96c1e8266a8 |

1. T01 须 DONE、退出 0，`contract.verify_all_t01_inputs(E)` 六项哈希全过，NPZ 与 AZ 仅校验字节哈希，禁止反序列化或执行。去掉清单 `manifest_sha256` 后按 sort_keys=True、ensure_ascii=False、紧凑逗号冒号分隔的 UTF-8 JSON 复算，须为 `c06614185d5d0aa711af8fbd0ff2cc8d96a83667c31d911f63f097e0368c21e5`。T01 的 32 帧 PT/NPZ 动作、q_des 最大差为 5.0664e-7、7.1526e-7，反例拒绝 5/5，PT 与解析配置差异 0。仅证明离线一致。禁止用旧 NPZ 适配器、EMA、第二权重、AZ 路由或原评测 main。旧低阻默认与高层 4.35 m/s 均会污染本单。
2. 只用 `contract.load_torch_cpu_safe(path, allowed_root=E, expected_sha256=锁定值)` 解包 PT，核第 80 轮 LIVE、配置与清单一致。依 `E/eval_eth_normal_hit.py:72–96` 同构造参数，严格加载 `actor_state_dict`，eval、no_grad、mean_action。104 维 policy 输入，18 维动作。R7 eth_real，L=4.1 m，k=1/L，5.2 g，恢复 0.584、切向保留 0.730，网 x=1.50 m、高 1.524 m，速度 −1.2 至 3.8 m/s，仰角配置 10–66°、保留原求解器有效 6–66°。保留 25 A 配置和 use_np3o=False。电流为仿真估计，8.5 A 与真机校准均未验收。
3. 核 `E/config.py:578` 的 measured_calibrated 解析值、上表覆盖层与底层，先用不展开引用的只读元数据核原生依赖，哈希不等于依赖图已核。`E/eth_normal_hit_env.py:529` 仅走 `create_eth_normal_hit_env → JumpEnv → CoupledEnv`，核 Q 下 `quadsmash/tasks/stand/` 与 `quadsmash/physics/full_racket_v4.py` 的入口、包初始化与默认参数。`apply_neutral_arm_reset` 读上表 reset 文件，JumpEnv 读上表 protocol。`observation_contract` 引用 `native.quat_rotate`，同模块的 `physics_contract` 会读禁用文件，禁止调用它、`configure_ccd`、球体场景或 16 kHz 路径。导入前做本进程读写路径防护，核原生依赖不可依赖 Python 钩子兜底。不能证明安全即停止。
4. 只读核本机 GPU 占用、显存与磁盘余量、可用 headless 环境和解释器。忙则报排队，不抢占、不切卡、不降级。默认 env_spacing_m=0，须核 `coupled_env.py:_setup_scene` 复制、跨环境碰撞过滤与共享地面，三组非足触地传感器的部件和地面过滤，四足顺序及 sensor_foot_perm。按源码预核、构建后再核关节顺序，依次为 hip、thigh、calf 三组，每组 FL/FR/RL/RR，再接 joint1–6。核对默认姿态、18×2 限位、0.75/2.65 rad 缩放、夹限与原执行延迟，禁止按注释猜硬件映射。开跑前核一次实现与测试哈希，并在出口复核输入未变。

## 实现与证据约定

- 两个入口依下方参数实现。`-I` 下由文件位置算出 E 并验证，显式加入 `E.parent` 才导入项目。离线测试模块与审计纯函数无 Isaac、GPU 或模型导入副作用。脚本只接受本单指定参数值，拒绝配置缺失、重复与未知参数，独立核路径、清单及离线成功文件。只初始化一个 headless AppLauncher 和一个原生向量环境，严禁执行原评测程序。按下列次序连续完成。
- 从 PT 配置深拷贝，等效复用原评测的 S3 构造。设置 np3o.num_envs=8、np3o.seed=202699、physics_dt_s=0.001、control_dt_s=0.01、decimation=10、cuda:0，关闭 domain_rand、obs_noise、mocap.add_mocap_noise 和 curriculum，initial_difficulty=1，standing_env_ratio=no_target_slot_prob=0。构造时 post_jump_reset_prob=0，轨迹池原种子 202716。随后 eval_deterministic_mocap=True，无人工目标，挂好钩子，torch.manual_seed 与 numpy.random.seed 均设 202901，env.eth_cfg.targets.post_jump_reset_prob=0.25，只显式 env.reset() 一次。跳后是概率注入，保留初态与随机流摘要，局部 pj_mask 不可得时只标推断或未知，不重抽、不假定两条。1310 次从当前 policy 取动作并调用一次 env.step，原生正常自动重置照常记录。无额外 sim.forward、step、重采样或改写返回值。
- 纯函数 `decode(snapshot, thresholds)` 按原 dtype 独立计算六位。位 0 为三组 body/arm/tool 的 `sum(s.data.force_matrix_w.norm(dim=-1).sum((1,2)) for s in ground_sensors) > 1.0` 且 terminate_on_body_ground=True，同时保留未门控力位。足力另列。位 1 为 root_pos_w 的世界 z < 0.17 m。位 2、3 为从 root_quat_w 经 euler_xyz_from_quat 和 wrap_to_pi 后的 |roll|、|pitch| 各 > radians(48)。位 4、5 分别为 root_state_w、全体 joint_pos 任一非有限。独立 timeout 用 episode_length_buf >= max_episode_length，允许与 term 同现。其他非有限是安全故障，不能擅加原生终止位。
- 仅包装本环境实例的绑定方法，原方法各调用一次。以 (run, env_id, episode_id, global_tick) 做键，保存回合 tick、动作序、子步号、单位与时间戳。`_get_dones` 入口克隆原始状态、传感器、slot_idx、traj_ids、target_times、target_active、hit_fired、目标与拍态，计算独立位图。出口克隆真实 term/trunc 和 body_contact_now。奖励后在 `_reset_idx` 入口先克隆 env_ids、reset 标记、last_diagnostics、命令、BMS 与整个旧回合证据，再调原重置并仅给相应环境换代。非重置行也核对奖励后 hit_mask 与返回值。初始化单列，不计入事件。禁止只留 tensor 视图或把自动重置帧拼回前缀。
- 按环境在 GPU 预分配环，保存终止前 50 个完整控制 tick 和当前帧，短回合按实际长度标左删失。仅在本次 step 物理循环的每个现有 scene.update(dt) 完成后只读采样并核子步时间戳，分组及按部件保存可得的接触力分量、峰值、力模积分 ΣF·0.001、连续时长和第一次越限。聚合值不能代替原生末帧判据。若传感器无法无扰提供子步信息，明确记录采样频率和缺项，不能把 100 Hz 末值当 1 kHz 峰值。按事件批量导出可复核前缀，环回不跨回合。
- 记录位姿速度、关节 q/qd/τ、动作裁剪与限位、cmd_q18、命令龄、质心/足力/支撑、摩擦来源、估算电流、sum12 及连续超 225 Nm 的时长与 0.03 s 门槛，保留场地坐标与原点。命令、扭矩和奖励分开标时钟。辅助项不可观测填 null 加原因。每 tick 记位图对照、调度、动作和重置索引，逐步校验全局计数增 1、物理子步增 10、回合计数与换代一致。关键证据缺失即停。
- 离线测试须先通过。用人工张量和独立手算期望覆盖正常、六个单因、相等及两侧、分组求模后求和与相消反例、禁用触地门控的对照、角度环绕、NaN/Inf、多个同步位、纯超时和共现、同拍 hit+term、异步多环境复位、同一环境二次事件、短环与覆盖、重置后原张量清零、零事件、批末删失和错误时钟拒绝。测试内的人工非有限与真实运行隔离。测试失败退出非零，严禁起 GPU。

## 唯一执行块

许可和独立实现审查均通过才执行。OUT 必须全新，日志与实测文件独占创建。只在离线子进程屏蔽 CUDA。`term_events.jsonl` 预创建为空，仅本次采集器持有并追加真实记录。两阶段分别保存日志，保留首次失败退出码。成功时 result.json 是单行 UTF-8 JSON，采集器在关闭并校验所有产物后写出。

```bash
set -euo pipefail
set -C
umask 077
E=/home/autodrive/LZQW/experiments/eth_normal_hit
PY=/home/autodrive/Isaac/env_isaaclab/bin/python
OUT="$E/runs/next_l41/T02/ETH-20261215-T02-v1"
cd "$E"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
test ! -L "$E/runs/next_l41/T02"
mkdir -p -- "$E/runs/next_l41/T02"
mkdir -- "$OUT"
: > "$OUT/term_events.jsonl"
env CUDA_VISIBLE_DEVICES="" "$PY" -IB "$E/tests/next_l41/test_termination_audit.py" \
  --output "$OUT/offline_tests.json" > "$OUT/offline.log" 2>&1
test -s "$OUT/offline_tests.json"
"$PY" -IB "$E/next_l41/termination_audit.py" \
  --job-id ETH-20261215-T02-v1 --output-dir "$OUT" \
  --receipt "$E/plan_20261215/done/ETH-20261215-T01-v1.done.json" \
  --manifest "$E/runs/next_l41/T01/ETH-20261215-T01-v1/manifest.json" \
  --checkpoint "$E/runs/champion_physx_real_L41/champion_physx_real_L41.pt" \
  --resolved-config "$E/runs/champion_physx_real_L41/stage_r7/resolved_config.json" \
  --backend isaaclab --headless --device cuda:0 --actor live --suite S3 \
  --num-envs 8 --ticks 1310 --physics-dt 0.001 --control-dt 0.01 \
  --base-seed 202699 --suite-seed 202901 --post-jump-reset-prob 0.25 \
  > "$OUT/run.log" 2>&1
test -s "$OUT/result.json"
cat -- "$OUT/result.json"
```

## 验收、停止与回执

1. 退出 0 且离线断言全过、8 条环境跑满 1310 步、10480 个环境控制 tick、每条 13100 个物理子步、合计 104800 个环境子步，时钟、动作、位图、换代、自动重置对账差异全零。在 OUT 内保存逐 tick 索引 `ticks.jsonl` 和调度/击球账 `shots.jsonl`。记录每个产物路径、seed、原始和有效配置差异、版本与哈希、初始化和事件 ID、运行耗时及任何采样缺口。部分运行只报实测分母和最后安全点。
2. `term_events.jsonl` 每个 term 或 trunc 的环境事件一行，含前后掩码、六位原值与阈值、旧回合键、重置 ID、首个可见越限及同刻全体位、共因、拍次、相位和前缀定位。并发多位只计一个事件。零事件保留零行文件，并给无事件逐步证据。`causes.json` 分列每环境首次 term 和全部 term 的首因组合表、多标签共因表及触地部件。首因按最早可验证时间，同采样时刻并列，无法排序写未知。按拍次、击前/挥拍/回收/换向、跳后类型、速度/偏航、目标位移和可用时间分桶。同批有可比稳定前缀再配对。不能把触发位推断成失稳根因。
3. `result.json` 给出发生过 term 的去重环境数/8、所有 term 事件数及每千环境 tick、每千实际触发拍的事件数，分别列 trunc、交集、重置并集、首次终止 tick 和初始回合无重置完成六拍数/8。按 (env,episode,slot) 对账有效预定拍、原始 hit_mask、同拍终止、未触发即重置取消、超时和窗末未到删失。初始与重置后计划分账，不硬填 48 拍。历史有效拍为 hit_mask & ~term。按原评测 236–299 行以重置前拍态、位置误差 ≤0.12 m、法向对齐、显式高阻 k 和原反弹参数算解析合法球。报两种比率。历史口径分子为有效拍中解析合法数，分母为历史有效拍。计入失败的口径分子为解析合法且同拍无 term 和 trunc 的拍数，分母为所有已触发拍加因 term 或 trunc 被取消的未触发有效计划拍（并集去重）。窗口结束时未到的拍只列删失。分母为零填 null 并附计数。
4. 正常有限终止继续原生自动重置。非有限、意外物理重置、时钟或动作错位、判据/ID 不符、写入或禁区风险、资源冲突立即安全停本作业，保留首错、现场和已完成部分。严格 JSON，非有限用 null 加字段/索引及类型。可安全原地暂停时按 V 协议 `pause` 留证后 `ask`，再对齐且 begin 返回 `CONTINUE_SAME_RUN` 才能在同一进程同一运行点继续。不能安全续行则 BLOCKED，绝无重启。同单前后共最多 3 轮，仍有争议 `halt` 并交用户裁决。
5. 按协议将 `job_id,status,exit_code,last_json,metrics,artifacts,reason` 七字段写入 `P/done/ETH-20261215-T02-v1.done.json`。同盘唯一临时文件刷新、fsync、无覆盖原子发布后才原子归档原认领单。结果完整且退出 0 写 DONE，实测未达预期如实写，缺证据、异常或未启动写 BLOCKED，留实际退出码与首错，未启动退出码为 null，末行 JSON 缺失为 null。metrics 摘录分母、关键计数、失败 ID、输入输出哈希、唯一命令出处与安全核对。artifacts 只列 OUT 内本次真实普通文件绝对路径，含 term_events.jsonl、离线结果、首因/共因表、逐步与拍次账、实际前缀、日志和结果，禁止列目录、源文件、软链或虚构路径。未启动不造产物。归档即停，不再接单。
