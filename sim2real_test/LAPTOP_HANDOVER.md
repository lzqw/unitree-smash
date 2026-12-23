# QuadSmash (Unitree Go2 + AgileX PiPER + Racket) 真机测试交接文档

> **【2026-12-03 当前活跃任务置顶】给笔记本端 Antigravity 的说明**：
> - **请优先阅读今日任务单**：同目录 **`TODAY_TASK.md`**（即 `sim2real_test/LAPTOP_TODAY_TASK.md`）以及本文 **第 13 节（测试工程 4：移动+高跳 `Stage 9A/9B`）** 和 **第 14 节（测试工程 5：新版 Step 22b 进阶三档定向斜跳扣球 `Stage 10A/10B/10C`）**。
> - **最新进度**：2026-12-01 真机已全部通过小范围移动（`Stage 8-0/8A/8B`）与高跳阶梯（`Stage 5A/5B/6A 37.0cm / 6B 43.6cm`）；**今日主测目标为测试工程 5（`Stage 10A → 10C → 10B`，自带 100 Hz 实时 69%-SoC BMS 护栏与 `settle_kd=1.45`）**，体力与电量充裕时可顺带加测测试工程 4（`Stage 9A → 9B`）。
> - 下文第 1–12 节保留了完整的硬件契约、环境排坑、以及历史实测日志（不可回退）。请先核对硬件只读探针 `./run_probe.sh` 并经现场确认后再执行任何 `--mode live` 操作。

---

## 1. 任务目标与当前定位

- **核心目标**：在不重新训练策略、不依赖外部视觉追球、不考核击球成功率的前提下，在真实 **Go2 + PiPER + 球拍** 实验平台上安全完成完整动作流程验证：
  **四足站立预备 → 下蹲蓄力与起跳 → 空中高位挥拍 → 落地缓冲调平 → 稳定直立保持（全程不摔倒、不超硬件包络）**。
- **双机分工**：
  - **训练/仿真工作站（`autodrive` 主机，Ubuntu 24.04.4 + RTX 5080）**：存放完整 `unitree_smash` 仓库、Isaac Lab 5.1 物理压测报告、Isaac Sim 6.0.1 有头模式 RTX 效果视频（均已验证完成）。
  - **当前真机笔记本（`lzqw-Inspiron-7591`，Ubuntu 24.04.4）**：部署目录为 **`~/quadsmash_real_test`**，已通过有线网卡直连 Unitree Go2、通过 USB-CAN 直连 AgileX PiPER，运行**零 PyTorch 依赖的纯 NumPy 100 Hz 真机控制器**。
- **当前进度**：
  - 仿真 500 Hz（64 回合）+ 2000 Hz（32 回合）双步长压测已完成：**96/96 (100%) 零摔倒、96/96 (100%) 硬件安全包络零报警**。
  - 笔记本环境、Go2 网口、PiPER `can0`、Python `.venv`、单元测试、三阶段 Dry-Run 及双端只读诊断（`./run_probe.sh`）均已验证通过。
  - **尚未执行任何真机电机上电/运动指令**——等待 Go2 后髋电机降温并由现场人员挂好保护绳后，进入分阶段真机实测。

---

## 2. 本机硬件、网络与软件环境现状（已实测验证）

| 项目 | 当前配置 / 实测状态 | 备注 |
|---|---|---|
| 操作系统 | Ubuntu 24.04.4 LTS (`7.0.0-44-generic`) | Python 3.12.3 |
| 项目目录 | `~/quadsmash_real_test` | 完全自包含，无需工作站路径或 Isaac Sim |
| Python 虚拟环境 | `~/quadsmash_real_test/.venv` | 纯 NumPy 后端，**无需 PyTorch** |
| Go2 网卡 | `enx9c69d36ff46a`（ASIX AX88179 USB 千兆网卡） | NM 配置名 `"Wired connection 1"`，静态 IP `192.168.123.99/24`，`ipv4.never-default yes`（已持久化，不抢占 `wlo1` Wi-Fi） |
| Go2 IP | 主控 `192.168.123.161`（`1.4 ms`），Orin `192.168.123.18`（`3.0 ms`） | Ping 0 丢包，`rt/lowstate` 正常接收 |
| Go2 SDK | `unitree_sdk2py 1.0.1` + `cyclonedds 0.10.2` | C 库位于 `~/quadsmash_real_test/cyclonedds_0102/lib`，已通过 RPATH 绑定到 `_clayer` / `_idlpy`，**无需手动设 `LD_LIBRARY_PATH`** |
| PiPER CAN | `can0`（`candleLight` USB-CAN，`gs_usb`，`1d50:606f`） | `1000000 bps` (1 Mbps)，`piper_sdk` (`C_PiperInterface_V2`)，200 Hz 实时反馈 |
| 最近一次只读探针（2026-11-30 18:56） | Go2 电量 `89% (31.93V)`，卧姿（倾角 `5.73°`），高层模式 `mcf`；PiPER `NORMAL / STANDBY / Error 0`，`q_sdk=[-3.02°, -1.99°, +1.95°, -3.29°, +22.13°, -71.98°]` | **注意：探针时 `RR_hip`/`RL_hip` 温度为 `79°C`（从 `83°C` 降温中），上电前务必用 `./run_probe.sh` 确认已降至 `< 60°C`** |

---

## 3. 目录结构与现成脚本（`~/quadsmash_real_test`）

```text
~/quadsmash_real_test/
├── HANDOVER.md                    # 本交接文档
├── .venv/                         # Python 3.12 独立虚拟环境 (numpy, pytest, cyclonedds 0.10.2, unitree_sdk2py, piper_sdk, python-can)
├── cyclonedds_0102/               # 预编译的 Ubuntu 24.04 x86_64 libddsc 0.10.2 + libcycloneddsidl 0.10.2
├── unitree_sdk2_python/           # 可编辑安装的 unitree_sdk2py 1.0.1（已去除 <Tracing> XML）
├── bringup_can0.sh                # 重启或重插 USB-CAN 后一键拉起 can0 (1 Mbps)
├── run_probe.sh                   # 纯只读 Go2 + PiPER 实时诊断（输出 last_probe.json，零运动下发）
├── run_dry_run.sh                 # 离线 100 Hz 三阶段 Dry-Run 校验（零运动下发）
├── run_stage1_live.sh             # 真机 Stage 1：原地站立 + PiPER 高位挥拍
├── run_stage2_live.sh             # 真机 Stage 2：低幅缓冲小跳 + 高位挥拍 + 恢复
├── run_stage3_live.sh             # 真机 Stage 3：完整起跳 - 空中高位挥拍 - 落地直立恢复
├── last_probe.json                # 最近一次只读探针输出
└── sim2real_test/
    ├── weights/g04_elite_metrics.json  # 冻结的 G04 精英 14 维起跳恢复参数 (SHA256 b3bbe99960fcdf80..., 零训练)
    ├── hardware_contract.py            # Go2 SDK2 12 轴序映射、PiPER S-V1.9-0 零偏映射、限幅与数据包打包
    ├── safe_motion_controller.py       # 100 Hz 控制器 (支持 PyTorch 与纯 NumPy 双后端，误差 <1e-4 rad) + RealRobotSafetyGuard
    ├── real_robot_test_runner.py       # 真机运行主程序 (--mode dry-run / probe / live)
    ├── setup_laptop.sh                 # 综合体检脚本
    └── tests/                          # 纯 CPU 单元测试 (10 项全过, 0.68s)
```

---

## 4. 控制架构与已验证的物理参数（改动前必读）

控制器位于 `sim2real_test/safe_motion_controller.py`，**100% 仅使用板载传感器**（Go2 IMU `gyro_b`/`gravity_b` + Go2 12 轴腿部编码器 + 时钟 `sim_t`），不读取任何球信息或外部动捕：

1. **复用预训练基础参数**：加载 `sim2real_test/weights/g04_elite_metrics.json`（G04 演化的 14 维参数，`crouch_time=0.248s`, `tuck_time=0.144s` 等），并在其上叠加经 500 Hz 与 2000 Hz 双步长验证的真机稳态参数。
2. **关键物理配平（切勿随意改符号）**：
   - **`front_bias = -0.12`（负号很关键）**：因 5 kg PiPER 机械臂安装在 Go2 前半部，在 `teacher_action` 中 `front_thigh += bias`、`rear_thigh -= bias` 且蹬伸为负值，故**负 `front_bias` 加强前腿托举、削弱后腿推力**，可将空中低头角从 `+40°` 压平并彻底消除 2 kHz 下的前翻/后仰悬崖。改为正值会加剧低头导致摔倒！
   - **`t = 0.800s` 的 `5e-4 s` 过渡桥**：在 `sim_t=0.80s` 处通过 `obs_filt[775] = sim_t - 5e-4` 产生确定性的 1 拍（10 ms）中立位过渡，避免从预站立直接阶跃切入深蹲引起足端减载弹跳。
   - **落地后纯板载稳态保持**：
     - 死区抗塌腰高度 PI（基于 4 条小腿编码器均值 `target_calf_off = +0.01`，只在下沉 `sag_err > 0` 时抬升）；
     - 俯仰 PI+D + 髋关节横滚阻尼 `(-roll_kp * gy - roll_kd * wx) * [1, -1, 1, -1]`；
     - `t = 2.25s..2.90s` 平滑衰减动态落地增益至安静持力（`calm_damp=0.015`, `calm_roll_kp=-0.35`, `calm_pitch_fb=-0.38`），消除 10 ms 延迟下的站立微晃，Go2 稳态腿力矩仅 `~10–13 Nm`。
3. **PiPER 无碰撞空中高位挥拍轨迹（矢状面 `J1=J4=J6=0`，避免滚转/偏航扰动）**：
   - `arm_ready_deg = (0, 73, -148, 0, -50, 0)`：紧收于 Go2 质心正上方，大幅缩短 3g 起跳瞬间的 J2 力臂；
   - 腾空 0g 窗口（`t_takeoff + 0.03s` 起）执行 `ready → peak (0, 44, -134, 0, -50, 0) → smash (0, 92, -96, 0, -22, 0)`，限速 `arm_max_speed_rad_s = 2.05 rad/s`（低于 PiPER `3.14 rad/s` 规格上限）；
   - 经 `PiperGeometry.forward()` 运动学核验，全程球拍位于 `z >= +0.80 m` 机身正上方无自碰撞，仿真峰值力矩为 PiPER 真实包络 `[30, 32, 25, 12, 12, 8] Nm` 的 `0.80x–0.90x`。
4. **仿真压测基准（作为真机对照参考）**：
   - **500 Hz (64 回合，4 级 Sim-to-Real 扰动)**：零摔倒 `64/64 (100%)`，严格零机身触地 `62/64 (96.9%)`，硬件零报警 `64/64`，最差落地后倾角 `15.2°`，标称/综合真机终态倾角 `0.5° / 0.9°`，峰值跳高 `0.39–0.46 m`，滞空 `0.19–0.24 s`。
   - **2000 Hz (32 回合交叉验证)**：零摔倒 `32/32 (100%)`，严格零机身触地 `29/32 (90.6%)`，起跳与硬件零报警 `32/32`，最差倾角 `19.3°`。

---

## 5. 硬件契约与绝对安全红线（不可违背）

1. **Go2 SDK2 协议契约（`hardware_contract.py` + `real_robot_test_runner.py`）**：
   - 模型顺序为 `FL, FR, RL, RR`（先 4 hip，再 4 thigh，再 4 calf）；Go2 SDK2 顺序为 `FR(0-2), FL(3-5), RR(6-8), RL(9-11)`（每腿 `[hip, thigh, calf]`）。已由 `quad_legs_to_go2_sdk` / `go2_sdk_to_quad_legs` 严格转换并通过单测。
   - `LowCmd_` 的 `motor_cmd[12..19]` 必须填 `mode=0x01, q=2.146e9 (PosStopF), dq=16000.0 (VelStopF), kp=kd=tau=0`；阻尼停机时 `0..11` 填 `q=2.146e9, dq=0, kp=0, kd=2.0, tau=0`；每帧必须重新计算 `cmd.crc = crc.Crc(cmd)`。
   - 发布 `rt/lowcmd` 前必须经 `MotionSwitcherClient.CheckMode()` 确认高层模式（如 `mcf`）已释放，**绝不可与高层运控并发抢控制权**。
2. **PiPER `S-V1.9-0` 固件契约**：
   - 坐标换算：`q_sdk = q_model - [0, +2°, -2°, 0, 0, 0]`，`JointCtrl` 单位为 `0.001 deg` 整数（`mdeg`）。
   - **严禁发送任何机械臂重新标零（zero calibration）指令**；上述偏移纯属软件坐标映射，且实机探针已通过静置角 `J2=-1.99°, J3=+1.95°` 印证无误。
3. **在线软件安全守护（`RealRobotSafetyGuard`）**：
   - 实时监测：站立倾角 `> 35°` / 腾空倾角 `> 55°`、任意 Go2 电机温度 `>= 65°C`、状态延迟 `> 0.10 s`、站立腿部跟踪误差 `> 28°`、任意 `NaN/Inf`。
   - 一旦触发或 `Ctrl+C`，`finally` 块立即向 Go2 发送 `0.6 s` 纯阻尼保护指令并保持 PiPER 当前位姿不失能跌落。

---

## 6. 已踩并已彻底解决的坑（切勿回退！）

1. **禁止安装 apt `cyclonedds-dev` / `libddsc0t64`**：Ubuntu 24.04 apt 自带 `0.10.4` 会与 `cyclonedds_0102` (`0.10.2`) 混载导致 `Topic` 初始化报 `DDS_RETCODE_PRECONDITION_NOT_MET`。本机已卸载 apt 版并把 `_clayer`、`_idlpy` RPATH 锁死在 `~/quadsmash_real_test/cyclonedds_0102/lib`。
2. **禁止恢复 `unitree_sdk2py/core/channel_config.py` 中的 `<Tracing>` 块**：Ubuntu 24.04 开启 `_FORTIFY_SOURCE` 后，多 IPv6 网卡环境下 `<Tracing><Verbosity>config</Verbosity><OutputFile>/tmp/cdds.LOG</OutputFile></Tracing>` 会直接触发 `*** buffer overflow detected ***` 崩溃。现已在 `channel_config.py` 与 `real_robot_test_runner.py` 双重剥离。
3. **禁止给 `enx9c69d36ff46a` 设置默认网关**：必须保持 `ipv4.never-default yes`，否则笔记本 Wi-Fi 上网与 SSH 会断。
4. **无需在本机安装 PyTorch**：纯 NumPy 后端单步 P99 仅 `0.27–0.32 ms`（100 Hz 预算 10 ms 的 1/30），且零依赖冲突。

---

## 7. 给笔记本端 Antigravity 的实机联调建议（下一步该怎么做）

在执行任何 `--mode live` 前，务必与现场操作员逐项确认：

1. **第一步：检查降温与连接（纯只读）**
   ```bash
   cd ~/quadsmash_real_test
   ./bringup_can0.sh   # 仅在重启或重插 USB-CAN 后需要
   ./run_probe.sh
   ```
   确认：Go2 `motor_temp_min_max_c` 最高温 `< 60°C`（此前 `RR_hip`/`RL_hip` 为 `79°C`）、电量充足、PiPER `status == "connected"`。

2. **第二步：上机前可优先优化的两处现场体验细节（建议与用户确认后再改）**
   - **卧姿起身平滑度**：当前 Go2 处于卧姿（`thigh ≈ 1.27 rad, calf ≈ -2.85 rad`），而 `real_robot_test_runner.py` 的 `pre_move_s` 默认 `2.0 s` 且同时拉起 Go2（`Kp=25`）与 PiPER 到就绪位。负载 20.7 kg 从卧姿直接起身时，建议先检查：
     - (a) 将起身与臂预定位拆成更温和的两步（先慢速 `3.5–4.0 s` 站稳，或调高起身阶段 `Kp` 如 `35→25` 渐变，或先由遥控器在保护绳下站好再切入），避免 `2.0 s` 内跟踪误差触发 `leg_tracking_error > 28°` E-stop；
     - (b) 动作结束后目前会在 `4.5 s` 结束立即切纯阻尼（`kp=0, kd=2.0`），若现场无人托住保护绳，Go2 会直接软塌趴地。建议在 `real_robot_test_runner.py` 增加动作后**保持站立等待操作员按回车或 `Ctrl+C` 再缓蹲下趴**的逻辑，实机体验会安全得多！
   - **真机遥测落盘**：在 `run_live_hardware` 中将每拍 `sim_t, grav, gyro, q_meas, q_cmd, temps, guard_reason` 保存为 `.npz`/`.json` 日志，方便每次实测后分析实机起跳高度、倾角与电机温升，按需微调参数。

3. **第三步：严格按梯队上机（全程必须挂松弛保护绳 + 备好物理急停遥控）**
   - **0.5 阶段（强烈建议）**：先单独测 PiPER 慢速走到 `arm_ready_deg` 确认转向、零偏与球拍不碰 Go2 机身；再单独测 Go2 不起跳温和起身与站稳（`PIPER_CAN=""`）。
   - **Stage 1（`./run_stage1_live.sh`）**：Go2 原地稳站 + PiPER 完整高位挥拍，核对动态挥拍反作用力下 Go2 稳定性与净空。
   - **Stage 2（`./run_stage2_live.sh`）**：低幅缓冲小跳 + 高位挥拍 + 稳定恢复，确认 4 足离地与着陆阻尼。
   - **Stage 3（`./run_stage3_live.sh`）**：完整起跳 - 空中高位挥拍 - 落地直立恢复。

4. **现场微调旋钮速查（`sim2real_test/safe_motion_controller.py` → `SafeMotionStageConfig`）**
   - 跳得偏低 / 偏高：微调 `extend_thigh`（默认 `0.82`）、`extend_calf`（默认 `0.96`）、`push_time_s`（默认 `0.163`）。
   - 空中前倾（低头）/ 后仰（抬头）：微调 `front_bias`（默认 `-0.12`；**更负 = 前腿更用力/减少低头**，更正 = 后腿更用力/减少后仰）。
   - 落地后站高偏矮：增大 `kp_sag` / `ki_sag` 或微调 `settle_rec_posture`（更负站更高）。
   - 落地后稳态发抖：降低 `calm_damp` / `calm_pitch_fb` / `calm_roll_kp` 或调小 `vel_lpf_alpha`（增强低通滤波）。

---

## 8. 2026-11-30 真机全流程验收记录与实测固化改动

2026-11-30 晚在真实 **Unitree Go2 + AgileX PiPER + 羽毛球拍** 实验平台上，按 **阶段 0.5A → 0.5B → Stage 1 → Stage 2 → Stage 3** 完整梯队完成真机联调与验收，全部 100 Hz 逐拍遥测日志已保存于 `live_logs/`。

### 8.1 新增安全急停与实机交互能力
- **多通道急停**（`hardware_contract.py` + `safe_motion_controller.py` + `real_robot_test_runner.py`）：
  - **Go2 无线遥控器急停**：100 Hz 解析 `LowState_.wireless_remote`，按下 `L2+B`、`L1+L2` 或 `Start` 在 10 ms 内立即触发软急停；
  - **终端单键急停**：`TerminalEstopListener`（`cbreak` 非阻塞监听），按 `SPACE` / `ESC` / `Ctrl+C` 或收到 `SIGTERM` 立即急停；
  - **PiPER 急停主动原地锁位**：急停或退出时立即读取实测关节角并以 `15%` 速度持续下发 `JointCtrl(q_meas)` 原地锁死（不失能不砸落），同时 Go2 发送 `0.6s` 纯阻尼保护；
  - **独立急停脚本**：`./emergency_stop.sh`（先向运行中的 `--mode live` 发 `SIGINT`，再执行 `--mode estop` 强制 Go2 阻尼并锁住 PiPER，支持 `--piper-hard-estop`）。
- **实机起落体验与遥测**：
  - `PRE_STAND` 默认 `4.0s`（前 `3.0s` 用 `Kp=60, Kd=3.0` 稳步站齐，后 `1.0s` 平滑过渡至各阶段 `leg_kp / leg_kd`），PiPER 通过 `_enable_piper_and_wait()` 确认 6 轴全部使能后每拍同步下发 `MotionCtrl_2 + JointCtrl`；
  - 动作完成后保持平稳站立，等待操作员按 `ENTER`（或 Go2 遥控 `L2+A`）执行 `2.5s` 温和缓趴，再切纯阻尼；
  - 每次 `--mode live` 无条件落盘 `live_logs/<timestamp>_<stage>.npz` 与 `_summary.json`；
  - 新增单部件校验脚本：`./run_stage0a_piper_only.sh`（仅低速测 PiPER）与 `./run_stage0b_go2_stand.sh`（仅测 Go2 起身/稳站/缓趴）。

### 8.2 真机校准后的核心参数与验收数据
1. **实机发现并解决的关键物理问题**：
   - 20.7 kg 真实负重下 `Kp=25` 偏软，升级为 **`Kp=35, Kd=1.0`** 并校准站立跟踪误差守护阈值为 `45°`（起跳动态窗口内放行瞬时推力偏置、保留倾角/温控/超时/手动急停全守护）；
   - 原站立俯仰项 `dp` 仅调大腿导致后脚前滑坐塌，升级为 **大腿 `±dp` + 小腿 `∓2·dp` 纯垂直联动调平**（Stage 1/2/3 稳态倾角均降至 `0.7°~1.5°`）；
   - 起跳蹬伸阶段开启 **小腿推力前偏联动（`push_calf_bias_scale=1.15`, `front_bias=-0.28`）** 消除后小腿超前踢蹬导致的空中 `-32°` 低头；
   - Stage 3 采用 **预引拍单向挥拍**（`arm_ready_deg = arm_peak_deg = (0, 50, -140, 0, -50, 0) → arm_smash_deg = (0, 92, -96, 0, -22, 0)`，`swing_start_offset_s=-0.18s`，`piper_swing_speed_pct=100`，`arm_max_speed_rad_s=3.10 rad/s`），消除 `J2` 折返与固件滞后，实现腾空期三轴同步挥拍。
2. **最终验收遥测摘要（`live_logs/`）**：
   - **Stage 0.5B（`20261130_201537`）**：温和起身 + 稳站（角速度 RMS `0.017 rad/s`）+ 缓趴，`completed_clean`，最高温 `55°C`。
   - **Stage 1（`20261130_202311`）**：原地稳站 + 完整高位挥拍，挥拍最大倾角 `6.6°`，稳态俯仰 `+0.2°`（倾角 `1.5°`），`completed_clean`，最高温 `54°C → 53°C`。
   - **Stage 2（`20261130_203924`）**：低幅小跳 + 高位挥拍 + 落地恢复，空中低头 `-23.5°`，落地 `0.30s` 拉平至 `+1.6°`，`POST_HOLD` 倾角 `1.4°`，`completed_clean`，最高温 `47°C`。
   - **Stage 3 最终连续两次复现（`20261130_205236` & `20261130_205525`）**：
     - 腾空最大低头仅 **`-11.5°` / `-11.0°`**（最大倾角 `11.9°` / `11.2°`），横滚 `< 3.5°`；
     - `J2/J3/J5` 在 `t=1.20~1.60s` 腾空期同步完成 >90% 满幅挥拍；
     - 着陆缓冲最大倾角仅 **`10.0°` / `9.0°`**，稳态恢复倾角 **`1.2°` / `0.7°`**（俯仰 `-0.2° ~ +0.2°`），最高温全程 **`44.0°C`**。

---

## 9. 路线 B1：外部触发 + 三维目标自适应高空拦截（`stage4_triggered_intercept`）

在 2026-11-30 真机验收底座（`dded4f01`）之上，已升级上线 **路线 B1**，无需重训模型，全程纯 NumPy 100 Hz 运行（实测单步 p99 `< 0.4 ms`），为后续接入固定球靶、发球机、视觉/动捕球流做好统一接口。

### 9.1 新增核心模块与遥测升级
- **`sim2real_test/intercept_planner.py`**：
  - `full_racket_forward_numpy()`：纯 NumPy 精确正向运动学（与 `FullRacketGeometryV4` 误差 `< 1e-4 m`，零 SciPy/PyTorch/URDF 依赖）；
  - `solve_safe_overhead_strike()`：有界碰撞安全 IK（求解 `J1/J2/J3/J5`，锁死 `J4=J6=0`），采用 **PhysX 实测验证的“居中对称起备 (`J1_ready=0°, J2_ready=52°`) + 腾空同步偏航挥拍 (`J1_smash ∈ [-38°, +38°]`)”**，彻底消除带偏航起跳时的侧翻横滚（腾空横滚从 `29°` 降至 `0.1°`），并保持 PiPER 峰值力矩严格低于真机包络（`0.89x < 1.0x`）；
  - `ShuttlecockTrajectoryPredictor`：RK4 二次空气阻力羽毛球轨迹预测（支持真球 `v_term=6.8 m/s` 及纯位置差分估速）+ 轻量 EMA 抗噪滤波；
  - `InterceptTriggerScheduler` + `InterceptUdpReceiver`：支持高度自适应提前量倒计时（默认基准 `lead_time_s=0.55 s`，高球自动提前至 `~0.42 s`、低球延后至 `~0.63 s`）与非阻塞 UDP JSON 监听（默认 `0.0.0.0:15555`）。
- **`sim2real_test/real_robot_test_runner.py`**：
  - 新增 `--mode intercept` 与 `--stage stage4_triggered_intercept`（也支持 `--stage stage1_arm_only` 原地站立测试外部触发挥拍）；
  - **四路外部触发**：键盘 `t`/`T`、Go2 遥控器 `R1` 或 `L1+A`、UDP JSON（`trigger` / `pre_aim` / `ball_state` / `cancel` / `estop`，兼容 `cmd` 或 `type` 字段）、可选定时触发 `--auto-trigger-s`；
  - **v2 遥测升级**：`live` 与 `intercept` 模式均自动记录 Go2 12 路 `tau_est`（关节估算力矩）与 4 路 `foot_force`（足端接触力传感器，精确标定真机腾空/落地时刻）。
- **`sim2real_test/send_intercept_trigger.py`** & **`sim2real_test/run_stage4_intercept.sh`**：UDP 触发/模拟气动来球发送工具与一键真机运行脚本。

### 9.2 工作站 PhysX 仿真验收结果（500 Hz + 2000 Hz，共 36 路）
使用真机校准 PD 参数（`Kp=35, Kd=1.0`）在 `quadsmash_full_racket_v4_r3.usd` 上测试 6 类三维目标（中 `(0.32,0,1.24)`、左 `(0.30,+0.16,1.24)`、右 `(0.30,-0.16,1.24)`、高 `(0.26,0,1.38)`、低 `(0.38,0,1.08)`、高斜 `(0.26,+0.14,1.32)`）× `nominal` 与 `real_combined_sim2real` 全域压测：
- **零摔倒率**：**36/36 (100.0%)**（500 Hz 24/24 + 2000 Hz 12/12）；
- **硬件安全包络零报警**：**36/36 (100.0%)**（PiPER 最大力矩比 `0.88x–0.89x < 1.0x`）；
- **姿态稳定度**：全工况最差着陆后倾角仅 **`3.2°–3.8°`**，终态恢复倾角均值 **`0.6°`**；
- **三维目标与动态来球精度**：`high_138cm` 3D 空间误差低至 `0.3–1.1 cm`，`real_combined_sim2real` 下动态气动来球 4D 拍心距 `4.5–13.7 cm`（覆盖 11.65 cm 球拍网面半轴 + 3.2 cm 球头半径）。

### 9.3 笔记本真机上机推荐顺序（路线 B1，务必全程挂松弛保护绳）
1. **离线 Dry-Run 自检**（零动作）：
   ```bash
   cd ~/quadsmash_real_test
   PYTHONPATH=. .venv/bin/python sim2real_test/real_robot_test_runner.py \
     --mode dry-run --stage stage4_triggered_intercept --intercept-target 0.30,0.16,1.24
   ```
2. **原地站立外部触发验证（先不起跳！验证按键/遥控/UDP 触发与 J1 左右挥拍净空）**：
   ```bash
   ./sim2real_test/run_stage4_intercept.sh --stage stage1_arm_only --max-shots 2
   ```
   - 站稳进入 `ARMED_WAIT` 后，按键盘 `t` 或 Go2 遥控 `R1`（或另一终端发 UDP）触发挥拍；按 `ENTER`（或 `L2+A`）温和缓趴。
3. **完整起跳 + 外部触发 + 三维目标自适应拦截（Stage 4）**：
   ```bash
   # 手动/遥控/UDP 触发（默认单发，可加 --max-shots 2 连续两发）
   ./sim2real_test/run_stage4_intercept.sh --intercept-target 0.32,0.0,1.24
   ```
4. **另一终端测试 UDP JSON 触发或模拟气动羽毛球流**（可直接对接后续发球机/相机节点）：
   ```bash
   # 立即触发左上方目标 (y=+0.16m)
   .venv/bin/python sim2real_test/send_intercept_trigger.py --mode trigger --target 0.30,0.16,1.24

   # 倒计时 1.20s 同步发球机到达目标
   .venv/bin/python sim2real_test/send_intercept_trigger.py --mode trigger --lead-s 1.20 --target 0.30,-0.16,1.24

   # 发送模拟气动羽毛球 50 Hz 轨迹流（验证 RK4 预测与自动倒计时起跳）
   .venv/bin/python sim2real_test/send_intercept_trigger.py --mode sim-ball --target 0.30,0.14,1.26 --flight-s 1.0

   # 远程软件急停
   .venv/bin/python sim2real_test/send_intercept_trigger.py --mode estop
   ```

### 9.4 2026-11-30 路线 B1 真机实测全量验收结果（8/8 零摔倒，v2 遥测已落盘）
2026-11-30 21:50–21:59 在真实 Go2 + PiPER 平台上完成路线 B1 全链路 4 轮实测（共 8 发：2 发原地触发 + 6 发跨全部 6 类三维目标起跳拦击），**8/8 (100%) 零摔倒、零急停、零温升**，所有 v2 遥测（含 Go2 12 路 `tau_est` 与 4 路 `foot_force`）已保存在 `sim2real_test/live_logs/`：
- **原地外部触发 2 连发**（`20261130_215053_stage1_arm_only_intercept`）：`completed_clean`，挥拍最大倾角 `4.0°`，稳态倾角 `3.2°`，最高温 `42°C`，IK 误差 `0.2 mm`。
- **Stage 4 正上方甜点单发** `(0.32, 0.0, 1.24)`（`20261130_215227_stage4_triggered_intercept_intercept`）：`completed_clean`，`foot_force` 实测真实四足滞空 **`0.30 s`**（触发→最高点实测 `+0.56 s` 与 `lead_time=0.55 s` 偏差仅 `10 ms`），腾空最大倾角 **`9.2°`**（横滚 `< 0.9°`），着陆最大倾角 **`4.9°`**，稳态恢复倾角 **`0.2°`**，最高温 `42°C`。
- **Stage 4 UDP 左偏航 + 50 Hz 气动球流 RK4 自动倒计时右偏航 2 连发**（`20261130_215555_stage4_triggered_intercept_intercept`）：`completed_clean`，全场 `45.3 s` 最高温 `41°C`：
  - 第 1 发（UDP 左上方 `(0.30, +0.16, 1.24)`，`J1=+33.0°`）：腾空最大倾角 `14.0°`、横滚仅 `1.7°`，稳态恢复 **`0.3°`**；
  - 第 2 发（50 Hz `sim-ball` → RK4 预测 `(0.307, -0.140, 1.255)`，倒计时 `dt=0.54s` 自动起跳，`J1=-28.7°`）：腾空最大倾角 `17.7°`、横滚仅 `2.5°`，稳态恢复 **`0.7°`**。
- **Stage 4 极限高/低/高斜 3 连发**（`20261130_215908_stage4_triggered_intercept_intercept`）：`completed_clean`，全场 `47.9 s` 最高温 **`40°C`**：
  - 第 1 发（极限高球 `(0.26, 0.0, 1.38)`）：真实滞空 `0.30 s`，腾空最大倾角 **`11.2°`**（横滚 `< 0.4°`），稳态 **`0.4°`**；
  - 第 2 发（极限低球 `(0.38, 0.0, 1.08)`）：真实滞空 `0.32 s`，腾空最大倾角 `18.3°`，稳态 **`1.9°`**；
  - 第 3 发（高斜 50 Hz 气动球流 `(0.247, +0.141, 1.273)`，`J1=+32.7°`）：真实滞空 `0.33 s`，腾空最大倾角 `18.3°`（横滚 `< 3.4°`），稳态 **`2.5°`**。

---

## 10. 高跳实测方案 A & 方案 B（`stage5a/5b` + `stage6a/6b`，零训练纯 NumPy）

在路线 B1 8/8 零摔倒真机验收（`e138a228`）后，通过对 v2 实测 `tau_est` 遥测分析确认 **真机 Go2 小腿通过连杆机构实际输出力矩可达 `45.4 Nm`**（而非 USD 保守默认值 `23.5 Nm`）。据此同时构建并验证了两套真机高跳测试方案，均 **零训练、纯 NumPy 100 Hz 运行（p99 `< 1 ms`）、全链路支持 `live` 与 `intercept` 模式**：

### 10.1 两套方案架构与核心亮点
- **方案 A：两级高跳阶梯（`stage5a_high_jump` / `stage5b_max_jump`，基于真机已验证 `SafeMotionFlowController`）**
  - 加深下蹲与蹬伸行程（`90%` / `93%`），起跳推离阶段动态提升 `Kp`（`35 -> 37.5 / 38.5`）并在离地后平滑回落至 `35.0` 保证柔和着陆；
  - 加入 `65–72 ms` 下蹲→蹬伸柔化斜坡消除 `J2` 瞬态惯性力矩尖峰，加大空中收腿幅度（`tuck_calf_scale = 1.40 / 1.55`），搭配居中平衡 `J2_ready = 54°` 的 0g 空中挥拍；
  - 修复了多发连跳中第 2/3 发高度衰减问题：在 `run_intercept_hardware` 连发间隙新增 `0.50 s` `REARM_CENTER` 平滑回中，保证每一发从与第 1 发完全一致的中立站姿起跳。
- **方案 B：冠军 RL 混合高跳（`stage6a_rl_v33d_safe` / `stage6b_rl_v33d_max`，`sim2real_test/rl_hybrid_controller.py`）**
  - 从冻结冠军强化学习策略 **`V33d BacklineGuard`**（`final_joint_complete5_optimal.pt` + `G07 base`，附完整 SHA256 溯源）提取 100 Hz 深蹲→爆发起跳→深度收腿轨迹并保存为纯 NumPy 文件 `sim2real_test/weights/v33d_rl_jump_profile.npz`（22.5 KB，零 PyTorch 依赖）；
  - 对 12 路腿部关节做严格左右对称化、硬限位内缩 `>= 0.06 rad`、地面下蹲防触底保护与因果板载 IMU 俯仰/横滚稳定；
  - 空中最高点后平滑移交至真机已验证零摔倒着陆缓冲与直立恢复控制器（含因果 IMU 前倾防屈膝反射），搭配 0g 高位挥拍，PiPER 峰值力矩低至 **`0.60x–0.81x`**！

### 10.2 工作站双频 PhysX Sim-to-Real 压测结果（500 Hz 32 车道 + 2000 Hz 16 车道）
在 `quadsmash_full_racket_v4_r3.usd` 上覆盖全部 4 级 Sim-to-Real 压测工况（`nominal`、`real_sensors_latency`、`real_dynamics_mismatch`、`real_combined_sim2real`）× 双小腿力矩模型（保守 `23.5 Nm` 与真机实测 `45.4 Nm`）：
- **2000 Hz 高精度交叉复核（16/16）**：**16/16 (100.0%) 零摔倒、16/16 (100.0%) 严格零机身触地、16/16 (100.0%) 硬件洁净**，最差着陆倾角仅 **`3.3°`**，终态均值 **`0.6°`**，PiPER 最大力矩比 `0.98x`（`45.4 Nm` 下仅 `0.72x–0.81x`）。
- **500 Hz 全量压测（32/32）**：**32/32 (100.0%) 硬件洁净（PiPER ≤ `0.98x`）+ 32/32 (100.0%) 直立恢复（最差着陆倾角 `2.9°`，终态均值 `0.6°`）**；真机 `45.4 Nm` 全部 **16/16 (100%)** 且方案 B 全量 **16/16 (100%)** 严格零机身触地。

| 阶段 | 方案 | 真机 45.4 Nm 机身最高 z | 四脚齐离地高度 | 腾空时长 | 拍心最高 z（拍顶估算） | 最差着陆倾角 | PiPER 峰值力矩比 |
|---|---|---:|---:|---:|---:|---:|---:|
| `stage3/4`（基准） | 现役实测基线 | `~0.49 m` | `~20 cm` | `0.30 s` | `~1.48 m` (`~1.60 m`) | `4.9°` | `0.88x` |
| **`stage5a_high_jump`** | 方案 A Rung 1 | `0.58–0.63 m` | **`29–34 cm`** | `0.44–0.49 s` | `1.62–1.68 m` (`~1.76 m`) | `2.1°–3.3°` | **`0.81x`** |
| **`stage5b_max_jump`** | 方案 A Rung 2 | `0.59–0.65 m` | **`31–37 cm`** | `0.45–0.50 s` | `1.63–1.69 m` (`~1.78 m`) | `2.0°–3.3°` | **`0.81x`** |
| **`stage6a_rl_v33d_safe`** | 方案 B Rung 1 (72%) | `0.59–0.63 m` | **`36–40 cm`** | `0.45–0.50 s` | `1.60–1.64 m` (`~1.74 m`) | **`1.9°–2.2°`** | **`0.72x–0.81x`** |
| **`stage6b_rl_v33d_max`** | 方案 B Rung 2 (80%) | **`0.63–0.66 m`** | **`43–46 cm`** | **`0.50–0.53 s`** | **`1.64–1.66 m` (`~1.78 m`)** | **`2.3°–2.4°`** | **`0.75x–0.79x`** |

### 10.3 笔记本真机渐进测试命令（务必全程挂上方保护绳 + 铺防滑垫 + 电机温度 `< 55°C`）
建议按 **方案 A（5A → 5B）→ 方案 B（6A → 6B）** 循序渐进测试，每次测试后先查遥测 `live_logs/` 中的 `foot_force` 滞空时长与最大倾角，确认稳定再升档：
```bash
cd ~/quadsmash_real_test

# 0. 离线纯 NumPy 零动作自检（先验证 4 个阶段全部 PASS）
for st in stage5a_high_jump stage5b_max_jump stage6a_rl_v33d_safe stage6b_rl_v33d_max; do
  PYTHONPATH=. .venv/bin/python sim2real_test/real_robot_test_runner.py --mode dry-run --stage "$st"
done

# 1. 方案 A - Rung 1（推荐高跳第一跳：四脚离地 ~29-34 cm）
./run_stage5_high_jump.sh

# 2. 方案 A - Rung 2（5A 稳健后升级：四脚离地 ~31-37 cm）
./run_stage5_high_jump.sh --stage stage5b_max_jump

# 3. 方案 B - Rung 1（冠军 V33d RL 72% 幅度：四脚离地 ~36-40 cm，着陆极稳）
./run_stage6_rl_v33d.sh

# 4. 方案 B - Rung 2（6A 稳健后冲击极限：四脚离地 ~43-46 cm，拍顶 ~1.78 m！）
./run_stage6_rl_v33d.sh --stage stage6b_rl_v33d_max

# 可选：将高跳方案与外部触发 / UDP / 遥控器 R1 结合（--mode intercept）
./run_stage6_rl_v33d.sh --mode intercept --stage stage6a_rl_v33d_safe --max-shots 2
```
- **急停保持完全一致**：Go2 遥控 `L2+B / L1+L2 / Start`、键盘 `SPACE / ESC / Ctrl+C`、`./emergency_stop.sh` 随时一键生效；完成后按 `ENTER` 或遥控 `L2+A` 温和缓趴。

---

## 11. 测试工程 2：解除人工限制 · 20.71 kg 满载实机物理极限高跳（`stage7a` / `stage7b`）

在测试工程 1（`stage5a/5b` 与 `stage6a/6b`）全部验证通过的基础上，**测试工程 2** 正式放开测试工程 1 的人为保守限幅（`rl_leg_scale=0.72/0.80`、`Kp=28`、`tau_ff=0`），在 **严格遵守 Unitree Go2 EDU 与 AgileX PiPER 真机物理极限（零作弊）** 的前提下，通过纯 NumPy 100 Hz 控制器逼近 20.71 kg 满载实机极限，做到 **“仿真跳得高、真机也扛得住”**。

### 11.1 核心物理机制升级（零训练，纯板载传感 100 Hz）
- **100% 释放冻结冠军 `V33d BacklineGuard` 全行程**（`rl_leg_scale=1.00`，`Kp=50/56, Kd=0.45/0.40`），深蹲限位安全内缩至 `joint_limit_margin_rad=0.10 rad`（实测全关节最小硬限位余量 **`≥ +0.020 rad`**，彻底杜绝机械硬限位撞击）。
- **前腿领先、编码器门控、双向 IMU 配平的 Go2 前馈力矩（`LowCmd.tau`）**：
  - 针对机背前部挂载 `+4.62 kg` PiPER+球拍导致的重心前移，起跳蹬伸窗口前腿领先后腿 `25–35 ms` 施加辅助前馈力矩（`stage7a`: 前/后小腿 `+22/+15 Nm`、前/后大腿 `-12/-3 Nm`；`stage7b`: `+30/+20 Nm`、`-15/-2 Nm`），已同步打通至 `real_robot_test_runner.py` 的 `_make_go2_lowcmd(..., tau_ff_12=pkt.go2_tau_ff_nm)` 并严格按 Go2 SDK2 电机序 (`FR/FL/RR/RL`) 映射；
  - 实时读取板载关节编码器，在膝/髋伸展接近机械限位前（`q_calf > -1.24 rad`、`q_thigh < 0.22 rad`）平滑将前馈力矩门控归零；同时根据板载 IMU 俯仰角/角速度实现 **双向配平**（低头减后腿、抬头减前腿）。
- **零反弹跑酷缓冲着陆 + 双向防屈膝保护**：
  - 空中最高点后平滑切换至高阻尼低反弹接管姿态（`Kp=38, Kd=1.6, catch_damp=0.075, catch_rec_posture=-0.26..-0.27`），并配备低头前小腿防屈膝 + 抬头后腿向后撑地双向反射保护，最高点后 `t=1.68 s` 启动 1.15 s 极缓回抽保护拍头。

### 11.2 80 车道三物理模型全量 Sim-to-Real 压测结果（80/80 = 100.0%）
在精确 **`20.7100 kg`**（28 刚体实测）`quadsmash_full_racket_v4_r3.usd` 上，强制施加真机 Go2 EDU (`23.7/23.7/45.4 Nm @ 30/30/15.7 rad/s`) + 真机 PiPER (`[30,32,25,12,12,8] Nm @ [3.14..3.92] rad/s`) 双重物理上限，且对 `q_cmd` 与 `tau_ff` 施加完全相同的 DDS 通信延迟：

| 验证模型（`sim2real_test/run_unleashed_suite.py`） | 阶段 | 零摔倒 | 零机身触地 | 硬件洁净 | 机身最高 z (均/峰) | 四脚齐离地 (均/峰) | 腾空时长 | 拍心最高 z (拍顶估) | 最差着陆倾角 | PiPER 最大力矩比 | 最小限位余量 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **500 Hz 全 4 工况 × 4 试次 (32 车道)** | `stage7a_unleashed_safe` | **16/16** | **16/16** | **16/16** | `0.678 / 0.740 m` | **`51.6 / 58.4 cm`** | `0.55 s` | `1.66 m` (`1.78 m`) | **`1.6°`** | `0.93x` | `+0.024 rad` |
| **500 Hz 全 4 工况 × 4 试次 (32 车道)** | `stage7b_limit_max` | **16/16** | **16/16** | **16/16** | **`0.730 / 0.756 m`** | **`56.2 / 58.0 cm`** | `0.57 s` | **`1.70 m` (`1.82 m`)** | **`1.9°`** | `0.94x` | `+0.021 rad` |
| **2000 Hz 高精度硬地面复核 (16 车道)** | `stage7a_unleashed_safe` | **8/8** | **8/8** | **8/8** | `0.714 / 0.734 m` | **`52.6 / 55.0 cm`** | `0.53 s` | `1.73 m` (`1.85 m`) | **`2.9°`** | `0.91x` | `+0.035 rad` |
| **2000 Hz 高精度硬地面复核 (16 车道)** | `stage7b_limit_max` | **8/8** | **8/8** | **8/8** | **`0.762 / 0.773 m`** | **`57.5 / 59.2 cm`** | `0.56 s` | **`1.78 m` (`1.90 m`)** | **`5.2°`** | `0.87x` | `+0.026 rad` |
| **500 Hz 四象限反电动势降额 (32 车道)** | `stage7a_unleashed_safe` | **16/16** | **16/16** | **16/16** | `0.628 / 0.709 m` | **`46.1 / 54.2 cm`** | `0.51 s` | `1.62 m` (`1.74 m`) | **`2.0°`** | `0.90x` | `+0.024 rad` |
| **500 Hz 四象限反电动势降额 (32 车道)** | `stage7b_limit_max` | **16/16** | **16/16** | **16/16** | **`0.680 / 0.729 m`** | **`50.8 / 54.8 cm`** | `0.54 s` | **`1.66 m` (`1.78 m`)** | **`3.4°`** | `0.97x` | `+0.022 rad` |

> **20.71 kg 满载物理极限结论**：在真机电池反电动势压降存在时，实机可预期稳定复现的四脚齐离地高度约为 **`46–55 cm`**（无压降理想供电极限约 **`56–59 cm`**，机身质心高度 **`0.73–0.77 m`**，拍顶摸高 **`1.78–1.90 m`**）；超过 `0.78 m` 机身高度后着陆制动冲击会逼近 Go2 45.4 Nm 膝部物理上限与机械限位，因此 **`stage7b_limit_max` 即为 20.71 kg 满载 Go2 EDU + PiPER 兼顾零摔倒与器件耐久的真实物理天花板**。

### 11.3 Isaac Sim 6.0.1 有头 RTX 实录视频（工作站本地）
- 综合精选视频（含 1.0x 全景 + 0.33x 慢动作近景特写 + 综合压测对比）：`sim2real_runs/20261201_test_eng2_unleashed/video/quadsmash_sim2real_showcase.mp4`
- 关键帧截图目录：`sim2real_runs/20261201_test_eng2_unleashed/video/keyframes/`

### 11.4 笔记本真机渐进测试命令（重型高空保护绳必备！务必先通过 Stage 6A/6B）
```bash
cd ~/quadsmash_real_test

# 0. 先做离线零动作纯 NumPy dry-run 校验（确认 p99 < 1 ms、零报警）
for st in stage7a_unleashed_safe stage7b_limit_max; do
  PYTHONPATH=. .venv/bin/python sim2real_test/real_robot_test_runner.py --mode dry-run --stage "$st"
done

# 1. 测试工程 2 - Rung 1（首跳推荐：20.71 kg 解除限制安全高跳，实机预期离地 ~46-54 cm）
#    前提：电量 >= 70%、电机温度 < 50°C、高摩擦橡胶垫 >= 2.5m x 2.5m、已挂上方保护绳！
./run_stage7_unleashed.sh

# 2. 测试工程 2 - Rung 2（7A 遥测确认倾角与温升平稳后再冲物理极限：离地 ~51-58 cm）
./run_stage7_unleashed.sh --stage stage7b_limit_max
```
- **急停保持完全一致**：Go2 遥控 `L2+B / L1+L2 / Start`、键盘 `SPACE / ESC / Ctrl+C`、`./emergency_stop.sh` 随时一键生效（纯阻尼停机时自动强制 `tau_ff = 0`）；完成后按 `ENTER` 或遥控 `L2+A` 温和缓趴。

---

## 12. 测试工程 3：现有仓库小范围移动 · 20.71 kg 满载纯机载传感 Sim-to-Real（`stage8a` / `stage8b`）

**测试工程 3** 面向现有仓库的小范围场地移动能力（`Go2WalkTransfer` + 冻结 `go2_flat_baryn20251217/policy.pt`），在 **零训练**、**零动捕 / 零真值速度**、**纯 NumPy 无 PyTorch（100 Hz `p99 = 0.22 ms`）** 的真机约束下，完成 20.71 kg 满载 Go2 EDU + PiPER + 球拍在 `2.0 m × 2.0 m` 安全垫内的闭环小范围移动验证与有头 Isaac Sim 6.0.1 RTX 视频录制。

### 12.1 核心工程实现（零训练，纯板载 IMU + 12 路编码器）
- **冻结权重纯 NumPy 导出与校验**：将仓库既有冻结 50 Hz Go2 平地行走策略（`assets/vendor/go2_flat_baryn20251217/policy.pt`，SHA256 `b051375e83bd19d2...`）无损导出为 `sim2real_test/weights/go2_walk_baryn_mlp.npz`（与 TorchScript 最大绝对误差 `< 1.5e-6`，含 `G07/walk_close_high01` 与 `search_walk_netlocal02` 哈希溯源，`training_performed = False`）。
- **零动捕机载腿部运动学测速与里程计（`RobustOnboardLegOdometry`）**：
  - 针对 `baryn` 策略 48D 输入中 `[0:3]` 需要机体系线速度、而真机无动捕的现实差距，实现了与 `20.71 kg` USD 资产精确匹配（`0.00 mm` FK 误差、`4.46e-11` 解析雅可比误差）的四足解析运动学 + **成对速度共识 + Cauchy 离群抑制**滤波器，自动剔除摆动腿与轻擦地腿的异常速度尖峰；
  - 在 Sim-to-Real 仿真中于进入控制器前**显式清零 `obs[:, 0:3]`** 验证零特权信息泄漏，实测全程机载测速均值误差仅 **`0.026–0.030 m/s`**（`~2.9 cm/s`）。
- **100% 左右对称满载适配 + 质心居中 PiPER 携拍姿态 + 速度门控稳态驻停**：
  - 通过 2000 Hz 硬地面复核精准标定出 500 Hz 与 2000 Hz 双重稳定的行走增益 **`Kp = 27.8, Kd = 0.72`**（`thigh_offset = +0.042 rad`, `roll_fb = -0.30`, `pitch_fb = +0.16`, `action_gain = 0.90`），弧线偏航保持微前进速度维持膝部净空；
  - 机械臂居中折叠收拍至 **`(0°, 70°, -142°, 0°, -54°, 0°)`**，行走全程 PiPER 峰值力矩比仅 **`0.21x–0.25x`**（4 倍以上余量），并在目标到位、速度衰减至 `< 0.065 m/s` 后经 0.45 s 平滑过渡至 `Kp=35, Kd=1.0` 四足稳态驻停。

### 12.2 48 车道（500 Hz + 2000 Hz）全量 Sim-to-Real 压测结果
在精确 **`20.7100 kg`** `quadsmash_full_racket_v4_r3.usd` 上，强制施加真机 Go2 EDU + PiPER 物理上限与 4 级 Sim-to-Real 现实差距压测：

| 验证模型（`sim2real_test/run_small_walk_suite.py`） | 阶段 | 零摔倒 | 零机身触地 | 2m 安全垫内 | 硬件洁净 | 目标终点 | 实测终点均值 (X, Y) | 终点误差 | 偏航峰值 | 最差倾角 | 终态速度 | 测速误差 | 腿峰值 Nm | PiPER 力矩比 |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **500 Hz 全 4 工况 × 4 试次 (32 车道)** | `stage8a_walk_approach_safe` | **16/16** | **16/16** | **16/16** | **16/16** | `(+0.85, 0.00) m` | `(+0.82, +0.02) m` | `4.1 cm` | `3.9°` | **`6.5°`** | `0.009 m/s` | `0.030 m/s` | `22.4` | **`0.24x`** |
| **500 Hz 全 4 工况 × 4 试次 (32 车道)** | `stage8b_walk_omni_maneuver` | **16/16** | `15/16` | **16/16** | **16/16** | `(+0.84, +0.34) m` | `(+0.91, +0.36) m` | `8.1 cm` | `17.3°` | **`7.9°`** | `0.037 m/s` | `0.028 m/s` | `23.9` | **`0.25x`** |
| **2000 Hz 高精度硬地面复核 (16 车道)** | `stage8a_walk_approach_safe` | **8/8** | **8/8** | **8/8** | **8/8** | `(+0.85, 0.00) m` | `(+0.83, +0.05) m` | `5.6 cm` | `3.8°` | **`5.6°`** | `0.005 m/s` | `0.026 m/s` | `21.3` | **`0.23x`** |
| **2000 Hz 高精度硬地面复核 (16 车道)** | `stage8b_walk_omni_maneuver` | **8/8** | **8/8** | **8/8** | **8/8** | `(+0.84, +0.34) m` | `(+0.90, +0.36) m` | `6.3 cm` | `17.8°` | **`7.3°`** | `0.030 m/s` | `0.025 m/s` | `22.5` | **`0.23x`** |

- **汇总结论**：跨 500 Hz 与 2000 Hz 全部 **48 车道**：**零摔倒 `48/48 (100.0%)`**、**2.0 m × 2.0 m 安全垫内 `48/48 (100.0%)`**、**硬件包络洁净 `48/48 (100.0%)`**、**2000 Hz 硬地面严格零触地 `16/16 (100.0%)`**（500 Hz `31/32`），全关节最小限位余量 **`+0.249..+0.266 rad`**。

### 12.3 Isaac Sim 6.0.1 有头 RTX 实录视频（工作站本地）
- 综合精选视频（1313 帧 / 43.8 s @ 30 fps，含 `Stage 8B` 全景 + `1.0x` 近景跟拍 + 综合压测对比 + `Stage 8A` 标称与综合压测，带地面航点标盘与实时发光足迹轨迹）：`sim2real_runs/20261201_test_eng3_small_walk/video/quadsmash_sim2real_showcase.mp4`
- 关键帧截图目录：`sim2real_runs/20261201_test_eng3_small_walk/video/keyframes/`

### 12.4 笔记本真机渐进测试命令（先 8A 直线前进逼近，再 8B 全向机动！）
> **场地要求**：平整防滑垫（`≥ 2.5 m × 2.5 m`），机器人前方预留 `≥ 1.2 m`、左侧预留 `≥ 0.8 m` 净空；全程保持松弛上方保护绳且电源/网线有足够移动余量；电量 `≥ 60%`、电机温度 `< 50°C`。
```bash
cd ~/quadsmash_real_test

# 0. 离线零动作纯 NumPy dry-run 自检（确认 p99 < 1 ms、零报警）
for st in stage8a_walk_approach_safe stage8b_walk_omni_maneuver; do
  OPENBLAS_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python sim2real_test/real_robot_test_runner.py \
    --mode dry-run --stage "$st" --duration-s 6.5
done

# 1. 测试工程 3 - Rung 1（首测推荐：+0.85 m 直线小范围前进逼近与稳态驻停，6.5 s）
./run_stage8_small_walk.sh

#    可选：若先仅测 Go2 行走、不接入 PiPER，可加 --no-piper
#    ./run_stage8_small_walk.sh --no-piper

# 2. 测试工程 3 - Rung 2（8A 稳健后升级：前进 + 左侧横移 + 弧线偏航 + 回正驻停，10.2 s）
./run_stage8_small_walk.sh --stage stage8b_walk_omni_maneuver
```
- **急停与安全守护完全一致**：全程 `enable_jump=False`，`RealRobotSafetyGuard` 100% 启用 `< 35°` 严苛倾角保护；Go2 遥控 `L2+B / L1+L2 / Start`、键盘 `SPACE / ESC / Ctrl+C`、`./emergency_stop.sh` 随时一键阻尼停机并锁臂；结束后按 `ENTER` 或遥控 `L2+A` 温和缓趴。

### 12.5 2026-12-01 真机实测诊断与方案 A 升级（对称对角小跑 CPG + 解析 IK）
- **真机实测发现（3 次 `stage8a` 遥测均已归档至 `sim2real_test/live_logs/`）**：
  - `20261201_193852`：起走平稳走通前 `12.6 cm`，因静态站立 `45°` 跟踪误差保护在摆动步幅 `46.4°` 处误触发（已增加行走期 `max_tracking_err_deg_override=75°`，站立期仍严格 `45°`）。
  - `20261201_194215` & `20261201_195533`：排除了 IMU/编码器/关节映射问题（`dg/dt` 与 `-gyro×g` 相关系数 `+0.99`，离线重放误差 `< 0.5°`）；确认真机根因为冻结的 15 kg 裸机无时钟 MLP（`go2_flat_baryn20251217/policy.pt`）在 20.71 kg 真机高重心与地面摩擦下卡在左前单步相位、后腿 `RL/RR` 拖后至 `-47 cm` 后向右倾倒（安全保护 `35.5°–35.7° > 35°` 及时急停，电机峰值仅 `35°C`）。
- **方案 A 升级（默认 `gait_mode="cpg_ik"`，仍可通过 `--walk-gait-mode mlp` 切回原始 MLP）**：
  - 新增精确解析逆运动学 `go2_leg_ik_exact`（FK/IK 往返误差 `< 1e-11 rad`）与 100% 左右对称 `2.0 Hz` 对角小跑 CPG（`duty=0.56`，前腿 `5.5 cm` / 后腿 `6.5 cm` 强制抬脚离地，摆动-支撑 C0 连续无速度跳变，`Kp=45 / 54.9`，`Kd=1.25 / 1.50`），复用纯机载 `RobustOnboardLegOdometry` 闭环定位与 IMU 横滚/俯仰稳姿。
  - 新增 Rung 0 安全预检阶段 **`stage8_trot_inplace`**（3.8 s 原地对称踏步，优先验证四足与后腿干脆离地不拖沓）：
    ```bash
    ./run_stage8_small_walk.sh --stage stage8_trot_inplace
    ./run_stage8_small_walk.sh
    ./run_stage8_small_walk.sh --stage stage8b_walk_omni_maneuver
    ```
  - 离线验证：纯 NumPy `pytest` **`54 passed, 3 skipped`**，全 13 阶段 `./run_dry_run_all.sh` 全部 PASS（`p99 ≤ 1.30 ms`，最大腿关节指令速度 `≤ 5.62 rad/s`）。
- **2026-12-01 最终实机验收成绩（20.71 kg 满载 · 零动捕 · 零摔倒）**：
  - **`stage8_trot_inplace`**（`20261201_202121`）：`completed_clean`，全程四足及后腿干脆交替离地，最高温度 `35°C`。
  - **`stage8a_walk_approach_safe`**（`20261201_204516`，commit `b0089b2`）：终点机载里程计 **`(+0.758, -0.007) m`**（横偏仅 `-0.7 cm`）、偏航 **`+1.6°`**、终态速度 **`0.001 m/s`**、行进横滚 **`[-2.2°, +1.0°]`** / 俯仰 **`[-2.8°, +4.2°]`**、峰值力矩 `29.54 Nm`、温度 `39°C → 39°C`（**全项达标 PASS**）。
  - **`stage8b_walk_omni_maneuver`**（`20261201_204623`，commit `b0089b2`）：终点机载里程计 **`(+0.765, +0.331) m`**（目标 `(+0.84, +0.34) m`，Y 误差仅 `0.9 cm`）、偏航左转至 **`+29.6°`** 后回正至 **`+3.8°`**、终态速度 **`0.009 m/s`**、行进横滚 **`[-4.3°, +2.1°]`** / 俯仰 **`[-2.9°, +4.6°]`**、峰值力矩 `29.54 Nm`、温度 `39°C → 40°C`（**全项达标 PASS**）。

### 12.6 2026-12-01 专场 B（20.71 kg 满载高跳阶梯 Stage 5A → 7A）实机验收结果
- **Stage 5A**（`20261201_205623`，`front_bias=-0.28, push_calf_bias_scale=1.15, leg_push_kp=40`）：四足滞空 **`0.38 s`**、机身最高 **`56.0 cm`**、四脚齐离地 **`24.7 cm`**、俯仰 `[-3.6°, +15.1°]`、稳态 `pitch +0.55°`、温度 `39°C`（**PASS**）。
- **Stage 5B**（`20261201_210237`，`93%` 深蹲, `leg_push_kp=42`）：四足滞空 **`0.39 s`**、机身最高 **`57.0 cm`**、四脚齐离地 **`25.7 cm`**、俯仰 `[-4.8°, +16.2°]`、稳态 `pitch +0.89°`、温度 `38°C`（**PASS**）。
- **Stage 6A**（`20261201_210853`，72% V33d RL + 平滑 `anti_buckle` 淡出 + 空中最高点挥拍 + 前小腿领先偏置）：`completed_clean`，四足滞空 **`0.41 s`**、机身最高 **`58.2 cm`**、四脚齐离地 **`37.0 cm`**（仿真 `36.2 cm`）、最大倾角仅 **`12.07°`**、温度 `38°C`（**PASS**）。
- **Stage 6B**（`20261201_211210`，80% V33d RL, `Kp=40`）：`completed_clean`，四足滞空 **`0.46 s`**、起跳初速 **`2.06 m/s`**、机身最高 **`63.4 cm`**（仿真 `63.8 cm`）、四脚齐离地 **`43.6 cm`**（与仿真均值 `43.6 cm` 毫米级吻合！）、最大倾角仅 **`13.88°`**、稳态 `pitch -0.45°`、温度 `38°C`（**PASS**）。
- **Stage 7A 实机电池 BMS 功率边界发现**（`20261201_211406` & `20261201_211848`，电量 `69%`）：
  - 对比 `Stage 6B`（12 电机总力矩峰值 `279.8 Nm` 持续 `40 ms` 安全通过）与 `Stage 7A`（叠加 `tau_ff` 使 `233–273 Nm` 持续 `60 ms`）：在 `69%` 电量下 `Stage 7A` 在 `t = 1.12–1.17 s` 稳定触发 **Go2 电池 BMS 瞬时 `I²t` 过流/欠压保护断电**（`rt/lowstate` 冻结 `0.107 s` + PiPER CAN 同步掉线）。
  - **真机硬性建议**：当前 `69%` 电量下 **`Stage 6B (43.6 cm)` 已是 Go2 EDU 电池 BMS 安全脉冲上限**；切勿在低电量重复冲击 `Stage 7A/7B`，若需继续冲击 `7A` 须将电池充至 **`95–100%`** 后再测。

---

## 13. 测试工程 4：移动 + 稳姿落脚门控 + 高跳扣杀（`stage9a` / `stage9b`，零训练纯机载传感）

在 2026-12-01 实机同时通过 **小范围移动（`Stage 8A/8B` 对称 CPG+IK）** 与 **防 BMS 过流高跳扣杀（`Stage 6A 37.0 cm` / `Stage 6B 43.6 cm`）** 之后，**测试工程 4** 将两套已实机验证模块无缝串联为完整羽毛球 **“跑位逼近 → 减速落脚 → 零剪切 IK 回中与抬臂预引拍 → 机载安全门控 → 爆发高跳与 0g 空中扣杀 → 零摔倒缓冲恢复”** 闭环（`sim2real_test/approach_jump_controller.py`，纯 NumPy、零 PyTorch、零动捕、零训练，`p99 = 0.31–0.70 ms`）。

### 13.1 核心安全衔接设计（直击真机“走切跳”四大痛点）
1. **复用实机验收通过的走/跳双引擎**：
   - 走位段直接复用 `SmallAreaWalkController`（`gait_mode="cpg_ik"`，实机 `8A` 横偏 `-0.7 cm`、`8B` Y 误差 `0.9 cm`）与纯机载 `RobustOnboardLegOdometry`（仿真中强制清零 `obs[:, 0:3]` 验证零特权速度泄漏）；
   - 起跳段直接复用 **零 `tau_ff`、防 BMS 过流** 的实机冠军 `Stage 6A`（`9A`）与 `Stage 6B`（`9B`），并依据今日实机 `-7.4° / -13.3°` 空中略后仰遥测将起跳前小腿偏置校准至 `0.08 / 0.12 rad`，同时开启双向着陆防屈膝保护（`enable_bidirectional_anti_buckle=True`），完全不修改既有 `Stage 0–8B` 参数。
2. **`DECEL_HALT (0.45 s)` + 零剪切解析 IK `PLANT_CENTER (0.50 s)`**：
   - 行走到达目标点（支持提前到达收敛）后先指数刹车并让 CPG 平滑完成半步落脚（`gait_amp → 0`）；
   - 再保持与 CPG 落脚点重合的零剪切足端印记（消除高摩擦胶垫上拖拽足端导致的后移和抬头），以解析 IK 垂直俯仰/横滚 PI+D 将机身调平至 `< 1°`，同步把腿刚度平滑从 `48/57.6 → 35/35`、把 PiPER 从携行位 `(0°, 70°, -142°, 0°, -54°, 0°)` 平滑抬至起跳预引拍位 `(0°, 52°, -138°, 0°, -48°, 0°)`（`< 0.65 rad/s`）。
3. **机载预起跳安全门控（绝不带歪硬跳！）**：
   - `PLANT_CENTER` 完成后连续 `0.12 s` 核验机载 `tilt ≤ 7.5°`、`||gyro|| ≤ 0.45 rad/s`、`||v_est|| ≤ 0.09 m/s`、`arm_err ≤ 0.05 rad`；通过后动态锁存 `t_jump_start_s` 并同步更新 `RealRobotSafetyGuard` 的腾空/动态窗口；若超时仍未稳（如行走时意外受碰），自动切入 **`JUMP_ABORTED_STAND`** 稳态驻停，拒绝起跳！
4. **严格 BMS 友好**：行走段峰值总力矩仅 `~110 Nm`（温升 `0–1°C`），起跳段与实机验证通过的 `Stage 6A/6B` 一致（`tau_ff = 0`），彻底规避 `Stage 7A` 在低电量下触发 BMS `I²t` 保护的问题。

### 13.2 48 车道（500 Hz + 2000 Hz）全量 PhysX Sim-to-Real 压测结果（48/48 = 100.0%）
在精确 **`20.7100 kg`** `quadsmash_full_racket_v4_r3.usd`（真实 Go2 EDU + PiPER 上限、每关节 12 维精确 `(Kp, Kd)`、`obs[:, 0:3] = 0`）上验证：

| 求解器（`sim2real_test/run_approach_jump_suite.py`） | 阶段 | 起跳门控 | 零摔倒 | 严格零触地 | 2m 安全垫 | 硬件洁净 | 起跳点 (X, Y, Yaw) | 机身峰高 | 四脚齐离地 | 滞空 | 拍心高 | 着陆最大倾角 | 终态倾角 | PiPER |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **500 Hz 全 4 工况 (16 车道)** | `stage9a_walk_jump_safe` | **16/16** | **16/16** | **16/16** | **16/16** | **16/16** | `(+0.56..0.58, ±0.01, 0..3°)` | `0.586–0.619 m` | **`31.0–35.2 cm`** | `0.38–0.46 s` | `1.52–1.54 m` | `1.1°–5.6°` | **`0.2°–1.0°`** | `0.65–0.79x` |
| **500 Hz 全 4 工况 (16 车道)** | `stage9b_omni_jump_smash` | **16/16** | **16/16** | **16/16** | **16/16** | **16/16** | `(+0.55..0.61, +0.22..0.25, +6..11°)` | `0.620–0.645 m` | **`36.2–39.7 cm`** | `0.44–0.52 s` | `1.52–1.54 m` | `4.3°–6.4°` | **`0.2°–0.6°`** | `0.71–0.82x` |
| **2000 Hz 硬地面 (8 车道)** | `stage9a_walk_jump_safe` | **8/8** | **8/8** | **8/8** | **8/8** | **8/8** | `(+0.57..0.60, ±0.01, 0..3°)` | `0.601–0.621 m` | **`32.5–35.1 cm`** | `0.40–0.45 s` | `1.54 m` | `3.2°–3.5°` | **`0.1°–0.6°`** | `0.69–0.71x` |
| **2000 Hz 硬地面 (8 车道)** | `stage9b_omni_jump_smash` | **8/8** | **8/8** | **8/8** | **8/8** | **8/8** | `(+0.60..0.63, +0.25, +10..12°)` | **`0.634–0.650 m`** | **`37.6–39.9 cm`** | `0.46–0.51 s` | `1.53–1.54 m` | `5.4°–5.7°` | **`0.5°`** | `0.76–0.77x` |

- **综合成绩**：500 Hz + 2000 Hz 共 **48 / 48 (100.0%)** 起跳门控通过、零摔倒、严格零机身/腿杆触地、2m 安全框内、硬件包络洁净（最小关节限位余量 **`+0.1084 rad`**，着陆最差倾角 `≤ 6.4°`，终态倾角均值 `0.5°`）。

### 13.3 笔记本真机渐进测试命令（先 9A 直线前进+高跳，再 9B 全向走位+高跳扣杀！）
> **场地与保护要求**：`≥ 2.5 m × 2.5 m` 高摩擦防滑胶垫，机器人起始点靠后侧放置，**前方预留 `≥ 1.2 m`、左侧预留 `≥ 0.8 m`**，上方保护绳需可随行覆盖机器人前移 `+0.7 m` 后的起跳落地区；电量 `≥ 70%`、电机温度 `< 50°C`、PiPER 上电且 `can0` 为 1 Mbps。
```bash
cd ~/quadsmash_real_test

# 0. 离线零动作自检（确认全 15 阶段 p99 < 1 ms、零报警）
./run_dry_run_all.sh

# 1. 测试工程 4 - Rung 1（首测推荐：+0.65 m 直线逼近 -> 门控落脚 -> Stage 6A ~37 cm 高跳扣杀，8.8 s）
./run_stage9_approach_jump.sh

# 2. 测试工程 4 - Rung 2（9A 稳健后升级：前进 + 左侧横移 + 弧线对准 -> 门控落脚 -> Stage 6B ~43 cm 高跳扣杀，10.2 s）
./run_stage9_approach_jump.sh --stage stage9b_omni_jump_smash
```
- **急停与缓趴完全一致**：Go2 遥控 `L2+B / L1+L2 / Start`、键盘 `SPACE / ESC / Ctrl+C`、`./emergency_stop.sh` 随时一键阻尼停机并锁臂；落地稳站后按 `ENTER` 或遥控 `L2+A` 温和缓趴。

---

## 14. 测试工程 5：新版 Step 22b 进阶三档定向斜跳扣球（`stage10a` / `stage10b` / `stage10c`，零训练纯机载传感）

**测试工程 5** 将最新训练的 **`E2_clean_move_highjump_c5` Step 22b 冠军策略**（`step22b_grand_champion.pt`，`STR_c5 = 93/128`, `REL_c5 = 102/128`, `bms_69soc_safe = 128/128`，SHA256 `49a6dc528db8689f...`）无损、零训练（`training_performed = False`）、纯 NumPy（零 PyTorch、零动捕、`100 Hz p99 = 0.14–0.24 ms`）移植到真机 `20.71 kg` Go2 EDU + PiPER + 球拍平台（`sim2real_test/advanced_jump_smash_controller.py`），并将新版五大核心升级完整带入真机实测：

### 14.1 五大 Step 22b 进阶升级与真机硬件安全修正
1. **三档高点专家轨迹平滑融合（Tri-Band High-Z）**：从冻结 `step22b_grand_champion.pt` 离线提取并校验三档专家 RL 起跳曲线（`nominal` / `highz` / `ext_highz`）至 `sim2real_test/weights/step22b_triband_jump_profiles.npz`，按目标击球高度 `dz` 平滑插值，并在 `--mode intercept` 下实时支持 3D 来球目标自适应（`apply_target_3d`）。
2. **着地窗口定向斜向起跳矢量（Directed Oblique Jump Vectoring）**：严格限定于四足均着地的发力窗口（`dt_rel ∈ [0.22, 0.38] s`，在后腿离地前归零，消除空中回摆角动量）：
   - **Stage 10B 左偏斜跳扣杀（`+Y`）**：四髋协同侧向剪切（`-0.072 rad`）+ 对侧右腿小腿前馈延展与刚度增益（`FR/RR_calf +0.068 rad, +3.8 Kp`）实时抵消侧向起跳滚转矩，空中 `0g` 偏航左扣（`J1 = +31°`），实测机身净左移 **`+8.7 cm`**（最高点 `+4.3..+4.6 cm`）且落地倾角仅 **`4.6°–6.0°`**！
   - **Stage 10C 高球后撤斜跳扣杀（`-X`）**：四腿着地前扫大腿矢量（`-0.105 / -0.055 rad`）+ 前小腿增刚推离（`+0.050 rad, +3.4 Kp`），起跳远离球网 **`-10.3 cm`**（最高点 `-4.3..-8.8 cm`）同时飙升至高点扣杀，落地倾角仅 **`1.2°–4.6°`**！
3. **100 Hz 实时 69%-SoC Go2 电池 BMS `I²t` 脉冲护栏（`Go2BMS69SoCGuardNumpy`）**：真机每拍读取 `LowState.tau_est` 12 电机总力矩 `sum(|tau_est|)`，超过 `225 Nm` 持续 `20 ms` 即平滑压降起跳 `Kp`，且全程保持 **`tau_ff = 0.0 Nm`**，仿真全程峰值仅 **`170–203 Nm`**（`>230 Nm` 连续时长 **`0.0 ms`**），即便在 69% 电量下也绝不触发 BMS 断电。
4. **因果式着陆 `settle_kd`（`0.85 → 1.15 → 1.45`）+ 双向俯仰/横滚防屈膝**：起跳收腿切换至缓冲接管后，机身扶正（`tilt ≤ 20°`）自动将阻尼平滑拉升至 `Kd = 1.45`，配合落地侧倾单侧小腿支撑与髋外展，将终态直立倾角压至 **`0.1°–0.6°`**。
5. **修复 Step 22b 仿真 PiPER `4.45x` 超限 → 真机洁净 `< 0.75x` 的真正 0g 最高点扣杀**：居中起跳（`J1_ready = 0°` 零滚转扰动），严格在四脚离地后的真 0g 自由落体段同步加速挥拍（`≤ 2.55 rad/s`），拍心最高点达 **`1.68–1.72 m`**（拍顶摸高 **`~1.80–1.84 m`**），PiPER 峰值力矩比降至 **`0.60x–0.73x`**（远低于真机包络 `[30, 32, 25, 12, 12, 8] Nm`）。

### 14.2 36 车道（500 Hz + 2000 Hz）全量 PhysX Sim-to-Real 压测结果（36/36 = 100.0%）
在精确 **`20.7100 kg`** `quadsmash_full_racket_v4_r3.usd`（真实 Go2 EDU + PiPER 上限、实时 BMS 护栏闭环、`obs[:, 0:3] = 0`）上验证：

| 求解器（`sim2real_test/run_adv_jump_smash_suite.py`） | 阶段 | 零摔倒 | 严格零触地 | 硬件洁净 | 69% BMS 安全 | 最高点斜跳 Δ(X,Y) | 机身峰高 | 四脚齐离地 | 滞空 | 拍心峰高 | 着陆最大倾角 | 终态倾角 | PiPER | Sum12 力矩 |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **500 Hz 全 4 工况 (8 车道)** | `stage10a_adv_highz_smash` | **8/8** | **8/8** | **8/8** | **8/8** | `(-5.6..-7.7, 0.0) cm` | `0.614–0.637 m` | **`37.7–40.5 cm`** | `0.48–0.53 s` | `1.68–1.69 m` | `1.1°–4.6°` | `0.2°–0.6°` | `0.63–0.70x` | `199–203 Nm` |
| **500 Hz 全 4 工况 (8 车道)** | `stage10b_oblique_left_smash` | **8/8** | **8/8** | **8/8** | **8/8** | **`(-3.9..-4.8, +3.7..+4.3) cm`** | `0.614–0.639 m` | **`36.8–40.1 cm`** | `0.46–0.51 s` | **`1.70–1.71 m`** | `5.3°–6.0°` | `0.1°–0.5°` | `0.60–0.69x` | `174–180 Nm` |
| **500 Hz 全 4 工况 (8 车道)** | `stage10c_oblique_back_highz` | **8/8** | **8/8** | **8/8** | **8/8** | **`(-7.0..-8.8, 0.0) cm`** | `0.612–0.632 m` | **`37.7–40.1 cm`** | `0.49–0.53 s` | `1.68–1.69 m` | `1.2°–3.8°` | `0.3°–0.6°` | `0.62–0.73x` | `196–200 Nm` |
| **2000 Hz 硬地面 (4 车道)** | `stage10a_adv_highz_smash` | **4/4** | **4/4** | **4/4** | **4/4** | `(-2.8..-4.1, 0.0) cm` | `0.629–0.642 m` | **`38.6–40.2 cm`** | `0.51–0.53 s` | `1.70–1.71 m` | `1.3°–3.7°` | `0.6°` | `0.66x` | `195–198 Nm` |
| **2000 Hz 硬地面 (4 车道)** | `stage10b_oblique_left_smash` | **4/4** | **4/4** | **4/4** | **4/4** | **`(-1.1..-1.6, +4.0..+4.6) cm`** | **`0.630–0.645 m`** | **`38.2–40.1 cm`** | `0.47–0.51 s` | **`1.71–1.72 m`** | `4.6°–5.8°` | `0.3°–0.5°` | `0.62–0.68x` | `170–173 Nm` |
| **2000 Hz 硬地面 (4 车道)** | `stage10c_oblique_back_highz` | **4/4** | **4/4** | **4/4** | **4/4** | **`(-4.3..-5.0, 0.0) cm`** | `0.627–0.638 m` | **`38.6–39.9 cm`** | `0.50–0.53 s` | `1.70–1.71 m` | `1.4°–4.6°` | `0.5°–0.6°` | `0.63–0.65x` | `192–195 Nm` |

- **汇总结论**：跨 500 Hz（24 车道）+ 2000 Hz 硬地面（12 车道）共 **36 / 36 (100.0%)** 零摔倒、严格零机身/腿杆触地、硬件包络洁净（最小关节限位余量 `+0.0795 rad`）、69%-SoC BMS 零超限（`0.0 ms >230 Nm`），最差着陆倾角仅 `5.97°`，终态均值 `0.44°–0.52°`。

### 14.3 笔记本真机渐进测试命令（按 10A → 10C → 10B 循序渐进！）
> **场地与保护要求**：`≥ 2.5 m × 2.5 m` 高摩擦防滑胶垫，机器人左侧与后侧各预留 `≥ 0.8 m` 净空，务必挂好上方松弛保护绳；电量 `≥ 65%`、电机温度 `< 50°C`、PiPER 上电且 `can0` 为 1 Mbps。
```bash
cd ~/quadsmash_real_test

# 0. 离线零动作全 18 阶段自检（确认 Stage 10A/10B/10C p99 < 0.3 ms、零报警）
./run_dry_run_all.sh

# 1. 测试工程 5 - Rung 1（首测推荐：Step 22b 高点垂直起跳扣杀 + 实时 BMS 护栏 + settle_kd=1.45，4.8 s）
./run_stage10_adv_jump_smash.sh

# 2. 测试工程 5 - Rung 2（10A 稳健后测试高球后撤斜跳扣杀 -X 远离球网，5.0 s）
./run_stage10_adv_jump_smash.sh --stage stage10c_oblique_back_highz

# 3. 测试工程 5 - Rung 3（定向左偏斜跳 + 空中 J1=+31° 偏航扣杀 + 水平缓冲落地，5.0 s）
./run_stage10_adv_jump_smash.sh --stage stage10b_oblique_left_smash

# 4. 可选：结合外部 UDP 3D 来球触发，实时自适应三档高度、左右/后撤斜跳方向与 3D 扣杀姿态
./run_stage10_adv_jump_smash.sh --mode intercept --stage stage10b_oblique_left_smash --target 0.28,0.14,1.36
```
- **急停与缓趴完全一致**：Go2 遥控 `L2+B / L1+L2 / Start`、键盘 `SPACE / ESC / Ctrl+C`、`./emergency_stop.sh` 随时一键阻尼停机并锁臂；落地稳站后按 `ENTER` 或遥控 `L2+A` 温和缓趴。

---

### 14.4 2026-12-03 真机全量验收结果（测试工程 5 `Stage 10A/10C/10B` + 测试工程 4 `Stage 9A/9B` 全通关！）

在 20.71 kg 满载 Go2 EDU + AgileX PiPER + 羽毛球拍真机平台（电量 `92% → ~82%`、`can0` 1 Mbps、纯 NumPy 100 Hz、零动捕、零训练、`go2_tau_ff_nm = [0.0]*12`）上，今日完成 **测试工程 5（Step 22b 三档/定向斜跳扣杀）** 与 **测试工程 4（走位逼近 + 门控落脚 + 高跳扣杀）** 全部 5 个核心阶段真机验收，**全部达成 `completed_clean` 零摔倒通关**：

| 测试工程 | 阶段 | 最终验收日志 (`live_logs/`) | 结果 | 滞空 / 机身峰高 / 四足离地 *(统一严格 `<25N` 口径)* | 定向斜跳 / 走位与挥拍实测 | 姿态 & 落定 | BMS (`>230 Nm`) / 峰温 |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- | :---: |
| **工程 5 Rung 1** | `stage10a_adv_highz_smash` | `20261203_203053` | **PASS** | `0.44 s` / `58.3 cm` / **`38.4 cm`** *(含足端修正 ~42.0 cm)* | 垂直高点起跳 + 0g 挥拍 `J1=0°, J2=51.1°→88.3°` | Roll `[-1.8°, +3.9°]`, Pitch `[-12.7°, +8.1°]`, 落定 `-0.34°` | `281.3 Nm` (`30 ms`) / `33°C` |
| **工程 5 Rung 2** | `stage10c_oblique_back_highz` | `20261203_205048` | **PASS** | `0.39 s` / `51.8 cm` / **`32.8 cm`** | **明显 `-X` 后撤斜跳**：世界系净后撤冲量 **`-29.62 N·s`**（较默认 `-1.62 N·s` 提升 18 倍；后腿正向阻尼归零 `-0.07 N·s`） | Roll `[-0.1°, +3.2°]`, Pitch `[-15.6°, +12.2°]`, `max_tilt=15.72°`, 落定 `+1.10°` | `288.1 Nm` (`30 ms`) / `35°C` |
| **工程 5 Rung 3** | `stage10b_oblique_left_smash` | `20261203_205731` | **PASS** | `0.41 s` / `55.4 cm` / **`35.9 cm`** | **明显 `+Y` 左跳 + 空中转肩扣杀**：4 髋侧推 `[-4.4°,-2.7°]→[-11.8°,-8.5°]`，PiPER `J1=0°→+30.8°`, `J2=51.1°→88.0°` | Roll `[-11.8°, +7.1°]` 落定 **`-0.25°`**, `max_tilt=14.39°` | **`255.6 Nm`** (`30 ms`) / `35°C` |
| **工程 4 Rung 1** | `stage9a_walk_jump_safe` | `20261203_210114` | **PASS** | `0.42 s` / `55.9 cm` / **`35.2 cm`** *(优于 12-01 单跑 6A `0.41 s`)* | 直线逼近 `+0.65 m`（行进 Roll `[-1.0°, +2.2°]`）→ 门控一次通过（`roll=+0.1°, pitch=-1.5°`）→ `Stage 6A` 起跳 + `J2=51.2°→82.9°` | 全程 `max_tilt=12.61°`, 跳落 Roll `[-1.9°, +1.3°]`, 落定 `-0.30°/-0.98°` | `266.8 Nm` (`30 ms`) / `35°C` |
| **工程 4 Rung 2** | `stage9b_omni_jump_smash` | `20261203_211138` | **PASS** | `0.44 s` / `58.2 cm` / **`39.2 cm`** *(满血 6B 档)* | **2.45 Hz 提速全向走位**（前进 → 左横移 → 弧线偏航，走位 Roll `[-2.6°, +2.0°]`）→ 紧凑定步门控（`0.78 s`）→ `Stage 6B` 满血高跳 + `J2=50.8°→84.1°` | `max_tilt=16.80°`, 跳落 Roll `[-0.6°, +3.7°]`, `POST_HOLD +0.4°/+0.1°` | `285.8 Nm` (`30 ms`) / `36°C` |

#### 今日真机调优与关键物理发现
1. **斜跳矢量必须与真实 4 足爆发蹬地窗对齐，且用“降非推侧小腿 `Kp`”代替硬加电流（防 BMS 过流）**：
   - `10C` 原始参数（`203329`、`203819`）与 `10B` 原始参数（`205256`）虽能稳跳 `~0.44–0.47 s`，但因原始 `oblique_push_hi_s = 0.38 s` 比真实离地（`dt_rel ≈ 0.49 s`）早关闭 `110 ms`，导致水平矢量在发力峰值前衰减/回拉，现场接近原地垂直跳；
   - `10C` 尝试单纯强拉后大腿前扫（`back_rthigh_rad = -0.95`，日志 `204221`）时，8 个大电机在 `t = 1.15 s` 同步堵转满载，在 `<15 ms` 内瞬间触发 Go2 电池 BMS 过流断联（`state_timeout: 0.105s`）；
   - **最终物理正解**（写入 `sim2real_test/advanced_jump_smash_controller.py`）：
     - **`10C` 后撤**：下蹲前移 `back_crouch_thigh_shift_rad = -0.20`（零额外峰值电流使脚站回髋下、机身抬头 `~5°`）+ 蹬地窗 `[0.26, 0.46]` + 适度后大腿扫动 `back_rthigh_rad = -0.30` + **主动降低后小腿刚度 `back_rear_calf_kp_delta = -12.0`**（`max_push_kp = 38.5`）→ 既将净世界系后撤冲量翻升 18 倍至 `-29.62 N·s`，又保住 `>230 Nm = 30 ms` 安全红线；
     - **`10B` 左跳**：对齐蹬地窗 `[0.24, 0.48]` + 4 髋侧推 `lat_hip_rad = 0.18` + **左侧小腿降刚度 `lat_near_calf_kp_delta = -7.5`** / 右侧小腿 `+3.0`（`max_push_kp = 39.5`）→ 明显向左斜跳且峰值总力矩反降至全场最低 **`255.6 Nm`**。
2. **测试工程 4（`Stage 9A/9B`）步态提速与紧凑切换优化**（写入 `sim2real_test/approach_jump_controller.py`、`sim2real_test/run_stage9_approach_jump.sh`，完全不触碰 `Stage 0–8B`）：
   - 针对 `9A` 首测步态略拖沓、阶段停顿偏慢（`STAND_READY 0.65 s` + `DECEL/PLANT/GATE 1.08 s`），将 `Stage 9` 走位提速至 **`2.45 Hz`**（`vx_max = 0.50 m/s, vy_max = 0.28 m/s, acc = (0.95, 0.65, 1.20)`），并将 `STAND_READY / decel_halt / plant_center` 压缩至 `0.25 s`、`gate_settle_ticks = 6`（仍严守 `7.5°` 安全门控）；
   - `Stage 9B`（`211138`）实机首次运行即一气呵成跑通全向逼近 → 弧线偏航 → 定步门控 → 满血高跳扣杀（`0.44 s` / 四足离地 `39.2 cm` / 走位 Roll `[-2.6°, +2.0°]` / `36°C`）。
3. **回归自检状态**：纯 NumPy 单测 `pytest` **`74 passed, 3 skipped`**，全套 `Stage 9A/9B` 与 `Stage 10A/10B/10C` `dry-run` 均通过（`p99 < 1.6 ms`, `guard_tripped = False`）。

---

## 15. 2026-12-08 测试工程 6A / 6B / 6C-1 / 6C-2 真机实测验收摘要

> 完整实验数据表、6 因素时延归因、`0xAD` 高速完整扣杀测试、三姿静态配重、悬空/落地腿部频响及 `track_b_calib` 4 项着陆稳定性修复详见独立报告：[`sim2real_test/reports/20261208_TEST_ENG6_REAL_ROBOT_REPORT.md`](./reports/20261208_TEST_ENG6_REAL_ROBOT_REPORT.md)。

- **6A（PiPER 时延根因 + `0xAD` 高速完整扣杀）**：固件 `S-V1.9-0`，CAN RX `202.7 Hz`（`dt p50 = 5.0 ms`）；实锤默认 `MOVE_J (0x00)` 85%+ 滞后源于内部 `5.0 rad/s²`（`raw = 500`）S-curve 饱和（`5°→36°` 增量 `+260.53 ms`，`MotionCtrl_2` 每拍重发 `-0.50 ms`、上位机 smoothstep `+3.31 ms` 均非主因）；启用 **`0xAD` 高跟随模式**后单轴 `+25°` `t_65%` 从 `350.9 ms` 降至 **`147.5 ms`（快 `203.4 ms`）**，完整 4 关节 `+36°` 扣杀跑满 `3.09 rad/s`（`oneshot t_65% = 184.9 ms, t_90% = 270.3 ms`；`smoothstep lag_65% = 127.0 ms`），6 轴峰值扭矩 `≤ 51.0%` 额定值，零报警、`30–33°C`。
- **6B（三姿静态 CoM 与传感器噪声）**：无前馈对称 `STAND_READY` 下前后配重 **`33.1% F / 66.9% R`**（抬头 `+16.83°`，后小腿静载 `26.8 / 28.1 Nm`），`HALF_CROUCH` 下回归 **`41.9% F / 58.1% R`**（后小腿 `12.1 / 13.5 Nm`）；陀螺白噪声 `0.006–0.008 rad/s`，腿编码器静止噪声 `0.003°–0.018°`。
- **6C-1（悬空 + 落地腿部执行器 SysID）**：悬空 `2.0 Hz, Kp=42` 前/后小腿滞后 **`57.3 / 62.3 ms`**（增益 `0.908 / 0.858`），前小腿库仑摩擦 **`1.219 Nm`**；落地对称 `Kp=42` 下后小腿静态下塌 `-26.3°`（`19.75 Nm`），印证高负载起跳必须包含前后差动与深蹲轨迹补偿。
- **6C-2（`track_b_calib` 联合起跳与最高点挥拍对齐）**：完成 `foot_force_4` 补传、`J1` 偏航与 `J2/J3/J5` 俯仰解耦、最高点后 `0.42 s` 快速收臂、前腿防后踢几何锁 `q_calf ≤ -(q_thigh_meas + 0.35)` 及 `10C` 抬头偏置优化后，`10A (215256)`、`10B (221041)`、`10C (221658 / 221729)` 全部 `completed_clean` 零摔倒通过（`10B/10C` `piper_smash_vs_apex_err_ms = -20 ~ -40 ms ≤ 45 ms` ✅，`pre_liftoff_min_calf_tau_nm = -2.47 ~ -9.44 Nm > -15 Nm` ✅，`bms_gt230nm = 20–30 ms ≤ 30 ms` ✅）。
- **待续**：**6E-Stage A0（细线悬吊真羽毛球 5 连跳验收）** 已标定真机甜区挂球位置（起跳中心前方 `60–63 cm`、中线 `0 cm`、离地 `1.30–1.38 m`，`lead = 0.20 s`），留待下一场次执行；全量纯 NumPy 单测 **`82 passed, 5 skipped`**。

---

## 16. 2026-12-11 测试工程 7：普通击球全 10 类动作可行性验证工程 (`Stage 11_0` & `Stage 11A..11I`)

> **完整 1000 Hz PhysX 可行性报告**：[`sim2real_test/reports/test_eng7_normal_hit_REPORT.md`](./reports/test_eng7_normal_hit_REPORT.md)（80 车道全量原始数据见 [`test_eng7_normal_hit_summary.json`](./reports/test_eng7_normal_hit_summary.json)）。

### 16.1 核心架构与硬件保真度（零训练 / 零 PyTorch / 双模兼容）
- **冻结冠军策略**：直接复用 `eth_normal_hit` 最新 1 kHz PhysX 冠军 `champion_physx_v2`（16 kHz `96.88%` 合法回球、1 kHz S1 `82.01%` / 6 拍 `82.10%`、`0.0%` BMS 超限），权重拷贝固化于 `sim2real_test/weights/eth_normal_hit_champion_physx_v2.npz`（SHA256 `ed0e0eb61e9edfc8...`，`training_performed = False`）。
- **位级一致纯 NumPy 100 Hz 引擎**（`sim2real_test/normal_hit_controller.py`）：
  - 与 PyTorch `champion_physx_v2.pt`（`actor_state_dict`）最大误差 **`6.56 × 10⁻⁷`**；CPU 单步耗时均值 **`1.04 ms`**、`p99 = 1.34 ms`（远小于 10 ms 实时红线）。
  - **精确标定 PiPER + 球拍正运动学**：直接对齐 `Go2_Piper_measured_calibrated.usda`（`21.4850 kg`），与 PhysX `Racket` 刚体实时校验位置误差均值 **`0.00 mm`**、最大 **`0.01 mm`**、拍面法向误差 **`0.06°`**。
  - **同时支持两种真机运行模式**：
    1. **纯机载无动捕模式（默认）**：仅用 Go2 IMU + 12 腿编码器 + 足端力 + `RobustOnboardLegOdometry` + `0.00 mm` 标定 FK + RK4 虚拟来球发球机，零动捕即可现场验证全部 10 类击球动作与步法；
    2. **外部动捕 / UDP 拦截模式（`--mode intercept`）**：实时接收外部 3D 球点并求解 RK4 弹道目标。
  - **硬件安全护栏**：Go2 腿采用已验证的 `settle_kp38_kd145`（`Kp = 38.0, Kd = 1.45, tau_ff = 0.0 Nm`）+ 实时 69%-SoC BMS 护栏；PiPER 自动在主动挥拍窗切换 **`0xAD` 高跟随模式**，指令速度严格限制在 `[3.10, 3.10, 3.10, 3.85, 3.85, 3.85] rad/s`（100% 落在真机 `[3.14, 3.92] rad/s` 规格内）。

### 16.2 1000 Hz PhysX 全 10 类动作可行性验收表（`21.4850 kg` 实测标定模型，80 车道）
跨 4 大工况（`mocap_nominal` / `mocap_real_sim2real` / `onboard_no_mocap` / `real_combined_sim2real`）× 10 动作 × 2 试次共 **80 车道**：
- **零摔倒**：**`80 / 80 (100.0%)`** | **严格零机身/腿杆触地**：**`80 / 80 (100.0%)`** | **69%-SoC BMS 安全**：**`80 / 80 (100.0%)`**（峰值 `sum12 = 137.2 Nm`，`>230 Nm = 0.0 ms`） | **PiPER 峰值力矩比**：`0.13x – 0.90x`（零力矩/速度超限）。
- **全动作回球命中率**：动捕模式 **`90.4%` 击中 / `82.7%` 合法过网回球**；纯机载零动捕模式 **`76.9%` 击中 / `76.9%` 合法过网回球**。

| 阶段 | 中文动作名称与靶区 | 动捕 (标称+压测) | 纯机载无动捕 (标称+压测) | 倾角 / 占地 / 里程计漂移 | 实机测试建议 |
|---|---|---|---|---|---|
| `stage11_0_standby` | 站立待机 + 腕部 `±6°` `0xAD` 体检 | **PASS (零漂移)** | **PASS (零漂移)** | `≤ 2.2°` / `±(0.07,0.00)m` / `≤ 1.0cm` | **首测必跑，零漂移直测** |
| `stage11a_mid_center_clear` | 中位正手高远 (`z=1.08m → deep_center`) | **PASS (4/4 合法)** | **PASS (4/4 合法)** | `≤ 19.8°` / `±(0.50,0.34)m` / `≤ 9.1cm` | **可直测纯机载无动捕 & 动捕** |
| `stage11b_low_lift` | 低球屈膝挑后场 (`z=0.82m → deep_center`) | **FEASIBLE (3/4 合法)** | **FEASIBLE (3/4 合法)** | `≤ 15.0°` / `±(0.57,0.32)m` / `≤ 11.2cm` | **可直测纯机载无动捕 & 动捕** |
| `stage11c_high_clear` | 高球重叠带伸腿高击 (`z=1.40m → deep_center`) | **PASS (4/4 合法)** | **PASS (4/4 合法)** | `≤ 21.4°` / `±(0.35,0.48)m` / `≤ 6.6cm` | **可直测纯机载无动捕 & 动捕** |
| `stage11d_forehand_left_crosscourt` | 左侧移正手斜线 (`Δy=+0.42m → deep_left`) | **PASS (4/4 合法)** | **PASS (4/4 合法)** | `≤ 16.0°` / `±(0.53,0.41)m` / `≤ 8.6cm` | **可直测纯机载无动捕 & 动捕** |
| `stage11e_backhand_right_crosscourt` | 右侧移反手斜线 (`Δy=-0.42m → deep_right`) | **FEASIBLE (4/4 击中, 2/4 合法)** | **SAFE_PARTIAL (1/4 合法, 零摔倒)** | `≤ 14.9°` / `±(0.64,0.70)m` / `≤ 11.0cm` | **动作安全；精打建议动捕** |
| `stage11f_front_net_drop` | 上网前移缓冲搓放 (`Δx=+0.55m → front_drop`) | **FEASIBLE (4/4 击中, 3/4 合法)** | **PASS (4/4 合法)** | `≤ 18.5°` / `±(0.34,0.38)m` / `≤ 7.9cm` | **可直测纯机载无动捕 & 动捕** |
| `stage11g_backcourt_retreat_clear` | 后撤步底线深球 (`Δx=-0.38m → deep_center`) | **SAFE_PARTIAL (标称 2/2, 压测 0/2)** | **SAFE_PARTIAL (标称 2/2, 压测 0/2)** | `≤ 19.1°` / `±(0.91,0.31)m` / `≤ 13.9cm` | **零摔倒；对时延敏感，先调 lead** |
| `stage11h_wide_lunge_left_right` | 宽幅双侧跨步大变线 2 拍连击 | **FEASIBLE (6/8 击中, 5/8 合法)** | **FEASIBLE (6/8 击中, 6/8 合法)** | `≤ 15.5°` / `±(0.63,0.75)m` / `≤ 10.1cm` | **可直测纯机载无动捕 & 动捕** |
| `stage11i_rally_4shot_medley` | 全场 4 拍连续拉锯（中→网→左→高） | **PASS (16/16 合法, 误差 5.2cm)** | **FEASIBLE (12/16 合法)** | `≤ 20.9°` / `±(0.38,0.53)m` / `≤ 13.8cm` | **可直测纯机载无动捕 & 动捕** |

### 16.3 笔记本真机渐进启动命令（`~/quadsmash_real_test`）
```bash
# 0. 全 10 动作离线零驱动自检（验证 100 Hz p99 < 2 ms 与 PiPER 规格）
./sim2real_test/run_stage11_normal_hit.sh --all-dry-run

# 1. Rung 0（必跑）：零漂移静站 + 腕部 ±6° 0xAD 通信体检
./sim2real_test/run_stage11_normal_hit.sh

# 2. 原地高度三档（中位 -> 高球重叠带 -> 低球屈膝挑高）
./sim2real_test/run_stage11_normal_hit.sh --stage stage11a_mid_center_clear
./sim2real_test/run_stage11_normal_hit.sh --stage stage11c_high_clear
./sim2real_test/run_stage11_normal_hit.sh --stage stage11b_low_lift

# 3. 步法移位与四区变线（左移斜线 -> 上网搓放 -> 右移反手 -> 后撤深球）
./sim2real_test/run_stage11_normal_hit.sh --stage stage11d_forehand_left_crosscourt
./sim2real_test/run_stage11_normal_hit.sh --stage stage11f_front_net_drop
./sim2real_test/run_stage11_normal_hit.sh --stage stage11e_backhand_right_crosscourt
./sim2real_test/run_stage11_normal_hit.sh --stage stage11g_backcourt_retreat_clear

# 4. 多拍连击综合验收（双侧大跨步 2 拍 -> 全场 4 拍拉锯）
./sim2real_test/run_stage11_normal_hit.sh --stage stage11h_wide_lunge_left_right
./sim2real_test/run_stage11_normal_hit.sh --stage stage11i_rally_4shot_medley
```

---

## 17. 2026-12-14 Stage 11 纯步态实测与 2026-12-23 FZMotion 120 Hz 整机联合精标定

详细报告见 [sim2real_test/reports/20261223_FZMOTION_WHOLEBODY_CALIB_REPORT.md](reports/20261223_FZMOTION_WHOLEBODY_CALIB_REPORT.md)。

### 17.1 Stage 11A 纯步态（`--no-piper`）真机修复与 2/2 复测 PASS（2026-12-14）
- 修复 [real_robot_test_runner.py](real_robot_test_runner.py) 中 `Stage 11A–11I` 动态步态在 `STABLE_RECOVERY` 窗口误切回 `45°` 静态跟踪阈值的问题（全程保持 `75°` 迈步容差 + `35°` 倾角硬急停 + `POST_HOLD` 0.8s 平滑收步），并修复 `--no-piper` 模式下虚拟臂观测初始化与闭环演进（消除 `4.5σ` 分布外输入）。
- 连续两次 `stage11a_mid_center_clear --no-piper` 实机日志（`20261214_164312`、`20261214_164904`）均 `completed_clean`：`max_tilt = 18.58°–19.47°`（仿真 `19.7°`），`t=2.0s` 击球侧身位 `ΔY = -0.26..-0.27 m, dYaw = +20.3°..+21.7°`（与 Isaac Sim `(-0.25 m, +22°)` 误差 `< 2 cm / 1.5°`），`Sum12 > 230 Nm = 0 ms`，最低母线电压 `31.63–31.72 V`。

### 17.2 FZMotion 120 Hz 15 球整机拓扑辨识与三姿态联合精标定（2026-12-23）
- 新增纯 NumPy 标定与实时追踪/桥接器 [fzmotion_wholebody_calibrator.py](fzmotion_wholebody_calibrator.py)（ID 无关纯几何匹配全部 15 颗反光球 + 自动屏蔽 8 颗场地静态点），实测 FZMotion 实时流 **`119.97 Hz` 零丢帧**、静态抖动 **`0.03–0.09 mm`**、内部解算广播延迟 **`42.03 ms`**（对接实球建议 `max_ball_age_ms = 85 ms` 并按 `uCameraSyncTime` 补偿）。
- 采集 3 组 100% 只读同步快照（`sim2real_test/live_logs/fzmotion_calib/20261223_*`：趴姿高位 + 趴姿预备 + 站姿预备），联合求解结果固化于 [weights/fzmotion_joint_calib_v1.json](weights/fzmotion_joint_calib_v1.json)：
  - **全链条精度大幅收敛**：`J3` 误差 `16.78 → 3.45 mm`，`J5` 误差 `21.45 → 4.97 mm`，**球拍甜区 3D 误差 `24.54 → 2.08 mm (-91.5%)`**，**拍面法向误差 `1.64° → 0.44° (-73.2%)`**；
  - **Go2 IMU & 腿部 FK 免修偏**：站立 `base_z` 动捕 `335.07 mm` vs 12 腿 FK `335.92 mm`（仅差 **`-0.85 mm`**）；
  - **定位物理安装倾角**：`MountPlate RPY = [+0.56°, -3.56°, +2.51°]`；PiPER 实机 6 轴零偏 `[0.00°, +3.00°, -0.56°, -1.37°, +0.53°, +0.27°]`（确认 `J6` 无 180° 反转）；球拍甜区偏置 `[+447.40, +8.97, +39.55] mm` + 姿态微修 `[-0.15°, -1.05°, +0.20°]`。












