# QuadSmash (Go2 + PiPER + Racket) 真机 Sim-to-Real 测试工程

> **完整进度与 Locomotion Sim-to-Real 差异总报告**：详见 [**`SIM2REAL_FULL_REPORT.md`**](./SIM2REAL_FULL_REPORT.md)（涵盖 5 大测试工程、50 份真机遥测、同源状态对应审计、6 大 Sim-to-Real 差异向与下一阶段标定清单；可复现脚本见 [`analyze_sim2real_gap.py`](./analyze_sim2real_gap.py)）。

本工程位于独立 Git Worktree（`unitree_smash_sim2real_test`，同步分支 `real-robot-test-sync`），**无需重新训练**，直接复用既有实验目录中的预训练参数/权重，支持两套测试流水线：

1. **真机无球安全动作流模式（推荐用于首次真机流程验收）**：不依赖视觉追球与击球触发，仅依靠板载 Go2 IMU + 12 路腿部编码器，验证 **“四足站立预备 → 下蹲起跳 → 空中高位挥拍 → 落地缓冲调平 → 直立平稳保持”** 整套动作流程，在 4 级 Sim-to-Real 现实差距压测下确保 **零摔倒、零硬件超限**，并提供 **三阶段真机联调脚本（Dry-Run / Live + 软件急停守护）**。
2. **完整带球 Sim-to-Real 评估模式**：复用既有全周期强化学习权重（如 `ppo01_full_cycle`），评估含发球/空中扣杀击球/过网落点在内的完整链路。

两套模式均支持通过 **Isaac Sim 6.0.1 有头模式（Headed GUI + RTX 视口）** 回放实测 28 刚体 PhysX 轨迹并录制带中文阶段 HUD 的 H.264 效果视频。

---

## 工程结构

```text
sim2real_test/
├── safe_motion_controller.py  # 真机无球零摔倒动作流控制器（Stage 0/1/2/3/4 + 方案A Stage 5A/5B 高跳阶梯、动态推力Kp、0g 高位挥拍、软件 E-stop 守护）
├── rl_hybrid_controller.py    # 方案B (Stage 6A/6B) + 测试工程2解除限制 (Stage 7A/7B)：纯 NumPy 冻结冠军 V33d RL + 前腿领先编码器门控前馈 + 零反弹缓冲落地
├── small_area_walk_controller.py # 测试工程3 (Stage 8-0/8A/8B)：对称 CPG+IK / 冻结 MLP + 零动捕机载里程计 + 质心居中携拍小范围移动
├── approach_jump_controller.py # 测试工程4 (Stage 9A/9B)：移动+零剪切 IK 落脚门控+防 BMS 过流 V33d RL 高跳扣杀与零摔倒恢复
├── advanced_jump_smash_controller.py # 测试工程5 (Stage 10A/10B/10C)：新版 Step 22b 三档高点定向斜跳扣球 + 实时 69%-SoC BMS 护栏 + settle_kd=1.45
├── normal_hit_controller.py   # 测试工程7 (Stage 11-0 & Stage 11A..11I)：冻结 champion_physx_v2 普通击球全 10 类动作纯 NumPy 控制器 + 0.00mm 精确标定 FK + RK4 虚拟发球机 + 实时 BMS 护栏
├── intercept_planner.py       # 路线 B1：纯 NumPy 球拍 FK、有界碰撞安全 3D 拦截 IK、RK4 气动羽毛球预测器、提前量调度器与 UDP JSON 接收器
├── send_intercept_trigger.py  # 路线 B1 UDP JSON 外部触发 / 预瞄 / 模拟气动来球流 / 远程急停发送工具
├── run_safe_motion_suite.py   # 无球安全动作流 4 级 Sim-to-Real 压测 + 100 Hz CPU 延迟基准 + 报告/USD/遥测导出
├── run_intercept_suite.py     # 路线 B1 跨 6 类 3D 目标 + 气动来球 PhysX 验证套件（500 Hz / 2000 Hz）
├── run_high_jump_suite.py     # 测试工程1高跳方案A & 方案B 全量 Sim-to-Real 压测套件（500 Hz / 2000 Hz）
├── run_unleashed_suite.py     # 测试工程2 20.71 kg 满载解除限制 PhysX 压测套件（严格真机上限、DDS 同步延迟、500 Hz / 2000 Hz / 四象限反电动势 + 28 刚体轨迹导出）
├── run_small_walk_suite.py    # 测试工程3 20.71 kg 满载小范围移动 PhysX 压测套件（纯机载传感隔离 obs[:,0:3]=0，500 Hz / 2000 Hz + 28 刚体轨迹导出）
├── run_approach_jump_suite.py # 测试工程4 20.71 kg 满载移动+高跳扣杀 PhysX 压测套件（每关节 12 维 Kp/Kd、零特权速度 obs[:,0:3]=0，500 Hz / 2000 Hz + 28 刚体轨迹导出）
├── run_adv_jump_smash_suite.py # 测试工程5 20.71 kg 满载 Step 22b 进阶三档定向斜跳扣球 PhysX + BMS 闭环压测套件（500 Hz / 2000 Hz + 28 刚体轨迹导出）
├── run_normal_hit_suite.py    # 测试工程7 21.485 kg 标定版普通击球全 10 类动作 1000 Hz PhysX 可行性压测套件（动捕标称/动捕压测/纯机载无动捕/纯机载压测 + 0.00mm FK 校验 + 28 刚体与羽毛球轨迹导出）
├── real_robot_test_runner.py  # 真机分阶段联调运行器（dry-run / probe / live / intercept / estop / piper-test，含 LowCmd.tau 前馈与 v2 遥测）
├── run_stage4_intercept.sh    # 笔记本一键启动路线 B1 外部触发 + 3D 拦截脚本
├── run_stage5_high_jump.sh    # 笔记本一键启动方案A 高跳阶梯脚本（默认 Stage 5A，可传 --stage stage5b_max_jump）
├── run_stage6_rl_v33d.sh      # 笔记本一键启动方案B 冠军 V33d RL 混合高跳脚本（默认 Stage 6A，可传 --stage stage6b_rl_v33d_max）
├── run_stage7_unleashed.sh    # 笔记本一键启动测试工程2解除限制物理极限高跳脚本（默认 Stage 7A，可传 --stage stage7b_limit_max）
├── run_stage8_small_walk.sh   # 笔记本一键启动测试工程3小范围移动脚本（默认 Stage 8A，可传 --stage stage8_trot_inplace / stage8b_walk_omni_maneuver）
├── run_stage9_approach_jump.sh # 笔记本一键启动测试工程4移动+高跳扣杀脚本（默认 Stage 9A，可传 --stage stage9b_omni_jump_smash）
├── run_stage10_adv_jump_smash.sh # 笔记本一键启动测试工程5新版 Step 22b 进阶三档斜跳扣球脚本（默认 Stage 10A，可传 stage10b_oblique_left_smash / stage10c_oblique_back_highz）
├── run_stage11_normal_hit.sh  # 笔记本一键启动测试工程7普通击球全 10 类动作可行性测试脚本（Stage 11-0 ~ 11I，默认启用 PiPER 0xAD 高跟随模式）
├── run_dry_run_all.sh         # 笔记本离线一键自检全部 28 个真机阶段（零电机驱动）
├── weights/                   # 冻结零训练参数包（g04_elite_metrics.json + v33d_rl_jump_profile.npz + go2_walk_baryn_mlp.npz + step22b_triband_jump_profiles.npz + eth_normal_hit_champion_physx_v2.npz，含 SHA256 溯源）
├── checkpoint_registry.py     # 自动发现并 SHA256 校验既有预训练权重与测试工况（零训练）
├── hardware_contract.py       # Unitree Go2 SDK2 (FR/FL/RR/RL 12轴) 与 AgileX PiPER S-V1.9-0 (6轴零偏) 映射、打包与安全限幅审计
├── domain_gap.py              # 4 级 Sim-to-Real 现实差距压力工况（传感噪声、10ms 延迟、摩擦/质量/PD 偏移、落地侧推）
├── policy_runtime.py          # 100 Hz 因果部署推理封装（带球全周期权重组合与延迟基准）
├── gpu_queue_guard.py         # GPU 队末排队守护（检查 nvidia-smi、前置进程、锁文件）
├── run_sim2real_suite.py      # 带球全周期 Isaac Lab PhysX 压测 + 动画 USD 与遥测导出
├── record_headed_isaac_sim.py # Isaac Sim 6.0.1 有头模式 (headless=False) RTX 视口播放与 H.264 效果视频录制（自动适配无球/带球场景）
├── run_pipeline.sh            # 带球全周期一键流水线入口
└── tests/                     # 纯 CPU 单元测试与硬件/安全契约回归套件
```

## 为什么采用 Isaac Lab 5.1 (PhysX) + Isaac Sim 6.0.1 (有头 RTX) 双阶段架构？

本机搭载 **RTX 5080 (Blackwell, sm_120)** 与 **595 系列驱动**：
- `env_isaaclab`（Isaac Sim 5.1.0 + Isaac Lab 0.47.2）负责无头 GPU PhysX 高精度物理仿真与策略闭环（Sim 5.1 的 RTX SceneDB 在 Blackwell + 595 驱动上开窗会触发已知启动崩溃）；
- `env_isaacsim_gui`（Isaac Sim 6.0.1）修复了 Blackwell RTX 崩溃，用于真正打开 **有头 Isaac Sim GUI 窗口（`headless=False`）**，加载精确记录的 28 刚体 USD 场景，实时播放完整动作并直接从 RTX 视口采集 H.264 视频（不插值、不伪造轨迹）。

---

## 快速使用（真机无球安全动作流模式）

### 1. 运行全部纯 CPU 单元测试（0% GPU 占用）
```bash
cd /home/autodrive/LZQW/unitree_smash_sim2real_test
PYTHONPATH=. /home/autodrive/Isaac/env_isaaclab/bin/python -m pytest -v sim2real_test/tests
```

### 2. 运行无球零摔倒 4 级 Sim-to-Real PhysX 压测（低显存友好，不干扰 Approach 进程）
```bash
cd /home/autodrive/LZQW/unitree_smash_sim2real_test
OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=0 \
QUADSMASH_G07_EXECUTION_ROOT=/home/autodrive/LZQW/unitree_smash \
XDG_CACHE_HOME=/home/autodrive/Isaac/cache \
XDG_DATA_HOME=/home/autodrive/Isaac/tmp/sim2real_isolated/data \
XDG_CONFIG_HOME=/home/autodrive/Isaac/tmp/sim2real_isolated/config \
TMPDIR=/home/autodrive/Isaac/tmp/sim2real_isolated/tmp \
PYTHONPATH=. nice -n 10 /home/autodrive/Isaac/env_isaaclab/bin/python \
  sim2real_test/run_safe_motion_suite.py \
  --stage stage3_full_motion \
  --trials-per-profile 16 \
  --physics-dt 0.002 \
  --output sim2real_runs/20261128_safe_motion_nofall \
  --headless --kit_args=--renderer/multiGpu/enabled=false
```

### 3. 打开 Isaac Sim 6.0.1 有头模式录制效果视频
```bash
cd /home/autodrive/LZQW/unitree_smash_sim2real_test
unset EGL_PLATFORM
OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=0 \
DISPLAY=:0 \
XDG_CACHE_HOME=/home/autodrive/Isaac/cache \
XDG_DATA_HOME=/home/autodrive/Isaac/tmp/sim2real_isolated/data \
XDG_CONFIG_HOME=/home/autodrive/Isaac/tmp/sim2real_isolated/config \
TMPDIR=/home/autodrive/Isaac/tmp/sim2real_isolated/tmp \
PYTHONPATH=. nice -n 10 /home/autodrive/Isaac/env_isaacsim_gui/bin/python \
  sim2real_test/record_headed_isaac_sim.py \
  --manifest sim2real_runs/20261128_safe_motion_nofall/recording_manifest.json \
  --output-dir sim2real_runs/20261128_safe_motion_nofall/video \
  --profiles nominal,real_sensors_latency,real_combined_sim2real \
  --keep-open-s 2.0
```

### 4. 真机三阶段安全联调流程（强烈建议按 Stage 1 → 2 → 3 顺序上机）

#### 先离线 Dry-Run 检查 100 Hz 指令包、Go2 SDK2 映射与 PiPER `S-V1.9-0` 零偏
```bash
PYTHONPATH=. /home/autodrive/Isaac/env_isaaclab/bin/python sim2real_test/real_robot_test_runner.py \
  --mode dry-run --stage stage1_arm_only
PYTHONPATH=. /home/autodrive/Isaac/env_isaaclab/bin/python sim2real_test/real_robot_test_runner.py \
  --mode dry-run --stage stage2_gentle_hop
PYTHONPATH=. /home/autodrive/Isaac/env_isaaclab/bin/python sim2real_test/real_robot_test_runner.py \
  --mode dry-run --stage stage3_full_motion
```

#### 真机实测（务必挂松弛保护绳 + 备好物理急停遥控，使用 `env_sdk`）
```bash
# 阶段 1：Go2 原地站立 + PiPER 高位挥拍验证（核对零偏与机身净空）
PYTHONPATH=. /home/autodrive/Isaac/env_sdk/bin/python sim2real_test/real_robot_test_runner.py \
  --mode live --stage stage1_arm_only --iface eth0 --can can0 --i-understand-hardware-risk

# 阶段 2：低幅缓冲小跳 + 高位挥拍 + 落地恢复
PYTHONPATH=. /home/autodrive/Isaac/env_sdk/bin/python sim2real_test/real_robot_test_runner.py \
  --mode live --stage stage2_gentle_hop --iface eth0 --can can0 --i-understand-hardware-risk

# 阶段 3：完整起跳-空中高位挥拍-落地直立恢复
PYTHONPATH=. /home/autodrive/Isaac/env_sdk/bin/python sim2real_test/real_robot_test_runner.py \
  --mode live --stage stage3_full_motion --iface eth0 --can can0 --i-understand-hardware-risk
```

## 真机硬件契约与安全守护摘要

- **Unitree Go2 12 电机 SDK2 序**：自动从模型顺序（`FL, FR, RL, RR` hip/thigh/calf）转换为真机 `LowCmd` 电机顺序（`FR 0..2, FL 3..5, RR 6..8, RL 9..11`），含 `CRC().Crc(msg)` 校验；力矩上限 `23.5 Nm`，稳态站立持力 `< 15 Nm`。
- **AgileX PiPER 固件 `S-V1.9-0` 零偏**：自动应用 `q_sdk = q_model - [0, +2°, -2°, 0, 0, 0]` 与 `0.001 deg` 整型 `JointCtrl` 打包；全程处于真机力矩包络 `[30, 32, 25, 12, 12, 8] Nm` 与速度上限 `[3.14, 3.14, 3.14, 3.92, 3.92, 3.92] rad/s` 内部。
- **在线软件安全守护（`RealRobotSafetyGuard`）**：实时检查机身倾角（站立 `>35°` / 腾空 `>55°`）、电机温度（`≥65°C`）、状态超时（`>100 ms`）、站立跟踪偏差（`>28°`）与 `NaN/Inf`；一旦触发或按下 `Ctrl+C`，立即对 Go2 发送纯阻尼停机保护（`kp=0, kd=2.0`）并保持 PiPER 原位锁定。
