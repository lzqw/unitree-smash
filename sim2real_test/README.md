# QuadSmash (Go2 + PiPER + Racket) 真机 Sim-to-Real 测试工程

本工程位于独立 Git Worktree（`unitree_smash_sim2real_test`，分支 `feat/sim2real-full-cycle-test`），**无需重新训练**，直接复用现有实验目录中的预训练权重，验证完整实验对象（**Unitree Go2 12-DoF 四足 + 标准 AgileX PiPER 6-DoF 机械臂 + 羽毛球拍**）执行 **“起跳 → 空中挥拍击球 → 落地缓冲与稳定恢复”** 全流程的真机 Sim-to-Real 迁移表现，并在 **Isaac Sim 6.0.1 有头模式（Headed GUI + RTX 视口）** 中可视化回放与录制效果视频。

---

## 工程结构

```text
sim2real_test/
├── checkpoint_registry.py     # 自动发现并 SHA256 校验现有预训练权重与测试工况（零训练）
├── hardware_contract.py       # Unitree Go2 SDK2 (12轴) 与 AgileX PiPER S-V1.9-0 (6轴零偏) 映射、打包与安全限幅审计
├── domain_gap.py              # 4 级 Sim-to-Real 现实差距压力工况（传感噪声、10ms 延迟、摩擦/质量/PD 偏移、落地扰动）与阶段划分
├── policy_runtime.py          # 100 Hz 因果部署推理封装（Approach/Recovery 权重组合、因果恢复门控、CPU/CUDA 实时延迟基准）
├── gpu_queue_guard.py         # GPU 队末排队守护（检查 nvidia-smi 利用率/显存、前置任务进程、锁文件与外部队列）
├── run_sim2real_suite.py      # Isaac Lab 5.1 PhysX 全流程物理评估 + 真机数据包 Dry-Run + 动画 USD 与遥测导出
├── record_headed_isaac_sim.py # Isaac Sim 6.0.1 有头模式 (headless=False) RTX 视口播放与 H.264 效果视频录制
├── run_pipeline.sh            # 一键全流程入口脚本（单测 → GPU 队末排队 → PhysX 压测 → 有头 GUI 录屏）
└── tests/                     # 纯 CPU 单元测试与硬件契约回归套件
```

## 为什么采用 Isaac Lab 5.1 (PhysX) + Isaac Sim 6.0.1 (有头 RTX) 双阶段架构？

本机搭载 **RTX 5080 (Blackwell, sm_120)** 与 **595 系列驱动**：
- `env_isaaclab`（Isaac Sim 5.1.0 + Isaac Lab 0.47.2）负责无头 GPU PhysX 16 kHz 高精度物理仿真与策略闭环（Sim 5.1 的 RTX SceneDB 在 Blackwell + 595 驱动上开窗会触发已知启动崩溃）；
- `env_isaacsim_gui`（Isaac Sim 6.0.1）修复了 Blackwell RTX 崩溃，用于真正打开 **有头 Isaac Sim GUI 窗口（`headless=False`）**，加载精确记录的 28 刚体 + 羽毛球 + 球网 + 球场 USD 场景，实时播放完整动作并直接从 RTX 视口采集 H.264 视频（不插值、不伪造轨迹）。

## 快速使用

### 1. 仅运行纯 CPU 单元测试与硬件契约校验（0% GPU 占用）
```bash
cd /home/autodrive/LZQW/unitree_smash_sim2real_test
PYTHONPATH=. /home/autodrive/Isaac/env_isaaclab/bin/python -m pytest -v sim2real_test/tests
```

### 2. 检查当前 GPU 排队状态
```bash
PYTHONPATH=. /home/autodrive/Isaac/env_isaaclab/bin/python -m sim2real_test.gpu_queue_guard
```

### 3. 一键排在队末运行全流程（PhysX 压测 + 有头 Isaac Sim 6 录屏）
```bash
bash sim2real_test/run_pipeline.sh
```

可选环境变量：
- `PRESET=ppo01_full_cycle`（默认）或 `dyna_weaktail_mod`、`dyna_weaktail_plus_h8d`、`v14a_plus_ppo01_recovery`、`native_g07_frozen`
- `NUM_CASES=8`（低显存友好，单进程小批量）
- `WAIT_GPU=1`（默认等待队末 GPU 闲置后执行）
- `KEEP_OPEN_S=3.0`（录完后保持有头窗口可见的秒数）

## Sim-to-Real 评估维度

1. **实时部署算力**：单机器人 100 Hz 推理延迟（CPU / CUDA P50、P95、P99 vs `10.0 ms` 预算）。
2. **全流程三阶段闭环**：
   - **起跳阶段**：离地时刻、最大高度、质心净升高、四足全离地滞空时长；
   - **空中挥拍阶段**：拍头速度、合格空中拍线触球、出球速度、过网余量、目标区落点；
   - **落地恢复阶段**：因果恢复门控切换、首次着地、零机身触地判定、严格/放松连续稳定恢复时长、终态机身倾角与 `Complete5`。
3. **四级现实差距工况**：`nominal` → `real_sensors_latency`（IMU/编码器/球追踪噪声 + 10 ms 延迟）→ `real_dynamics_mismatch`（摩擦下降、+4% 质量、PD 刚度/阻尼漂移、95% 执行器出力、落地侧向冲量）→ `real_combined_sim2real`（综合真机扰动）。
4. **真机硬件安全审计**：Unitree Go2 12 电机 SDK2 序映射与 `23.5 Nm` 饱和度审计；AgileX PiPER 固件 `S-V1.9-0` 零偏转换（`q_sdk = q_model - [0, +2°, -2°, 0, 0, 0]`）、mdeg CAN 帧打包与真机力矩/速度包络风险标记。
