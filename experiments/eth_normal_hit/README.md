# 动捕驱动 ETH 风格全身普通击球策略训练工程 (`eth_normal_hit`)

在**复用现有 QuadSmash + Isaac Lab 训练框架且零改动既有跳起扣球策略**的前提下，默认通过无损校准覆写层 [**`assets/Go2_Piper_measured_calibrated.usda`**](./assets/Go2_Piper_measured_calibrated.usda)（由 [`assets/measured_weights.json`](./assets/measured_weights.json) 与 [`assets/build_calibrated_robot_usd.py`](./assets/build_calibrated_robot_usd.py) 一键生成）加载实测版带拓展坞整机模型 **`Go2_Piper_measured.usdc`**（可通过 `--robot-usd with_dock_6061` / `measured_raw` / `with_dock_raw` / `legacy_v4_r3` 或任意 `.usd/.usda/.usdc` 路径一键切换对比），本工程融合了：
1. **新版 `Go2_Piper_measured_calibrated` 运动学、末端法兰/R2 夹具与整机质量惯量标定**：
   - 机械臂底座相对 `Go2/base` 位于实测位置 `(-0.0170, -0.0002, +0.1287) m`（较旧 `v4_r3` 后移 `6.70 cm`、抬高 `5.87 cm`），前向站立击球甜点高度包络同步抬升至 `target_z_range_m = [0.78, 1.30] m`（easy `[0.94, 1.18] m`），早期跑位引导前置偏置同步改为 `0.28 m`；
   - 统一整合全部未测/已测部件质量惯量（后续称重后只需改 `assets/measured_weights.json` 并重跑生成器即可无损刷新）：宇树 Go2 Orin NX 拓展坞（`+0.415 kg` 并入 `Go2/base = 7.692 kg`）、CNC 6061 铝盒 `114.66 cm³` + 螺丝 + 盒内 PiPER 24V DC-DC 稳压板（`0.310 + 0.025 + 0.250 → MountPlate = 0.585 kg`）、实测法兰 `flange_link`（`+0.040 kg → link6 = 0.047 kg`）、AXFORCE80 球拍 + R2 快拆夹具（`0.088 + 0.085 → Racket = 0.173 kg`，同时修正原 `measured.usdc` 中 `flange_link/Collision` 与旧 `Clamp` 的 `8.5 mm` 碰撞重叠，留 `1.0 mm` 净空），整机标称总重 **`21.470 kg`**，配合对称质量 DR `added_mass_kg_range = [-1.0, +1.5] kg`；
   - 16 kHz `FullRacketEnvV4` 物理评测已同步绑定同一 USD 资产并通过 `collision_proxy_corners()` 兼容验证。
2. **ETH Science Robotics 2025 普通击球任务建模**：100 Hz 18-DoF 全身一体控制、6 连击多目标回合（间隔 ~2.0 s）+ 10% 静止待机环境、定时单拍甜点位置/朝向/速度奖励（Table S2）、非对称前瞻 Critic（Table S3）与 N-P3O 硬件约束；
3. **动捕（Mocap）实时球位假设（无主动感知）**：去掉立体相机 FoV 盲区、运动模糊掉检与主动抬头盯球奖励，默认由动捕实时提供高精度 3D 球位与机身场地坐标（支持毫米级噪声与 10 ms 延迟 DR），让 Go2 专注跑位平衡与精准挥拍；
4. **跳起扣球工程（`E2_clean_move_highjump_c5`）的网络与训练核心框架**：
   - `RunningObsNorm` (`±8.0`) + **`LayerNorm + ELU` 统一骨干 `(512, 256, 128)` + 独立解耦 `leg_head (12D)` / `arm_head (6D)`** + `tanh` 有界输出（避免双 Actor 模式平均，同时给腿/臂独立表达容量与初始探索方差）；
   - **`NormalHitTransitionWorldModel`（参考 `CleanTransitionWorldModel`）**：`LayerNorm + SiLU (384×384)` 一步动力学+奖励+辅助状态 `[upright_gz, -ee_target_dist]` 世界模型，配 GPU `TransitionRingBuffer`，在 `wm_loss < 0.30` 门控下提供 `trust_da = 0.025` 信赖域一步想象梯度引导；
   - **击球窗口样本加权**（`t_to_hit ∈ [-0.05, 0.35] s` 加权 `2.5×`，防止长跑动步淹没关键击球帧）；
   - **Smooth-L1 价值损失 + KL 提前停止 + EMA 影子策略 + 独立固定 `DEV_VAL` 零泄漏验证选优**；
   - **Go2 69%-SoC BMS 真实标定护栏**（监测 12 腿电机 `sum(|tau|) > 225 Nm` 持续时长与 28V 总线电流，作为 N-P3O 第 2 路硬约束）。

---

## 1. 观测空间设计（104D 动捕因果 Actor / 132D 特权前瞻 Critic）

### Actor 观测（104D，直接对齐跳起扣球 `extract_causal_obs90` + ETH 目标指令）
- **本体与场地动捕状态 (13D)**：`v_b(3)`, `w_b(3)`, `g_b(3)`, `heading_xy(2)`, `p_court_xy(2)`
- **关节与动作 (54D)**：`q_off(18)`, `qd(18)`, `a_prev(18)`
- **足端触地与实时球拍运动学 (13D)**：`foot_contact(4)`, `rkt_p_b(3)`, `rkt_n_b(3)`, `rkt_v_b(3)`
- **动捕实时球状态与球-拍相对量 (13D)**：`ball_p_b(3)`, `ball_v_b(3)`, `ball_present(1)`, `(ball_p - rkt_p)_b(3)`, `(ball_v - rkt_v)_b(3)`
- **因果 RK4 截击指令 (11D)**：`cmd_pos_rel_b = (p*_EE - p_EE)_b(3)`, `cmd_normal_b(3)`, `cmd_vel_b(3)`, `t_to_hit(1)`, `target_valid(1)`

### Critic 观测（132D = 104D 无噪声版 + 28D 特权与前瞻 MDP 信息）
- 球拍场地系精确状态 `p/v/n (9D)` + 域随机化参数 `(5D)` + 前瞻发球倒计时 `t_hidden, t_hidden_next (2D)` + 下一拍指令 `cmd_next (9D)` + `targets_remaining (1D)` + `T_active, T_next_active (2D)`。

---

## 2. 奖励函数与 4 路 N-P3O 硬件约束（[rewards.py](./rewards.py)）

- **ETH 核心任务与正则**：`t_k = T` 脉冲位置（`64.0`）/法向（`12.0`）/3D 速度（`12.0`）奖、面向球网、无目标静止站姿（Eq. S8）、腿/臂分离力矩与加速度正则、防跺脚 `impact_z`（Eq. S7）、触地碰撞与软限位。
- **Go2 自定义塑形（`go2_mocap_ppo_wm` 默认开启，`eth_mocap_np3o` 全关）**：随课程 `difficulty: 0 → 1` 自动退火至 0 的跑位趋近进度与击球前 0.25 s 球拍廊道引导、ETH Eq. S10 偏转质量奖、回中、满载站高保持、**平直机身防倾仰**（无需抬头盯球）、摆动腿净空、后腿防拖拽、小腿防锁死与网前护栏。
- **4 路 N-P3O 约束**：
  1. `arm_current`：PiPER 24V 总线电流 `≤ 8 A`（ETH Eq. 3–4）
  2. `leg_bms`：Go2 28V 总线电流 `≤ 42 A` 与 12 电机 `sum(|tau|) > 225 Nm` 持续 `≤ 30 ms`（69%-SoC BMS 防掉电）
  3. `joint_limits`：关节限位裕度 + 小腿 `q_calf ≤ -1.18 rad` 防直腿锁死
  4. `net_safety`：机身严格留在己方半场 `x_base ≤ 1.08 m`（球网 `x = 1.50 m`）

---

## 3. 预设配置与启动命令

| 预设 | 说明 | 配置文件 |
| :--- | :--- | :--- |
| **`go2_mocap_ppo_wm`（推荐默认）** | 动捕 + 扣球风格 LayerNorm 解耦腿/臂头 + N-P3O + SuperMimic 一步 WM + EMA + DEV_VAL + 课程 | [`configs/go2_mocap_ppo_wm.json`](./configs/go2_mocap_ppo_wm.json) |
| `eth_mocap_np3o` | 纯 ETH 原版奖励与 N-P3O（动捕球位，无 WM、无自定义塑形） | [`configs/eth_mocap_np3o.json`](./configs/eth_mocap_np3o.json) |
| `go2_mocap_ppo_only` | 无 WM、无 N-P3O 的轻量纯 PPO 消融基线 | [`configs/go2_mocap_ppo_only.json`](./configs/go2_mocap_ppo_only.json) |

### 常用命令
```bash
# 1) 运行纯 CPU 单元测试（无需启动仿真，不训练）
/home/autodrive/Isaac/env_isaaclab/bin/python -m pytest -v \
  /home/autodrive/LZQW/experiments/eth_normal_hit/tests/test_eth_normal_hit_cpu.py

# 2) 校验最终配置解析（Dry-Run，不启动 Isaac Sim）
/home/autodrive/Isaac/env_isaaclab/bin/python \
  /home/autodrive/LZQW/experiments/eth_normal_hit/train_eth_normal_hit.py \
  --preset go2_mocap_ppo_wm --output /tmp/eth_cfg_check --dry-run-config

# 3) 正式启动训练（RTX 5080 16GB 推荐）
/home/autodrive/LZQW/experiments/eth_normal_hit/run_train.sh go2_mocap_ppo_wm go2_mocap_run1

# 4) 断点续训 / 1 kHz 物理精调
/home/autodrive/LZQW/experiments/eth_normal_hit/run_train.sh go2_mocap_ppo_wm go2_mocap_run1 \
  --resume /home/autodrive/LZQW/experiments/eth_normal_hit/runs/go2_mocap_run1/latest.pt

# 5) 训后评测（全场 7x7 网格 / 步态自适应 / 锁定 16 kHz 真实球拍过网）
CKPT=/home/autodrive/LZQW/experiments/eth_normal_hit/runs/go2_mocap_run1/best.pt
/home/autodrive/LZQW/experiments/eth_normal_hit/run_eval.sh "$CKPT" court_grid
/home/autodrive/LZQW/experiments/eth_normal_hit/run_eval.sh "$CKPT" gait_sweep
/home/autodrive/LZQW/experiments/eth_normal_hit/run_eval.sh "$CKPT" physx16khz
```
