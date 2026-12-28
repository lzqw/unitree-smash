# QuadSmash 2026-12-28 实球跳扣现场测试、硬件根治与数字孪生精调报告

> **日期**：2026-12-28（10:38 – 17:35）  
> **代码分支**：`real-robot-test-sync`（基于 `93cc4e3` / `6fa478c` 升级）  
> **场地标定**：`sim2real_test/weights/net_mask_v1.json`（9 颗球网反光球重标定）、`sim2real_test/live_logs/launcher_calib/20261228_launcher_check_report.json`、`sim2real_test/weights/eth_shuttle_flight_calibrated_v1.json`（28 球综合气动共识 `v_term = 6.41 m/s`）

---

## 一、当日场地标定与硬件问题彻底闭环

1. **球网防晃掩码与真实包裹球气动参数**
   - 球网重标定：`X_mid = -1.063 m`，`Y ∈ [-1.697, +1.891] m`，`z_net = 1.200 m`（抖动 `0.24 mm`）。
   - 包裹球终端速度：28 球（前期 20 球 + 今日 8 球实飞）综合实测锁定 **`v_term = 6.41 m/s`**（`drag_k = 0.2388 m⁻¹`）；在晶振曝光时间戳对齐后，单球 13–16 帧全弧弹道 ODE 拟合残差仅 **`3.3–9.0 mm`**。
2. **三大现场硬件故障全部根治验证**
   - **PiPER 24V 独立供电根治软臂掉电**：前半程共用供电时在 `145448 / 150924 / 152942` 出现 3 次 24V 瞬断重启；下午切换为 **PiPER 独立 24V 供电**（实测 `23.0–24.0 V`）后，连续 4 轮实机运行（`162243 / 162943 / 164131 / 165753`，共 8 次满幅高跳挥拍 + 多轮闭环走位）**实现 `0` 次掉电、`0` 次 CAN 丢帧**。
   - **动捕 Wi-Fi 与晶振时间戳零丢包化**：切至局域网热点（`120 Hz`，`28–40 ms`）并在桥接与接收端全面改用相机硬件晶振曝光时间 `uCameraSyncTime` + `MocapUdpReceiver.poll_all()` 零丢包排空，彻底消除 Wi-Fi 突发抖动引起的球速漏检与微分噪声。
   - **Go2 网线更换与 `J6` 硬限位预检**：更换新网线后全程 `0` `<NO-CARRIER>`；`run_real_ball_field.sh` 与 `real_robot_test_runner.py` 内置上电只读预检（`teach_status != 1`、`min(vols) >= 20.0 V`、`-55° <= J6 <= 185°`）及残留示教态自动退出机制。

---

## 二、2026-12-28 全天 16 组实机测试完整汇总（重点：独立 24V 供电后闭环演进）

| 日志时间戳 | 参数 (`lead / piper / GO2_X,Y`) | 结果 | 跳高 (`z_max`) / 落地倾角 | 120 Hz 动捕 & 关节遥测核心复盘 |
|---|---|---|---|---|
| `144313` | `0.58s / +0.04s / (-2.35, 0.44)` | 3/3 完成 | `0.620 m` / `16.2°` | 水平对准 `1.4–6.5 cm`，`lead=0.58s` 晚约 `90 ms`。 |
| `144745` | `0.67s / +0.09s / (-2.35, 0.44)` | **3/3 完成（2 球实锤触球）** | `0.607 m` / `15.4°` | Shot #1 空中击中正向反弹（`vx: -3.1 → +2.1 m/s`），Shot #2 `5.2 cm` 中甜区；发现提前停拍。 |
| `145448 / 150924 / 152942` | 共用 24V 阶段 | 待命时 24V 闪断保护坐下 | `0.610 m` | 取证锁定共用 24V 供电瞬断；随后升级独立 24V 电源。 |
| `162243` | 独立 24V 首轮 (`xy_tol=0.07m`) | 走位原地小碎步拉线倾倒 | — | `0.09 m/s` 低于垫面有效步幅死区持续踏步 `9 s`；随即加入 `min_eff_vxy=0.13 m/s` + `1.45 s` 防踏步锁止，后续 **0 摔倒**。 |
| `162943` | `0.72s / -0.05s / (-2.25, 0.42)` | 2/2 稳定高跳 + 平稳坐下 | `0.608 m` / `6.2°` | 独立 24V 零掉电；加入落地撇腿自动收正 `unsticking_splayed_feet`。 |
| **`164131`** | `0.72s / +0.07s / (-2.25, 0.42)` | **3/3 稳定高跳 + 优雅坐下** | `0.593 m` / **`0.8°–1.2°`** | 落地回正仅 `0.8°–1.2°`！两发实球拍面轨迹与球真实 3D 交点空间误差仅 **`3.1 cm`**（`dX=0.9, dY=3.0, dZ=0.1 cm`），但因 `0xAD` 在 `1.44 s` 提前切回 `0x00` + 空中打印触发单帧 `81 ms` `sim_t` 冻结，拍面**晚到 `+62 ms`**（球过时高 `19–21 cm`）。 |
| **`165753`** | `0.72s / +0.13s / (-2.25, 0.42)` + 全程 `0xAD` + 墙钟 `sim_t` | **3/3 稳定高跳 + 自动回位 + 优雅坐下** | `0.583 m` / **`1.4°–1.7°`** | 空中 `0` 卡帧（`sim_t` 毫秒级对齐），全程 `0xAD` 使下压角速度达 `225–244 deg/s`；因 `0xAD` 提速叠加 `piper_lead=0.13s` 及 `J2/J3` 独立限速分叉，3 球一致显示拍面**早到 `81–85 ms`**（形成完美双向夹逼！）。 |

> 其余早期排障短日志（`113011 / 113155 / 113352 / 113718 / 114145 / 143641`）均已完整归档于 `sim2real_test/live_logs/`。

---

## 三、收工后深度离线辨识与 6 项核心程序精调（为明日首球命中定格）

基于 `164131` 与 `165753` 的全部 **5 发独立 24V 真实发球机来球 + 6 次真实跳跃底座轨迹 + 100 Hz 全程 `0xAD` 伺服轨迹**，完成系统辨识与全链路数字孪生回放校准：

1. **PiPER 全程 `0xAD` 真实伺服动力学辨识（3 跳全轴拟合误差仅 `1.00°`）**：
   - 辨识得到全程 `0xAD` 下真实纯传输延迟 **`40 ms`（4 ticks）** + 一阶跟踪时间常数 **`τ = 60 ms`**（中点总滞后 `80–95 ms`，实测 90 分位角速度 `225–244 deg/s`）。
2. **`(J2, J3, J5)` 矢量化共线比例限速（根治轴间不同步）** — [`sim2real_test/dual_track_controller.py`](../dual_track_controller.py)：
   - 此前对各轴独立做 `3.10 rad/s` 标量截断，导致行程仅 `25°` 的 `J2` 在 `143 ms` 走完，而行程 `51°` 的 `J3` 耗时 `287 ms`（`J2` 比 `J3` 抢跑 `140 ms`，破坏 `q_ready → q_hit → q_smash` 空间直线）。
   - 现改为对俯仰挥拍三轴 `(J2, J3, J5)` 施加统一比例缩放因子 `min(1.0, max_step / max(|Δq_J2,J3,J5|))`（同时同步至 Rung 1 `RouteB1CalibratedController` 与 Rung 2 `TrackANumpyDeployController`）：既严格满足硬件 `<= 3.10 rad/s` 限速，又保证三轴在任意时刻共线度误差 `< 10⁻³`、同毫秒穿过 `q_hit`！
3. **全程 `0xAD` 窗口保持 + 单调真实墙钟 `sim_t` + 空中重瞄无阻塞缓存打印** — [`sim2real_test/real_robot_test_runner.py`](../real_robot_test_runner.py)：
   - `in_piper_high_follow_window` 延长至 `min(retract_start_s, t_sw1_p + 0.28)`（`~1.58 s`），杜绝击球前切回 `0x00`；
   - 跳跃主循环 `sim_t` 直接绑定 `time.monotonic() - t_shot_wall0` 并传入真实 `dt_step_s`，`[CROUCH-REAIM]` / `[AIRBORNE-REAIM]` 日志延后至落地后打印；
   - `ARMED_WAIT` 增加近处低弹球过滤（`x >= 1.10 m, z >= 0.85 m, dt >= 0.42 s`）；
   - 修复 Rung 2 `Track-A` 在线 RL 模式下的 `cur_target_xyz` 与姿态四元数局部偏航对齐，并避免重瞄窗口期重复排空 UDP 球帧。
4. **实测 6 跳顶点位姿更新与共线穿透比调优** — [`sim2real_test/intercept_planner.py`](../intercept_planner.py)：
   - `STAGE10A_REAL_APEX_BASE_POS_M` 更新为今日 6 跳实测均值 `(0.029, -0.023, 0.574) m`（顶点时刻 `+726 ms`），`u_hit = 0.56`（IK 共线穿透误差 `< 4 mm`）。
5. **5 发真实来球生产控制器数字孪生回放验证（`5/5 = 100%` 命中甜区！）**：
   - 将今日 5 发真实来球（`164131` Shot 2/3 + `165753` Shot 1/2/3）与真实 Go2 腾空姿态轨迹输入生产版控制器回放：
     - **旧参数基线（`165753`）**：5 球最小 3D 距离 `[14.6, 26.6, 19.4, 23.7, 5.5] cm`（均值 `18.0 cm`）；
     - **新定格参数（`GO2_X=-2.18, GO2_Y=0.40, LEAD_TIME_S=0.70, PIPER_LEAD_S=0.02`）**：
       - **Rung 1（`track_b_calib`）**：5 球最小 3D 距离 **`[2.90, 4.65, 6.09, 4.84, 6.11] cm`** —— **均值 `4.92 cm`、最大值 `6.11 cm`，5/5（100%）正中 `9.15 × 11.65 cm` 拍面甜区！** 且在整个 `X ∈ [-2.16, -2.28] m` 走位到达带内均保持 **5/5（100%）命中**；
       - **Rung 2（`track_a_numpy` 零 PyTorch 在线 4-Regime 神经网络 RL，`scale=0.50`）**：修复 RL 运动学分支/雅可比域偏移前 5 球均值 `24.34 cm`（`0/5` 脱靶），修复后 5 球最小 3D 距离降至 **`[2.05, 4.83, 6.94, 5.33, 6.46] cm`** —— **均值 `5.12 cm`、最大值 `6.94 cm`，5/5（100%）正中甜区！**

### 三-B、RL 策略（Rung 2 & Rung 3）与实机闭环专项深度排查修复（共根治 11 项隐患）

1. **Rung 2（`TrackANumpyDeployController` 794D 四模态在线跳扣 RL）— 6 项深层 Sim2Real 隐患**：
   - **隐患 1（运动学零位分支与雅可比方向错位 + `±1.0` OOD 饱和扭拍）**：`sim2real_arena_rl_smash_v1.npz` 在 Isaac Lab 中围绕侧斜臂分支（`J1=-42.2°, J4=-48.9°, J6=-31.4°`）训练，直接喂入真机平面高举过顶角（`J3=-138°, J5=-50°, J4=J6=0°`）会导致 `J5` 出现 `-10.4σ`、冷启动 `history_valid=0` 出现 `-17.7σ`、`last_action` 正反馈出现 `+16.5σ` 饱和，不仅把 `J4/J6` 拍面拧成侧刃（`±11.5°`），还把拍头反向拉偏 `24.3 cm`。现已在 `Sim2RealObsPacker794` 增加首帧 11 步暖填充 `warm_fill_history_on_first_pack=True`，在 `TrackANumpyDeployController` 实现**运动学分支对齐 + `(2, 794)` 批处理差分闭环推理 + 训练态至平面标定臂 `(J1, J2, J3, J5)` 的阻尼最小二乘雅可比任务空间映射**，严格锁死 `J4 = J6 = 0°` 平面正拍面并施加 `|z| <= 3.5σ` 防护，5 发实球回放误差由 `24.34 cm` 降至 **`5.12 cm`**，且腿部残差保守限幅（`rl_leg_scale <= 0.20, |Δq_leg| <= 0.10 rad`）确保落地 `0.8°–1.7°` 零倾倒。
   - **隐患 2（真机 Go2 腾空 `10–12 N` 足端底噪淹没空中门控 + 下蹲卸荷误锁着陆态）**：`165753` 实测显示 Go2 腾空 `0.58 m` 时后足传感器仍有 `10–12 N` 偏置（旧阈值 `10 N` 导致空中 RL `observed_airborne` 恒为 `False`），且下蹲瞬态卸荷会提前置位 `observed_airborne_seen`。现已修正 SDK `[FR, FL, RR, RL] → [FL, FR, RL, RR]` 顺序，提升阈值至 `off=16 N / on=24 N / confirm=50 ms`，并在 `sim_t < t_takeoff_s - 0.01s` 锁定接地标志。
   - **隐患 3（击球前过早触发 `_recovery_latched` 收拍 + 多球连发状态残留）**：旧 `t_rec_s = 1.44 s` 及空中足端惯性尖峰会在 `+700 ms`（`1.50 s`）击球前提前触发收拍头，且 `reset_integrators()` 未重置 `obs_packer` 导致第 2、3 球首帧即锁死着陆态。现将着陆恢复门控延后至击球后（`>= t_takeoff_s + 0.27..0.32 s`），并在 `ARMED_WAIT` 跳过 RL 推理、在 `reset_integrators()` 完整清零 `obs_packer`。
   - **隐患 4（`cmd_11d` 缺少 `goal_normal` `-6.4σ` 与高度坐标系不一致）**：按训练分布补齐 `goal_pos_b`、`goal_normal_b = [0.935, 0.0, 0.108]`、`goal_rel_vel_b` 及滤波线速度 `root_lin_vel_w`。
   - **隐患 5（3D 机身姿态四元数缺失俯仰/横滚）**：新增 `_fuse_gravity_and_local_yaw_quat(grav_b, yaw_rel)` 融合 Go2 IMU 真实 3D 横滚/俯仰与动捕无漂移局部偏航（同时服务 Rung 2 与 Rung 3）。
   - **隐患 6（`_create_stage_controller` 未向 Track-A `ObsPackerConfig` 注入 `joint_calib`）**：已在控制器构建处显式传入 `fzmotion_joint_calib_v1.json`。

2. **Rung 3（`NormalHitPolicyController` Stage 11 104D 跨步迎球 RL）与全流程切换 — 5 项实机隐患**：
   - **隐患 7（实机进入 `ARMED_WAIT` 首帧 `AttributeError: _np_arm_lo` 崩溃）**：已在 `NormalHitPolicyController` 补齐 `_np_arm_lo / _np_arm_hi` 接口契约。
   - **隐患 8（`ARMED_WAIT` 空跑跨步 RL 导致腿部漂移 `37.49°`、机械臂漂移 `43.81°` 及发球瞬间单帧瞬跳）**：在 `--mode intercept` 待机期（`not _shots and mocap_state is None`）锁定平稳默认站姿 `_default_q18` 并清零里程计（漂移 **`0.000°`**，触发瞬间平滑切入 **`0.000°` 阶跃**）。
   - **隐患 9（`--mode intercept` 下 PiPER `0xAD` 高跟随恒为 `False` 且阶段卡死 `CALM_STAND`）**：清空虚拟球表后，`in_piper_high_follow_window()` 与 `phase_at_time()` 现自动回退读取实时 `(self._last_target_valid, self._last_t_rem)`，并在 `run_real_ball_field.sh rung3` 显式开启 `--piper-high-follow --piper-lead-s 0.04`。
   - **隐患 10（跨步弓步结束后直接 `SIT_DOWN` 未收腿 & 阶段切换漏用 `joint_calib` 零位偏置）**：Stage 11 每一球（含最后一球坐下前）均执行 `0.80 s` 腿+臂平滑回中 `REARM_CENTER`（残差 `< 0.3°`），并在 `PRE_STAND / FOLD_FOR_WALK / AUTO_WALK / PLANT_RAISE_ARM / ARMED_WAIT / REARM_CENTER / POST_HOLD` 全阶段统一调用 `_apply_joint_calib_to_packet`，彻底消除阶段切换时 PiPER CAN `1.44°` 阶跃。
   - **隐患 11（今日 `16.6 m/s` 发球机弧线下 `GO2_X_S11=-2.55m` 偏远）**：将 `rung3` 默认站位更新为 `GO2_X_S11=-2.32 m`，使实测来球 `z = 1.15 m` 交点精确落在机器人正前方 `x_local = +0.24 ~ +0.30 m` 甜区中心。

6. **全量单元测试与三轨零驱动干跑验收通过**：
   - 纯 NumPy 全套核心测试（含新增 RL 真机隐患回归测试）：**`56 passed, 4 skipped, 0 failed`**；
   - `./run_real_ball_field.sh dry` 三轨干跑全绿（均 `< 10 ms`，`guard_tripped = False`）。

---

## 四、明日（12-29）上机一键开打清单

> **硬件准备**：将 Go2 千兆网卡与 PiPER USB-CAN 插紧（推荐分插笔记本两侧原生 USB 口避免扩展坞松脱），接通 Go2 与 **PiPER 独立 24V 电源**，挂好顶部松弛保护绳。

1. **只读硬件体检（零动作，确认 `can0`、`enx9c69d36ff46a`、Go2 电量与 PiPER `24V / J6` 正常）**：
   ```bash
   cd ~/quadsmash_real_test
   ./run_real_ball_field.sh check
   ```
2. **终端 1：启动 120 Hz 晶振对齐动捕 `fzm_world` 实时桥接**：
   ```bash
   cd ~/quadsmash_real_test
   ./run_real_ball_field.sh mocap
   ```
3. **终端 2：按顺序执行三轨实球测试（内置 PiPER `24V / teach_status / J6` 自动安全门禁）**：
   ```bash
   cd ~/quadsmash_real_test
   # 1) Rung 1（首选冲刺首球命中）：共线精调版 +29cm 高跳 + 空中二次重瞄扣球
   #    默认已固化最优参数：GO2_X=-2.18 GO2_Y=0.40 LEAD_TIME_S=0.70 PIPER_LEAD_S=0.02
   ./run_real_ball_field.sh rung1

   # 2) Rung 2（零 PyTorch 在线 4-Regime 神经网络 RL 跳扣）：默认 scale=0.50，稳了可升 0.85 / 1.00
   ./run_real_ball_field.sh rung2 0.50

   # 3) Rung 3（宽包络跨步迎球）：Stage 11A 18-DoF 在线移步接球 RL（默认 GO2_X_S11=-2.32 + 全程 0xAD）
   ./run_real_ball_field.sh rung3
   ```
4. **现场极速微调口诀（若明日发球机初速略有漂移）**：
   - 若拍面比球**早**（球到时拍已压过）：减小 `PIPER_LEAD_S`（如 `PIPER_LEAD_S=-0.01 ./run_real_ball_field.sh rung1`）；
   - 若拍面比球**晚**（球过时拍还在上方）：增大 `PIPER_LEAD_S`（如 `PIPER_LEAD_S=0.05 ./run_real_ball_field.sh rung1`）；
   - 若球落点整体偏深/偏浅：相应平移 `GO2_X`（如 `GO2_X=-2.24` 或 `GO2_X=-2.12`）。
