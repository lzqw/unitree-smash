# 测试工程 6（Test Eng 6A–6E）真机测试与 Sim2Real 辨识全景执行手册

> **适用平台**：Unitree Go2 EDU (`21.470 kg` 满载实测标定) + Orin NX 拓展坞 + 6061 铝盒/24V DC-DC + AgileX PiPER (`S-V1.9-0`) + R2.1 快拆球拍 (`AXFORCE80`)  
> **前置代码要求**：笔记本侧 100% 纯 NumPy（无需 PyTorch/GPU，除 Track-A 在线推理外），默认均为 `--mode dry-run`，所有实机驱动均受多通道急停（键盘 `SPACE` / `ESC` / `Ctrl+C` + Go2 遥控器 `L2+B` / `L1+L2` / `Start`）与 PiPER 退出主动位置锁死保护。

---

## 一、真机测试总览：为什么必须按 `6A → 6B → 6C → 6D → 6E` 顺序推进？

| 阶段 | 测试工程名称 | 风险等级 | 解决的核心 Sim2Real / IROS 缺口 | 实测日志去向（如何闭环） |
| :--- | :--- | :---: | :--- | :--- |
| **6A** *(立即执行)* | **PiPER 机械臂时延根因诊断** (`piper_latency_diag`) | **极低**（Go2 断电不动） | 彻底拆解真机 `J2` `211–230 ms` 滞后是由 ①CAN 延迟、②固件 EEPROM 限速/限加（`0x473`/`0x47C`）、③每拍重发 `MotionCtrl_2`、④上位机 `0.24 s` smoothstep 双重规划、⑤多关节同步、⑥球拍惯量，还是 `0xAD` 高跟随 / `MOVE_CPV (0x05)` 可直接提速造成！ | 自动生成 `_report.md` & 给出 exact `--piper-lead-s`；决定是否立刻修复 `real_robot_test_runner.py` 派发方式并更新 `PiperPosServoConfig` |
| **6B** *(静态安全)* | **整机静态 CoM、传感器噪声与动捕时钟同步标定** (`static_com_sensor_clock`) | **低**（三姿静站） | 核验 `21.470 kg` 实机 `45F/55R` 倒置质心与后小腿 `11–12.5 Nm` 承载（`STAND_READY` / 半蹲 / 高举拍 × 45 s）；测量 IMU/编码器白噪声与 AR(1) 漂移相关时间 $T_{\text{corr}}$；验收动捕/视觉 UDP 时钟同步残差 $\le 2\text{ ms}$ | 直接写入 `sim2real_noise_dr.py` 噪声分布与 `Go2_Piper_measured_calibrated.usda` CoM 复核 |
| **6C** *(腿部与起跳)* | **6C-1 Go2 腿部执行器辨识（含 `eth_normal_hit` 站立净空检）+ 6C-2 起跳软斜坡/足底力门控收腿/机械臂提前量联合验收** | **中**（先悬空后落地斜跳） | ① 悬空 + 落地辨识 `50–60 ms` 腿部滞后、`0.53–0.62×` 摆幅衰减、库仑/粘性摩擦及 `eth_normal_hit` 上机前 `Kp=42` 净空（后小腿 `<15 Nm`、`sum12 < 160 Nm`、抬脚 `≥5 cm`）；② 实测 `track_b_calib`（**210 ms / 6A 实测提前量** + **25 ms 软起跳斜坡**消 `<15 ms` 堵转跳闸 + **足底力门控收腿**消 `-38.7 Nm` 刹车峰），验证空中最高点真 0g 满展扣杀！ | 自动运行 `verify_takeoff_log` 验收 4 项硬指标；为 Step 29 GPU 仿真微调补齐精确腿部执行器参数 |
| **6D** *(零跳风险实球)* | **6D-1 羽毛球真实气动阻力 & 动捕延迟/丢包辨识 + 6D-2 静态拍球接触与 R2.1 拍杆鞭打辨识** | **低**（6D-1 整机断电；6D-2 站立挥拍不起跳） | ① 30–50 球自由飞行标定实球批次 `alpha_drag` / `v_terminal` 及真实 UDP 延迟/连续丢帧分布；② 30–60 次站立实击严格解耦辨识 $e_n$、$\mu_t$ 与 R2.1 675 mm 碳素拍杆鞭打角 $\Delta\theta_{\text{whip}}$（不污染刚体 `Body WM`） | 直接写入 `intercept_planner.py` 气动阻力参数、`sim2real_noise_dr.py` 感知丢包参数及 Step 29 拍球接触层 |
| **6E** *(真机带球闭环)* | **Stage A0 悬停假球 5 连跳门控 → Zone A/B/C1 实球交错 A-B-A 评测 + 3–5D 低维在线校准 + `FIXED128` 事后配准** | **中高**（必须过 6A–6D & A0 门控） | ① **Stage A0** 悬停软球 5 连跳验收（甜区 `≤15 mm`、时序 `≤8 ms`、零摔倒、BMS `>230 Nm ≤30 ms`）；② Zone A 实球 BO 校准 `dt_swing/dx/dz/pitch/yaw`；③ Zone A/B/C1 交错 A-B-A 评测 + 出球前 150 ms 事后配准 `FIXED128` 6 级 CSSR 漏斗表 | 直接产出 IROS 论文真机主表、6 级漏斗图与 A-B-A 消融对照证据 |

---

## 二、测试工程 6A：PiPER 机械臂时延根因测试（今天立刻就能跑！）

### 2.1 现场准备
1. **Go2 保持断电或平趴在胶垫上（绝不启动 Go2 DDS）**；确保 PiPER 周围半径 `≥ 0.9 m` 无人员/障碍物，特别是上方高度 `≥ 1.8 m` 净空。
2. 确认 CAN 接口已拉起（`ip link show can0` 为 `UP`，`1000000 bps`），PiPER 供电正常且已装上 **R2.1 + AXFORCE80 球拍**。
3. 记住急停热键：运行期间随时按 **`SPACE` / `ESC` / `Ctrl+C`**，脚本会立刻将 PiPER 主动锁死在当前角度（15% 速度，不会掉臂）。

### 2.2 分步命令（按序执行）
```bash
# 第 1 步：只读 CAN + 固件 EEPROM 体检（零运动！读取 0x473 max_spd / 0x47C max_acc / 碰撞等级 / 400Hz CAN 刷新率）
bash sim2real_test/run_test_eng6a_piper_latency.sh probe

# 第 2 步：带拍运行 L1-L6 标准模式根因测试（约 3 分钟，完成后自动打印 6 因素毫秒归因表！）
bash sim2real_test/run_test_eng6a_piper_latency.sh live --racket-state with_racket

# 第 3 步（强烈推荐！）：开启 5° 微幅金丝雀门控，加测 MOVE_J+0xAD 高跟随模式 & MOVE_CPV(0x05) 能否把 220ms 砍到 <60ms！
bash sim2real_test/run_test_eng6a_piper_latency.sh live-advanced --subtests L5 --racket-state with_racket

# 第 4 步（可选，5 秒快拆球拍后）：空载复测 L3/L6，精确分离 R2.1+AXFORCE80 球拍惯量带来的毫秒惩罚
bash sim2real_test/run_test_eng6a_piper_latency.sh live --subtests L3,L6 --racket-state no_racket

# 第 5 步（若跑了第 4 步）：联合对比带拍 vs 空载
PYTHONPATH=. .venv/bin/python sim2real_test/analyze_piper_latency_diag.py \
  --npz sim2real_test/live_logs/piper_latency_diag/<带拍.npz> \
  --compare-no-racket sim2real_test/live_logs/piper_latency_diag/<空载.npz>
```

### 2.3 如何读懂 6A 自动报告（决定后续代码改法）
- **看 `EEPROM max_spd / max_acc`**：若 `max_acc` 锁在 `≤ 5.0 rad/s²` 且 `L3` 中 `t_onset ≈ 8–20 ms` 而 `t_65%` 随步幅从 `5°` 到 `36°` 暴涨，说明核心瓶颈是固件内部 `MOVE_J` 规划器限加/限速。
- **看 `MotionCtrl_2` 惩罚 (`V2a - V2b`)**：若 `≥ 10 ms`，立即修改 `real_robot_test_runner.py` 仅在模式/速度变更时发 `MotionCtrl_2`，不再每 10 ms 重复发送 `0x151`。
- **看双重规划惩罚 (`V4a - V4e`)**：若 `≥ 25 ms`，挥拍段改用直接目标/超前目标下发，不再叠加 `0.24 s` 上位机 smoothstep。
- **看 `0xAD` 高跟随 / `MOVE_CPV (0x05)` 提速**：若在 `5°` 金丝雀零过冲前提下把 `25°` 延迟砍掉 `≥ 50 ms`，将直接彻底消除机械臂 220 ms 滞后瓶颈！否则直接采用报告末尾给出的 `--piper-lead-s` 进入 **6C-2**。

---

## 三、测试工程 6B：整机静态 CoM、传感器噪声与动捕时钟同步

```bash
# 需清空胶垫并系好松弛安全绳；若动捕/视觉尚未开流，可加 --udp-port 0 先做纯静态 CoM+噪声标定
bash sim2real_test/run_test_eng6b_static_and_leg_sysid.sh static-live
```
- **通过门槛**：
  1. `STAND_READY` 前后载重比落入 `40–50% F / 50–60% R`（复核 `21.470 kg` 模型 `45F/55R`）；
  2. 若接入动捕/视觉 UDP，`clock_sync.max_abs_residual_ms <= 2.0 ms`。

---

## 四、测试工程 6C：Go2 腿部执行器辨识 + `track_b_calib` 起跳/提前量联合验收

### 4.1 6C-1：Go2 腿部执行器 SysID & `eth_normal_hit` 上机前双检
```bash
# 强烈建议先悬空（四足离地安全支架）测纯执行器带宽、滞后与库仑/粘性摩擦：
bash sim2real_test/run_test_eng6b_static_and_leg_sysid.sh leg-suspended

# 再落地胶垫（松弛安全绳）测小幅深蹲 + eth_normal_hit Kp=28/35/42 站立与净空门控：
bash sim2real_test/run_test_eng6b_static_and_leg_sysid.sh leg-grounded
```
- **`eth_normal_hit` 上机前置硬指标**（`Kp = 42`）：后小腿静/动均值 `< 15 Nm`、`sum12 < 160 Nm`、等效抬脚行程 `≥ 5.0 cm`。

### 4.2 6C-2：`track_b_calib`（机械臂提前量 + 25 ms 软起跳 + 足底力收腿）真机跳扣验收
将 `<LEAD_S>` 替换为 **6A 报告推荐值**（当前标称 `0.21`）：
```bash
# 按 10A -> 10B -> 10C 顺序逐级验收，结束后自动打印 BMS / 刹车消除 / 最高点挥拍对齐报告！
bash sim2real_test/run_test_eng6c_takeoff_and_piper_lead.sh stage10a_adv_highz_smash 0.21
bash sim2real_test/run_test_eng6c_takeoff_and_piper_lead.sh stage10b_oblique_left_smash 0.21
bash sim2real_test/run_test_eng6c_takeoff_and_piper_lead.sh stage10c_oblique_back_highz 0.21
```
- **通过门槛**（`verify_takeoff_log` 自动判分）：
  1. `bms_gt230nm_total_ms <= 30 ms` 且 `peak_sum12_nm < 255 Nm`（软斜坡生效，彻底远离 `<15 ms` 堵转红线）；
  2. `pre_liftoff_min_calf_tau_nm > -15 Nm`（彻底消除旧版 `-38.7 Nm` 提前收腿刹车！）；
  3. `airborne_duration_s >= 0.40 s` 且 `|piper_smash_vs_apex_err_ms| <= 45 ms`（空中最高点满展扣杀！）。

---

## 五、测试工程 6D：羽毛球气动阻力、感知延迟丢包 & 拍球接触/鞭打辨识

```bash
# 6D-1（整机断电！）：打开动捕/视觉 UDP 推流到 15001，发球机连发 35 颗自由飞行羽毛球
bash sim2real_test/run_test_eng6d_ball_and_contact_sysid.sh ball-live yonex_as50_new

# 6D-2（站立不起跳，零摔倒风险！）：用 stage1_arm_only 接发球机低高度球 30-50 拍，自动记录 v3 FK+球速遥测
bash sim2real_test/run_test_eng6d_ball_and_contact_sysid.sh contact-stationary-live

# 离线解耦拟合 e_n, mu_t 与 R2.1 碳素拍杆鞭打角 Delta_theta_whip：
bash sim2real_test/run_test_eng6d_ball_and_contact_sysid.sh analyze-contact sim2real_test/live_logs/*stage1_arm_only*.npz
```

---

## 六、测试工程 6E：Stage A0 悬停假球门控 → Zone A/B/C1 实球校准与 `FIXED128` 配准

```bash
# 1. Stage A0：软悬吊假球/虚拟靶连跑 5 次（使用 6C-2 验收通过的提前量），全部通过门控才允许实球发球！
bash sim2real_test/run_test_eng6e_virtual_and_real_ball.sh stage-a0-live 0.21
bash sim2real_test/run_test_eng6e_virtual_and_real_ball.sh check-a0 sim2real_test/live_logs/<最近5次StageA0.npz>

# 2. Zone A / B / C1 实球交错 A-B-A 评测（支持 Track-B 保底线与 Track-A Step 29 主线同框对比）：
bash sim2real_test/run_test_eng6e_virtual_and_real_ball.sh ball-live ZoneA track_b_calib --piper-lead-s 0.21 --calib-json calib_zoneA.json
bash sim2real_test/run_test_eng6e_virtual_and_real_ball.sh ball-live ZoneA track_a --policy-ckpt <step29_ckpt.pt> --calib-json calib_zoneA.json

# 3. 3-5D 低维物理残差 BO 校准 & 事后 FIXED128 6 级 CSSR 漏斗出表：
PYTHONPATH=. .venv/bin/python sim2real_test/real_calib_and_registration.py suggest-calib --trials-jsonl zoneA_trials.jsonl --out-calib-json calib_zoneA.json
PYTHONPATH=. .venv/bin/python sim2real_test/real_calib_and_registration.py register-aba --shots-jsonl real_aba_shots.jsonl
```

---

## 七、真机数据如何反哺 Sim2Real 微调闭环？
1. **6A + 6B + 6C 实机 `.npz` 归档进 `sim2real_test/live_logs/` 后**，直接重跑：
   ```bash
   python sim2real_test/sysid_piper_and_sensors.py
   ```
   刷新 `experiments/E2_clean_move_highjump_c5/actuator_models/sysid_calibrated_params_v1.json`。
2. **用 6D 测出的实球 `drag_k`、`v_terminal`、UDP 丢包分布和 `(e_n, mu_t, whip)`** 更新 `sim2real_noise_dr.py` 与 `intercept_planner.py`。
3. **上 GPU 运行已就绪的硬件对齐评测与微调管线**：
   - `experiments/E2_clean_move_highjump_c5/eval_hw_calibrated_v1.py`（Step 28 零更新硬件保真基线评测）
   - `experiments/E2_clean_move_highjump_c5/step29_sim2real_hw_finetune_16khz_ppo.py`（Critic Warm-up + 相位门控 KL + N-P3O 4 通道约束 + R0/R1/R2 8 阶段课程微调）
4. 将微调出的 Step 29 权重带回真机，在 **6E** 中与 Track-B 与未微调 Step 28 做交错 A-B-A 评测，直接产出 IROS 论文真机主表！
