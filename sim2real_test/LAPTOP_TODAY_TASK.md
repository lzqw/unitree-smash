# 2026-12-08 真机实测任务单（测试工程 6A–6E：机械臂时延根因 + Sim2Real 本体辨识 + 起跳对齐验收）

> **致笔记本端 Antigravity（`lzqw-Inspiron-7591` / `~/quadsmash_real_test`）**：
> 本文件为**今日最新真机实测总任务单**（无动捕模式，覆盖 **Test Eng 6A → 6B → 6C-1 → 6C-2 → 6E-Stage A0**）。完整技术细节见 [TEST_ENG6_REAL_ROBOT_FIELD_GUIDE.md](./TEST_ENG6_REAL_ROBOT_FIELD_GUIDE.md) 及历史差异报告 [SIM2REAL_FULL_REPORT.md](./SIM2REAL_FULL_REPORT.md)。
>
> **铁律（每一步都必须遵守）**：
> 1. **严禁未经操作员口头/文字确认场地净空、保护绳与急停遥控器就位即下发任何 `--mode live` 电机驱动命令！**
> 2. **每跑完一个子阶段，你必须主动读取刚生成的 `_report.md` / `_report.json` / `_summary.json` 并向操作员汇报实测数字 + 询问肉眼观察到的真机表现（异响、过冲、抖动、拖脚、落地稳不稳、拍面到达最高点时机），两项全部核实正常后才允许进入下一步！**
> 3. **严禁**安装 apt `cyclonedds-dev` / `libddsc0t64`，**严禁**给 `enx9c69d36ff46a` 设默认网关，**严禁**对 PiPER 发送标零指令（`set_zero`）。

---

## 0. 同步后首次本机离线自检（零硬件风险，先跑一遍！）

```bash
cd ~/quadsmash_real_test
PYTHONPATH=. .venv/bin/python -m pytest -q sim2real_test/tests/test_test_eng6_and_sim2real_pipeline.py
bash sim2real_test/run_test_eng6a_piper_latency.sh dry-run --repeats 1 --l1-duration-s 0.3 --output-dir /tmp/check_6a
rm -rf /tmp/check_6a
```
- **放行条件**：上述测试全部 `PASSED`（注意笔记本 `.venv` 无 PyTorch，涉及 Torch 的 2 条测试会自动 `skipped`，其余纯 NumPy 测试必须 100% PASS）。

---

## 1. 上机前硬件只读体检（Step 0）

```bash
cd ~/quadsmash_real_test
./bringup_can0.sh      # 拉起 can0 @ 1 Mbps（每次重启或重插 USB-CAN 后必跑）
./run_probe.sh         # 若此时只跑 6A 且 Go2 断电，可跳过此行，直接跑 6A probe！
```

### 电量排程规则（不必全部满电！）
- **6A（机械臂时延）**：Go2 不上电/不驱动，PiPER 由 24V DC-DC 供电，电量 **`≥ 35%`**（确认 `bus_vol_v ≥ 23.0 V`）即可。
- **6B（三姿静站）& 6C-1（腿部 SysID）**：低功率慢速动作，电量 **`≥ 40%`** 即可。
- **6C-2（`Stage 10A/B/C` 爆发起跳）& 6E-Stage A0（5 连跳）**：**首测建议 `≥ 80%`**；验证稳定后刻意在 **`65%–70%` 复测 1 跳**检验 BMS 护栏；**严禁 `< 55%` 做爆发起跳！**

---

## 2. 阶段 6A：PiPER 机械臂时延根因测试（最高优先级 · 零 Go2 风险）

> **目的**：彻底查明实机 `J2` 出现 `211–230 ms` 滞后的真实物理/固件/软件根因（①CAN 传输、②固件 EEPROM `0x473/0x47C` 限速限加、③每 10 ms 重发 `MotionCtrl_2`、④上位机 `0.24 s` smoothstep 双重规划、⑤4 关节联动同步、⑥球拍惯量，以及 `0xAD` 高跟随 / `MOVE_CPV 0x05` 能否直接降到 `< 60 ms`）。

### 场地与安全确认（操作员确认后再执行）
- [ ] Go2 保持**断电或平趴**（6A 全程绝不碰 Go2 DDS）；
- [ ] PiPER 上方 `≥ 1.8 m`、四周半径 `≥ 0.9 m` 无人员/灯具/线缆阻挡；R2.1 + AXFORCE80 球拍锁紧；
- [ ] 操作员手指悬停在键盘 **`SPACE / ESC / Ctrl+C`** 上（按任意键立刻 15% 速度主动锁位，不掉臂）。

### 分步执行命令
```bash
# 6A-1：只读固件 EEPROM + 400 Hz CAN RX 体检（绝对零运动！）
bash sim2real_test/run_test_eng6a_piper_latency.sh probe

# 6A-2：带拍运行 L1-L6 标准 MOVE_J 完整根因扫描（约 3 分钟，结束自动出 6 因素毫秒归因表！）
bash sim2real_test/run_test_eng6a_piper_latency.sh live --racket-state with_racket

# 6A-3（强烈推荐！）：开启 5° 微步金丝雀门控，加测 MOVE_J+0xAD 高跟随 & MOVE_CPV(0x05)
# 注意：脚本强制先做 5° 微动金丝雀测试，若报错或过冲 > 3.5° 会自动熔断跳过 25° 测试！
bash sim2real_test/run_test_eng6a_piper_latency.sh live-advanced --subtests L5 --racket-state with_racket

# 6A-4（可选，5 秒快拆球拍后）：空载测 L3+L6，精准剥离球拍惯量毫秒惩罚
bash sim2real_test/run_test_eng6a_piper_latency.sh live --subtests L3,L6 --racket-state no_racket
```

### ⚠️ 6A 必做「真机表现核实」清单（Antigravity 逐条读日志并向操作员确认）
1. **读 `probe` 输出**：记录并高亮汇报 `firmware_version`、EEPROM `motor_max_spd_rad_s`（`0x473`）、`motor_max_acc_rad_s2`（`0x47C`，重点看是否锁在 `≤ 5.0 rad/s²`！）、`collision_protection_level`、`effective_joint_rx_hz`。
2. **读 `6A-2` 自动生成的 `_report.md`**：重点核实并汇报以下 6 个数字：
   - `pure_deadtime_ms`（纯通信+起步死区）
   - `amplitude_scaling_5_to_36deg_ms`（步幅非线性增长）与 `V3_j2_step_36deg` 的 `peak_dq / peak_ddq / peak_effort`
   - `motionctrl2_every_tick_penalty_ms`（`V2a - V2b`：每拍发 `0x151` 是否拖慢！）
   - `host_smoothstep_double_plan_penalty_ms`（`V4a - V4e`：双重规划拖慢多少 ms！）
   - `multijoint_sync_penalty_ms` & `gravity_asymmetry_ms`
   - `recommended_piper_lead_s`（给下一步 **6C-2** 用的实测提前量！）
3. **核实真机肉眼观感**：询问操作员在 `L2–L6`（尤其是 `6A-3` 的 `0xAD` / `MOVE_CPV`）中机械臂动作是否顺滑、有无剧烈顿挫/异响/明显回弹过冲、驱动器温度是否 `< 55°C`、有无碰撞报警。

---

## 3. 阶段 6B：整机静态 CoM、四小腿静载与传感器噪声标定（无动捕加 `--udp-port 0`）

> **前提**：Go2 接好 `enx9c69d36ff46a` 且 `./run_probe.sh` 确认电机温度 `< 50°C`、电量 `≥ 40%`；胶垫清空、挂松弛保护绳、手持 Go2 遥控器。

```bash
bash sim2real_test/run_test_eng6b_static_and_leg_sysid.sh static-live --udp-port 0
```
*(依次温和保持 `STAND_READY`、`HALF_CROUCH_PRE_TAKEOFF`、`HIGH_SWING_HOLD` 各 45 s，结束自动温和坐下。)*

### ⚠️ 6B 必做「真机表现核实」清单
1. 读 `sim2real_test/live_logs/test_eng6_sysid/*_test_eng6b_static_live_report.json`：
   - `STAND_READY` 的 `weight_split_front_rear_pct` 是否稳定在 `40–50% F / 50–60% R`（复核 `21.470 kg` 模型 `45F/55R`）；
   - `calf_tau_mean_FL_FR_RL_RR_nm`（核对后小腿 `RL/RR` 是否确实 `~11–12.5 Nm` ≈ 前小腿 `2×`）；
   - `pitch_deg_mean_std` 与 IMU/编码器噪声 std 及 `tcorr`。
2. 肉眼核实：高举拍保持姿态（`HIGH_SWING_HOLD`）下机身有无明显前倾或晃动、电机有无高频啸叫。

---

## 4. 阶段 6C-1：Go2 腿部执行器频响/摩擦辨识 + `eth_normal_hit` 净空双检

```bash
# 方式 A（强烈建议先跑！需把 Go2 安全悬空架起，四足完全离地）：测纯电机相移、衰减与库仑/粘性摩擦
bash sim2real_test/run_test_eng6b_static_and_leg_sysid.sh leg-suspended

# 方式 B（落地防滑胶垫 + 松弛安全绳）：测 Kp=28/35/42 小幅深蹲 + eth_normal_hit 上机前门控
bash sim2real_test/run_test_eng6b_static_and_leg_sysid.sh leg-grounded
```

### ⚠️ 6C-1 必做「真机表现核实」清单
1. 读 `*_test_eng6c_leg_sysid_*_report.json`：
   - `front_calf_lag_ms` / `rear_calf_lag_ms`（核对 `2.0 Hz` 是否吻合此前测到的 `50–60 ms`）；
   - `front_calf_gain` / `rear_calf_gain` 与 `rear_calf_dc_sag_deg`（对比 `Kp=28` vs `35` vs `42` 后腿下塌改善幅度）；
   - `friction_fit_front_calf` 的 `tau_coulomb_nm` / `b_viscous_nm_s_rad`；
   - **`eth_normal_hit_kp42_gate`** 三项是否全 `true`（后小腿 `< 15 Nm`、`sum12 < 160 Nm`、等效行程 `≥ 5 cm`）。
2. 肉眼核实：落地深蹲时四足有无明显打滑或单侧歪斜，最高电机温度 `< 55°C`。

---

## 5. 阶段 6C-2：`track_b_calib` 联合起跳验收（6A 提前量 + 25 ms 软起跳 + 足底力收腿）

> **⚠️ 电量门禁**：首测 **`≥ 80%`**；确认稳态后刻意在 **`65%–70%`** 复测 1 跳验收低电 BMS 裕度；**严禁 `< 55%`**！
> 将下面命令中的 `<LEAD_S>` 替换为 **6A 报告给出的 `recommended_piper_lead_s`**（若未优化 CAN 下发方式，默认填 `0.21`）。

```bash
# 按 10A -> 10B (左侧留>=0.8m) -> 10C (后方留>=0.8m) 顺序逐级执行，每跳完自动运行 verify_takeoff_log 判分！
bash sim2real_test/run_test_eng6c_takeoff_and_piper_lead.sh stage10a_adv_highz_smash 0.21
bash sim2real_test/run_test_eng6c_takeoff_and_piper_lead.sh stage10b_oblique_left_smash 0.21
bash sim2real_test/run_test_eng6c_takeoff_and_piper_lead.sh stage10c_oblique_back_highz 0.21
```

### ⚠️ 6C-2 必做「真机表现核实」清单（对比 2026-12-03 旧日志！）
每跳结束后，立刻检查自动打印的 `verify_takeoff_log` JSON 并与操作员对照现场/慢动作视频：
- [ ] **`bms_gt230nm_total_ms <= 30 ms`** 且 **`peak_sum12_nm < 255 Nm`**（2026-12-03 旧版为 `281.3 Nm / 40 ms`，核实 25 ms 软起跳是否压低瞬时峰流、零 BMS 掉线！）；
- [ ] **`pre_liftoff_min_calf_tau_nm > -15 Nm`**（2026-12-03 旧版为 `-38.69 Nm`，核实足底力门控收腿是否彻底消除了离地前反拉刹车！）；
- [ ] **`airborne_duration_s >= 0.42 s`**（核实消除刹车后跳高是否反升 `+2–5 cm`！）；
- [ ] **`|piper_smash_vs_apex_err_ms| <= 45 ms`**（2026-12-03 旧版为 `+145 ms` 落地后才打完；肉眼+视频核实**挥拍满展是否真正发生在空中最高点**，且提前起挥期间起跳姿态有无滚转/俯仰扰动！）；
- [ ] 着陆全程零摔倒、`max_tilt_deg <= 20°`、电机温度 `< 55°C`。

---

## 6. 阶段 6E-Stage A0（无动捕可选进阶）：细线悬吊真羽毛球 5 连跳验收

在 **6C-2** 全部 PASS 后，可用细棉线在机器人正前方目标高度（如 `~1.40–1.55 m`）悬吊一颗真羽毛球，架手机 `240 fps` 慢动作连跑 5 次：
```bash
bash sim2real_test/run_test_eng6e_virtual_and_real_ball.sh stage-a0-live 0.21
# 跑完 5 次后自动过 Stage A0 门控：
bash sim2real_test/run_test_eng6e_virtual_and_real_ball.sh check-a0 sim2real_test/live_logs/<最近5次StageA0.npz>
```
- **核实表现**：5 连跳零摔倒、BMS `≤ 30 ms`、慢动作视频直接确认球拍甜区在最高点稳定击中悬吊球！

---

## 7. 实测完成后：回传文件清单
请将本次所有新增日志保留在 `~/quadsmash_real_test/sim2real_test/live_logs/`（包含 `piper_latency_diag/` 与 `test_eng6_sysid/` 子目录），并在本任务单或总结回复中汇总：
1. **6A** 的 `firmware_audit` + 6 因素毫秒归因表 + `0xAD / MOVE_CPV` 实测结果；
2. **6B / 6C-1** 的 CoM 比例、腿部滞后/摩擦、`eth_normal_hit` 门控结果；
3. **6C-2 / 6E-A0** 的 `verify_takeoff_log` 4 项指标与现场真机观感备注。

---

## 8. 2026-12-08 晚间代码升级补丁（供下一场次 6E-Stage A0 直接使用）

基于 2026-12-08 全部 13 份实测日志 + 扩展坞连接件实测 `0.600 kg`（整机标定质量更新为 `21.4850 kg`），同步后的新代码包含以下 5 项真机直接生效的修复：
1. **真正前下扣杀腕角修复**：`arm_smash_deg` 由旧版上挑拍面 `(0, 88, -118, 0, -38, 0)` 升级为 6A 实测验证的 `(0, 88, -108, 0, -14, 0)`（消除最高点拍面朝上问题）；
2. **起跳前 `PRE_STAND` 机身俯仰自动调平检查**：若防滑胶垫锁死导致站立抬头 `> 6.5°`，自动执行 `0.50 s` 后大腿温和调平（避免 10A 首次起跳高抬头引发 `307.9 Nm` 瞬态尖峰）；
3. **Stage 10C 落地前撑补强**：`catch_front_bias = -0.155`（压低 `-23..-27°` 落地俯仰至 `< 18°`）；
4. **窗口化 `0xAD` 高跟随挥拍开关（`--piper-high-follow`）**：仅在腾空挥拍窗 `[t_sw0 - 0.02, t_sw1 + 0.08]` 切入 `0xAD`（峰值拍速 `6.0–6.45 m/s`，比 `0x00` 翻倍；`J2` 自动留 `86°` 过冲安全裕度），站立/落地/急停全程强制 `0x00`；
5. **`verify_takeoff_log` 自动输出峰值拍速点挂球坐标**：新增 `peak_sweet_spot_strike` 字段，直接给出真实最大拍速时刻的 `recommended_stage_a0_hang_world_xyz_m`。

### 下一场次建议顺序
```bash
# 1) 同步后先跑纯 NumPy 自检
cd ~/quadsmash_real_test && PYTHONPATH=. .venv/bin/python -m pytest -q sim2real_test/tests/test_test_eng6_and_sim2real_pipeline.py

# 2) 先空跳 1 次 10A（0x00, lead=0.20）确认 J5=-14° 真正前下压拍 + 记录新 peak_sweet_spot_strike 挂球坐标
bash sim2real_test/run_test_eng6c_takeoff_and_piper_lead.sh stage10a_adv_highz_smash 0.20

# 3)（可选）空跳 1 次 10A 窗口化 0xAD 高跟随（lead=0.11），核实零抖动、高拍速与最高点对齐
bash sim2real_test/run_test_eng6c_takeoff_and_piper_lead.sh stage10a_adv_highz_smash 0.11 --piper-high-follow

# 4) 悬吊羽毛球 6E-Stage A0 五连跳验收（按第 2/3 步输出的挂球坐标挂球）
bash sim2real_test/run_test_eng6e_virtual_and_real_ball.sh stage-a0-live 0.20
# 或开启窗口化 0xAD 爆杀版：
# bash sim2real_test/run_test_eng6e_virtual_and_real_ball.sh stage-a0-live 0.11 --piper-high-follow
```

