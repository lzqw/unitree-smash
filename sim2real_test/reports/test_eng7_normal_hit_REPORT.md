# Test Engineering 7: Normal Badminton Hitting All-Motion Feasibility Report (1000 Hz)

## 1. Real-Hardware Fidelity & Policy Provenance
- **Frozen Policy**: `eth_normal_hit` `champion_physx_v2` (`policy_numpy_champion_physx_v2.npz`, SHA256 `ed0e0eb61e9edfc8...`, `training_performed = False`)
- **Calibrated Asset**: `Go2_Piper_measured_calibrated.usda` (verified mass = **`21.4850 kg`**, 28 rigid bodies)
- **Hardware Envelope**: Go2 EDU `23.7/23.7/45.4 Nm @ 30/30/15.7 rad/s` (`Kp=38, Kd=1.45`, `tau_ff=0`); PiPER `[30, 32, 25, 12, 12, 8] Nm @ [3.14..3.92] rad/s` (`Kp=80, Kd=4`, cmd slew `<= 3.10/3.85 rad/s` strictly inside real PiPER spec)
- **Pure-NumPy Calibrated FK Verification vs PhysX**: mean pos err = **`0.00 mm`**, max pos err = **`0.01 mm`**, max normal err = **`0.06°`**
- **Pure-NumPy CPU 100 Hz Latency**: mean `1.037 ms`, p99 **`1.341 ms`** (`< 10 ms`: `True`)

## 2. Overall Safety & Feasibility Summary
- **Total Lanes**: `80` | **Zero-Fall**: **`80/80 (100.0%)`**
- **Zero Body Ground Contact**: **`80/80 (100.0%)`**
- **Hardware-Envelope Clean (Go2 + PiPER)**: **`68/80 (85.0%)`**
- **69%-SoC BMS Pulse Safe**: **`80/80 (100.0%)`** (peak sum12 `137.2 Nm`, max `>230 Nm` cont `0.0 ms`)
- **All-Motion Shot Hit Rate (<=12 cm)**: Mocap **`82.7%`** legal (`90.4%` hit) | Pure Onboard No-Mocap **`76.9%`** legal (`76.9%` hit)

## 3. Per-Motion Feasibility Matrix (Stage × Profile)

| Stage | Profile | NoFall | ZeroBodyC | HWClean | BMS69 | Hit<=12cm | LegalRet | ZoneHit | HitErr | OriErr | MaxTilt | Footprint (ΔX,ΔY) | OdomDrift | PiPER | Sum12Tau |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `stage11_0_standby` | `mocap_nominal` | 2/2 | 2/2 | 2/2 | 2/2 | — | — | — | — | — | 1.8° | `±(0.06,0.00)m` | 0.8cm | 0.13x | 54Nm |
| `stage11_0_standby` | `mocap_real_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | — | — | — | — | — | 2.2° | `±(0.07,0.00)m` | 1.0cm | 0.14x | 55Nm |
| `stage11_0_standby` | `onboard_no_mocap` | 2/2 | 2/2 | 2/2 | 2/2 | — | — | — | — | — | 1.8° | `±(0.06,0.00)m` | 0.7cm | 0.13x | 54Nm |
| `stage11_0_standby` | `real_combined_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | — | — | — | — | — | 2.1° | `±(0.07,0.00)m` | 1.0cm | 0.14x | 55Nm |
| `stage11a_mid_center_clear` | `mocap_nominal` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 3.5cm | 3.8° | 17.9° | `±(0.38,0.32)m` | 5.5cm | 0.62x | 130Nm |
| `stage11a_mid_center_clear` | `mocap_real_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 7.3cm | 11.5° | 16.9° | `±(0.38,0.34)m` | 6.3cm | 0.65x | 112Nm |
| `stage11a_mid_center_clear` | `onboard_no_mocap` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 2.9cm | 8.2° | 19.8° | `±(0.50,0.32)m` | 9.1cm | 0.65x | 126Nm |
| `stage11a_mid_center_clear` | `real_combined_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 7.5cm | 2.9° | 19.7° | `±(0.47,0.33)m` | 8.0cm | 0.54x | 118Nm |
| `stage11b_low_lift` | `mocap_nominal` | 2/2 | 2/2 | 1/2 | 2/2 | 2/2 | 2/2 | 2/2 | 6.4cm | 4.2° | 12.6° | `±(0.43,0.27)m` | 4.8cm | 0.66x | 132Nm |
| `stage11b_low_lift` | `mocap_real_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 | 1/2 | 0/2 | 9.3cm | 12.7° | 15.0° | `±(0.50,0.29)m` | 4.5cm | 0.81x | 129Nm |
| `stage11b_low_lift` | `onboard_no_mocap` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 7.6cm | 5.5° | 14.7° | `±(0.56,0.32)m` | 11.2cm | 0.62x | 132Nm |
| `stage11b_low_lift` | `real_combined_sim2real` | 2/2 | 2/2 | 1/2 | 2/2 | 1/2 | 1/2 | 0/2 | 10.8cm | 13.1° | 13.9° | `±(0.57,0.27)m` | 5.5cm | 0.80x | 130Nm |
| `stage11c_high_clear` | `mocap_nominal` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 | 3.7cm | 2.6° | 20.0° | `±(0.33,0.43)m` | 5.0cm | 0.73x | 124Nm |
| `stage11c_high_clear` | `mocap_real_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 8.0cm | 3.4° | 20.1° | `±(0.34,0.48)m` | 6.1cm | 0.76x | 109Nm |
| `stage11c_high_clear` | `onboard_no_mocap` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 4.8cm | 5.1° | 21.4° | `±(0.34,0.41)m` | 6.6cm | 0.63x | 120Nm |
| `stage11c_high_clear` | `real_combined_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 6.3cm | 9.9° | 20.4° | `±(0.35,0.39)m` | 5.9cm | 0.82x | 116Nm |
| `stage11d_forehand_left_crosscourt` | `mocap_nominal` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 | 4.2cm | 6.0° | 16.0° | `±(0.41,0.34)m` | 8.2cm | 0.70x | 125Nm |
| `stage11d_forehand_left_crosscourt` | `mocap_real_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 7.5cm | 8.0° | 14.5° | `±(0.43,0.36)m` | 4.9cm | 0.82x | 128Nm |
| `stage11d_forehand_left_crosscourt` | `onboard_no_mocap` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 3.9cm | 7.9° | 15.3° | `±(0.52,0.40)m` | 8.6cm | 0.67x | 130Nm |
| `stage11d_forehand_left_crosscourt` | `real_combined_sim2real` | 2/2 | 2/2 | 1/2 | 2/2 | 2/2 | 2/2 | 0/2 | 4.9cm | 3.5° | 14.9° | `±(0.53,0.41)m` | 7.8cm | 0.64x | 121Nm |
| `stage11e_backhand_right_crosscourt` | `mocap_nominal` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 | 1/2 | 4.3cm | 9.5° | 14.6° | `±(0.52,0.70)m` | 9.4cm | 0.67x | 125Nm |
| `stage11e_backhand_right_crosscourt` | `mocap_real_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 | 0/2 | 8.9cm | 10.7° | 13.1° | `±(0.53,0.60)m` | 4.6cm | 0.81x | 119Nm |
| `stage11e_backhand_right_crosscourt` | `onboard_no_mocap` | 2/2 | 2/2 | 1/2 | 2/2 | 1/2 | 1/2 | 0/2 | 9.8cm | 7.2° | 14.9° | `±(0.60,0.66)m` | 11.0cm | 0.79x | 116Nm |
| `stage11e_backhand_right_crosscourt` | `real_combined_sim2real` | 2/2 | 2/2 | 1/2 | 2/2 | 0/2 | 0/2 | 0/2 | 15.4cm | 10.7° | 13.8° | `±(0.64,0.59)m` | 9.8cm | 0.78x | 108Nm |
| `stage11f_front_net_drop` | `mocap_nominal` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 7.6cm | 6.0° | 17.7° | `±(0.34,0.36)m` | 7.9cm | 0.71x | 115Nm |
| `stage11f_front_net_drop` | `mocap_real_sim2real` | 2/2 | 2/2 | 1/2 | 2/2 | 2/2 | 1/2 | 0/2 | 6.8cm | 10.2° | 15.3° | `±(0.30,0.31)m` | 6.4cm | 0.76x | 118Nm |
| `stage11f_front_net_drop` | `onboard_no_mocap` | 2/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 | 0/2 | 5.7cm | 9.3° | 18.5° | `±(0.32,0.38)m` | 7.3cm | 0.74x | 118Nm |
| `stage11f_front_net_drop` | `real_combined_sim2real` | 2/2 | 2/2 | 1/2 | 2/2 | 2/2 | 2/2 | 1/2 | 8.2cm | 6.8° | 14.6° | `±(0.33,0.36)m` | 7.1cm | 0.75x | 110Nm |
| `stage11g_backcourt_retreat_clear` | `mocap_nominal` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 3.8cm | 6.4° | 18.1° | `±(0.79,0.27)m` | 11.3cm | 0.55x | 129Nm |
| `stage11g_backcourt_retreat_clear` | `mocap_real_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 | 16.5cm | 16.8° | 17.9° | `±(0.77,0.31)m` | 11.5cm | 0.73x | 118Nm |
| `stage11g_backcourt_retreat_clear` | `onboard_no_mocap` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 | 10.0cm | 5.3° | 19.1° | `±(0.88,0.28)m` | 11.3cm | 0.58x | 137Nm |
| `stage11g_backcourt_retreat_clear` | `real_combined_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 | 16.2cm | 20.2° | 19.0° | `±(0.91,0.30)m` | 13.9cm | 0.67x | 127Nm |
| `stage11h_wide_lunge_left_right` | `mocap_nominal` | 2/2 | 2/2 | 2/2 | 2/2 | 4/4 | 3/4 | 1/4 | 7.5cm | 11.2° | 15.5° | `±(0.55,0.69)m` | 6.8cm | 0.61x | 137Nm |
| `stage11h_wide_lunge_left_right` | `mocap_real_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | 2/4 | 2/4 | 2/4 | 10.9cm | 6.1° | 13.8° | `±(0.58,0.75)m` | 10.1cm | 0.69x | 124Nm |
| `stage11h_wide_lunge_left_right` | `onboard_no_mocap` | 2/2 | 2/2 | 2/2 | 2/2 | 4/4 | 4/4 | 2/4 | 9.4cm | 6.0° | 12.4° | `±(0.63,0.64)m` | 7.2cm | 0.59x | 118Nm |
| `stage11h_wide_lunge_left_right` | `real_combined_sim2real` | 2/2 | 2/2 | 1/2 | 2/2 | 2/4 | 2/4 | 2/4 | 12.4cm | 3.6° | 13.4° | `±(0.62,0.68)m` | 7.1cm | 0.90x | 120Nm |
| `stage11i_rally_4shot_medley` | `mocap_nominal` | 2/2 | 2/2 | 2/2 | 2/2 | 8/8 | 8/8 | 0/8 | 5.4cm | 5.0° | 19.9° | `±(0.32,0.51)m` | 11.4cm | 0.85x | 134Nm |
| `stage11i_rally_4shot_medley` | `mocap_real_sim2real` | 2/2 | 2/2 | 1/2 | 2/2 | 8/8 | 8/8 | 1/8 | 5.2cm | 5.8° | 19.5° | `±(0.35,0.51)m` | 8.6cm | 0.82x | 125Nm |
| `stage11i_rally_4shot_medley` | `onboard_no_mocap` | 2/2 | 2/2 | 2/2 | 2/2 | 7/8 | 7/8 | 0/8 | 7.2cm | 5.7° | 20.2° | `±(0.38,0.53)m` | 13.8cm | 0.78x | 129Nm |
| `stage11i_rally_4shot_medley` | `real_combined_sim2real` | 2/2 | 2/2 | 1/2 | 2/2 | 5/8 | 5/8 | 0/8 | 10.4cm | 8.0° | 20.9° | `±(0.34,0.52)m` | 10.7cm | 0.85x | 124Nm |

## 4. Per-Motion Real-Robot Deployment Verdict

| Stage | 中文动作名称 | Mocap 可行性 | 纯机载无动捕可行性 | 推荐真机测试模式 |
|---|---|---|---|---|
| `stage11_0_standby` | 阶段11-0：普通击球站立待机体检 (21.47kg 静站力矩/倾角/BMS基准) | PASS (零漂移稳态安全) | PASS (零漂移稳态安全) | **可直测纯机载无动捕 & 动捕** |
| `stage11a_mid_center_clear` | 阶段11A：中位正手高远回中 (z=1.08m → deep_center) | PASS (4/4 合法回球) | PASS (4/4 合法回球) | **可直测纯机载无动捕 & 动捕** |
| `stage11b_low_lift` | 阶段11B：低球屈膝挑后场 (z=0.82m → deep_center) | FEASIBLE (3/4 击中, 3/4 合法) | FEASIBLE (3/4 击中, 3/4 合法) | **可直测纯机载无动捕 & 动捕** |
| `stage11c_high_clear` | 阶段11C：高球重叠带原地伸腿高击 (z=1.40m → deep_center) | PASS (4/4 合法回球) | PASS (4/4 合法回球) | **可直测纯机载无动捕 & 动捕** |
| `stage11d_forehand_left_crosscourt` | 阶段11D：左侧移正手大斜线回左后场 (Δy=+0.42m → deep_left) | PASS (4/4 合法回球) | PASS (4/4 合法回球) | **可直测纯机载无动捕 & 动捕** |
| `stage11e_backhand_right_crosscourt` | 阶段11E：右侧移反手大斜线回右后场 (Δy=-0.42m → deep_right) | FEASIBLE (4/4 击中, 2/4 合法) | SAFE_PARTIAL (1/4 击中, 1/4 合法, 零摔倒) | **动作安全零摔倒；精打建议动捕（无动捕可测步法/挥拍）** |
| `stage11f_front_net_drop` | 阶段11F：上网前移缓冲搓放网前小球 (Δx=+0.55m → front_drop) | FEASIBLE (4/4 击中, 3/4 合法) | PASS (4/4 合法回球) | **可直测纯机载无动捕 & 动捕** |
| `stage11g_backcourt_retreat_clear` | 阶段11G：后撤步底线深球回击 (Δx=-0.38m → deep_center) | SAFE_PARTIAL (2/4 击中, 2/4 合法, 零摔倒) | SAFE_PARTIAL (2/4 击中, 2/4 合法, 零摔倒) | **标称100%合法、零摔倒；真机对时延/摩擦敏感，建议先调 lead 后实测** |
| `stage11h_wide_lunge_left_right` | 阶段11H：宽幅双侧跨步大变线救球 (左+0.65m斜右 → 右-0.55m斜左) | FEASIBLE (6/8 击中, 5/8 合法) | FEASIBLE (6/8 击中, 6/8 合法) | **可直测纯机载无动捕 & 动捕** |
| `stage11i_rally_4shot_medley` | 阶段11I：全场 4 拍连续拉锯综合检验 (中位→网前→左斜→高球) | PASS (16/16 合法回球) | FEASIBLE (12/16 击中, 12/16 合法) | **可直测纯机载无动捕 & 动捕** |

