# Test Engineering 6A — AgileX PiPER S-V1.9-0 Latency Root-Cause Report

- **Source NPZ**: `sim2real_test/live_logs/piper_latency_diag/20261208_212902_piper_latency_diag_live_with_racket.npz`
- **Mode**: `live` | **Racket**: `with_racket`
- **Firmware**: `S-V1.9-0` | EEPROM `max_spd=[0.0, 3.0, 3.0, 3.0, 3.0, 3.0]` rad/s | `max_acc=[0.0, 0.5, 0.5, 0.5, 0.5, 0.5]` rad/s² | `collision_lvl=[1, 1, 1, 1, 1, 1]`

## 1. Quantitative 6-Factor Root-Cause Breakdown

| Root-Cause Factor | Measured Value (ms) | Interpretation |
| :--- | :---: | :--- |
| Pure CAN + firmware onset deadtime (`L3` median `t_onset`) | N/A | Fixed transport/pipeline delay before motion begins |
| Amplitude scaling `5° -> 36°` (`L3` `t_65%` growth) | N/A | Firmware kinematic speed/accel planner saturation |
| `MotionCtrl_2` every-tick resend penalty (`V2a - V2b`) | N/A | Overhead from sending `0x151` every 10 ms tick |
| `JointCtrl` 100 Hz resend penalty (`V2b - V2c`) | N/A | Overhead from re-sending identical `0x155-157` @ 100 Hz |
| Host 0.24 s smoothstep double-planning (`V4a - V4e`) | N/A | Compounding of host ramp + PiPER internal S-curve |
| Multi-joint sync slowdown (`V6d - L3_36deg`) | N/A | Slowdown from synchronizing J2+J3+J5 arrival |
| Gravity torque asymmetry (`V6a - V6b`) | **+6.98** | Upward vs downward gravity/inertia difference |
| Racket inertia penalty (`with_racket - no_racket`) | N/A | Extra lag from R2.1 + AXFORCE80 inertia |
| `MOVE_J + 0xAD` high-follow speedup (`V5_100 - 0xAD`) | N/A | Positive = faster than default `0x00` mode |
| `MOVE_CPV (0x05)` speedup (`V5_100 - 0x05`) | N/A | Positive = faster than default `MOVE_J` |

## 2. Actionable Deployment Recommendations

- For current Stage 10A/10B/10C smoothstep controller (`--track track_b_calib`), set `--piper-lead-s 0.278` (measured Stage 10A 4-joint 65% lag = 278.4 ms).
- If switching smash dispatch to single-shot target jump, set `--piper-lead-s 0.413` (4-joint single-shot t_65% = 413.1 ms).

## 3. Per-Variant Measured Response Table

| Variant | Step | `t_onset` (ms) | `t_65%` (ms) | `t_90%` (ms) | `lag_65%` (ms) | Peak `dq` (rad/s) | Peak `ddq` (rad/s²) | Peak `eff` (Nm) | Overshoot (°) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V6a_j2_forward_52_to_88` | +36° | 37.5 | 428.39 | 560.88 | 428.39 | 1.75 | 40.95 | 3.16 | 0.0 |
| `V6b_j2_return_88_to_52` | -36° | 42.5 | 421.41 | 556.05 | 421.41 | 1.77 | 39.45 | 3.29 | 0.01 |
| `V6c_stage10a_4joint_smoothstep` | +36° | 60.0 | 425.62 | 550.66 | 278.44 | 1.74 | 55.34 | 3.79 | 0.06 |
| `V6d_stage10a_4joint_oneshot` | +36° | 30.0 | 413.05 | 542.38 | 413.05 | 1.74 | 84.34 | 3.84 | 0.05 |
| `V6e_stage10b_oblique_oneshot` | +36° | 42.5 | 410.04 | 541.53 | 410.04 | 1.71 | 84.75 | 3.75 | 0.09 |
| `V6f_stage10a_4joint_0xAD_smooth240ms` | +36° | 62.5 | 274.21 | 355.28 | 127.02 | 3.05 | 83.04 | 7.17 | 4.64 |
| `V6g_stage10a_4joint_0xAD_smooth160ms` | +36° | 50.0 | 245.29 | 323.94 | 147.14 | 3.09 | 83.45 | 8.21 | 4.46 |
| `V6h_stage10a_4joint_0xAD_oneshot` | +36° | 17.5 | 184.94 | 270.25 | 184.94 | 3.08 | 128.77 | 9.19 | 4.37 |
| `V6i_stage10b_oblique_0xAD_smooth200ms` | +36° | 57.5 | 258.05 | 341.93 | 132.91 | 3.09 | 66.12 | 7.67 | 4.03 |
