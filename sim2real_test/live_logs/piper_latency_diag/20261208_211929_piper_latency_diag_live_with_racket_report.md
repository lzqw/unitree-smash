# Test Engineering 6A — AgileX PiPER S-V1.9-0 Latency Root-Cause Report

- **Source NPZ**: `sim2real_test/live_logs/piper_latency_diag/20261208_211929_piper_latency_diag_live_with_racket.npz`
- **Mode**: `live` | **Racket**: `with_racket`
- **Firmware**: `S-V1.9-0` | EEPROM `max_spd=[0.0, 3.0, 3.0, 3.0, 3.0, 3.0]` rad/s | `max_acc=[0.0, 0.5, 0.5, 0.5, 0.5, 0.5]` rad/s² | `collision_lvl=[1, 1, 1, 1, 1, 1]`
- **L1 CAN RX Freshness**: effective `200.0` Hz (SDK reported `200.33` Hz), inter-update `p50/p95/max = {'p50': 5.0, 'p95': 5.082, 'max': 5.259}` ms, duplicate polls `50.0%`

## 1. Quantitative 6-Factor Root-Cause Breakdown

| Root-Cause Factor | Measured Value (ms) | Interpretation |
| :--- | :---: | :--- |
| Pure CAN + firmware onset deadtime (`L3` median `t_onset`) | **+37.50** | Fixed transport/pipeline delay before motion begins |
| Amplitude scaling `5° -> 36°` (`L3` `t_65%` growth) | **+260.53** | Firmware kinematic speed/accel planner saturation |
| `MotionCtrl_2` every-tick resend penalty (`V2a - V2b`) | **-0.50** | Overhead from sending `0x151` every 10 ms tick |
| `JointCtrl` 100 Hz resend penalty (`V2b - V2c`) | **+2.52** | Overhead from re-sending identical `0x155-157` @ 100 Hz |
| Host 0.24 s smoothstep double-planning (`V4a - V4e`) | **+3.31** | Compounding of host ramp + PiPER internal S-curve |
| Multi-joint sync slowdown (`V6d - L3_36deg`) | **-12.42** | Slowdown from synchronizing J2+J3+J5 arrival |
| Gravity torque asymmetry (`V6a - V6b`) | **+4.37** | Upward vs downward gravity/inertia difference |
| Racket inertia penalty (`with_racket - no_racket`) | N/A | Extra lag from R2.1 + AXFORCE80 inertia |
| `MOVE_J + 0xAD` high-follow speedup (`V5_100 - 0xAD`) | N/A | Positive = faster than default `0x00` mode |
| `MOVE_CPV (0x05)` speedup (`V5_100 - 0x05`) | N/A | Positive = faster than default `MOVE_J` |

## 2. Actionable Deployment Recommendations

- For current Stage 10A/10B/10C smoothstep controller (`--track track_b_calib`), set `--piper-lead-s 0.274` (measured Stage 10A 4-joint 65% lag = 273.8 ms).
- If switching smash dispatch to single-shot target jump, set `--piper-lead-s 0.412` (4-joint single-shot t_65% = 412.4 ms).

## 3. Per-Variant Measured Response Table

| Variant | Step | `t_onset` (ms) | `t_65%` (ms) | `t_90%` (ms) | `lag_65%` (ms) | Peak `dq` (rad/s) | Peak `ddq` (rad/s²) | Peak `eff` (Nm) | Overshoot (°) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V2a_mc2_every_tick_100hz` | +25° | 45.0 | 354.31 | 464.57 | 354.31 | 1.47 | 43.18 | 3.1 | 0.08 |
| `V2b_mc2_once_jctrl_100hz` | +25° | 47.5 | 354.81 | 466.95 | 354.81 | 1.5 | 44.45 | 3.13 | 0.11 |
| `V2c_mc2_once_jctrl_oneshot` | +25° | 32.5 | 352.29 | 462.13 | 352.29 | 1.48 | 35.37 | 3.16 | 0.13 |
| `V2d_mc2_every_tick_200hz` | +25° | 35.0 | 350.6 | 465.36 | 350.6 | 1.46 | 34.47 | 3.19 | 0.14 |
| `V3_j2_step_02deg` | +2° | 37.5 | 109.08 | 142.22 | 109.08 | 0.4 | 13.73 | 2.75 | 0.12 |
| `V3_j2_step_05deg` | +5° | 34.77 | 164.27 | 204.2 | 164.27 | 0.65 | 19.0 | 3.21 | 0.24 |
| `V3_j2_step_10deg` | +10° | 35.0 | 218.0 | 281.05 | 218.0 | 0.92 | 34.92 | 3.17 | 0.24 |
| `V3_j2_step_20deg` | +20° | 40.0 | 315.12 | 415.84 | 315.12 | 1.3 | 29.71 | 3.17 | 0.18 |
| `V3_j2_step_36deg` | +36° | 40.0 | 424.8 | 557.19 | 424.8 | 1.75 | 56.24 | 3.16 | 0.0 |
| `V3_j1_step_10deg` | +10° | 45.0 | 228.36 | 299.49 | 228.36 | 0.91 | 21.59 | 0.54 | 0.0 |
| `V3_j1_step_25deg` | +25° | 45.0 | 357.14 | 474.16 | 357.14 | 1.47 | 32.39 | 0.65 | 0.0 |
| `V3_j3_step_10deg` | +10° | 35.0 | 226.37 | 296.85 | 226.37 | 0.93 | 21.95 | 0.92 | 0.06 |
| `V3_j3_step_30deg` | +30° | 40.0 | 388.99 | 514.06 | 388.99 | 1.6 | 37.07 | 1.02 | 0.01 |
| `V3_j5_step_10deg` | +10° | 50.0 | 229.73 | 299.69 | 229.73 | 0.98 | 26.4 | 0.82 | 0.0 |
| `V3_j5_step_30deg` | +30° | 45.0 | 392.58 | 517.96 | 392.58 | 1.68 | 38.88 | 0.78 | 0.02 |
| `V4a_smoothstep_100hz_mc2tick` | +36° | 45.0 | 426.65 | 556.76 | 279.46 | 1.71 | 39.11 | 3.16 | 0.0 |
| `V4b_smoothstep_100hz_mc2once` | +36° | 40.0 | 423.49 | 558.54 | 276.29 | 1.77 | 37.06 | 3.19 | 0.0 |
| `V4c_smoothstep_50hz` | +36° | 65.0 | 435.73 | 568.3 | 279.62 | 1.76 | 40.94 | 3.17 | 0.0 |
| `V4d_smoothstep_200hz` | +36° | 42.5 | 419.92 | 554.77 | 275.58 | 1.76 | 68.39 | 3.18 | 0.0 |
| `V4e_oneshot_jump` | +36° | 42.5 | 423.34 | 553.22 | 423.34 | 1.75 | 39.59 | 3.2 | 0.0 |
| `V4f_lead_150ms_100hz` | +36° | 37.5 | 423.93 | 558.74 | 423.93 | 1.75 | 39.85 | 3.15 | 0.0 |
| `V5_movej_spd_035` | +25° | 35.0 | 382.21 | 502.13 | 382.21 | 1.13 | 24.41 | 3.22 | 0.18 |
| `V5_movej_spd_060` | +25° | 30.0 | 352.87 | 462.73 | 352.87 | 1.49 | 35.55 | 3.16 | 0.12 |
| `V5_movej_spd_080` | +25° | 40.0 | 352.45 | 462.15 | 352.45 | 1.45 | 32.45 | 3.14 | 0.14 |
| `V5_movej_spd_100` | +25° | 40.0 | 354.68 | 469.24 | 354.68 | 1.46 | 33.57 | 3.08 | 0.13 |
| `V6a_j2_forward_52_to_88` | +36° | 37.5 | 423.64 | 556.07 | 423.64 | 1.74 | 37.55 | 3.18 | 0.0 |
| `V6b_j2_return_88_to_52` | -36° | 47.5 | 419.27 | 553.52 | 419.27 | 1.75 | 40.02 | 3.27 | 0.0 |
| `V6c_stage10a_4joint_smoothstep` | +36° | 52.5 | 420.94 | 550.08 | 273.75 | 1.7 | 38.22 | 3.88 | 0.04 |
| `V6d_stage10a_4joint_oneshot` | +36° | 52.5 | 412.38 | 541.57 | 412.38 | 1.72 | 83.03 | 3.84 | 0.09 |
| `V6e_stage10b_oblique_oneshot` | +36° | 40.0 | 414.19 | 542.9 | 414.19 | 1.75 | 87.94 | 3.75 | 0.07 |
