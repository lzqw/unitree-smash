# Test Engineering 6A — AgileX PiPER S-V1.9-0 Latency Root-Cause Report

- **Source NPZ**: `sim2real_test/live_logs/piper_latency_diag/20261208_212502_piper_latency_diag_live_with_racket.npz`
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
| Gravity torque asymmetry (`V6a - V6b`) | N/A | Upward vs downward gravity/inertia difference |
| Racket inertia penalty (`with_racket - no_racket`) | N/A | Extra lag from R2.1 + AXFORCE80 inertia |
| `MOVE_J + 0xAD` high-follow speedup (`V5_100 - 0xAD`) | **+203.35** | Positive = faster than default `0x00` mode |
| `MOVE_CPV (0x05)` speedup (`V5_100 - 0x05`) | N/A | Positive = faster than default `MOVE_J` |

## 2. Actionable Deployment Recommendations

- `MOVE_J + 0xAD` high-follow cut 25 deg lag by ~203.3 ms; evaluate for Track-B/Track-A smash window!

## 3. Per-Variant Measured Response Table

| Variant | Step | `t_onset` (ms) | `t_65%` (ms) | `t_90%` (ms) | `lag_65%` (ms) | Peak `dq` (rad/s) | Peak `ddq` (rad/s²) | Peak `eff` (Nm) | Overshoot (°) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V5_movej_spd_035` | +25° | 50.0 | 379.95 | 505.18 | 379.95 | 1.11 | 24.53 | 3.1 | 0.18 |
| `V5_movej_spd_060` | +25° | 35.0 | 355.33 | 465.04 | 355.33 | 1.45 | 34.53 | 3.2 | 0.13 |
| `V5_movej_spd_080` | +25° | 55.0 | 356.75 | 468.2 | 356.75 | 1.5 | 46.49 | 3.17 | 0.14 |
| `V5_movej_spd_100` | +25° | 40.0 | 350.89 | 465.5 | 350.89 | 1.47 | 32.09 | 3.08 | 0.12 |
| `V5_high_follow_0xAD_5deg_canary` | +5° | 11.79 | 160.43 | 249.81 | 160.43 | 0.62 | 31.22 | 2.67 | 0.0 |
| `V5_high_follow_0xAD_25deg` | +25° | 15.0 | 147.54 | 245.07 | 147.54 | 2.55 | 161.56 | 6.61 | 3.17 |
| `V5_move_cpv_0x05_5deg_canary` | +5° | - | - | - | - | 0.0 | 0.0 | 1.67 | 0.0 |
| `V5_move_cpv_0x05_25deg` | +25° | - | - | - | - | 0.01 | 0.0 | 1.7 | 0.0 |
