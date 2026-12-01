# Test Engineering 4: Small-Area Walk + High-Jump + Overhead Smash Sim-to-Real Report (500 Hz)

## 1. Real-Hardware Fidelity & Onboard-Sensor Isolation
- **Asset**: `quadsmash_full_racket_v4_r3.usd` (verified mass = **`20.7100 kg`**, 28 rigid bodies, SHA256 `c2264fcece90b042...`)
- **Zero Training / Zero Mocap**: `training_performed = False`; simulator privileged velocity `obs[:, 0:3]` **explicitly zeroed** every 100 Hz tick (`onboard_only_verified = True`)
- **Walk Engine**: `SmallAreaWalkController` (`gait_mode = cpg_ik`, real-robot accepted 2026-12-01)
- **Jump Engine**: `RLV33dHybridController` (BMS-safe real-robot accepted Stage 6A/6B, zero `tau_ff`, V33d SHA256 `a4475d79bec8e511...`)
- **Hardware Limits**: Go2 EDU `23.7 / 23.7 / 45.4 Nm @ 30 / 30 / 15.7 rad/s`; PiPER `[30, 32, 25, 12, 12, 8] Nm @ [3.14..3.92] rad/s`
- **Pure-NumPy CPU 100 Hz Latency**: mean `0.309 ms`, p99 **`0.703 ms`** (`< 10 ms`: `True`)

## 2. Overall Summary Across All Lanes
- **Total Lanes**: `32` | **Jump Triggered**: **`32/32 (100.0%)`**
- **Zero-Fall Rate**: **`32/32 (100.0%)`**
- **Zero Body/Leg-Link Ground Contact**: **`32/32 (100.0%)`**
- **Inside `2.0 m x 2.0 m` Safety Box**: **`32/32 (100.0%)`**
- **Hardware-Envelope Clean (Go2 + PiPER + limit margin >= 0.01 rad)**: **`32/32 (100.0%)`**
- **Min Joint Limit Margin**: `+0.1084 rad` | **Worst Post-Land Tilt**: `6.38°` | **End Tilt Mean**: `0.57°`

## 3. Stage x Profile Breakdown

| Stage | Profile | Jump | NoFall | ZeroBodyC | Box2m | HWClean | Launch (X,Y,Yaw) | BodyPeakZ | 4FootClr | Airtime | RacketZ | LandTilt | EndTilt | PiPER |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `stage9a_walk_jump_safe` | `nominal` | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | `(+0.57,+0.01,-0°)` | 0.610m | **34.4cm** | 0.46s | 1.52m | 1.1° | 0.2° | 0.68x |
| `stage9a_walk_jump_safe` | `real_sensors_latency` | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | `(+0.56,-0.01,+1°)` | 0.619m | **35.2cm** | 0.44s | 1.53m | 5.6° | 0.7° | 0.79x |
| `stage9a_walk_jump_safe` | `real_dynamics_mismatch` | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | `(+0.56,-0.01,+3°)` | 0.586m | **31.0cm** | 0.38s | 1.54m | 5.5° | 0.8° | 0.65x |
| `stage9a_walk_jump_safe` | `real_combined_sim2real` | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | `(+0.58,-0.01,+3°)` | 0.597m | **32.2cm** | 0.39s | 1.54m | 5.5° | 1.0° | 0.71x |
| `stage9b_omni_jump_smash` | `nominal` | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | `(+0.61,+0.23,+6°)` | 0.638m | **39.2cm** | 0.52s | 1.52m | 4.3° | 0.2° | 0.74x |
| `stage9b_omni_jump_smash` | `real_sensors_latency` | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | `(+0.60,+0.23,+10°)` | 0.645m | **39.7cm** | 0.51s | 1.53m | 5.9° | 0.5° | 0.82x |
| `stage9b_omni_jump_smash` | `real_dynamics_mismatch` | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | `(+0.55,+0.22,+10°)` | 0.620m | **36.2cm** | 0.44s | 1.54m | 4.5° | 0.6° | 0.71x |
| `stage9b_omni_jump_smash` | `real_combined_sim2real` | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | `(+0.56,+0.25,+11°)` | 0.627m | **37.0cm** | 0.45s | 1.54m | 6.4° | 0.6° | 0.82x |

