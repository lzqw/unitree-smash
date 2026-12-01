# Test Engineering 4: Small-Area Walk + High-Jump + Overhead Smash Sim-to-Real Report (2000 Hz)

## 1. Real-Hardware Fidelity & Onboard-Sensor Isolation
- **Asset**: `quadsmash_full_racket_v4_r3.usd` (verified mass = **`20.7100 kg`**, 28 rigid bodies, SHA256 `c2264fcece90b042...`)
- **Zero Training / Zero Mocap**: `training_performed = False`; simulator privileged velocity `obs[:, 0:3]` **explicitly zeroed** every 100 Hz tick (`onboard_only_verified = True`)
- **Walk Engine**: `SmallAreaWalkController` (`gait_mode = cpg_ik`, real-robot accepted 2026-12-01)
- **Jump Engine**: `RLV33dHybridController` (BMS-safe real-robot accepted Stage 6A/6B, zero `tau_ff`, V33d SHA256 `a4475d79bec8e511...`)
- **Hardware Limits**: Go2 EDU `23.7 / 23.7 / 45.4 Nm @ 30 / 30 / 15.7 rad/s`; PiPER `[30, 32, 25, 12, 12, 8] Nm @ [3.14..3.92] rad/s`
- **Pure-NumPy CPU 100 Hz Latency**: mean `0.271 ms`, p99 **`0.310 ms`** (`< 10 ms`: `True`)

## 2. Overall Summary Across All Lanes
- **Total Lanes**: `16` | **Jump Triggered**: **`16/16 (100.0%)`**
- **Zero-Fall Rate**: **`16/16 (100.0%)`**
- **Zero Body/Leg-Link Ground Contact**: **`16/16 (100.0%)`**
- **Inside `2.0 m x 2.0 m` Safety Box**: **`16/16 (100.0%)`**
- **Hardware-Envelope Clean (Go2 + PiPER + limit margin >= 0.01 rad)**: **`16/16 (100.0%)`**
- **Min Joint Limit Margin**: `+0.1464 rad` | **Worst Post-Land Tilt**: `5.72°` | **End Tilt Mean**: `0.46°`

## 3. Stage x Profile Breakdown

| Stage | Profile | Jump | NoFall | ZeroBodyC | Box2m | HWClean | Launch (X,Y,Yaw) | BodyPeakZ | 4FootClr | Airtime | RacketZ | LandTilt | EndTilt | PiPER |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `stage9a_walk_jump_safe` | `nominal` | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | `(+0.57,+0.01,-0°)` | 0.621m | **35.1cm** | 0.45s | 1.54m | 3.5° | 0.1° | 0.69x |
| `stage9a_walk_jump_safe` | `real_combined_sim2real` | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | `(+0.60,-0.01,+3°)` | 0.601m | **32.5cm** | 0.40s | 1.54m | 3.2° | 0.6° | 0.71x |
| `stage9b_omni_jump_smash` | `nominal` | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | `(+0.63,+0.25,+10°)` | 0.650m | **39.9cm** | 0.51s | 1.53m | 5.4° | 0.5° | 0.76x |
| `stage9b_omni_jump_smash` | `real_combined_sim2real` | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | `(+0.60,+0.25,+12°)` | 0.634m | **37.6cm** | 0.46s | 1.54m | 5.7° | 0.5° | 0.77x |

