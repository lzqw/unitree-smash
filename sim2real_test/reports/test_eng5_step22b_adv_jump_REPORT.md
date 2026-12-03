# Test Engineering 5: Step 22b Advanced Tri-Band Directed Oblique Jump-Smash Report (500 Hz)

## 1. Real-Hardware Fidelity & Step 22b Provenance
- **Source Champion**: `E2_clean_move_highjump_c5` `step22b_grand_champion.pt` (`STR_c5 = 93/128`, SHA256 `49a6dc528db8689f...`, `training_performed = False`)
- **Asset**: `quadsmash_full_racket_v4_r3.usd` (verified mass = **`20.7100 kg`**, 28 rigid bodies)
- **Hardware Limits**: Go2 EDU `23.7 / 23.7 / 45.4 Nm @ 30 / 30 / 15.7 rad/s`; PiPER `[30, 32, 25, 12, 12, 8] Nm @ [3.14..3.92] rad/s` (fixed from Step 22b sim `4.45x` down to `< 1.0x`!)
- **Live 69%-SoC BMS Guard**: `Go2BMS69SoCGuardNumpy` active at 100 Hz (`tau_ff = 0.0 Nm`, continuous `>230 Nm` <= 40 ms)
- **Pure-NumPy CPU 100 Hz Latency**: mean `0.120 ms`, p99 **`0.179 ms`** (`< 10 ms`: `True`)

## 2. Overall Summary Across All Lanes
- **Total Lanes**: `24` | **Zero-Fall**: **`24/24 (100.0%)`**
- **Zero Body/Leg-Link Ground Contact**: **`24/24 (100.0%)`**
- **Hardware-Envelope Clean (Go2 + PiPER + margin >= 0.01 rad)**: **`24/24 (100.0%)`**
- **69%-SoC BMS Pulse Safe**: **`24/24 (100.0%)`** (peak sum12 `202.6 Nm`, max `>230 Nm` cont `0.0 ms`)
- **Min Joint Limit Margin**: `+0.0795 rad` | **Worst Post-Land Tilt**: `5.97°` | **End Tilt Mean**: `0.44°`

## 3. Stage x Profile Breakdown

| Stage | Profile | NoFall | ZeroBodyC | HWClean | BMS69 | Oblique Δ(X,Y) | BodyPeakZ | 4FootClr | Airtime | RacketZ | LandTilt | EndTilt | PiPER | Sum12Tau |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage10a_adv_highz_smash` | `nominal` | 2/2 | 2/2 | 2/2 | 2/2 | `(-6.0,-0.0)cm` | 0.635m | **40.3cm** | 0.53s | 1.69m | 1.3° | 0.2° | 0.69x | 199Nm |
| `stage10a_adv_highz_smash` | `real_sensors_latency` | 2/2 | 2/2 | 2/2 | 2/2 | `(-5.6,+0.0)cm` | 0.637m | **40.5cm** | 0.53s | 1.69m | 1.1° | 0.4° | 0.70x | 199Nm |
| `stage10a_adv_highz_smash` | `real_dynamics_mismatch` | 2/2 | 2/2 | 2/2 | 2/2 | `(-7.7,-0.0)cm` | 0.614m | **37.7cm** | 0.48s | 1.68m | 4.6° | 0.6° | 0.63x | 203Nm |
| `stage10a_adv_highz_smash` | `real_combined_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | `(-6.8,+0.1)cm` | 0.622m | **38.5cm** | 0.49s | 1.69m | 3.0° | 0.6° | 0.68x | 202Nm |
| `stage10b_oblique_left_smash` | `nominal` | 2/2 | 2/2 | 2/2 | 2/2 | `(-4.6,+4.3)cm` | 0.636m | **39.9cm** | 0.50s | 1.71m | 5.5° | 0.1° | 0.67x | 174Nm |
| `stage10b_oblique_left_smash` | `real_sensors_latency` | 2/2 | 2/2 | 2/2 | 2/2 | `(-3.9,+4.2)cm` | 0.639m | **40.1cm** | 0.51s | 1.71m | 6.0° | 0.3° | 0.69x | 174Nm |
| `stage10b_oblique_left_smash` | `real_dynamics_mismatch` | 2/2 | 2/2 | 2/2 | 2/2 | `(-4.8,+3.7)cm` | 0.614m | **36.8cm** | 0.46s | 1.70m | 5.3° | 0.5° | 0.60x | 179Nm |
| `stage10b_oblique_left_smash` | `real_combined_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | `(-4.3,+3.7)cm` | 0.620m | **37.5cm** | 0.47s | 1.70m | 5.5° | 0.5° | 0.62x | 180Nm |
| `stage10c_oblique_back_highz` | `nominal` | 2/2 | 2/2 | 2/2 | 2/2 | `(-7.3,-0.0)cm` | 0.629m | **39.9cm** | 0.52s | 1.69m | 1.2° | 0.3° | 0.65x | 197Nm |
| `stage10c_oblique_back_highz` | `real_sensors_latency` | 2/2 | 2/2 | 2/2 | 2/2 | `(-7.0,-0.0)cm` | 0.632m | **40.1cm** | 0.53s | 1.69m | 1.4° | 0.4° | 0.73x | 196Nm |
| `stage10c_oblique_back_highz` | `real_dynamics_mismatch` | 2/2 | 2/2 | 2/2 | 2/2 | `(-8.8,-0.0)cm` | 0.612m | **37.7cm** | 0.49s | 1.68m | 3.8° | 0.6° | 0.62x | 200Nm |
| `stage10c_oblique_back_highz` | `real_combined_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | `(-8.2,+0.0)cm` | 0.617m | **38.3cm** | 0.50s | 1.68m | 3.7° | 0.6° | 0.67x | 199Nm |

