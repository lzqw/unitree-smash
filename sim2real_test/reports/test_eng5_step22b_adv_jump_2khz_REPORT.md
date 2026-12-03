# Test Engineering 5: Step 22b Advanced Tri-Band Directed Oblique Jump-Smash Report (2000 Hz)

## 1. Real-Hardware Fidelity & Step 22b Provenance
- **Source Champion**: `E2_clean_move_highjump_c5` `step22b_grand_champion.pt` (`STR_c5 = 93/128`, SHA256 `49a6dc528db8689f...`, `training_performed = False`)
- **Asset**: `quadsmash_full_racket_v4_r3.usd` (verified mass = **`20.7100 kg`**, 28 rigid bodies)
- **Hardware Limits**: Go2 EDU `23.7 / 23.7 / 45.4 Nm @ 30 / 30 / 15.7 rad/s`; PiPER `[30, 32, 25, 12, 12, 8] Nm @ [3.14..3.92] rad/s` (fixed from Step 22b sim `4.45x` down to `< 1.0x`!)
- **Live 69%-SoC BMS Guard**: `Go2BMS69SoCGuardNumpy` active at 100 Hz (`tau_ff = 0.0 Nm`, continuous `>230 Nm` <= 40 ms)
- **Pure-NumPy CPU 100 Hz Latency**: mean `0.064 ms`, p99 **`0.185 ms`** (`< 10 ms`: `True`)

## 2. Overall Summary Across All Lanes
- **Total Lanes**: `12` | **Zero-Fall**: **`12/12 (100.0%)`**
- **Zero Body/Leg-Link Ground Contact**: **`12/12 (100.0%)`**
- **Hardware-Envelope Clean (Go2 + PiPER + margin >= 0.01 rad)**: **`12/12 (100.0%)`**
- **69%-SoC BMS Pulse Safe**: **`12/12 (100.0%)`** (peak sum12 `198.5 Nm`, max `>230 Nm` cont `0.0 ms`)
- **Min Joint Limit Margin**: `+0.0843 rad` | **Worst Post-Land Tilt**: `5.77°` | **End Tilt Mean**: `0.52°`

## 3. Stage x Profile Breakdown

| Stage | Profile | NoFall | ZeroBodyC | HWClean | BMS69 | Oblique Δ(X,Y) | BodyPeakZ | 4FootClr | Airtime | RacketZ | LandTilt | EndTilt | PiPER | Sum12Tau |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage10a_adv_highz_smash` | `nominal` | 2/2 | 2/2 | 2/2 | 2/2 | `(-2.8,+0.0)cm` | 0.642m | **40.2cm** | 0.53s | 1.71m | 1.3° | 0.6° | 0.66x | 195Nm |
| `stage10a_adv_highz_smash` | `real_combined_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | `(-4.1,+0.1)cm` | 0.629m | **38.6cm** | 0.51s | 1.70m | 3.7° | 0.6° | 0.66x | 198Nm |
| `stage10b_oblique_left_smash` | `nominal` | 2/2 | 2/2 | 2/2 | 2/2 | `(-1.6,+4.6)cm` | 0.645m | **40.1cm** | 0.51s | 1.72m | 5.8° | 0.3° | 0.68x | 170Nm |
| `stage10b_oblique_left_smash` | `real_combined_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | `(-1.1,+4.0)cm` | 0.630m | **38.2cm** | 0.47s | 1.71m | 4.6° | 0.5° | 0.62x | 173Nm |
| `stage10c_oblique_back_highz` | `nominal` | 2/2 | 2/2 | 2/2 | 2/2 | `(-4.3,+0.0)cm` | 0.638m | **39.9cm** | 0.53s | 1.71m | 1.4° | 0.5° | 0.63x | 192Nm |
| `stage10c_oblique_back_highz` | `real_combined_sim2real` | 2/2 | 2/2 | 2/2 | 2/2 | `(-5.0,+0.0)cm` | 0.627m | **38.6cm** | 0.50s | 1.70m | 4.6° | 0.6° | 0.65x | 195Nm |

