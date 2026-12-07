# Legacy 20.71 kg (`quadsmash_full_racket_v4_r3.usd`) Best Strategy Archive

Archived on 2026-12-03 prior to migrating training & evaluation to the newly calibrated `21.470 kg` unified robot model (`Go2_Piper_measured_calibrated.usda`).

## Archived Champions (All 100% Uninterrupted `16 kHz`, Zero Data Leakage, `69%`-SoC BMS Safe)

| File | Description | Untouched `val256_strict` (`0->805`) | Official `FIXED128` (`16 kHz / 8.0 s`) | Safety & Telemetry |
| :--- | :--- | :---: | :---: | :--- |
| `t5_best_fixed128_102rel_93str.pt` | **Step 22B Grand Champion (`T5`)**: 3-Band Causal Height Gate (`V37App`/`CleanSoup134`/`S19BEMA`) + Matched `dz_thr=0.025` + `AdaptCatchKd (0.50->0.80->1.45)` + Surgical Directed Oblique Jump. **Already passed Real-Robot Stage 10A/10B/10C (3/3 PASS) on 2026-12-03!** | **`REL = 227/256 (88.67%)`**<br>**`STR = 199/256 (77.73%)`** | **`REL = 102/128 (79.69%)`**<br>**`STR = 93/128 (72.66%)`** | `ball_norec=4`, `loob=7`, `bnet=1`, `BMS=128/128` |
| `t7_best_fixed128_102rel_90str_rnet0.pt` | **Step 22C Champion (`T7`)**: 3-Band Causal Height Gate + `dz_thr=0.020` + `AdaptCatchKd`, zero oblique perturbation | `REL = 223/256 (87.11%)`<br>`STR = 195/256 (76.17%)` | **`REL = 102/128 (79.69%)`**<br>`STR = 90/128 (70.31%)` | `qstr=120`, `PB=46`, `rnet=0`, `BMS=128/128` |
| `s20c_best_2band_101rel_89str_brel110.pt` | **Step 20C Champion (`S20C`)**: 2-Band `CleanSoup134` + `catch_kd=0.80 -> settle_kd=1.45` | `REL = 218/256 (85.16%)`<br>`STR = 190/256 (74.22%)` | `REL = 101/128 (78.91%)`<br>`STR = 89/128 (69.53%)` | `qstr=120`, `b_rel=110`, `b_str=102`, `rnet=0` |
| `c1_s20c_adaptcatchkd_val256_222rel_192str.pt` | **Step 24A `C1`**: Bit-exact `S20C` pre-release + `AdaptCatchKd (0.50->0.80->1.45)` | `REL = 222/256 (86.72%)`<br>`STR = 192/256 (75.00%)` | *(frozen archive)* | `qstr=247`, `rec=242`, `srec=231`, `rnet=0`, `bg=6` |
| `loco_ppo_v3_sim2real_best.pt` | Real-robot aligned phase-clocked locomotion (0 `calf_offset` hack) | — | — | Stage 8A/8B & Stage 9A/9B real-robot aligned |
| `run_in_bridge_v3_sim2real_best.pt` | Continuous 2 kHz RunInBridge v3 glide into jump-smash | — | — | Zero post-launch braking pause |

All file SHA256 hashes are recorded in `manifest.json`. Original baseline checkpoints (`V33d`, `V37`) remain untouched at their canonical paths.
