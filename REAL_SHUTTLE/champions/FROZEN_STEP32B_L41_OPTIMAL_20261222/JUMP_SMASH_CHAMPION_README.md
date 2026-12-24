# Optimal Jump-Smash Policy — Step 32B Real Feathered Shuttlecock ($L = 4.1\text{ m}$)

This package contains the complete, reproducible **QuadSmash Step 32B** champion policy stack for dynamic whole-body **Move + Jump-Smash + Safe Landing** on the calibrated **21.47 kg Unitree Go2 + AgileX PiPER 6-DoF** quadruped-manipulator under **authentic BWF feathered shuttlecock aerodynamics** ($m = 5.2\text{ g},\ L = 4.1\text{ m},\ k = 1/L = 0.243902\text{ m}^{-1},\ v_T = 6.342\text{ m/s}$, matching ETH *Science Robotics* 2025).

All benchmarks below are evaluated at **exact 16 kHz PhysX** (`dt = 6.25e-5 s`) under the strict **Simultaneous $t = 0$ Launch & Move** contract with causal 40 ms perception delay (`obs_delay = 0.04 s`) and **100% Go2 69% SoC BMS safety compliance**.

---

## 1. Verified Performance Summary (Held-Out FIXED128, 16 kHz)

### Experiment 1: Spatial Reachability & Dynamic Jump-Smash (`N = 384` across Zones A+B+C1, + `N = 128` Zone C2)

| Zone / Scope | Offset Range | AHR (%) | TSR (%) | SRR (%) | **CSSR (Relaxed / Strict, %)** | 95% Wilson CI | BMS Safe (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zone A (Micro-Adjust)** | `[0.00, 0.06) m` | 100.00 | 93.75 | 94.53 | **92.97 / 92.97** | `[87.18, 96.26]` | 100.0 |
| **Zone B (Approach)** | `[0.06, 0.34) m` | 99.22 | 91.41 | 90.62 | **89.06 / 89.06** | `[82.48, 93.37]` | 100.0 |
| **Zone C1 (Extended Reach)** | `[0.34, 0.50] m` | 95.31 | 87.50 | 89.06 | **85.94 / 85.94** | `[78.86, 90.92]` | 100.0 |
| **Overall (A + B + C1, N=384)** | **`[0.00, 0.50] m`** | **98.18** | **90.89** | **91.41** | **89.32 / 89.32** | **`[85.84, 92.03]`** | **100.0** |
| Zone C2 (Outer Boundary) | `(0.50, 1.20] m` | 43.75 | 35.94 | 33.59 | 30.47 / 30.47 | `[23.16, 38.92]` | 100.0 |
| *Anchor Reference ($d = 0$)* | *`0.00 m`* | *100.00* | *89.84* | *95.31* | *89.06 / 89.06* | *`[82.48, 93.37]`* | *100.0* |

- **Strict Monotonic Spatial Decay**: `92.97% > 89.06% > 85.94% >> 30.47%`.
- **Vs. Baselines (Overall A+B+C1 CSSR)**:
  - **Ours (Step 32B)**: **89.32%** `[85.84, 92.03]`
  - Static Jump (No-Move): `22.40%` (McNemar $p = 6.88 \times 10^{-72}$)
  - 15 kg Vendor Walk + Bridge: `19.53%` (McNemar $p = 3.95 \times 10^{-75}$)
  - Unadapted Step 29D Actor: `17.97%`
  - Unadapted Legacy Low-Drag Step 31V Actor: `53.91%` (`+35.41 pp` gained by real-shuttle aerodynamic adaptation)
  - Direct Handoff (No Bridge) / 2 s M5 Bridge: `0.00%`

### Experiment 2: Tactical Offensive Advantage vs. Ground Hit (`N = 384`, Identical Incoming Serves)

| Method | HR (%) | LRS (%) | $z_{\text{hit}}$ (m) | $t_{\text{int}}$ (s) | $\theta_{\text{out}}$ (deg) | $v_{\text{out}}$ (m/s) | $d_{\text{land}}$ (m) | $T_{\text{opp}}$ (s) | **DSR (%)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ground Hit (`eth_normal_hit`, Optimal Aim) | 87.76 | 79.95 | `1.24 ± 0.02` | `1.890` | `+41.9 ± 5.5` | `6.59` | `2.63` | `0.952` | `0.00` |
| **Ours (Jump-Smash, Step 32B)** | **98.18** | **89.32** | **`1.82 ± 0.03`** | **`1.796`** | **`-22.0 ± 4.8`** | **`7.46`** | **`1.94`** | **`0.418`** | **89.32** |

Jump-Smash elevates interception height by **+0.58 m**, unlocks downward steep smash trajectories ($\theta_{\text{out}} = -22.0^\circ$ vs. $+41.9^\circ$), and cuts opponent reaction time $T_{\text{opp}}$ by **56%** (`0.418 s` vs. `0.952 s`).

---

## 2. Three-Stage Hierarchical Policy Architecture

1. **Stage 1 — High-Speed Loaded Omnidirectional Locomotion (`loco_v4_sprint_champion.pt`, 50 Hz)**
   - 50-dim proprioceptive observation → 12-DoF Go2 leg targets (`action_scale = 0.35`, `35 Nm` calf guard).
   - Trained specifically for the measured `21.47 kg` Go2 + PiPER payload (`vx_fwd = 1.65 m/s`, `vy_max = 1.15 m/s`, `wz_max = 1.85 rad/s`), with anti-windup PI precision settling (`deadband_pos_m = 0.005`, `early_quiet_r = 0.005`) and pre-plant stabilization (`pre_plant_s = 0.14`).
2. **Stage 2 — Momentum-Aware Running-Jump Crouch Bridge (`step31_running_jump_bridge_v5_champion.pt`, 100 Hz)**
   - 58-dim observation → 12-DoF leg targets (`action_scale = 0.65`, `32 Nm` calf guard, `t_ref = 0.30 s`).
   - Triggered strictly by causal predicted remaining flight time (`t_handoff = 0.788 s`), seamlessly absorbing residual horizontal momentum (`v_xy`) and position shortfall (`pos_err`) while compressing into the takeoff crouch.
3. **Stage 3 — 4-Regime Whole-Body Jump-Smash & Recovery Actor (`step32b_real_shuttle_L41_champion.pt`, 100 Hz)**
   - **4 Regime Specialists** (`actor`, `actor_highz_specialist`, `actor_lf_specialist`, `actor_ext_highz_specialist`) dispatched causally by `CausalHighZGatedDualActor` based on predicted intercept height $z^*$ and handoff lateral/forward regime.
   - Augmented with **causal oblique takeoff compensation** (`oblique_gain = 0.90`, `oblique_deadzone_m = 0.035`), **real-shuttle timing & downward-aim compensation** (`rc_event_residual_s = +0.024 s`, `contact_normal_pitch_rad = -0.008 rad`), **21.47 kg CoM pitch rebalance**, **post-hit landing settle damping**, and **Go2 69% SoC BMS safety guard**.

---

## 3. Repository & Checkpoint Layout

| Artifact | Path in Repo | Size | SHA-256 (first 16 hex) |
| :--- | :--- | :---: | :--- |
| **Jump-Smash Actor (Primary)** | `REAL_SHUTTLE/champions/step32b_real_shuttle_L41_champion.pt` | `8.949 MB` | `14fc173cf000aef9` |
| **Running-Jump Bridge v5** | `experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion/step31_running_jump_bridge_v5_champion.pt` | `0.559 MB` | `de139baff6d0da99` |
| **Loaded Sprint Locomotion v4** | `experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion/loco_v4_sprint_champion.pt` | `0.215 MB` | `0a0199970c9d733d` |
| **Sprint Loco Deployment NPZ** | `experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion/go2_loaded21kg_sprint_v4_mlp.npz` | `0.215 MB` | `e0776ecf6353d89c` |
| **Base Task-Contract Init Policy** | `reports/G07_full_racket_v5/frozen_v2_smooth_approach16_env5120_01/policy.pt` | `6.098 MB` | `8f510fe9f218beef` |
| **Legacy Low-Drag Reference** | `experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion/step31v_downaim_4regime_champion.pt` | `8.948 MB` | `c962709cda6bfed6` |
| **Full SHA-256 & Hyperparam Manifest** | `REAL_SHUTTLE/champions/JUMP_SMASH_CHAMPION_MANIFEST.json` | — | See JSON |
| **Calibrated 21.47 kg Robot USD** | `experiments/eth_normal_hit/assets/Go2_Piper_measured_calibrated.usda` | — | Calibrated PhysX |

### Core Controllers & Training / Evaluation Scripts
- Whole-body jump-smash runtime controller: `experiments/E2_clean_move_highjump_c5/clean_highjump_controller.py`
- Running-jump bridge runner: `experiments/E2_clean_move_highjump_c5/fast_crouch_bridge_runner.py`
- Loaded sprint locomotion runner: `experiments/move_to_takeoff_jumpspike/basic_locomotion_policy.py`
- Real feathered shuttlecock ($L = 4.1\text{ m}$) backward-integrated trajectory generator: `REAL_SHUTTLE/real_shuttle_trajectories.py`
- Held-out Exp. 1 evaluation script & suite: `REAL_SHUTTLE/exp1/run_exp1_real_shuttle.py`, `REAL_SHUTTLE/exp1/run_real_exp1_suite.sh`
- Training scripts:
  - Stage 1 (Locomotion v4 Sprint): `experiments/E2_clean_move_highjump_c5/step31a_train_loco_v4_sprint.py`
  - Stage 2 (Running-Jump Bridge v5): `experiments/E2_clean_move_highjump_c5/step31b_train_running_jump_bridge_v5_2khz.py`
  - Stage 3a (Real-Shuttle 4-Regime 16 kHz PPO): `REAL_SHUTTLE/train/step32_real_shuttle_4regime_16khz.py`
  - Stage 3b (Real-Shuttle 2-Regime Down-Aim Polish): `REAL_SHUTTLE/train/step32b_real_shuttle_2regime_polish_16khz.py`

---

## 4. Quick-Start Evaluation (Isaac Lab, 16 kHz)

Run the exact held-out `FIXED128` Zones A/B/C1/C2 benchmark (`512` trials, ~2 minutes on RTX 5080):

```bash
PYTHON=/home/autodrive/Isaac/env_isaaclab/bin/python
CKPT_DIR=experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion

$PYTHON -u REAL_SHUTTLE/exp1/run_exp1_real_shuttle.py \
  --headless \
  --mode zone_main --method ours_sim --include-c2 \
  --aero-length-m 4.1 --serve-set fixed128 --dt-clear 1.05 \
  --actor-ckpt REAL_SHUTTLE/champions/step32b_real_shuttle_L41_champion.pt \
  --bridge-ckpt "$CKPT_DIR/step31_running_jump_bridge_v5_champion.pt" \
  --loco-ckpt "$CKPT_DIR/loco_v4_sprint_champion.pt" \
  --loco-calf-nm 35 --bridge-calf-nm 32 \
  --rc-event-residual-s 0.024 --contact-normal-pitch-rad -0.008 \
  --near-gain-radius-m 0.065 --bridge-off-x 0.144 --bridge-off-y 0.0 \
  --loco-sag-x -0.003 --deadband-pos-m 0.005 \
  --early-quiet-r 0.005 --early-quiet-v 0.06 --early-unlock-r 0.014 \
  --kp-xy 4.20 --kd-xy 0.50 --ki-xy 1.00 --i-radius-m 0.10 \
  --vx-fwd 1.65 --vx-bwd 1.20 --vy-max 1.15 --wz-max 1.85 \
  --pre-plant-s 0.14 --pre-plant-r 0.055 \
  --oblique-gain 0.90 --oblique-deadzone-m 0.035 \
  --d-abort-m 0.35 --clamp-pos-err-m 0.35 \
  --t-handoff-nom 0.788 --t-handoff-min 0.788 \
  --zone-bounds 0.06,0.34,0.50,1.20 \
  --batch-size 512 \
  --output /tmp/exp1_step32b_verify
```

Expected output: `Zone A 92.97% | Zone B 89.06% | Zone C1 85.94% | Overall (A+B+C1) 89.32% | Zone C2 30.47% | BMS Safe 100.0%`.
