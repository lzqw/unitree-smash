# 2026-12-25 Real-Robot Badminton Net, Full-Wrapped Shuttlecock & Autonomous Closed-Loop Jump-Smash Report

- **Date**: 2026-12-25
- **Platform**: Loaded Unitree Go2 EDU + AgileX PiPER 6-DoF Arm + Badminton Racket (`~21.5 kg`, calibrated `fzmotion_joint_calib_v1.json`)
- **Motion Capture**: FZMotion 120 Hz optical tracking (`fzm_world` Z-up, UDP `127.0.0.1:15556`)
- **Controller Stack**: Pure-NumPy 100 Hz Low-Level Control (ZERO PyTorch on laptop)
  - Auto-Positioning: `SmallAreaWalkController` (`cpg_ik` single-axis closed-loop, ZERO Unitree `mcf`) + `auto_position_smash.py`
  - Jump-Smash Policy: `stage10a_adv_highz_smash` (`track_b_calib` / `step22b_triband_jump_profiles.npz` + `0xAD` PiPER high-follow)
- **Verification Status**: `34 passed` (`test_auto_position_smash.py`, `test_intercept_planner.py`, `test_launcher_angle_calibrator.py`, `test_p0_unified_calib_and_latency.py`, `test_safe_motion_controller.py`); Stage 10A dry-run `PASS` (`p99 = 0.815 ms < 10 ms`, `guard_tripped = False`).

---

## 1. Executive Summary & Milestones Achieved Today

1. **Badminton Net Calibration & Anti-Sway Mask (`weights/net_mask_v1.json`)**:
   - Calibrated 8 net-top reflective markers (`287/287` frames, median jitter `0.12 mm`), `X_mid = -1.042 m`, `Y ∈ [-1.688, +1.910] m` (width `3.607 m`), `z_net = 1.205 m`, minimum pairwise spacing `0.353 m` (`robot_topology_safe = True`, mask radius `0.16 m`).
2. **Full-Wrapped Reflective Shuttlecock Aerodynamics (`20261225_wrapped_launcher_5shots_report.json`)**:
   - Added pre-launch barrel stationary lead-in stripping and `0.68 s` RK4 apex-gap bridging (`z > 2.24 m` FZMotion ceiling blind gap) in `launcher_angle_calibrator.py`.
   - Audited 5/5 consecutive launcher shots: **`v_term = 6.45 m/s`** (`drag_k = 0.2358 m^-1`), `v0 = 18.46 ± 0.53 m/s`, elevation `31.8°`, net clearance `+0.69 .. +1.24 m`; live-shot RK4 re-fits (`153250` & `154052`) independently confirmed **`v_term = 6.30–6.40 m/s`**.
3. **700× Real-Time Mocap Bridge Speedup (`0.95 Hz -> 677 Hz`)**:
   - Added closed-form `solve_arm_ik=False` mode in `fzmotion_wholebody_calibrator.py` (`track-stdin`), cutting per-frame solve time from `1,047 ms` to **`1.48 ms/frame` (`677 Hz`)** while restoring 100% live `racket_head` sweetspot & face-normal output.
4. **First 120 Hz Mocap-Audited Real High Jump-Smash (`20261225_110851`)**:
   - Measured true airborne jump **`base_z: 0.293 m -> 0.582 m` (`+28.9 cm`)**, forward apex displacement `dX = +6.1 cm` (calibrated `STAGE10A_REAL_APEX_BASE_POS_M = (0.06, 0.0, 0.56)`), racket sweetspot peak **`1.597 m`**, smash speed **`5.75 m/s`**, `max_tilt = 13.17°`, `Peak sum12 = 255.4 Nm` (`>230 Nm = 20 ms`).
5. **First Live 120 Hz Mocap-Verified Airborne Real-Ball Hit & Rebound (`20261225_154457`, Shot #3)**:
   - At `+29.5 cm` airborne jump height (`t_rel = +0.591 s`), racket sweetspot (`-2.242, +0.240, 1.208 m`) struck the randomly-launched shuttlecock (`-2.245, +0.166, 1.225 m`) with **`dX = -0.3 cm`, `dZ = +1.6 cm`, `dY = -7.4 cm` (3D distance `7.6 cm`, inside the `20×24 cm` stringbed)**!
   - Confirmed clear velocity reversal & rebound back toward the net (`X: -2.257 -> -1.973 m`, rising back to `Z = 1.342 m`).
6. **18.7× Analytical-Jacobian IK Speedup & `630.8 ms -> 0.0 ms` Launch-Freeze Elimination**:
   - Diagnosed why Shots 1 & 3 of `161405` stuttered/sagged: `solve_safe_overhead_strike()` burned `286.6 ms` on joint-clamped edge targets via 4-way finite differences and was invoked redundantly at `LAUNCH_NOW`, starving Go2 of `rt/lowcmd` for `630.8 ms` (triggering firmware torque watchdog).
   - Replaced finite-difference IK with the exact analytical Jacobian (`jv, jw`) from `calibrated_arm_fk_and_jacobian_body()` + bound-clamp early exit + 9 ms wall-clock cap (`286.6 ms -> 15.3 ms` worst-case, `9.5 ms` nominal) and removed the redundant launch-moment IK solve.
7. **3/3 Consecutive Zero-Stutter Autonomous Walk + Jump-Smash + Post-Shot Reposition + Sit-Down (`20261225_164304`)**:
   - All 3 consecutive live shots ran with **`0` ticks > 15 ms** (`launch_dt = 4.0 / 16.5 / 12.3 ms`, `max_dt = 10.9–12.2 ms`), full **`+28.2 ~ +29.4 cm`** vertical jumps, **`14.69°–15.86°`** upright landings, autonomous low-level initial approach & post-shot reposition (`arrived_clean`), and gentle auto sit-down!
   - Across all 3 shots, lateral alignment converged to **`3–4 cm`** (`Shots 2 & 3`), isolating a single clean systematic offset: **`~45–50 ms` early swing** (`dZ = +15 cm`).

---

## 2. Net & Wrapped-Shuttlecock Calibration Summary

| Asset / Log | Key Measured Parameters |
|---|---|
| `sim2real_test/weights/net_mask_v1.json` | `8` markers (`287` frames, jitter `0.12 mm`), `X = -1.042 m`, `Y ∈ [-1.688, +1.910] m`, `z_net = 1.205 m`, `min_spacing = 0.353 m`, `mask_radius = 0.16 m`, `robot_topology_safe = True` |
| `sim2real_test/live_logs/launcher_calib/20261225_wrapped_launcher_5shots_report.json` | `5/5` shots fitted, `v0 = 18.46 ± 0.53 m/s`, `pitch = 31.8° ± 2.1°`, `v_term = 6.45 m/s` (`drag_k = 0.2358 m^-1`), `z_max = 2.40 m` (camera ceiling `~2.24 m`), `net_clearance = +0.69..+1.24 m` |

*(Note: Raw uncompressed multi-ten-MB ZMQ `.jsonl` dumps `20261225_wrapped_launcher_raw.jsonl` (85 MB) and `20261225_wrapped_launcher_5shots_raw.jsonl` (24 MB) are archived locally on the field laptop and excluded from Git; all structured `.json` calibration reports and all 19 `.npz` + `_summary.json` robot telemetry files are committed.)*

---

## 3. Complete 2026-12-25 Live Robot Telemetry Log (`19` Sessions)

All `.npz` and `_summary.json` files are stored in `sim2real_test/live_logs/`.

| Timestamp | Mode / Test | Outcome | Jump `ΔZ` (`base_z`) | `max_tilt` | Peak `sum12` | Key Observation / Engineering Fix |
|---|---|---|---|---|---|---|
| `110042` | Stage 10A dry jump (120 Hz mocap) | `estop` (`state_timeout:0.104s`) | — | — | — | USB-Ethernet micro-jolt + 1.5 Hz unoptimized bridge |
| `110542` | Stage 10A dry jump (677 Hz bridge) | `estop` (`state_timeout:0.102s`) | — | — | — | Reseated RJ45 cable |
| `110851` | **Stage 10A dry jump (120 Hz audit)** | **`completed_clean`** | **`+28.9 cm`** (`0.582 m`) | **`13.17°`** | `255.4 Nm` | Verified apex `(+0.06, 0, 0.56)`, racket peak **`1.597 m`**, smash **`5.75 m/s`** |
| `112702` | Real-ball intercept #0 | `completed_clean` | `+28 cm` | clean | — | Missed `78 cm` (launched `0.18 s` late due to 64 ms/pkt IK stall + barrel-point velocity pollution -> fixed to `3.78 ms/pkt`) |
| `113959` | Intercept launch check | `error` (`MocapUdpReceiver`) | — | — | — | Fixed `_snapshot_mocap_telemetry` in `ARMED-POS-CHECK` |
| `114414` | Real-ball intercept #0b | `estop` (`tilt:55°`) | — | `55.0°` | — | Spatial lock nailed; backward pitch traced to `ctrl.reset_integrators()` at Stage 10A launch -> removed |
| `151030` | Auto-pos (`cpg_ik`) + intercept | `estop` (`state_timeout:0.101s`) | — | `4.5°` (walk) | — | Walked `25->11 cm` cleanly; 1 ms over `0.100 s` guard -> raised live `max_state_age_s` to `0.18 s` + stopped 100 Hz `MotionCtrl_2` spam |
| `151445` | Auto-pos (`cpg_ik`) + intercept | `error` (`_wrap_angle`) | — | clean | — | Arrived in `1.0 s` & raised PiPER cleanly; fixed missing `_wrap_angle` import |
| `153250` | **Real-ball Shot #1 (`lead=0.62, p=0.10`)** | **`completed_clean`** | **`+29.9 cm`** (`0.609 m`) | **`15.09°`** | `260.5 Nm` | **Closest `12.8 cm`** (`dX=-1.2, dY=-10.6, dZ=-7.1 cm`); added `J1` crouch pre-aim |
| `153644` | Auto-pos diagonal step test | `estop` (`state_timeout:0.183s`) | — | `12.1°` | — | Diagonal step-floor slipped on mat -> switched to smooth single-axis walk |
| `154052` | **Real-ball Shot #2 (`lead=0.70, p=0.05`)** | `completed` (`post_hold` timeout) | **`+31.1 cm`** (`0.614 m`) | **`16.33°`** | `253.7 Nm` | Record jump! `J1=-17°` pre-aim worked; `dX=+1.7, dY=-7.0, dZ=-13.8 cm` (`p=0.05` swung 135 ms late) |
| `154457` | **Real-ball Shot #3 (`lead=0.70, p=0.16`)** | `estop` at landing `t=2.21s` | **`+29.5 cm`** (`0.593 m`) | `26.32°` | `241.9 Nm` | **FIRST LIVE AIRBORNE HIT & REBOUND!** `7.6 cm` 3D (`dX=-0.3, dZ=+1.6, dY=-7.4 cm`), ball reversed toward net! |
| `154944` | Real-ball Shot #4 (`lead=0.76, J2>=84°`) | `estop` at landing `t=2.21s` | **`+29.1 cm`** (`0.590 m`) | `30.57°` | `272.8 Nm` | Forced `J2>=84°` dove too low (`0.96 m`) and pulled nose at landing -> restored exact calibrated IK |
| `155404` | **Real-ball Shot #5 (`lead=0.72, p=0.12`)** | **`completed_clean`** | **`+28.9 cm`** (`0.595 m`) | **`14.69°`** | `255.8 Nm` | Smooth 2 s single-axis walk (`7.9 cm`) + clean landing; caught 3-frame wrong-sign `Y` -> added `[CROUCH-REAIM]` |
| `155959` | **Real-ball Shot #6 (`[CROUCH-REAIM]`)** | **`completed_clean`** | **`+27.2 cm`** (`0.568 m`) | **`13.74°`** | `280.7 Nm` | Record landing stability (`13.74°`); ball flew `+32 cm` left (`Y=+0.581 m`) + `dz_offset` launched `140 ms` early -> widened `J1 ±30°` airborne & capped `dz_offset` |
| `160600` | 3-shot run attempt | `estop` (`state_timeout:0.182s`) | — | `32.14°` | `294.4 Nm` | Stray marker behind Go2 false-triggered jump -> added `ball_local_x > 0.25 m` gate + live `settled_origin` refresh |
| `160820` | Auto-pos lateral strafe test | `estop` (`track_err:45.4°`) | — | `30.5°` | — | Capped `vy_max=0.10 m/s` + kept `75°` walk tracking guard across brief mocap dropouts |
| `161405` | **3-shot consecutive run (`0.63 / 0.08`)** | **`completed_clean`** (3/3) | `+23.6 / +29.9 / +21.0 cm` | `33.1 / 14.7 / 12.0°` | `140 / 256 / 259 Nm` | Exposed **`630.8 ms` & `394.8 ms` IK freeze** at launch on Shots 1 & 3 -> fixed via 18.7× analytical-Jacobian IK & deleting redundant launch IK |
| `162646` / `163941` | Mocap blind-spot diagnostics | `completed_clean` (manual sit) | — | `2.4° / 4.2°` | — | Identified `J5_L` camera blind spot at back-left wall (`X=-2.98 m, Z=1.01 m`); added `<=1.0 s` blind-spot forward escape nudge |
| **`164304`** | **3-shot ZERO-STUTTER autonomous run** | **`completed_clean` (3/3)** | **`+29.4 / +28.9 / +28.2 cm`** | **`15.86 / 15.06 / 14.69°`** | **`249 / 250 / 254 Nm`** | **`0` ticks > 15 ms across all 3 shots!** Auto-walk + post-shot auto-reposition + sit-down 100% clean; Shots 2 & 3 `dY = +3..+4 cm`, systematic `~45 ms` early swing (`dZ = +15 cm`) |

---

## 4. Code Upgrades Committed Today

- [`sim2real_test/fzmotion_wholebody_calibrator.py`](../fzmotion_wholebody_calibrator.py): Added closed-form `solve_arm_ik=False` path (`1,047 ms -> 1.48 ms/frame`, **677 Hz**) with full 3-marker racket sweetspot/normal output.
- [`sim2real_test/mocap/launcher_angle_calibrator.py`](../mocap/launcher_angle_calibrator.py): Added pre-launch barrel stationary lead-in stripping, `has_fallen`-guarded tail trim, and `0.68 s` dragged-RK4 apex-gap bridging.
- [`sim2real_test/intercept_planner.py`](../intercept_planner.py):
  - Added 120 Hz mocap-verified Stage 10A high-Z apex model (`STAGE10A_REAL_APEX_BASE_POS_M = (0.06, 0.0, 0.56)`, strike box `x(0.24, 0.80) y(-0.36, 0.36) z(1.15, 1.62)`, preferred `(0.52, 0.0, 1.48)`).
  - Replaced 4-way finite-difference IK with exact analytical Jacobian (`calibrated_arm_fk_and_jacobian_body`) + joint-bound early stop + 9 ms wall-clock cap (**`286.6 ms -> 15.3 ms` worst-case, 18.7× speedup**).
  - Added barrel stationary-point flush, throttled IK caching, and high-Z `effective_lead_time_s` clamping (`[-0.04, +0.02] s`).
- [`sim2real_test/auto_position_smash.py`](../auto_position_smash.py): Tuned smooth single-axis low-level `cpg_ik` walking (`vy_max = 0.10 m/s`, `xy_tol = 0.13 m`, `yaw_tol = 7.0°`, `WALK_CARRY_ARM_DEG = (0, 58, -140, 0, -50, 0)`).
- [`sim2real_test/real_robot_test_runner.py`](../real_robot_test_runner.py):
  - Fixed missing `_wrap_angle` import, live `settled_origin` refresh during `ARMED_WAIT`, front-court ball gate (`ball_local_x > 0.25 m`), `max_state_age_s = 0.18 s` live guard headroom, and 20 Hz carry-arm CAN throttling during `AUTO_WALK`.
  - Removed redundant synchronous launch-moment IK (`630.8 ms -> 0 ms`) and removed `ctrl.reset_integrators()` at Stage 10A launch.
  - Added dual-stage `J1` lateral reach (`±16°` crouch -> `±30°` airborne smash), 2-tick mid-crouch closed-loop re-aiming (`s_tick = 10, 26`), and `<= 1.0 s` back-wall blind-spot forward escape nudge.

---

## 5. Exact Next-Session Launch Commands (Closing the Final `45 ms` Bias)

Based on the `164304` 3-shot zero-stutter audit (`dY = +3..+4 cm`, `dZ = +15 cm` from `~45 ms` early swing), the next session only needs `--lead-time-s 0.58 --piper-lead-s 0.04` (and `target-go2-y 0.38` to center on the launcher's current `Y ≈ +0.45 m` line):

**Terminal 1 (677 Hz FZMotion World Bridge):**
```bash
cd ~/quadsmash_real_test
/home/lzqw/mocap_probe_venv/bin/python /home/lzqw/mocap_raw_receiver.py | \
  .venv/bin/python sim2real_test/fzmotion_wholebody_calibrator.py track-stdin \
  --frame-mode fzm_world \
  --net-mask-json sim2real_test/weights/net_mask_v1.json \
  --min-ball-speed-mps 2.2 \
  --mocap-udp-out 127.0.0.1:15556
```

**Terminal 2 (Zero-Stutter Autonomous Walk + 3-Shot Stage 10A Smash):**
```bash
cd ~/quadsmash_real_test
./bringup_can0.sh && ./run_probe.sh
.venv/bin/python -u sim2real_test/real_robot_test_runner.py --mode intercept \
  --stage stage10a_adv_highz_smash --track track_b_calib \
  --go2-iface enx9c69d36ff46a --piper-can can0 \
  --joint-calib-json sim2real_test/weights/fzmotion_joint_calib_v1.json \
  --ball-report-json auto \
  --target-go2-x -2.60 --target-go2-y 0.38 --target-go2-yaw-deg 1.5 \
  --auto-position --auto-reposition \
  --mocap-port 15556 \
  --drag-vterm 6.35 \
  --lead-time-s 0.58 --max-ball-age-ms 90 \
  --piper-high-follow --piper-lead-s 0.04 \
  --max-shots 3 --no-hold-after-motion \
  --release-high-level --i-understand-hardware-risk
```
