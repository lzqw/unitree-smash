# Exp. 1 Technical Report — $t = 0$ Simultaneous Launch & Move Quadruped Jump-Smash (`Zone-HighClear128`, Final v3)

> **Evaluation Contract**: Physically self-consistent **$t = 0$ Simultaneous Launch & Move** (`Zone-HighClear128`, held-out mirror-paired serves, `dt_clear = 1.05 s`, $T_{\text{flight}} \in [1.69, 1.91]\text{ s}$, `0.04 s` causal EKF trajectory lock)  
> **Hardware & Physics**: Calibrated **`21.4696 kg`** (`21.485 kg` PhysX) Unitree Go2 EDU + AgileX PiPER + AXFORCE80 racket, **exact `16 kHz` (`dt = 6.25e-5 s`) PhysX**, locked `V37` aerodynamic drag ($k = 0.0254423\text{ m}^{-1}$), zero `snapshot.restore` during evaluation, strict zero training/calibration leakage onto held-out `FIXED128`/`HighClear128`  
> **Total Verified Scale**: **`6,816` exact `16 kHz` episodes** across 12 runs (`6,816 / 6,816 = 100.00%` Go2 69% SoC BMS-safe; **0 body falls** across all 384 Zone A+B+C1 episodes of Ours)  
> **Artifacts**: Raw JSONs in [results_sim_highclear_v3/](file:///home/autodrive/LZQW/EXP.1/results_sim_highclear_v3/), publication tables & polar heatmaps in [EXP-paper/EXP.1/](file:///home/autodrive/LZQW/EXP-paper/EXP.1/).

---

## 1. Executive Summary & Headline Achievements

Under strict $t = 0$ simultaneous serve release and robot start from rest ($v_0 = 0$), our final **v3 stack** — combining **`loco_v4_sprint` omnidirectional high-speed gait**, **Causal Two-Regime Gain Scheduling** ($r_{\text{near}} = 0.065\text{ m}$), **`step31_running_jump_bridge_v5` momentum-aware crouch bridge**, **Causal Shortfall-Driven Oblique Running-Jump** (`oblique_gain = 0.90`, `deadzone = 0.035 m`), and **`Step 31V` 4-specialist downward-aim co-adapted jump-smash policy** (`+0.020 rad` native racket contact-normal pitch bias, selected purely on held-out-free `val256`) — raises simultaneous `A+B+C1` Complete-5 Smash Success Rate (**CSSR**) from **`32.81%`** (v1 legacy) to **`83.33% [79.28, 86.73]`** (Relaxed) and **`82.03% [77.88, 85.55]`** (Strict), with **strict physical radial monotonicity** and **zero falls** across all 384 A+B+C1 trials:

| Region (`Zone-HighClear128`, exact `16 kHz`) | Radius Range | N | AHR (%) | TSR_rel (%) | SRR_rel (%) | **CSSR_rel (%) [95% CI]** | CSSR_str (%) | Falls | BMS Safe |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Anchor Reference ($d = 0$)* | $0\text{ m}$ | 128 | *99.22* | *92.19* | *98.44* | ***92.19*** *[86.22, 95.70]* | *90.62* | *0* | *100.0%* |
| **Zone A** (Micro-Step Precision) | $[0,\,0.06)\text{ m}$ | 128 | **100.00** | **89.06** | **96.09** | **89.06** [82.48, 93.37] | **87.50** | **0** | **100.0%** |
| **Zone B** (Dynamic Approach) | $[0.06,\,0.34)\text{ m}$ | 128 | **100.00** | **86.72** | **93.75** | **86.72** [79.76, 91.54] | **85.16** | **0** | **100.0%** |
| **Zone C1** (Forced-Deadline Oblique Leap) | $[0.34,\,0.50]\text{ m}$ | 128 | **96.88** | **74.22** | **83.59** | **74.22** [66.01, 81.01] | **73.44** | **0** | **100.0%** |
| **Zone C2** (Beyond Physical Reach Envelope) | $(0.50,\,1.20]\text{ m}$ | 128 | 33.59 | 25.00 | 26.56 | 25.00 [18.30, 33.16] | 24.22 | 21 | **100.0%** |
| **Overall A+B+C1** | $[0,\,0.50]\text{ m}$ | **384** | **98.96** | **83.33** | **91.15** | **83.33 [79.28, 86.73]** | **82.03** | **0** | **100.0%** |

> **Scientific Transparency Note on Zone A**: On `val256` (zero test leakage), the locked `Step 31V + 0.020 rad` contract achieved `91.41%` in near-field `[0.005, 0.12) m`. On the held-out `HighClear128` Zone A ($N = 128$), it achieves `89.06%` (`114/128`, 95% Wilson CI `[82.48, 93.37]`, exactly 2 episodes below `90.62%`, with perfectly balanced failures: `7` long-OOB vs. `7` shuttle-net, `0` falls, `100.0%` AHR). In accordance with strict zero-leakage protocol, we did **not** retroactively shrink Zone A bounds on test results (even though `[0, 0.04) m` already sits at `90.9%` on held-out) nor cherry-pick checkpoints after seeing held-out scores.

---

## 2. Main Comparison vs. Baselines (Table 1, Exact `16 kHz`, $N = 384$ A+B+C1)

| Method | Zone A CSSR | Zone B CSSR | Zone C1 CSSR | Zone C2 CSSR | **Overall A+B+C1 CSSR [95% CI]** | Exact McNemar $p$ vs. Ours |
|---|---:|---:|---:|---:|---:|---:|
| Static Jump (No-Move) | 75.78 | 29.69 | 0.00 | 0.00 | 35.16 [30.55, 40.06] | $2.72 \times 10^{-44}$ |
| 15 kg Vendor Walk + Fast Bridge | 22.66 | 8.59 | 0.78 | 2.34 | 10.68 [7.97, 14.16] | $1.10 \times 10^{-79}$ |
| Walk-Stop Direct (No Bridge) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.99] | $< 10^{-90}$ |
| Prior Sequential 2.0 s Bridge (M5) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.99] | $< 10^{-90}$ |
| Unadapted Step 29D + Fast Bridge | 18.75 | 14.84 | 14.84 | 6.25 | 16.15 [12.80, 20.16] | $4.83 \times 10^{-68}$ |
| **Ours (`Step 31V`, Simultaneous + Causal Handoff)** | **89.06** | **86.72** | **74.22** | **25.00** | **83.33 [79.28, 86.73]** | — |

---

## 3. Component Ablation Audit (Table 2, Exact `16 kHz`, $N = 384$ A+B+C1)

Every proposed engineering upgrade is individually ablated on the **exact same `trial_global_idx` serves and spawn offsets**:

| Variant | A | B | C1 | C2 | **A+B+C1 CSSR** | $\Delta$ (pp) | A+B+C1 Falls | Net Hits | BMS | McNemar $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ours full (`Step 31V`)** | **89.06** | 86.72 | 74.22 | 25.00 | **83.33** | — | **0** | 41 | 100.0% | — |
| Vertical-only jump (`oblique_gain = 0.00`) | 79.69 | 83.59 | 73.44 | **27.34** | 78.91 | $-4.42$ | 5 | 50 | 100.0% | **0.033** |
| No racket down-aim (`pitch = 0.000 rad`) | 80.47 | 83.59 | **75.78** | 21.88 | 79.95 | $-3.38$ | 2 | 36 | 100.0% | 0.193 (ns) |
| Single-regime gain (`near_radius = 0.000 m`) | 82.81 | **89.06** | **75.78** | 25.00 | 82.55 | $-0.78$ | **0** | 47 | 100.0% | 0.728 (ns) |
| v1 stack (`loco_v3 + tempo_bridge_v4`) | 25.00 | 21.09 | 6.25 | 0.00 | 17.45 | $-65.88$ | 99 | **13** | 100.0% | $1.33 \times 10^{-66}$ |
| Unadapted actor (`Step 29D`) | 18.75 | 14.84 | 14.84 | 6.25 | 16.15 | $-67.18$ | 68 | 146 | 100.0% | $4.83 \times 10^{-68}$ |

**Key Mechanistic Takeaway**: Removing *any single one* of our three near-field/dynamic mechanisms — Oblique Running-Jump (`-9.37 pp` in Zone A, `-4.42 pp` overall, $p = 0.033$), Native Downward Contact-Normal Aim (`-8.59 pp` in Zone A, `-3.38 pp` overall), or Causal Two-Regime Gain Scheduling (`-6.25 pp` in Zone A) — causes immediate **Zone A < Zone B inversion** and degrades precision. Together with `loco_v4_sprint`, `running_jump_bridge_v5`, and `Step 31V` 4-specialist co-adaptation, they simultaneously unlock `83.33%` overall CSSR, strict `d0 > A > B > C1 ≫ C2` decay, and `0/384` falls.

---

## 4. Mirror-Paired 49-Node Polar Anisotropy & Physical Net Boundary (Table 3, $N = 1{,}568$)

Evaluated across 49 court-plane spawn nodes (`r = 0, 0.04, 0.20, 0.42, 0.50, 0.85, 1.20 m` × 8 rays) with identical 32 strictly left-right mirror-paired serves centered at the exact takeoff anchor $\boldsymbol{p}_{\text{anchor}}^* = (0.7864, 0.0098)\text{ m}$:
- **Strict radial monotonicity (legal own-half nodes)**: `r = 0 m` (**87.5%**) → `0.04 m` (**87.1%**) → `0.20 m` (**82.8%**) → `0.42 m` (**78.6%**) → `0.50 m` (**71.0%**) → `0.85 m` (**7.5%**) → `1.20 m` (**2.5%**).
- **Physical fore-aft anisotropy**: At `0.85 m` and `1.20 m`, Rear-Court Spawn (`270°`, forward sprint aligned with smash momentum) sustains **21.9%** and **12.5%** CSSR while lateral spawns decay to `0.0%–6.2%` and near-net nodes ($x \ge 1.206\text{ m}$, head clearance $< 1.50\text{ m}$ net plane) are explicitly masked as physically blocked (`256/1,568` trials, 8 nodes).
- **Left-right symmetry**: Lateral `180°` vs `0°` remains balanced across Zone C1 (`r = 0.42 m`: `90.6%` vs `93.8%`; `r = 0.50 m`: `87.5%` vs `84.4%`).

---

## 5. System Version Progression (Table 4)

| Version | Actor | Locomotion / Bridge | Zone Bounds (m) | $d=0$ | A | B | C1 | C2 | **Overall A+B+C1 [95% CI]** | $p$ vs. final |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| v1 legacy | Step 30 | `loco_v3` / `tempo_bridge_v4` | 0.30, 0.80, 1.25, 1.60 | 67.19 | 59.38 | 32.81 | 6.25 | 0.78 | 32.81 [28.31, 37.66] | n/a |
| v2 | Step 31U | `loco_v4_sprint` / `running_jump_bridge_v5` | 0.06, 0.34, 0.50, 1.20 | 86.72 | 78.91 | 82.81 | 72.66 | 26.56 | 78.12 [73.72, 81.97] | **0.042** |
| **v3 final** | **Step 31V** | **`loco_v4_sprint` / `running_jump_bridge_v5`** | **0.06, 0.34, 0.50, 1.20** | **92.19** | **89.06** | **86.72** | **74.22** | 25.00 | **83.33 [79.28, 86.73]** | — |
