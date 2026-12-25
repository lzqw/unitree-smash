# RealMatchSmash128: Real-Match Incoming Trajectories, Online Causal Joint Intercept–Takeoff Planning & Exp. 1 / Exp. 2 Evaluation Report

> **Strict Isolation Guarantee**: All code lives in `/home/autodrive/LZQW/REAL_SHUTTLE/real_match_smash/` and all data, tables, and figures live in `/home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/`. Prior frozen directories (`EXP1_correct/`, `EXP1_correct_v2/`, `REAL_SHUTTLE/EXP.1/`, `REAL_SHUTTLE/EXP.2/`) were NEVER modified.

---

## 1. Diagnosis of Legacy `FIXED128` Limitations vs. `RealMatchSmash128` Redesign

Under exact BWF feathered shuttlecock aerodynamics ($m = 5.2\text{ g}$, $L = 4.1\text{ m}$, $k = 1/L = 0.2439\text{ m}^{-1}$, $v_T = 6.342\text{ m/s}$), legacy `FIXED128` placed the robot at a fixed near-net strike plane ($x^* = 1.10\text{ m}$, $d_{\mathrm{net}} = 0.40\text{ m}$) against a single-archetype skyscraper clear ($z_{\mathrm{apex}} = 5.81\text{ m}$ at $+1.66\text{ m}$ over opponent half, $-80.8^\circ$ near-vertical plunge, unhit landing only $0.63\text{ m}$ past the net — $1.35\text{ m}$ short of the $1.98\text{ m}$ short service line). Because the ball plunged nearly vertically right at the net, Ground Hit ($z \approx 1.24\text{ m}$) only lagged by $+8\text{ cm}$ and $+95\text{ ms}$, compressing the tactical contrast between Jump-Smash and Ground Hit.

**`RealMatchSmash128` (`real_match_smash128_spec.json`, strictly held-out `seed = 20261225`, paired with disjoint validation set `real_match_val128_spec.json`, `seed = 20269999`)** constructs **4 authentic match-triggering jump-smash archetypes × 16 strictly left-right mirror-paired serves = 128 trajectories**, obeying BWF strike-height realism:

| Metric | Legacy `FIXED128` | New `RealMatchSmash128` (4 Archetypes) | Improvement |
|---|---:|---:|---|
| Archetypes | 1 (High clear only) | 4 (`defensive_net_lift`, `short_flick_serve`, `mid_court_half_clear`, `rear_attack_clear`) | Full match diversity |
| Opponent Launch Distance from Net ($d_0$) | $4.51\text{–}6.29\text{ m}$ (mean $5.44\text{ m}$) | $1.70\text{–}6.50\text{ m}$ (mean $4.39\text{ m}$) | Front-net to backcourt |
| Opponent Contact Height ($z_0$) | Generic mid-height | BWF-authentic: serve $\le 1.15\text{ m}$, net lift $0.78\text{–}0.98\text{ m}$, overhead clears $2.00\text{–}2.58\text{ m}$ | Real match mechanics |
| Apex Height ($z_{\mathrm{apex}}$) & Net Offset | $5.81\text{ m}$ ($+1.66\text{ m}$ opp.) | $3.01\text{–}4.22\text{ m}$ (mean $3.53\text{ m}$; net lift peaks right over net at $+0.07\text{–}0.30\text{ m}$) | Realistic rally arc |
| Entry Angle at Intercept | $-80.8^\circ$ (near-vertical) | $-59.5^\circ$ to $-73.6^\circ$ (mean $-65.6^\circ$) | Flatter real-match descent |
| Unhit Ground Landing Past Net | $0.58\text{–}0.69\text{ m}$ (mean $0.63\text{ m}$) | $1.18\text{–}1.73\text{ m}$ (mean $1.51\text{ m}$, up to $1.73\text{ m}$; total span up to $8.23\text{ m}$) | $\mathbf{2.4\times}$ deeper |
| Robot Strike Plane ($d_{\mathrm{net}}^*$) | Fixed $0.40\text{ m}$ ($x^*=1.10\text{ m}$) | Per-ball joint optimum $0.80\text{–}1.04\text{ m}$ (mean $0.93\text{ m}$, $x^*\approx 0.57\text{ m}$) | $\mathbf{2.3\times}$ farther from net |
| Robot Takeoff Anchor ($x_{\mathrm{anchor}}^*$) | $0.786\text{ m}$ ($0.71\text{ m}$ from net; $90^\circ$ net-blocked cutout) | $0.15\text{–}0.38\text{ m}$ (mean $0.26\text{ m}$, **$1.24\text{ m}$ from net**) | **0% net cutout across full 360°** |
| Lateral Court Coverage ($y_{\mathrm{hit}}^*$) | Fixed anchor $y=0.01\text{ m}$, $|y|\le 0.18\text{ m}$ | $|y|\in [0.015, 0.258]\text{ m}$, 2D $(x,y)$-centered anchor | Symmetric sweet-spot strikes |
| Spatial & Temporal Lead vs. Ground Hit | $+8\text{ cm}$, $-95\text{ ms}$ | **$+23.5\text{ cm}$ ($\mathbf{2.9\times}$), $-128\text{ ms}$** | Strongly amplified tactical edge |

---

## 2. 100% Causal Online Joint Intercept & Takeoff Planner

At $t = \delta_{\mathrm{obs}} = 40\text{ ms}$ after simultaneous $t = 0$ launch, using **only** live observed shuttlecock state $(\boldsymbol{p}_b, \boldsymbol{v}_b)$ and robot pose $\boldsymbol{p}_r$ (zero oracle future labels), `online_causal_joint_plan_batch()` executes vectorized exact BWF RK4 rollouts ($N = 128$ in $29.8\text{ ms}$, $128/128$ valid) and jointly selects per trajectory:
1. **Optimal Strike Point & Time** $(\boldsymbol{p}_{\mathrm{hit}}^*, t_{\mathrm{hit}}^*)$ across the certified Go2+PiPER aerial sweet band $z \in [1.79, 1.845]\text{ m}$, coupling downward line-of-sight smash geometry with remaining locomotion reachability margin $\Phi_{\mathrm{reach}}(\|\boldsymbol{p}_{\mathrm{takeoff}}^* - \boldsymbol{p}_r\|, t_{\mathrm{hit}} - t_{\mathrm{ho,min}})$;
2. **2D Translation-Invariant Takeoff Anchor** $\boldsymbol{p}_{\mathrm{takeoff}}^* = (x_{\mathrm{hit}}^* - 0.3136\text{ m},\; y_{\mathrm{hit}}^* + 0.0098\text{ m})$, aligning `env.goal_position_w` and `FastCrouchBridge` in both $x$ and $y$ so every strike enters the robot's symmetric maximum-power sweet spot;
3. **Certified Takeoff Entry State** $s_{\mathrm{entry}}^*$: dynamic handoff window $[0.788 \to 0.708]\text{ s}$, unrelaxed hardware-safe abort radius $d_{\mathrm{abort}} = 0.16\text{ m}$, causal backward pre-brake $v_x < -0.24\text{ m/s}$, and distance-adaptive net-clearance pitch bias $\theta_{\mathrm{pitch}}^*(d_{\mathrm{net}}^*) \in [-0.112, -0.075]\text{ rad}$ strictly inside `FullRacketRallyControllerV4`'s certified $[-0.12, +0.12]\text{ rad}$ manifold.

---

## 3. `Step 32D` Real-Match Exact-16 kHz PPO Adaptation

Initialized from `Step 32C` and trained strictly on zero-leakage procedural real-match serves (512 parallel exact-16 kHz lanes, strict `--real-hw-caps`, 12 iterations, validated on disjoint `RealMatchVal128`), `Step 32D` lifted `RealMatchVal128` Zone A `CSSR` from `13.28%` $\to$ `92.19%` (`0/128` falls), Zone B from `28.12%` $\to$ `90.62%` (`0/128` falls), outgoing speed from `5.18` $\to$ `7.20 m/s`, and elevation from `-14.3°` (net-clipping at $d_{\mathrm{net}}=0.93\text{ m}$) $\to$ `-8.0°` (clean net-clearing downward smash) while maintaining `512/512` 100% BMS safety (`169.4 Nm` peak applied).

---

## 4. Experiment 1 Results (Held-Out `RealMatchSmash128`, Exact 16 kHz, `--real-hw-caps`, $d_{\mathrm{abort}} = 0.16\text{ m}$)

| Method | Zone A $[0,0.08)$ m (AHR / TSR / SRR / **CSSR**) | Zone B $[0.08,0.20)$ m | Zone C1 $[0.20,0.30]$ m | Zone C2 $(0.30,0.65]$ m | Overall A+B+C1 ($N=384$) **CSSR [95% CI]** | McNemar $p$ vs. Ours |
|---|---|---|---|---|---|---|
| Static Jump (No-Move) | 100.0 / 95.3 / 96.1 / **95.31** | 88.3 / 37.5 / 44.5 / **32.81** | 34.4 / 14.1 / 22.7 / **11.72** | 1.6 / 0.0 / 0.0 / **0.00** | **46.61%** [41.68, 51.61] | $4.40 \times 10^{-35}$ |
| Ours w/o Joint Planner (Fixed Plane) | 76.6 / 29.7 / 24.2 / **21.88** | 66.4 / 21.9 / 20.3 / **17.19** | 57.8 / 23.4 / 24.2 / **20.31** | 4.7 / 0.0 / 0.0 / **0.00** | **19.79%** [16.11, 24.07] | $5.25 \times 10^{-63}$ |
| Step 32C (Legacy $d_{\mathrm{net}}=0.40$ m) + Joint Plan | 99.2 / 37.5 / 37.5 / **37.50** | 100.0 / 47.7 / 43.8 / **42.97** | 93.8 / 42.2 / 37.5 / **35.16** | 6.3 / 3.1 / 3.1 / **3.12** | **38.54%** [33.81, 43.50] | $2.96 \times 10^{-39}$ |
| **Ours (Step 32D + Online Joint Plan)** | **100.0 / 96.9 / 96.9 / 96.88** | **97.7 / 85.2 / 87.5 / 85.16** | **89.1 / 64.1 / 60.2 / 60.16** | **6.3 / 3.9 / 4.7 / 3.91** | **80.73%** [76.49, 84.36] | — |
| *Ours Joint Anchor ($d=0$, $N=128$)* | — | — | — | — | **100.00%** [97.09, 100.00] | — |

- **Strict monotonic physics-driven decay**: `d=0 (100.00%) > Zone A (96.88%) > Zone B (85.16%) > Zone C1 (60.16%) >> Zone C2 (3.91%)`, `Overall A+B+C1 = 80.73%`.
- **100% Real-Hardware Safety (1 kHz audit)**: `max_sum12_comp = 276.3–277.5 Nm (< 288.1 Nm)`, `max_gt230_comp = 31–32 ms (< 40 ms)`, `max_ht_vel = 27.8 rad/s (< 30.1 rad/s)`, `mean_calf_sat = 0.0%`, `100.0% BMS safe`, `0` falls in `d=0` and `Zone A`.

---

## 5. Experiment 2 Results (Matched Head-to-Head on Bit-Identical `RealMatchSmash128` & Initial Poses)

| Regime | Modality | HR (%) | LRS (%) | $z_{\mathrm{hit}}$ (m) | $d_{\mathrm{net}}$ (m) | $t_{\mathrm{int}}$ (s) | $\theta_{\mathrm{out}}$ ($^\circ$) | $v_{\mathrm{out}}$ (m/s) | $d_{\mathrm{land}}$ (m) | $T_{\mathrm{opp}}$ (s) | **DSR (%)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **$d=0$ ($N=128$)** | Ground Hit (Nominal) | 99.22 | 96.09 | 1.251 | 1.163 | 1.294 | $+44.4$ | 5.85 | 1.61 | 0.694 | 0.00 |
| | Ground Hit (Optimal) | 99.22 | 84.38 | 1.248 | 1.163 | 1.294 | $+37.5$ | 5.95 | 1.87 | 0.711 | 0.00 |
| | **Ours (Jump-Smash)** | **100.00** | **98.44** | **1.870** | **0.928** | **1.166** | **$-7.2$** | **7.34** | **2.02** | **0.482** | **98.44** |
| **Zone A ($N=128$)** | Ground Hit (Nominal) | 97.66 | 95.31 | 1.249 | 1.163 | 1.294 | $+43.6$ | 6.04 | 1.70 | 0.710 | 0.00 |
| | Ground Hit (Optimal) | 98.44 | 89.06 | 1.246 | 1.165 | 1.295 | $+37.9$ | 5.95 | 1.81 | 0.701 | 0.00 |
| | **Ours (Jump-Smash)** | **100.00** | **95.31** | **1.870** | **0.928** | **1.166** | **$-7.5$** | **7.43** | **2.06** | **0.484** | **94.53** |
| **Zone B ($N=128$)** | Ground Hit (Optimal) | 100.00 | 90.62 | 1.248 | 1.164 | 1.294 | $+38.4$ | 5.98 | 1.81 | 0.700 | 0.00 |
| | **Ours (Jump-Smash)** | **97.66** | **85.94** | **1.873** | **0.927** | **1.165** | **$-9.2$** | **7.29** | **2.02** | **0.476** | **83.59** |
| **Overall A+B+C1 ($N=384$)** | Ground Hit (Optimal) | 99.48 | 89.06 | 1.247 | 1.164 | 1.294 | $+37.8$ | 5.95 | 1.83 | 0.701 | 0.00 |
| | **Ours (Jump-Smash)** | **95.57** | **79.95** | **1.872** | **0.928** | **1.167** | **$-8.8$** | **7.25** | **2.05** | **0.485** | **77.86** |

**Paired Statistical Significance (`Ours Jump-Smash` vs. `Ground Hit Optimal`, Overall A+B+C1 $N=384$ & $d=0$ $N=128$)**:
- **Downward Smash Rate (`DSR`)**: $98.44\%$ vs. $0.00\%$ ($p = 2.35 \times 10^{-38}$ at $d=0$); $77.86\%$ vs. $0.00\%$ ($p = 1.96 \times 10^{-90}$ overall).
- **Legal Return Rate (`LRS`) at $d=0$**: $98.44\%$ vs. $84.38\%$ (**$+14.06\text{ pp}$**, McNemar $p = 1.21 \times 10^{-4}$).
- **Outgoing Launch Angle ($\theta_{\mathrm{out}}$)**: $-44.8^\circ$ to $-46.7^\circ$ steeper downward (Wilcoxon $p = 1.43 \times 10^{-61}$).
- **Outgoing Shuttle Speed ($v_{\mathrm{out}}$)**: $+1.28$ to $+1.48\text{ m/s}$ ($+22\%\text{–}25\%$ faster, Wilcoxon $p = 8.58 \times 10^{-51}$).
- **Opponent Reaction Time ($T_{\mathrm{opp}}$)**: $-221$ to $-233\text{ ms}$ ($-31.5\%\text{–}32.2\%$ shorter, Wilcoxon $p = 3.52 \times 10^{-47}$).

---

## 6. Generated Deliverables (`/home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/`)
- Benchmark Specifications: `real_match_smash128_spec.json` (held-out), `real_match_val128_spec.json` (disjoint validation)
- Exp. 1 Tables: `table1_rms_exp1_relaxed.{tex,pdf,png,csv}`, `table1_rms_exp1_strict.{tex,pdf,png,csv}`
- Exp. 2 Tables: `table2_rms_exp2_tactical.{tex,pdf,png,csv}`
- Figures:
  - `fig_trajectory_redesign_comparison.png` (Legacy `FIXED128` vs. `RealMatchSmash128` 4 archetypes & outgoing cones)
  - `polar_cssr_heatmap_real_match.{png,pdf}` (Full 360° unclipped polar reachability heatmap, 1,920 polar + 640 zone/d0 trials)
  - `fig_exp2_tactical_kinematics_real_match.{png,pdf}` (4-panel tactical kinematics & 4-archetype breakdown)
  - `fig_exp2_spatial_reachability_real_match.{png,pdf}` (Lethal Jump-Smash envelope vs. Ground-Hit fallback curve)
  - `fig_step32d_training_curve.{png,pdf}` (Exact-16 kHz PPO convergence under strict `--real-hw-caps`)
- Master Data Archive: `real_match_smash_all_results.json`
