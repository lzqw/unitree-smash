# Exp. 1 — Real Feathered Shuttlecock ($L = 4.1\text{ m}$) Dynamic Move-to-Takeoff Jump-Smash Benchmark

> **Exact `16 kHz` PhysX** (`dt = 62.50 µs`), **True Feathered Badminton Shuttlecock Aerodynamics** ($m = 5.2\text{ g}$, aerodynamic characteristic length $L = 4.1\text{ m}$, quadratic drag $k = 1/L = 0.243902\text{ m}^{-1}$, terminal speed $v_T = 6.342\text{ m/s}$, ETH *Science Robotics* 2025), **Calibrated `21.4696 kg` Go2 EDU + AgileX PiPER + AXFORCE80 64-String Racket**, `1.524 m` suspended net at $x = 1.50\text{ m}$, **`100.00%` Go2 69% SoC BMS safe across all 7,328 held-out episodes**.  
> Legacy low-drag (`native-shuttle-v2`, $k = 0.0254423\text{ m}^{-1}$) results in `/home/autodrive/LZQW/EXP-paper/EXP.1/` are 100% preserved untouched.

---

## 1. Main Benchmark Results (Table 1 — Relaxed & Strict Complete-5, $N = 384$ Held-Out `FIXED128`)

All methods are evaluated under the identical $t = 0$ simultaneous serve-launch & robot-motion contract (`obs_delay = 0.04 s`, causal RK4 trajectory prediction using $k = 0.243902\text{ m}^{-1}$, $T_{\mathrm{flight}} \in [1.69, 1.91]\text{ s}$, `dt_clear = 1.05 s`, mirror-paired left/right serves).

| Method | Zone A `[0, 0.06) m` CSSR (%) | Zone B `[0.06, 0.34) m` CSSR (%) | Zone C1 `[0.34, 0.50] m` CSSR (%) | Zone C2 `(0.50, 1.20] m` CSSR (%) | Overall A+B+C1 AHR / TSR / SRR / **CSSR (%)** | 95% Wilson CI | McNemar $p$ vs. Ours |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Jump (No-Move) | 48.44 | 17.97 | 0.78 | 0.00 | 34.38 / 22.40 / 22.92 / **22.40** | `[18.51, 26.83]` | $6.88 \times 10^{-72}$ |
| 15 kg Vendor Walk + Fast Bridge | 37.50 | 19.53 | 1.56 | 7.03 | 47.14 / 22.40 / 19.79 / **19.53** | `[15.88, 23.79]` | $3.95 \times 10^{-75}$ |
| Walk-Stop Direct (No Bridge) | 0.00 | 0.00 | 0.00 | 0.00 | 2.08 / 0.00 / 0.00 / **0.00** | `[0.00, 0.99]` | $1.12 \times 10^{-103}$ |
| Prior Sequential 2.0 s Bridge (M5) | 0.00 | 0.00 | 0.00 | 0.00 | 0.52 / 0.00 / 0.00 / **0.00** | `[0.00, 0.99]` | $1.12 \times 10^{-103}$ |
| Unadapted Step 29D + Fast Bridge | 17.19 | 17.97 | 18.75 | 2.34 | 56.77 / 17.97 / 18.23 / **17.97** | `[14.45, 22.12]` | $1.19 \times 10^{-74}$ |
| **Ours (Step 32B, Simultaneous + Causal Handoff)** | **92.97** | **89.06** | **85.94** | **30.47** | **98.18 / 90.89 / 91.41 / 89.32** | **`[85.84, 92.03]`** | — |
| *Ours Anchor Reference ($d = 0$, $N = 128$)* | — | — | — | — | *100.00 / 89.84 / 95.31 / 89.06* | *`[82.48, 93.37]`* | — |

Key highlights:
- **Strict Monotonicity**: `Zone A (92.97%) > Zone B (89.06%) > Zone C1 (85.94%) ≫ Zone C2 (30.47%)`.
- **Zero Relaxed-vs-Strict Gap**: Both Relaxed Complete-5 and Strict Complete-5 achieve **`89.32% [85.84, 92.03]`** (`343 / 384`), outperforming the legacy low-drag (`k = 0.0254/m`) champion (`83.33% [79.28, 86.73]`) by **`+5.99 pp`** (paired McNemar $p = 0.011$).
- **Physical Mechanism**: Under real feathered shuttlecock drag ($L = 4.1\text{ m}, v_T = 6.342\text{ m/s}$), incoming high clears descend steeply ($78^\circ\text{–}83^\circ$) and post-smash trajectories decelerate cleanly into the `[2.0, 4.0] m` target smash box without long-baseline overshoot once contact timing (`rc_res = +24 ms`, `pitch = -0.008 rad`, `t_ho = 0.788 s`) and the Step 32B whole-body policy are adapted to $L = 4.1\text{ m}$ dynamics.

---

## 2. Ablation Study (Table 2, $N = 384$ A+B+C1 & $N = 128$ Zone C2)

| Variant | Zone A (%) | Zone B (%) | Zone C1 (%) | Zone C2 (%) | Overall A+B+C1 CSSR (%) | $\Delta$ (pp) | Falls | Net Hits | BMS Safe | McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ours full (Step 32B)** | **92.97** | **89.06** | 85.94 | **30.47** | **89.32** | — | 7 | 27 | 100.0% | — |
| Vertical-only jump (oblique gain 0.00) | 91.41 | 87.50 | 86.72 | 30.47 | 88.54 | -0.78 | 6 | 33 | 100.0% | 0.629 (ns) |
| Single-regime gain (near radius 0.000 m) | 92.19 | 89.06 | 86.72 | 28.12 | 89.32 | 0.00 | 8 | 26 | 100.0% | 1.000 (ns) |
| No aero timing & pitch calibration (0 ms, 0 rad) | 58.59 | 67.19 | 62.50 | 10.16 | 62.76 | -26.56 | 4 | 39 | 100.0% | $4.93 \times 10^{-20}$ |
| Legacy low-drag actor zero-shot (Step 31V) | 50.78 | 58.59 | 52.34 | 7.03 | 53.91 | -35.41 | 7 | 67 | 100.0% | $2.17 \times 10^{-33}$ |
| Unadapted actor (Step 29D) | 17.19 | 17.97 | 18.75 | 2.34 | 17.97 | -71.35 | 20 | 207 | 100.0% | $1.19 \times 10^{-74}$ |
| v1 stack (`loco_v3` + `tempo_bridge_v4`) | 8.59 | 7.81 | 3.91 | 1.56 | 6.77 | -82.55 | 239 | 57 | 100.0% | $5.99 \times 10^{-94}$ |

---

## 3. Matched-Serve 41-Node Polar Anisotropy Audit (Table 3, $N = 1,568$ Legal Trials)

Evaluated on 32 mirror-paired serves across all legal nodes (`center` $r=0$ + 6 concentric rings $r \in \{0.04, 0.20, 0.42, 0.50, 0.85, 1.20\}\text{ m}$ × 8 azimuths, excluding net-infeasible nodes $x > 1.195\text{ m}$):

- **Anchor (`r = 0`)**: **96.9%** (`31/32`)
- **Zone A (`r = 0.04 m`)**: **91.4%** mean, left-right asymmetry $\Delta_{L-R} = +1.0\text{ pp}$, `0` falls
- **Zone B (`r = 0.20 m`)**: **90.6%** mean, left-right asymmetry $\Delta_{L-R} = +2.1\text{ pp}$, `0` falls
- **Zone C1 (`r = 0.42 m` / `0.50 m`)**: **85.7% / 70.5%** mean (`68.36%` combined with `r = 0.50 m` boundary), rear-court forward approach reaches **93.8%** even at `r = 0.50 m`
- **Zone C2 (`r = 0.85 m` / `1.20 m`)**: **15.6% / 0.6%** (`5.08%` combined), demonstrating smooth physical saturation at the locomotion kinematic boundary.

---

## 4. Published Files in This Directory

- **Publication Tables (LaTeX + 300-DPI PNG + Vector PDF + CSV)**:
  - `table1_exp1_zone_relaxed.{tex,png,pdf}`, `exp1_zone_relaxed.csv`
  - `table1_exp1_zone_strict.{tex,png,pdf}`, `exp1_zone_strict.csv`
  - `table2_exp1_ablation.{tex,png,pdf}`, `exp1_ablation.csv`
  - `table3_exp1_polar_anisotropy.{tex,png,pdf}`, `exp1_polar_anisotropy.csv`
  - `table4_exp1_version_progression.{tex,png,pdf}`, `exp1_version_progression.csv`
- **Polar Heatmaps (300-DPI PNG + Vector PDF)**:
  - `polar_cssr_heatmap_ours.{png,pdf}`
  - `polar_cssr_heatmap_ours_polar41_matched.{png,pdf}`
  - `polar_cssr_heatmap_static_vs_ours.{png,pdf}`
- **Machine-Readable Summaries & Raw Data**:
  - `exp1_paper_all_tables.json`, `exp1_sim_mcnemar_summary.json`
  - `data/` — 13 evaluated directories (`7,328` exact `16 kHz` PhysX episodes, `100.0%` BMS safe)
- **Champion Checkpoint & Reproducible Scripts**:
  - Actor checkpoint: `/home/autodrive/LZQW/REAL_SHUTTLE/champions/step32b_real_shuttle_L41_champion.pt`
  - Evaluator & suite: `/home/autodrive/LZQW/REAL_SHUTTLE/exp1/run_exp1_real_shuttle.py`, `/home/autodrive/LZQW/REAL_SHUTTLE/exp1/run_real_exp1_suite.sh`
  - Paper scripts: `/home/autodrive/LZQW/REAL_SHUTTLE/paper_scripts/{generate_exp1_real_tables.py,plot_polar_cssr_real_shuttle.py}`
