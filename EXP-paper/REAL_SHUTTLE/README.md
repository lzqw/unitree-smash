# Real Feathered Shuttlecock ($m = 5.2\text{ g},\ L = 4.1\text{ m},\ k = 0.243902\text{ m}^{-1}$) — Complete Exp. 1 & Exp. 2 Evaluation Summary

All experiments in this directory were executed in **exact `16 kHz` PhysX** (`dt = 62.50 µs`) on the calibrated **`21.4696 kg`** (`21.485 kg` PhysX) Unitree Go2 EDU + AgileX PiPER + AXFORCE80 64-string racket platform with the `1.524 m` suspended net at $x = 1.50\text{ m}$, using true feathered badminton shuttlecock quadratic aerodynamics ($L = 4.1\text{ m},\ k = 1/L = 0.243902439\text{ m}^{-1},\ v_T = 6.342\text{ m/s}$, ETH *Science Robotics* 2025; empirically audited inside PhysX at $k_{\mathrm{meas}} = 0.24382\text{ m}^{-1}$, 99.97% match).

- **Total Exact `16 kHz` Held-Out Episodes Run**: **`11,680`** (`7,328` Exp. 1 + `1,280` Exp. 2 paired Ground-Hit + `3,072` Exp. 2 spatiotemporal sweeps)
- **Go2 69% SoC BMS Safety**: **`11,680 / 11,680` (`100.00%`)**
- **Legacy Preservation Verification**: All legacy low-drag (`native-shuttle-v2`, $k = 0.0254423\text{ m}^{-1}$) code, configs, checkpoints, tables, figures, and zips in `/home/autodrive/LZQW/EXP.1/`, `/home/autodrive/LZQW/EXP2/`, `/home/autodrive/LZQW/EXP-paper/EXP.1/`, `/home/autodrive/LZQW/EXP-paper/EXP.2/`, and `/home/autodrive/LZQW/unitree_smash/configs/shuttle_physics_v2.json` are **100% untouched** (verified via SHA-256 against `/home/autodrive/LZQW/REAL_SHUTTLE/LEGACY_PRESERVATION_MANIFEST.txt`).

---

## Side-by-Side Comparison: Legacy Low-Drag (`k = 0.0254/m`) vs. Real Feathered Shuttlecock (`L = 4.1 m, k = 0.2439/m`)

### Exp. 1 — Dynamic Move-to-Takeoff Jump-Smash (`FIXED128`, Overall A+B+C1 $N = 384$)

| Metric | Legacy `native-shuttle-v2` ($k=0.0254\text{ m}^{-1}$, Step 31V) | **Real Feathered Shuttlecock ($L=4.1\text{ m}, k=0.2439\text{ m}^{-1}$, Step 32B)** | Delta |
| :--- | :---: | :---: | :---: |
| **Zone A `[0, 0.06) m` CSSR** | 89.06% | **92.97%** | **+3.91 pp** |
| **Zone B `[0.06, 0.34) m` CSSR** | 86.72% | **89.06%** | **+2.34 pp** |
| **Zone C1 `[0.34, 0.50] m` CSSR** | 74.22% | **85.94%** | **+11.72 pp** |
| **Zone C2 `(0.50, 1.20] m` CSSR** | 25.00% | **30.47%** | **+5.47 pp** |
| **Overall A+B+C1 Relaxed CSSR** | 83.33% `[79.28, 86.73]` | **89.32% `[85.84, 92.03]`** | **+5.99 pp** ($p=0.011$) |
| **Overall A+B+C1 Strict CSSR** | 83.33% `[79.28, 86.73]` | **89.32% `[85.84, 92.03]`** | **+5.99 pp** |
| **Monotonicity** | `A > B > C1 ≫ C2` | **`A > B > C1 ≫ C2`** | Preserved |
| **Strongest Baseline (`Static Jump`)** | 16.67% | **22.40%** | `Ours +66.9 pp` ($p=6.9\times 10^{-72}$) |
| **BMS Safety** | 100.0% | **100.0% (`7,328 / 7,328`)** | Identical |

### Exp. 2 — Cross-Modal Tactical Advantage: Jump-Smash vs. Ground Hit (`A+B+C1`, $N = 384$)

| Metric | Legacy Jump-Smash vs. Ground Hit (`k = 0.0254/m`) | **Real Feathered Jump-Smash vs. Ground Hit (`L = 4.1 m`)** |
| :--- | :---: | :---: |
| **Ours Jump-Smash HR / LRS / DSR** | `96.35% / 84.90% / 84.90%` | **`98.18% / 89.32% / 89.32% [85.84, 92.03]`** |
| **Ground Hit Optimal HR / LRS / DSR** | `93.23% / 93.23% / 0.00%` | **`87.76% / 79.95% / 0.00%`** (`Zone A/B LRS = 88.28% / 87.50%`) |
| **Contact Height $z_{\mathrm{hit}}$** | `1.86 m` vs. `1.23 m` (`+0.63 m`) | **`1.82 m` vs. `1.24 m` (`+0.58 m`)** |
| **Outgoing Elevation $\theta_{\mathrm{out}}$** | `-29.3°` vs. `+51.3°` (`-80.6°`) | **`-22.0°` vs. `+41.9°` (`-63.5°`)** |
| **Exit Speed $v_{\mathrm{out}}$** | `7.99 m/s` vs. `7.41 m/s` | **`7.46 m/s` vs. `6.59 m/s` (`+0.88 m/s`)** |
| **Landing Distance $d_{\mathrm{land}}$** | `1.95 m` vs. `4.91 m` | **`1.94 m` vs. `2.63 m` (`-0.68 m`)** |
| **Opponent Reaction Time $T_{\mathrm{opp}}$** | `0.287 s` vs. `1.198 s` | **`0.418 s` vs. `0.952 s` (`-0.531 s`, 2.28× faster)** |
| **Paired McNemar DSR $p$-value** | $< 10^{-90}$ | **$1.12 \times 10^{-103}$** |

---

## Directory Index

- **Exp. 1 Deliverables**: `EXP.1/` — [EXP.1/README.md](EXP.1/README.md), Tables 1–4 (`{tex,png,pdf,csv}`), 3 Polar Heatmaps (`{png,pdf}`), `exp1_real_shuttle_L41_results_and_figures.zip`
- **Exp. 2 Deliverables**: `EXP.2/` — [EXP.2/README.md](EXP.2/README.md), Table 2 (`{tex,png,pdf,csv}`), 4 Publication Figures (`{png,pdf}`), `exp2_real_shuttle_L41_results_and_figures.zip`
- **Code & Adapted Champion Checkpoints**: `/home/autodrive/LZQW/REAL_SHUTTLE/`
  - `champions/step32b_real_shuttle_L41_champion.pt`
  - `champions/eth_normal_hit_real_L41_champion.pt`
  - `real_shuttle_trajectories.py`, `exp1/`, `exp2/`, `train/`, `paper_scripts/`
