# Exp. 2 — Real Feathered Shuttlecock ($L = 4.1\text{ m}$) Cross-Modal Tactical Advantage & Spatiotemporal Reachability

> **Exact `16 kHz` PhysX** (`dt = 62.50 µs`), **True Feathered Badminton Shuttlecock Aerodynamics** ($m = 5.2\text{ g}$, $L = 4.1\text{ m}$, $k = 1/L = 0.243902\text{ m}^{-1}$, $v_T = 6.342\text{ m/s}$, empirically verified in PhysX at $k_{\mathrm{meas}} = 0.24382\text{ m}^{-1}$), **Calibrated `21.4696 kg` Go2 EDU + AgileX PiPER + AXFORCE80 64-String Racket**, `1.524 m` suspended net at $x = 1.50\text{ m}$, **`100.00%` Go2 69% SoC BMS safe across all 4,992 Exp. 2 episodes (`1,920` paired + `3,072` spatiotemporal)**.  
> Legacy low-drag (`native-shuttle-v2`, $k = 0.0254423\text{ m}^{-1}$) results in `/home/autodrive/LZQW/EXP-paper/EXP.2/` are 100% preserved untouched.

---

## 1. Paired Cross-Modal Tactical Comparison (Table 2, Identical Held-Out `HighClear128` Real-Shuttle Serves)

All three rows are evaluated on the **exact same 640 `(serve, spawn)` trials** (`d = 0` + Zones A/B/C1/C2, `0 / 640` mismatches):
- **Ours (Jump-Smash, Step 32B)**: intercepts upstream at $z^* \in [1.71, 1.90]\text{ m}$ above the $1.524\text{ m}$ net.
- **Ground Hit (`eth_normal_hit_real_L41_champion.pt`)**: tracks the exact same incoming real feathered shuttlecock downstream via causal `eth_real` ($L = 4.1\text{ m}$) RK4 prediction into its comfortable ground-hit window $z^* \in [0.78, 1.30]\text{ m}$ (`z_sweet = 1.25 m`, `Optimal Aim = 4.30 m` and `Nominal Aim = 3.90 m`).

| Section / Method | HR↑ (%) | LRS↑ (%) | $z_{\mathrm{hit}}\uparrow$ (m) | $t_{\mathrm{int}}\downarrow$ (s) | $\theta_{\mathrm{out}}\downarrow$ ($^\circ$) | $v_{\mathrm{out}}\uparrow$ (m/s) | $d_{\mathrm{land}}\downarrow$ (m) | $T_{\mathrm{opp}}\downarrow$ (s) | DSR↑ (%) | 95% CI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall A+B+C1 ($N=384$)** | | | | | | | | | | |
| Ground Hit (Nominal Aim 3.90 m) | 91.41 | 79.17 | $1.24\pm 0.01$ | $1.891\pm 0.054$ | $+40.0\pm 5.1$ | $6.65\pm 0.72$ | $2.70\pm 0.28$ | $0.951\pm 0.062$ | 0.00 | `[0.00, 0.99]` |
| Ground Hit (Optimal Aim 4.30 m) | 87.76 | 79.95 | $1.24\pm 0.02$ | $1.890\pm 0.054$ | $+41.9\pm 5.5$ | $6.59\pm 0.59$ | $2.63\pm 0.28$ | $0.952\pm 0.061$ | 0.00 | `[0.00, 0.99]` |
| **Ours (Jump-Smash, Step 32B)** | **98.18** | **89.32** | **$1.82\pm 0.03$** | **$1.796\pm 0.056$** | **$-22.0\pm 4.8$** | **$7.46\pm 0.69$** | **$1.94\pm 0.27$** | **$0.418\pm 0.035$** | **89.32** | **`[85.84, 92.03]`** |
| **Zone A (`[0, 0.06) m`, $N=128$)** | | | | | | | | | | |
| Ground Hit (Optimal Aim 4.30 m) | 95.31 | 88.28 | $1.24\pm 0.02$ | $1.891\pm 0.056$ | $+41.8\pm 5.2$ | $6.55\pm 0.58$ | $2.61\pm 0.26$ | $0.946\pm 0.059$ | 0.00 | `[0.00, 2.91]` |
| **Ours (Jump-Smash, Step 32B)** | **100.00** | **93.75** | **$1.83\pm 0.03$** | **$1.796\pm 0.056$** | **$-21.6\pm 4.5$** | **$7.49\pm 0.71$** | **$1.95\pm 0.27$** | **$0.420\pm 0.033$** | **93.75** | **`[88.15, 96.80]`** |
| **Zone B (`[0.06, 0.34) m`, $N=128$)** | | | | | | | | | | |
| Ground Hit (Optimal Aim 4.30 m) | 94.53 | 87.50 | $1.24\pm 0.01$ | $1.892\pm 0.054$ | $+42.1\pm 5.3$ | $6.65\pm 0.57$ | $2.64\pm 0.31$ | $0.956\pm 0.054$ | 0.00 | `[0.00, 2.91]` |
| **Ours (Jump-Smash, Step 32B)** | **99.22** | 87.50 | **$1.82\pm 0.03$** | **$1.796\pm 0.056$** | **$-22.4\pm 4.5$** | **$7.45\pm 0.69$** | **$1.92\pm 0.25$** | **$0.415\pm 0.031$** | **87.50** | **`[80.66, 92.16]`** |
| **Zone C1 (`[0.34, 0.50] m`, $N=128$)** | | | | | | | | | | |
| Ground Hit (Optimal Aim 4.30 m) | 73.44 | 64.06 | $1.24\pm 0.02$ | $1.887\pm 0.053$ | $+41.7\pm 6.3$ | $6.58\pm 0.64$ | $2.63\pm 0.26$ | $0.954\pm 0.071$ | 0.00 | `[0.00, 2.91]` |
| **Ours (Jump-Smash, Step 32B)** | **95.31** | **86.72** | **$1.82\pm 0.03$** | **$1.796\pm 0.057$** | **$-21.9\pm 5.3$** | **$7.45\pm 0.65$** | **$1.95\pm 0.27$** | **$0.420\pm 0.040$** | **86.72** | **`[79.76, 91.54]`** |
| *Anchor Reference ($d=0$, $N=128$)* | | | | | | | | | | |
| *Ground Hit Anchor (Optimal)* | *92.19* | *84.38* | *$1.24\pm 0.02$* | *$1.888\pm 0.052$* | *$+41.4\pm 5.0$* | *$6.54\pm 0.62$* | *$2.63\pm 0.26$* | *$0.946\pm 0.061$* | *0.00* | *`[0.00, 2.91]`* |
| *Ours Jump-Smash Anchor ($d=0$)* | *100.00* | *94.53* | *$1.83\pm 0.03$* | *$1.795\pm 0.056$* | *$-20.6\pm 4.5$* | *$7.57\pm 0.73$* | *$2.01\pm 0.28$* | *$0.430\pm 0.036$* | *94.53* | *`[89.14, 97.33]`* |

### Paired Statistical Proof (`exp2_paired_stats.json`)
- **Zones A+B ($N = 256$)**: Ground Hit achieves **`87.89%` LRS** (`88.28%` Zone A, `87.50%` Zone B, `0` falls) vs. Ours `90.62%` LRS (McNemar $p = 0.371$, not significantly different in legal return rate), **yet** Jump-Smash elevates DSR from **`0.00%` to `90.62%`** ($p = 2.90 \times 10^{-70}$).
- **Overall A+B+C1 ($N = 384$, Jump-Smash vs. Optimal Ground Hit)**:
  - Contact height $\Delta z_{\mathrm{hit}} = \mathbf{+0.585\text{ m}}$ (Wilcoxon $p = 1.67 \times 10^{-56}$)
  - Intercept time $\Delta t_{\mathrm{int}} = \mathbf{-97.3\text{ ms}}$ (Wilcoxon $p = 1.67 \times 10^{-56}$)
  - Outgoing elevation angle $\Delta \theta_{\mathrm{out}} = \mathbf{-63.5^\circ}$ (Wilcoxon $p = 1.67 \times 10^{-56}$)
  - Outgoing shuttle speed $\Delta v_{\mathrm{out}} = \mathbf{+0.88\text{ m/s}}$ (Wilcoxon $p = 1.01 \times 10^{-39}$)
  - Opponent landing distance $\Delta d_{\mathrm{land}} = \mathbf{-0.68\text{ m}}$ (Wilcoxon $p = 9.18 \times 10^{-45}$)
  - Opponent reaction time $\Delta T_{\mathrm{opp}} = \mathbf{-0.531\text{ s}}$ (`0.418 s` vs `0.952 s`, **2.28× faster**, Wilcoxon $p = 5.36 \times 10^{-48}$)
  - Downward Smash Rate $\Delta \mathrm{DSR} = \mathbf{+89.32\text{ pp}}$ (`89.32%` vs `0.00%`, exact McNemar $p = 1.12 \times 10^{-103}$).

---

## 2. Spatiotemporal Reachability Envelope (`16 kHz` PhysX, $d_{xy} \in [0, 1.50]\text{ m}$)

Matched 5-band physical badminton serve sweep ($T_{\mathrm{avail}} \in [0.74, 1.91]\text{ s}$, `dt_clear` $\in \{0.10, 0.35, 0.60, 0.85, 1.05\}\text{ s}$, launch speeds $12.6\text{–}26.2\text{ m/s}$, apex $2.5\text{–}6.0\text{ m}$, arrival angles $46^\circ\text{–}81^\circ$, `N = 1,280` exact `16 kHz` episodes each, `100.0%` BMS safe):

| Band `dt_clear` | $T_{\mathrm{avail}}$ (s) | Apex (m) | Drop Angle | Jump-Smash DSR ($d \le 0.25\text{ m}$ / `[0.25,0.50)` / max $d$) | Ground Hit LRS (All / $d \le 0.50\text{ m}$) | Ground Hit DSR |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.10 s` | `0.74–0.96` | `2.5–2.8` | $45.9^\circ$ | `52%` / `11%` / `0.32 m` | `74.6%` / `88.4%` | `0.0%` |
| `0.35 s` | `0.99–1.21` | `3.0–3.5` | $61.1^\circ$ | `93%` / `29%` / `0.39 m` | `81.6%` / `90.6%` | `0.0%` |
| `0.60 s` | `1.24–1.46` | `3.8–4.2` | $71.2^\circ$ | `98%` / `74%` / `0.65 m` | `92.6%` / `95.3%` | `0.0%` |
| `0.85 s` | `1.49–1.71` | `4.7–5.2` | $77.6^\circ$ | `100%` / `93%` / `0.84 m` | `96.9%` / `94.2%` | `0.0%` |
| `1.05 s` | `1.69–1.91` | `5.5–6.0` | $81.1^\circ$ | `88%` / `86%` / `1.05 m` | `91.0%` / `87.1%` | `0.0%` |

- **Out-of-Envelope Extreme-Lob Aerodynamic Stress Probe (`512` extra trials in `spatiotemporal_sweep_jump_smash.json`, `100% BMS`)**: At `dt_clear = 1.35 s` (`T_avail ~ 2.1 s`, `|v0| = 35 m/s`, `apex = 7.4 m`, `84.5°` drop) and `dt_clear = 1.65 s` (`T_avail ~ 2.4 s`, `|v0| = 49 m/s`, `apex = 8.9 m`, `86.7°` vertical terminal free fall, $v_x = -0.36\text{ m/s}$), real feathered drag strips almost all horizontal velocity; the fixed `-0.008 rad` down-aim pitch deflects the pure `-6.2 m/s` vertical drop to `-32°` into the net. This reveals a real feathered-shuttle aerodynamic boundary absent in low-drag simulation; figures focus on the physically realistic indoor badminton serve envelope ($T_{\mathrm{avail}} \in [0.74, 1.91]\text{ s}$, `apex ≤ 6.0 m`), while all `1,792` raw trials are preserved in `data/spatiotemporal/spatiotemporal_sweep_jump_smash.json`.

---

## 3. Published Files in This Directory

- **Table 2 (LaTeX + 300-DPI PNG + Vector PDF + CSV + JSON)**:
  - `table_exp2_tactical_comparison.{tex,png,pdf}`
  - `exp2_tactical_comparison.csv`, `exp2_paired_stats.json`, `exp2_all_summary.json`
- **4 Publication Figures (300-DPI PNG + Vector PDF)**:
  - `fig_exp2_spatiotemporal_scatter.{png,pdf}` — Twin-panel Jump-Smash DSR vs. Ground-Hit LRS (`1,280` vs `1,280` matched `16 kHz` episodes)
  - `fig_exp2_spatiotemporal_envelope_ours.{png,pdf}` — Standalone Fig. 1B Spatiotemporal Reachability Envelope (`>80% DSR` / `50% DSR` / `Kinematic Limit`)
  - `fig_exp2_tactical_kinematics_scatter.{png,pdf}` — Twin-panel $z_{\mathrm{hit}}$ vs. $\theta_{\mathrm{out}}$ and $d_{\mathrm{land}}$ vs. $v_{\mathrm{out}}$ colored by $T_{\mathrm{opp}}$
  - `fig_exp2_spatial_lrs_vs_dsr.{png,pdf}` — Zone-wise LRS vs. DSR bar chart + opponent-court landing footprint
- **Raw Data & Scripts**:
  - `data/{exp2_jump_smash_ours,exp2_ground_hit_optimal,exp2_ground_hit_nominal,spatiotemporal}/`
  - Ground-Hit Champion: `/home/autodrive/LZQW/REAL_SHUTTLE/champions/eth_normal_hit_real_L41_champion.pt`
  - Jump-Smash Champion: `/home/autodrive/LZQW/REAL_SHUTTLE/champions/step32b_real_shuttle_L41_champion.pt`
  - Paper scripts: `/home/autodrive/LZQW/REAL_SHUTTLE/paper_scripts/{generate_exp2_real_table.py,plot_exp2_real_figures.py}`
