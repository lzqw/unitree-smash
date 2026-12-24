# EXP2 — Experiment 2 Evaluation & Plotting Codebase

All scripts reproduce **Experiment 2** (`4,992` exact `16 kHz` PhysX episodes on unified calibrated `21.4696 kg` Go2 EDU + PiPER + AXFORCE80, `100.0%` BMS safe):

- [run_exp2_jump_smash_16khz.py](file:///home/autodrive/LZQW/EXP2/run_exp2_jump_smash_16khz.py): Evaluates **Ours (`Jump-Smash, Step 31V`)** on the exact 640 held-out `Zone-HighClear128` trials (`128 d=0` + `512 Zone A/B/C1/C2`) logging all 10 Exp. 2 metrics.
- [run_exp2_ground_hit_16khz.py](file:///home/autodrive/LZQW/EXP2/run_exp2_ground_hit_16khz.py): Evaluates **Ground Hit (`eth_normal_hit` `champion_physx_v2.pt`)** on the exact same 640 trials using its native RK4 predictor inside $z^* \in [0.78, 1.30]\text{ m}$.
- [run_exp2_spatiotemporal_sweep.py](file:///home/autodrive/LZQW/EXP2/run_exp2_spatiotemporal_sweep.py): Runs the exact `16 kHz` spatiotemporal reachability sweep across $(d_{xy} \in [0, 1.50]\text{ m},\; T_{\mathrm{avail}} \in [0.64, 2.51]\text{ s})$ (`1,792` Jump-Smash + `1,280` Ground Hit episodes).
- [run_exp2_suite.sh](file:///home/autodrive/LZQW/EXP2/run_exp2_suite.sh): Dual-queue launcher (`./run_exp2_suite.sh q1` and `./run_exp2_suite.sh q2`) saving all raw JSONs to `/home/autodrive/LZQW/EXP-paper/EXP.2/data/`.
- [generate_exp2_table.py](file:///home/autodrive/LZQW/EXP2/generate_exp2_table.py): Generates Table 2 (`LaTeX + 300-DPI PNG + vector PDF + CSV + paired McNemar/Wilcoxon JSON`) in `/home/autodrive/LZQW/EXP-paper/EXP.2/`.
- [plot_exp2_figures.py](file:///home/autodrive/LZQW/EXP2/plot_exp2_figures.py): Generates all Exp. 2 minimalist scatter plots, spatiotemporal reachability envelopes, and spatial LRS vs. DSR figures (`PNG + PDF`) in `/home/autodrive/LZQW/EXP-paper/EXP.2/`.
