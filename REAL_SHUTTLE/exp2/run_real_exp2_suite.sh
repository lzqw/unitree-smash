#!/usr/bin/env bash
# Full held-out FIXED128 Real Feathered Shuttlecock (L = 4.1 m, k = 0.243902 m^-1, 16 kHz) Exp. 2 Suite.
# Pairs directly with Exp. 1 M0_d0_anchor (N=128) + M_ours_sim (N=512) = 640 identical trials!
set -u
P=/home/autodrive/Isaac/env_isaaclab/bin/python
GH_SCRIPT=/home/autodrive/LZQW/REAL_SHUTTLE/exp2/run_exp2_ground_hit_real_16khz.py
SW_SCRIPT=/home/autodrive/LZQW/REAL_SHUTTLE/exp2/run_exp2_spatiotemporal_real.py
RC=/home/autodrive/LZQW/REAL_SHUTTLE/champions
E1_DATA=/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/EXP.1/data
OUT=/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/EXP.2/data
mkdir -p $OUT

# 1. Ground-Hit Optimal Front-Lift (aim_x = 4.30 m, z_sweet = 1.25 m) on IDENTICAL 640 trials
if [ ! -f "$OUT/exp2_ground_hit_optimal/summary.json" ]; then
  echo "[$(date +%H:%M)] start exp2_ground_hit_optimal (640 trials, 16 kHz, L=4.1 m)"
  $P -u $GH_SCRIPT --headless --tag exp2_ground_hit_optimal \
    --aero-length-m 4.1 --serve-set fixed128 --dt-clear 1.05 --batch-size 512 \
    --ckpt $RC/eth_normal_hit_real_L41_champion.pt \
    --d0-ref $E1_DATA/M0_d0_anchor/episodes.json \
    --zone-ref $E1_DATA/M_ours_sim/episodes.json \
    --aim-x 4.30 --goal-id 1 --z-min 0.78 --z-max 1.30 --z-sweet 1.25 \
    --output $OUT/exp2_ground_hit_optimal > $OUT/exp2_ground_hit_optimal.log 2>&1
  echo "[$(date +%H:%M)] end exp2_ground_hit_optimal rc=$?"
  tail -n 6 $OUT/exp2_ground_hit_optimal.log
  sleep 3
fi

# 2. Ground-Hit Nominal Lift (aim_x = 3.90 m, z_sweet = 1.25 m) on IDENTICAL 640 trials
if [ ! -f "$OUT/exp2_ground_hit_nominal/summary.json" ]; then
  echo "[$(date +%H:%M)] start exp2_ground_hit_nominal (640 trials, 16 kHz, L=4.1 m)"
  $P -u $GH_SCRIPT --headless --tag exp2_ground_hit_nominal \
    --aero-length-m 4.1 --serve-set fixed128 --dt-clear 1.05 --batch-size 512 \
    --ckpt $RC/eth_normal_hit_real_L41_champion.pt \
    --d0-ref $E1_DATA/M0_d0_anchor/episodes.json \
    --zone-ref $E1_DATA/M_ours_sim/episodes.json \
    --aim-x 3.90 --goal-id 1 --z-min 0.78 --z-max 1.30 --z-sweet 1.25 \
    --output $OUT/exp2_ground_hit_nominal > $OUT/exp2_ground_hit_nominal.log 2>&1
  echo "[$(date +%H:%M)] end exp2_ground_hit_nominal rc=$?"
  tail -n 6 $OUT/exp2_ground_hit_nominal.log
  sleep 3
fi

# 3. Spatiotemporal Reachability Sweep: Jump-Smash (7 dt_clear bands x 256 = 1,792 exact 16 kHz trials)
if [ ! -f "$OUT/spatiotemporal/spatiotemporal_sweep_jump_smash.json" ]; then
  echo "[$(date +%H:%M)] start spatiotemporal_sweep_jump_smash (1,792 trials, 16 kHz, L=4.1 m)"
  $P -u $SW_SCRIPT --headless --modality jump_smash \
    --aero-length-m 4.1 \
    --actor-ckpt $RC/step32b_real_shuttle_L41_champion.pt \
    --rc-event-residual-s 0.024 --contact-normal-pitch-rad -0.008 --t-ho 0.788 \
    --dt-clears "0.10,0.35,0.60,0.85,1.05,1.35,1.65" --n-per-band 256 --d-max-m 1.50 \
    --output $OUT/spatiotemporal > $OUT/spatiotemporal_jump_smash.log 2>&1
  echo "[$(date +%H:%M)] end spatiotemporal_sweep_jump_smash rc=$?"
  tail -n 10 $OUT/spatiotemporal_jump_smash.log
  sleep 3
fi

# 4. Spatiotemporal Reachability Sweep: Ground-Hit (5 dt_clear bands x 256 = 1,280 exact 16 kHz trials)
if [ ! -f "$OUT/spatiotemporal/spatiotemporal_sweep_ground_hit.json" ]; then
  echo "[$(date +%H:%M)] start spatiotemporal_sweep_ground_hit (1,280 trials, 16 kHz, L=4.1 m)"
  $P -u $SW_SCRIPT --headless --modality ground_hit \
    --aero-length-m 4.1 \
    --eth-ckpt $RC/eth_normal_hit_real_L41_champion.pt \
    --aim-x 4.30 --goal-id 1 --z-sweet 1.25 \
    --dt-clears "0.10,0.35,0.60,0.85,1.05" --n-per-band 256 --d-max-m 1.50 \
    --output $OUT/spatiotemporal > $OUT/spatiotemporal_ground_hit.log 2>&1
  echo "[$(date +%H:%M)] end spatiotemporal_sweep_ground_hit rc=$?"
  tail -n 10 $OUT/spatiotemporal_ground_hit.log
fi

echo "[$(date +%H:%M)] ALL EXP. 2 REAL-SHUTTLE RUNS COMPLETE!"
