#!/usr/bin/env bash
# Exp. 2 Full Exact 16 kHz Paired Suite + Spatiotemporal Reachability Sweep (4,992 episodes)
set -u
P=/home/autodrive/Isaac/env_isaaclab/bin/python
EXP2=/home/autodrive/LZQW/EXP2
DATA=/home/autodrive/LZQW/EXP-paper/EXP.2/data
mkdir -p "$DATA"

if [ "$1" = q1 ]; then
  echo "[$(date +%H:%M)] start ours_jump_smash (640 eps)"
  $P -u "$EXP2/run_exp2_jump_smash_16khz.py" --headless --tag ours_jump_smash_step31v --output "$DATA/ours_jump_smash" > "$DATA/ours_jump_smash.log" 2>&1
  echo "[$(date +%H:%M)] end ours_jump_smash rc=$?"

  echo "[$(date +%H:%M)] start sweep_jump_smash (1792 eps)"
  $P -u "$EXP2/run_exp2_spatiotemporal_sweep.py" --headless --modality jump_smash --output "$DATA" > "$DATA/sweep_jump_smash.log" 2>&1
  echo "[$(date +%H:%M)] end sweep_jump_smash rc=$?"
  echo "exp2 q1 done"
else
  echo "[$(date +%H:%M)] start ground_hit_frontdrop (640 eps)"
  $P -u "$EXP2/run_exp2_ground_hit_16khz.py" --headless --tag ground_hit_frontdrop --aim-x 2.88 --aim-y 0.0 --goal-id 3 --z-min 0.78 --z-max 1.30 --z-sweet 1.22 --output "$DATA/ground_hit_frontdrop" > "$DATA/ground_hit_frontdrop.log" 2>&1
  echo "[$(date +%H:%M)] end ground_hit_frontdrop rc=$?"

  echo "[$(date +%H:%M)] start ground_hit_nominal (640 eps)"
  $P -u "$EXP2/run_exp2_ground_hit_16khz.py" --headless --tag ground_hit_nominal --aim-x 3.40 --aim-y 0.0 --goal-id 3 --z-min 0.78 --z-max 1.30 --z-sweet 1.05 --output "$DATA/ground_hit_nominal" > "$DATA/ground_hit_nominal.log" 2>&1
  echo "[$(date +%H:%M)] end ground_hit_nominal rc=$?"

  echo "[$(date +%H:%M)] start sweep_ground_hit (1280 eps)"
  $P -u "$EXP2/run_exp2_spatiotemporal_sweep.py" --headless --modality ground_hit --output "$DATA" > "$DATA/sweep_ground_hit.log" 2>&1
  echo "[$(date +%H:%M)] end sweep_ground_hit rc=$?"
  echo "exp2 q2 done"
fi
