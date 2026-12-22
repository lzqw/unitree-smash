#!/usr/bin/env bash
# Full held-out FIXED128 Real Feathered Shuttlecock (L = 4.1 m, k = 0.243902 m^-1, 16 kHz) Exp. 1 Suite.
# Resumable: skips any method whose summary.json already exists.
set -u
P=/home/autodrive/Isaac/env_isaaclab/bin/python
SCRIPT=/home/autodrive/LZQW/REAL_SHUTTLE/exp1/run_exp1_real_shuttle.py
C=/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion
OUT=/home/autodrive/LZQW/EXP-paper/REAL_SHUTTLE/EXP.1/data
BASE=$(cat $OUT/contract_args_real.txt)

run() {
  local name=$1 mode=$2 method=$3; shift 3
  if [ -f "$OUT/$name/summary.json" ]; then
    echo "[$(date +%H:%M)] skip $name (already done)"
    return 0
  fi
  echo "[$(date +%H:%M)] start $name ($mode / $method)"
  $P -u $SCRIPT --mode $mode --method $method $BASE "$@" --output $OUT/$name > $OUT/$name.log 2>&1
  local rc=$?
  echo "[$(date +%H:%M)] end $name rc=$rc"
  tail -n 6 $OUT/$name.log
  sleep 3
}

# 1. Mirror-paired polar heatmap grid (41+ legal nodes x 32 paired serves)
run polar41_ours_sim polar41 ours_sim

# 2. Core Baselines (Table 1)
run M_static_jump zone_main static_jump --include-c2
run M_vendor_walk zone_main vendor_walk --include-c2
run M_no_bridge zone_main no_bridge_direct --include-c2
run M_m5_2s_bridge zone_main m5_2s_bridge --include-c2

# 3. Core Ablations (Table 2 + Legacy Unadapted Comparison)
run M_ours_vertical zone_main ours_sim --include-c2 --oblique-gain 0.0
run M_ours_no_downaim zone_main ours_sim --include-c2 --rc-event-residual-s 0.0 --contact-normal-pitch-rad 0.0
run M_ours_single_gain zone_main ours_sim --include-c2 --near-gain-radius-m 0.0
run M_ours_v1_stack zone_main ours_sim --include-c2 --loco-ckpt $C/loco_ppo_v3_sim2real.pt --bridge-ckpt $C/step29_tempo_bridge_v4_champion.pt
run M_step31v_unadapted zone_main ours_sim --include-c2 --actor-ckpt $C/step31v_downaim_4regime_champion.pt --rc-event-residual-s 0.0 --contact-normal-pitch-rad 0.020 --t-handoff-nom 0.794 --t-handoff-min 0.794
run M_step29d_unadapted zone_main step29d_unadapted --include-c2 --actor-ckpt $C/step29d_zerowait_actor_champion.pt --rc-event-residual-s 0.0 --contact-normal-pitch-rad 0.0

echo "[$(date +%H:%M)] ALL EXP. 1 REAL-SHUTTLE RUNS COMPLETE!"
