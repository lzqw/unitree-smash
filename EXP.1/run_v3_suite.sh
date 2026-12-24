#!/usr/bin/env bash
# Full held-out HighClear128 suite on the locked v3 contract (Step 31V champion, pitch 0.020 rad).
# Usage: run_v3_suite.sh q1|q2   (two parallel GPU queues)
set -u
cd /home/autodrive/LZQW/EXP.1
C=/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion
OUT=results_sim_highclear_v3
P=/home/autodrive/Isaac/env_isaaclab/bin/python
BASE=$(cat $OUT/contract_args.txt)
run() {  # name mode method extra...
  local name=$1 mode=$2 method=$3; shift 3
  [ -f $OUT/$name/summary.json ] && { echo "skip $name"; return; }
  echo "[$(date +%H:%M)] start $name"
  $P -u run_exp1_simultaneous_highclear.py --mode $mode --method $method $BASE "$@" --output $OUT/$name > $OUT/$name.log 2>&1
  echo "[$(date +%H:%M)] end $name rc=$?"
}
if [ "$1" = q1 ]; then
  run polar41_ours_sim polar41 ours_sim
  run M_ours_vertical zone_main ours_sim --include-c2 --oblique-gain 0.0
  run M_ours_no_downaim zone_main ours_sim --include-c2 --contact-normal-pitch-rad 0.0
  run M_static_jump zone_main static_jump --include-c2
else
  run M_ours_single_gain zone_main ours_sim --include-c2 --near-gain-radius-m 0.0
  run M_ours_v1_stack zone_main ours_sim --include-c2 --loco-ckpt $C/loco_ppo_v3_sim2real.pt --bridge-ckpt $C/step29_tempo_bridge_v4_champion.pt
  run M_step29d_unadapted zone_main step29d_unadapted --include-c2 --actor-ckpt $C/step29d_zerowait_actor_champion.pt
  run M_vendor_walk zone_main vendor_walk --include-c2
  run M_no_bridge zone_main no_bridge_direct --include-c2
  run M_m5_2s_bridge zone_main m5_2s_bridge --include-c2
fi
echo "queue $1 done"
