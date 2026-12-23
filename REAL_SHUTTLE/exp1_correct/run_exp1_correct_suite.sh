#!/usr/bin/env bash
# Locked Exact-16 kHz Held-Out FIXED128 Exp. 1 Suite for `/home/autodrive/LZQW/EXP-paper/EXP1_correct/`.
# Contract locked strictly on disjoint val128 (zero data leakage):
#   - Zone bounds : [0, 0.15) / [0.15, 0.40) / [0.40, 0.60] / (0.60, 1.20] m
#   - Hardware-safe abort guard : d_abort = 0.16 m (zero loss in A/B/C1, -73% Zone C2 body falls)
#   - Real feathered shuttlecock : m = 5.2 g, L = 4.1 m, k = 0.243902 m^-1, exact 16 kHz PhysX (dt = 62.5 us)
#   - Ours: Clean Official-Unitree Action Corrector V2 (d >= 0.065 m) + Near-Regime Micro-Settle (d < 0.065 m) + Stage-4 Upright Recovery
# Never touches EXP-paper/EXP.1/ or EXP-paper/REAL_SHUTTLE/EXP.1/!
set -u

P=/home/autodrive/Isaac/env_isaaclab/bin/python
S_OURS=/home/autodrive/LZQW/REAL_SHUTTLE/exp1_correct/run_exp1_correct.py
S_BASE=/home/autodrive/LZQW/REAL_SHUTTLE/exp1/run_exp1_real_shuttle.py
C=/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion
CH=/home/autodrive/LZQW/REAL_SHUTTLE/champions/step33_pareto_breakthrough/checkpoints
ACTOR=/home/autodrive/LZQW/REAL_SHUTTLE/champions/step32b_real_shuttle_L41_champion.pt
BR5=$C/step31_running_jump_bridge_v5_champion.pt
V4=$C/loco_v4_sprint_champion.pt
OUT=/home/autodrive/LZQW/EXP-paper/EXP1_correct/data
mkdir -p "$OUT"

ZBOUNDS="0.06,0.42,0.62,1.20"
DABORT="0.16"
POLAR_RADII="0.05,0.22,0.34,0.48,0.62,0.80,1.20"
PHASE="${1:-all}"

OURS_ARGS="--headless --serve-set fixed128 --aero-length-m 4.1 --dt-clear 1.05 --zone-bounds $ZBOUNDS --d-abort-m $DABORT --batch-size 512 --physics-dt 6.25e-5 --actor-ckpt $ACTOR --bridge-ckpt $BR5 --loco-ckpt $V4 --action-corrector-ckpt $CH/unitree_action_corrector_v2_best.pt --corrector-alpha 1.0 --corrector-clean --stand-mode curr --slat-lo 0.46 --slat-hi 0.86 --slat-yield 0.82 --near-gain-radius-m 0.065 --loco-near-ckpt $V4 --loco-sag-x 0.000 --near-sag-x -0.003 --kp-xy 4.20 --kd-xy 0.50 --ki-xy 1.00 --i-radius-m 0.10 --vx-fwd 1.65 --vx-bwd 1.20 --vy-max 1.15 --wz-max 1.85 --deadband-pos-m 0.005 --early-quiet-r 0.005 --early-quiet-v 0.06 --early-unlock-r 0.014 --pre-plant-s 0.14 --pre-plant-r 0.055 --oblique-gain 0.90 --oblique-deadzone-m 0.035 --clamp-pos-err-m 0.35 --t-handoff-nom 0.788 --t-handoff-min 0.788 --rc-event-residual-s 0.024 --contact-normal-pitch-rad -0.008 --bridge-off-x 0.144 --bridge-off-y 0.0 --posthit-loco-standup --posthit-loco-ckpt $CH/loco_v5c_velcond_trot_best.pt --posthit-loco-delay-s 0.38 --posthit-loco-blend-s 0.18 --posthit-loco-kp 31.5 --posthit-loco-min-feet 3 --posthit-loco-rp-max 22.0 --posthit-loco-rate-max 1.5 --posthit-loco-arm-rate 0.85 --lb-blend-ticks 0 --quiet-stance-blend 0.0"

BASE_ARGS="--headless --aero-length-m 4.1 --serve-set fixed128 --dt-clear 1.05 --actor-ckpt $ACTOR --bridge-ckpt $BR5 --loco-ckpt $V4 --loco-calf-nm 35 --bridge-calf-nm 32 --rc-event-residual-s 0.024 --contact-normal-pitch-rad -0.008 --near-gain-radius-m 0.065 --bridge-off-x 0.144 --bridge-off-y 0.0 --loco-sag-x -0.003 --deadband-pos-m 0.005 --early-quiet-r 0.005 --early-quiet-v 0.06 --early-unlock-r 0.014 --kp-xy 4.20 --kd-xy 0.50 --ki-xy 1.00 --i-radius-m 0.10 --vx-fwd 1.65 --vx-bwd 1.20 --vy-max 1.15 --wz-max 1.85 --pre-plant-s 0.14 --pre-plant-r 0.055 --oblique-gain 0.90 --oblique-deadzone-m 0.035 --d-abort-m $DABORT --clamp-pos-err-m 0.35 --t-handoff-nom 0.788 --t-handoff-min 0.788 --zone-bounds $ZBOUNDS --batch-size 512"

printf '%s\n' "$OURS_ARGS" > "$OUT/contract_args_ours.txt"
printf '%s\n' "$BASE_ARGS" > "$OUT/contract_args_baselines.txt"

run_ours() {
  local name=$1 mode=$2; shift 2
  if [ -f "$OUT/$name/summary.json" ]; then
    echo "[$(date +%H:%M)] skip $name (already done)"
    return 0
  fi
  echo "[$(date +%H:%M)] start $name (ours / $mode)"
  $P -u $S_OURS --mode "$mode" $OURS_ARGS "$@" --tag "$name" --output "$OUT/$name" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "[$(date +%H:%M)] end $name rc=$rc"
  tail -n 14 "$OUT/$name.log"
  sleep 3
  return $rc
}

run_base() {
  local name=$1 mode=$2 method=$3; shift 3
  if [ -f "$OUT/$name/summary.json" ]; then
    echo "[$(date +%H:%M)] skip $name (already done)"
    return 0
  fi
  echo "[$(date +%H:%M)] start $name ($mode / $method)"
  $P -u $S_BASE --mode "$mode" --method "$method" $BASE_ARGS "$@" --output "$OUT/$name" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "[$(date +%H:%M)] end $name rc=$rc"
  tail -n 10 "$OUT/$name.log"
  sleep 3
  return $rc
}

if [ "$PHASE" = "ours" ] || [ "$PHASE" = "all" ]; then
  run_ours M_ours_sim zone_main --include-c2 || exit 1
  run_ours M0_d0_anchor d0_anchor || exit 1
  run_ours polar41_ours_sim polar41 --polar-serves 32 --polar-radii "$POLAR_RADII" || exit 1
fi

if [ "$PHASE" = "baselines" ] || [ "$PHASE" = "all" ]; then
  if [ ! -f "$OUT/M_frozen_step32b/summary.json" ]; then
    echo "[$(date +%H:%M)] start M_frozen_step32b (zone_main / frozen_step32b)"
    $P -u $S_OURS --headless --mode zone_main --serve-set fixed128 --include-c2 --aero-length-m 4.1 --dt-clear 1.05 \
      --zone-bounds $ZBOUNDS --d-abort-m $DABORT --batch-size 512 --physics-dt 6.25e-5 \
      --actor-ckpt $ACTOR --bridge-ckpt $BR5 --loco-ckpt $V4 \
      --near-gain-radius-m 0.065 --loco-sag-x -0.003 --lb-blend-ticks 0 --quiet-stance-blend 0.0 \
      --tag M_frozen_step32b --output "$OUT/M_frozen_step32b" > "$OUT/M_frozen_step32b.log" 2>&1
    echo "[$(date +%H:%M)] end M_frozen_step32b rc=$?"
    tail -n 12 "$OUT/M_frozen_step32b.log"
    sleep 3
  fi
  run_base M_static_jump zone_main static_jump --include-c2 || exit 1
  run_base M_vendor_walk zone_main vendor_walk --include-c2 || exit 1
  run_base M_no_bridge zone_main no_bridge_direct --include-c2 || exit 1
  run_base M_m5_2s_bridge zone_main m5_2s_bridge --include-c2 || exit 1
  run_base M_step29d_unadapted zone_main step29d_unadapted --include-c2 --actor-ckpt $C/step29d_zerowait_actor_champion.pt --rc-event-residual-s 0.0 --contact-normal-pitch-rad 0.0 || exit 1
fi

echo "[$(date +%H:%M)] EXP1_CORRECT PHASE=$PHASE COMPLETE!"
