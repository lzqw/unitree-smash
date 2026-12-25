#!/usr/bin/env bash
# Locked Held-Out Exact-16 kHz RealMatchSmash128 Exp. 1 + Exp. 2 Evaluation Suite.
# Strictly isolated: outputs ONLY to /home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/data/
# NEVER touches EXP1_correct/, EXP1_correct_v2/, REAL_SHUTTLE/EXP.1/, or REAL_SHUTTLE/EXP.2/!
#
# Protocol:
#   - Benchmark: RealMatchSmash128 (held-out, seed=20261225, 4 real-match archetypes x 16 mirror pairs = 128)
#   - Physics  : Exact 16 kHz PhysX (dt=62.5 us), real BWF feathered shuttlecock (m=5.2 g, L=4.1 m, k=0.2439 m^-1)
#   - Hardware : Strict --real-hw-caps (Go2 calf_vel=15.7, ht_vel=30.1; PiPER [30,32,25,12,12,8] Nm / [3.14x3,3.92x3] rad/s; 69% SoC BMS)
#   - Guard    : Unrelaxed d_abort = 0.16 m
#   - Planner  : 100% Causal Online Joint Planner (--online-joint-plan --center-y-anchor) at t = 40 ms
#   - Zones    : Aligned to real-match T_move ~ 0.42 s kinematic envelope: [0,0.08) / [0.08,0.20) / [0.20,0.30] / (0.30,0.65] m
set -u

P=/home/autodrive/Isaac/env_isaaclab/bin/python
S_JS=/home/autodrive/LZQW/REAL_SHUTTLE/real_match_smash/run_rms_jump_smash_16khz.py
S_GH=/home/autodrive/LZQW/REAL_SHUTTLE/real_match_smash/run_rms_ground_hit_16khz.py
SPEC=/home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/real_match_smash128_spec.json

C=/home/autodrive/LZQW/experiments/E2_clean_move_highjump_c5/final_2147kg_calibrated_champion
CH=/home/autodrive/LZQW/REAL_SHUTTLE/champions/step33_pareto_breakthrough/checkpoints
ACTOR_32D=/home/autodrive/LZQW/REAL_SHUTTLE/real_match_smash/step32d_real_match_16khz/step32d_real_match_best.pt
ACTOR_32C=/home/autodrive/LZQW/REAL_SHUTTLE/exp1_correct_v2/checkpoints/step32c_real_hw_stitched_champion.pt
GH_CKPT=/home/autodrive/LZQW/REAL_SHUTTLE/champions/eth_normal_hit_real_L41_champion.pt
BR5=$C/step31_running_jump_bridge_v5_champion.pt
V4=$C/loco_v4_sprint_champion.pt

OUT=/home/autodrive/LZQW/EXP-paper/REAL_MATCH_SMASH/data
mkdir -p "$OUT"

ZBOUNDS="${ZBOUNDS:-0.08,0.20,0.30,0.65}"
POLAR_RADII="${POLAR_RADII:-0.04,0.10,0.16,0.22,0.28,0.38,0.65}"
DABORT="0.16"

COMMON_OURS="--headless --serve-set real_match_spec --serve-spec $SPEC --real-hw-caps --aero-length-m 4.1 --zone-bounds $ZBOUNDS --d-abort-m $DABORT --batch-size 512 --physics-dt 6.25e-5 --bridge-ckpt $BR5 --loco-ckpt $V4 --action-corrector-ckpt $CH/unitree_action_corrector_v2_best.pt --corrector-alpha 1.0 --corrector-clean --stand-mode curr --slat-lo 0.46 --slat-hi 0.86 --slat-yield 0.82 --v-urg-lo 0.56 --v-urg-hi 0.82 --surg-yield 1.00 --near-gain-radius-m 0.065 --loco-near-ckpt $V4 --loco-sag-x 0.000 --near-sag-x 0.010 --kp-xy 4.20 --kd-xy 0.50 --ki-xy 1.00 --i-radius-m 0.10 --vx-fwd 1.65 --vx-bwd 1.20 --vy-max 1.15 --wz-max 1.85 --deadband-pos-m 0.005 --early-quiet-r 0.005 --early-quiet-v 0.06 --early-unlock-r 0.014 --pre-plant-s 0.14 --pre-plant-r 0.055 --oblique-gain 0.90 --oblique-deadzone-m 0.035 --oblique-neg-y-scale 1.0 --oblique-vel-lead-y 0.22 --clamp-pos-err-m 0.35 --t-handoff-nom 0.788 --t-handoff-min 0.708 --late-extend-outside-abort --bwd-brake-vx -0.24 --rc-event-residual-s 0.024 --contact-normal-pitch-rad -0.075 --bridge-off-x 0.144 --bridge-off-y 0.0 --posthit-loco-standup --posthit-loco-ckpt $CH/loco_v5c_velcond_trot_best.pt --posthit-loco-delay-s 0.38 --posthit-loco-blend-s 0.18 --posthit-loco-kp 31.5 --posthit-loco-min-feet 3 --posthit-loco-rp-max 22.0 --posthit-loco-rate-max 1.5 --posthit-loco-arm-rate 0.85 --lb-blend-ticks 0 --quiet-stance-blend 0.0"

PHASE="${1:-all}"

run_js() {
  local name="$1"; local mode="$2"; shift 2
  local dst="$OUT/$name"
  if [ -f "$dst/summary.json" ] && [ -f "$dst/episodes.json" ]; then
    echo ">>> [SKIP] $name already exists"
    return 0
  fi
  echo ">>> [RUN] $name ($mode)"
  $P $S_JS $COMMON_OURS --mode "$mode" --tag "$name" --output "$dst" "$@" 2>&1 | tee "$OUT/${name}.log"
  return ${PIPESTATUS[0]}
}

run_gh() {
  local name="$1"; local aim_x="$2"; local goal_id="$3"
  local dst="$OUT/$name"
  if [ -f "$dst/summary.json" ] && [ -f "$dst/episodes.json" ]; then
    echo ">>> [SKIP] $name already exists"
    return 0
  fi
  echo ">>> [RUN] $name (Ground Hit matched to M_ours_d0 + M_ours_zone, aim_x=$aim_x, goal_id=$goal_id)"
  $P $S_GH --headless --ckpt "$GH_CKPT" --serve-set real_match_spec --serve-spec "$SPEC" \
    --d0-ref "$OUT/M_ours_d0/episodes.json" --zone-ref "$OUT/M_ours_zone/episodes.json" \
    --aero-length-m 4.1 --aim-x "$aim_x" --aim-y 0.0 --goal-id "$goal_id" \
    --z-min 0.78 --z-max 1.30 --z-sweet 1.25 --batch-size 512 --tag "$name" --output "$dst" \
    2>&1 | tee "$OUT/${name}.log"
  return ${PIPESTATUS[0]}
}

if [ "$PHASE" = "ours" ] || [ "$PHASE" = "all" ]; then
  run_js M_ours_d0 d0_anchor --actor-ckpt "$ACTOR_32D" --online-joint-plan --center-y-anchor || exit 1
  run_js M_ours_zone zone_main --include-c2 --actor-ckpt "$ACTOR_32D" --online-joint-plan --center-y-anchor || exit 1
fi

if [ "$PHASE" = "exp2" ] || [ "$PHASE" = "all" ]; then
  run_gh E2_ground_hit_opt 4.30 1 || exit 1
  run_gh E2_ground_hit_nom 3.00 0 || exit 1
fi

if [ "$PHASE" = "ablations" ] || [ "$PHASE" = "all" ]; then
  # Ablation 1: Step 32C (unadapted legacy d_net=0.40m weights) WITH online joint plan
  run_js M_abl_step32c_unadapted zone_main --include-c2 --actor-ckpt "$ACTOR_32C" --online-joint-plan --center-y-anchor --fixed-pitch-override -0.075 || exit 1
  # Ablation 2: Step 32D WITHOUT per-trajectory joint plan (fixed mean plane x=0.58m, no y-centering)
  run_js M_abl_no_joint_plan zone_main --include-c2 --actor-ckpt "$ACTOR_32D" --fixed-pitch-override -0.075 || exit 1
  # Ablation 3: Static Jump (No-Move: vx=vy=wz=0, robot stays at spawn)
  run_js M_abl_static_jump zone_main --include-c2 --actor-ckpt "$ACTOR_32D" --online-joint-plan --center-y-anchor --vx-fwd 0.0 --vx-bwd 0.0 --vy-max 0.0 --wz-max 0.0 --d-abort-m 9.9 --t-handoff-min 0.788 || exit 1
fi

if [ "$PHASE" = "polar" ] || [ "$PHASE" = "all" ]; then
  run_js M_ours_polar polar41 --actor-ckpt "$ACTOR_32D" --online-joint-plan --center-y-anchor --polar-radii "$POLAR_RADII" --polar-serves 32 || exit 1
fi

echo "=== REAL_MATCH_SMASH SUITE ($PHASE) COMPLETE ==="
