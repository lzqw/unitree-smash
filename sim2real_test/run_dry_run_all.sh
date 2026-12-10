#!/usr/bin/env bash
# Offline pure-NumPy dry-run check across ALL commissioned stages (Stages 1 -> 11I).
# ZERO live motor actuation; verifies 100 Hz tick latency (<10 ms), arm slew limits, and safety guard cleanliness.
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$ROOT"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PY="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

STAGES=(
  "stage1_arm_only:4.5"
  "stage2_gentle_hop:4.5"
  "stage3_full_motion:4.5"
  "stage4_triggered_intercept:4.2"
  "stage5a_high_jump:4.5"
  "stage5b_max_jump:4.5"
  "stage6a_rl_v33d_safe:4.8"
  "stage6b_rl_v33d_max:4.8"
  "stage7a_unleashed_safe:4.8"
  "stage7b_limit_max:4.8"
  "stage8_trot_inplace:3.8"
  "stage8a_walk_approach_safe:6.8"
  "stage8b_walk_omni_maneuver:11.0"
  "stage9a_walk_jump_safe:8.8"
  "stage9b_omni_jump_smash:12.0"
  "stage10a_adv_highz_smash:4.8"
  "stage10b_oblique_left_smash:5.0"
  "stage10c_oblique_back_highz:5.0"
  "stage11_0_standby:4.0"
  "stage11a_mid_center_clear:4.2"
  "stage11b_low_lift:4.2"
  "stage11c_high_clear:4.2"
  "stage11d_forehand_left_crosscourt:4.5"
  "stage11e_backhand_right_crosscourt:4.5"
  "stage11f_front_net_drop:4.5"
  "stage11g_backcourt_retreat_clear:4.5"
  "stage11h_wide_lunge_left_right:7.0"
  "stage11i_rally_4shot_medley:10.8"
)

echo "=== QuadSmash Offline All-Stage Dry-Run (ZERO motor actuation) ==="
for entry in "${STAGES[@]}"; do
  stage="${entry%%:*}"
  dur="${entry##*:}"
  PYTHONPATH=. "$PY" sim2real_test/real_robot_test_runner.py \
    --mode dry-run --stage "$stage" --duration-s "$dur"
done
echo "=== ALL ${#STAGES[@]} STAGES DRY-RUN PASSED ==="
