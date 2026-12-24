#!/usr/bin/env bash
# Run only the two locked Table 1 baselines. Existing successful evaluations are reusable.
set -euo pipefail
cd "$(dirname "$0")/.."
P=/home/autodrive/Isaac/env_isaaclab/bin/python
J=/home/autodrive/anaconda3/envs/jax/bin/python
export SCRATCH_TRAIN_DIR="${SCRATCH_TRAIN_DIR:-$PWD/scratch_jump/training}"
"$P" scratch_jump/verify_training.py "$SCRATCH_TRAIN_DIR"
for method in ppo amp; do
    # Allow for the Isaac runtime, one 512-environment scene and transient allocations.
    while (( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) < 5800 )); do
        echo "Waiting for free GPU memory before $method"
        sleep 30
    done
    bash run_exp1_correct_suite.sh "$method"
done
"$J" generate_exp1_correct_tables.py --table1-only
"$J" scratch_jump/verify_table1.py
