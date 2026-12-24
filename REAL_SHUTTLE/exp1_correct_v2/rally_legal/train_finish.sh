#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
P=/home/autodrive/Isaac/env_isaaclab/bin/python
"$P" lock_validation.py
"$P" prepare_finish.py
for method in ppo amp; do
  if grep -q "^$method TRAINING COMPLETE" "final/$method.log" 2>/dev/null; then continue; fi
  while (( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) < 7200 )); do sleep 15; done
  echo "Continuing $method $(date)"
  "$P" -u finish.py --method "$method" --out final --updates 420 --resume --headless >>"final/$method.log" 2>&1 || { tail -24 "final/$method.log"; exit 1; }
  tail -2 "final/$method.log"
done
"$P" final_lock.py
