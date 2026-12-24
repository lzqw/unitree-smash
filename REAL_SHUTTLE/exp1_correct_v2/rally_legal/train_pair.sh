#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
P=/home/autodrive/Isaac/env_isaaclab/bin/python
for method in ppo amp; do
  if grep -q "^$method TRAINING COMPLETE" "run/$method.log" 2>/dev/null; then continue; fi
  while (( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) < 7200 )); do sleep 15; done
  args=()
  if [[ -s "run/${method}_resume.pt" ]]; then args+=(--resume); fi
  echo "Starting $method $(date)"
  "$P" -u train.py --method "$method" --headless "${args[@]}" >>"run/$method.log" 2>&1 || { tail -24 "run/$method.log"; exit 1; }
  tail -2 "run/$method.log"
done
