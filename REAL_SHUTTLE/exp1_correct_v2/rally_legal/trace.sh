#!/bin/bash
cd "$(dirname "$0")"
P=/home/autodrive/Isaac/env_isaaclab/bin/python
"$P" -u trace_val.py --method ppo --actor-ckpt "$PWD/run/ppo_selected.pt" --mode d0_anchor --serve-set val128 --headless --real-hw-caps --physics-dt "$1" --obs-delay-s .04 --batch-size 128 --zone-bounds 0.06,0.42,0.62,1.20 --d-abort-m .16 --tag trace --output /tmp/exp1_fair_trace > "run/trace$1.log" 2>&1
