#!/usr/bin/env bash
# Stage 0.5B: Go2-only gentle stand-up, calm upright hold, and gentle sit-down (NO jump, NO PiPER move).
# Prerequisite: attach overhead safety tether, lay Go2 down safely, confirm motor temps < 60C.
# Press ENTER (or remote L2+A) after standing to gently sit down; press SPACE / ESC / L2+B / L1+L2 / Start / Ctrl+C for immediate E-STOP.
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$ROOT"
export CYCLONEDDS_HOME="$ROOT/cyclonedds_0102"
IFACE="${GO2_IFACE:-enx9c69d36ff46a}"
exec env PYTHONPATH=. .venv/bin/python sim2real_test/real_robot_test_runner.py \
  --mode live --stage stage0_stand_only --go2-iface "$IFACE" \
  --pre-move-s 4.0 --duration-s 4.0 \
  --release-high-level --i-understand-hardware-risk "$@"
