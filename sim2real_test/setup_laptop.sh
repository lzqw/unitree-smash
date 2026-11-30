#!/usr/bin/env bash
# One-click real-robot laptop setup & read-only preflight check for QuadSmash (Go2 + PiPER).
# Safe by design: installs/verifies Python dependencies and runs dry-run + read-only probe only.
# NEVER sends motor actuation commands to Go2 or PiPER.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  for cand in \
    "$HOME/miniconda3/envs/env_sdk/bin/python" \
    "$HOME/anaconda3/envs/env_sdk/bin/python" \
    "$HOME/miniforge3/envs/env_sdk/bin/python" \
    "$HOME/.venvs/quadsmash_real/bin/python" \
    "$(command -v python3 || true)"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      PYTHON_BIN="$cand"
      break
    fi
  done
fi

echo "[SETUP] Project root : $ROOT"
echo "[SETUP] Python binary: $PYTHON_BIN"
"$PYTHON_BIN" --version

echo "[SETUP] Checking required Python packages (numpy, torch, pytest, unitree_sdk2py, piper_sdk)..."
"$PYTHON_BIN" - <<'PY'
import importlib
for mod in ("numpy", "torch", "pytest", "unitree_sdk2py", "piper_sdk"):
    try:
        m = importlib.import_module(mod)
        print(f"  [OK]      {mod}: {getattr(m, '__version__', getattr(m, '__file__', 'installed'))}")
    except Exception as exc:
        print(f"  [MISSING] {mod}: {exc}")
PY

echo "[SETUP] Checking network interfaces for Unitree Go2 (192.168.123.x)..."
ip -br addr || true
GO2_IFACE="${GO2_IFACE:-}"
if [[ -z "$GO2_IFACE" ]]; then
  GO2_IFACE="$(ip -o -4 addr show | awk '$4 ~ /^192\.168\.123\./ {print $2; exit}' || true)"
fi
echo "[SETUP] Detected Go2 interface: ${GO2_IFACE:-<not detected automatically>}"

echo "[SETUP] Checking CAN interfaces for AgileX PiPER..."
ip -br link show type can 2>/dev/null || echo "  (no CAN interface currently up)"

echo "[SETUP] Running offline unit tests..."
PYTHONPATH="$ROOT" "$PYTHON_BIN" -m pytest -q sim2real_test/tests/test_hardware_contract.py sim2real_test/tests/test_safe_motion_controller.py

echo "[SETUP] Running offline 100 Hz dry-run across Stage 1 / Stage 2 / Stage 3..."
for st in stage1_arm_only stage2_gentle_hop stage3_full_motion; do
  PYTHONPATH="$ROOT" "$PYTHON_BIN" sim2real_test/real_robot_test_runner.py --mode dry-run --stage "$st"
done

if [[ -n "$GO2_IFACE" ]]; then
  echo "[SETUP] Running READ-ONLY Go2 probe on $GO2_IFACE (zero actuation)..."
  CAN_ARGS=()
  if ip link show can0 >/dev/null 2>&1; then
    CAN_ARGS=(--piper-can can0)
  fi
  PYTHONPATH="$ROOT" "$PYTHON_BIN" sim2real_test/real_robot_test_runner.py --mode probe --go2-iface "$GO2_IFACE" "${CAN_ARGS[@]}" || true
fi

echo "[SETUP] Done! Next steps (attach overhead safety tether first):"
echo "  Stage 1: PYTHONPATH=$ROOT $PYTHON_BIN sim2real_test/real_robot_test_runner.py --mode live --stage stage1_arm_only --go2-iface ${GO2_IFACE:-eth0} --piper-can can0 --i-understand-hardware-risk"
echo "  Stage 2: PYTHONPATH=$ROOT $PYTHON_BIN sim2real_test/real_robot_test_runner.py --mode live --stage stage2_gentle_hop --go2-iface ${GO2_IFACE:-eth0} --piper-can can0 --i-understand-hardware-risk"
echo "  Stage 3: PYTHONPATH=$ROOT $PYTHON_BIN sim2real_test/real_robot_test_runner.py --mode live --stage stage3_full_motion --go2-iface ${GO2_IFACE:-eth0} --piper-can can0 --i-understand-hardware-risk"
