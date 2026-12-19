#!/bin/bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$(realpath -- "$0")")"
test "$PWD" = /home/autodrive/LZQW/experiments/eth_normal_hit/plan_20261215/collab_v2
test ! -e live/state/status.json
test ! -e live/state/start-intent.json
exec systemd-run --user --collect --unit=eth-collab-v2-b1 --service-type=exec --working-directory="$PWD" \
 --property=UMask=0077 --property=Restart=no --property=NoNewPrivileges=yes --property=RestrictAddressFamilies=AF_UNIX \
 /usr/bin/python3 -IB "$PWD/production.py"
