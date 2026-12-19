#!/bin/bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$(realpath -- "$0")")"
test "$PWD" = /home/autodrive/LZQW/experiments/eth_normal_hit/plan_20261215/collab_v2
test ! -e cycle/state/status.json
test ! -e cycle/state/HALTED
test -f cycle/state/boot-started.json
test -f cycle/state/eth_ack.json
exec systemd-run --user --collect --unit=eth-collab-v2-b2 --service-type=exec --working-directory="$PWD" \
 --property=UMask=0077 --property=Restart=no --property=NoNewPrivileges=yes --property=RestrictAddressFamilies=AF_UNIX \
 /usr/bin/python3 -IB "$PWD/cycle_relay.py"
