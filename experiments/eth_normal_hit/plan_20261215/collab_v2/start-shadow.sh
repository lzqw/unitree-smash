#!/bin/bash
# The demonstration service cannot access a production queue through its CLI.
set -euo pipefail
umask 077
V=/home/autodrive/LZQW/experiments/eth_normal_hit/plan_20261215/collab_v2
test "$(realpath -e "$0")" = "$V/start-shadow.sh"
test -z "${1-}"
test ! -e "$V/control/STOP"
exec /usr/bin/systemd-run --user --unit=eth-collab-v2 --collect --service-type=exec \
  --working-directory="$V" --property=UMask=0077 --property=Restart=no \
  --property=NoNewPrivileges=yes --property=LimitCORE=0 \
  --property=RestrictAddressFamilies=AF_UNIX \
  /usr/bin/python3 -IB "$V/relay.py" --mode shadow
