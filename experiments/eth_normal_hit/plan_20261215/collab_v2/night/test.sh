#!/bin/bash
set -eu
/usr/bin/python3 -IB - <<'PY'
import sys,runpy
from pathlib import Path
s=Path('night/stage').resolve()
sys.path[:0]=[str(s),str(Path.cwd())]
import bridge,b2_core
sys.path.insert(0,str(s))
import cycle_relay
assert Path(cycle_relay.__file__).parent==s
assert bridge.BUDGET==50 and bridge.MAX_FIX==5
assert b2_core.LIMIT==50 and cycle_relay.REPAIRS==5
b2_core.checkdirs()
assert bridge.JOB_RE.fullmatch('ETH-20261215-T02-v51') and not bridge.JOB_RE.fullmatch('ETH-20261215-T02-v52')
runpy.run_path(str(s/'tests/test_b2.py'),run_name='__main__')
PY
