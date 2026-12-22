#!/bin/bash
# Prerequisites from the up-facing comparison are already running. Abort on any failed receipt.
set -euo pipefail
cd "$(dirname "$0")"
python3 -IB - <<'PY'
import sys,time
sys.path.insert(0,'.')
from batch import *
start=time.monotonic()
while not all(finished('score_'+a+'_'+r) for a in ('repeat','upper','nosky') for r in routes):
    if time.monotonic()-start>=limit: raise TimeoutError('upper comparison')
    time.sleep(8)
PY
cd ../../..
d=work/scripts/controls
bash "$d/forensics.sh" straight & left=$!
bash "$d/forensics.sh" turn & right=$!
WORKERS=3 SLOTS=4 HEADROOM=9 python3 -IBu "$d/batch.py" selection A_open A_keep A_openkeep B_open B_keep B_openkeep
wait "$left"; wait "$right"
