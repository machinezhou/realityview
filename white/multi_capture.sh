#!/bin/bash
set -eu
source white/env.sh
for town in "${@:2}"; do
    python -B - <<'WAIT'
import socket,time
for _ in range(100):
    try:
        for port in (2200,2201,2202,8200):
            with socket.socket() as s:s.bind(('127.0.0.1',port))
        break
    except OSError:time.sleep(1)
else:raise SystemExit('CARLA ports still busy')
WAIT
    export WHITE_MAP=$town RV_CAPTURE_PATH="$PWD/${1}_$town"
    python -B white/capture.py >"${1}_$town.log" 2>&1 || { tail -25 "${1}_$town.log"; exit 1; }
done
