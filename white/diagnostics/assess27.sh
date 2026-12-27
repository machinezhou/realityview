#!/bin/bash
# Post-selection only. Independent diagnostics may complete even if another check fails.
set -eu
source white/env.sh
export __GL_SHADER_DISK_CACHE=0
stage=$1
catalog=$2
tag=$3
fit=.conda/envs/white_fit/bin/python
test -s "$stage/result.json"
runner=work/scripts/bounded_run.py
for name in "s27verify$tag" "s27support$tag" "s27compare$tag" "s27detail$tag"; do test ! -e "runs/$name"; done
python3 -B "$runner" --name "s27verify$tag" --kind setup --seconds 3600 -- "$fit" -Bu white/diagnostics/report27.py "$stage" "runs/s27verify$tag" &
check_pid=$!
code=0
python3 -B "$runner" --name "s27support$tag" --kind setup --seconds 2400 -- python3 -Bu white/diagnostics/support27.py "runs/s27support$tag" "$catalog" || code=$?
if python3 -B -c 'import sys,json; sys.exit(0 if json.load(open(sys.argv[1]))["within_tolerance"] else 1)' "$stage/result.json"; then
    if python3 -B "$runner" --name "s27compare$tag" --kind model --seconds 5400 -- "$fit" -Bu white/diagnostics/compare27.py "$stage" "runs/s27compare$tag"; then
        python3 -B "$runner" --name "s27detail$tag" --kind setup --seconds 600 -- python3 -Bu white/diagnostics/detail27.py "$catalog" "runs/s27compare$tag" "runs/s27detail$tag" || code=$?
    else
        code=$?
    fi
    bash white/diagnostics/real27.sh "s27real$tag" "$stage" || code=$?
fi
wait "$check_pid" || code=$?
exit "$code"
