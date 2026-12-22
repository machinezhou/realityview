#!/bin/bash
# Submit CPU replays only after the matching producer has exited cleanly.
set -euo pipefail
name=$1; shift
[[ $name =~ ^phase4_4[a-zA-Z0-9_]*$ ]]
launch() {
 local arm=$1 route=$2 src=$3 receipt m
 if [[ -n $src ]]; then
    receipt=runs/$name/logs/gpu_${src}_$route/execution.json
    local end=$((SECONDS+$(python3 -IB -c "import json;print(json.load(open('work/configs/resource_limits.json'))['model_experiment_seconds'])")))
    until [[ -s $receipt ]] && grep -q '"exit_code"' "$receipt"; do
        if ((SECONDS>=end)); then return 2; fi
        sleep 4
    done
    grep -q '"exit_code": 0' "$receipt" || return 1
 fi
 m=$(du -sB1 . |cut -f1)
 python3 -IB -c "import json;assert $m + ${MARGIN_GB:-17}*10**9 < json.load(open('work/configs/resource_limits.json'))['project_disk_bytes']"
 bash work/scripts/controls/cpu.sh "$arm" "$route" "$name" "${INPUTS:-$name}"
}
for a in "$@"; do
 src=""
 case $a in repeat|upper|long|sensor|longsensor) src=$a;; both|longflat) src=long;; bothpose) src=sensor;; esac
 launch "$a" straight "$src" & p=$!
 launch "$a" turn "$src" & q=$!
 f=0
 wait "$p" || f=1
 wait "$q" || f=1
 (( f==0 )) || exit 1
done
