#!/bin/bash
# Usage from project root: bash white/replay.sh <new capture prefix> <new pair prefix>
set -euo pipefail
source white/env.sh
[[ $1 =~ ^[a-zA-Z0-9_-]+$ && $2 =~ ^[a-zA-Z0-9_-]+$ && $1 != "$2" ]]
RV_CAPTURE_PATH="$PWD/runs/${1}_map" python white/static_export.py
for group in hazard,straight brake,left,right cut,empty,turn,turn_brake occlusion; do
    export RV_CAPTURE_PATH="$PWD/runs/${1}_${group%%,*}" WHITE_EVENTS="$group"
    python white/capture.py
    for event in ${group//,/ }; do
        src="runs/${1}_${group%%,*}/$event"
        dst="runs/${2}_$event"
        if [[ $event == straight ]]; then dst="runs/$2"; fi
        python white/signals.py "$src"
        python white/pair.py "$src" "$dst" "runs/${1}_map/inventory.json"
        python white/audit.py "$dst"
        python white/verify.py "$dst"
        if [[ $event == straight || $event == occlusion ]]; then
            python white/isolation.py "$src" "$dst"
        fi
    done
done
python white/check.py "runs/$2"
python white/gallery.py "runs/$2"
