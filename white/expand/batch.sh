#!/bin/bash
# Sequential map preflight, then simultaneous append-only collection and pairing.
set -euo pipefail
source white/env.sh
export __GL_SHADER_DISK_CACHE=0
label=$1
shift
screen=s27screen$label
cap=s27capture$label
pair=s27match$label
for name in "$screen" "$cap" "$pair"; do test ! -e "runs/$name"; done
setup() {
    local name=$1 limit=$2
    shift 2
    RV_CAPTURE_PATH="$PWD/runs/$name" python3 -B work/scripts/bounded_run.py --kind setup --seconds "$limit" --name "$name" -- python3 -Bu "$@"
}
python3 -B -c "from collect23 import ports; ports()"
setup "$screen" 3600 white/expand/screen.py "$@"
test -s "runs/$screen/plan.json"
python3 -B -c "from collect23 import ports; ports()"
setup "$cap" 14400 white/expand/capture27.py "runs/$screen" &
pid=$!
while ! test -s "runs/$cap/batch.json"; do
    if ! kill -0 "$pid" 2>/dev/null; then wait "$pid"; exit 1; fi
    sleep 3
done
setup "$pair" 15300 -m expand.pair27 "runs/$pair" "runs/$cap" &
child=$!
code=0
wait "$pid" || code=$?
wait "$child" || code=$?
exit "$code"
