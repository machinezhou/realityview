#!/bin/bash
set -euo pipefail
arm=$1; route=$2; name=phase4_4a
[[ $arm =~ ^(bridge|bridgefill|gate)$ && $route =~ ^(straight|turn)$ ]]
files=runs/$name/logs/${arm}_$route
seconds=$(python3 -IB - "$files" <<'PY'
import sys,json,csv,math
from pathlib import Path
p=Path(sys.argv[1])
e=json.loads((p/'execution.json').read_text())
assert 'exit_code' not in e
s=math.ceil(float(list(csv.DictReader((p/'resources.csv').open()))[-1]['elapsed_s']))
print(json.load(open('work/configs/resource_limits.json'))['model_experiment_seconds']-s-30)
PY
)
export WORKERS=3
sed -e 's|repeat\x7cupper|bridge\x7cbridgefill\x7crepeat\x7cupper|' -e 's/mkdir "$out" "$out\/tmp" "$out\/data"/mkdir "$out\/resume"/' -e 's/$out\/tmp/$out\/resume/g' \
 -e '/^mount_ro "$single"/,/^args+=(--bind/{ /^args+=(--bind/!d; }' \
 -e 's/log=$name\/logs\//log=$name\/logs\/resume_/' \
 -e "s/--name /--seconds $seconds --name /" \
 -e 's/"$1" -B -u work\/scripts\/controls\/prepare.py; exec "$1" -B -u work\/scripts\/controls\/replay.py/exec "$1" -B -u work\/scripts\/controls\/resume_ground.py/' \
 work/scripts/controls/cpu.sh | bash -s -- "$arm" "$route" "$name"
bash work/scripts/controls/score.sh "$arm" "$route" "$name"
