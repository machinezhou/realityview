#!/bin/bash
# Additional lag schedule. Mirror the same isolation and frozen code for both stages.
set -euo pipefail
task=$1; route=$2; name=${3:-phase4_4a}
if [[ $task = gpu ]]; then
 sed -e 's/repeat|upper|long/repeat|upper|adaptive|long/' \
     -e '/^args+=(--bind "$out"/i mount_ro runs/night_pair_$route/distance runs/$SPACE_RUN/distance\nmount_ro runs/night_pair_$route/study/roadview/frozen.json runs/$SPACE_RUN/road.json' \
     -e 's/"$gpu" -B -u work\/scripts\/controls\/window.py/bash -ec \x27"$1" -B -u work\/scripts\/controls\/history.py; exec "$2" -B -u work\/scripts\/controls\/adaptive.py window\x27 _ "$cpu" "$gpu"/' work/scripts/controls/gpu.sh | NUMBA_NUM_THREADS=2 bash -s -- adaptive "$route" "$name"
elif [[ $task = cpu ]]; then
 sed -e 's/repeat|upper|nosky/repeat|upper|adaptive|nosky/' -e 's/repeat|upper|sensor/repeat|upper|adaptive|sensor/' \
     -e 's/controls\/prepare.py/controls\/adaptive.py prepare/' work/scripts/controls/cpu.sh | bash -s -- adaptive "$route" "$name"
else
 exit 2
fi
