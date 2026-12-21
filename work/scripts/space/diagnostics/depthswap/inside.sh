#!/bin/bash
set -eu
python="$PWD/.conda/envs/g3_train/bin/python"
"$python" -B runs/depthswap/prep.py
for task in legacy scene policy clean front; do
 echo "$(date -Iseconds) $task"
 "$python" -B "work/scripts/space/night_$task.py"
done
for mode in 1 2; do
 NIGHT_COMPACT=$mode "$python" -B work/scripts/space/night_front.py
done
