#!/bin/bash
# From the project root. Each stage writes a new output; never replace a run.
set -euo pipefail
route=${1:?straight or turn}
name=${2:?new run label}
step=${3:-all}
[[ $route =~ ^(straight|turn)$ && $name =~ ^[A-Za-z0-9_]+$ && $step =~ ^(source|render|all)$ ]]
root=$PWD
cpu=$root/.conda/envs/g3_train/bin/python
scripts=$root/work/scripts
export SPACE_RUN=follow8_${name}_${route}
base=$root/runs/$SPACE_RUN
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" RV_PAIRED_OUT=product
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=3
export PYTHONPATH=$scripts/space:$scripts/controls PATH=${cpu%/*}:$PATH
unset RV_PAIRED_RAW NIGHT_COMPACT NIGHT_BRANCH
cam=runs/vision01/runs/camera
single=runs/space01/depth
if [[ $route == turn ]]; then cam=runs/transfer01_turn/camera; single=runs/night01_turn/depth; fi
"$cpu" -IB - "$step" <<'PY'
from pathlib import Path
import json, shutil, subprocess, sys
limit = json.loads(Path("work/configs/resource_limits.json").read_text())["project_disk_bytes"]
needed = 1_200_000_000 if sys.argv[1]=="source" else 10_000_000_000
used = int(subprocess.check_output(["du","-sB1","."]).split()[0])
if used + needed >= limit or shutil.disk_usage(".").free <= needed:
    raise SystemExit("Insufficient disk headroom for this stage")
PY
if [[ $step == render ]]; then
    [[ -f $base/source.json && ! -e $base/legacy && ! -L $base ]]
else
    mkdir "$base"
fi
mount_input() { args+=(--ro-bind "$root/$1" "$root/$2"); }
execute_stage() {
    local job=$1
    local log=$SPACE_RUN/logs/$job
    export HOME=$base/tmp_$job TMPDIR=$base/tmp_$job
    mkdir "$HOME"
    export XDG_CACHE_HOME=$HOME/cache NUMBA_CACHE_DIR=$HOME/numba
    local args=(--ro-bind / / --proc /proc --dev /dev --unshare-net --die-with-parent
        --tmpfs "$root" --bind "$HOME" /tmp --bind "$base" "$base" --chdir "$root")
    mount_input .conda/envs/g3_train .conda/envs/g3_train
    mount_input work/scripts work/scripts
    for f in streams.json rig.npz lenses; do mount_input "$cam/$f" "runs/camera/$f"; done
    if [[ $job == depth ]]; then
        for f in joint motion wide; do mount_input "runs/night01_$route/$f" "runs/$SPACE_RUN/$f"; done
        mount_input "$single" "runs/$SPACE_RUN/depth"
        mount_input "runs/phase4_4a/$route/gpu_long" "runs/$SPACE_RUN/long"
    fi
    "$cpu" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" "$cpu" -B -u \
        "$scripts/follow8/$job.py" > "$HOME/status" || { tail -30 "runs/$log/stdout.log"; exit 1; }
    tail -1 "runs/$log/stdout.log"
}
if [[ $step != render ]]; then execute_stage depth; fi
if [[ $step != source ]]; then execute_stage render; fi
