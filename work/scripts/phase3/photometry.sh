#!/bin/bash
set -euo pipefail
root=$PWD
route=$1
[[ $route == straight || $route == turn ]]
export SPACE_RUN=night01_$route
run=phase3_fidelity
dir=$root/runs/$run/$route
test -s "$dir/scores.json" && test ! -e "$dir/photometry.json"
export HOME=$dir/tmp/photometry TMPDIR=$dir/tmp/photometry PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export XDG_CACHE_HOME=$HOME/cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
export PATH=$root/.conda/envs/g3_train/bin:$PATH
export PYTHONPATH=$root/work/scripts/phase3/fidelity:$root/work/scripts/space:$root/work/scripts
unset PYTHONOPTIMIZE RV_PAIRED_OUT RV_PAIRED_RAW
mkdir "$HOME"
args=(--ro-bind / / --dev /dev --proc /proc --unshare-net --die-with-parent --tmpfs "$root"
      --bind "$dir" "$dir" --bind "$HOME" /tmp --chdir "$root")
allow() { local p; for p in "$@"; do args+=(--ro-bind "$root/$p" "$root/$p"); done; }
allow .conda/envs/g3_train work/scripts reports/phase3/native.json runs/phase3_8m/$route/{conditions.json,input,provenance,native}
allow runs/$run/$route/{scores.json,frames.json,fidelity.mp4}
if [[ $route == straight ]]; then
    allow runs/space01/truth_8m runs/paired_study/source_truth
else
    allow runs/transfer01_turn/{camera/rgb/sensors.json,review/audit.json} runs/transfer01/raw/{rgb,depth,instance_segmentation}
fi
py=$root/.conda/envs/g3_train/bin/python
log=$run/logs/light_$route
"$py" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" -- "$py" -B -u \
    "$root/work/scripts/phase3/photometry.py" "$dir" >"$HOME/status" || {
        tail -24 "runs/$log/stdout.log"; exit 1; }
tail -1 "runs/$log/stdout.log"
