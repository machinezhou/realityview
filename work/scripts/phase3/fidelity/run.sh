#!/bin/bash
# CPU evaluation only. New destination for each attempt, no model/weight mounts.
set -euo pipefail
root=$PWD
run=${FIDELITY_RUN:-phase3_fidelity}
route=$1
[[ $route =~ ^(straight|turn)$ && $run =~ ^phase3_fidelity(_[a-zA-Z0-9]+)?$ ]]
export SPACE_RUN=night01_$route
out=$root/runs/$run/$route
mkdir -p "$root/runs/$run"
mkdir "$out" "$out/tmp"
export TMPDIR=$out/tmp HOME=$out/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export NUMBA_CACHE_DIR=$HOME/numba XDG_CACHE_HOME=$HOME/cache
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PATH="$root/.conda/envs/g3_train/bin:$PATH"
export PYTHONPATH="$root/work/scripts/space:$root/work/scripts"
unset PYTHONOPTIMIZE RV_PAIRED_RAW RV_PAIRED_OUT
args=(--ro-bind / / --dev /dev --proc /proc --unshare-net --die-with-parent
      --tmpfs "$root" --bind "$out" "$out" --bind "$HOME" /tmp --chdir "$root")
allow() { local path; for path in "$@"; do args+=(--ro-bind "$root/$path" "$root/$path"); done; }
allow .conda/envs/g3_train work/scripts reports/phase3/native.json reports/phase2/night_resources.json
allow runs/$SPACE_RUN/result/result.json runs/phase3_8m/$route/{conditions.json,input,provenance,replay.mp4,review/videos.json}
allow "runs/phase3_8m/$route/native/model/${route}_input/generated.mp4"
if [[ $route == straight ]]; then
    allow runs/vision01/runs/camera/rig.npz runs/space01/{truth_8m,study/native5/pose.npy} runs/paired_study/source_truth
else
    allow runs/transfer01_turn/{camera/rig.npz,camera/rgb/sensors.json,review/audit.json,study/native5/pose.npy}
    allow runs/transfer01/raw/{rgb,depth,instance_segmentation}
fi
py=$root/.conda/envs/g3_train/bin/python
log=$run/logs/$route
"$py" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" -- "$py" -B -u \
    "$root/work/scripts/phase3/fidelity/measure.py" "$out" >"$out/tmp/status" || {
        tail -24 "runs/$log/stdout.log"; exit 1; }
tail -3 "runs/$log/stdout.log"
