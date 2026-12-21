#!/bin/bash
set -euo pipefail
route=$1
[[ $route =~ ^(straight|turn)$ ]]
root=$PWD
export SPACE_RUN=depthswap_$route/out
base=$root/runs/phase3_B
here=$base/$route
mkdir "$here" "$here/tmp"
export HOME=$here/tmp TMPDIR=$here/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export NUMBA_CACHE_DIR=$HOME/numba XDG_CACHE_HOME=$HOME/cache
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PATH="$root/.conda/envs/g3_train/bin:$PATH"
export PYTHONPATH="$root/work/scripts/space:$root/work/scripts"
unset PYTHONOPTIMIZE RV_PAIRED_RAW RV_PAIRED_OUT
args=(--ro-bind / / --dev /dev --proc /proc --unshare-net --die-with-parent
      --tmpfs "$root" --bind "$here" "$here" --bind "$HOME" /tmp --chdir "$root")
allow() { local path; for path in "$@"; do args+=(--ro-bind "$root/$path" "$root/$path"); done; }
allow .conda/envs/g3_train work/scripts reports/phase3/native.json upstream/driverender_161
allow runs/phase3_B/baseline.json runs/phase3_8m/$route/input runs/depthswap/{verified.json,${route}_depth_only_right.mp4}
allow runs/depthswap_$route/hashes.json runs/$SPACE_RUN/{inputs.json,distance,lateral,clean/frozen.json}
allow runs/$SPACE_RUN/study/{env_cal,roadview,road_checked,native5,env_texture8,env_columns8,body_added8,shift_added8,recovery_result8}
camera=$root/runs/vision01/runs/camera
if [[ $route == turn ]]; then camera=$root/runs/transfer01_turn/camera; fi
for d in streams.json rig.npz lenses; do
    args+=(--ro-bind "$camera/$d" "$root/runs/camera/$d")
done
py=$root/.conda/envs/g3_train/bin/python
log=phase3_B/logs/prepare_$route
"$py" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" -- "$py" -B -u \
    "$root/work/scripts/phase3/depth_b/prepare_b.py" "$here" >"$HOME/status" || {
        tail -24 "runs/$log/stdout.log"; exit 1; }
tail -1 "runs/$log/stdout.log"
