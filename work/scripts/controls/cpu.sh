#!/bin/bash
set -euo pipefail
arm=$1; route=$2; name=${3:-phase4_4a}; inputs=${4:-$name}
[[ $name =~ ^phase4_4[a-zA-Z0-9_]*$ && $inputs =~ ^phase4_4[a-zA-Z0-9_]*$ && $arm =~ ^(repeat|upper|nosky|long|both|pose|sensor|bothpose|longsensor|flat|longflat|gate)$ && $route =~ ^(straight|turn)$ ]]
root=$PWD
camera=runs/vision01/runs/camera; prior=space01; single=runs/space01/depth
if [[ $route = turn ]]; then camera=runs/transfer01_turn/camera; prior=transfer01_turn; single=runs/night01_turn/depth; fi
out=$root/runs/$name/$route/$arm
mkdir -p "$root/runs/$name/$route"
mkdir "$out" "$out/tmp" "$out/data"
export SPACE_RUN=control_${arm}_$route ARM=$arm RV_PAIRED_OUT=product HOME=$out/tmp TMPDIR=$out/tmp
export NUMBA_NUM_THREADS=${WORKERS:-4} OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 XDG_CACHE_HOME=$HOME/cache NUMBA_CACHE_DIR=$HOME/numba
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH=$root/work/scripts/space
unset RV_PAIRED_RAW NIGHT_COMPACT
cpu=$root/.conda/envs/g3_train/bin/python
args=(--ro-bind / / --proc /proc --dev /dev --unshare-net --die-with-parent --tmpfs "$root"
  --bind "$HOME" /tmp --bind "$HOME" "$HOME" --chdir "$root")
mount_ro() { args+=(--ro-bind "$root/$1" "$root/${2:-$1}"); }
for src in .conda/envs/g3_train work/scripts work/configs/resource_limits.json; do mount_ro "$src"; done
for file in streams.json rig.npz lenses; do mount_ro "$camera/$file" "runs/camera/$file"; done
mount_ro "$single" runs/input/depth
for k in joint wide; do mount_ro runs/night01_$route/$k runs/input/$k; done
mount_ro runs/night_pair_$route/study/native5 runs/input/native5
mount_ro runs/night_pair_$route/study/roadview/frozen.json runs/input/road.json
mount_ro runs/night_pair_$route/distance runs/input/distance
case $arm in
 pose|bothpose) mount_ro runs/$prior/study/native5/pose.npy runs/input/known.npy;;
esac
extra=()
case $arm in
 repeat|upper|sensor|long|longsensor) extra=("$arm");;
 bothpose) extra=(sensor);;
 both) extra=(long upper);;
 longflat) extra=(long);;
esac
for k in "${extra[@]}"; do mount_ro runs/$inputs/$route/gpu_$k runs/input/$k; done
args+=(--bind "$out/data" "$root/runs/$SPACE_RUN")
log=$name/logs/${arm}_$route
"$cpu" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" bash -ec '"$1" -B -u work/scripts/controls/prepare.py; exec "$1" -B -u work/scripts/controls/replay.py' _ "$cpu" >"$HOME/status" || { tail -28 "runs/$log/stdout.log"; exit 1; }
tail -2 "runs/$log/stdout.log"
