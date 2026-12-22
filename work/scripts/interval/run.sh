#!/bin/bash
set -euo pipefail
arm=$1; route=$2; name=$3
[[ $name =~ ^phase4_5[a-zA-Z0-9_]+$ && $arm =~ ^(linear|smooth|angle|witness)$ && $route =~ ^(straight|turn)$ ]]
root=$PWD
cam=runs/vision01/runs/camera
if [[ $route = turn ]]; then cam=runs/transfer01_turn/camera; fi
out=$root/runs/$name/$route/$arm
mkdir -p "$(dirname "$out")"
mkdir "$out" "$out/tmp"
export SPACE_RUN=interval_$route ARM=$arm RV_PAIRED_OUT=product HOME=$out/tmp TMPDIR=$out/tmp
export NUMBA_NUM_THREADS=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XDG_CACHE_HOME=$HOME/cache NUMBA_CACHE_DIR=$HOME/numba
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH=$root/work/scripts/space:$root/work/scripts/controls
unset RV_PAIRED_RAW NIGHT_COMPACT
cpu=$root/.conda/envs/g3_train/bin/python
args=(--ro-bind / / --proc /proc --dev /dev --unshare-net --die-with-parent --tmpfs "$root"
  --bind "$HOME" /tmp --bind "$out" "$out" --chdir "$root")
mount_ro() { args+=(--ro-bind "$root/$1" "$root/${2:-$1}"); }
for src in .conda/envs/g3_train work/scripts work/configs/resource_limits.json; do mount_ro "$src"; done
for file in streams.json rig.npz lenses; do mount_ro "$cam/$file" "runs/camera/$file"; done
mount_ro runs/night01_$route/joint runs/input/joint
mount_ro runs/phase4_4a/$route/gpu_long runs/input/long
for tag in a b; do
 src=runs/night_pair_$route
 if [[ $tag = b ]]; then src=runs/phase4_4a/$route/long/data; fi
 mount_ro "$src/study/native5" runs/input/$tag/native5
 mount_ro "$src/study/roadview/frozen.json" runs/input/$tag/road.json
 mount_ro "$src/distance" runs/input/$tag/distance
done
# Reproducible working buffers live only in project-local RAM; outputs are lossless.
args+=(--size 2600000000 --tmpfs "$root/runs/$SPACE_RUN")
log=$name/logs/${arm}_$route
"$cpu" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" "$cpu" -B -u work/scripts/interval/run.py "$out" >"$HOME/status" || { tail -28 "runs/$log/stdout.log"; exit 1; }
tail -2 "runs/$log/stdout.log"
