#!/bin/bash
set -euo pipefail
route=$1; arm=$2; winner=$3; name=$4
[[ $name =~ ^phase4_5b[a-z0-9_]*$ && $route =~ ^(straight|turn)$ && $arm =~ ^(sources|((mix)?(raw|local|pair)))$ && $winner =~ ^(linear|smooth|angle|witness|prefer|fill)$ ]]
root=$PWD
cam=runs/vision01/runs/camera
if [[ $route = turn ]]; then cam=runs/transfer01_turn/camera; fi
out=$root/runs/$name/$route/$arm
mkdir -p "$(dirname "$out")"
mkdir "$out" "$out/tmp"
export SPACE_RUN=canopy_$route ARM=$arm WINNER=$winner RV_PAIRED_OUT=product HOME=$out/tmp TMPDIR=$out/tmp
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XDG_CACHE_HOME=$HOME/cache NUMBA_CACHE_DIR=$HOME/numba
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH=$root/work/scripts/space:$root/work/scripts/controls
unset RV_PAIRED_RAW NIGHT_COMPACT
cpu=$root/.conda/envs/g3_train/bin/python
args=(--ro-bind / / --proc /proc --dev /dev --unshare-net --die-with-parent --tmpfs "$root"
  --bind "$HOME" /tmp --bind "$out" "$out" --chdir "$root")
mount_ro() { args+=(--ro-bind "$root/$1" "$root/${2:-$1}"); }
for src in .conda/envs/g3_train work/scripts work/configs/resource_limits.json; do mount_ro "$src"; done
for file in streams.json rig.npz lenses; do mount_ro "$cam/$file" "runs/camera/$file"; done
mount_ro runs/night_pair_$route/study/native5 runs/input/a/native5
mount_ro runs/night_pair_$route/study/roadview/frozen.json runs/input/a/road.json
mount_ro runs/night_pair_$route/distance runs/input/a/distance
if [[ $arm = sources ]]; then
 for f in joint wide; do mount_ro runs/night01_$route/$f runs/input/$f; done
 mount_ro runs/phase4_4a/$route/gpu_upper runs/input/upper
 job=upper
else
 mount_ro runs/$name/$route/sources runs/input/sources
 if [[ $arm = mix* ]]; then
   mount_ro runs/phase4_5a/$route/$winner/ranges.json runs/input/prior/ranges.json
   for f in runs/phase4_5a/$route/$winner/d*.npz; do mount_ro "$f" runs/input/prior/"${f##*/}"; done
 fi
 args+=(--size 2600000000 --tmpfs "$root/runs/$SPACE_RUN")
 job=render
fi
log=$name/logs/${arm}_$route
"$cpu" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" "$cpu" -B -u work/scripts/canopy/$job.py "$out" >"$HOME/status" || { tail -25 "runs/$log/stdout.log"; exit 1; }
tail -2 "runs/$log/stdout.log"
