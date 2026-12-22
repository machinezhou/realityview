#!/bin/bash
set -euo pipefail
mode=$1; route=$2; branch=${3:-A}; name=${4:-phase4_4a}
[[ $name =~ ^phase4_4[a-zA-Z0-9_]*$ && $mode =~ ^(open|keep|openkeep|verify)$ && $route =~ ^(straight|turn)$ && $branch =~ ^(A|B|upper|long|both)$ ]]
root=$PWD
camera=runs/vision01/runs/camera
if [[ $route = turn ]]; then camera=runs/transfer01_turn/camera; fi
orig=runs/night_pair_$route
if [[ $branch = B ]]; then orig=runs/depthswap_$route/out
elif [[ $branch != A ]]; then orig=runs/$name/$route/$branch/data; fi
arm=${branch}_$mode
out=$root/runs/$name/$route/$arm
mkdir -p "$root/runs/$name/$route"; mkdir "$out" "$out/tmp" "$out/data" "$out/data/lateral"
export SPACE_RUN=select_${arm}_$route SWITCH=$mode RV_PAIRED_OUT=product HOME=$out/tmp TMPDIR=$out/tmp
export NUMBA_NUM_THREADS=${WORKERS:-4} OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 XDG_CACHE_HOME=$HOME/cache NUMBA_CACHE_DIR=$HOME/numba
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH=$root/work/scripts/space
unset RV_PAIRED_RAW NIGHT_COMPACT
cpu=$root/.conda/envs/g3_train/bin/python
args=(--ro-bind / / --proc /proc --dev /dev --unshare-net --die-with-parent --tmpfs "$root"
  --bind "$HOME" /tmp --bind "$HOME" "$HOME" --chdir "$root")
mount_ro() { args+=(--ro-bind "$root/$1" "$root/${2:-$1}"); }
for src in .conda/envs/g3_train work/scripts work/configs/resource_limits.json; do mount_ro "$src"; done
for file in streams.json rig.npz lenses; do mount_ro "$camera/$file" "runs/camera/$file"; done
for k in study distance; do mount_ro "$orig/$k" "runs/$SPACE_RUN/$k"; done
mkdir "$out/data/refine"
for k in scene final clean lateral; do
 if [[ $k = lateral || $mode = open || ( $k = clean && $mode != verify ) ]]; then
   mkdir -p "$out/data/$k"
   args+=(--bind "$out/data/$k" "$root/runs/$SPACE_RUN/$k")
 else
   source=$orig
   if [[ $mode = openkeep ]]; then source=runs/$name/$route/${branch}_open/data; fi
   mount_ro "$source/$k" "runs/$SPACE_RUN/$k"
 fi
done
args+=(--ro-bind "$out/data/refine" "$root/runs/$SPACE_RUN/refine")
if [[ $mode = verify ]]; then mount_ro "$orig/lateral" "runs/$SPACE_RUN/original"; fi
log=$name/logs/${arm}_$route
"$cpu" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" "$cpu" -B -u work/scripts/controls/selection.py >"$HOME/status" || { tail -26 "runs/$log/stdout.log"; exit 1; }
tail -1 "runs/$log/stdout.log"
