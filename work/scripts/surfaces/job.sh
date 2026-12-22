#!/bin/bash
set -euo pipefail
name=$1; route=$2; job=$3
[[ $name =~ ^phase4_5c[a-z0-9_]*$ && $route =~ ^(straight|turn)$ && $job =~ ^(sweep|base|patch|layers|score|review)$ ]]
root=$PWD; repo=work/scripts/surfaces
out=$root/runs/$name/$route/$job
cpu=$root/.conda/envs/g3_train/bin/python
mkdir -p "$(dirname "$out")"
mkdir "$out" "$out/tmp"
export HOME=$out/tmp TMPDIR=$out/tmp XDG_CACHE_HOME=$out/tmp/cache NUMBA_CACHE_DIR=$out/tmp/numba CUDA_CACHE_PATH=$out/tmp/cuda
export SPACE_RUN=surfaces_$route ARM=$job RV_PAIRED_OUT=product NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$root/work/scripts/space:$root/work/scripts/controls PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset RV_PAIRED_RAW NIGHT_COMPACT
dev=(--dev /dev); if [[ $job = sweep ]]; then dev=(--dev-bind /dev /dev); else export CUDA_VISIBLE_DEVICES=""; fi
args=(--ro-bind / / --proc /proc "${dev[@]}" --unshare-net --die-with-parent --tmpfs "$root"
  --bind "$HOME" /tmp --bind "$out" "$out" --chdir "$root")
mount_ro() { args+=(--ro-bind "$root/$1" "$root/${2:-$1}"); }
for s in .conda/envs/g3_train work/scripts work/configs/resource_limits.json; do mount_ro "$s"; done
cam=runs/vision01/runs/camera
if [[ $route = turn ]]; then cam=runs/transfer01_turn/camera; fi
for f in streams.json rig.npz lenses; do mount_ro "$cam/$f" "runs/camera/$f"; done
mount_ro runs/night_pair_$route/study/native5 runs/input/a/native5
mount_ro runs/night_pair_$route/study/roadview/frozen.json runs/input/a/road.json
mount_ro runs/night_pair_$route/distance runs/input/a/distance
mount_ro runs/phase4_5b/$route/sources runs/input/sources
mount_ro runs/phase4_5b/$route/mixlocal runs/input/mixlocal
mount_ro runs/phase4_5a/$route/prefer runs/input/prior
mount_ro runs/$name/plan.json runs/input/plan.json
case $job in
sweep) script=sweep;;
base|patch|layers)
 if [[ $job != base ]]; then mount_ro runs/$name/$route/sweep runs/input/sweep; fi
 args+=(--size 3200000000 --tmpfs "$root/runs/$SPACE_RUN")
 script=render;;
score|review)
 export SPACE_RUN=night01_$route PYTHONPATH=$PYTHONPATH:$root/work/scripts/phase4:$root/work/scripts/depth_trace:$root/work/scripts
 for s in reports/phase4/{evidence,canopy,interval} runs/phase4_1/$route/{audit,measure1,verify} runs/night_pair_$route/{distance,study} runs/phase3_8m/$route/{input/frames_pc,provenance} runs/phase4_5b/$route/{visual,mixlocal}; do mount_ro "$s"; done
 if [[ $route = turn ]]; then
   for s in runs/transfer01_turn/{camera,distance,study/native5,review/audit.json} runs/transfer01/raw; do mount_ro "$s"; done
 else
   for s in runs/space01/{distance,study/native5,truth_8m,review/visibility_8m} runs/vision01/runs/camera; do mount_ro "$s"; done
 fi
 for s in sweep base patch layers; do mount_ro runs/$name/$route/$s runs/input/$s; done
 if [[ $job = review ]]; then mount_ro runs/$name/$route/score runs/input/score; mount_ro runs/$name/selection.json runs/input/selection.json; fi
 script=$job;;
esac
log=$name/logs/${job}_$route
"$cpu" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" "$cpu" -B -u "$repo/$script.py" "$out" >"$HOME/status" || { tail -26 "runs/$log/stdout.log"; exit 1; }
tail -1 "runs/$log/stdout.log"
