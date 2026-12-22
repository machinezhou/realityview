#!/bin/bash
set -euo pipefail
name=$1; route=$2; arm=$3
[[ $name =~ ^phase4_5d[a-z0-9_]*$ && $route =~ ^(straight|turn)$ ]]
[[ $arm =~ ^((project_)?(ground|timing|upper|local)|history|score)$ ]]
root=$PWD
job=$root/work/scripts/decision
run=runs/$name/$route
out=$root/$run/$arm
py=$root/.conda/envs/g3_train/bin/python
mkdir -p "$root/$run"
mkdir "$out" "$out/tmp"
export HOME=$out/tmp TMPDIR=$out/tmp NUMBA_CACHE_DIR=$out/tmp/numba XDG_CACHE_HOME=$out/tmp/cache
export SPACE_RUN=decide_$route ARM=$arm RV_PAIRED_OUT=product NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$root/work/scripts/space:$root/work/scripts/controls:$root/work/scripts/interval
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=""
unset RV_PAIRED_RAW NIGHT_COMPACT
args=(--ro-bind / / --proc /proc --dev /dev --unshare-net --die-with-parent --tmpfs "$root"
 --bind "$HOME" /tmp --bind "$out" "$root/runs/results" --chdir "$root")
mount_ro() { args+=(--ro-bind "$root/$1" "$root/${2:-$1}"); }
for p in .conda/envs/g3_train work/scripts work/configs/resource_limits.json; do mount_ro "$p"; done
cam=runs/vision01/runs/camera
if [[ $route == turn ]]; then cam=runs/transfer01_turn/camera; fi
for f in streams.json rig.npz lenses; do mount_ro "$cam/$f" "runs/camera/$f"; done
mount_ro "runs/night_pair_$route/study/native5" runs/input/native
script=$arm
case "$arm" in
ground)
 for a in flat longflat; do
    dir=runs/phase4_4a/$route/$a/data
    mount_ro "$dir/study/native5/frozen.json" "runs/input/$a/native.json"
    mount_ro "$dir/study/roadview/frozen.json" "runs/input/$a/road.json"
    mount_ro "$dir/distance" "runs/input/$a/distance"
 done
 mount_ro "runs/night01_$route/joint" runs/input/joint
 mount_ro "runs/phase4_4a/$route/gpu_long" runs/input/long
 mount_ro "runs/phase4_5b/$route/sources" runs/input/sources
 mount_ro "runs/phase4_5b/$route/mixlocal/ranges.json" runs/input/reference.json;;
timing)
 mount_ro "$run/ground" runs/input/ground
 mount_ro "runs/phase4_4a/$route/flat/data/distance" runs/input/raw
 mount_ro "runs/phase4_4a/$route/flat/data/study/roadview/frozen.json" runs/input/raw.json;;
upper)
 mount_ro "$run/timing" runs/input/timing
 for a in joint wide; do mount_ro "runs/night01_$route/$a" "runs/input/$a"; done
 mount_ro "runs/phase4_4a/$route/gpu_upper" runs/input/upper
 mount_ro "runs/phase4_5b/$route/sources" runs/input/sources;;
local)
 mount_ro "$run/upper" runs/input/upper
 mount_ro "runs/phase4_5c/$route/sweep" runs/input/search;;
project_*)
 src=${arm#project_}
 mkdir "$out/data" "$out/data/distance"
 args+=(--bind "$out/data" "$root/runs/$SPACE_RUN")
 mount_ro "$run/$src" "runs/$SPACE_RUN/distance"
 mount_ro "$run/$src" "runs/input/$src"
 script=project;;
history)
 mount_ro "$run/project_local" runs/input/projection
 mount_ro "$run/local" runs/input/local
 mount_ro "$run/upper" runs/input/upper;;
score)
 export SPACE_RUN=night01_$route PYTHONPATH=$PYTHONPATH:$root/work/scripts/phase4:$root/work/scripts/depth_trace:$root/work/scripts
 for p in reports/phase4/{evidence,surfaces} runs/phase4_1/$route/{audit,measure1,verify} runs/night_pair_$route/{distance,study} runs/phase3_8m/$route/{input/frames_pc,provenance} runs/phase4_5b/$route/{sources,mixlocal} runs/phase4_5a/$route/prefer runs/phase4_5c_checked/$route/{patch,votes,sweep}; do mount_ro "$p"; done
 if [[ $route == turn ]]; then
  for p in runs/transfer01_turn/{camera,distance,study/native5,review/audit.json} runs/transfer01/raw; do mount_ro "$p"; done
 else
  for p in runs/space01/{distance,study/native5,truth_8m,review/visibility_8m} runs/vision01/runs/camera; do mount_ro "$p"; done
 fi
 for a in ground timing upper local project_ground project_timing project_upper project_local history; do mount_ro "$run/$a" "runs/input/$a"; done
 args+=(--bind "$out" "$out");;
esac
log=$name/logs/${arm}_$route
"$py" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" "$py" -B -u "$job/$script.py" "$out" >"$HOME/status" || { tail -35 "runs/$log/stdout.log"; exit 1; }
tail -1 "runs/$log/stdout.log"
