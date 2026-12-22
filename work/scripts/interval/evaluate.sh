#!/bin/bash
set -euo pipefail
name=$1; route=$2; mode=$3; label=${4:-$mode}
[[ $name =~ ^phase4_5[a-zA-Z0-9_]+$ && $route =~ ^(straight|turn)$ && $mode =~ ^(ranges|follow)$ && $label =~ ^[a-zA-Z0-9_]+$ ]]
root=$PWD
base=runs/$name/$route
out=$root/$base/$label
cpu=$root/.conda/envs/g3_train/bin/python
export SPACE_RUN=night01_$route EXP=$name
export HOME=$out/tmp TMPDIR=$out/tmp XDG_CACHE_HOME=$out/tmp/cache NUMBA_CACHE_DIR=$out/tmp/numba
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH=$root/work/scripts/depth_trace:$root/work/scripts/phase4:$root/work/scripts/space:$root/work/scripts
unset RV_PAIRED_OUT RV_PAIRED_RAW
args=(--ro-bind / / --proc /proc --dev /dev --unshare-net --die-with-parent --tmpfs "$root"
  --bind "$out" "$out" --bind "$HOME" /tmp --chdir "$root")
mount_ro() { local src; for src in "$@"; do args+=(--ro-bind "$root/$src" "$root/$src"); done; }
mount_ro .conda/envs/g3_train work/scripts work/configs/resource_limits.json reports/phase4/{evidence,controls}
mount_ro runs/phase4_1/$route/{audit,measure1,verify} runs/night_pair_$route/{distance,study}
for arm in linear smooth angle witness; do
 [[ -s "$base/$arm/ranges.json" ]]
 if [[ $mode = follow ]]; then [[ -s "$base/$arm/freeze.json" ]]; fi
 mount_ro "$base/$arm"
done
for arm in long adaptive; do
 mount_ro runs/phase4_4a/$route/$arm/data
done
if [[ $route = turn ]]; then
 mount_ro runs/transfer01_turn/{camera,distance,study/native5}
else
 mount_ro runs/space01/{distance,study/native5} runs/vision01/runs/camera
fi
if [[ $mode = follow ]]; then
 mount_ro runs/phase3_8m/$route/provenance runs/phase4_4a/$route/{score_A_verify,score_long,score_adaptive,A_verify/data}
 if [[ $route = turn ]]; then mount_ro runs/transfer01_turn/review/audit.json runs/transfer01/raw
 else mount_ro runs/space01/{truth_8m,review/visibility_8m}; fi
fi
mkdir "$out" "$HOME"
log=$name/logs/${label}_$route
"$cpu" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" "$cpu" -B -u work/scripts/interval/$mode.py "$out" >"$HOME/status" || { tail -25 "runs/$log/stdout.log"; exit 1; }
tail -2 "runs/$log/stdout.log"
