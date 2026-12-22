#!/bin/bash
set -euo pipefail
name=$1; route=$2; step=$3; label=${4:-$step}
[[ $name =~ ^phase4_5b[a-z0-9_]*$ && $route =~ ^(straight|turn)$ && $step =~ ^(source|follow)$ && $label =~ ^[a-z0-9_]+$ ]]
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
mount_ro .conda/envs/g3_train work/scripts work/configs/resource_limits.json reports/phase4/{evidence,controls,interval}
mount_ro runs/phase4_1/$route/{audit,measure1,verify} runs/night_pair_$route/{distance,study}
mount_ro runs/$name/plan.json "$base/sources"
winner=$(python3 -IB -c 'import json,sys;print(json.load(open(sys.argv[1]))["winner"])' "runs/$name/plan.json")
mount_ro runs/phase4_5a/$route/"$winner"
if [[ $route = turn ]]; then
 mount_ro runs/transfer01_turn/{camera,distance,study/native5}
else
 mount_ro runs/space01/{distance,study/native5} runs/vision01/runs/camera
fi
if [[ $step = follow ]]; then
 for arm in raw local pair mixraw mixlocal mixpair; do
   [[ -s "$base/$arm/freeze.json" ]]
   mount_ro "$base/$arm"
 done
 mount_ro runs/phase4_4a/$route/A_verify/data runs/phase3_8m/$route/provenance "$base/source"
 if [[ $route = turn ]]; then mount_ro runs/transfer01_turn/review/audit.json runs/transfer01/raw
 else mount_ro runs/space01/{truth_8m,review/visibility_8m}; fi
fi
mkdir "$out" "$HOME"
log=$name/logs/${label}_$route
"$cpu" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" "$cpu" -B -u work/scripts/canopy/$step.py "$out" >"$HOME/status" || { tail -25 "runs/$log/stdout.log"; exit 1; }
tail -n 8 "runs/$log/stdout.log"
