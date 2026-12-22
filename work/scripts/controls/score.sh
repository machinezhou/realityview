#!/bin/bash
set -euo pipefail
arm=$1; route=$2; name=${3:-phase4_4a}; output=${4:-$name}
[[ $name =~ ^phase4_4[a-zA-Z0-9_]*$ && $output =~ ^phase4_4[a-zA-Z0-9_]*$ && $arm =~ ^[a-zA-Z0-9_]+$ && $route =~ ^(straight|turn)$ ]]
root=$PWD
base=$root/runs/$name/$route
out=$root/runs/$output/$route/score_$arm
export SPACE_RUN=night01_$route ARM=$arm EXP=$name
mkdir -p "$root/runs/$output/$route"; mkdir "$out" "$out/tmp"
export HOME=$out/tmp TMPDIR=$out/tmp XDG_CACHE_HOME=$out/tmp/cache NUMBA_CACHE_DIR=$out/tmp/numba
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH=$root/work/scripts/depth_trace:$root/work/scripts/phase4:$root/work/scripts/space:$root/work/scripts
unset RV_PAIRED_OUT RV_PAIRED_RAW
cpu=$root/.conda/envs/g3_train/bin/python
args=(--ro-bind / / --proc /proc --dev /dev --unshare-net --die-with-parent --tmpfs "$root"
  --bind "$out" "$out" --bind "$HOME" /tmp --chdir "$root")
mount_ro() { local src; for src in "$@"; do args+=(--ro-bind "$root/$src" "$root/$src"); done; }
mount_ro .conda/envs/g3_train work/scripts work/configs/resource_limits.json reports/phase4/{evidence,trace,observability}
mount_ro runs/phase4_1/$route/{audit,measure1,verify} runs/phase4_3a/$route/{reach,pairs}
mount_ro runs/night_pair_$route/{distance,study,lateral} runs/phase3_8m/$route/provenance
if [[ $route = turn ]]; then
 mount_ro runs/transfer01_turn/{camera,review/audit.json,study/native5,distance} runs/transfer01/raw
else
 mount_ro runs/space01/{truth_8m,distance,study/native5} runs/vision01/runs/camera
fi
[[ -f $base/$arm/data/lateral/frozen.json ]]
mount_ro runs/$name/$route/$arm/data
case $arm in
 B_*) mount_ro runs/depthswap_$route/out/{study,distance};;
 *_*) if [[ $arm != A_* ]]; then mount_ro runs/$name/$route/${arm%_*}/data; fi;;
esac
log=$output/logs/score_${arm}_$route
"$cpu" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" "$cpu" -B -u work/scripts/controls/score.py "$out" >"$HOME/status" || { tail -25 "runs/$log/stdout.log"; exit 1; }
tail -2 "runs/$log/stdout.log"
