#!/bin/bash
set -euo pipefail
arm=swap; route=$1; name=$2; output=$name
[[ $name =~ ^phase4_4[a-zA-Z0-9_]*$ && $output =~ ^phase4_4[a-zA-Z0-9_]*$ && $arm =~ ^[a-zA-Z0-9_]+$ && $route =~ ^(straight|turn)$ ]]
root=$PWD
base=$root/runs/$name/$route
out=$root/runs/$output/$route/exchange_$arm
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
if [[ $route = straight ]]; then mount_ro runs/space01/review/visibility_8m; fi
for k in A_verify A_hold long long_hold; do
 [[ $k =~ ^[a-z0-9_A-Z]+$ ]]
 mount_ro runs/$name/$route/score_$k runs/$name/$route/$k/data
done
log=$output/logs/exchange_${arm}_$route
"$cpu" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" "$cpu" -B -u work/scripts/controls/exchange.py "$out" >"$HOME/status" || { tail -25 "runs/$log/stdout.log"; exit 1; }
tail -2 "runs/$log/stdout.log"
