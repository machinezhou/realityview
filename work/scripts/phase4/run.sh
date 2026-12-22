#!/bin/bash
# Offline evaluation. Only a new output directory is writable in the worker.
set -euo pipefail
root=$PWD
name=$1; task=$2; route=$3
[[ $name =~ ^phase4_1[a-zA-Z0-9_]*$ && $task =~ ^(audit|measure|review|verify)$ && $route =~ ^(straight|turn)$ ]]
export SPACE_RUN=night01_$route
base=$root/runs/$name
attempt=${ATTEMPT:-}
[[ $attempt =~ ^[0-9]*$ ]]
out=$base/$route/$task$attempt
mkdir -p "$base/$route"
mkdir "$out" "$out/tmp"
export HOME=$out/tmp TMPDIR=$out/tmp XDG_CACHE_HOME=$out/tmp/cache NUMBA_CACHE_DIR=$out/tmp/numba
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=3 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
export PATH="$root/.conda/envs/g3_train/bin:$PATH"
export PYTHONPATH="$root/work/scripts/space:$root/work/scripts"
unset PYTHONOPTIMIZE RV_PAIRED_RAW RV_PAIRED_OUT
args=(--ro-bind / / --dev /dev --proc /proc --unshare-net --die-with-parent --tmpfs "$root" --chdir "$root")
allow() { local path; for path in "$@"; do args+=(--ro-bind "$root/$path" "$root/$path"); done; }
allow .conda/envs/g3_train work/scripts work/configs/resource_limits.json reports/phase{2,3}
allow runs/$SPACE_RUN/{motion,joint,wide,refine,score,result} runs/night_pair_$route/{distance,study,lateral} runs/night_single_$route/{distance,study}
allow runs/depthswap/{verified.json,impact,follow_8m.mp4} runs/depthswap_$route/out/{study/native5,lateral} runs/slope01/{result.json,compare/right_depth.mp4}
allow runs/phase3_{8m,B}/$route/{conditions.json,input,provenance}
if [[ $route = straight ]]; then
 allow runs/space01/{truth_8m,depth,distance,study/native5,review/visibility_8m} runs/vision01/runs/camera runs/paired_study/{labels.json,inputs.json,source_truth}
 allow runs/paired_exposure/rgb/trace.jsonl runs/paired_02/{depth,instance_segmentation}/trace.jsonl
else
 allow runs/transfer01_turn/{camera,review/audit.json,study/native5,distance} runs/transfer01/raw runs/night01_turn/depth
fi
if [[ $task != audit ]]; then allow "runs/$name/$route/audit"; fi
if [[ $task = review || $task = verify ]]; then allow "runs/$name/$route/measure1"; fi
if [[ $task = verify ]]; then allow "runs/$name/$route/review"; fi
args+=(--bind "$out" "$out" --bind "$HOME" /tmp)
py="$root/.conda/envs/g3_train/bin/python"
log=$name/logs/${task}${attempt}_$route
"$py" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" -- "$py" -B -u \
 "$root/work/scripts/phase4/$task.py" "$out" >"$out/tmp/status" || { tail -32 "runs/$log/stdout.log"; exit 1; }
tail -3 "runs/$log/stdout.log"
