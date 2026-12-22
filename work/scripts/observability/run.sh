#!/bin/bash
# Only immutable CARLA captures and prior outputs. No model, simulator or network.
set -euo pipefail
name=$1; task=$2
[[ $name =~ ^phase4_3[a-zA-Z0-9_]*$ && $task =~ ^(reach|pairs|audit)$ ]]
root=$PWD
launch_route() (
 local route=$1
 export SPACE_RUN=night01_$route
 local out=$root/runs/$name/$route/$task
 mkdir -p "$root/runs/$name/$route"
 mkdir "$out" "$out/tmp"
 export HOME="$out/tmp" TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/tmp" NUMBA_CACHE_DIR="$out/tmp/numba"
 export PATH="$root/.conda/envs/g3_train/bin:$PATH" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
 export PYTHONPATH="$root/work/scripts/depth_trace:$root/work/scripts/phase4:$root/work/scripts/space:$root/work/scripts" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=6
 unset PYTHONOPTIMIZE RV_PAIRED_RAW RV_PAIRED_OUT
 args=(--ro-bind / / --dev /dev --proc /proc --unshare-net --die-with-parent --tmpfs "$root" --chdir "$root")
 bind_inputs() { local path; for path in "$@"; do args+=(--ro-bind "$root/$path" "$root/$path"); done; }
 bind_inputs .conda/envs/g3_train work/scripts work/configs/resource_limits.json reports/phase4/{evidence,trace}
 bind_inputs runs/phase4_1/$route/{audit,measure1,verify}
 bind_inputs runs/night_pair_$route/{distance,study/native5}
 bind_inputs runs/depthswap_$route/out/{study/native5,lateral} runs/phase3_{8m,B}/$route/provenance
 if [[ $route = turn ]]; then
  bind_inputs runs/transfer01_turn/{camera,review/audit.json,study/native5,study/env_cal,distance} runs/transfer01/raw runs/night01_turn/depth
 else
  bind_inputs runs/space01/{truth_8m,distance,study/native5,study/env_cal,review/visibility_8m} runs/vision01/runs/camera runs/paired_study/source_truth
 fi
 if [[ $task = audit ]]; then
  for step in reach pairs; do
   src=$name
   if [[ $step = reach && -n $(printenv REACH) ]]; then src=$REACH; fi
   if [[ $step = pairs && -n $(printenv PAIRS) ]]; then src=$PAIRS; fi
   [[ $src =~ ^phase4_3[a-zA-Z0-9_]*$ ]]
   bind_inputs runs/$src/$route/$step
  done
 fi
 args+=(--bind "$out" "$out" --bind "$HOME" /tmp)
 log=$name/logs/$task"_"$route
 py=$root/.conda/envs/g3_train/bin/python
 "$py" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" -- "$py" -B -u \
  "$root/work/scripts/observability/$task.py" "$out" >"$out/tmp/receipt" || { tail -20 "runs/$log/stdout.log"; exit 1; }
 tail -1 "runs/$log/stdout.log"
)

launch_route straight & worker=$!
launch_route turn & worker2=$!
 status=0
 wait "$worker" || status=1
 wait "$worker2" || status=1
 exit "$status"
