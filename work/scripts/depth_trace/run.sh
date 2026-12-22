#!/bin/bash
# Only immutable CARLA captures and prior outputs. No model, simulator or network.
set -euo pipefail
name=$1; task=$2
[[ $name =~ ^phase4_2[a-zA-Z0-9_]*$ && $task =~ ^(surfaces|distance|plane|offset|holes|scope)$ ]]
root=$PWD
launch_route() (
 local route=$1
 export SPACE_RUN=night01_$route
 local out=$root/runs/$name/$route/$task
 mkdir -p "$root/runs/$name/$route"
 mkdir "$out" "$out/tmp"
 export HOME="$out/tmp" TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/tmp" NUMBA_CACHE_DIR="$out/tmp/numba"
 export PATH="$root/.conda/envs/g3_train/bin:$PATH" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
 export PYTHONPATH="$root/work/scripts/phase4:$root/work/scripts/space:$root/work/scripts" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2
 unset PYTHONOPTIMIZE RV_PAIRED_RAW RV_PAIRED_OUT
 args=(--ro-bind / / --dev /dev --proc /proc --unshare-net --die-with-parent --tmpfs "$root" --chdir "$root")
 bind_inputs() { local path; for path in "$@"; do args+=(--ro-bind "$root/$path" "$root/$path"); done; }
 bind_inputs .conda/envs/g3_train work/scripts work/configs/resource_limits.json reports/phase4/evidence
 bind_inputs runs/phase4_1/$route/{audit,measure1,verify} runs/$SPACE_RUN/{motion,joint,wide}
 bind_inputs runs/night_pair_$route/{distance,study,scene,final,clean,lateral} runs/night_single_$route/distance
 bind_inputs runs/depthswap_$route/out/{study,scene,final,clean,lateral} runs/phase3_{8m,B}/$route/provenance
 bind_inputs upstream/driverender_161/realityview/preprocessing/pi3x.py
 if [[ $route = turn ]]; then
  bind_inputs runs/transfer01_turn/{camera,review/audit.json,study/native5,distance} runs/transfer01/raw runs/night01_turn/depth
  bind_inputs runs/slope01/{vision,pose_control}
 else
  bind_inputs runs/space01/{truth_8m,depth,distance,study/native5} runs/vision01/runs/camera runs/paired_study/source_truth
 fi
 args+=(--bind "$out" "$out" --bind "$HOME" /tmp)
 log=$name/logs/$task"_"$route
 py=$root/.conda/envs/g3_train/bin/python
 "$py" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" -- "$py" -B -u \
  "$root/work/scripts/depth_trace/$task.py" "$out" >"$out/tmp/receipt" || { tail -20 "runs/$log/stdout.log"; exit 1; }
 tail -1 "runs/$log/stdout.log"
)
if [[ $task = surfaces ]]; then launch_route turn; else
 launch_route straight & worker=$!
 launch_route turn & worker2=$!
 status=0
 wait "$worker" || status=1
 wait "$worker2" || status=1
 exit "$status"
fi
