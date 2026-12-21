#!/bin/bash
set -euo pipefail
root=$PWD
route=$1
[[ $route =~ ^(straight|turn)$ ]]
export SPACE_RUN=night01_$route
base=$root/runs/phase3_B
test -s "$base/sealed.json"
stage=${2:-evaluate}
case "$stage" in
    evaluate) leaf=review; script=compare.py ;;
    traffic) leaf=traffic; script=traffic.py ;;
    *) exit 2 ;;
esac
out=$base/$route/$leaf
mkdir "$out" "$out/tmp"
export TMPDIR=$out/tmp HOME=$out/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export NUMBA_CACHE_DIR=$HOME/numba XDG_CACHE_HOME=$HOME/cache
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PATH="$root/.conda/envs/g3_train/bin:$PATH"
export PYTHONPATH="$root/work/scripts/phase3/fidelity:$root/work/scripts/phase3:$root/work/scripts/space:$root/work/scripts"
unset PYTHONOPTIMIZE RV_PAIRED_RAW RV_PAIRED_OUT
args=(--ro-bind / / --dev /dev --proc /proc --unshare-net --die-with-parent
      --tmpfs "$root" --bind "$HOME" /tmp --chdir "$root")
allow() { local path; for path in "$@"; do args+=(--ro-bind "$root/$path" "$root/$path"); done; }
allow .conda/envs/g3_train work/scripts reports/phase3/{native,fidelity}.json reports/phase2/night_resources.json
allow runs/$SPACE_RUN/result/result.json runs/phase3_8m/$route/{conditions.json,input,provenance,replay.mp4,review/videos.json}
allow runs/phase3_B/sealed.json runs/phase3_B/$route/{conditions.json,input,provenance,replay.mp4}
allow runs/phase3_{8m,B}/$route/native/model/${route}_input/generated.mp4
allow runs/phase3_fidelity/$route/frames.json runs/depthswap/impact/$route.json
if [[ $route == straight ]]; then
    allow runs/vision01/runs/camera/rig.npz runs/space01/{truth_8m,study/native5/pose.npy} runs/paired_study/source_truth
else
    allow runs/transfer01_turn/{camera/rig.npz,camera/rgb/sensors.json,review/audit.json,study/native5/pose.npy}
    allow runs/transfer01/raw/{rgb,depth,instance_segmentation}
fi
if [[ $stage == traffic ]]; then allow runs/phase3_B/$route/review/{frames,scores}.json; fi
args+=(--bind "$out" "$out")
py=$root/.conda/envs/g3_train/bin/python
log=phase3_B/logs/${stage}_$route
"$py" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" -- "$py" -B -u \
    "$root/work/scripts/phase3/depth_b/$script" "$out" >"$out/tmp/status" || {
        tail -24 "runs/$log/stdout.log"; exit 1; }
tail -3 "runs/$log/stdout.log"
