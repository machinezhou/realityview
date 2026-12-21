#!/bin/bash
set -eu
root=$PWD
control=$root/runs/depthswap
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 RV_PAIRED_OUT=product
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=6
unset NIGHT_COMPACT
export PYTHONPATH=$root/work/scripts/space
route() {
 export SPACE_RUN=depthswap_$1
 original=space01
 camera=$root/runs/vision01/runs/camera
 if [[ $1 == turn ]]; then original=transfer01_turn; camera=$root/runs/transfer01_turn/camera; fi
 pair=$root/runs/night_pair_$1
 base=$root/runs/$SPACE_RUN
 mkdir "$base"
 mkdir "$base/out" "$base/tmp"
 export HOME=$base/tmp TMPDIR=$base/tmp NUMBA_CACHE_DIR=$base/tmp/numba XDG_CACHE_HOME=$base/tmp/cache
 python=$root/.conda/envs/g3_train/bin/python
 "$python" -B -c 'import sys,json;json.dump(json.load(open(sys.argv[1]))["source_range"],open(sys.argv[2],"x"))' "$root/runs/$original/study/roadview/frozen.json" "$base/hashes.json"
 "$python" -B work/scripts/bounded_run.py --name "$SPACE_RUN/logs/rebuild" -- bwrap --ro-bind / / --proc /proc --dev-bind /dev /dev --die-with-parent --tmpfs "$root" \
 --bind "$HOME" /tmp --bind "$HOME" "$HOME" --ro-bind "$root/.conda" "$root/.conda" --ro-bind "$root/work/scripts" "$root/work/scripts" \
 --ro-bind "$camera/streams.json" "$root/runs/camera/streams.json" --ro-bind "$camera/rig.npz" "$root/runs/camera/rig.npz" --ro-bind "$camera/lenses" "$root/runs/camera/lenses" \
 --ro-bind "$pair/study/native5/pose.npy" "$root/runs/only_odometry/pose.npy" --ro-bind "$pair/study/native5/frozen.json" "$root/runs/only_odometry/frozen.json" \
 --ro-bind "$root/runs/$original/distance" "$root/runs/only_range/distance" --ro-bind "$base/hashes.json" "$root/runs/only_range/hashes.json" \
 --ro-bind "$control/prep.py" "$control/prep.py" --ro-bind "$control/inside.sh" "$control/inside.sh" \
 --bind "$base/out" "$base" --chdir "$root" bash runs/depthswap/inside.sh > "$base/status" || { tail -24 "$base/logs/rebuild/stdout.log"; exit 1; }
 tail -4 "$base/logs/rebuild/stdout.log"
}
route straight & a=$!
route turn & b=$!
failed=0
wait $a || failed=1
wait $b || failed=1
exit $failed
