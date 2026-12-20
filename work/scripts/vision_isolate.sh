#!/bin/bash
set -euo pipefail
# Run from the project root. The external bounded supervisor retains full disk accounting.
r=$PWD
job=$r/runs/vision01
test -f "$job/runs/camera/streams.json"
mounts=(--ro-bind / / --dev-bind /dev /dev --proc /proc --die-with-parent --tmpfs "$r"
        --bind "$job" "$job" --bind "$job/work/tmp" /tmp
        --ro-bind "$r/.conda" "$r/.conda" --ro-bind "$r/.conda" "$job/.conda"
        --ro-bind "$r/work/scripts" "$job/work/scripts"
        --ro-bind "$job/runs/camera" "$job/runs/camera" --ro-bind "$job/runs/cache" "$job/runs/cache")
for d in upstream/{driverender_161,pi3x_control,AnyView-DVS/checkpoints/tokenizer.pth} data/models/{driverender,dr_mesh,pi3x};do
    mounts+=(--ro-bind "$r/$d" "$job/$d")
done
export RV_PAIRED_OUT=visual
exec bwrap "${mounts[@]}" --chdir "$job" -- bash -ec '
test ! -e ../../runs/paired_study && test ! -e ../../runs/paired_02 && test ! -d ../../private
test ! -e runs/paired_study && test ! -d data/carla || exit 10
source work/scripts/dr_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=5 NUMBA_CACHE_DIR="$HOME/numba"
if [ "$1" = cpu ]; then source work/scripts/paired_env.sh; fi
shift
exec "$@"
' vision "$@"
