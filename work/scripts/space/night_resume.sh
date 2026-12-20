#!/bin/bash
# Only for unexpected host interruption during the final CPU rasterization.
set -euo pipefail
root=$PWD
export SPACE_RUN=$1
[[ $SPACE_RUN =~ ^night(01|_pair|_single)_(turn|straight)$ ]]
base=$root/runs/$SPACE_RUN
[[ ! -e $base/legacy/complete.json && -f $base/study/shift_added8/frozen.json ]]
if grep -Eq 'TIME_LIMIT|DISK_LIMIT' "$base/logs/legacy/execution.json"; then exit 1; fi
if pgrep -af 'python .*bounded_run[.]py' | grep -F "$SPACE_RUN/logs/legacy " >/dev/null; then exit 1; fi
camera=$root/runs/vision01/runs/camera
if [[ $SPACE_RUN = *_turn ]]; then camera=$root/runs/transfer01_turn/camera; fi
export RV_PAIRED_OUT=product PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=5
export HOME=$base/tmp/legacy TMPDIR=$base/tmp/legacy XDG_CACHE_HOME=$base/tmp/legacy/cache NUMBA_CACHE_DIR=$base/tmp/legacy/numba
unset PYTHONPATH
p=$root/.conda/envs/g3_train/bin/python
log=$SPACE_RUN/logs/continue
"$p" -B work/scripts/bounded_run.py --name "$log" -- bwrap --ro-bind / / --proc /proc --dev-bind /dev /dev --die-with-parent --tmpfs "$root" \
 --bind "$HOME" /tmp --bind "$HOME" "$HOME" --ro-bind "$root/.conda" "$root/.conda" --ro-bind "$root/work/scripts" "$root/work/scripts" \
 --ro-bind "$camera/rig.npz" "$root/runs/camera/rig.npz" --ro-bind "$camera/streams.json" "$root/runs/camera/streams.json" \
 --ro-bind "$camera/lenses" "$root/runs/camera/lenses" --ro-bind "$base/distance" "$base/distance" --bind "$base/study" "$base/study" \
 --bind "$base/legacy" "$base/legacy" --chdir "$root" "$p" -B work/scripts/space/night_resume.py >"$HOME/resumed" || { tail -20 "runs/$log/stdout.log"; exit 1; }
tail -4 "runs/$log/stdout.log"
