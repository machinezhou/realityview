#!/bin/bash
set -eu
export PYTHONPATH="$PWD/work/scripts/space" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PATH="$PWD/.conda/envs/g3_train/bin:$PATH" HOME="$PWD/runs/depthswap/impact" TMPDIR="$PWD/runs/depthswap/impact"
export XDG_CACHE_HOME="$HOME/cache" NUMBA_CACHE_DIR="$HOME/numba"
unset RV_PAIRED_OUT
run_measure() {
 export SPACE_RUN=night01_$1
 python -B work/scripts/bounded_run.py --name depthswap/logs/impact_$1 -- python -B runs/depthswap/impact/measure.py > "$HOME/status_$1" || { tail -30 runs/depthswap/logs/impact_$1/stdout.log; exit 1; }
 cat runs/depthswap/logs/impact_$1/stdout.log
}
run_measure straight & first=$!
run_measure turn
wait $first
