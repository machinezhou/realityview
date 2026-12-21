#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/work/scripts/space" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PATH="$PWD/.conda/envs/g3_train/bin:$PATH" HOME="$PWD/runs/depthswap/tmp" TMPDIR="$PWD/runs/depthswap/tmp"
export XDG_CACHE_HOME="$HOME/cache" NUMBA_CACHE_DIR="$HOME/numba"
mkdir -p "$HOME"
unset SPACE_RUN RV_PAIRED_OUT
python -B work/scripts/bounded_run.py --name depthswap/logs/export -- python -B runs/depthswap/export.py > "$HOME/status" || { tail -30 runs/depthswap/logs/export/stdout.log; exit 1; }
tail -4 runs/depthswap/logs/export/stdout.log
