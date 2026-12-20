#!/bin/bash
set -euo pipefail
export PATH="$PWD/.conda/envs/g3_train/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HOME=$PWD/runs/night01/tmp TMPDIR=$PWD/runs/night01/tmp
mkdir -p "$HOME"
export XDG_CACHE_HOME=$HOME/cache NUMBA_CACHE_DIR=$HOME/numba OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
unset PYTHONPATH
python -B work/scripts/bounded_run.py --name night01/logs/publish_local -- python -B work/scripts/space/night_finish.py >"$HOME/status_final" || { tail -24 runs/night01/logs/publish_local/stdout.log; exit 1; }
tail -3 runs/night01/logs/publish_local/stdout.log
