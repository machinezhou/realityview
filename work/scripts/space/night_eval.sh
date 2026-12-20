#!/bin/bash
set -euo pipefail
[[ $1 == straight || $1 == turn ]]
export SPACE_RUN=night01_$1
dir=evaluation
script=night_media
unset NIGHT_COMPACT
case $2 in
  result) dir=result; script=night_check; export NIGHT_COMPACT=2;;
  release) dir=release; script=night_check; export NIGHT_COMPACT=1;;
  screen) dir=screen; script=night_check;;
  checked) dir=delivery; export NIGHT_PRODUCT=3;;
  product) dir=review; export NIGHT_PRODUCT=1;;
  control) dir=recheck; export NIGHT_PRODUCT=2;;
  oracle) export NIGHT_PRODUCT=0;;
  *) exit 2;;
esac
root=$PWD
export PATH="$root/.conda/envs/g3_train/bin:$PATH"
base=$root/runs/$SPACE_RUN
mkdir "$base/$dir"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HOME=$base/tmp/$dir TMPDIR=$base/tmp/$dir
export XDG_CACHE_HOME=$HOME/cache NUMBA_CACHE_DIR=$HOME/numba
mkdir -p "$HOME"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
unset RV_PAIRED_OUT PYTHONPATH
python=$root/.conda/envs/g3_train/bin/python
log=$SPACE_RUN/logs/$dir
"$python" -B work/scripts/bounded_run.py --name "$log" -- "$python" -B work/scripts/space/"$script".py >"$HOME/status" || { tail -28 "runs/$log/stdout.log"; exit 1; }
tail -6 "runs/$log/stdout.log"
