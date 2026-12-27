#!/bin/bash
set -euo pipefail
name=$1
stage=$2
[[ "$name" =~ ^[[:alnum:]]+$ ]]
test -d private && test ! -L private
git check-ignore -q private/check && test -z "$(git ls-files private/)" || exit 1
umask 077
base=$PWD/private/"${name}Env"
mkdir "$base"
export HOME=$base TMPDIR=$base/tmp XDG_CACHE_HOME=$base/cache CUDA_CACHE_PATH=$base/cuda
export __GL_SHADER_DISK_CACHE_PATH=$base/gl PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$PWD/white
mkdir "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$__GL_SHADER_DISK_CACHE_PATH"
fit=.conda/envs/white_fit/bin/python
"$fit" -B work/scripts/bounded_run.py --private --kind model --seconds 3600 --name "$name" -- "$fit" -Bu white/diagnostics/real27.py "$stage" "private/$name" >"$base/launcher.log" 2>&1
exec "$fit" -B work/scripts/bounded_run.py --private --kind setup --seconds 900 --name "${name}Check" -- "$fit" -Bu white/diagnostics/surface27.py "private/$name" "private/${name}Check" >"$base/check.log" 2>&1
