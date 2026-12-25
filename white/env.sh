export HOME=$PWD/work/tmp/v11 TMPDIR=$PWD/work/tmp/v11 XDG_CACHE_HOME=$PWD/work/tmp/v11/cache PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
export PATH=$PWD/.conda/envs/white11/bin:$PWD/.conda/envs/g3_train/bin:$PATH
# Let scripts in white/diagnostics and white/tests import the main modules.
export PYTHONPATH="$PWD/white${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$HOME"
