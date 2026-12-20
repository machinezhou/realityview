# Project-local CPU tools for the public synthetic control.
source work/scripts/dr_env.sh
export PATH="$PWD/.conda/envs/g3_train/bin:$PATH"
export OPENBLAS_NUM_THREADS=2 NUMBA_CACHE_DIR="$HOME/numba" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
