# Source from the repository root before executing GMOS-S jobs.
source work/scripts/dr_env.sh
export HOME="$PWD/.cache/motion"
export XDG_CACHE_HOME="$HOME/cache" CUDA_CACHE_PATH="$HOME/cuda" TORCH_HOME="$HOME/torch"
export TRITON_CACHE_DIR="$HOME/triton" TORCHINDUCTOR_CACHE_DIR="$HOME/inductor"
export MPLCONFIGDIR="$HOME/mpl" HF_HOME="$HOME/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PATH="$PWD/.conda/envs/gmos/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
mkdir -p "$HOME/cache/torch/kernels" "$CUDA_CACHE_PATH"
