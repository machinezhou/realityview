# Source from the repository root. Keep model and kernel caches local.
export RV_ROOT="$PWD" HOME="$PWD/.cache/drhome" TMPDIR="$PWD/work/tmp"
export XDG_CACHE_HOME="$HOME/cache" HF_HOME="$HOME/hf" CUDA_CACHE_PATH="$HOME/cuda"
export TRITON_CACHE_DIR="$HOME/triton" TORCH_HOME="$HOME/torch" TORCHINDUCTOR_CACHE_DIR="$HOME/inductor"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
export PATH="$PWD/.conda/envs/driverender/bin:$PATH"
export OMP_NUM_THREADS=4
unset PYTHONPATH
