# Source from the project root for the independent public sample.
export RV_PROJECT_ROOT="$PWD"
export HOME="$PWD/.cache/avhome" TMPDIR="$PWD/work/tmp" XDG_CACHE_HOME="$PWD/.cache/avhome/cache"
export CONDA_PKGS_DIRS="$PWD/.cache/conda/pkgs" CONDA_ENVS_PATH="$PWD/.conda/envs" CONDARC="$PWD/work/configs/condarc.yaml" CONDA_REGISTER_ENVS=false
export PATH="$PWD/.conda/envs/anyview/bin:$PATH"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
export OMP_NUM_THREADS=4 CUDA_CACHE_PATH="$HOME/cuda" TORCH_HOME="$HOME/torch"
unset PYTHONPATH CUDA_HOME
