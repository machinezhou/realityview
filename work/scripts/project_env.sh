# Source from bash before project tools; keeps generated state inside the project.
export RV_PROJECT_ROOT=/home/lawson/projects/realityview
export XDG_CACHE_HOME="$RV_PROJECT_ROOT/.cache"
export XDG_CONFIG_HOME="$RV_PROJECT_ROOT/.cache/config"
export XDG_DATA_HOME="$RV_PROJECT_ROOT/.cache/share"
export XDG_STATE_HOME="$RV_PROJECT_ROOT/.cache/state"
export TMPDIR="$RV_PROJECT_ROOT/work/tmp"
export PIP_CACHE_DIR="$RV_PROJECT_ROOT/.cache/pip"
export UV_CACHE_DIR="$RV_PROJECT_ROOT/.cache/uv"
export HF_HOME="$RV_PROJECT_ROOT/.cache/huggingface"
export TORCH_HOME="$RV_PROJECT_ROOT/.cache/torch"
export TORCH_EXTENSIONS_DIR="$RV_PROJECT_ROOT/.cache/torch_extensions"
export NUMBA_CACHE_DIR="$RV_PROJECT_ROOT/.cache/numba"
export MPLCONFIGDIR="$RV_PROJECT_ROOT/.cache/matplotlib"
export CONDA_PKGS_DIRS="$RV_PROJECT_ROOT/.cache/conda/pkgs"
export CONDA_ENVS_PATH="$RV_PROJECT_ROOT/.conda/envs"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export MAX_JOBS=4
export PATH="$RV_PROJECT_ROOT/.conda/envs/realityview/bin:$PATH"
export CONDARC="$RV_PROJECT_ROOT/work/configs/condarc.yaml"
export CONDA_REGISTER_ENVS=false

# CUDA compiler/runtime wheels share this project-local toolkit root.
export CUDA_HOME="$RV_PROJECT_ROOT/.conda/envs/realityview/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
