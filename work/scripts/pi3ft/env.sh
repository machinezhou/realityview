# Source from the project root. Use separate venv overlays and immutable installed packages.
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export HOME=$PWD/runs/pi3ft1/home TMPDIR=$PWD/runs/pi3ft1/tmp
export XDG_CACHE_HOME=$HOME/cache XDG_CONFIG_HOME=$HOME/config XDG_STATE_HOME=$HOME/state XDG_DATA_HOME=$HOME/share
export NUMBA_CACHE_DIR=$HOME/numba HF_HOME=$HOME/hf CUDA_CACHE_PATH=$HOME/cuda
export TRITON_CACHE_DIR=$HOME/triton TORCH_HOME=$HOME/torch TORCHINDUCTOR_CACHE_DIR=$HOME/inductor
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export FT=$PWD/work/scripts/pi3ft
export CPU=$PWD/.conda/envs/pi3ft_g3_train/bin/python
export GPU=$PWD/.conda/envs/pi3ft_driverender/bin/python
export SIM=$PWD/.conda/envs/pi3ft_g3_carla/bin/python
export PATH=${CPU%/*}:$PWD/.conda/envs/g3_train/bin:$PATH
unset PYTHONPATH
