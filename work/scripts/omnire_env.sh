# Source from project root; this never activates or modifies the P0 environment.
source /home/lawson/projects/realityview/work/scripts/project_env.sh
export PATH="$RV_PROJECT_ROOT/.conda/envs/omnire/bin:$PATH"
export CUDA_HOME="$RV_PROJECT_ROOT/.conda/envs/omnire/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_EXTENSIONS_DIR="$RV_PROJECT_ROOT/.cache/omnire_extensions"
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=4
