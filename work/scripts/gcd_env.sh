# GCD is isolated from the frozen P0 environment.
source /home/lawson/projects/realityview/work/scripts/project_env.sh
export PATH="$RV_PROJECT_ROOT/.conda/envs/gcd/bin:$PATH"
export CUDA_HOME="$RV_PROJECT_ROOT/.conda/envs/gcd/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_EXTENSIONS_DIR="$RV_PROJECT_ROOT/.cache/gcd_extensions"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
