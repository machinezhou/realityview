source /home/lawson/projects/realityview/work/scripts/project_env.sh
export PATH="$RV_PROJECT_ROOT/.conda/envs/g3_train/bin:$PATH"
export CUDA_HOME="$RV_PROJECT_ROOT/.conda/envs/g3_train/lib/python3.12/site-packages/nvidia/cu13"
export TORCH_EXTENSIONS_DIR="$RV_PROJECT_ROOT/.cache/g3_extensions"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
