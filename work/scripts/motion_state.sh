set -euo pipefail
source work/scripts/dr_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
test ! -e runs/av2_state_pair
mkdir runs/av2_state_pair
python work/scripts/bounded_run.py --name state_pair_normal -- python -u work/scripts/motion_state.py runs/av2_state_pair/normal
python work/scripts/bounded_run.py --name state_pair_reset -- python -u work/scripts/motion_state.py runs/av2_state_pair/reset --reset
export PATH="$RV_ROOT/.conda/envs/g3_train/bin:$PATH"
python work/scripts/bounded_run.py --name state_pair_audit -- python work/scripts/motion_state_eval.py
