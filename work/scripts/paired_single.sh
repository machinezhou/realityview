set -euo pipefail
source work/scripts/dr_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 NUMBA_CACHE_DIR="$HOME/numba"
python work/scripts/bounded_run.py --name paired_pi2x1 -- python work/scripts/paired_depth.py 2 1
source work/scripts/paired_env.sh
python work/scripts/bounded_run.py --name paired_mid_single2 -- python work/scripts/paired_project.py single2 mid
python work/scripts/bounded_run.py --name paired_audit_single -- python work/scripts/paired_assess.py mid_single2
bash work/scripts/paired_generate.sh mid_single2
python work/scripts/bounded_run.py --name paired_single_video -- python work/scripts/paired_video.py gen_mid_single2 depth_time
