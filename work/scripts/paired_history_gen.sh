set -euo pipefail
source work/scripts/paired_env.sh
bash work/scripts/paired_generate.sh mid_allpast mid_static mid_withhold
python work/scripts/bounded_run.py --name paired_history_reviews -- python work/scripts/paired_video.py gen_mid_allpast gen_mid_static gen_mid_withhold history
