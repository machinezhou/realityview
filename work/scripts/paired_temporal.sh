set -euo pipefail
source work/scripts/paired_env.sh
export NUMBA_NUM_THREADS=5
for label in fixed scripted estimated;do
    python work/scripts/bounded_run.py --name "paired_multi_$label" -- python -u work/scripts/paired_temporal.py "$label"
done
python work/scripts/bounded_run.py --name paired_multi_eval -- python work/scripts/paired_volume_eval.py fixed scripted estimated
