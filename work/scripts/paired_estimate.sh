set -euo pipefail
source work/scripts/dr_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2
for n in 1 2; do
    python work/scripts/bounded_run.py --name "paired_pi${n}x3" -- python -u work/scripts/paired_depth.py "$n" 3
done
