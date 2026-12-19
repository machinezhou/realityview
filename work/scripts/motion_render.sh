# M = masks, H = masks and filtered history, U = same current mask and ungated history.
set -euo pipefail
source work/scripts/dr_env.sh
export OPENBLAS_NUM_THREADS=2 NUMBA_CACHE_DIR="$HOME/numba" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
base=runs/av2_motion_locked
cpu=.conda/envs/g3_train/bin/python
test -f "$base/projection.json"
for arm in M H U; do
    python work/scripts/bounded_run.py --name "motion_gen_$arm" -- python -u work/scripts/dr_example.py --prepared "$base/$arm" --out "$base/out_$arm"
    python work/scripts/bounded_run.py --name "motion_media_$arm" -- env PATH="$PWD/.conda/envs/g3_train/bin:$PATH" "$cpu" work/scripts/dr_media.py "$base/out_$arm" --input "$base/$arm"
done
