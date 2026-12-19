# One successful time window length only. Same projection and repair settings.
set -euo pipefail
source work/scripts/dr_env.sh
export OPENBLAS_NUM_THREADS=2 NUMBA_CACHE_DIR="$HOME/numba" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
root="$1"
cpu=.conda/envs/g3_train/bin/python
test -e "$root/depth.json"
if test -f "$root/E/stats.json"; then
    python work/scripts/bounded_run.py --name time_history -- "$cpu" work/scripts/motion_multitime.py history "$root"
else
    python work/scripts/bounded_run.py --name time_projection -- "$cpu" work/scripts/motion_multitime.py project "$root"
fi
for arm in T R; do
    src="$root/E"
    if [[ $arm == R ]]; then src="$root/history/H"; fi
    python work/scripts/bounded_run.py --name "time_gen_$arm" -- python -u work/scripts/dr_example.py --prepared "$src" --out "$root/$arm"
    python work/scripts/bounded_run.py --name "time_media_$arm" -- env PATH="$PWD/.conda/envs/g3_train/bin:$PATH" "$cpu" work/scripts/dr_media.py "$root/$arm" --input "$src"
done
python work/scripts/bounded_run.py --name time_eval -- "$cpu" work/scripts/motion_multitime.py evaluate "$root"
export PATH="$PWD/.conda/envs/g3_train/bin:$PATH"
python work/scripts/bounded_run.py --name time_comparison -- python work/scripts/motion_time_media.py "$root"
