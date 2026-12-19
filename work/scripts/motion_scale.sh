# Compare raw temporal depth with T on the already frozen AV2 sequence.
set -euo pipefail
source work/scripts/dr_env.sh
export OPENBLAS_NUM_THREADS=2 NUMBA_CACHE_DIR="$HOME/numba" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
root=runs/av2_time4
cpu=.conda/envs/g3_train/bin/python
test -f "$root/eval.json"
test -f "$root/T/video.json"
python work/scripts/bounded_run.py --name time_raw -- "$cpu" work/scripts/av2_control.py C "$root"
python work/scripts/bounded_run.py --name time_gen_D -- python -u work/scripts/dr_example.py --prepared "$root/C" --out "$root/D"
export PATH="$PWD/.conda/envs/g3_train/bin:$PATH"
python work/scripts/bounded_run.py --name time_media_D -- python work/scripts/dr_media.py "$root/D" --input "$root/C"
