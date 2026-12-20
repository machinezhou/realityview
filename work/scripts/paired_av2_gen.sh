set -euo pipefail
source work/scripts/dr_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2
root=runs/paired_av2
cpu=.conda/envs/g3_train/bin/python
test -s "$root/trace.json"
for label in moving guard guess; do
    python work/scripts/bounded_run.py --name "paired_av2_gen_$label" -- python -u work/scripts/dr_example.py --prepared "$root/$label" --out "$root/gen_$label"
    python work/scripts/bounded_run.py --name "paired_av2_media_$label" -- env PATH="$PWD/.conda/envs/g3_train/bin:$PATH" "$cpu" work/scripts/dr_media.py "$root/gen_$label" --input "$root/$label"
done
