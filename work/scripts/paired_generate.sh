# Every generator arm gets an independent fresh history. The same cached text is shared.
set -euo pipefail
source work/scripts/dr_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2
root=runs/paired_study
cpu=.conda/envs/g3_train/bin/python
for label in "$@"; do
    test -s "$root/$label/log.json"
    python work/scripts/bounded_run.py --name "paired_gen_$label" -- python -u work/scripts/dr_example.py --prepared "$root/$label" --out "$root/gen_$label"
    python work/scripts/bounded_run.py --name "paired_media_$label" -- env PATH="$PWD/.conda/envs/g3_train/bin:$PATH" "$cpu" work/scripts/dr_media.py "$root/gen_$label" --input "$root/$label"
done
