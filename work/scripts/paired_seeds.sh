set -euo pipefail
source work/scripts/dr_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2
root=runs/paired_study
cpu=.conda/envs/g3_train/bin/python
for seed in "$@"; do
    case "$seed" in 1|2|3) ;; *) exit 2;; esac
    mkdir "$root/seed$seed"
    for label in mid_moving mid_estimated_guard mid_estimated_guess;do
        test -s "$root/gen_$label/video.json"
        dst="$root/seed$seed/gen_$label"
        python work/scripts/bounded_run.py --name "paired_sample${seed}_$label" -- python -u work/scripts/dr_example.py --seed "$seed" --prepared "$root/$label" --out "$dst"
        python work/scripts/bounded_run.py --name "paired_view${seed}_$label" -- env PATH="$PWD/.conda/envs/g3_train/bin:$PATH" "$cpu" work/scripts/dr_media.py "$dst" --input "$root/$label"
    done
done
