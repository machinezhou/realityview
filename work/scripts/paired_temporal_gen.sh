set -euo pipefail
source work/scripts/paired_env.sh
bash work/scripts/paired_generate.sh mid_estimated_guard mid_estimated_guess
python work/scripts/bounded_run.py --name paired_temporal_playback -- python work/scripts/paired_video.py gen_mid_estimated_guard gen_mid_estimated_guess temporal
# Replace missing wall-clock receipt for the interrupted launcher without overwriting any outputs.
source work/scripts/dr_env.sh
python work/scripts/bounded_run.py --name paired_repeat_guess -- python -u work/scripts/dr_example.py --prepared runs/paired_study/mid_guess --out runs/paired_repeat
cmp runs/paired_repeat/paired_study_mid_guess/generated.mp4 runs/paired_study/gen_mid_guess/paired_study_mid_guess/generated.mp4
