set -euo pipefail
source work/scripts/paired_env.sh
export NUMBA_NUM_THREADS=5
test -s runs/paired_masks_lens/mask_manifest.json
test -s runs/paired_masks_tangent/mask_manifest.json
python work/scripts/bounded_run.py --name paired_mask_eval -- python work/scripts/paired_mask_eval.py
for mode in tangent lens known_lens; do
    python work/scripts/bounded_run.py --name "paired_hull_$mode" -- python -u work/scripts/paired_volume.py "$mode"
done
python work/scripts/bounded_run.py --name paired_hull_eval -- python work/scripts/paired_volume_eval.py tangent lens known_lens
bash work/scripts/paired_generate.sh mid_moving mid_guard mid_guess mid_known_guess
python work/scripts/bounded_run.py --name paired_hull_playback -- python work/scripts/paired_video.py occlusion controlled gen_mid_moving gen_mid_guard gen_mid_guess gen_mid_known_guess
