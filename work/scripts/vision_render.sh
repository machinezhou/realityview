#!/bin/bash
set -euo pipefail
# Camera-only jobs. The historical rollout remains sealed until the export stage.
job() { bash work/scripts/vision_job.sh "$@"; }
test -s runs/vision01/runs/visual/pi2x3/info.json
test -s runs/vision01/runs/paired_masks_tangent/mask_manifest.json
job vo_projection cpu python work/scripts/paired_project.py visual2 mid
job vo_volume cpu python work/scripts/paired_volume.py tangent
job vo_temporal cpu python work/scripts/paired_temporal.py estimated
job vo_generation gpu python -u work/scripts/dr_example.py --prepared runs/visual/mid_estimated_guard --out runs/visual/gen_mid_estimated_guard --seed 0
job vo_media cpu python work/scripts/dr_media.py runs/visual/gen_mid_estimated_guard --input runs/visual/mid_estimated_guard
