#!/bin/bash
# Reuse the complete host-body control. Run at repo root in a fresh namespace.
set -euo pipefail
run=runs/${SPACE_RUN:-space01}
[[ ${run#runs/} =~ ^[A-Za-z0-9_-]+$ ]]
[[ -f "$run/review/body_8m/after.mp4" && -f "$run/review/body_8m/scan.json" ]]
[[ ! -e "$run/review/shift_8m" && ! -e "$run/study/shift_change8" ]]
bash work/scripts/space/launch.sh shift_evidence reference env_shift.py
bash work/scripts/space/launch.sh shift_project reference env_shift_project.py
bash work/scripts/space/launch.sh shift_delivery eval env_shift_review.py
