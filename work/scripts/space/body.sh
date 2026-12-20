#!/bin/bash
# Keep the previous 8 m view and its audit as the immutable left-hand control.
set -euo pipefail
run=runs/${SPACE_RUN:-space01}
[[ ${run#runs/} =~ ^[A-Za-z0-9_-]+$ ]]
[[ -f "$run/review/environment_8m/after.mp4" && -f "$run/review/environment_8m/audit.json" ]]
[[ ! -e "$run/review/body_8m" && ! -e "$run/study/body_change8" ]]
bash work/scripts/space/launch.sh body_projection reference env_body.py
bash work/scripts/space/launch.sh body_delivery eval env_body_review.py
bash work/scripts/space/launch.sh body_scan eval env_body_scan.py
