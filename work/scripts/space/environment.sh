#!/bin/bash
# Requires the frozen 8 m baseline and paired source exports in this SPACE_RUN.
set -euo pipefail
run=runs/${SPACE_RUN:-space01}
[[ ${run#runs/} =~ ^[A-Za-z0-9_-]+$ ]]
[[ -f "$run/review/road_checked/follow_8m.mp4" && -f "$run/study/road_checked/frozen.json" ]]
[[ ! -e "$run/study/env_cal" && ! -e "$run/review/environment_8m" ]]
run_environment_step() { bash work/scripts/space/launch.sh "$@"; }
run_environment_step env_lut pack environment.py pack
run_environment_step env_candidates reference environment.py generate
run_environment_step env_visibility reference env_visibility.py
run_environment_step env_history reference env_history.py
run_environment_step env_fusion reference env_fusion.py
run_environment_step env_change reference env_motion.py
run_environment_step env_recheck_views reference env_recheck.py
run_environment_step env_texture reference env_texture.py
run_environment_step env_columns reference env_columns.py
run_environment_step env_delivery eval env_review.py
bash work/scripts/space/body.sh
bash work/scripts/space/shift.sh
