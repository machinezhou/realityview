#!/bin/bash
set -e
source white/env.sh
python3 -B work/scripts/bounded_run.py --name "$1" -- .conda/envs/white_fit/bin/python -B white/ray_trial.py "runs/$1"
python3 -B work/scripts/bounded_run.py --name "$2" -- .conda/envs/white_fit/bin/python -B white/ray_review.py "runs/$2" "runs/$1"
