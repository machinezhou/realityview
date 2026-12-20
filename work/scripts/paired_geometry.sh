set -euo pipefail
source work/scripts/paired_env.sh
test -s runs/paired_study/pi2x3/info.json
for test in mid_native low_native mid_limit1 mid_limit2 mid_visual1 mid_visual2 low_visual2; do
    python work/scripts/bounded_run.py --name "paired_$test" -- python -u work/scripts/paired_project.py "${test#*_}" "${test%_*}"
done
