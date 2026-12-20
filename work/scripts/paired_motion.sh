set -euo pipefail
source work/scripts/motion_env.sh
for name in lens tangent; do
    python work/scripts/bounded_run.py --name "paired_motion_$name" -- python -u work/scripts/paired_motion.py predict "$name"
done
