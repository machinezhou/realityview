#!/bin/bash
set -euo pipefail
source work/scripts/pi3ft/env.sh
"$CPU" work/scripts/bounded_run.py --name pi3ft1/logs/"${1:-capture}" --kind setup -- \
  bwrap --bind / / --dev-bind /dev /dev --proc /proc --ro-bind "$PWD/upstream/carla-0.9.15-extra/CarlaUE4/Content" "$PWD/upstream/carla-0.9.15/CarlaUE4/Content" \
  --die-with-parent -- "$SIM" -B -u "$FT/capture.py"
