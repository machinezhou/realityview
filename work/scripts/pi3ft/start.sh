#!/bin/bash
# A separate session keeps the bounded executor alive even if the terminal disconnects.
set -euo pipefail
source work/scripts/pi3ft/env.sh
name=${1:?download log name}
[[ $name =~ ^download[a-z0-9_]*$ ]]
exec 8>runs/pi3ft1/sequence.lock
flock -n 8
test ! -e runs/pi3ft1/train
test ! -e runs/pi3ft1/logs/"$name"
"$CPU" -B work/scripts/bounded_run.py --kind setup --name pi3ft1/logs/"$name" -- "$CPU" -u "$FT/fetch.py"
exec "$CPU" -u "$FT/sequence.py" "$name"
