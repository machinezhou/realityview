#!/bin/bash
# Resume on full receipts only. Pilot clips are already formal members of the training set.
set -euo pipefail
source white/env.sh
export __GL_SHADER_DISK_CACHE=0
prefix=$1
shift
folders=("$@")
for attempt in 1 2 3; do
    missing=$(python3 -B -c 'from pathlib import Path
from expand.catalog import load_batch
import sys
print(40-sum(1 for p in sys.argv[1:] for c in load_batch(Path(p))))' "${folders[@]}")
    if [ "$missing" = 0 ]; then break; fi
    tag="${prefix}Fix$attempt"
    bash white/expand/batch.sh "$tag" pilot "${folders[@]}"
    folders+=("runs/s27match$tag")
done
pilot="s27pilot$prefix"
python3 -B work/scripts/bounded_run.py --kind setup --seconds 600 --name "$pilot" -- python3 -Bu -m expand.catalog "runs/$pilot" pilot "${folders[@]}"
test -s runs/s27seek01/windows.json
python3 -B work/scripts/bounded_run.py --kind setup --seconds 43200 --name "s27queue$prefix" -- python3 -Bu -m expand.queue27 "runs/s27queue$prefix" 0 5 "${folders[@]}"
