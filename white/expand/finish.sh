#!/bin/bash
# Use the final receipt, never a partial batch list. Do not retry a model stop.
set -euo pipefail
source white/env.sh
export __GL_SHADER_DISK_CACHE=0
queue=$1
seal=$2
train=$3
for d in "$seal" "$train"; do test ! -e "runs/$d"; done
test -s "runs/$queue/completed.json"
python3 -B - "$queue" "$seal" <<'PY'
import sys
from pathlib import Path
from collect24 import read
import subprocess
root=Path('runs')/sys.argv[1]
assert read(root/'execution.json')['exit_code']==0
folders=read(root/'completed.json')
subprocess.run([sys.executable,'-B','work/scripts/bounded_run.py','--kind','setup','--name',sys.argv[2],
                '--seconds','1800','--',sys.executable,'-Bu','-m','expand.catalog','runs/'+sys.argv[2],
                'full',*folders],check=True)
PY
python3 -B work/scripts/bounded_run.py --kind model --name "$train" -- .conda/envs/white_fit/bin/python -Bu -m expand.train "runs/$train" "runs/$seal"
