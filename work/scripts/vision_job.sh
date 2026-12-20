#!/bin/bash
set -euo pipefail
source work/scripts/paired_env.sh
name=$1; shift
python work/scripts/bounded_run.py --name "$name" -- bash work/scripts/vision_isolate.sh "$@" || { tail -16 "runs/$name/stdout.log"; exit 1; }
tail -5 "runs/$name/stdout.log"
