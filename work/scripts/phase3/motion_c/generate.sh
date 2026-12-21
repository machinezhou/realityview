#!/bin/bash
# Start in a new output tree after preflight.py. Never reuse previous output directories.
set -euo pipefail
root=$PWD
src=$root/work/scripts/phase3/motion_c
base=$root/runs/phase3_C
test -s "$base/baseline.json"
mkdir "$root/runs/phase3_C1" "$root/runs/phase3_C2" "$base/tmp"
(
export HOME=$base/tmp TMPDIR=$base/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export XDG_CACHE_HOME=$HOME/cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
export PATH="$root/.conda/envs/g3_train/bin:$PATH" PYTHONPATH="$root/work/scripts"
unset PYTHONOPTIMIZE
args=(--ro-bind / / --dev /dev --proc /proc --unshare-net --die-with-parent --tmpfs "$root"
      --bind "$base" "$base" --bind "$HOME" /tmp --chdir "$root")
for p in .conda/envs/g3_train work/scripts upstream/driverender_161 reports/phase3/{native,depth_b}.json \
    runs/phase3_{8m,B}/{straight,turn}/{input,check/sha256.txt}; do
    args+=(--ro-bind "$root/$p" "$root/$p")
done
for p in runs/phase3_C{1,2}; do args+=(--bind "$root/$p" "$root/$p"); done
py=$root/.conda/envs/g3_train/bin/python
"$py" -B work/scripts/bounded_run.py --name phase3_C/logs/prepare -- bwrap "${args[@]}" -- \
    "$py" -B "$src/prepare.py" >"$HOME/status" || { tail -25 "$base/logs/prepare/stdout.log"; exit 1; }
tail -4 "$base/logs/prepare/stdout.log"
)
for route in straight turn; do
    for tag in C1 C2; do
        PHASE3_RUN=phase3_$tag bash work/scripts/phase3/run.sh generate "$route"
    done
done
source work/scripts/paired_env.sh
PYTHONPATH=$root/work/scripts "$root/.conda/envs/g3_train/bin/python" -B "$src/seal.py"
