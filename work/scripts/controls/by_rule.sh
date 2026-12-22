#!/bin/bash
set -euo pipefail
name=$1; tag=$2; shift 2
[[ $name =~ ^phase4_4[a-zA-Z0-9_]*$ && $tag =~ ^[a-z0-9]+$ ]]
root=$PWD
route_task() (
 r=$1; shift
 out=$root/runs/$name/$r/rules_$tag
 mkdir "$out" "$out/tmp"
 export SPACE_RUN=night01_$r EXP=$name HOME=$out/tmp TMPDIR=$out/tmp XDG_CACHE_HOME=$out/tmp
 export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$root/work/scripts/space OPENBLAS_NUM_THREADS=1
 args=(--ro-bind / / --proc /proc --dev /dev --unshare-net --die-with-parent --tmpfs "$root" --bind "$out" "$out" --bind "$HOME" /tmp --chdir "$root")
 mount_ro() { local k; for k in "$@"; do args+=(--ro-bind "$root/$k" "$root/$k"); done; }
 mount_ro .conda/envs/g3_train work/scripts runs/phase4_1/$r/audit reports/phase4/evidence
 mount_ro runs/night_pair_$r/{final,clean} runs/$name/$r/A_{open,keep,openkeep}/data
 for d in runs/$name/$r/score_*; do mount_ro "$d"; done
 if [[ $r = turn ]]; then mount_ro runs/transfer01_turn/{camera,review/audit.json} runs/transfer01/raw
 else mount_ro runs/space01/truth_8m runs/vision01/runs/camera; fi
 log=$name/logs/rules_${tag}_$r
 py=$root/.conda/envs/g3_train/bin/python
 "$py" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" "$py" -B -u work/scripts/controls/by_rule.py "$out" "$@" >"$HOME/status" || { tail -14 "runs/$log/stdout.log"; exit 1; }
 tail -1 "runs/$log/stdout.log"
)
route_task straight "$@" & a=$!
route_task turn "$@" & b=$!
failed=0
wait "$a" || failed=1
wait "$b" || failed=1
exit "$failed"
