#!/bin/bash
# CPU and GPU jobs share the same budget. No evaluation data mounted before scoring.
set -euo pipefail
route=$1; arm=fresh; tag=${2:-}
[[ $route =~ ^(straight|turn)$ && $arm =~ ^fresh$ && $tag =~ ^[a-z0-9_]*$ ]]
name=phase4_5e
root=$PWD
run=runs/$name/$route
job=$root/work/scripts/parallax
out=$root/$run/$arm$tag
py=$root/.conda/envs/g3_train/bin/python
mkdir -p "$run"
mkdir "$out" "$out/tmp"
export HOME=$out/tmp TMPDIR=$out/tmp NUMBA_CACHE_DIR=$out/tmp/numba XDG_CACHE_HOME=$out/tmp/cache CUDA_CACHE_PATH=$out/tmp/cuda
export SPACE_RUN=parallax_$route ARM=$arm RV_PAIRED_OUT=product NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$root/work/scripts/space:$root/work/scripts/controls:$root/work/scripts/interval
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset RV_PAIRED_RAW NIGHT_COMPACT NIGHT_BRANCH
dev=(--dev /dev)
case $arm in checks|measure) dev=(--dev-bind /dev /dev);; *) export CUDA_VISIBLE_DEVICES="";; esac
args=(--ro-bind / / --proc /proc "${dev[@]}" --unshare-net --die-with-parent --tmpfs "$root"
 --bind "$HOME" /tmp --bind "$out" "$root/runs/results" --chdir "$root")
mount_ro() { args+=(--ro-bind "$root/$1" "$root/${2:-$1}"); }
for p in .conda/envs/g3_train work/scripts work/configs/resource_limits.json; do mount_ro "$p"; done
cam=runs/vision01/runs/camera
if [[ $route == turn ]]; then cam=runs/transfer01_turn/camera; fi
for f in streams.json rig.npz lenses; do mount_ro "$cam/$f" "runs/camera/$f"; done
orig=runs/follow8_approved_$route
mount_ro "$orig/study/native5" runs/input/native
for p in source.json distance study/shift_guard8; do mount_ro "$orig/$p" "runs/input/original/$p"; done
script=$arm
for f in result.json frames scene; do mount_ro "$orig/$f" "runs/input/original/$f"; done
for f in measure range project_range history both; do mount_ro "$run/$f" "runs/input/$f"; done
log=$name/logs/${arm}${tag}_$route
"$py" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" "$py" -B -u "$job/$script.py" "$out" >"$HOME/status" || { tail -35 "runs/$log/stdout.log"; exit 1; }
tail -2 "runs/$log/stdout.log"
