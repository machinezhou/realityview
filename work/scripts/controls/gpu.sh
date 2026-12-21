#!/bin/bash
set -euo pipefail
arm=$1; route=$2; name=${3:-phase4_4}
[[ $name =~ ^phase4_4[a-zA-Z0-9_]*$ && $arm =~ ^(repeat|upper|long|sensor|longsensor)$ && $route =~ ^(straight|turn)$ ]]
root=$PWD
base=$root/runs/$name/$route
camera=runs/vision01/runs/camera; prior=space01
if [[ $route = turn ]]; then camera=runs/transfer01_turn/camera; prior=transfer01_turn; fi
export RV_PAIRED_OUT=product PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export SPACE_RUN=probe_$route ARM=$arm
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONPATH=$root/work/scripts/space
out=$base/gpu_$arm
mkdir -p "$base"; mkdir "$out" "$out/tmp"
export HOME=$out/tmp TMPDIR=$out/tmp
mkdir -p "$HOME/cache/torch/kernels"
export XDG_CACHE_HOME="$HOME/cache" NUMBA_CACHE_DIR="$HOME/numba" CUDA_CACHE_PATH="$HOME/cuda"
export HF_HOME="$HOME/hf" TORCH_HOME="$HOME/torch" TRITON_CACHE_DIR="$HOME/triton" TORCHINDUCTOR_CACHE_DIR="$HOME/inductor"
cpu=$root/.conda/envs/g3_train/bin/python
gpu=$root/.conda/envs/driverender/bin/python
args=(--ro-bind / / --proc /proc --dev-bind /dev /dev --unshare-net --die-with-parent --tmpfs "$root"
  --bind "$HOME" /tmp --bind "$HOME" "$HOME" --chdir "$root")
mount_ro() { args+=(--ro-bind "$root/$1" "$root/${2:-$1}"); }
for src in .conda/envs/driverender .conda/envs/g3_train work/scripts upstream/pi3x_control upstream/driverender_161 data/models/pi3x work/configs/resource_limits.json; do mount_ro "$src"; done
for file in streams.json rig.npz lenses; do mount_ro "$camera/$file" "runs/camera/$file"; done
mount_ro runs/night01_$route/motion runs/$SPACE_RUN/motion
mount_ro runs/night01_$route/joint runs/$SPACE_RUN/joint
if [[ $arm = *sensor ]]; then mount_ro runs/$prior/study/native5/pose.npy runs/$SPACE_RUN/known.npy; fi
if [[ $arm = upper ]]; then mount_ro runs/$name/$route/gpu_repeat/000.npz runs/$SPACE_RUN/initial.npz; fi
args+=(--bind "$out" "$root/runs/$SPACE_RUN/new")
log="$name/logs/gpu_${arm}_$route"
"$cpu" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" "$gpu" -B -u work/scripts/controls/window.py >"$HOME/status" || { tail -26 "runs/$log/stdout.log"; exit 1; }
tail -2 "runs/$log/stdout.log"
