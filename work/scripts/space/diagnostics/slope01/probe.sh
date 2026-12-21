#!/bin/bash
set -euo pipefail
root=$PWD
export SPACE_RUN=slope01
base=$root/runs/$SPACE_RUN
camera=$root/runs/transfer01_turn/camera
export RV_PAIRED_OUT=product PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=6 OMP_NUM_THREADS=4
export PYTHONPATH="$root/work/scripts/space"
cpu=$root/.conda/envs/g3_train/bin/python
gpu=$root/.conda/envs/driverender/bin/python
for mode in vision pose_control; do
 export HOME="$base/tmp/$mode" TMPDIR="$base/tmp/$mode"
 mkdir -p "$HOME/cache/torch/kernels"
 export XDG_CACHE_HOME="$HOME/cache" NUMBA_CACHE_DIR="$HOME/numba" CUDA_CACHE_PATH="$HOME/cuda"
 export HF_HOME="$HOME/hf" TORCH_HOME="$HOME/torch" TRITON_CACHE_DIR="$HOME/triton" TORCHINDUCTOR_CACHE_DIR="$HOME/inductor"
 mkdir "$base/$mode"
 args=(--ro-bind / / --proc /proc --dev-bind /dev /dev --die-with-parent --tmpfs "$root"
  --bind "$HOME" /tmp --bind "$HOME" "$HOME" --ro-bind "$root/.conda" "$root/.conda"
  --ro-bind "$root/work/scripts" "$root/work/scripts"
  --ro-bind "$camera/streams.json" "$root/runs/camera/streams.json"
  --ro-bind "$camera/rig.npz" "$root/runs/camera/rig.npz"
  --ro-bind "$camera/lenses" "$root/runs/camera/lenses" --chdir "$root"
  --ro-bind "$base/probe.py" "$base/probe.py" --bind "$base/$mode" "$base/$mode")
 for d in upstream/pi3x_control upstream/driverender_161 data/models/pi3x; do args+=(--ro-bind "$root/$d" "$root/$d"); done
 if [[ $mode = vision ]]; then args+=(--ro-bind "$root/runs/night01_turn/motion/poses.npz" "$base/visual.npz")
 else args+=(--ro-bind "$root/runs/transfer01_turn/study/native5/pose.npy" "$base/sim.npy"); fi
 log="$SPACE_RUN/logs/$mode"
 "$cpu" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" "$gpu" -B "$base/probe.py" "$mode" >"$HOME/status" || { tail -25 "runs/$log/stdout.log"; exit 1; }
 tail -2 "runs/$log/stdout.log"
done
