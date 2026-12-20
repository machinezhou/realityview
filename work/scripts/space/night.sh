#!/bin/bash
# From the project root. Intermediates are read-only once their producer exits.
set -euo pipefail
route=$1
task=$2
root=$PWD
export SPACE_RUN="${NIGHT_RUN:-night01}_$route"
[[ $SPACE_RUN =~ ^[a-zA-Z][a-zA-Z0-9_]*$ && $task =~ ^[a-z_]+$ ]]
base=$root/runs/$SPACE_RUN
case $route in
  straight) original=$root/runs/space01; camera=$root/runs/vision01/runs/camera; depth=$original/depth;;
  turn) original=$root/runs/transfer01_turn; camera=$original/camera; depth=$base/depth;;
  *) exit 2;;
esac
export RV_PAIRED_OUT=product PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=6 OMP_NUM_THREADS=4
unset PYTHONPATH NIGHT_COMPACT
export HOME="$base/tmp/$task" TMPDIR="$base/tmp/$task"
mkdir -p "$HOME/cache/torch/kernels"
export XDG_CACHE_HOME="$HOME/cache" NUMBA_CACHE_DIR="$HOME/numba" CUDA_CACHE_PATH="$HOME/cuda"
export HF_HOME="$HOME/hf" TORCH_HOME="$HOME/torch" TRITON_CACHE_DIR="$HOME/triton" TORCHINDUCTOR_CACHE_DIR="$HOME/inductor"
cpu=$root/.conda/envs/g3_train/bin/python
gpu=$root/.conda/envs/driverender/bin/python
py=$cpu; script=night_$task
args=(--ro-bind / / --proc /proc --dev-bind /dev /dev --die-with-parent --tmpfs "$root"
  --bind "$HOME" /tmp --bind "$HOME" "$HOME" --ro-bind "$root/.conda" "$root/.conda"
  --ro-bind "$root/work/scripts" "$root/work/scripts"
  --ro-bind "$camera/streams.json" "$root/runs/camera/streams.json"
  --ro-bind "$camera/rig.npz" "$root/runs/camera/rig.npz"
  --ro-bind "$camera/lenses" "$root/runs/camera/lenses" --chdir "$root")
read_stage() { args+=(--ro-bind "$base/$1" "$base/$1"); }
case $task in
  depth|joint|wide)
    py=$gpu
    for d in upstream/pi3x_control upstream/driverender_161 data/models/pi3x; do args+=(--ro-bind "$root/$d" "$root/$d"); done
    if [[ $task = depth ]]; then [[ $route = turn ]]; script=estimate; else read_stage motion; fi;;
  motion) ;;
  refine|legacy|scene)
    args+=(--ro-bind "$depth" "$base/depth")
    read_stage motion; read_stage joint; read_stage wide
    if [[ $task != refine ]]; then read_stage refine; fi
    if [[ $task = legacy ]]; then
        if [[ -n ${NIGHT_BRANCH:-} ]]; then script=night_branch; fi
        mkdir "$base/distance" "$base/study"
        args+=(--bind "$base/distance" "$base/distance" --bind "$base/study" "$base/study")
    elif [[ $task = scene ]]; then
        read_stage study; read_stage distance
    fi;;
  front|extent|lateral)
    script=night_front
    read_stage distance; read_stage study; read_stage clean
    if [[ $task = lateral ]]; then read_stage front; read_stage extent; export NIGHT_COMPACT=2; fi
    if [[ $task = extent ]]; then read_stage front; export NIGHT_COMPACT=1; fi;;
  final|clean)
    script=night_policy
    read_stage distance; read_stage study; read_stage scene
    if [[ $task = clean ]]; then read_stage final; script=night_clean; fi;;

  oracle|control|checked|front_reference|extent_reference|lateral_reference)
    script=night_scene
    if [[ $task = lateral_reference ]]; then read_stage checked; read_stage front_reference; read_stage extent_reference; export NIGHT_COMPACT=2; script=night_front; fi
    if [[ $task = extent_reference ]]; then read_stage checked; read_stage front_reference; export NIGHT_COMPACT=1; script=night_front; fi
    if [[ $task = front_reference ]]; then read_stage checked; script=night_front; fi
    if [[ $task = checked ]]; then read_stage oracle; read_stage control; script=night_clean; fi
    if [[ $task = control ]]; then read_stage oracle; script=night_policy; fi
    args+=(--ro-bind "$original/distance" "$base/distance" --ro-bind "$original/study/native5/pose.npy" "$base/study/native5/pose.npy")
    for d in env_cal roadview road_checked env_texture8 env_columns8 body_added8 shift_added8 recovery_result8 shift_guard8; do
        args+=(--ro-bind "$original/study/$d" "$base/study/$d")
    done;;
  score|measure) unset RV_PAIRED_OUT;;
  *) exit 2;;
esac
mkdir "$base/$task"
args+=(--bind "$base/$task" "$base/$task")
cmd=("$py" -B "work/scripts/space/$script.py")
if [[ $task != score && $task != measure ]]; then cmd=(bwrap "${args[@]}" "${cmd[@]}"); fi
log="$SPACE_RUN/logs/$task"
"$cpu" -B work/scripts/bounded_run.py --name "$log" -- "${cmd[@]}" >"$HOME/status" || { tail -32 "runs/$log/stdout.log"; exit 1; }
tail -4 "runs/$log/stdout.log"
