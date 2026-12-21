#!/bin/bash
# From the project root. Each leaf runs once in fresh output and log directories.
set -euo pipefail
root=$PWD
run=${PHASE3_RUN:-phase3_8m}
stage=$1
route=$2
[[ $run =~ ^phase3_[a-zA-Z0-9_]+$ && $route =~ ^(straight|turn)$ && $stage =~ ^(prepare|tangents|predict|motion|check|generate|review)$ ]]
base=$root/runs/$run
here=$base/$route
source work/scripts/paired_env.sh
unset PYTHONPATH PYTHONOPTIMIZE
export SPACE_RUN=night_pair_$route RV_PAIRED_OUT=product
pair=$root/runs/$SPACE_RUN
camera=$root/runs/vision01/runs/camera
if [[ $route == turn ]]; then camera=$root/runs/transfer01_turn/camera; fi
cpu=$root/.conda/envs/g3_train/bin/python
gpu=$root/.conda/envs/driverender/bin/python
export HOME=$base/tmp/${stage}_$route TMPDIR=$base/tmp/${stage}_$route
export XDG_CACHE_HOME=$HOME/cache NUMBA_CACHE_DIR=$HOME/numba CUDA_CACHE_PATH=$HOME/cuda
export HF_HOME=$HOME/hf TORCH_HOME=$HOME/torch TRITON_CACHE_DIR=$HOME/triton TORCHINDUCTOR_CACHE_DIR=$HOME/inductor
export PYTHONPATH=$root/work/scripts/space:$root/work/scripts
src=$root/work/scripts/phase3
log=$run/logs/${stage}_$route
test ! -e "$root/runs/$log"
mkdir -p "$base/tmp"
mkdir -p "$HOME"
[[ -z $(find "$HOME" -mindepth 1 ! -type d -print -quit) ]]
mkdir -p "$HOME/cache/torch/kernels"
args=(--ro-bind / / --dev-bind /dev /dev --proc /proc --die-with-parent --tmpfs "$root"
      --bind "$HOME" "$HOME" --bind "$HOME" /tmp --chdir "$root")
readonly_path() { args+=(--ro-bind "$root/$1" "$root/$1"); }
readonly_path .conda
readonly_path work/scripts
case $stage in
  prepare)
    mkdir "$here"
    args+=(--bind "$here" "$here")
    for d in streams.json rig.npz lenses; do
        args+=(--ro-bind "$camera/$d" "$root/runs/camera/$d")
    done
    for d in distance lateral scene/frozen.json clean/frozen.json study/{env_cal,roadview,road_checked,native5,env_texture8,env_columns8,body_added8,shift_added8,recovery_result8,shift_guard8}; do
        args+=(--ro-bind "$pair/$d" "$pair/$d")
    done
    args+=(--ro-bind "$pair/motion" "$pair/motion")
    cmd=("$cpu" -B "$src/prepare.py" "$here");;
  tangents)
    [[ $route == turn ]]
    mkdir "$here/tangents"
    for d in streams.json rig.npz lenses; do
        args+=(--ro-bind "$camera/$d" "$root/runs/camera/$d")
    done
    args+=(--bind "$here/tangents" "$here/tangents")
    cmd=("$cpu" -B "$src/tangents.py" "$here/tangents");;
  predict)
    [[ $route == turn ]]
    test -s "$here/tangents/inputs.json"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 MPLCONFIGDIR=$HOME/mpl
    export PATH="$root/.conda/envs/gmos/bin:$PATH"
    export PYTHONPATH="$root/work/scripts"
    mkdir "$here/segmentation"
    readonly_path upstream/gmos
    readonly_path data/models/gmos
    readonly_path "runs/$run/turn/tangents"
    args+=(--bind "$here/segmentation" "$here/segmentation")
    cmd=("$root/.conda/envs/gmos/bin/python" -B -u "$src/predict.py" "$here/tangents");;
  motion)
    for d in streams.json rig.npz lenses; do
        args+=(--ro-bind "$camera/$d" "$root/runs/camera/$d")
    done
    readonly_path "runs/$run/$route"
    if [[ $route == straight ]]; then readonly_path runs/vision01/runs/cache; fi
    mkdir "$here/input" "$here/selection"
    args+=(--bind "$here/input" "$here/input" --bind "$here/selection" "$here/selection")
    cmd=("$cpu" -B "$src/motion.py" "$here");;
  check)
    readonly_path "runs/$run/$route"
    readonly_path upstream/driverender_161
    mkdir "$here/check"
    args+=(--bind "$here/check" "$here/check")
    cmd=("$cpu" -B "$src/check.py" "$here");;
  generate)
    test -s "$here/check/pass.json"
    sha256sum --quiet -c "$here/check/sha256.txt"
    readonly_path "runs/$run/$route/input"
    for d in upstream/driverender_161 upstream/AnyView-DVS/checkpoints/tokenizer.pth data/models/driverender; do
        readonly_path "$d"
    done
    mkdir "$here/native" "$HOME/inference"
    cache=$root/.cache/drhome/inference
    args+=(--bind "$here/native" "$here/native" --bind "$HOME/inference" "$cache"
           --ro-bind "$cache/prompt" "$cache/prompt")
    unset PYTHONPATH
    cmd=("$gpu" -B "$root/work/scripts/dr_example.py" --prepared "$here/input" --out "$here/native/model" --seed 0);;
  review)
    for branch in straight turn; do
        test -s "$base/$branch/native/model/${branch}_input/generated.mp4"
    done
    readonly_path "runs/$run/$route"
    mkdir -p "$here/review"
    [[ -z $(find "$here/review" -mindepth 1 -print -quit) ]]
    args+=(--bind "$here/review" "$here/review")
    if [[ $route == turn ]]; then
        readonly_path runs/transfer01/raw/rgb
    else
        readonly_path runs/space01/truth_8m
    fi
    cmd=("$cpu" -B "$src/review.py" "$here");;
esac
"$cpu" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" -- "${cmd[@]}" >"$HOME/status" || {
    tail -40 "$root/runs/$log/stdout.log"; exit 1; }
tail -3 "$root/runs/$log/stdout.log"
