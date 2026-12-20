#!/bin/bash
# Run at repository root. Build a fresh namespace per process.
set -euo pipefail
root=$PWD
base=runs/${SPACE_RUN:-space01}
name=$1; mode=$2; shift 2
[[ ${base#runs/} =~ ^[A-Za-z0-9_-]+$ && $name =~ ^[A-Za-z0-9_-]+$ ]]
[[ $1 =~ ^[a-z_]+[.]py$ ]]
script="work/scripts/space/$1"
shift
cpu=$root/.conda/envs/g3_train/bin/python
gpu=$root/.conda/envs/driverender/bin/python
py=$cpu
if [[ $mode = net ]]; then py=$gpu; fi
mkdir -p "$base"/{scratch/cache/torch/kernels,logs}
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4
export PATH="$root/.conda/envs/g3_train/bin:$PATH"
unset PYTHONPATH
export SPACE_RUN=${base#runs/} RV_PAIRED_OUT=product
export HOME="$root/$base/scratch" TMPDIR="$root/$base/scratch"
export XDG_CACHE_HOME="$HOME/cache" NUMBA_CACHE_DIR="$HOME/numba" CUDA_CACHE_PATH="$HOME/cuda"
export HF_HOME="$HOME/hf" TORCH_HOME="$HOME/torch" TRITON_CACHE_DIR="$HOME/triton" TORCHINDUCTOR_CACHE_DIR="$HOME/inductor"
if [[ $mode = eval || $mode = pack ]]; then
    unset RV_PAIRED_OUT
    command=("$py" -B "$script" "$@")
else
    code="$root/work/scripts"
    camera="$root/runs/vision01/runs/camera"
    if [[ -d "$base/kit" ]]; then
        [[ $mode = reference && -f "$base/camera/streams.json" ]]
        (cd "$base/kit" && sha256sum --check --quiet SHA256SUMS)
        git show a881fc3609fe1f86fd03be24b0b54e8d6208065d:work/scripts/paired_depth.py | cmp - "$base/kit/scripts/paired_depth.py"
        code="$root/$base/kit/scripts"
        camera="$root/$base/camera"
    fi
    args=(--ro-bind / / --proc /proc --dev-bind /dev /dev --die-with-parent --tmpfs "$root"
          --bind "$HOME" /tmp --bind "$HOME" "$HOME" --ro-bind "$root/.conda" "$root/.conda"
          --ro-bind "$code" "$root/work/scripts"
          --ro-bind "$camera" "$root/runs/camera")
    paths=()
    case $mode in
      reference) paths+=(study distance);;
      study) paths+=(study depth);;
      net) paths+=(depth upstream/pi3x_control upstream/driverender_161 data/models/pi3x);;
      product) paths+=(product depth);;
      dynamic) paths+=(product depth runs/vision01/runs/cache);;
      dynamic_ref) paths+=(study distance runs/vision01/runs/cache);;
      *) exit 2;;
    esac
    for d in "${paths[@]}";do
        case $d in
          */*) args+=(--ro-bind "$root/$d" "$root/$d");;
          *) mkdir -p "$base/$d"; args+=(--bind "$root/$base/$d" "$root/$base/$d");;
        esac
    done
    args+=(--chdir "$root")
    command=(bwrap "${args[@]}" "$py" -B "$script" "$@")
fi
log="$base/logs/$name"
"$cpu" -B work/scripts/bounded_run.py --name "${log#runs/}" -- "${command[@]}" || { tail -24 "$log/stdout.log"; exit 1; }
tail -6 "$log/stdout.log"
