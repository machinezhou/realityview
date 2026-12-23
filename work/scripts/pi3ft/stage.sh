#!/bin/bash
# Only explicitly selected inputs exist inside each model sandbox.
set -euo pipefail
source work/scripts/pi3ft/env.sh
stage=${1:?}
route=${2:-}
tag=${3:-}
[[ $stage =~ ^(train|validation|predict|source|score|anchor)$ && $tag =~ ^[a-z0-9_]*$ ]]
root=$PWD
base=runs/pi3ft1
log=pi3ft1/logs/$stage${tag}${route:+_$route}
export HOME=$root/$base/home TMPDIR=$root/$base/tmp
export RV_PAIRED_OUT=product OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=3
unset RV_PAIRED_RAW NIGHT_COMPACT NIGHT_BRANCH
export PYTHONPATH=$FT:$root/work/scripts/space:$root/work/scripts/controls:$root/work/scripts/interval:$root/work/scripts
gpu=0
case $stage in train|validation|predict|anchor) gpu=1;; esac
device=(--dev /dev)
py=$CPU
if ((gpu)); then device=(--dev-bind /dev /dev); py=$GPU; else export CUDA_VISIBLE_DEVICES=""; fi
args=(--ro-bind / / --proc /proc "${device[@]}" --die-with-parent --unshare-net --tmpfs "$root"
      --bind "$HOME" "$HOME" --bind "$TMPDIR" /tmp --bind "$TMPDIR" "$TMPDIR" --chdir "$root")
ro() { args+=(--ro-bind "$root/$1" "$root/${2:-$1}"); }
rw() { args+=(--bind "$root/$1" "$root/$1"); }
for p in .conda/envs/{g3_train,pi3ft_g3_train} work/scripts work/configs/resource_limits.json; do ro "$p"; done
if ((gpu)); then
    for p in .conda/envs/{driverender,pi3ft_driverender} upstream/{driverender_161,pi3x_control} data/models/pi3x; do ro "$p"; done
fi
if [[ $stage = train || $stage = validation ]]; then
    split=train
    job=$FT/train.py
    if [[ $stage = validation ]]; then split=val; job=$FT/validate.py; ro "$base/train"; fi
    ro data/pi3ft1/manifest.json
    while read -r name; do
        [[ $name =~ ^[a-zA-Z0-9_-]+$ ]]
        ro data/pi3ft1/packs/"$name"
    done < <("$CPU" -IB -c 'import json,sys; print(*json.load(open("data/pi3ft1/manifest.json"))["splits"][sys.argv[1]],sep="\n")' "$split")
    dest=$base/$stage
    mkdir "$dest"
    rw "$dest"
    extra=()
else
    [[ $route =~ ^(straight|turn)$ ]]
    cam=runs/vision01/runs/camera
    [[ $route != turn ]] || cam=runs/transfer01_turn/camera
    export SPACE_RUN=follow8_pi3ft1_$route
    prod=runs/$SPACE_RUN
    for file in streams.json rig.npz lenses; do ro "$cam/$file" "runs/camera/$file"; done
    extra=()
    if [[ $stage = predict || $stage = anchor ]]; then
        job=$FT/predict.py
        extra=("$stage")
        if [[ $stage = predict ]]; then
            mkdir "$prod"
            ro "$base/validation/selection.json"
            ro "$base/train/complete.json"
            num=$("$CPU" -IB -c 'import json;print(json.load(open("runs/pi3ft1/validation/selection.json"))["selected"])')
            file=$(printf 'step%04d.safetensors' "$num")
            ro "$base/train/$file"
        else
            export SPACE_RUN=pi3ft1_anchor_$route
            prod=runs/$SPACE_RUN
            mkdir "$prod"
        fi
        rw "$prod"
        ro runs/night01_"$route"/motion "$prod/motion"
    elif [[ $stage = source ]]; then
        job=$root/work/scripts/follow8/depth.py
        rw "$prod"
        ro runs/night01_"$route"/motion "$prod/motion"
    else
        job=$FT/score.py
        export SPACE_RUN=night01_$route
        export PYTHONPATH=$PYTHONPATH:$root/work/scripts/phase4:$root/work/scripts/depth_trace
        for p in reports/phase4/{evidence,surfaces,follow8.json} runs/phase4_1/$route/{audit,measure1,verify} runs/night_pair_$route/{distance,study} runs/phase3_8m/$route/{input/frames_pc,provenance} runs/phase3_B/$route/provenance; do ro "$p"; done
        if [[ $route = turn ]]; then
            for p in runs/transfer01_turn/{camera,distance,study/native5,review/audit.json} runs/transfer01/raw; do ro "$p"; done
        else
            for p in runs/space01/{distance,study/native5,truth_8m,review/visibility_8m} runs/vision01/runs/camera; do ro "$p"; done
        fi
        for p in result.json frames source.json distance; do
            ro "runs/follow8_approved_$route/$p" "runs/original/$p"
            ro "$prod/$p" "runs/updated/$p"
        done
        out=$base/$route/score$tag
        mkdir -p "$base/$route"
        mkdir "$out"
        rw "$out"
        extra=("$root/$out")
    fi
fi
"$CPU" -B work/scripts/bounded_run.py --name "$log" -- bwrap "${args[@]}" "$py" -B -u "$job" "${extra[@]}" > "$HOME/$stage${tag}_$route.status" || { tail -24 "runs/$log/stdout.log"; exit 1; }
tail -2 "runs/$log/stdout.log"
