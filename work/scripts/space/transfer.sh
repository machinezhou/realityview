#!/bin/bash
# Freeze both inference trees before CARLA starts. The two windows share one boundary frame only.
set -euo pipefail
export TRANSFER=${TRANSFER:-transfer01}
[[ $TRANSFER =~ ^[a-zA-Z][a-zA-Z0-9_]*$ ]]
src=work/scripts/space
base=runs/$TRANSFER
old=a881fc3609fe1f86fd03be24b0b54e8d6208065d
freeze_transfer() {
    for tag in straight turn; do
        kit="${base}_${tag}/kit"
        mkdir -p "$kit"
        mkdir "$kit/scripts"
        git archive "$old" work/scripts/space work/scripts/paired_common.py work/scripts/paired_lenses.py work/scripts/paired_depth.py | tar -x -C "$kit" --strip-components=1
        cp "$src"/{roadview,transfer_baseline}.py "$kit/scripts/space/"
        if [[ $tag == turn ]]; then
            cp "$src"/{yaw,env_texture,env_columns,recover_samples,recover_faces,recover_center,recover_finish,recover_volume,recover_consensus}.py "$kit/scripts/space/"
        fi
        (cd "$kit"; find scripts -type f -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
    done
}
run_window() {
    export SPACE_RUN="${TRANSFER}_$1"
    local start=$2
    local launch=$src/launch.sh
    bash "$launch" pack pack transfer_pack.py "$TRANSFER" "$start"
    bash "$launch" baseline reference transfer_baseline.py
    bash "$launch" env_candidates reference environment.py generate
    for name in env_visibility env_history env_fusion env_motion env_recheck env_texture env_columns \
                env_body env_shift env_shift_project recover_samples recover_sight recover_faces \
                recover_center recover_finish recover_consensus recover_replay; do
        bash "$launch" "$name" reference "$name.py"
    done
}
case $1 in
 capture)
    freeze_transfer
    python -B work/scripts/bounded_run.py --name "$TRANSFER/logs/capture" --seconds 600 -- \
      .conda/envs/g3_carla/bin/python -B "$src/transfer_capture.py" || { tail -28 "$base/logs/capture/stdout.log"; exit 1; };;
 straight) run_window straight 0;;
 turn) run_window turn 100;;
 review)
    [[ $2 == straight || $2 == turn ]]
    export SPACE_RUN="${TRANSFER}_$2"
    bash "$src/launch.sh" review_associated eval transfer_review.py "$TRANSFER"
    bash "$src/launch.sh" media eval transfer_media.py
    bash "$src/launch.sh" event eval transfer_events.py "$TRANSFER";;
 *) exit 2;;
esac
