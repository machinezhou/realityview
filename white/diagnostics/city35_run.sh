#!/usr/bin/env bash
# Run from the repository root, one GPU job at a time. Each take is display-only.
set -eo pipefail
source white/env.sh
set -u
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MODELSCOPE_CACHE="$PWD/work/tmp/city34/ms" HF_HOME="$PWD/work/tmp/city34/hf"
export PIP_CACHE_DIR="$PWD/work/tmp/city34/pip" PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONPATH="$PWD/white/diagnostics:$PYTHONPATH"
diag=white/diagnostics
envs=.conda/envs
python3 -B -c 'from collect24 import guard; print("starting bytes", guard(30000000000))'
run_stage() {
    local name="$1" limit="$2"
    shift 2
    python3 -B work/scripts/bounded_run.py --name "$name" --seconds "$limit" -- "$@" || {
        tail -c 1700 "runs/$name/stdout.log"
        return 1
    }
    echo "$name complete"
}
for scene in "$@"; do
    case "$scene" in
        avenue) action="A car overtakes on the right as the sedan drives straight along a multi-lane urban boulevard with oncoming traffic." ;;
        turn) action="The sedan follows another car, slows down, turns right at a street corner and continues along a two-way urban street with oncoming cars." ;;
        *) echo "Expected avenue or turn" >&2; exit 2 ;;
    esac
    prompt="Real continuous daytime driving footage, steady elevated rear chase camera following a dark sedan on a city street. $action Buildings, sidewalks, traffic lights, road markings, natural sunlight and shadows, realistic cars, asphalt and glass."
    key="city35${scene}${RV_SUFFIX:-}"
    export RV_CITY35="$scene" RV_CAPTURE_PATH="$PWD/runs/${key}take"
    run_stage "${key}take" 900 "$envs/white11/bin/python" -Bu "$diag/city35_scene.py" "runs/${key}take"
    unset RV_CAPTURE_PATH
    run_stage "${key}geom" 900 "$envs/white11/bin/python" -Bu "$diag/city34_geometry.py" "runs/${key}geom" "runs/${key}take"
    run_stage "${key}M" 900 "$envs/white_fit/bin/python" -Bu "$diag/city34_m.py" "runs/${key}M" "runs/${key}geom"
    run_stage "${key}nsr" 5400 "$envs/city34/bin/python" -Bu work/tmp/style28/safe_launch.py "$diag/city34_nsr.py" "runs/${key}nsr" "runs/${key}M" "$prompt"
done
