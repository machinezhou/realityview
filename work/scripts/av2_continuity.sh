# One longer rollout of the frozen height diagnostic, reusing verified pilot pixels.
set -euo pipefail
source work/scripts/dr_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NUMBA_CACHE_DIR="$HOME/numba"
export OPENBLAS_NUM_THREADS=2
mkdir -p "$XDG_CACHE_HOME/torch/kernels"
base=runs/av2_continuity
test ! -e "$base"
test -e runs/av2_small/audit.json
stage() {
    local label=$1 reserve=$2
    shift 2
    python - "$reserve" <<'PY'
import json, subprocess,sys
used=int(subprocess.check_output(['du','-sB1','.']).split()[0])
remaining=json.load(open('work/configs/resource_limits.json'))['project_disk_bytes']-used
print('available bytes',remaining,'reserved bytes',sys.argv[1])
if remaining<=int(sys.argv[1]):
    raise SystemExit('Not enough room for remaining stages. Stop without deleting data.')
PY
    python work/scripts/bounded_run.py --name "sample_$label" -- "$@"
}
CPU=.conda/envs/g3_train/bin/python
# 64 new depths x 2.55 MB, 64 PNGs x 0.60 MB, 70 MB video/cache, 25 MB reserve.
stage inputs 300000000 "$CPU" work/scripts/av2_control.py prepare "$base" --extend-height
stage depths 293000000 python -u work/scripts/av2_control.py depth "$base" --extend-height
stage projection 130000000 "$CPU" work/scripts/av2_control.py E "$base" --extend-height
stage generation 90000000 python -u work/scripts/dr_example.py --prepared "$base/E" --out "$base/F"
export PATH="$PWD/.conda/envs/g3_train/bin:$PATH"
stage media 55000000 python work/scripts/dr_media.py "$base/F" --input "$base/E"
stage review 5000000 python work/scripts/dr_consistency.py "$base/E" "$base/F/av2_continuity_E/generated.mp4" "$base/F/consistency.json"
