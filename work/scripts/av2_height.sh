# Diagnostic continuation on the same 37 timestamps, with no new depth inference.
set -euo pipefail
source work/scripts/dr_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NUMBA_CACHE_DIR="$HOME/numba"
export OPENBLAS_NUM_THREADS=2
base=runs/av2_small
test -f "$base/review.json"
test ! -e "$base/E"
python - <<'PY'
import json,subprocess
used=int(subprocess.check_output(['du','-sB1','.']).split()[0])
# The first two arms measured well under 100 MB each including video.
if used+120000000>=json.load(open('work/configs/resource_limits.json'))['project_disk_bytes']:
    raise SystemExit('Insufficient space for paired height diagnostic')
PY
run_probe() {
    local label=$1
    shift
    python work/scripts/bounded_run.py --name "pilot_$label" -- "$@"
}
run_probe height .conda/envs/g3_train/bin/python work/scripts/av2_control.py E "$base"
run_probe F python -u work/scripts/dr_example.py --prepared "$base/E" --out "$base/F"
export PATH="$PWD/.conda/envs/g3_train/bin:$PATH"
run_probe video_F python work/scripts/dr_media.py "$base/F" --input "$base/E"
run_probe support_F python work/scripts/dr_consistency.py "$base/E" "$base/F/av2_small_E/generated.mp4" "$base/F/consistency.json"
