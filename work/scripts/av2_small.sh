# Execute only the registered AV2 short control in a fresh output directory.
set -euo pipefail
source work/scripts/dr_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NUMBA_CACHE_DIR="$HOME/numba"
export OPENBLAS_NUM_THREADS=2
CPU=.conda/envs/g3_train/bin/python
base=runs/av2_small
test -f runs/dr_161/video.json
test -f data/models/pi3x/verified.json
test ! -e "$base"
test "$(sha256sum data/models/dr_mesh/sedan.glb | cut -d' ' -f1)" = ebee0b15f33ea53442b8f0b803cceacba636f935bdc89b78220f4d18671b408c
python - <<'PY'
import json,subprocess
used=int(subprocess.check_output(['du','-sB1','.']).split()[0])
print('Preflight',used,flush=True)
# ~154 MB depth, 90 MB projected RGB, 200 MB for exports, masks and JIT caches.
if used+450000000>=json.load(open('work/configs/resource_limits.json'))['project_disk_bytes']:
    raise SystemExit('Not enough headroom for the AV2 pilot')
PY
run_stage() {
    local label=$1
    shift
    python work/scripts/bounded_run.py --name "pilot_$label" -- "$@"
}
run_stage inputs "$CPU" work/scripts/av2_control.py prepare "$base"
run_stage pi3x python -u work/scripts/av2_control.py depth "$base"
run_stage visual "$CPU" work/scripts/av2_control.py C "$base"
run_stage assisted "$CPU" work/scripts/av2_control.py A "$base"
run_stage holdout "$CPU" work/scripts/av2_control.py evaluate "$base"
for source in A C; do
    if [ "$source" = A ]; then gen=B; else gen=D; fi
    run_stage "$gen" python -u work/scripts/dr_example.py --prepared "$base/$source" --out "$base/$gen"
    run_stage "video_$gen" env PATH="$PWD/.conda/envs/g3_train/bin:$PATH" "$CPU" work/scripts/dr_media.py "$base/$gen" --input "$base/$source"
done
