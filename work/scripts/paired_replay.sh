# Re-expose only the same RGB trajectory. Avoid the server socket TIME_WAIT interval.
set -euo pipefail
source work/scripts/paired_env.sh
export RV_REEXPOSE=1
python - <<'PY'
import socket,time
for _ in range(35):
    try:
        for port in (2200,2201,2202,8200):
            with socket.socket() as s:
                s.bind(('127.0.0.1',port))
        break
    except OSError:
        time.sleep(3)
else:
    raise TimeoutError('Reserved camera ports unavailable')
PY
python work/scripts/bounded_run.py --name paired_lighting -- .conda/envs/g3_carla/bin/python work/scripts/run_g3_capture.py --paired --name paired_exposure
