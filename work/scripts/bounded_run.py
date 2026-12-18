"""Run a command with a wall-time limit and sample GPU/RAM usage for evidence."""
import argparse
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import time

p = argparse.ArgumentParser()
p.add_argument('--name', required=True)
p.add_argument('--private', action='store_true', help='Keep execution records in an ignored local workspace')
p.add_argument('--kind', choices=['model','setup'], default='model')
p.add_argument('--seconds', type=int)
p.add_argument('command', nargs=argparse.REMAINDER)
a = p.parse_args()
cmd = a.command[1:] if a.command[:1] == ['--'] else a.command
root = Path(__file__).resolve().parents[2]
limits = json.loads((root/'work/configs/resource_limits.json').read_text())
if a.seconds is None: a.seconds = limits['model_experiment_seconds']
if a.kind == 'model' and a.seconds > limits['model_experiment_seconds']:
    raise SystemExit('Model experiment exceeds configured wall-time limit')
out = root / 'runs' / a.name
if a.private:
    base = root / 'private'
    if base.is_symlink() or not base.is_dir() or Path(a.name).is_absolute():
        raise SystemExit('Invalid private workspace')
    out = base / a.name
    if '..' in Path(a.name).parts or out.resolve() != out or out == base:
        raise SystemExit('Invalid private run name')
    os.umask(0o077)
out.mkdir(parents=True, exist_ok=False)
start = time.monotonic()
meta = {'command':cmd,'kind':a.kind, 'started_unix':time.time(), 'timeout_s':a.seconds,'project_disk_limit_bytes':limits['project_disk_bytes'],
        'gpu_measurement':'nvidia-smi whole-device used MiB, includes desktop; sampled every 2 s'}
(out/'execution.json').write_text(json.dumps(meta, indent=2))
reason = None
last_disk_check = -60
disk_bytes = 0
with (out/'stdout.log').open('w') as log, (out/'resources.csv').open('w') as stream:
    proc = subprocess.Popen(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    writer = csv.writer(stream)
    writer.writerow(['elapsed_s','gpu_used_mib','gpu_util_pct','gpu_temp_c','system_available_kib'])
    while proc.poll() is None:
        elapsed = time.monotonic()-start
        try:
            vals = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=10).strip().split(',')
        except Exception:
            vals=['','','']
        available = next((line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')), '')
        writer.writerow([round(elapsed,2),*vals,available]);stream.flush()
        if elapsed-last_disk_check >= 60:
            disk_bytes = int(subprocess.check_output(['du','-sB1',str(root)],text=True,timeout=30).split()[0])
            last_disk_check = elapsed
        if elapsed >= a.seconds or disk_bytes >= limits['project_disk_bytes']:
            reason = 'TIME_LIMIT' if elapsed >= a.seconds else 'DISK_LIMIT'
            os.killpg(proc.pid, signal.SIGINT)
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: os.killpg(proc.pid, signal.SIGKILL)
            break
        time.sleep(2)
    code=proc.wait()
meta.update(exit_code=code,elapsed_s=time.monotonic()-start,stop_reason=reason,last_project_disk_bytes=disk_bytes)
(out/'execution.json').write_text(json.dumps(meta,indent=2))
if not a.private: print(json.dumps(meta,indent=2))
raise SystemExit(code if code >= 0 else 128-code)
