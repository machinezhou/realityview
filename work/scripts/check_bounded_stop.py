"""Exercise the supervisor on owned, disposable CPU processes without launching any models."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
CHILD = """
import os, signal, time
signal.signal(signal.SIGINT, lambda *_: exit(0))
print(os.getpid(), flush=True)
time.sleep(30)
"""


def check(label, expected, reason, duration=20):
    name = f"check_supervisor_{label}_{time.time_ns()}"
    folder = ROOT/'runs'/name
    cmd = [sys.executable, 'work/scripts/bounded_run.py', '--name', name, '--seconds', str(duration),
           '--', sys.executable, '-c', 'pass' if label=='success' else CHILD]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL)
    if label == 'signal':
        for _ in range(100):
            out = folder/'stdout.log'
            if out.exists() and out.stat().st_size:
                break
            time.sleep(.05)
        else:
            raise AssertionError('child not ready')
        proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=45)==expected
    receipt = json.loads((folder/'execution.json').read_text())
    assert receipt['exit_code']==expected and receipt['stop_reason']==reason
    if reason:
        pid = int((folder/'stdout.log').read_text().splitlines()[0])
        assert not Path(f'/proc/{pid}').exists()
        assert receipt['child_exit_code']==0
    print(label, 'PASS', name, flush=True)


if __name__ == '__main__':
    check('success', 0, None)
    check('signal', 128+signal.SIGTERM, 'SIGTERM')
    check('timeout', 124, 'TIME_LIMIT', 1)
