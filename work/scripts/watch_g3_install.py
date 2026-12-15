"""Finish the authorized installation once the verified transfer completes."""
from pathlib import Path
import time,subprocess
r=Path(__file__).resolve().parents[2];start=time.monotonic()
while not (r/'reports/g3_carla/setup/package.json').exists():
 status=r/'runs/g3_carla_download_parallel/execution.json'
 if status.exists():
  import json
  m=json.loads(status.read_text())
  if m.get('exit_code',0)!=0:raise RuntimeError('download failed; see monitor')
 if time.monotonic()-start>14400:raise TimeoutError('download not completed')
 time.sleep(5)
subprocess.run([str(r/'.conda/envs/g3_train/bin/python'),str(r/'work/scripts/unpack_carla.py')],check=True)
