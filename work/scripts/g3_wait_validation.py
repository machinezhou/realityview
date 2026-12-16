import json,time,subprocess
from pathlib import Path
for _ in range(370):
 p=Path('runs/g3_gcd_offline_adapted_monitor/execution.json')
 if p.exists():
  info=json.loads(p.read_text())
  if 'exit_code' in info:break
 time.sleep(10)
else:raise SystemExit('No completion; validation not started')
assert info['exit_code']==0
raise SystemExit(subprocess.call(['python','work/scripts/bounded_run.py','--name','g3_gcd_fixed_validation_monitor','--seconds','3600','--','python','work/scripts/g3_gcd_validate_adapter.py']))
