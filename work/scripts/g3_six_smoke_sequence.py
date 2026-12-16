import json,time,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[2]
for _ in range(370):
 info=json.loads((root/'runs/g3_six_adapter_smoke_monitor/execution.json').read_text())
 if 'exit_code' in info:break
 time.sleep(10)
else:raise SystemExit('Smoke did not finish')
assert info['exit_code']==0,info
limit=json.loads((root/'work/configs/resource_limits.json').read_text())['model_experiment_seconds']
raise SystemExit(subprocess.call(['python','work/scripts/bounded_run.py','--name','g3_six_adapter_smoke_eval_monitor','--seconds',str(limit),'--','python','work/scripts/eval_g3_six_adapter.py','--name','g3_six_adapter_smoke_eval','--adapter','runs/g3_six_adapter_smoke/adapter.pt'],cwd=root))
