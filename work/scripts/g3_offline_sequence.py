"""Continue only after successful bounded offline baseline; stop on any failure."""
import json,time,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[2]
status=root/'runs/g3_offline_sequence.json'
def save(stage,**kw):status.write_text(json.dumps(dict(stage=stage,**kw),indent=2)+'\n')
save('WAIT_BASELINE')
for _ in range(370):
 info=json.loads((root/'runs/g3_gcd_offline_zero_monitor/execution.json').read_text())
 if 'exit_code' in info:break
 time.sleep(10)
else:save('STOP',reason='timeout');raise SystemExit(1)
if info.get('exit_code')!=0:
 save('STOP_BASELINE_FAILED',info=info);raise SystemExit(1)
for name,command in [
 ('g3_gcd_offline_lora',['python','work/scripts/g3_gcd_finetune.py']),
 ('g3_gcd_offline_adapted',['python','work/scripts/g3_gcd_baseline.py','--name','g3_gcd_offline_adapted','--adapter','runs/g3_gcd_offline_lora/adapter.pt'])]:
 save('RUNNING',run=name)
 code=subprocess.call(['python','work/scripts/bounded_run.py','--name',name+'_monitor','--seconds','3600','--',*command],cwd=root)
 if code:save('STOP_FAILED',run=name,exit_code=code);raise SystemExit(code)
save('COMPLETE')
