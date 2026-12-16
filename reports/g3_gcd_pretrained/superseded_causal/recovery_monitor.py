"""Adopt the surviving baseline after its original monitor received SIGTERM."""
import os,time,json,signal,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[2];os.chdir(root)
monitor=root/'runs/g3_gcd_direct_zero_monitor';original=json.loads((monitor/'execution.json').read_text());pid=86647
report={'original_monitor_exit':143,'cause':'UNKNOWN; inference child survived','adopted_pid':pid,'original_start':original['started_unix'],'budget_seconds':3600}
with (monitor/'recovered_resources.jsonl').open('a') as log:
 while Path(f'/proc/{pid}').exists() and Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z':
  elapsed=time.time()-original['started_unix']
  disk=int(subprocess.check_output(['du','-sB1',str(root)],text=True).split()[0])
  gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
  log.write(json.dumps({'elapsed_s':elapsed,'disk_bytes':disk,'gpu_mib_util':gpu})+'\n');log.flush()
  if elapsed>=3600 or disk>=300000000000:
   os.killpg(pid,signal.SIGTERM);report['stop_reason']='RESOURCE_LIMIT';break
  time.sleep(10)
result=root/'runs/g3_gcd_direct_zero/result.json'
report['completion']= 'RESULT_PRESENT' if result.exists() else 'FAILED_NO_RESULT'
report['elapsed_s']=time.time()-original['started_unix']
(monitor/'recovery.json').write_text(json.dumps(report,indent=2)+'\n')
if not result.exists():raise SystemExit('No complete baseline; training not started')
info=json.loads(result.read_text());assert len(info['records'])==42 and len(info['metrics'])==3
raise SystemExit(subprocess.call(['python','work/scripts/bounded_run.py','--name','g3_gcd_time_lora_monitor','--seconds','3600','--','python','work/scripts/g3_gcd_finetune.py']))
