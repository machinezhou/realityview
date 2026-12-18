"""Launch after successful capture. No automatic restart or loss-based stopping."""
from pathlib import Path
import json,sys,subprocess,shutil
root=Path.cwd()
def check():
    used=int(subprocess.check_output(['du','-sB1','.']).split()[0])
    assert min(json.load(open('work/configs/resource_limits.json'))['project_disk_bytes']-used,
               shutil.disk_usage(root).free)>15_000_000_000
def run(script,*args,name=None):
    check()
    cmd=[sys.executable,'work/scripts/'+script+'.py',*args]
    if name:
        cmd=[sys.executable,'work/scripts/bounded_run.py','--name','five_'+name+'_monitor','--',*cmd]
    subprocess.run(cmd,check=True)
assert json.load(open('runs/five_supplement/execution.json'))['exit_code']==0
run('five_freeze')
for phase in ('cache','A','B'):
    run('five_train',phase,name=phase)
run('continuity_replay','--five',name='replay')
run('temporal_evaluate','--five')
run('five_media')
