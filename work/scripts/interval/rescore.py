"""Recover posterior scoring from completed visual outputs after an interrupted evaluation."""
from concurrent.futures import ThreadPoolExecutor
import time, json, subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[2]
exp='phase4_5a'
def resume(route):
    path=root/'runs'/exp
    old=json.loads((path/'logs'/('follow_'+route)/'execution.json').read_text())
    assert 'exit_code' not in old and not (path/route/'follow/trace.json').exists()
    cfg=json.loads((root/'work/configs/resource_limits.json').read_text())
    remaining=cfg['model_experiment_seconds']-int(time.time()-old['started_unix'])-2
    assert 0<remaining<old['timeout_s']
    script=here/'evaluate.sh'
    cmd=script.read_text().replace('--name "$log" -- bwrap','--name "$log" --seconds '+str(remaining)+' -- bwrap')
    subprocess.run(['bash','-c',cmd,str(script),exp,route,'follow','follow2'],cwd=root,check=True)
with ThreadPoolExecutor(2) as pool:
    list(pool.map(resume,['straight','turn']))
