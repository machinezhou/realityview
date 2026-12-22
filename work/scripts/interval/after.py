"""Score only after both the bounded job and its output seal have succeeded."""
from pathlib import Path
import sys,subprocess,json,time
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parents[3]
here=Path(__file__).parent
exp=sys.argv[1]
folder=root/'runs'/exp
cfg=json.loads((root/'work/configs/resource_limits.json').read_text())
cutoff=time.monotonic()+cfg['model_experiment_seconds']
def run(route):
    need=json.loads((here/'protocol.json').read_text())['new_arms']+['ranges']
    while need:
        for k in list(need):
            f=folder/'logs'/(k+'_'+route)/'execution.json'
            if not f.is_file():
                continue
            try:
                m=json.loads(f.read_text())
            except json.JSONDecodeError:
                continue
            if 'exit_code' in m:
                assert m['exit_code']==0 and not m['stop_reason'],f
                need.remove(k)
        if time.monotonic()>cutoff:
            raise TimeoutError(need)
        if need:
            time.sleep(12)
    used=int(subprocess.check_output(['du','-sB1',str(root)]).split()[0])
    assert used+350000000<cfg['project_disk_bytes']
    subprocess.run(['bash',str(here/'evaluate.sh'),exp,route,'follow'],cwd=root,check=True)
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(run,['straight','turn']))
