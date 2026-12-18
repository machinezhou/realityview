"""Sequential frozen jobs, one bounded invocation per paired comparison."""
from pathlib import Path
import subprocess,sys,shutil
from continuity_metrics import read,sha

spec=read('work/configs/g3_diagnostic.json')
limit=read('work/configs/resource_limits.json')['project_disk_bytes']
used=int(subprocess.check_output(['du','-sB1','.']).split()[0])
assert min(limit-used,shutil.disk_usage('.').free)>24_000_000_000
for folder,prefix in [('g3_five','runs/five_replay/'),('g3_selection/temporal','runs/temporal_replay/A_')]:
    originals={p:h for p,h in read('reports/'+folder+'/hashes.json').items() if p.startswith(prefix) and p.endswith('.npz')}
    assert len(originals)==(120 if folder=='g3_five' else 60)
    assert all(sha(p)==h for p,h in originals.items())
for a in 'AB':
    assert sha(f'runs/five_{a}/13500.pt')==read(f'reports/g3_five/{a}.json')['adapters']['13500']
for job in spec['jobs']:
    subprocess.run([sys.executable,'work/scripts/bounded_run.py','--name','diag_'+job+'_monitor','--',
                    sys.executable,'work/scripts/continuity_replay.py','--diagnostic',job],check=True)
    assert read(f'runs/diag_{job}/result.json')['status']=='PASS'
for script in ('diag_evaluate','diag_media'):
    subprocess.run([sys.executable,'work/scripts/'+script+'.py'],check=True)
