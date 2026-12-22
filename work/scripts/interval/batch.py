"""Reserve disk for retained outputs, working RAM is separately limited per renderer."""
import subprocess, sys, json, re, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
base=Path(__file__).resolve().parents[3]
folder=Path(__file__).resolve().parent
cfg=json.loads((base/'work/configs/resource_limits.json').read_text())
exp=sys.argv[1]
arms=sys.argv[2:]
assert re.fullmatch('phase4_5[a-zA-Z0-9_]+',exp)
assert len(set(arms))==len(arms) and set(arms)<=set(json.loads((folder/'protocol.json').read_text())['new_arms'])
def job(arm,route):
    subprocess.run(['bash',str(folder/'run.sh'),arm,route,exp],cwd=base,check=True)
    assert (base/'runs'/exp/route/arm/'freeze.json').exists()
requested=[(a,r) for a in arms for r in ['straight','turn']]
assert all(not (base/'runs'/exp/r/a).exists() for a,r in requested)
used=int(subprocess.check_output(['du','-sB1',str(base)]).split()[0])
mem=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
print('start',time.time(),requested,used,mem,flush=True)
assert used+len(requested)*830_000_000+300_000_000 < cfg['project_disk_bytes']
assert min(4,len(requested))*6_200_000_000<mem
with ThreadPoolExecutor(max_workers=4) as pool:
    tasks=[pool.submit(job,*p) for p in requested]
    for task in tasks:
        task.result()
print('PASS batch',time.time())
