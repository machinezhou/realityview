"""Launch source proposals once, then whole-film pairs, with fixed disk and RAM envelopes."""
import sys,time,json,subprocess,csv,re,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
here=Path(__file__).resolve().parent
root=here.parents[2]
cfg=json.loads((root/'work/configs/resource_limits.json').read_text())
name=sys.argv[1]
assert re.fullmatch('phase4_5b[a-z0-9_]*',name)
report=root/'reports/phase4/interval'
path=report/'overview.csv'
assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((report/'receipt.json').read_text())['files'][path.name]
with path.open() as f:
    scores=list(csv.DictReader(f))
eligible=[]
for s in scores:
    a=s['arm']
    if s['route']!='all' or a in ('A_verify','long','adaptive'):
        continue
    if all(int(r['net'])>0 and int(r['strict_net'])>0 and int(r['moving_change'])>=0 and int(r['fixed_lost'])==0 and int(r['new'])>=int(r['lost']) for r in scores if r['arm']==a):
        eligible.append(s)
winner=max(eligible,key=lambda s:(int(s['strict_net']),int(s['net']),-float(s['flip'])))['arm']
routes=['straight','turn']
arms=['raw','local','pair','mixraw','mixlocal','mixpair']
out=root/'runs'/name
def used():
    return int(subprocess.check_output(['du','-sB1',str(root)]).split()[0])
def memory():
    return int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
def visual(route,arm):
    subprocess.run(['bash',str(here/'visual.sh'),route,arm,winner,name],cwd=root,check=True)
    assert (out/route/arm/('manifest.json' if arm=='sources' else 'freeze.json')).exists()
def main():
    disk=used()
    print('winner',winner,'disk',disk,'memory',memory(),flush=True)
    assert disk+4_700_000_000<cfg['project_disk_bytes']
    assert memory()>14_000_000_000
    out.mkdir()
    with (out/'plan.json').open('x') as f:
        json.dump(dict(winner=winner,interval=hashlib.sha256(path.read_bytes()).hexdigest(),
                  initial=disk,arms=arms,cohorts=routes),f)
    with ThreadPoolExecutor(2) as pool:
        for j in [pool.submit(visual,r,'sources') for r in routes]:
            j.result()
    # At most eight RAM-backed replays in flight. Peak durable estimate
    # includes all retained packed outputs, input proposals and posterior review.
    todo=[(r,a) for a in arms for r in routes]
    deadline=time.monotonic()+cfg['model_experiment_seconds']
    with ThreadPoolExecutor(8) as pool:
        jobs=[]
        while todo or jobs:
            for j in list(jobs):
                if j.done():
                    jobs.remove(j)
                    j.result()
            if todo and len(jobs)<8 and memory()>12_000_000_000:
                if used()+340_000_000*(len(jobs)+len(todo))+140_000_000>=cfg['project_disk_bytes']:
                    raise RuntimeError('disk reserve')
                jobs.append(pool.submit(visual,*todo.pop(0)))
                time.sleep(4)
            elif jobs or todo:
                if time.monotonic()>deadline:
                    raise TimeoutError(todo)
                time.sleep(10)
    print('PASS ready for posterior verification',name,flush=True)
if __name__=='__main__':
    main()
