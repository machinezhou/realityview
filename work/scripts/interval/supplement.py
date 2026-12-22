"""Launch two explicitly separate endpoint controls with the original bwrap isolation."""
from pathlib import Path
import subprocess,os,sys,time,json,re
from concurrent.futures import ThreadPoolExecutor
here=Path(__file__).resolve().parent
root=here.parents[2]
cfg=json.loads((root/'work/configs/resource_limits.json').read_text())
exp=sys.argv[1]
assert re.fullmatch(r'phase4_5[a-zA-Z0-9_]+',exp)
folder=root/'runs'/exp
arms=['fill','prefer']
routes=['straight','turn']
def execute(route,task,arm=''):
    path=here/('run.sh' if task=='run' else 'evaluate.sh')
    cmd=path.read_text()
    if task=='run':
        assert arm in arms
        cmd=cmd.replace('(linear|smooth|angle|witness)','(fill|prefer)').replace('interval/run.py','interval/endpoints.py')
        args=[arm,route,exp]
    else:
        cmd=cmd.replace('linear smooth angle witness','fill prefer').replace('interval/$mode.py','interval/endpoints.py')
        args=[exp,route,task,'more'+task]
    assert cmd.count('interval/endpoints.py')==1
    subprocess.run(['bash','-c',cmd,str(path),*args],check=True,cwd=root,
                   env=dict(os.environ,INTERVAL_ENDPOINT=task))
def launch():
    # The primary jobs are well into replay. Stagger when memory is tight.
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks=[]
        for arm in arms:
            for route in routes:
                d=folder/route/arm
                assert not d.exists()
                while True:
                    mem=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
                    if mem>=18_000_000_000 or all(t.done() for t in tasks) and mem>13_000_000_000:
                        break
                    assert time.monotonic()-start < cfg['model_experiment_seconds']
                    time.sleep(15)
                disk=int(subprocess.check_output(['du','-sB1',str(root)]).split()[0])
                # All eight primary renderers may still have to write output.
                left=sum(not (folder/r/a/'freeze.json').exists() for a in ('linear','smooth','angle','witness') for r in routes)
                assert disk+left*400_000_000+4*710_000_000+350_000_000<cfg['project_disk_bytes']
                print('reserved',arm,route,disk,mem,flush=True)
                tasks.append(pool.submit(execute,route,'run',arm))
                time.sleep(8)
        for job in tasks:
            job.result()
    for task in ('ranges','follow'):
        with ThreadPoolExecutor(max_workers=2) as pool:
            for job in [pool.submit(execute,r,task) for r in routes]:
                job.result()
if __name__=='__main__':
    launch()
