"""Schedule per-route jobs once, respecting GPU serialization, input dependencies and disk reservations."""
import sys,os,subprocess,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).parent
RUN=ROOT/'runs'
CONF=json.loads((ROOT/'work/configs/resource_limits.json').read_text())
NAME='phase4_4a'
routes=['straight','turn']
limit=CONF['model_experiment_seconds']


def finished(label):
    f=RUN/NAME/'logs'/label/'execution.json'
    if not f.exists():
        return False
    try:
        e=json.loads(f.read_text())
    except json.JSONDecodeError:
        return False
    if 'exit_code' not in e:
        return False
    if e['exit_code']!=0 or e['stop_reason']:
        raise RuntimeError(f)
    return True


def run(task,arm,r,reserve):
    disk=int(subprocess.check_output(['du','-sB1',str(ROOT)],text=True).split()[0])
    if disk+int(reserve*1e9)>=CONF['project_disk_bytes']:
        raise RuntimeError(('insufficient headroom',disk,reserve))
    if task=='selection':
        branch,mode=arm.split('_')
        args=[mode,r,branch,NAME]
    else:
        args=[arm,r,NAME]
    subprocess.run(['bash',str(HERE/(task+'.sh')),*args],check=True,cwd=ROOT)


def batch(mode,arms,slots,ram):
    pending={}
    for arm in arms:
        for r in routes:
            start=arm+'_'+r
            score='score_'+start
            dep=[]
            if mode=='score':
                dep=[start]
            elif mode=='gpu':
                start='gpu_'+start
            elif mode=='selection' and arm.endswith('openkeep'):
                dep=[arm[:-4]+'_'+r]
            elif mode=='cpu':
                for k in {'upper':['upper'],'repeat':['repeat'],'long':['long'],'sensor':['sensor'],
                          'bothpose':['sensor'],'longsensor':['longsensor'],'longflat':['long'],
                          'both':['upper','long']}.get(arm,[]):
                    dep.append('gpu_'+k+'_'+r)
            if mode!='score':
                pending[start]=(mode,arm,r,dep)
            if mode!='gpu':
                pending[score]=('score',arm,r,[start])
    # Never submit a previously started job. An unfinished external dependency can
    # still deliver its own receipt. A failed receipt aborts this branch.
    active={}
    start_time=time.monotonic()
    with ThreadPoolExecutor(max_workers=slots) as pool:
        while active or pending:
            for k in list(active):
                if active[k].done():
                    active.pop(k).result()
                    assert finished(k)
            for k in sorted(list(pending),key=lambda x:not x.startswith('score_')):
                if len(active)>=slots:
                    break
                task,arm,r,dep=pending[k]
                if finished(k):
                    del pending[k]
                    continue
                if not all(finished(d) for d in dep):
                    continue
                if (RUN/NAME/'logs'/k).exists():
                    continue
                active[k]=pool.submit(run,task,arm,r,ram)
                del pending[k]
            if time.monotonic()-start_time>limit:
                raise TimeoutError(list(pending))
            if active or pending:
                time.sleep(6)
    print('PASS batch',mode,*arms,flush=True)


if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('score','gpu','cpu','selection')
    batch(mode,sys.argv[2:],int(os.getenv('SLOTS',1 if mode=='gpu' else 2)),float(os.getenv('HEADROOM','16')))
