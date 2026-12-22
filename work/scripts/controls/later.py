"""4.4 stage orchestration, including held-out source and temporal checks. No exploration loop."""
from batch import *

def wait_for(names):
    start=time.monotonic()
    while not all(finished(n+'_'+r) for n in names for r in routes):
        if time.monotonic()-start>limit:
            raise TimeoutError(names)
        time.sleep(8)


def adaptive(stage,r):
    if not finished(('gpu_' if stage=='gpu' else '')+'adaptive_'+r):
        disk=int(subprocess.check_output(['du','-sB1',str(ROOT)],text=True).split()[0])
        assert disk+18*10**9<CONF['project_disk_bytes']
        subprocess.run(['bash',str(HERE/'adaptive.sh'),stage,r,NAME],cwd=ROOT,check=True)


def model():
    for a in ('long','adaptive','sensor','longsensor'):
        for r in routes:
            if a=='adaptive':
                adaptive('gpu',r)
            elif not finished('gpu_'+a+'_'+r):
                run('gpu',a,r,18)
        print('PASS model',a,flush=True)


def interval():
    wait_for(['score_'+b+'_'+s for b in ('A','B') for s in ('open','keep','openkeep')]+['score_chain'])
    print('PASS origin controls',flush=True)
    # Plan at most six full CPU replays plus one GPU, each one bounded separately.
    # Diagnostic jobs on different routes are independent.
    with ThreadPoolExecutor(max_workers=2) as pool:
        future=pool.submit(model)
        listed=['pose','long','adaptive','both','sensor','bothpose','longsensor']
        jobs=ThreadPoolExecutor(max_workers=6)
        def replay(arm,r):
            if arm=='adaptive':
                adaptive('cpu',r)
            elif not finished(arm+'_'+r):
                run('cpu',arm,r,18)
            if not finished('score_'+arm+'_'+r):
                run('score',arm,r,5)
        pending=[(a,r) for a in listed for r in routes]
        tasks=[]
        try:
            while pending:
                if future.done():
                    future.result()
                for f in tasks:
                    if f.done():
                        f.result()
                for a,r in list(pending):
                    g={'both':'long','bothpose':'sensor'}.get(a,a)
                    if g!='pose' and not finished('gpu_'+g+'_'+r):
                        continue
                    tasks.append(jobs.submit(replay,a,r))
                    pending.remove((a,r))
                if pending:
                    time.sleep(6)
            future.result()
            for f in tasks:
                f.result()
        finally:
            jobs.shutdown(wait=True,cancel_futures=True)
    print('PASS P0-3',flush=True)


def ground():
    wait_for(['score_'+b for b in ('long','adaptive','pose','both','sensor','bothpose','longsensor')])
    # Each new control starts from A. The bridge-only correction is an exact
    # identity on Town02 (verified separately), so only Town01 needs a replay.
    def run_one(a,r):
        kind='research' if a in ('sidewalk','bridge','bridgefill') else 'cpu'
        if not finished(a+'_'+r):
            run(kind,a,r,16)
        if not finished('score_'+a+'_'+r):
            run('score',a,r,5)
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs=[pool.submit(run_one,a,r) for a in ('flat','sidewalk','longflat','bridge','bridgefill','gate')
              for r in routes if not a.startswith('bridge') or r=='turn']
        for job in jobs:
            job.result()
    print('PASS P1; P2 all-class comparisons ready',flush=True)


os.environ['WORKERS']='3'
if __name__=='__main__':
    for step in sys.argv[1:]:
        {'interval':interval,'ground':ground}[step]()
