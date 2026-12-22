"""Resume three interrupted projections and score one already verified replay."""
from batch import *
def recover(a,r):
    if a=='longflat':
        assert finished(a+'_'+r)
    elif not finished('resume_'+a+'_'+r):
        assert not (RUN/NAME/'logs'/('resume_'+a+'_'+r)).exists()
        subprocess.run(['bash',str(HERE/'resume_ground.sh'),a,r],cwd=ROOT,check=True)
        return
    if not finished('score_'+a+'_'+r):
        run('score',a,r,3)
with ThreadPoolExecutor(max_workers=4) as pool:
    jobs=[pool.submit(recover,a,r) for a,r in [('bridge','turn'),('bridgefill','turn'),('gate','straight'),('longflat','turn')]]
    for f in jobs:
        f.result()
print('PASS continued ground')
