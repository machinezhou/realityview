"""Continue only the interrupted CPU jobs. Keep the original budget including the first session."""
from batch import *
def recover(a,r):
    if not finished('resume_'+a+'_'+r):
        assert not (RUN/NAME/'logs'/('resume_'+a+'_'+r)).exists()
        subprocess.run(['bash',str(HERE/'resume_interval.sh'),a,r],cwd=ROOT,check=True)
    elif not finished('score_'+a+'_'+r):
        run('score',a,r,4)
with ThreadPoolExecutor(max_workers=6) as pool:
    jobs=[pool.submit(recover,a,r) for a in ('sensor','bothpose','longsensor') for r in routes]
    for f in jobs:
        f.result()
print('PASS continued interval')
