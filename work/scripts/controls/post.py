"""Non-searching post-freeze checks and one pre-specified 2x2 timing/owner interaction."""
from later import wait_for
from batch import *

def call(script,*args):
    subprocess.run(['bash',str(HERE/(script+'.sh')),*args],check=True,cwd=ROOT)

def together(action):
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(action,routes))

def identity(label,arms):
    def verify(r):
        if not finished('identity_'+label+'_'+r):
            call('identity',label,r,NAME,*arms.split())
    together(verify)

def contrasts(label,pairs):
    if not all(finished('contrast_'+label+'_'+r) for r in routes):
        call('contrast',NAME,label,*pairs.split())

def main():
    wait_for(['score_'+s for s in ['adaptive','pose','long','bothpose','sensor','both','longsensor']])
    contrasts('time','A_verify,long A_verify,adaptive long,adaptive A_verify,pose A_verify,sensor A_verify,bothpose pose,bothpose sensor,bothpose A_verify,longsensor sensor,longsensor long,longsensor A_verify,both upper,both long,both')
    identity('second','long adaptive pose bothpose sensor longsensor both')
    print('PASS time audit',flush=True)

def cross():
    # Keep the previously estimated reserve for the entire ground batch until
    # all jobs there have started. No queue for alternative lags or policies.
    start=time.monotonic()
    while not all((RUN/NAME/'logs'/('gate_'+r)/'execution.json').exists() for r in routes):
        if time.monotonic()-start>limit: raise TimeoutError('ground')
        time.sleep(10)
    def compute(r):
        if not finished('long_open_'+r):
            run('selection','long_open',r,12)
        if not finished('long_hold_'+r):
            call('cross',r,NAME)
        for arm in ['long_open','long_hold']:
            if not finished('score_'+arm+'_'+r):
                run('score',arm,r,2)
    together(compute)
    contrasts('cross','long,long_open long,long_hold long_open,long_hold A_hold,long_hold A_verify,long_hold')
    print('PASS cross',flush=True)

def ground():
    wait_for(['score_'+s for s in ['flat','longflat','sidewalk','gate']])
    assert finished('score_bridge_turn') and finished('score_bridgefill_turn')
    contrasts('ground','A_verify,flat A_verify,sidewalk flat,sidewalk A_verify,longflat long,longflat flat,longflat A_verify,bridge A_verify,bridgefill bridge,bridgefill A_verify,gate')
    identity('third','flat sidewalk longflat gate')
    print('PASS ground audit',flush=True)

if __name__=='__main__':
    for step in sys.argv[1:]:
        {'time':main,'cross':cross,'ground':ground}[step]()
