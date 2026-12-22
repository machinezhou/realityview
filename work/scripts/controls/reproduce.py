"""Serial reproduction on the original machine with the same local immutable inputs.
No automatic resume, downloads, deletion, training or deployment.
"""
from pathlib import Path
import sys,subprocess,re,json,os
here=Path(__file__).resolve().parent
root=here.parents[2]
name=sys.argv[1]
assert sys.flags.optimize==0 and re.fullmatch('phase4_4_[a-zA-Z0-9_]+',name)
assert not (root/'runs'/name).exists() and not (root/'reports/phase4'/name).exists()
current=int(subprocess.check_output(['du','-sB1',str(root)],text=True).split()[0])
config=json.loads((root/'work/configs/resource_limits.json').read_text())
# Estimated incremental reservation, including logs/caches. Keep the full earlier run.
assert current+80*10**9<config['project_disk_bytes']
os.environ.update(WORKERS='3',PYTHONDONTWRITEBYTECODE='1')
def call(action,*args):
    subprocess.run(['bash',str(here/(action+'.sh')),*args],cwd=root,check=True)
for r in ('straight','turn'):
    def score(a):
        call('score',a,r,name)
    def source(a):
        if a=='adaptive':
            call('adaptive','cpu',r,name)
        else:
            task='research' if a in ('skygt','skyfill','sidewalk','bridge','bridgefill') else 'cpu'
            call(task,a,r,name)
        score(a)
    call('selection','verify',r,'A',name)
    score('A_verify')
    for a in ('repeat','upper'):
        call('gpu',a,r,name)
        source(a)
    for a in ('nosky','skygt','skyfill'):
        source(a)
    call('forensics',r,name)
    call('scale',r,name)
    for b in ('A','B','long'):
        if b=='long':
            for a in ('long','sensor','longsensor'):
                call('gpu',a,r,name)
            call('adaptive','gpu',r,name)
            for a in ('long','sensor','longsensor','adaptive','pose','bothpose','both'):
                source(a)
        for mode in (['open'] if b=='long' else ['open','keep','openkeep']):
            call('selection',mode,r,b,name)
            score(b+'_'+mode)
        if b=='long':
            call('cross',r,name)
        else:
            call('timing','hold',r,b,name)
        score(b+'_hold')
    for a in ['flat','sidewalk','longflat','gate']+(['bridge','bridgefill'] if r=='turn' else []):
        source(a)
    call('identity','first',r,name,'upper','A_hold','A_openkeep','A_keep')
    call('identity','second',r,name,'long','adaptive','pose','bothpose','sensor','longsensor','both')
    call('identity','third',r,name,'flat','sidewalk','longflat','gate')
    call('plane',r,name)
    call('exchange',r,name)
call('by_rule',name,'perrule')
for k,pairs in json.loads((here/'pairs.json').read_text()).items():
    call('contrast',name,k,*pairs)
subprocess.run([sys.executable,'-IB',str(here/'export.py'),name],check=True,cwd=root)
