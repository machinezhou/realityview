"""Decompose the measured keep-vs-veto transition by first trigger, without changing any pixels."""
from common import *
from night_data import target,TURN
import csv
from collections import Counter
from pathlib import Path
route='turn' if TURN else 'straight'
p=ROOT/'runs'/os.environ['EXP']/route
out=Path(sys.argv[1])
assert not (ROOT/'private').exists()
old=ROOT/'runs'/('night_pair_'+route)
proof=meta(ROOT/'reports/phase4/evidence/baseline.json')['routes'][route]
audit=ROOT/'runs/phase4_1'/route/'audit'
assert digest(audit/'frozen.json')==proof['manifests']['audit/frozen']
tagbank=[]
for t,row in enumerate(meta(audit/'frozen.json')['frames']):
    assert digest(file_at(audit,t))==row['sha256']
    with np.load(file_at(audit,t)) as a:
        tagbank.append(a['tag'].ravel())
tagbank=np.stack(tagbank)
proofs={}
def check(folder):
    if folder not in proofs:
        proofs[folder]=meta(folder/'frozen.json')
    return proofs[folder]
def data(folder,t):
    path=file_at(folder,t)
    assert digest(path)==check(folder)['frames'][t]
    return np.load(path)
def frozen(arm,t):
    path=p/('score_'+arm)
    record=meta(path/'trace.json')
    assert record['status']=='PASS'
    assert digest(file_at(path,t))==record['outputs'][file_at(path,t).name]
    with np.load(file_at(path,t)) as d:
        return d['state'],d['status']
rows=[]
for t in range(N):
    _,gt,_,label,ego=target(t)
    valid=(gt>.25)&(gt<=120)&~ego
    for base,keep,src in [('A_verify','A_keep',old),('A_open','A_openkeep',p/'A_open/data')]:
        a,st=frozen(base,t)
        b,et=frozen(keep,t)
        with data(src/'final',t) as f,data(src/'clean',t) as c:
            why=np.zeros_like(st)
            why.flat[f['added']]=c['why']
        with data(p/keep/'data/lateral',t) as f:
            vehicle=np.zeros_like(st,dtype=bool)
            rows0=f['added']
            vehicle.flat[rows0]=np.isin(tagbank[t-f['age'].astype('i'),f['owner']],[14,15])&(f['age']>0)
        # Later shadow tests and same-time tangent fallback are independent by bin.
        assert np.all(why[(a!=b)|(st!=et)]>0)
        for i in range(1,5):
            for g,tags in [('environment',None),('vegetation',[9]),('buildings',[3]),('sidewalk',[2]),
                           ('bridge',[26]),('traffic',[14,15]),('road',[1]),('markings',[24])]:
                m=(why==i)&valid
                if tags:
                    m&=np.isin(label,tags)
                def n(flag):
                    return int(np.count_nonzero(flag&m))
                gain=n((a!=3)&(b==3))
                loss=n((a==3)&(b!=3))
                rows.append(dict(route=route,base=base,t=t,group=g,why=i,n=int(m.sum()),
                          gain=gain,loss=loss,net=gain-loss,wrong=n((b==1)|(b==2))-n((a==1)|(a==2)),
                          holes=n(b==0)-n(a==0),vehicle_leak=n(vehicle&~np.isin(label,[14,15]))))
with (out/'rules.csv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
save(out/'frozen.json',dict(route=route,code=digest(Path(__file__)),launcher=digest(Path(__file__).with_name('by_rule.sh')),
    tables={str(k.relative_to(ROOT)):digest(k/'frozen.json') for k in proofs},file=digest(out/'rules.csv')))
print('PASS rules',route)
