"""Evaluation-only access to frozen CARLA arrays and trace records."""
import json
from collections import Counter,defaultdict
from functools import lru_cache
from inputs import *
from inputs import distance as ranges

PREV=RUN/'phase4_1'/ROUTE
EV=ROOT/'reports/phase4/evidence'
BASIC=meta(EV/'baseline.json')
REF=BASIC['routes'][ROUTE]
FILES={}
def pin(path,expected=None):
    k=str(path.relative_to(ROOT))
    if k not in FILES:
        FILES[k]=digest(path)
    if expected is not None:
        assert FILES[k]==expected,(k,FILES[k],expected)
    return path


def old(path):
    return pin(path,INPUT['files'][str(path.relative_to(ROOT))])


def evidence(f):
    p=EV/ROUTE/f
    return pin(p,BASIC['files'][str(p.relative_to(ROOT))])


for name,h in REF['manifests'].items():
    if name.startswith('review'):
        continue
    pin(PREV/(name+'.json'),h)
INPUT=meta(PREV/'audit/inputs.json')
FROZEN=meta(PREV/'audit/frozen.json')
RESULT=meta(PREV/'measure1/results.json')
for k,h in INPUT['code'].items():
    if '/phase4/' not in k:
        pin(ROOT/k,h)
pin(ROOT/'work/scripts/phase4/inputs.py',BASIC['code']['inputs.py'])
old(CAM/'rig.npz')
pin(EV/'baseline.json')
CASES=meta(evidence('cases.json'))
pin(PREV/'audit/tables.npz',FROZEN['tables'])


def audit(t,*keys):
    with np.load(pin(file_at(PREV/'audit',t),FROZEN['frames'][t]['sha256'])) as z:
        return [z[k] for k in keys]


def states(t):
    with np.load(pin(file_at(PREV/'measure1',t),RESULT['frames'][t]['sha256'])) as z:
        return z['a'],z['b']


def dist(folder,t):
    return np.load(old(folder/f'distance/{t:03d}.npy'),mmap_mode='r')


def rgb(t):
    old(CAM/f'lenses/{t:03d}.npy')
    return common.frame(t)


def truth(t):
    if TURN:
        for k in ('depth','rgb','instance_segmentation'):
            old(file_at(RAW/k,t+START))
    else:
        old(file_at(TRUTH,t))
    return target(t)


def provenance(j,t):
    with np.load(old(file_at(AB[j]/'provenance',t))) as z:
        return z['owner'],z['age'].astype('i4'),z['z']


@lru_cache(None)
def manifest(root,folder):
    p=root/folder/'frozen.json'
    k=str(p.relative_to(ROOT))
    a=meta(pin(p,INPUT['files'].get(k)))
    assert len(a['frames'])==N
    return a


def layer(root,folder,t,*keys):
    h=manifest(root,folder)['frames'][t]
    with np.load(pin(file_at(root/folder,t),h)) as r:
        return [r[k] for k in keys]


def finish(**report):
    def convert(a):
        if isinstance(a,np.ndarray):
            return a.tolist()
        if isinstance(a,np.generic):
            return a.item()
        raise ValueError(type(a))
    for f in sorted(Path(__file__).parent.glob('*')):
        if f.is_file():
            pin(f)
    save(OUT/'inputs.json',FILES)
    report.update(status='PASS',route=ROUTE,files=len(FILES),manifest=digest(OUT/'inputs.json'))
    with (OUT/'trace.json').open('x') as f:
        json.dump(report,f,default=convert,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')
    print('PASS',ROUTE,OUT.name,len(FILES),digest(OUT/'trace.json'))
