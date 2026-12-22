"""Evaluation access only, after all pure visual proposals are frozen."""
from frozen import *
from base45 import Source,apply,sha
import csv
here=Path(__file__).parent
report=ROOT/'reports/phase4/canopy'
data=RUN/'input'
receipt=meta(pin(report/'receipt.json'))
oldproof=meta(pin(data/'mixlocal/freeze.json',receipt['proof']['mixlocal_'+ROUTE]))
src=Source(data)
sweep=meta(pin(data/'sweep/freeze.json'))
assert src.pins==sweep['inputs']
for p,h in sweep['code'].items(): pin(ROOT/p,h)
for p,h in sweep['inputs'].items():
    if p!='camera': pin(data/p,h)
pin(here/'products.py')
spec=meta(pin(here/'protocol.json'))
arms=spec['surface']
options=spec['history']
traces={}
for arm in arms:
    trace=meta(pin(data/arm/'freeze.json'))
    inp=meta(pin(data/arm/'input.json',trace['input']))
    for p,h in inp['code'].items():pin(ROOT/p,h)
    assert inp['inputs']==src.pins and inp['kind']==arm and inp['lookahead']==0
    assert inp['space']==sweep['space']
    if arm!='base':assert inp['source']==digest(data/'sweep/freeze.json')
    traces[arm]=trace['frames']
    assert len(traces[arm])==N

def reference(t):
    k,h,z=provenance(0,t)
    im=cv.imread(str(old(AB[0]/f'input/frames_pc/{t:04d}.png')))
    return im,z,k,h.astype('B')

def products(t,arm):
    path=pin(file_at(data/arm,t),traces[arm][t]['sha'])
    prior=pin(file_at(data/'mixlocal',t),oldproof['frames'][t])
    with np.load(prior if arm=='base' else path) as f:
        im,k,h,z=f['color'],f['owner'].T.copy().view('i').reshape(480,832),f['age'],f['depth'].T.copy().view('f').reshape(480,832)
    yield arm,(im,z,k,h)
    with np.load(path) as f:
        rec=dict((n,f[n]) for n in ('f','k','h','s','tight','rgb'))
    for which in options[1:]:
        mask=rec['tight'] if which=='front' else slice(None)
        flat=rec['f'][mask]
        assert len(flat)==traces[arm][t][which] and (k.flat[flat]>=0).all()
        assert (h.flat[flat]<=t).all() and (rec['s'][mask]<z.flat[flat]).all()
        a,b,c,u=im.copy(),z.copy(),k.copy(),h.copy()
        a.reshape(-1,3)[flat]=rec['rgb'][mask]
        b.flat[flat],c.flat[flat],u.flat[flat]=rec['s'][mask],rec['k'][mask],rec['h'][mask]
        yield arm+'_'+which,(a,b,c,u)

def rows(filename):
    with pin(report/filename,receipt['files'][filename]).open() as f:
        return [q for q in csv.DictReader(f) if q['route']==ROUTE]

def finish_phase(**kw):
    save(OUT/'inputs.json',FILES)
    save(OUT/'freeze.json',dict(route=ROUTE,manifest=digest(OUT/'inputs.json'),status='PASS',
                 files={p.name:digest(p) for p in OUT.iterdir() if p.is_file()},**kw))
    print('PASS',ROUTE,OUT.name,digest(OUT/'freeze.json'))
