"""Pair an upper-only distance change with either frozen baseline or interval winner."""
from common import *
import ast,os,hashlib
import replay
from night_scene import ledger,recolor
from night_legacy import main as legacy
from roadview import samples,setup_view
out=Path(sys.argv[1])
here=Path(__file__).parent
root=ROOT/'runs/input'
arm=os.environ['ARM']
mix=arm.startswith('mix')
key=arm.removeprefix('mix')
isolate()
assert not (ROOT/'reports').exists() and not (ROOT/'private').exists()
rig=camera()
v=samples(rig)[0]
view=setup_view(rig,8)
shared=here.parent/'interval/run.py'
scripts=[Path(__file__),shared,here/'visual.sh',here/'protocol.json',here.parent/'controls/replay.py',
         here.parent/'bounded_run.py',ROOT/'work/configs/resource_limits.json']
pins={str(p.relative_to(ROOT)):digest(p) for p in scripts}
src=root/'sources'
spec=meta(src/'manifest.json')
assert digest(src/'mask.npy')==spec['mask'] and digest(src/'input.json')==spec['input']
mask=np.load(src/'mask.npy')
inputs=meta(src/'input.json')
assert inputs['camera']==digest(CAM/'streams.json') and inputs['baseline']==digest(root/'a/road.json')
baseref=meta(root/'a/road.json')['source_range']
prior=root/'prior/ranges.json'
if mix:
    records=meta(prior)['frames']
for k in ['distance','legacy','refine','scene','final','clean','lateral','study/native5']:
    (BASE/k).mkdir(parents=True,exist_ok=True)
path=BASE/'study/native5/pose.npy'
np.save(path,np.load(root/'a/native5/pose.npy'))
assert digest(path)==meta(root/'a/native5/frozen.json')['pose']
save(out/'input.json',dict(arm=arm,code=pins,space=version(),upper=digest(src/'manifest.json'),
     winner=os.environ['WINNER'] if mix else None,prior=digest(prior) if mix else None,
     lookahead=0,camera=inputs['camera'],baseline=inputs['baseline']))
save(BASE/'study/native5/frozen.json',dict(pose=digest(path),arm=arm,source=digest(out/'input.json'),lookahead=0))
rows=[]
for t in range(N):
    p=root/f'a/distance/{t:03d}.npy'
    assert digest(p)==baseref[t]
    d=np.load(p)
    y=d[mask]
    if mix:
        h=root/f'prior/d{t:03d}.npz'
        assert digest(h)==records[t]['digest']
        with np.load(h) as pack:
            d=(d.view('u4')^pack['xor']).view('f')
        assert hashlib.sha256(d).hexdigest()==records[t]['raw']
        np.testing.assert_array_equal(y,d[mask])
    u=file_at(src/key,t)
    assert digest(u)==spec['frames'][t]['arms'][key]['sha']
    with np.load(u) as raw:
        d[mask]=raw['d']
    np.testing.assert_array_equal(y>0,d[mask]>0)
    np.save(BASE/f'distance/{t:03d}.npy',d)
    rows.append(dict(t=t,raw=hashlib.sha256(d).hexdigest(),upper=digest(u)))
save(out/'ranges.json',dict(frames=rows,input=digest(out/'input.json')))
# Import only the frozen projection routine, without executing interval selection.
code=ast.parse(shared.read_text())
code.body=[n for n in code.body if isinstance(n,ast.FunctionDef) and n.name=='project']
assert len(code.body)==1
exec(compile(code,str(shared),'exec'))
project()
