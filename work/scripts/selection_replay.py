"""Validation only. Matched noise, shifted-window control, no optimizer."""
from g3_controlled_v2 import *
from time import monotonic
start=monotonic()
out=ROOT/'runs/selection'
out.mkdir(exist_ok=False)
data=ROOT/'data/carla/g3_scale'
def read(p):return json.loads((ROOT/p).read_text())
train=read('runs/scale_large/result.json')
manifest=(data/'manifest.json').read_bytes()
assert hashlib.sha256(manifest).hexdigest()==read('reports/g3_scale/freeze.json')['manifest']
rows=json.loads(manifest)['frames']
spec=read('reports/g3_scale/lock.json')['models']
models={0:spec['reference'],2700:spec['full'],3600:spec['large'],7200:dict(path='runs/scale_large/last_adapter.pt',hash=train['last_adapter_sha256'])}
names=train['validation_scenes']
assert len(set(names))==20 and set(names)=={r['scene'] for r in rows if r['split']=='val'}
starts=[0,14,28,42,50,7,21,35]
torch.manual_seed(1234)
model,bundle,cfg,meta=load_model()
assert meta['output_sha256']==train['weights_sha256']
old,info=setup(model,next(a for a in CONFIG['arms'] if a['name']=='six'))
del old
model.eval()
for step,s in models.items():
    assert restore_adapter(model,ROOT/s['path'])==s['hash']
    for n in names:
        seq=[r for r in rows if r['scene']==n]
        assert len(seq)==64 and all(r['split']=='val' and r['index']==i for i,r in enumerate(seq))
        clean=[{k:{v:r[k][v] for v in VIEWS} for k in ('files','sha256')} for r in seq]
        windows=[sample_six(model,bundle,data,clean,i) for i in starts]
        np.savez_compressed(out/f'{step}_{n}.npz',windows=windows)
    print('Complete',step,flush=True)
(out/'result.json').write_text(json.dumps(dict(models=models,starts=starts,names=names,seed=1234,
    weights=meta['output_sha256'],manifest=train['manifest_sha256'],elapsed=monotonic()-start,
    peak_allocated=torch.cuda.max_memory_allocated(),status='PASS'),indent=2)+'\n')
