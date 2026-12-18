"""Sealed train-only extension. Fixed native objective, paired optimizer and RNG."""
from time import monotonic
from functools import lru_cache
from g3_controlled_v2 import *
from continuity_metrics import read,sha
import argparse

start=monotonic()
parser=argparse.ArgumentParser()
parser.add_argument('phase',choices=['cache','A','B'])
phase=parser.parse_args().phase
out=ROOT/'runs'/('five_'+phase)
out.mkdir(exist_ok=False)
reports=ROOT/'reports/g3_five'
freeze=read(reports/'freeze.json')
original=read('reports/g3_scale/freeze.json')
first=read('reports/g3_selection/temporal/train.json')
root=ROOT/'data/carla/g3_five'
assert sha(root/'manifest.json')==freeze['manifest']
assert sha(root.parent/'g3_scale/manifest.json')==freeze['base']==original['manifest']
old=sorted(n for n,r in original['routes'].items() if r['split']=='train')
val=sorted(n for n,r in original['routes'].items() if r['split']=='val')
extra=sorted(freeze['routes'])
assert (len(old),len(val),len(extra),len(set(old+val+extra)))==(180,20,720,920)
torch.manual_seed(1234)
model,bundle,_,meta=load_model()
assert meta['output_sha256']==first['weights']
previous,info=setup(model,six)
del previous
model.eval()
target=root.parent/'encoded_gcd_six'/freeze['manifest'][:16]
def save(p,r):
    p.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
if phase=='cache':
    target.mkdir(exist_ok=False)
    rows=read(root/'manifest.json')['frames']
    files={}
    for i in range(0,len(rows),64):
        seq=rows[i:i+64]
        n=seq[0]['scene']
        assert n in extra and all(r['scene']==n and r['split']=='train' for r in seq)
        encoded=encode_scene(model,bundle,root,seq)
        assert all(torch.isfinite(v).all() for v in [encoded['target_latent'],*encoded['features'].values()])
        p=target/f'{n}.pt'
        torch.save(encoded,p)
        files[p.name]=sha(p)
    assert len(files)==720
    save(out/'result.json',dict(status='PASS',files=files,manifest=freeze['manifest'],
         weights=first['weights'],elapsed=monotonic()-start,peak=torch.cuda.max_memory_allocated()))
    raise SystemExit(0)

model.conditioner.cpu()
model.first_stage_model.cpu()
model.lpips.cpu()
gc.collect()
torch.cuda.empty_cache()
checkpoint=ROOT/'runs/temporal_ab/A_9000.pt'
assert restore_adapter(model,checkpoint)==first['arms']['A']['hash']
params=[p for p in model.parameters() if p.requires_grad]
assert sum(p.numel() for p in params)==first['trainable']
frozen=[(p,p._version) for p in model.parameters() if not p.requires_grad]
cfg=ROOT/'upstream/gcd/gcd-model/configs/train_pardom_rgb.yaml'
assert sha(cfg)==first['config']
loss_fn=instantiate_from_config(OmegaConf.load(cfg).model.params.loss_fn_config)
cache=read('runs/five_cache/result.json')
assert cache['status']=='PASS' and cache['manifest']==freeze['manifest']
seal=read('reports/g3_scale/cache_seal.json')
assert seal['manifest']==freeze['base']
paths={}
for n in old+val+extra:
    folder=target if n in extra else target.parent/freeze['base'][:16]
    p=folder/f'{n}.pt'
    assert sha(p)==(cache if n in extra else seal)['files'][p.name]
    paths[n]=p

@lru_cache(maxsize=40)
def load(n):
    item=torch.load(paths[n],map_location='cpu',weights_only=True)
    assert item['scene']==n and item['split']==('val' if n in val else 'train')
    return item

starts=[0,14,28,42,50]
names=old if phase=='A' else old+extra
keys=[(n,i) for n in names for i in starts]
rng=np.random.RandomState(1234)
schedule=[keys[i] for _ in range(9000//len(keys)) for i in rng.permutation(len(keys))]
assert len(schedule)==9000 and not set(names)&set(val)
save(out/'schedule.json',schedule)
torch.manual_seed(1234)
np.random.seed(1234)
optimizer=torch.optim.Adam(params,lr=first['lr'])
scaler=torch.amp.GradScaler('cuda',init_scale=128.)
stream=hashlib.sha256()
def objective(n,i,j,train):
    f,z=window(load(n),i)
    if train:z=z.detach().requires_grad_(True)
    with torch.autocast('cuda',dtype=torch.float16):
        c=model.six_fusion(f)
        if train:
            c={k:v*torch.bernoulli(torch.full((len(v),)+(1,)*(v.ndim-1),.9,device=v.device))
               if k in ('concat','crossattn') else v for k,v in c.items()}
        batch=dict(num_video_frames=14,image_only_indicator=torch.zeros(1,14,device='cuda'),global_step=j)
        return loss_fn._forward(model.model,model.denoiser,c,z,batch).mean()

@torch.no_grad()
def probes():
    model.eval()
    result={}
    with torch.random.fork_rng(devices=[0]):
        for label,nameset in [('old',old[::9]),('new',extra[::36]),('val',val)]:
            torch.manual_seed(4321)
            scores=[objective(n,i,0,False).item() for n in nameset for i in starts]
            assert len(scores)==100 and np.isfinite(scores).all()
            result[label]=float(np.mean(scores))
    model.model.train()
    model.six_fusion.train()
    return result

metrics={9000:probes()}
digests={}
curve=[]
for j,(n,i) in enumerate(schedule,9001):
    optimizer.zero_grad(set_to_none=True)
    loss=objective(n,i,j,True)
    assert torch.isfinite(loss)
    stream.update(torch.get_rng_state().numpy().tobytes())
    stream.update(torch.cuda.get_rng_state().numpy().tobytes())
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
    assert norm>0
    scaler.step(optimizer)
    scaler.update()
    assert all(p._version==v for p,v in frozen)
    curve.append([j,loss.item(),norm])
    if j in (13500,18000):
        digests[j]=save_adapter(model,out/f'{j}.pt')
        metrics[j]=probes()
        save(out/'curve.json',curve)
        save(out/'probes.json',metrics)
assert digests[18000]!=first['arms']['A']['hash']
result=dict(status='PASS',arm=phase,start=first['arms']['A']['hash'],trainable=first['trainable'],
    scenes=len(names),steps=len(curve),seed=1234,lr=first['lr'],loss_config=first['config'],rng=stream.hexdigest(),
    schedule=sha(out/'schedule.json'),probes=metrics,adapters=digests,elapsed=monotonic()-start,
    peak=torch.cuda.max_memory_allocated())
if phase=='B':
    a=read('runs/five_A/result.json')
    assert result['rng']==a['rng'] and a['start']==result['start']
    assert all(abs(x-a['probes']['9000'][k])<1e-5 for k,x in metrics[9000].items())
save(out/'result.json',result)
