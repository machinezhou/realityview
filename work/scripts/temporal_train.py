"""Stage 1 only. Same trained adapter, exposure, diffusion RNG and optimizer per arm."""
from time import monotonic
from g3_controlled_v2 import *
from continuity_metrics import read, sha

start = monotonic()
out = ROOT/'runs/temporal_ab'
out.mkdir(exist_ok=False)
prior = read('runs/scale_large/result.json')
ref = read('runs/final_pairs/result.json')
freeze = read('reports/g3_scale/freeze.json')
seal = read('reports/g3_scale/cache_seal.json')
assert seal['manifest']==freeze['manifest']==sha('data/carla/g3_scale/manifest.json')
assert prior['steps_completed']==7200 and ref['model']['hash']==prior['last_adapter_sha256']
cache = ROOT/'data/carla/encoded_gcd_six'/seal['manifest'][:16]
encoded = {}
for n,route in sorted(freeze['routes'].items()):
    if route['split']!='train':
        continue
    path = cache/f'{n}.pt'
    assert sha(path)==seal['files'][path.name]
    item = torch.load(path,map_location='cpu',weights_only=True)
    assert item['scene']==n and item['split']=='train'
    encoded[n] = item
assert len(encoded)==180 and not set(encoded).intersection(ref['names'])
keys = [(n,i) for n in encoded for i in (0,14,28,42,50)]
rng = np.random.RandomState(1234)
schedule = [keys[i] for _ in range(2) for i in rng.permutation(len(keys))]
(out/'schedule.json').write_text(json.dumps(schedule)+'\n')
torch.manual_seed(1234)
model,_,_,meta = load_model()
assert meta['output_sha256']==ref['weights']
old,info = setup(model,six)
del old
model.conditioner.cpu()
model.first_stage_model.cpu()
model.lpips.cpu()
gc.collect()
torch.cuda.empty_cache()
model.model.train()
model.six_fusion.train()
params = [p for p in model.parameters() if p.requires_grad]
assert sum(p.numel() for p in params)==prior['combined_trainable_parameters']
cfg = ROOT/'upstream/gcd/gcd-model/configs/train_pardom_rgb.yaml'
loss_fn = instantiate_from_config(OmegaConf.load(cfg).model.params.loss_fn_config)
assert loss_fn.harmonize_sigmas

def reset():
    model.zero_grad(set_to_none=True)
    assert restore_adapter(model,ROOT/ref['model']['path'])==ref['model']['hash']
    torch.manual_seed(1234)
    np.random.seed(1234)

def terms(key,step):
    n,i = key
    f,z = window(encoded[n],i)
    z = z.detach().requires_grad_(True)
    batch = dict(num_video_frames=14,image_only_indicator=torch.zeros(1,14,device='cuda'),global_step=step)
    captured = []
    def predict(net,x,sigma,c,**kwargs):
        y = model.denoiser(net,x,sigma,c,**kwargs)
        captured.append((y,sigma))
        return y
    with torch.autocast('cuda',dtype=torch.float16):
        c = model.six_fusion(f)
        c = {k:v*torch.bernoulli(torch.full((len(v),)+(1,)*(v.ndim-1),.9,device=v.device))
             if k in ('concat','crossattn') else v for k,v in c.items()}
        base = loss_fn._forward(model.model,predict,c,z,batch).mean()
    (y,sigma), = captured
    assert len(y)==14 and torch.all(sigma==sigma[0])
    residual = y.float()-z.detach()
    aux = loss_fn.loss_weighting(sigma[:1]).mean()*residual.diff(dim=0).square().mean()
    assert torch.isfinite(base) and torch.isfinite(aux)
    return base,aux,sigma[0].item()

# Separate matched backwards support the backbone's checkpointed activations.
reset()
calibration = []
for j,key in enumerate(schedule[:12]):
    norms = []
    for k in (0,1):
        torch.manual_seed(10000+j)
        model.zero_grad(set_to_none=True)
        values = terms(key,7201+j)
        (values[k]*128).backward()
        norm = torch.nn.utils.clip_grad_norm_(params,float('inf'),error_if_nonfinite=True).item()/128
        assert norm>0
        norms.append(norm)
        if k==0:
            sigma = values[2]
        assert sigma==values[2]
        del values
    calibration.append(dict(key=key,sigma=sigma,base=norms[0],aux=norms[1]))
ratios = np.array([r['aux']/r['base'] for r in calibration])
coef = float(.1/np.median(ratios))
assert np.isfinite(coef) and coef>0
result = dict(calibration=calibration,coefficient=coef,seed=1234,lr=prior['lr'],steps=len(schedule),
              schedule=sha(out/'schedule.json'),start=ref['model'],weights=ref['weights'],
              cache_seal=sha('reports/g3_scale/cache_seal.json'),config=sha(cfg),manifest=seal['manifest'],
              trainable=prior['combined_trainable_parameters'],arms={})
(out/'lock.json').write_text(json.dumps(result,indent=2)+'\n')

for arm in ('A','B'):
    reset()
    optimizer = torch.optim.Adam(params,lr=prior['lr'])
    scaler = torch.amp.GradScaler('cuda',init_scale=128.)
    versions = [(p,p._version) for p in model.parameters() if not p.requires_grad]
    curve = []
    stream = hashlib.sha256()
    for j,key in enumerate(schedule,7201):
        optimizer.zero_grad(set_to_none=True)
        base,aux,sigma = terms(key,j)
        stream.update(torch.get_rng_state().numpy().tobytes())
        stream.update(torch.cuda.get_rng_state().numpy().tobytes())
        loss = base if arm=='A' else base+coef*aux
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
        assert norm>0
        scaler.step(optimizer)
        scaler.update()
        assert all(p._version==v for p,v in versions)
        curve.append([j,base.item(),aux.item(),sigma,norm])
        if j%900==0:
            (out/f'{arm}_curve.json').write_text(json.dumps(curve)+'\n')
            digest = save_adapter(model,out/f'{arm}_{j}.pt')
    assert digest!=ref['model']['hash']
    result['arms'][arm] = dict(hash=digest,rng=stream.hexdigest(),first=curve[0],
        epochs=[np.mean(curve[i:i+900],axis=0).tolist() for i in (0,900)])
    del optimizer,scaler,base,aux,loss
a,b = result['arms'].values()
assert a['rng']==b['rng'] and a['hash']!=b['hash'] and np.allclose(a['first'][:4],b['first'][:4])
result.update(status='PASS',elapsed=monotonic()-start,peak=torch.cuda.max_memory_allocated())
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
