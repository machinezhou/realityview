"""Frozen validation replay. No Follow files, previous predictions or training."""
import argparse
from time import monotonic
from g3_controlled_v2 import *

start = monotonic()
old_dir = ROOT/'runs/selection'
parser = argparse.ArgumentParser()
parser.add_argument('--mirror',action='store_true')
mirror = parser.parse_args().mirror
out = ROOT/('runs/continuity_mirror' if mirror else 'runs/continuity')
out.mkdir(exist_ok=False)
ref = json.loads((old_dir/'result.json').read_text())
data = ROOT/'data/carla/g3_scale'
manifest = (data/'manifest.json').read_bytes()
assert hashlib.sha256(manifest).hexdigest() == ref['manifest']['data/carla/g3_scale']
rows = json.loads(manifest)['frames']
names = ref['names']
assert len(names)==20 and set(names)=={r['scene'] for r in rows if r['split']=='val'}
assert ref['starts']==[0,14,28,42,50,7,21,35] and ref['seed']==1234
torch.manual_seed(ref['seed'])
model,bundle,_,meta = load_model()
assert meta['output_sha256']==ref['weights']
original,info = setup(model,six)
del original
model.eval()
features,front = {},{}
for n in names:
    seq = [r for r in rows if r['scene']==n]
    assert len(seq)==64 and all(r['split']=='val' and r['index']==i for i,r in enumerate(seq))
    clean = [{k:{v:r[k][v] for v in VIEWS} for k in ('files','sha256')} for r in seq]
    features[n] = encode_inputs(model,bundle,data,clean,0,64)
    front[n] = load_rgb(data,clean,'front')
model.conditioner.cpu()
torch.cuda.empty_cache()
# Match the RNG consumption of the original input augmentation.
condition_batch(front[names[0]][:14],0,0,bundle)
bank = torch.cat([torch.randn((t,4,32,48),device='cuda') for t in (14,50)])
np.save(out/'noise.npy',bank.cpu().numpy())

def render(n,frames,noise=None):
    t = len(frames)
    guider = model.sampler.guider
    guider.num_frames = model.en_and_decode_n_samples_a_time = t
    guider.scale = torch.linspace(guider.min_scale,guider.max_scale,t).unsqueeze(0)
    batch = condition_batch(front[n][frames],0,0,bundle)
    inputs = {k:(v[frames] if k=='vector' else v[:,frames]).cuda()
              for k,v in features[n].items()}
    z = bank[frames if noise is None else noise]
    saved = model.conditioner.get_unconditional_conditioning
    try:
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            c = model.six_fusion(inputs)
            uc = {k:v if k=='vector' else torch.zeros_like(v) for k,v in c.items()}
            model.conditioner.get_unconditional_conditioning = lambda *args,**kwargs:(c,uc)
            x = model.sample_video(batch,enter_ema=False,initial_noise=z)['sampled_video']
    finally:
        model.conditioner.get_unconditional_conditioning = saved
    assert len(x)==t and torch.isfinite(x).all()
    return (x.permute(0,2,3,1).float().cpu().numpy()*255).round().clip(0,255).astype('uint8')

checks = {}
for step in ('7200','2700','0'):
    spec = ref['models'][step]
    assert restore_adapter(model,ROOT/spec['path'])==spec['hash']
    for n in names:
        first = np.load(old_dir/f'{step}_{n}.npz')['windows'][0]
        if n==names[0]:
            diff = np.abs(render(n,np.arange(14)).astype(float)-first).mean()/255
            print('First replay MAE',step,diff,flush=True)
            checks[step] = diff
            assert diff < .001
        if mirror:
            # Reuse unchanged even windows. Last window contributes from local
            # frame 6, so rotate its noise to align the actual cut at 55/56.
            windows = np.load(old_dir/f'{step}_{n}.npz')['windows'][:5].copy()
            for j in (1,3,4):
                i = ref['starts'][j]
                idx = np.arange(13,-1,-1) if j!=4 else np.roll(np.arange(14),6)
                windows[j] = render(n,np.arange(i,i+14),idx)
            np.savez(out/f'{step}_{n}.npz',mirror=windows)
            continue
        long = [render(n,np.arange(i,i+22)) for i in (0,21,42)]
        short = [first]+[render(n,np.arange(i,i+14)) for i in ref['starts'][1:5]]
        extra = {}
        if step=='7200':
            # Same input and noise twice at different positions. Replace only
            # surrounding features in context control, retaining noise 7..20.
            repeat = np.tile(np.arange(7,14),2)
            extra['position'] = render(n,repeat)
            extra['context'] = render(n,repeat,np.arange(7,21))
            extra['shift'] = [render(n,np.arange(i,i+14)) for i in (7,21,35)]
        np.savez(out/f'{step}_{n}.npz',short=short,long=long,**extra)
    print('Complete',step,flush=True)
(out/'result.json').write_text(json.dumps(dict(reference=ref,first_mae=checks,
    noise_sha256=hashlib.sha256((out/'noise.npy').read_bytes()).hexdigest(),
    elapsed=monotonic()-start,peak=torch.cuda.max_memory_allocated(),status='PASS'),indent=2)+'\n')
