"""Frozen validation replay. No Follow files, previous predictions or training."""
import argparse
from time import monotonic
from g3_controlled_v2 import *

start = monotonic()
old_dir = ROOT/'runs/selection'
parser = argparse.ArgumentParser()
mode = parser.add_mutually_exclusive_group()
mode.add_argument('--diagnostic',choices=['mid','sides','axis'])
mode.add_argument('--mirror',action='store_true')
mode.add_argument('--five',action='store_true')
mode.add_argument('--temporal',action='store_true')
mode.add_argument('--paired',action='store_true')
args = parser.parse_args()
mirror = args.mirror
out = ROOT/('runs/continuity_mirror' if mirror else 'runs/continuity')
if args.paired:
    out = ROOT/'runs/final_pairs'
if args.five:
    out = ROOT/'runs/five_replay'
if args.temporal:
    out = ROOT/'runs/temporal_replay'
if args.diagnostic:
    out = ROOT/'runs'/('diag_'+args.diagnostic)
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

if args.diagnostic:
    from continuity_metrics import read,sha
    spec = read('work/configs/g3_diagnostic.json')
    hashes = read('reports/g3_selection/paired/hashes.json')
    base = ROOT/'runs/temporal_ab/A_9000.pt'
    base_hash = read('reports/g3_selection/temporal/train.json')['arms']['A']['hash']
    assert restore_adapter(model,base)==base_hash
    assert VIEWS==spec['views'] and model.six_fusion.crossview is None
    result = dict(names=names,starts=ref['starts'][:5],seeds=spec['seeds'],weights=ref['weights'],
                  manifest=ref['manifest'],baseline=base_hash,arms={},noise={})
    banks = {}
    for seed in spec['seeds']:
        path = Path(f'runs/final_pairs/{seed}.npy')
        result['noise'][seed] = sha(path)
        assert result['noise'][seed]==hashes[str(path)]
        banks[seed] = torch.from_numpy(np.load(path)).cuda()
        assert tuple(banks[seed].shape)==(14,4,32,48)
    bank = banks[1234]
    first = np.load(f'runs/temporal_replay/A_1234_{names[0]}.npz')['windows'][0]
    assert np.array_equal(render(names[0],np.arange(14),np.arange(14)),first)
    result['full_control'] = 'exact'
    for arm in spec['jobs'][args.diagnostic]:
        digest = base_hash
        if arm in ('A13','B13'):
            record = read(f'reports/g3_five/{arm[0]}.json')
            digest = record['adapters']['13500']
            assert record['start']==base_hash and restore_adapter(model,ROOT/f'runs/five_{arm[0]}/13500.pt')==digest
        views = spec['active'][arm]
        model.six_fusion.views = views
        # An inactive feature perturbation must leave both fused tensors unchanged.
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            f = {k:(v[:14] if k=='vector' else v[:,:14]).cuda() for k,v in features[names[0]].items()}
            expected = model.six_fusion(f)
            missing = sorted(set(range(6))-set(views))
            if missing:
                for k in ('concat','crossattn'):
                    f[k][missing] = 7.5
                actual = model.six_fusion(f)
                assert all(torch.equal(expected[k],actual[k]) for k in expected)
                model.six_fusion.views = list(range(6))
                unmasked = model.six_fusion(f)
                assert all(not torch.equal(expected[k],unmasked[k]) for k in ('concat','crossattn'))
                model.six_fusion.views = views
        result['arms'][arm] = dict(hash=digest,views=views,masked_perturbation='PASS' if missing else 'N/A')
        for seed,bank in banks.items():
            for n in names:
                windows = [render(n,np.arange(i,i+14),np.arange(14)) for i in result['starts']]
                np.savez(out/f'{arm}_{seed}_{n}.npz',windows=windows)
    result.update(status='PASS',elapsed=monotonic()-start,peak=torch.cuda.max_memory_allocated())
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    raise SystemExit(0)

if args.temporal or args.five:
    train = ROOT/'runs/temporal_ab'
    ab = json.loads((train/'result.json').read_text())
    assert ab['status']=='PASS' and ab['weights']==ref['weights']
    start_hash = ab['arms']['A']['hash']
    paired = ROOT/'runs/final_pairs'
    hashes = json.loads((ROOT/'reports/g3_selection/paired/hashes.json').read_text())
    seeds = [1234,2345,3456]
    for arm in ('A','B'):
        path = train/f'{arm}_9000.pt'
        if args.five:
            folder = ROOT/f'runs/five_{arm}'
            record = json.loads((folder/'result.json').read_text())
            assert record['status']=='PASS' and record['steps']==9000
            assert record['start']==start_hash
            ab['arms'][arm]['hash'] = record['adapters']['18000']
            path = folder/'18000.pt'
        assert restore_adapter(model,path)==ab['arms'][arm]['hash']
        for seed in seeds:
            path = paired/f'{seed}.npy'
            assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[str(path.relative_to(ROOT))]
            bank = torch.from_numpy(np.load(path)).cuda()
            assert tuple(bank.shape)==(14,4,32,48)
            for n in names:
                windows = [render(n,np.arange(i,i+14),np.arange(14)) for i in ref['starts'][:5]]
                np.savez(out/f'{arm}_{seed}_{n}.npz',windows=windows)
    (out/'result.json').write_text(json.dumps(dict(names=names,seeds=seeds,starts=ref['starts'][:5],
        adapters={k:v['hash'] for k,v in ab['arms'].items()},elapsed=monotonic()-start,
        peak=torch.cuda.max_memory_allocated(),status='PASS'),indent=2)+'\n')
    raise SystemExit(0)

if args.paired:
    hashes = json.loads((ROOT/'reports/g3_selection/continuity/hashes.json').read_text())
    spec = ref['models']['7200']
    assert restore_adapter(model,ROOT/spec['path'])==spec['hash']
    seeds = [1234,2345,3456]
    orders = {}
    for j,i in enumerate(ref['starts'][:5]):
        offset = 14*j-i
        assert offset==(6 if j==4 else 0)
        for sign,idx in [('F',np.arange(14)),('R',np.arange(13,-1,-1))]:
            orders[sign+str(j)] = np.roll(idx,offset).tolist()
            assert orders[sign+str(j)][offset]==idx[0]
    orders['raw4'] = list(range(14))
    for seed in seeds:
        if seed!=1234:
            torch.manual_seed(seed)
            torch.randn_like(torch.empty((14,3,256,384),device='cuda'))
            bank = torch.randn((14,4,32,48),device='cuda')
        else:
            assert np.array_equal(bank.cpu().numpy(),np.load(ROOT/'runs/continuity_mirror/noise.npy'))
        np.save(out/f'{seed}.npy',bank[:14].cpu().numpy())
        for n in names:
            cached = {}
            if seed==1234:
                a = old_dir/f'7200_{n}.npz'
                b = ROOT/'runs/continuity_mirror'/a.name
                for path in (a,b):
                    assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[str(path.relative_to(ROOT))]
                original = np.load(a)['windows']
                mirrored = np.load(b)['mirror']
                cached.update({f'F{j}':original[j] for j in range(4)})
                cached.update(raw4=original[4],R1=mirrored[1],R3=mirrored[3],F4=mirrored[4])
                if n==names[0]:
                    assert np.array_equal(render(n,np.arange(14),orders['F0']),original[0])
            extra = {}
            for key,idx in orders.items():
                if key not in cached:
                    i = ref['starts'][int(key[-1])]
                    extra[key] = render(n,np.arange(i,i+14),idx)
            np.savez(out/f'{seed}_{n}.npz',**extra)
    (out/'result.json').write_text(json.dumps(dict(seeds=seeds,names=names,orders=orders,
        model=spec,weights=ref['weights'],manifest=ref['manifest'],elapsed=monotonic()-start,
        peak=torch.cuda.max_memory_allocated(),status='PASS'),indent=2)+'\n')
    raise SystemExit(0)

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
