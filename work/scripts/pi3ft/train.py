"""One deterministic pass. Exactly 4000 optimizer updates and 8000 different windows."""
import csv, json, math, os, time
from collections import Counter
from core import ROOT, RUN, DATA, SEED, COUNTS, PAIRS, pin, put, read, sha
from depth_model import build, features, thaw, sample, backward, prediction, torch, np, random, MODEL, pi3x
from safetensors.torch import save_file
STEPS=(500,1000,2000,3000,4000)
TOTAL=STEPS[-1]
SAVE=RUN/'train'
def schedule(split):
    groups=[[(s,i) for s in split if s.startswith('Town')==c for i in range(40)] for c in (False,True)]
    rng=random.Random(SEED)
    for g in groups:rng.shuffle(g)
    out=[]
    for i in range(800):
        block=groups[0][7*i:7*i+7]+groups[1][3*i:3*i+3]
        rng.shuffle(block)
        out.extend(block)
    assert len(out)==len(set(out))==8000 and Counter(Counter(s for s,i in out).values())=={40:200}
    return out
def lr(step):
    if step<=100:return 1.e-5*step/100
    return 1.e-6+4.5e-6*(1+math.cos(math.pi*(step-100)/3900))
def verify_split(which):
    manifest=read(DATA/'manifest.json')
    assert manifest['pairs']==[list(p) for p in PAIRS]
    scenes=manifest['splits'][which]
    assert len(scenes)==sum(COUNTS[which]) and len(set(scenes))==len(scenes)
    for name in scenes:
        folder=DATA/'packs'/name
        assert sha(folder/'ready.json')==manifest['packs'][name]
        info=read(folder/'ready.json')
        assert len(info['frames'])==25 and info['prepare']==sha(ROOT/'work/scripts/pi3ft/prepare.py')
        for p,h in info['frames'].items():assert sha(folder/p)==h
    return scenes
def main():
    start=time.monotonic()
    assert not any((ROOT/f).exists() for f in ['private','runs/vision01','runs/transfer01','data/pi3ft1/av2'])
    assert not any((DATA/'packs'/n).exists() for s in ['test','val'] for n in read(DATA/'manifest.json')['splits'][s])
    order=schedule(verify_split('train'))
    put(SAVE/'order.json',order)
    model=build()
    params=thaw(model)
    opt=torch.optim.AdamW(params,lr=lr(1),betas=(.9,.999),weight_decay=.01,foreach=False)
    put(SAVE/'setup.json',dict(seed=SEED,total=TOTAL,checkpoints=STEPS,lr_max=1e-5,lr_min=1e-6,warmup=100,
         optimizer='AdamW',weight_decay=.01,grad_clip=1.,windows_per_step=2,manifest=sha(DATA/'manifest.json'),
         model=read(MODEL/'verified.json'),data_order=sha(SAVE/'order.json'),torch=str(torch.__version__),
         gpu=torch.cuda.get_device_name(),adapter=sha(pi3x.__file__),params=sum(p.numel() for p in params),
         trainable=[k for k,p in model.named_parameters() if p.requires_grad],
         code={p.name:sha(p) for p in sorted((ROOT/'work/scripts/pi3ft').glob('*.py'))},
         pi3x_tree=sha(ROOT/'upstream/pi3x_control/verified-tree.json')))
    # Check the two view counts against the production adapter before the first update.
    for c in (False,True):
        s=sample(*next(x for x in order if x[0].startswith('Town')==c))
        with torch.no_grad():
            ref=pi3x.predict(model,*s[:3])[0][:len(s[3])]
            pack=features(model,s)
            got=prediction(model.point_head,*pack[:3])[:len(s[3])].cpu().numpy()
            np.testing.assert_allclose(got,ref,rtol=1e-6,atol=1e-6)
            print('adapter',len(ref),abs(got-ref).max(),flush=True)
            del pack,got,ref
    print('starting',len(order),flush=True)
    record=[]
    with (SAVE/'steps.csv').open('x') as f:
        w=csv.writer(f)
        w.writerow(['step','lr','loss1','loss2','norm','elapsed','gpu_peak_bytes'])
        for step in range(1,TOTAL+1):
            opt.zero_grad(set_to_none=True)
            rate=lr(step)
            opt.param_groups[0]['lr']=rate
            batch=order[2*step-2:2*step]
            losses=[]
            for name,i in batch:
                value=backward(model.point_head,features(model,sample(name,i)))
                losses.append(float(value))
            assert all(math.isfinite(v) for v in losses)
            norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
            opt.step()
            w.writerow([step,rate,*losses,norm,round(time.monotonic()-start,3),torch.cuda.max_memory_allocated()])
            if step%10==0:f.flush()
            if step in STEPS:
                torch.cuda.synchronize()
                assert all(torch.isfinite(p).all() for p in params)
                prefix=SAVE/f'step{step:04d}'
                head=prefix.with_suffix('.safetensors')
                resume=prefix.with_suffix('.pt')
                assert not head.exists() and not resume.exists()
                save_file(model.point_head.state_dict(),str(head),metadata={'step':str(step),'base':sha(MODEL/'verified.json')})
                with resume.open('xb') as f2:
                    torch.save(dict(step=step,opt=opt.state_dict(),torch=torch.get_rng_state(),
                         cuda=torch.cuda.get_rng_state(),seed=SEED,order=sha(SAVE/'order.json'),head=sha(head)),f2)
                row=dict(step=step,head=head.name,weights=sha(head),optimizer=sha(resume),
                         seconds=round(time.monotonic()-start,2),peak=torch.cuda.max_memory_allocated())
                put(prefix.with_suffix('.json'),row)
                print(row,flush=True)
                record.append(row)
    put(SAVE/'complete.json',dict(checkpoints=record,steps=TOTAL,windows=len(order),setup=sha(SAVE/'setup.json'),log=sha(SAVE/'steps.csv')))
if __name__=='__main__':main()
