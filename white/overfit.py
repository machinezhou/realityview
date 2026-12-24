"""Stage 02 memorization test. Diagnostic latent fits are never inference inputs."""
from pathlib import Path
import sys,time,random,math
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from fit import loss,check
from fit_data import Clips,read,sha,to_device,pair
from gen_trial import model,save,structure
from fit_review import write_video

SEED=4127
ROOT=Path('runs/gen02')
EVENT='straight'


def inputs(out):
    cfg=read(ROOT/'config.json')
    for name in ('fit','fit_data','generator','temporal','gen_trial'):
        p='white/'+name+'.py'
        assert sha(Path(p))==cfg['source'][p]
    clip=next(c for c in cfg['clips'] if c['event']==EVENT and c['variant']==0)
    stream=Clips([clip])
    manifest=read(pair(EVENT)/'manifest.json')
    assert sha(pair(EVENT)/'manifest.json')==clip['geometry']
    src=Path(clip['source'])
    extra={}
    for t,record in enumerate(clip['frames']):
        assert sha(src/f'{t:03}.json')==record[2]
        for key,h in record[3].items():
            assert sha(src/f'{t:03}_{key}')==h
        assert sha(pair(EVENT)/'input'/f'{t:03}.npz')==manifest['frames'][t]['geometry']
    batches=[]
    for j in range(25):
        inp,target=stream[j]
        sem=[]
        for i in range(j*4,j*4+4):
            path=Path(f'runs/visibility02/{EVENT}/{i:03}.npz')
            extra[str(path)]=sha(path)
            with np.load(path) as f:sem.append(f['semantic'])
        batches.append((inp,target,torch.from_numpy(np.stack(sem))))
    save(out/'config.json',dict(seed=SEED,clip=clip,rig=cfg['rig'],labels=extra,
         light=sha(Path('runs/light_eval01/straight.json')),torch=torch.__version__,
         gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
         source={str(p):sha(p) for p in Path('white').glob('*.py')}))
    return batches,cfg['rig']


def device(batch,one=False):
    inp,target,sem=batch
    cut=slice(1,2) if one else slice(None)
    return (to_device([v[cut] for v in inp]),[v[cut].cuda() for v in target],sem[cut].cuda())


def truth(target):
    return target[0].permute(0,3,1,2)/255.


def objective(pred,target,sem,rgb_only):
    if rgb_only:
        return (pred[0]-truth(target)).abs().mean()
    if len(sem)==1:
        # A single image has no temporal term. Preserve the remaining fit.loss terms.
        rgb,aux,_,grid,valid=pred
        duplicated=(rgb.expand(2,-1,-1,-1),aux.expand(2,-1,-1,-1),None,
              grid.expand(2,-1,-1,-1),torch.zeros_like(valid).expand(2,-1,-1))
        base=loss(duplicated,[a.expand(2,*a.shape[1:]) for a in target])[0]
    else:
        base=loss(pred,target)[0]
    return base+.1*structure(pred[0],target[0],sem)


def metrics(rgb,gt):
    # Per frame. Edge ratios use the same GT mask and signed orientation.
    a=rgb.mean(1).diff(dim=2)*255
    b=gt.mean(1).diff(dim=2)*255
    strong=b.abs()>20
    def flat(x):return x.flatten(1).mean(1)
    return torch.stack([flat((rgb-gt).abs())*255,flat((a-b).abs()),
        flat(a*b.sign()*strong)/flat(b.abs()*strong).clamp_min(1e-6),
        flat(a.abs())/flat(b.abs()).clamp_min(1e-6),
        flat(((b.abs()<5)&(a.abs()>20)).float())*1e6],1)


def pixels(rgb):
    return (rgb*255).round().byte().permute(0,2,3,1).cpu().numpy()


@torch.no_grad()
def evaluate(net,data,kind,folder,tag,render=False,reset=False):
    history=None
    rows=[]
    first=0 if kind=='video' else (41 if kind in ('one','rgb') else 40)
    if render and len(data)>1:
        video=write_video(folder,tag,'2560x720')
    net.eval()
    for batch in data:
        x,target,sem=batch if len(data)==1 else device(batch)
        with torch.autocast('cuda',torch.bfloat16):
            if reset:
                rgb=torch.cat([net([u[i:i+1] for u in x])[0] for i in range(len(sem))])
            else:
                rgb,_,history,_,_=net(x,history)
        gt=truth(target)
        start=first+len(rows)
        rows.extend(metrics(rgb,gt).tolist())
        if start<=41<start+len(rgb):
            Image.fromarray(pixels(rgb)[41-start]).save(folder/(tag+'.png'))
        if render:
            frames=pixels(torch.cat([gt,rgb],3))
            if len(data)>1:video.stdin.write(frames.tobytes())
            if len(data)==1 or start in (0,40,80,96):
                for i,frame in enumerate(frames):
                    Image.fromarray(frame).save(folder/f'{tag}_{start+i:03}.png')
    if render and len(data)>1:
        video.stdin.close()
        assert video.wait()==0
    net.train()
    return dict(mean=np.mean(rows,0).tolist(),anchor=rows[41-first],frames=rows)


def train(out,batches,rig,kind,minimum):
    folder=out/kind
    folder.mkdir()
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    net=model(rig,'full')
    one=kind in ('one','rgb')
    data=batches if kind=='video' else [device(batches[10],one)]
    if not one:check(net,device(batches[10])[0])
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01,fused=True)
    start=time.monotonic()
    history=[]
    order=[]
    scores={}
    best=float('inf')
    stop='cap'
    maxsteps=minimum*2
    # Cosine warmdown, followed by a fixed nonzero LR until plateau or hard cap.
    with (folder/'curve.csv').open('x') as log:
        print('step,clip,lr,loss,mae,grad,seconds',file=log)
        for step in range(1,maxsteps+1):
            lr=3e-5+2.7e-4*(1+math.cos(math.pi*min(1,step/minimum)))/2
            lr*=min(1,.1+.9*step/100)
            opt.param_groups[0]['lr']=lr
            if not order:
                order=list(range(len(data)))
                random.shuffle(order)
            j=order.pop()
            x,target,sem=data[j] if len(data)==1 else device(data[j])
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',torch.bfloat16):
                pred=net(x)
            val=objective(pred,target,sem,kind=='rgb')
            val.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            mae=(pred[0].detach()-truth(target)).abs().mean()*255
            print(step,j,lr,float(val.detach()),float(mae),float(norm),round(time.monotonic()-start,3),
                  sep=',',file=log)
            del x,target,sem,pred,val
            if step%500==0 or step==1300:
                log.flush()
                result=evaluate(net,data,kind,folder,f'step{step}')
                scores[step]=result
                save(folder/'scores.json',scores)
                # Track both MAE and gradient error, not total loss alone.
                metric=sum(result['mean'][:2])
                if metric<best:
                    best=metric
                    beststep=step
                if step%500==0:
                    history.append(best)
                    if step>=minimum+1500 and history[-1]>=.99*history[-4]:
                        stop='plateau'
                        break
    torch.save(net.state_dict(),folder/'final.pt')
    final=evaluate(net,data,kind,folder,'final',True)
    save(folder/'final.json',final)
    if not one:
        save(folder/'reset.json',evaluate(net,data,kind,folder,'reset',True,True))
    save(folder/'result.json',dict(steps=step,stop=stop,beststep=beststep,
        duration=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),
        weights=sha(folder/'final.pt')))
    if kind=='one':
        latent_test(net,data[0],folder)


def latent_test(net,batch,folder):
    # Offline upper bound only. Optimize decoder inputs, never alter network parameters.
    x,target,sem=batch
    net.eval().requires_grad_(False)
    cache={}
    def capture(m,inputs,output):
        cache['d']=inputs[0].detach().float()
    handle=net.rgb.register_forward_hook(capture)
    with torch.no_grad():
        net(x)
    handle.remove()
    gt=truth(target)
    stats={}
    for stage in ('decoder','last'):
        if stage=='decoder':
            z=cache['d']
            module=net.rgb
        else:
            a=net.rgb.up(cache['d'])
            z=net.rgb.out[:2](a+net.rgb.body(a))
            module=net.rgb.out[2:]
        z=torch.nn.Parameter(z.detach().clone())
        opt=torch.optim.Adam([z],lr=.04)
        trace={}
        for i in range(1001):
            opt.zero_grad(set_to_none=True)
            rgb=module(z).sigmoid()
            if i in (0,100,500,1000):
                trace[i]=metrics(rgb.detach(),gt)[0].tolist()
            if i==1000:break
            (rgb-gt).abs().mean().backward()
            opt.step()
        Image.fromarray(pixels(rgb.detach())[0]).save(folder/(stage+'.png'))
        stats[stage]=trace
    save(folder/'oracle.json',stats)


if __name__=='__main__':
    torch.set_num_threads(2)
    out=Path(sys.argv[1])
    batches,rig=inputs(out)
    for name,minimum in [('one',3000),('four',4000),('video',8500),('rgb',3000)]:
        train(out,batches,rig,name,minimum)
