"""Offline paired feature intervention only. No change to network.forward, no gradient, no test access."""
import sys, subprocess, time, json, math
from pathlib import Path
sys.path.insert(0,str(Path('white/diagnostics').resolve()))
import numpy as np, torch
from torch.nn import functional as F
import trace_layers as tl
from trace_inputs import load,batch,read,sha,CASES,DEPTH
from temporal import sample
TAGS=['normal','coords','fine','coarse','both','full','shift']
def save(p,a):
    with (out/p).open('x') as f:json.dump(a,f,indent=1,allow_nan=False)
def stack(items):return tuple(map(torch.stack,zip(*items)))
def take(f,k):
    return f.gather(1,k[:,None,None].expand(-1,1,f.shape[2],-1,-1)).squeeze(1)
def onecam(z,uv,vis):
    use=vis & ((z>0)&(z<60))[:,None]
    k=uv.square().sum(-1).masked_fill(~use,torch.inf).argmin(1)
    here=use.any(1)
    assert (use.gather(1,k[:,None]).squeeze(1)==here).all()
    return k,here,use
def select(features,uv,k,opposite=False):
    grid=uv
    if opposite:
        grid=uv.clone()
        grid[...,0]-=torch.where(grid[...,0]>0,8/320,-8/320)
    n,v,c,h,w=features.shape
    dst=sample(features.reshape(n*v,c,h,w),grid.flatten(0,1))
    return take(dst.reshape(n,v,c,*uv.shape[2:4]),k)
def observed(high,grid,mass):
    return sum(sample(high[:,i],grid[:,i])*mass[:,i:i+1].to(high.dtype) for i in range(4))
def mix(f,src,valid,mass=None):
    if mass is not None:src=src*mass[:,None].to(src.dtype)
    return torch.where(valid[:,None],src,f)
def body(net,fuse_in,x,history):
    # Replay from the recorded input of the coarse fusion block, including its own history.
    h=net.fuse(fuse_in)
    offset=x[5]/net.xy.new_tensor([640,360])[None,:,None,None]
    valid=(x[6][:,3]&2)>0
    warped=[]
    for i,cur in enumerate(h.split(1)):
        prev=torch.zeros_like(cur) if history is None else net.warp_history(history,offset[i:i+1],valid[i:i+1])
        r,u=net.gates(torch.cat([cur,prev],1)).sigmoid().chunk(2,1)
        proposal=net.update(torch.cat([cur,r*prev],1)).tanh()
        history=u*prev+(1-u)*proposal
        warped.append(history)
    skip=torch.cat([h,torch.cat(warped)],1)
    mid=net.middle(skip)
    def join(a,b):return torch.cat([F.interpolate(a,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1)
    d=net.up16(join(net.deep(mid),mid))
    return net.up8(join(d,skip)),history
def tail(net,near,d,detail):
    fine=net.refine(near,d,detail)
    h=net.up4(torch.cat([F.interpolate(d,size=fine.shape[-2:],mode='bilinear',align_corners=False),fine],1))
    return net.rgb(h).float().sigmoid()*255
def oracle(net,cap,x,refs,hist,y):
    z,uv,vis,cz,cuv,cv=refs
    n=len(z)
    k,ok,use=onecam(z,uv,vis)
    ck,cok,cuse=onecam(cz,cuv,cv)
    old=cap['coarse_input']
    w=net.width
    high=cap['high']
    low=cap['low'].reshape(n,4,w,160,160)
    mass=cap['mass']
    total=mass.sum(1)
    coarse_total=cap['coarse_weights'].sum(1)
    # Control replay uses original observations, grid and weights. Histories do not cross over.
    d0,hist['control']=body(net,old,x,hist['control'])
    detail0=observed(high,cap['grid'],mass)
    ctrl=tail(net,cap['near'],d0,detail0)
    delta=(ctrl-y).abs().max()
    assert delta<.01,('identity',delta.item())
    cgrid=torch.where(use[...,None],uv,cap['grid'])
    dcoord=observed(high,cgrid,mass)
    fs=select(high,uv,k)
    fact=mix(cap['detail'],fs,ok,total)
    full=mix(cap['detail'],fs,ok)
    bad=mix(cap['detail'],select(high,uv,k,True),ok,total)
    normal=cap['up8']
    preds={'normal':y,'coords':tail(net,cap['near'],normal,dcoord),'fine':tail(net,cap['near'],normal,fact)}
    cs=select(low,cuv,ck)
    for tag,src,detail in [('both',cs,fact),('full',cs,full),('shift',select(low,cuv,ck,True),bad)]:
        modified=old.clone()
        view=modified[:,3*w:4*w]
        view.copy_(mix(view,src,cok,None if tag=='full' else coarse_total))
        if tag=='full':
            modified[:,-1]=torch.where(cok,1.,old[:,-1])
        d,hist[tag]=body(net,modified,x,hist[tag])
        if tag=='both':preds['coarse']=tail(net,cap['near'],d,cap['detail'])
        preds[tag]=tail(net,cap['near'],d,detail)
    assert all(torch.isfinite(v).all() for v in preds.values())
    return preds,(k,ok,use,total,ck,cok,coarse_total),float(delta)
def dx(a):return a[...,1:]-a[...,:-1]
def pair(a):return a[...,1:]&a[...,:-1]
def tally(src,t,x,refs,mask,cap,preds):
    # Targets are loaded only after all seven predictions are complete.
    nums=range(t,t+len(x[0]))
    gt=torch.as_tensor(np.stack([np.load(src/f'{j:03}_gt.npy') for j in nums]),device='cuda').permute(0,3,1,2).float()
    sem=[]
    for j in nums:
        with np.load(src/f'{j:03}_seg.npz') as f:sem.append(f['semantic'])
    sem=torch.as_tensor(np.stack(sem),device='cuda').long()
    k,ok,use,mass,ck,cok,cmass=mask
    z,uv,vis,cz,cuv,cv=refs
    rows={}
    def add(key,a):rows[key]=a.flatten(1).double().sum(1)
    bg=(sem==3)|(sem==9)
    same=dx(sem)==0
    fg=bg[:,2::4,2::4]
    cg=bg[:,4::8,4::8]
    add('fine.n',fg&ok)
    add('fine.on',fg&ok&(mass>1e-5))
    add('coarse.n',cg&cok)
    add('coarse.on',cg&cok&(cmass>1e-5))
    add('bg.n',bg)
    lum=gt.mean(1)
    a=dx(lum)
    native=pair(bg)&(a.abs()>20)
    flat=pair(bg)&(a.abs()<5)
    add('native.n',native)
    add('native.gt',a.abs()*native)
    add('flat.n',flat)
    b=dx(lum[:,2::4,2::4])
    raw=select((x[0]+1)*127.5,uv,k).mean(1)
    source=dx(raw)*b.sign()
    s=sem[:,2::4,2::4]
    edge=pair(fg&ok)&(dx(s)==0)&(dx(k)==0)&(b.abs()>20)
    clear=edge&(source>15)
    single=use.sum(1)==1
    fmass=cap['mass'].gather(1,k[:,None]).squeeze(1)
    dist=(cap['grid']-uv).norm(dim=-1).gather(1,k[:,None]).squeeze(1)*320
    groups={'visible':edge,'clear':clear,'single':clear&pair(single),'active':clear&pair(mass>.5),
            'samecam':clear&pair((fmass>.5)&(fmass>.9*mass)),
            'far':clear&pair((fmass>.5)&(fmass>.9*mass))&(~pair(dist<=2)),
            'building':clear&(s[:,:,:-1]==3),'trees':clear&(s[:,:,:-1]==9)}
    for g,v in groups.items():
        add(g+'.n',v)
        add(g+'.gt',b.abs()*v)
        add(g+'.source',source*v)
    for tag,p in preds.items():
        l=p.mean(1)
        diff=dx(l)
        add('native.'+tag,diff*a.sign()*native)
        add('flat.'+tag,(diff.abs()>20)&flat)
        add('mae.'+tag,(p-gt).abs().mean(1)*bg)
        add('change.'+tag,(p-preds['normal']).abs().mean(1)*bg)
        q=dx(l[:,2::4,2::4])*b.sign()
        for g,v in groups.items():add(g+'.'+tag,q*v)
    arr=torch.stack(list(rows.values()),1).cpu().numpy()
    return [dict(zip(rows,r.tolist()))for r in arr],gt
def framepack(out,size,name,t,preds,gt):
    for j in range(4):
        n=t+j
        if (name=='valcurve' and 45<=n<=50) or (name=='city' and 30<=n<=33) or (name in ['m5r02','validation','cross'] and 46<=n<=48):
            data=torch.stack([gt[j]]+[preds[tag][j] for tag in TAGS])
            np.save(out/f'{size}_{name}_{n:03}.npy',data.round().clamp(0,255).byte().permute(0,2,3,1).cpu().numpy())
def inputcheck(clip):
    name=clip['name']
    src=Path(clip['src']);dst=Path(clip['dst'])
    info=read(dst/'audit.json')
    assert sha(dst/'manifest.json')==info['manifest'] and sha(dst/'review.json')==info['review']
    manifest=read(dst/'manifest.json')['frames']
    review=read(dst/'review.json')
    depth=read(Path('runs/blur_range01',name+'.json'))['depth']
    ids=[]
    for i in range(100):
        fish=src/f'{i:03}_fish.npy'
        geom=dst/'input'/f'{i:03}.npz'
        dep=DEPTH/name/f'{i:03}.npz'
        assert sha(dep)==depth[str(dep)] and sha(fish)==review[i]['fish'] and sha(geom)==manifest[i]['geometry']
        rec=read(src/f'{i:03}.json')
        assert [rec['frame'],rec['ns']]==clip['times'][i]
        ids.append([*clip['times'][i],sha(src/f'{i:03}_gt.npy'),sha(src/f'{i:03}_seg.npz')])
    return ids
@torch.inference_mode()
def run():
    paths=[*Path('white').glob('*.py'),*Path('white/diagnostics').glob('*.py')]
    for a in 'sm':paths+=[Path('runs',a+'23train',p) for p in ('best15.pt','config.json')]
    cfg={'files':{str(p):sha(p) for p in paths},'seed':4127,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),
         'order':['gt']+TAGS,'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
         'diagnostic_only':True,'originals':'runs/trace_depth01, existing CARLA assets, no capture'}
    save('config.json',cfg)
    summaries={}
    for size in ['s','m']:
        net,config=load(size)
        tl.RIG=config['rig']
        tl.CRAYS=net.surround.rays.cpu().numpy()
        cap,log=tl.capture(net)
        def tap(k):
            def hook(module,args,y):cap[k]=y.detach()
            return hook
        def record(module,args):cap['coarse_input']=args[0]
        net.fuse.register_forward_pre_hook(record)
        net.stem.register_forward_hook(tap('near'))
        net.up8.register_forward_hook(tap('up8'))
        for name in CASES:
            clip=next(c for c in config['clips'] if c['name']==name)
            assert clip['split']==('train' if name in ['city','cross'] else 'validation')
            if size=='s':save(name+'_input.json',inputcheck(clip))
            assert clip['times']==[r[:2]for r in read(out/(name+'_input.json'))]
            hist=dict.fromkeys(['control','both','full','shift'])
            history=None; counts=[];err=0.
            src=Path(clip['src'])
            for t in range(0,100,4):
                cap.clear()
                x=batch(clip,t,4)
                sys.setprofile(log)
                try:
                    with torch.autocast('cuda',torch.bfloat16):
                        y,_,history,_,_=net(x,history)
                finally:sys.setprofile(None)
                rec=cap.copy()
                refs=stack([tl.read_depth(net,clip,t+i) for i in range(4)])
                with torch.autocast('cuda',torch.bfloat16):
                    preds,mask,delta=oracle(net,rec,x,refs,hist,y*255)
                err=max(err,delta)
                rows,gt=tally(src,t,x,refs,mask,rec,preds)
                counts+=rows
                framepack(out,size,name,t,preds,gt)
                del preds,mask,rec,x,refs,gt,y
            total={k:sum(v[k]for v in counts)for k in counts[0]}
            result=dict(rows=counts,total=total,identity_error=err)
            save(size+'_'+name+'.json',result)
            summaries[size+'_'+name]=dict(total=total,identity_error=err)
            print(size,name,err,total['fine.n'],total['clear.n'],flush=True)
    assert all(sha(Path(p))==h for p,h in cfg['files'].items())
    save('result.json',dict(clips=summaries,order=TAGS,allocated=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    out=Path(sys.argv[1])
    torch.set_num_threads(2)
    torch.manual_seed(4127)
    run()
