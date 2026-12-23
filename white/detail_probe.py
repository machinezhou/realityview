"""Phase 02 diagnostic only. Calibration from inputs. Replay depth is evaluation-only."""
import math,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from fit_data import read,sha,Clips,to_device
from temporal import Temporal

ROOT=Path('runs/fit01')
CFG=read(ROOT/'result.json')
assert sha(ROOT/'epoch3.pt')==CFG['weights'] and sha(ROOT/'fit.json')==CFG['data']
CLIPS=read(ROOT/'fit.json')
RIG=CFG['rig']

def model():
    net=Temporal(RIG).cuda().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(ROOT/'epoch3.pt',weights_only=True))
    return net

def rays():
    y,x=torch.meshgrid(torch.arange(720,device='cuda')+.5,torch.arange(1280,device='cuda')+.5,indexing='ij')
    f=640/math.tan(math.radians(55))
    s,c=math.sin(math.radians(21)),math.cos(math.radians(21))
    return torch.stack([c-s*(y-360)/f,(640-x)/f,-s-c*(y-360)/f],0)

def uv(z,i,ray):
    _,ox,oy,oz,yaw=RIG[i]
    a=math.radians(yaw)
    u,v,h=(z[:,None]*ray).unbind(1)
    u=u-8-ox
    v=v+oy
    h=h+6-oz
    fr=u*math.cos(a)-v*math.sin(a)
    rt=-u*math.sin(a)-v*math.cos(a)
    rho=torch.hypot(rt,h).clamp_min(1e-6)
    scale=2/math.pi*torch.atan2(rho,fr)/rho
    return torch.stack([rt*scale,-h*scale],-1),fr,rt,h

@torch.no_grad()
def project(x,ray):
    fish,z=x[:2]
    # Select camera by incidence alone. No target, replay or evaluation mask.
    score=torch.zeros_like(z)
    view=torch.full_like(z,-1,dtype=torch.int32)
    grid=torch.zeros((*z.shape,2),device=z.device)
    for i in range(4):
        p,fr,_,_=uv(z,i,ray)
        rank=1-p.square().sum(-1)
        take=(rank>score)&(fr>0)&(z>0)
        view=torch.where(take,i,view)
        grid=torch.where(take[...,None],p,grid)
        score=torch.where(take,rank,score)
    # Treat the four images as a vertical strip, clamping at face boundaries.
    u,v=grid.clamp(-1+1/640,1-1/640).unbind(-1)
    stacked=torch.stack([u,(v+2*view-3)/4],-1)
    rgb=F.grid_sample(fish.transpose(1,2).flatten(2,3),stacked,align_corners=False)
    return rgb*(view>=0)[:,None],view,grid

def visible(a,label,fr,rt,h):
    dep,idx=torch.stack([fr,-rt,rt,h,-h]).max(0)
    du=torch.stack([rt,fr,-fr,rt,rt]).gather(0,idx[None])[0]
    dv=torch.stack([-h,-h,-h,fr,-fr]).gather(0,idx[None])[0]
    fd=240/math.tan(math.radians(46.5))
    ix=(240+fd*du/dep).long().clamp(0,479)
    iy=(240+fd*dv/dep).long().clamp(0,479)
    depths=torch.tensor(np.stack([a[label+k] for k in ['forward','left','right','sky','ground']]).astype('f4'),device='cuda')*.01
    return (depths[idx,iy,ix]-dep).abs()<(.10+.01*dep)

def selected(cache,n,x):
    params=cache['q'].float().reshape(4,4,3,90,160)
    base,ok=n.surround.project(x[1][:,None,4::8,4::8])
    adj=base[0]+params[:,:,:2].permute(0,1,3,4,2).tanh()*.05
    logits=cache['m'].float().reshape(4,4,90,160)+params[:,:,2]
    logits=logits.masked_fill(~(ok[0]&(adj.square().sum(-1)<1)),-1e4)
    w=F.softmax(F.pad(logits.flatten(0,1),(0,0,0,0,0,1)),0)
    return adj,w.argmax(0)

@torch.no_grad()
def prepare(dst):
    ray=rays()
    net=model().eval()
    cache={}
    def hook(k):
        def fn(m,x,y):cache[k]=y
        return fn
    net.surround.query.register_forward_hook(hook('q'))
    net.surround.match.register_forward_hook(hook('m'))
    data=Clips([c for c in CLIPS if c['event'] in ('straight','turn') and c['variant']==0],1)
    for name in ('straight','turn'):
        folder=dst/name
        folder.mkdir()
        total=np.zeros(5)
        for t in range(100):
            idx=next(j for j,c in enumerate(data.clips) if c['event']==name)
            inp,target=data[idx*100+t]
            x=to_device(inp)
            with torch.autocast('cuda',torch.bfloat16):net(x)
            adj,best=selected(cache,net,x)
            rgb,view,grid=project(x,ray)
            gt=target[0][0].cuda().permute(2,0,1).float()
            with np.load(f'runs/blur_depth02/{name}/{t:03}.npz') as a,np.load(f'runs/visibility02/{name}/{t:03}.npz') as b:
                np.testing.assert_allclose(a['poses'],b['poses'],atol=.0001,rtol=0)
                sem=torch.tensor(b['semantic'],device='cuda')
                z=torch.tensor(a['target'].astype('f4'),device='cuda')*.01
                active=torch.zeros_like(z,dtype=torch.bool)
                match=torch.zeros_like(best,dtype=torch.bool)
                for i,(label,*_) in enumerate(RIG):
                    truth,fr,rt,h=uv(z[None],i,ray)
                    truth=truth[0]
                    vis=visible(a,label,fr[0],rt[0],h[0])&(truth.square().sum(-1)<1)
                    active|=(view[0]==i)&vis&((grid[0]-truth).norm(dim=-1)*320<=2)
                    # Actual highest-weight sample of original network, including null.
                    dist=(adj[i]-truth[4::8,4::8]).norm(dim=-1)*320
                    match|=vis[4::8,4::8]&((dist<=2)&(best[None]==torch.arange(i*4,i*4+4,device='cuda')[:,None,None])).any(0)
            static=((sem==3)|(sem==9))&(z<60)
            edge=static[:,1:]&static[:,:-1]&(gt.diff(dim=2).abs().mean(0)>20)
            good=edge&active[:,1:]&active[:,:-1]&(view[0,:,1:]==view[0,:,:-1])
            signed=gt.diff(dim=2).mean(0)
            projected=rgb[0].diff(dim=2).mean(0)*127.5
            sharp=good&(projected*signed.sign()>15)&(signed.abs()>15)
            orig=edge&match.repeat_interleave(8,0).repeat_interleave(8,1)[:,:-1]&static[4::8,4::8].repeat_interleave(8,0).repeat_interleave(8,1)[:,:-1]
            masks=torch.stack([edge,good,sharp,orig,sharp&orig])
            total+=masks.sum((1,2)).cpu().numpy()
            np.save(folder/f'{t:03}.npy',np.packbits(masks.cpu().numpy(),axis=0))
        print(name,total,flush=True)
if __name__=='__main__':prepare(Path(sys.argv[1]))
