"""Stage 02 experiment. Forward pass never receives correspondence labels."""
import torch
from torch import nn
import torch.nn.functional as F
from temporal import Surround, sample, block


class Search(Surround):
    def __init__(self,rig,shared):
        super().__init__(rig)
        self.shared=shared
        # Depth is indexed at pixel centres, not the upper left corners.
        self.rays += (0.5/8)*((self.rays[:,:,1]-self.rays[:,:,0])[:,:,None]+
                         (self.rays[:,1]-self.rays[:,0])[:,None,:])
        self.query=nn.Sequential(block(128,64),nn.Conv2d(64,16*8,1))
        self.match=nn.Sequential(nn.Conv2d(32+8+3,24,1),nn.SiLU(),nn.Conv2d(24,4,1))
        nn.init.zeros_(self.match[-1].weight)
        nn.init.zeros_(self.match[-1].bias)

    def forward(self,fish,q,z):
        n,_,h,w=q.shape
        f=self.encoder(fish.flatten(0,1))
        scene=f.mean((2,3)).reshape(n,4,32).mean(1)[:,:,None,None].expand(-1,-1,h,w)
        query=self.query(torch.cat([q,scene],1)).reshape(n*16,8,h,w)
        d=torch.cat([z,z*1.15,z*.66,z.clamp(max=15)*.65],1)
        d=torch.where(z>0,d,z.new_tensor([60,18,10,6])[None,:,None,None])
        base,ok=self.project_depth(d)
        def read(grid):
            return sample(f,grid.reshape(n*4,4*h,w,2)).reshape(n,4,32,4,h,w).transpose(2,3)
        def channels(x):
            return x.reshape(n*16,h,w,-1).permute(0,3,1,2)
        local=read(base)*ok[:,:,:,None]
        features=torch.cat([local.reshape(n*16,32,h,w),query,channels(base),channels(ok)],1)
        dx,dy,score,view=self.match(features).float().reshape(n,4,4,4,h,w).unbind(3)
        if self.shared:
            # One mode per ray. Straight-through gradients avoid sampling between surfaces.
            count=ok.sum(1).clamp_min(1)
            score=(score*ok).sum(1)/count
            refined=d*torch.exp(.30*((dx*ok).sum(1)/count).tanh())
            grid,good=self.project_depth(refined)
            score=score.masked_fill(~good.any(1),-1e4)
            rank=score[:,None].expand_as(view)
        else:
            grid=base+.05*torch.stack([dx,dy],-1).tanh()
            good=ok & (grid.square().sum(-1)<1)
            rank=score.masked_fill(~good,-1e4)
        p=rank.softmax(2)
        pick=torch.zeros_like(p).scatter_(2,p.argmax(2,keepdim=True),1.)
        gate=pick+(p-p.detach())
        chosen=(grid*gate[...,None]).sum(2)
        valid=(good & pick.bool()).any(2)
        logits=(view*gate).sum(2).masked_fill(~valid,-1e4)
        weights=F.softmax(F.pad(logits,(0,0,0,0,0,1)),1)
        values=sample(f,chosen.reshape(n*4,h,w,2)).reshape(n,4,32,h,w)
        fused=(values*weights[:,:4,None].to(f.dtype)).sum(1)
        self.trace=(base,ok,grid,good,chosen,weights,rank,view,d)
        return torch.cat([fused,scene,(1-weights[:,4:]).to(f.dtype)],1)


def correspondence(trace,labels,shared):
    base,ok,grid,good,chosen,weights,rank,view,d=trace
    z,truth,vis,sem=labels
    valid=(z>0)&(z<60)
    def mean(x,m):
        return (x*m).sum()/m.sum().clamp_min(1)
    err=(base-truth[:,:,None]).norm(dim=-1)*320
    if shared:
        delta=(d.log()-z[:,None].clamp_min(.01).log()).abs()
        idx=delta.masked_fill(~ok.any(1),1e4).argmin(1)
        cls=mean(F.cross_entropy(rank[:,0],idx,reduction='none'),valid & ok.any((1,2)))
        idx=idx[:,None].expand_as(vis)
    else:
        idx=err.masked_fill(~ok,1e4).argmin(2)
        cls=mean(-rank.log_softmax(2).gather(2,idx[:,:,None]).squeeze(2),
                 valid[:,None]&vis&ok.any(2))
    dist=(grid-truth[:,:,None]).norm(dim=-1)*320
    close=dist.detach()<4
    usable=valid[:,None,None]&ok
    visibility=mean(F.binary_cross_entropy_with_logits(view,(vis[:,:,None]&close).float(),
                    pos_weight=view.new_tensor(4.),reduction='none'),usable)
    residual=mean(torch.log1p(dist.gather(2,idx[:,:,None]).squeeze(2)),
                  valid[:,None]&vis&ok.any(2))
    return cls+visibility+.4*residual
