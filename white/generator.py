"""V1.1 candidate. No supervision data or target RGB in this module."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from temporal import Temporal, sample


def direction_lookup(rig,rays):
    # Rig yaw is positive toward camera-right. Map valid equidistant rays to bins.
    y,x=torch.meshgrid(*[torch.arange(40)/20-.975]*2,indexing='ij')
    r=torch.hypot(x,y)
    a=r*math.pi/2
    bins=[]
    for yaw in rig[:,3]:
        az=torch.atan2(x*a.sin()/r,a.cos())+yaw.deg2rad()
        el=(-y*a.sin()/r).asin()
        b=((az/math.pi+1)*16).floor().long()%32
        b+=32*((el/math.pi+.5)*8).long().clamp(0,7)
        bins.append(torch.where(r<1,b,256))
    ids=torch.stack(bins).flatten()
    f,l,h=rays
    az=torch.atan2(-l,f)
    el=torch.atan2(h,torch.hypot(f,l))
    grid=torch.stack([az/math.pi*32/34,el*2/math.pi],-1)
    return ids,grid


class FineRGB(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        c,d=3*width//4,width//4
        self.up=nn.Sequential(nn.Conv2d(2*width,4*c,3,padding=1),nn.PixelShuffle(2),nn.SiLU())
        self.body=nn.Sequential(nn.Conv2d(c,c,3,padding=1,groups=c),nn.SiLU(),nn.Conv2d(c,c,1))
        self.out=nn.Sequential(nn.Conv2d(c,4*d,3,padding=1),nn.PixelShuffle(2),
                               nn.Conv2d(d,d,3,padding=1,groups=d),nn.SiLU(),nn.Conv2d(d,3,1))

    def forward(self,x):
        x=self.up(x)
        return self.out(x+self.body(x))


class Generator(Temporal):
    def __init__(self,rig,mode='full',width=32):
        super().__init__(rig,width)
        self.width=width
        detail=width*3//8
        self.mode=mode
        s=self.surround
        # Exact centre of indexed depth, with 4 px stride at fine scale.
        y,x=torch.meshgrid(torch.arange(2,720,4)+.5,torch.arange(2,1280,4)+.5,indexing='ij')
        a=math.radians(21)
        f=640/math.tan(math.radians(55))
        v=(y-360)/f
        self.register_buffer('fine_rays',torch.stack([math.cos(a)-v*math.sin(a),
            (640-x)/f,-math.sin(a)-v*math.cos(a)]))
        ids,grid=direction_lookup(s.rig,s.rays)
        self.register_buffer('directions',F.one_hot(ids,257)[:,:256].float().contiguous())
        self.register_buffer('angular_grid',grid)
        self.register_buffer('counts',ids.bincount(minlength=257)[:256].float())
        self.environment=nn.Conv2d(width+1,width,1,bias=False)
        self.reduce=nn.Conv2d(s.encoder[1][0].out_channels,detail,1)
        self.gate=nn.Conv2d(5*width+detail,1,1)
        self.inject=nn.Conv2d(detail,2*width,1,bias=False)
        nn.init.zeros_(self.inject.weight)
        if mode!='old_rgb':
            self.rgb=FineRGB(width)

    def context(self,f,n):
        v=F.avg_pool2d(f,4).view(n,4,self.width,-1).transpose(1,2).flatten(2).float()
        with torch.autocast("cuda",enabled=False):
            sums=v@self.directions
        bins=sums/self.counts.clamp_min(1)
        valid=(self.counts>0).expand(n,1,-1)
        if self.mode=='global':
            bins=valid*(sums.sum(2,keepdim=True)/self.counts.sum())
        env=torch.cat([bins,valid],1).reshape(n,self.width+1,8,32)
        env=torch.cat([env[:,:,:,-1:],env,env[:,:,:,:1]],3)
        return self.environment(sample(env,self.angular_grid.expand(n,-1,-1,-1)))

    def observe(self,fish,q,z,k):
        s=self.surround
        n=len(z)
        high=s.encoder[:2](fish.flatten(0,1))
        low=s.encoder[2:](high)
        coarse,weights,delta=s.aggregate(low,q,z[:,None,4::8,4::8])
        context=self.context(low,n)
        w=self.width
        coarse=torch.cat([coarse[:,:w],coarse[:,w:2*w]+context,coarse[:,2*w:]],1)
        if self.mode=='no_skip':
            return coarse,None
        if self.mode=='smooth':
            high=F.interpolate(F.avg_pool2d(high,2),scale_factor=2,mode='bilinear',align_corners=False)
        high=self.reduce(high).reshape(n,4,-1,320,320)
        # Reproject selected surface per view. Retain null mass and reject ID crossings.
        d=z[:,None,2::4,2::4]
        choices=torch.cat([d,d,d*.66,d.clamp(max=15)*.65],1)
        uv,ok=s.project_depth(choices,self.fine_rays)
        same=F.interpolate(k[:,None,4::8,4::8].float(),scale_factor=2)==k[:,None,2::4,2::4]
        w=weights.view(n,4,4,90,160)
        idx=w.argmax(2,keepdim=True)
        shift=delta.gather(2,idx[...,None].expand(-1,-1,-1,-1,-1,2))
        def expand(x):
            return x.repeat_interleave(2,3).repeat_interleave(2,4)
        pick=expand(idx)
        grid=(uv.gather(2,pick[...,None].expand(-1,-1,-1,-1,-1,2))+expand(shift)).squeeze(2)
        valid=ok.gather(2,pick).squeeze(2)&same&(d>0)&(grid.square().sum(-1)<1)
        mass=F.interpolate(w.sum(2),scale_factor=2)*valid
        detail=sum(sample(high[:,i],grid[:,i])*mass[:,i:i+1].to(high.dtype) for i in range(4))
        return coarse,detail

    def refine(self,near,d,detail):
        if detail is None:
            return near
        up=F.interpolate(d,size=near.shape[-2:],mode='bilinear',align_corners=False)
        gate=self.gate(torch.cat([near,up,detail],1)).sigmoid()
        return near+self.inject(gate*detail)
