"""Causal, randomly initialized white-geometry + equidistant surround renderer."""
import math
from functools import partial
import torch
from torch import nn
import torch.nn.functional as F

def block(a,b,s=1):
    return nn.Sequential(nn.Conv2d(a,b,3,s,1,bias=False),nn.GroupNorm(8,b),nn.SiLU())

class Residual(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.body=nn.Sequential(block(c,c),block(c,c))
    def forward(self,x):return x+self.body(x)

def sample(x,grid):
    return F.grid_sample(x.float(),grid.float(),align_corners=False).to(x.dtype)

def target_rays(stride):
    # Depth is read at integer indices stride//2::stride. Project their pixel centres.
    y,x=torch.meshgrid(torch.arange(stride//2,720,stride)+.5,
                       torch.arange(stride//2,1280,stride)+.5,indexing='ij')
    f=640/math.tan(math.radians(55))
    a=math.radians(21)
    down=(y-360)/f
    return torch.stack([math.cos(a)-down*math.sin(a),(640-x)/f,
                        -math.sin(a)-down*math.cos(a)])

def _drop_legacy_grid(name,module,state_dict,prefix,*args):
    state_dict.pop(prefix+name,None)

def register_projection_grid(module,name,grid):
    # Rebuild from the camera model. Old checkpoints cached corner-based grids.
    module.register_buffer(name,grid,persistent=False)
    module.register_load_state_dict_pre_hook(partial(_drop_legacy_grid,name))

class Surround(nn.Module):
    """Two near-surface hypotheses and two independent ray depths per camera."""
    def __init__(self,rig,width=32):
        super().__init__()
        w=width
        high=24 if w==32 else 40
        self.encoder=nn.Sequential(nn.PixelUnshuffle(2),block(12,high),block(high,w,2),block(w,w))
        self.query=nn.Sequential(block(4*w,2*w),nn.Conv2d(2*w,4*4*3,1))
        self.match=nn.Sequential(nn.Conv2d(w,w//2,1),nn.SiLU(),nn.Conv2d(w//2,1,1))
        self.register_buffer('rig',torch.tensor([r[1:] for r in rig],dtype=torch.float))
        register_projection_grid(self,'rays',target_rays(8))

    def project(self,z):
        # [batch, hypothesis, H, W] -> [batch, camera, hypothesis, H, W, xy]
        d=torch.where(z>0,z,60.)
        depth=torch.cat([d,d,d*.66,d.clamp(max=15)*.65],1)
        return self.project_depth(depth)

    def project_depth(self,depth,rays=None):
        x,y,h=(depth[:,:,None]*(self.rays if rays is None else rays)).unbind(2)
        ox,oy,oz,yaw=self.rig.T[:,:,None,None,None]
        u,v,h=x[:,None]-8-ox,y[:,None]+oy,h[:,None]+6-oz
        a=torch.deg2rad(yaw)
        forward=u*a.cos()-v*a.sin()
        right=-u*a.sin()-v*a.cos()
        rho=torch.hypot(right,h).clamp_min(1e-6)
        scale=2/math.pi*torch.atan2(rho,forward)/rho
        return torch.stack([right*scale,-h*scale],-1),forward>0

    def forward(self,fish,q,z):
        n,_,h,w=q.shape
        return self.aggregate(self.encoder(fish.flatten(0,1)),q,z)[0]

    def aggregate(self,f,q,z):
        n,_,h,w=q.shape
        scene=f.mean((2,3)).reshape(n,4,f.shape[1]).mean(1)[:,:,None,None].expand(-1,-1,h,w)
        params=self.query(torch.cat([q,scene],1)).float().view(n,4,4,3,h,w)
        uv,ok=self.project(z)
        grid=uv+params[:,:,:,:2].permute(0,1,2,4,5,3).tanh()*(16/320)
        valid=ok & (grid.square().sum(-1)<1)
        features=sample(f,grid.reshape(n*4,4*h,w,2))
        logits=self.match(features).reshape(n,4,4,h,w).float()+params[:,:,:,2]
        logits=logits.masked_fill(~valid,-1e4).flatten(1,2)
        weights=F.softmax(F.pad(logits,(0,0,0,0,0,1)),1)[:,:16]
        values=features.reshape(n,4,f.shape[1],4,h,w).transpose(2,3)
        fused=(values*weights.reshape(n,4,4,1,h,w).to(f.dtype)).sum((1,2))
        return torch.cat([fused,scene,weights.sum(1,keepdim=True).to(f.dtype)],1),weights,grid-uv

class Temporal(nn.Module):
    def __init__(self,rig,width=32):
        super().__init__()
        assert width in (32,48)
        w=width
        self.surround=Surround(rig,w)
        self.stem=nn.Sequential(nn.PixelUnshuffle(2),block(24*4,w),block(w,2*w,2))
        self.down=block(2*w,3*w,2)
        self.fuse=block(5*w+1,3*w)
        self.gates=nn.Conv2d(6*w,6*w,3,padding=1)
        self.update=nn.Conv2d(6*w,3*w,3,padding=1)
        self.middle=nn.Sequential(block(6*w,6*w,2),Residual(6*w))
        self.deep=nn.Sequential(block(6*w,12*w,2),Residual(12*w),Residual(12*w))
        self.up16=block(18*w,6*w)
        self.up8=block(12*w,3*w)
        self.up4=nn.Sequential(block(5*w,2*w),Residual(2*w))
        self.rgb=nn.Sequential(nn.Conv2d(2*w,48,3,padding=1),nn.PixelShuffle(4))
        self.aux=nn.Sequential(nn.Conv2d(2*w,9*16,1),nn.PixelShuffle(4))
        y,x=torch.meshgrid(torch.arange(720),torch.arange(1280),indexing='ij')
        self.register_buffer('xy',torch.stack([(x+.5)/640-1,(y+.5)/360-1])[None])
        y,x=torch.meshgrid(torch.arange(90),torch.arange(160),indexing='ij')
        self.register_buffer('history_xy',torch.stack([(x+.5)/80-1,(y+.5)/45-1])[None],
                             persistent=False)

    def warp_history(self,history,offset,valid):
        # Normalized displacements are scale independent. The identity grid is not.
        shift=offset[:,:,4::8,4::8]
        grid=(self.history_xy+shift).permute(0,2,3,1)
        prev=sample(history,grid)
        # Avoid round-off from normalized grid coordinates at stationary sites.
        prev=torch.where((shift==0).all(1,keepdim=True),history,prev)
        return prev*valid[:,None,4::8,4::8]

    def observe(self,fish,q,z,k):
        return self.surround(fish,q,z[:,None,4::8,4::8]),None

    def refine(self,near,d,detail):
        return near

    def forward(self,inputs,history=None):
        # Leading axis is a chronological clip from a single sequence.
        fish,z,n,c,k,m,a,ego=inputs
        zone,paint,coverage,flags=a.unbind(1)
        edge=(k!=k.roll(1,1))|(k!=k.roll(1,2))
        lamp=(zone>0)
        hint=ego[:,:,None,None]*(lamp&(k==1))[:,None]
        valid=(flags&2)>0
        planes=[z>0,torch.log1p(z)/5,c==1,c==2,c/11,k==1,edge,lamp,zone==5,zone==6,
                paint/3,coverage/255,valid]
        geom=torch.cat([torch.stack(planes,1),n,hint,self.xy.expand(len(z),-1,-1,-1)],1)
        near=self.stem(geom)
        q=self.down(near)
        surround,detail=self.observe(fish,q,z,k)
        x=self.fuse(torch.cat([q,surround],1))
        offset=m/self.xy.new_tensor([640,360])[None,:,None,None]
        grid=(self.xy+offset).permute(0,2,3,1)
        warped=[]
        for i,cur in enumerate(x.split(1)):
            prev=torch.zeros_like(cur) if history is None else (
                self.warp_history(history,offset[i:i+1],valid[i:i+1]))
            r,u=self.gates(torch.cat([cur,prev],1)).sigmoid().chunk(2,1)
            proposal=self.update(torch.cat([cur,r*prev],1)).tanh()
            history=u*prev+(1-u)*proposal
            warped.append(history)
        skip=torch.cat([x,torch.cat(warped)],1)
        mid=self.middle(skip)
        def join(a,b):
            return torch.cat([F.interpolate(a,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1)
        d=self.up16(join(self.deep(mid),mid))
        d=self.up8(join(d,skip))
        d=self.up4(join(d,self.refine(near,d,detail)))
        return self.rgb(d).float().sigmoid(),self.aux(d).float(),history,grid,valid
