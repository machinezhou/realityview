"""Frozen CARLA candidate. Reuse a verified past view of a static surface only.

A shot contains *original* encoder outputs and the associated geometry, never a
previous prediction. No feedback of recovered observations into the cache.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from background_visibility import BackgroundGenerator, BackgroundSurround
from temporal import sample


@dataclass
class Shot:
    pose: np.ndarray
    source: torch.Tensor
    low: torch.Tensor
    high: torch.Tensor
    clear: torch.Tensor
    time: int


def project(points,rig):
    """P ego-frame points -> 4 x P, radial m, normalized equidistant UV."""
    x,y,z = points.T
    ox,oy,oz,yaw = rig.T[:,:,None]
    a = yaw.deg2rad()
    fwd = (x-ox)*a.cos()-(y+oy)*a.sin()
    right = -(x-ox)*a.sin()-(y+oy)*a.cos()
    down = oz-z
    rho = torch.hypot(right,down).clamp_min(1.e-6)
    factor = (2/torch.pi)*torch.atan2(rho,fwd)/rho
    uv = torch.stack([right*factor,down*factor],-1)
    return uv,torch.hypot(fwd,rho),fwd>0


def surface(source,uv):
    return F.grid_sample(source,uv[:,None],mode="nearest",align_corners=False).squeeze(2).unbind(1)


def hidden(points,ids,source,rig):
    uv,dist,inside = project(points,rig)
    first,owner = surface(source,uv)
    # All in-view cameras blocked. At least one occluder is a tracked actor.
    blocked = inside&(first>0)&(first+(.03*dist).clamp_min(.15)<dist)&(owner!=ids)
    actor = (owner>0)&(owner<1024)
    return (blocked|~inside).all(0)&(blocked&actor).any(0), blocked&actor


def recover(points,ids,pose,shot,rig):
    relative = np.linalg.inv(shot.pose)@pose
    mat = points.new_tensor(relative)
    past = points@mat[:3,:3].T+mat[:3,3]
    uv,dist,inside = project(past,rig)
    first,owner = surface(shot.source,uv)
    clear = F.grid_sample(shot.clear,uv[:,None],mode="nearest",align_corners=False)[:,0,0]>0
    match = inside&clear&(first>0)&(owner==ids)&((first-dist).abs()<=(.03*dist).clamp_min(.15))
    return uv,match


def point_features(features,uv,camera):
    values = sample(features,uv[:,None]).squeeze(2).transpose(1,2)
    return values[camera,torch.arange(len(camera),device=uv.device)]


class RecallSurround(BackgroundSurround):
    def aggregate(self,f,q,z):
        result = super().aggregate(f,q,z)
        self.mass = result[1].sum(1)
        return result


class RecallGenerator(BackgroundGenerator):
    """Use a blocked surface slot, preserving the null option and other logits."""
    surround_type = RecallSurround

    def __init__(self,rig,width=48):
        super().__init__(rig,width)
        self.surround = self.surround_type(rig,width)
        self.surround.encoder[3].register_forward_hook(self._capture("low"))
        self.reduce.register_forward_hook(self._capture("high"))
        self.surround.query.register_forward_hook(self._capture("query"))

    def reset(self):
        super().reset()
        self.cache = deque(maxlen=16)
        self.features = {}

    def _capture(self,name):
        def hook(mod,args,output):
            self.features[name] = output
        return hook

    def forward(self,inputs,history=None,*,source,snapshots):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Frozen inference only")
        self.snapshots = snapshots
        self.stats = []
        try:
            return super().forward(inputs,history,source=source,snapshots=snapshots)
        finally:
            self.features.clear()
            del self.snapshots

    def observe(self,fish,q,z,k):
        coarse,detail = super().observe(fish,q,z,k)
        source = self.surround.sources[0]
        n = len(z)
        # Obtain the *unrounded* real mass from the original aggregate call.
        mass = self.surround.mass
        prior = self.features["query"].reshape(n,4,4,3,90,160)[:,:,0,2].float()
        with torch.autocast(q.device.type,enabled=False):
            for i,sr in enumerate(self.snapshots):
                pose = np.asarray(sr["ego"])
                used = self._read(coarse[i],detail[i],mass[i],prior[i],z[i],k[i],pose,source[i],sr)
                self.stats.append(used)
                if not self.cache or sr["ns"]-self.cache[-1].time>=399_999_000:
                    d,owner = source[i].unbind(1)
                    actor = (d>0)&(owner>0)&(owner<1024)
                    # 13 raw pixels cover A4 plus the bilinear footprint.
                    mask = F.max_pool2d(actor.float()[:,None],(1,27),1,(0,13))
                    clear = 1-F.max_pool2d(mask,(27,1),1,(13,0))
                    sl = slice(4*i,4*i+4)
                    self.cache.append(Shot(pose,source[i].clone(),self.features["low"][sl].clone(),
                                           self.features["high"][sl].clone(),clear,sr["ns"]))
        return coarse,detail

    def confidence(self,points,ids,actors):
        return torch.ones_like(points[:,0])

    def _read(self,coarse,detail,mass,prior,z,k,pose,source,snapshot):
        rig = self.surround.rig
        keys = k[4::8,4::8]
        depth = z[4::8,4::8]
        rows,cols = torch.where(((keys==0)|(keys>=1024))&(depth>0))
        ids = keys[rows,cols]
        points = self.surround.rays[:,rows,cols].T*depth[rows,cols,None]+z.new_tensor([-8,0,6])
        holes,cams = hidden(points,ids,source,rig)
        trust = self.confidence(points,ids,snapshot["actors"])
        clocks = torch.zeros_like(mass)
        alpha = torch.zeros_like(mass)
        candidates = torch.zeros_like(mass)
        candidates[rows[holes],cols[holes]] = 1
        left = torch.where(holes&(trust>0))[0]
        for shot in reversed(self.cache):
            if not len(left):
                break
            uv,match = recover(points[left],ids[left],pose,shot,rig)
            match &= cams[:,left]
            ok = match.any(0)
            pick,left = left[ok],left[~ok]
            if not len(pick):
                continue
            uv = uv[:,ok]
            camera = (match[:,ok].float()*2-uv.square().sum(-1).clamp(max=1)).argmax(0)
            y,x = rows[pick],cols[pick]
            val = point_features(shot.low,uv,camera)
            local = self.surround.match(val.T[None,:,None].float()).flatten()
            # One previously vetoed surface slot is now observed. log Z = -log p_null.
            null = (1-mass[y,x]).clamp(0,1)
            blend = torch.sigmoid(prior[camera,y,x]+local+null.log())*trust[pick]
            clocks[y,x] = (snapshot["ns"]-shot.time)/1.e9
            alpha[y,x] = blend
            old = coarse[:self.width,y,x].T
            coarse[:self.width,y,x] = torch.lerp(old.float(),val.float(),blend[:,None]).T.to(old.dtype)
            coarse[-1,y,x] = (1-null*(1-blend)).to(coarse.dtype)
            # The fine slot must independently meet both current and past checks.
            yy = 2*y.repeat_interleave(4)+y.new_tensor([0,0,1,1]).repeat(len(y))
            xx = 2*x.repeat_interleave(4)+x.new_tensor([0,1,0,1]).repeat(len(x))
            key = k[4*yy+2,4*xx+2]
            d = z[4*yy+2,4*xx+2]
            xyz = self.fine_rays[:,yy,xx].T*d[:,None]+z.new_tensor([-8,0,6])
            occluded,allowed = hidden(xyz,key,source,rig)
            grid,verified = recover(xyz,key,pose,shot,rig)
            cam = camera.repeat_interleave(4)
            valid = occluded&(key==ids[pick].repeat_interleave(4))&(d>0)
            valid &= (verified&allowed)[cam,torch.arange(len(cam),device=z.device)]
            high = point_features(shot.high,grid,cam)
            weight = blend.repeat_interleave(4)*valid
            original = detail[:,yy,xx].T
            detail[:,yy,xx] = torch.lerp(original.float(),high.float(),weight[:,None]).T.to(original.dtype)
        return torch.stack([candidates,clocks,alpha])
