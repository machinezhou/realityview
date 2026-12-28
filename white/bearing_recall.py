"""Short, rotation-compensated environment memory for unknown-depth queries.

This is an angular approximation, never a depth measurement. Do not transport
actor observations or write recovered features back to the cache.
"""
from collections import deque
import math

import numpy as np
import torch
from torch.nn import functional as F

from background_visibility import actor_footprint
from static_recall import RecallGenerator, RecallSurround
from temporal import sample


def bearing_grid(rays,rotation):
    """Previous target-grid coordinates of current bearings, excluding translation."""
    fwd,left,up = torch.einsum("ij,jhw->ihw",rotation,rays)
    a = math.radians(21)
    focal = 640/math.tan(math.radians(55))
    z = fwd*math.cos(a)-up*math.sin(a)
    scale = focal/z.clamp_min(1.e-6)
    u = 640-left*scale
    v = 360-(fwd*math.sin(a)+up*math.cos(a))*scale
    # Cell j samples full-resolution centre 8j+4.5. grid_sample wants j+0.5.
    return torch.stack([(u-.5)/640-1,(v-.5)/360-1],-1)[None],z>0


def small_parallax(rays,pose,old):
    """Bound bearing change at the existing 60 m search depth, not distance travelled.

    Translation along the sight line does not shift its bearing. Include the
    target camera's lever arm in turns. This is a far-field heuristic only.
    """
    origin = np.array([-8.,0.,6.,1.])
    delta = np.linalg.solve(pose[:3,:3],((pose-old)@origin)[:3])
    far = rays*60
    past = far+far.new_tensor(delta)[:,None,None]
    cosine = F.cosine_similarity(far,past,dim=0)
    return cosine>=math.cos(18*math.pi/640)


class BearingSurround(RecallSurround):
    def project_depth(self,depth,rays=None):
        uv,allowed = super().project_depth(depth,rays)
        if rays is None:
            source,z,_ = self.sources
            # Detect risk on both the nominal far ray and the learned far slots.
            # Rear-facing rays lie outside the equidistant disk.
            query = torch.cat([uv[:,:,:1],(uv+self.delta)[:,:,:2]],2)
            overlap = actor_footprint(source,query)&(query.square().sum(-1)<1)
            self.risk = overlap.any((1,2))
        return uv,allowed

    def aggregate(self,f,q,z):
        result = super().aggregate(f,q,z)
        w = result[1].reshape(len(z),4,4,90,160)
        self.far = w[:,:,:2].sum((1,2))
        return result


class BearingGenerator(RecallGenerator):
    surround_type = BearingSurround

    def reset(self):
        super().reset()
        self.directions_cache = deque(maxlen=16)

    def observe(self,fish,q,z,k):
        coarse,detail = super().observe(fish,q,z,k)
        with torch.autocast(q.device.type,enabled=False):
            for i,sr in enumerate(self.snapshots):
                now,pose = sr["ns"],np.asarray(sr["ego"])
                missing = z[i,4::8,4::8]<=0
                risk = self.surround.risk[i]
                clean = missing&~risk&(self.surround.far[i]>.5)
                left = missing&risk
                original = coarse[i:i+1].clone()
                used = torch.zeros_like(left)
                for old,prior,valid,stamp in reversed(self.directions_cache):
                    # Limit translation-induced parallax at the far search hypothesis
                    # to the angular support of one A4 convolution (18 fish pixels).
                    aligned = small_parallax(self.surround.rays,pose,old)
                    rot = np.linalg.solve(old[:3,:3],pose[:3,:3])
                    grid,front = bearing_grid(self.surround.rays,z.new_tensor(rot))
                    support = F.grid_sample(valid,grid,align_corners=False)[0,0]
                    take = left&front&aligned&(support>=1-1.e-5)
                    # Carry the observed angular context and its original non-null
                    # mass together. No frame-local appearance from a tracked object.
                    coarse[i] = torch.where(take,sample(prior,grid)[0],coarse[i])
                    used |= take
                    left &= ~take
                self.stats[i] = torch.cat([self.stats[i],torch.stack([missing&risk,used])])
                if not self.directions_cache or now-self.directions_cache[-1][-1]>=399_999_000:
                    self.directions_cache.append((pose,original,clean[None,None].float(),now))
        return coarse,detail


def road_confidence(points,ids,actors):
    """Past pavement can have different illumination around moving objects.

    Fade recall from zero under each oriented footprint to full confidence
    one object height away. This is a proximity prior, not a shadow estimate.
    """
    strength = torch.ones_like(points[:,0])
    for actor in actors:
        size = points.new_tensor(actor["size"])
        local = (points-points.new_tensor(actor["bottom"]))@points.new_tensor(actor["rotation"])
        outside = (local[:,:2].abs()-size[:2]/2).clamp_min(0)
        gap = torch.linalg.vector_norm(torch.cat([outside,local[:,2:]],1),dim=1)
        strength = torch.minimum(strength,gap/size[2].clamp_min(.01))
    return torch.where(ids==0,strength,1.)


class ContactGenerator(BearingGenerator):
    confidence = staticmethod(road_confidence)
