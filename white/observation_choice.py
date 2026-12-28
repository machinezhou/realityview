"""Prefer a clear, verified view over one crossing an uncertain tracked silhouette."""
from collections import deque

import numpy as np
import torch
from torch.nn import functional as F

from bearing_recall import ContactGenerator
from fine_recall import FineGenerator
from motion_visibility import moving_surface
from static_recall import Shot,recover
from volume_visibility import conservative,source_rays,volumes


def alternative(record,bound,src,pose,rays,rig,archive):
    # A silhouette may include real background. Reserve an uncertain ray
    # only when another observation of this world point is available.
    where,score,count,patch,moving = record
    cam,y,x = where
    d,ids = src[cam,:,y,x].unbind(-1)
    p = rig[cam,:3]*rig.new_tensor([1.,-1.,1.])+rays[where]*d[:,None]
    blocked = moving.clone()
    remaining = torch.where(~blocked)[0]
    for shot in reversed(archive):
        if not len(remaining):
            break
        _,verified = recover(p[remaining],ids[remaining],pose,shot,rig)
        found = verified.any(0)
        blocked[remaining[found]] = True
        remaining = remaining[~found]
    selected = bound.clone()
    selected[:,0] = torch.inf
    selected[:,1] = 0
    i,j,k = cam[blocked],y[blocked],x[blocked]
    selected[i,:,j,k] = bound[i,:,j,k]
    return selected,(where,score,count,patch,blocked)


class ChoiceGenerator(FineGenerator):
    def decide(self,record,bound,src,pose,rays,rig):
        return alternative(record,bound,src,pose,rays,rig,self.archive)

    def reset(self):
        super().reset()
        self.archive = deque(maxlen=self.cache.maxlen)

    def observe(self,fish,q,z,k):
        s = self.surround
        source = s.sources[0]
        self.evidence = []
        with torch.autocast(z.device.type,enabled=False):
            rays,disk = source_rays(s.rig,source.shape[-1])
            self.boxes = [volumes(frame,s.rig,rays,disk) for frame in self.snapshots]
            decisions = []
            for inputs,src,sr,bound in zip(fish,source,self.snapshots,self.boxes,strict=True):
                image = ((inputs.float()+1)*127.5).round()
                _,record = moving_surface(image,src,sr,s.rig,rays,bound,self.bank)
                pose = np.asarray(sr["ego"])
                candidate,record = self.decide(record,bound,src,pose,rays,s.rig)
                decisions.append(candidate)
                self.evidence.append(record)
                self.bank.append((image,src.clone(),sr))
                # The encoder cache is filled after this batch. Maintain the
                # same chronological support here, without any feature access.
                if not self.archive or sr["ns"]-self.archive[-1].time>=399_999_000:
                    d,owner = src.unbind(1)
                    risk = ((d>0)&(owner>0)&(owner<1024))|bound[:,0].isfinite()
                    mask = F.max_pool2d(risk.float()[:,None],(1,27),1,(0,13))
                    clear = 1-F.max_pool2d(mask,(27,1),1,(13,0))
                    self.archive.append(Shot(pose,src.clone(),None,None,clear,sr["ns"]))
            s.bound = torch.stack(decisions)
            self.requests = conservative(source,s.bound)
        try:
            return ContactGenerator.observe(self,fish,q,z,k)
        finally:
            del s.bound,self.requests,self.boxes


class VerifiedGenerator(ChoiceGenerator):
    """Unobservable parallax cannot authenticate an observation across an actor."""
    def decide(self,record,bound,src,pose,rays,rig):
        where,score,count,patch,moving = record
        abstain = count==0
        return super().decide((where,score,count,patch,moving|abstain),bound,src,pose,rays,rig)
