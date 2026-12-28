"""Causal test for a silhouette candidate. Only sensor RGB, SR and measured white surfaces."""
from collections import deque

import numpy as np
import torch
from torch.nn import functional as F

from bearing_recall import ContactGenerator
from volume_visibility import VolumeGenerator, conservative, source_rays, volumes


def track_motion(now,old,like):
    """Current ego coordinates -> earlier ego coordinates under each rigid hypothesis."""
    static = np.linalg.solve(np.asarray(old["ego"]),np.asarray(now["ego"]))
    prior = {a["track"]:a for a in old["actors"]}
    transforms = [static]
    for a in now["actors"]:
        b = prior.get(a["track"])
        if b is None:
            transforms.append(np.full((4,4),np.nan))
            continue
        mat = np.eye(4)
        mat[:3,:3] = np.asarray(b["rotation"])@np.asarray(a["rotation"]).T
        mat[:3,3] = np.asarray(b["bottom"])-mat[:3,:3]@np.asarray(a["bottom"])
        transforms.append(mat)
    return like.new_tensor(np.stack(transforms))


def project_one(p,rig):
    """Paired points and cameras. As in static_recall.project, use left-positive ego Y."""
    ox,oy,oz,yaw = rig.unbind(-1)
    x,y,z = p.unbind(-1)
    a = yaw.deg2rad()
    forward = (x-ox)*a.cos()-(y+oy)*a.sin()
    right = -(x-ox)*a.sin()-(y+oy)*a.cos()
    down = oz-z
    r = torch.hypot(right,down).clamp_min(1.e-6)
    f = (2/torch.pi)*torch.atan2(r,forward)/r
    return torch.stack([right*f,down*f],-1),torch.hypot(forward,r),forward>0


def interval(origins,directions,owner,snapshot):
    """Entry range in the selected box. Its exit is already known to be forward."""
    desc = snapshot["actors"]
    at = owner-1
    rot = origins.new_tensor([a["rotation"] for a in desc])[at]
    base = origins.new_tensor([a["bottom"] for a in desc])[at]
    size = origins.new_tensor([a["size"] for a in desc])[at]
    pos = ((origins-base)[:,None]@rot)[:,0]
    direct = (directions[:,None]@rot)[:,0]
    low = size*size.new_tensor([-.5,-.5,0.])
    near = torch.where(direct>0,low,low+size)
    return torch.where(direct==0,-torch.inf,(near-pos)/direct).amax(-1).clamp_min(0)


def texel(rgb,cam,grid,reference=None):
    """Read the same lens at a sub-pixel location, with align_corners=False."""
    n = rgb.shape[-1]
    pos = ((grid+1)*(n/2)-.5).nan_to_num(0).clamp(0,n-1)
    u,v = pos.unbind(-1)
    x,y = u.long(),v.long()
    xx,yy = (x+1).clamp_max(n-1),(y+1).clamp_max(n-1)
    values = rgb.permute(0,2,3,1)
    tl,tr,bl,br = values[cam,y,x],values[cam,y,xx],values[cam,yy,x],values[cam,yy,xx]
    top = torch.lerp(tl,tr,(u-x)[:,None])
    bottom = torch.lerp(bl,br,(u-x)[:,None])
    colour = torch.lerp(top,bottom,(v-y)[:,None])
    if reference is None:
        return colour
    # Projecting through two discretized sensor views carries subpixel error.
    # Give the background the benefit of any one of the four sensor samples.
    options = torch.stack([colour,tl,tr,bl,br],1)
    return (options-reference[:,None]).abs().mean(-1).amin(-1)


def compare(rgb,key,cam,rig,history,now,owner,world,body):
    """A positive vote favours the tracked object. Invalid comparisons abstain."""
    prior,source,then = history
    mats = track_motion(now,then,rig)
    b = world@mats[0,:3,:3].T+mats[0,:3,3]
    transforms = mats[owner,:3]
    a = body@transforms[:,:,:3].transpose(1,2)+transforms[:,None,:,3]
    bg,dist,visible = project_one(b,rig)
    fg,fgdist,inside = project_one(a,rig[:,None])
    size = prior.shape[-1]
    x,y = ((bg+1)*(size/2)).long().clamp(0,size-1).unbind(-1)
    d,k = source[cam,:,y,x].unbind(1)
    same = (d>0)&(k==key)&((d-dist).abs()<=(.03*dist).clamp_min(.15))
    # The hypotheses must differ by at least a sensor sample even allowing
    # for uncertainty in depth on the tracked object. Never score missing tracks.
    sep = torch.linalg.vector_norm(fg-bg[:,None],dim=-1)*(size/2)
    # A third surface can hide a projected body point. Use the previous
    # local index of its track, even when the actor list changed order.
    lookup = {a["track"]:i for i,a in enumerate(then["actors"],1)}
    previous = key.new_tensor([0]+[lookup.get(a["track"],-1) for a in now["actors"]])
    u,v = ((fg+1)*(size/2)).nan_to_num(0).long().clamp(0,size-1).unbind(-1)
    seen,who = source[cam[:,None],:,v,u].unbind(-1)
    other = (who!=previous[owner,None])&(seen>0)&(seen+(.03*fgdist).clamp_min(.15)<fgdist)
    usable = inside&~other
    valid = visible&same&usable.any(-1)&(sep.amin(-1)>=1)
    background = texel(prior,cam,bg,rgb)
    cams = cam[:,None].expand(-1,fg.shape[1]).flatten()
    values = texel(prior,cams,fg.flatten(0,1)).view_as(a)
    moving = (values-rgb[:,None]).abs().mean(-1).masked_fill(~usable,torch.inf).amin(-1)
    moving = torch.where(valid,moving,0)
    # RGB is in 8-bit units. Add one quantization step to each term.
    vote = (background-moving)/(background+moving+2)
    return torch.where(valid,vote,0),valid


def consensus(where,idx,key,votes,count):
    """Pool within the local D1 footprint, only across the same hypotheses."""
    cam,y,x = where
    grid = torch.zeros_like(idx)
    mass = torch.zeros_like(idx)
    grid[where],mass[where] = votes,count
    offsets = torch.arange(-2,3,device=idx.device)
    yy = y[:,None,None]+offsets[None,:,None]
    xx = x[:,None,None]+offsets[None,None,:]
    valid = (yy>=0)&(yy<idx.shape[1])&(xx>=0)&(xx<idx.shape[2])
    address = (cam[:,None,None],yy.clamp(0,idx.shape[1]-1),xx.clamp(0,idx.shape[2]-1))
    valid &= (idx[address]==idx[where][:,None,None])&(key[address]==key[where][:,None,None])
    weight = (valid*mass[address]).sum((1,2))
    return (valid*grid[address]).sum((1,2))/weight.clamp_min(1)


def moving_surface(image,source,snapshot,rig,rays,bound,bank):
    """Only add a veto where the static measurement loses to tracked motion."""
    d,key = source.unbind(1)
    far,idx = bound.unbind(1)
    possible = (idx>0)&((key==0)|(key>=1024))&(d>far+(.03*d).clamp_min(.15))
    cam,y,x = torch.where(possible)
    where = (cam,y,x)
    candidate = bound.clone()
    candidate[:,0] = torch.inf
    candidate[:,1] = 0
    if not len(cam) or not bank:
        zero = d.new_zeros(len(cam))
        return candidate,(where,zero,zero,zero,zero.bool())
    direction = rays[where]
    lens = rig[cam]
    origin = lens[:,:3]*lens.new_tensor([1.,-1.,1.])
    owner = idx[where].long()
    world = origin+direction*d[where][:,None]
    entry = interval(origin,direction,owner,snapshot)
    end = far[where]
    depths = torch.stack([entry,(entry+end)/2,end],1)
    body = origin[:,None]+direction[:,None]*depths[:,:,None]
    current = image[cam,:,y,x]
    votes = torch.zeros_like(entry)
    count = torch.zeros_like(entry)
    for lag in (1,3,6):
        if len(bank)>=lag:
            vote,valid = compare(current,key[where],cam,lens,bank[-lag],snapshot,owner,world,body)
            votes += vote
            count += valid
    score = votes/count.clamp_min(1)
    # Require a two-to-one photometric margin. At equality or in doubt keep
    # the existing first-surface decision. A box alone can never veto a ray.
    patch = consensus(where,idx,key,votes,count)
    use = (count>0)&(score>0)&(patch>1/3)
    candidate[cam[use],:,y[use],x[use]] = bound[cam[use],:,y[use],x[use]]
    return candidate,(where,score,count,patch,use)


class MotionGenerator(VolumeGenerator):
    """Use a temporal comparison to resolve uncertain rays before C4 and D4."""
    def reset(self):
        super().reset()
        self.bank = deque(maxlen=6)

    def _read(self,*args):
        result = super()._read(*args)
        time = args[-1]["ns"]
        if time in self.exclusions:
            # A rejected measurement must not return via an old feature.
            # Unknown views remain usable live, but cannot certify the cache.
            possible = self.boxes[len(self.stats)][:,0].isfinite()
            mask = F.max_pool2d(possible.float()[:,None],(1,27),1,(0,13))
            self.exclusions[time] *= 1-F.max_pool2d(mask,(27,1),1,(13,0))
        return result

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
                candidate,record = moving_surface(image,src,sr,s.rig,rays,bound,self.bank)
                decisions.append(candidate)
                self.evidence.append(record)
                self.bank.append((image,src.clone(),sr))
            s.bound = torch.stack(decisions)
            self.requests = conservative(source,s.bound)
        try:
            return ContactGenerator.observe(self,fish,q,z,k)
        finally:
            del s.bound,self.requests,self.boxes
