"""Look up missing D6 observations independently of the parent coarse slot."""
import torch
from torch.nn import functional as F

from motion_visibility import MotionGenerator
from static_recall import hidden, point_features, recover


class FineGenerator(MotionGenerator):
    def _read(self,coarse,detail,mass,prior,z,k,pose,source,snapshot):
        stats = super()._read(coarse,detail,mass,prior,z,k,pose,source,snapshot)
        # A fine point and its coarse parent can have different visibility.
        # Preserve every observation already made, including prior cache hits.
        request = self.requests[len(self.stats)]
        key = k[2::4,2::4]
        dep = z[2::4,2::4]
        static = (dep>0)&((key==0)|(key>=1024))
        paired = key==k[4::8,4::8].repeat_interleave(2,0).repeat_interleave(2,1)
        absent = ~(detail!=0).any(0)
        y,x = torch.where(static&paired&absent)
        xyz = self.fine_rays[:,y,x].T*dep[y,x,None]+z.new_tensor([-8,0,6])
        ids = key[y,x]
        rig = self.surround.rig
        occluded,_ = hidden(xyz,ids,request,rig)
        trust = self.confidence(xyz,ids,snapshot["actors"])
        pending = torch.where(occluded&(trust>0))[0]
        assigned = torch.zeros_like(dep)
        for shot in reversed(self.cache):
            if not len(pending):
                break
            uv,verified = recover(xyz[pending],ids[pending],pose,shot,rig)
            good = verified.any(0)
            take,pending = pending[good],pending[~good]
            if not len(take):
                continue
            grid = uv[:,good]
            cam = (2*verified[:,good].float()-grid.square().sum(-1).clamp_max(1)).argmax(0)
            row,col = y[take],x[take]
            low = point_features(shot.low,grid,cam)
            local = self.surround.match(low.T[None,:,None].float()).flatten()
            # No nonzero detail slot remains. Compete against the original null logit.
            w = torch.sigmoid(local+prior[cam,row//2,col//2])*trust[take]
            high = point_features(shot.high,grid,cam)
            detail[:,row,col] = (high.float()*w[:,None]).T.to(detail.dtype)
            assigned[row,col] = w
        counts = F.avg_pool2d((assigned>0).float()[None],2,2)*4
        return torch.cat([stats,counts])
