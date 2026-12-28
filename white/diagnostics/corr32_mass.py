"""Ablate loss of per-camera weight after a fine sight line is blocked."""
import torch

from fine_recall import FineGenerator
from source_visibility import first_surface
from volume_visibility import SilhouetteSurround


def renormalize(mass,valid,confirmed):
    """Condition on surviving cameras and the original null. Never amplify an unverified lens."""
    remaining = mass*valid
    null = (1-mass.sum(1)).clamp_min(0)
    left = remaining.sum(1)
    usable = ((remaining==0)|confirmed).all(1)&(left>0)&((mass>0)&~valid).any(1)
    return torch.where(usable,(null+left).clamp_min(1.e-7).reciprocal(),1.)


class MeasureSurround(SilhouetteSurround):
    def aggregate(self,f,q,z):
        result = super().aggregate(f,q,z)
        self.by_lens = result[1].view(len(z),4,4,90,160)
        return result

    def project_depth(self,depth,rays=None):
        uv,ok = super().project_depth(depth,rays)
        if rays is None:
            return uv,ok
        src,z,k = self.sources
        with torch.autocast(z.device.type,enabled=False):
            d,key = z[:,2::4,2::4],k[:,2::4,2::4]
            idx = self.by_lens.argmax(2,keepdim=True)
            expand = lambda v:v.repeat_interleave(2,3).repeat_interleave(2,4)
            indices = expand(idx)[...,None].expand(-1,-1,-1,-1,-1,2)
            grid = uv.gather(2,indices)+expand(self.delta).gather(2,indices)
            active = ok.gather(2,expand(idx))&(grid.square().sum(-1)<1)
            p = d[:,None]*rays+z.new_tensor([-8.,0.,6.])[:,None,None]
            origin = self.rig[:,:3]*z.new_tensor([1.,-1.,1.])
            distance = torch.linalg.vector_norm(p[:,None]-origin[None,:,:,None,None],dim=2,keepdim=True)
            def confirmed(coords):
                hit,owner = first_surface(src,coords)
                return (hit>0)&(key[:,None,None]==owner)&((hit-distance).abs()<=(.03*distance).clamp_min(.15))
            static = (d>0)&((key==0)|(key>=1024))
            match = confirmed(uv[:,:,:1])&confirmed(grid)&static[:,None,None]
            weights = self.by_lens.sum(2).repeat_interleave(2,2).repeat_interleave(2,3)
            self.correction = renormalize(weights,active[:,:,0],match[:,:,0])
        return uv,ok


class MassGenerator(FineGenerator):
    surround_type = MeasureSurround

    def _read(self,coarse,detail,*args):
        factor = self.surround.correction[len(self.stats)]
        detail.copy_((detail.float()*factor).to(detail.dtype))
        return super()._read(coarse,detail,*args)
