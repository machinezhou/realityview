"""Frozen ablations of sensor support, history and feature transport. Never train."""
import torch
from torch.nn import functional as F

from bearing_recall import BearingSurround,ContactGenerator
from motion_visibility import MotionGenerator
from source_visibility import support_surface
from volume_visibility import SilhouetteSurround,VolumeGenerator


class DetailSupport(SilhouetteSurround):
    """D1 convolution has a 6-pixel field. Test the four actual D4 contributors."""
    def project_depth(self,depth,rays=None):
        uv,ok = super().project_depth(depth,rays)
        if rays is None:
            return uv,ok
        _,z,ids = self.sources
        with torch.autocast(z.device.type,enabled=False):
            d,k = z[:,2::4,2::4],ids[:,2::4,2::4]
            static = (d>0)&((k==0)|(k>=1024))
            origin = self.rig[:,:3]*z.new_tensor([1.,-1.,1.])
            world = d[:,None]*rays+z.new_tensor([-8.,0.,6.])[:,None,None]
            distance = torch.linalg.vector_norm(world[:,None]-origin[None,:,:,None,None],dim=2,keepdim=True)
            shifted = uv+self.delta.repeat_interleave(2,3).repeat_interleave(2,4)
            near,_ = support_surface(self.bound,shifted,2)
            reject = static[:,None,None]&(near+(.03*distance).clamp_min(.15)<distance)
        return uv,ok&~reject


class DetailGenerator(MotionGenerator):
    surround_type = DetailSupport


class SameLens(MotionGenerator):
    """Disable the alternate-lens lookup only."""
    def _alternate(self,stats,*args):
        return torch.cat([stats,torch.zeros_like(stats[:1])])


class OtherLens(VolumeGenerator):
    """Control: allow the alternate lens without additional motion vetoes."""
    surround_type = BearingSurround

    def observe(self,fish,q,z,k):
        self.requests = self.surround.sources[0]
        try:
            return ContactGenerator.observe(self,fish,q,z,k)
        finally:
            del self.requests


class NoRecall(MotionGenerator):
    """Disable static recall only. E5 and unknown-depth bearing recall are unchanged."""
    def _read(self,coarse,detail,mass,*args):
        return torch.zeros_like(mass)[None].expand(4,-1,-1)


class NoHistory(MotionGenerator):
    """Zero E5, retaining both sensor caches."""
    def warp_history(self,history,offset,valid):
        self._cursor += 1
        return torch.zeros_like(history)
