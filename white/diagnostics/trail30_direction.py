"""Check the remaining angular path after direct foreground rejection."""
import torch
from torch.nn import functional as F

from static_recall import RecallGenerator
from temporal import sample


class DirectionGenerator(RecallGenerator):
    def context(self,f,n):
        # The directional table has no position or depth. Use static support for
        # background queries only. Actor queries keep the original directions.
        initial = super().context(f,n)
        source,z,ids = self.surround.sources
        distance,owner = source.unbind(2)
        actor = (distance>0)&(owner>0)&(owner<1024)
        mask = F.max_pool2d(actor.float().flatten(0,1)[:,None],18,4,8)
        with torch.autocast(f.device.type,enabled=False):
            def directions(v):
                tokens = F.avg_pool2d(v,4).reshape(n,4,v.shape[1],-1).transpose(1,2).flatten(2)
                return tokens@self.directions
            count = directions(1-mask)
            bins = directions(f.float()*(1-mask))/count.clamp_min(1e-5)
            env = torch.cat([bins,count>0],1).reshape(n,self.width+1,8,32)
            padded = torch.cat([env[:,:,:,-1:],env,env[:,:,:,:1]],3)
        fixed = self.environment(sample(padded,self.angular_grid.expand(n,-1,-1,-1)))
        key = ids[:,None,4::8,4::8]
        return torch.where((key==0)|(key>=1024),fixed,initial)
