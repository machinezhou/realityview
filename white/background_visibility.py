"""Optional frozen M path. Do not project tracked foreground into unmapped space."""
import torch
from torch.nn import functional as F

from history_visibility import HistoryGenerator
from source_visibility import VisibleSurround


def actor_footprint(source, grid):
    """Which A4 queries use an input footprint overlapping a known actor?

    Each A4 feature at (i,j) covers columns 4i-8 ... 4i+9, likewise for rows.
    A bilinear query can use four such features. Pool a binary mask, not distance:
    the closest texel in a mixed footprint can itself be a different background.
    """
    n,c,slots,h,w,_ = grid.shape
    distance,owner = source.unbind(2)
    actor = (distance>0)&(owner>0)&(owner<1024)
    occupied = F.max_pool2d(actor.float().flatten(0,1)[:,None],18,4,8)
    used = F.grid_sample(occupied,grid.reshape(n*c,slots*h,w,2).float(),align_corners=False)
    return used.reshape(n,c,slots,h,w)>0


class BackgroundSurround(VisibleSurround):
    def project_depth(self,depth,rays=None):
        uv,allowed = super().project_depth(depth,rays)
        if rays is None:
            source,z,_ = self.sources
            missing = z[:,None,None,4::8,4::8]<=0
            # 60 m and the shallower depths are search hypotheses, never evidence
            # of a measured wall. Keep untracked candidates and the null option.
            with torch.autocast(uv.device.type,enabled=False):
                contaminated = actor_footprint(source,uv+self.delta)
            allowed = allowed & ~(missing & contaminated)
        return uv,allowed


class BackgroundGenerator(HistoryGenerator):
    def __init__(self,rig,width=48):
        super().__init__(rig,width)
        self.surround = BackgroundSurround(rig,width)
