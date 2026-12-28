"""Diagnostic: reject static reads if a contributing sensor footprint is incomplete."""
import torch
from torch.nn import functional as F
from fine_recall import FineGenerator
from volume_visibility import SilhouetteSurround


def incomplete(uv,size,coarse):
    # Raw input ranges of A4 and D1, including each bilinear neighbour.
    stride,low,high = (4,8,9) if coarse else (2,2,3)
    pair = (uv+1)*(size/2/stride)-.5
    near,far = pair.floor()*stride-low,pair.ceil()*stride+high
    centre = (size-1)/2
    delta = torch.maximum((near-centre).abs(),(far-centre).abs())
    return delta.square().sum(-1)>=(size/2)**2


class Aperture(SilhouetteSurround):
    def project_depth(self,depth,rays=None):
        uv,ok = super().project_depth(depth,rays)
        src,z,k = self.sources
        coarse = rays is None
        step = 8 if coarse else 4
        grid = slice(step//2,None,step)
        d,key = z[:,grid,grid],k[:,grid,grid]
        static = (d>0)&((key==0)|(key>=1024))
        shift = self.delta if coarse else self.delta.repeat_interleave(2,3).repeat_interleave(2,4)
        return uv,ok&~(static[:,None,None]&incomplete(uv+shift,src.shape[-1],coarse))


class ApertureGenerator(FineGenerator):
    surround_type = Aperture
