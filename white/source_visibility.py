"""Opt-in frozen M replay with white geometry visibility at C4 and D4.

Neither an extra learned input nor a change to checkpoint keys. A source pixel
stores the first white surface's radial distance (m) and frame-local instance ID.
"""
import torch
from torch.nn import functional as F

from generator import Generator
from temporal import Surround


def first_surface(source, uv):
    """Keep distance and identity from the *same* texel, including at silhouettes."""
    n, cameras, slots, height, width, _ = uv.shape
    samples = F.grid_sample(source.flatten(0,1),uv.reshape(n*cameras,slots*height,width,2),
                            mode="nearest",padding_mode="zeros",align_corners=False)
    return samples.reshape(n,cameras,2,slots,height,width).unbind(2)


def support_surface(source, shifted, stride):
    """Nearest geometry in the local convolution + bilinear sampling footprint.

    Raw input spans of one feature are [4i-8,4i+9] at A4 and [2i-2,2i+3]
    at D1. Query each contributing neighbour; never average IDs or depths.
    Normalization across a channel group is not a local spatial read.
    """
    kernel,pad = {4:(18,8),2:(6,2)}[stride]
    n,c,slots,h,w,_ = shifted.shape
    distance,owner = source.flatten(0,1).unbind(1)
    depth = torch.where(distance>0,-distance,-torch.inf)
    values,indices = F.max_pool2d(depth[:,None],kernel,stride,pad,return_indices=True)
    ids = owner.flatten(1).gather(1,indices.flatten(1))
    fields = torch.stack([-values.flatten(1),ids],dim=1)
    height,width = values.shape[-2:]
    uv = shifted.reshape(n*c,-1,2)
    pos = (uv+1)*uv.new_tensor([width/2,height/2])-.5
    x,y = pos.unbind(-1)
    x0,y0 = x.floor().long(),y.floor().long()
    x1,y1 = x.ceil().long(),y.ceil().long()
    best = torch.full_like(x,torch.inf)
    nearest = torch.zeros_like(x)
    for u,v in ((x0,y0),(x1,y0),(x0,y1),(x1,y1)):
        index = (v*width+u).clamp(0,width*height-1)
        r,label = fields.gather(2,index[:,None].expand(-1,2,-1)).unbind(1)
        use = (u>=0)&(v>=0)&(u<width)&(v<height)&(r<best)
        best = torch.where(use,r,best)
        nearest = torch.where(use,label,nearest)
    shape = (n,c,slots,h,w)
    return best.reshape(shape),nearest.reshape(shape)


def visibility(source, nominal, shifted, expected, target_id, stride=None):
    # Reject blocked target rays across all four hypotheses, even shallow ones.
    # Separately reject an offset/hypothesis that moved onto a nearer object.
    slack = (.03*expected).clamp_min(.15)
    def classify(uv):
        distance,owner = first_surface(source,uv)
        hit = distance>0
        same = owner==target_id
        return hit & ~same & (distance+slack<expected), hit & same

    occluded,on_target = classify(nominal)
    crossed,on_sample = classify(shifted)
    blocked = occluded | crossed
    if stride is not None:
        near,owner = support_surface(source,shifted,stride)
        # A different, nearer object in the convolution neighbourhood is not
        # evidence of occlusion when both central rays hit the intended instance.
        mixed = (owner!=target_id) & (near+slack<expected)
        blocked = blocked | (mixed & ~(on_target & on_sample))
    return ~blocked


class VisibleSurround(Surround):
    def __init__(self,rig,width):
        super().__init__(rig,width)
        self.query.register_forward_hook(self._shift)
        self.sources = None
        self.delta = None

    def _shift(self,module,args,output):
        n,_,h,w = output.shape
        value = output.reshape(n,4,4,3,h,w)
        self.delta = value[:,:,:,:2].float().permute(0,1,2,4,5,3).tanh()*(16/320)

    def aggregate(self,f,q,z):
        result = super().aggregate(f,q,z)
        # Reuse exactly the shift returned to Generator.observe (grid minus uv).
        self.delta = result[2]
        return result

    def project_depth(self,depth,rays=None):
        uv,front = super().project_depth(depth,rays)
        if self.sources is None or self.delta is None:
            raise RuntimeError("Missing paired source geometry or offset")
        source,z,ids = self.sources
        coarse = rays is None
        stride = 8 if coarse else 4
        rays = self.rays if coarse else rays
        sub = slice(stride//2,None,stride)
        actual = z[:,sub,sub]
        target_id = ids[:,None,None,sub,sub]
        delta = self.delta
        if not coarse:
            delta = delta.repeat_interleave(2,3).repeat_interleave(2,4)
        with torch.autocast(uv.device.type,enabled=False):
            # Axial target Z -> ego FLU point -> Euclidean source range.
            xyz = actual[:,None]*rays + z.new_tensor([-8.,0.,6.])[:,None,None]
            centres = self.rig[:,:3]*z.new_tensor([1.,-1.,1.])
            difference = xyz[:,None]-centres[None,:,:,None,None]
            expected = torch.linalg.vector_norm(difference,dim=2,keepdim=True)
            keep = visibility(source,uv[:,:,:1],uv+delta,expected,target_id,4 if coarse else 2)
            # The legacy coarse fallback (60 m) is not a measured surface.
            keep = keep | (actual[:,None,None]<=0)
        return uv,front & keep


class VisibleGenerator(Generator):
    """Same M weights. Source buffers are consumed only by the visibility checks."""
    def __init__(self,rig,width=48):
        super().__init__(rig,mode="full",width=width)
        self.surround = VisibleSurround(rig,width)

    def forward(self,inputs,history=None,*,source):
        _,z,_,_,ids,*_ = inputs
        if source.shape!=(len(z),4,2,640,640) or source.dtype!=torch.float32 or source.device!=z.device:
            raise ValueError("Expected synchronized N x 4 x 2 x 640 x 640 float32 source views")
        if self.surround.sources is not None:
            raise RuntimeError("Source context already in use")
        self.surround.sources = (source,z,ids)
        try:
            return super().forward(inputs,history)
        finally:
            self.surround.sources = None
            self.surround.delta = None
