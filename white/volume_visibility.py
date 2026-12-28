"""Optional CARLA replay. Treat the SR box as an uncertainty volume, not a surface."""
import torch
from torch.nn import functional as F

from bearing_recall import BearingSurround, ContactGenerator
from source_visibility import first_surface
from static_recall import hidden, point_features, recover


def source_rays(rig,size):
    """Invert the equidistant projection in FLU. Return unit rays and valid disk."""
    line = (torch.arange(size,device=rig.device,dtype=rig.dtype)+.5)/(size/2)-1
    down,right = torch.meshgrid(line,line,indexing="ij")
    rho = torch.hypot(right,down)
    angle = rho*(torch.pi/2)
    scale = angle.sin()/rho.clamp_min(1.e-9)
    front = angle.cos()
    yaw = rig[:,3,None,None].deg2rad()
    side = right*scale
    return torch.stack([front*yaw.cos()-side*yaw.sin(),
                        -front*yaw.sin()-side*yaw.cos(),(-down*scale).expand(len(rig),-1,-1)],-1),rho<1


def box_exit(origin,rays,low,high):
    """Far face of a forward ray/box intersection. A miss returns infinity."""
    parallel = rays==0
    denom = torch.where(parallel,1.,rays)
    a,b = (low-origin)/denom,(high-origin)/denom
    start = torch.where(parallel,-torch.inf,torch.minimum(a,b)).amax(-1)
    stop = torch.where(parallel,torch.inf,torch.maximum(a,b)).amin(-1)
    miss = (parallel&((origin<low)|(origin>high))).any(-1)
    return torch.where(~miss&(stop>=start)&(stop>0),stop,torch.inf)


def volumes(snapshot,rig,rays,disk):
    """An off-axis eye should never inherit occlusion from the wrong camera."""
    origins = rig[:,:3]*rig.new_tensor([1.,-1.,1.])
    distance = rig.new_full(rays.shape[:-1],torch.inf)
    owners = torch.zeros_like(distance)
    for idx,actor in enumerate(snapshot["actors"],1):
        size = rig.new_tensor(actor["size"])
        low = size*rig.new_tensor([-.5,-.5,0.])
        rot = rig.new_tensor(actor["rotation"])
        o = (origins-rig.new_tensor(actor["bottom"]))@rot
        d = box_exit(o[:,None,None],rays@rot,low,low+size)
        # A camera mounted inside a volume cannot use that box as proof
        # that the entire image is blocked. Actual surface checks still apply.
        outside = ((o<low)|(o>low+size)).any(-1)
        take = disk&outside[:,None,None]&(d<distance)
        distance = torch.where(take,d,distance)
        owners = torch.where(take,idx,owners)
    return torch.stack([distance,owners],1)


def conservative(source,bound):
    """A veto table, never passed to recover() or stored as a measurement."""
    distance,owner = source.unbind(2)
    near = bound[:,:,0]
    use = ((owner==0)|(owner>=1024))&((near<distance)|((distance<=0)&near.isfinite()))
    return torch.where(use[:,:,None],bound,source)


class SilhouetteSurround(BearingSurround):
    def project_depth(self,depth,rays=None):
        uv,allowed = super().project_depth(depth,rays)
        _,z,ids = self.sources
        coarse = rays is None
        stride = 8 if coarse else 4
        sub = slice(stride//2,None,stride)
        actual = z[:,sub,sub]
        key = ids[:,sub,sub]
        s = self.delta if coarse else self.delta.repeat_interleave(2,3).repeat_interleave(2,4)
        with torch.autocast(z.device.type,enabled=False):
            p = actual[:,None]*(self.rays if coarse else rays)+z.new_tensor([-8.,0.,6.])[:,None,None]
            origin = self.rig[:,:3]*z.new_tensor([1.,-1.,1.])
            distance = torch.linalg.vector_norm(p[:,None]-origin[None,:,:,None,None],dim=2,keepdim=True)
            candidates = torch.cat([uv[:,:,:1],uv+s],2)
            near,_ = first_surface(self.bound,candidates)
            risk = (near>0)&(near+(.03*distance).clamp_min(.15)<distance)
            blocked = risk[:,:,:1]|risk[:,:,1:]
            static = (actual>0)&((key==0)|(key>=1024))
            reject = static[:,None,None]&blocked
        return uv,allowed&~reject


class VolumeGenerator(ContactGenerator):
    """Reject uncertain static rays and seek a verified observation of the same point."""
    surround_type = SilhouetteSurround

    def reset(self):
        super().reset()
        self.exclusions = {}

    def observe(self,fish,q,z,k):
        s = self.surround
        source = s.sources[0]
        with torch.autocast(z.device.type,enabled=False):
            rays,disk = source_rays(s.rig,source.shape[-1])
            s.bound = torch.stack([volumes(frame,s.rig,rays,disk) for frame in self.snapshots])
            self.requests = conservative(source,s.bound)
        try:
            return super().observe(fish,q,z,k)
        finally:
            del s.bound,self.requests

    def _read(self,coarse,detail,mass,prior,z,k,pose,source,snapshot):
        # The cache is appended after _read. Apply the paired support mask
        # before the first use, including within a vectorized four-frame block.
        if self.cache and self.cache[-1].time in self.exclusions:
            shot = self.cache[-1]
            shot.clear *= self.exclusions.pop(shot.time)
        now = snapshot["ns"]
        if not self.cache or now-self.cache[-1].time>=399_999_000:
            d,owner = self.requests[len(self.stats)].unbind(1)
            possible = (d>0)&(owner>0)&(owner<1024)
            # Same A4 footprint and interpolation clearance as the parent cache.
            mask = F.max_pool2d(possible.float()[:,None],(1,27),1,(0,13))
            self.exclusions[now] = 1-F.max_pool2d(mask,(27,1),1,(13,0))
        request = self.requests[len(self.stats)]
        stats = super()._read(coarse,detail,mass,prior,z,k,pose,request,snapshot)
        return self._alternate(stats,coarse,detail,mass,prior,z,k,pose,request,snapshot)

    def _alternate(self,stats,coarse,detail,mass,prior,z,k,pose,request,snapshot):
        holes,age,alpha = stats
        extra = torch.zeros_like(age)
        keys = k[4::8,4::8]
        eligible = (keys>=1024)|(keys==0)
        y,x = torch.where((holes>0)&(age==0)&eligible)
        rig = self.surround.rig
        origin = z.new_tensor([-8,0,6])
        points = self.surround.rays[:,y,x].T*z[4::8,4::8][y,x,None]+origin
        ids = keys[y,x]
        trust = self.confidence(points,ids,snapshot["actors"])
        # At this point the entire cache for the original sight lines has failed.
        # Search other actual observations of the same static point, never a
        # neighbouring point on the same wall. Road illumination can change.
        pending = torch.where(trust>0)[0]
        for shot in reversed(self.cache):
            if not len(pending):
                break
            uv,verified = recover(points[pending],ids[pending],pose,shot,rig)
            good = verified.any(0)
            chosen,pending = pending[good],pending[~good]
            if not len(chosen):
                continue
            uv = uv[:,good]
            cam = (2*verified[:,good].float()-uv.square().sum(-1).clamp_max(1)).argmax(0)
            row,col = y[chosen],x[chosen]
            low = point_features(shot.low,uv,cam)
            local = self.surround.match(low.T[None,:,None].float()).flatten()
            null = (1-mass[row,col]).clamp(0,1)
            w = torch.sigmoid(local+prior[cam,row,col]+null.log())*trust[chosen]
            old = coarse[:self.width,row,col].T
            coarse[:self.width,row,col] = torch.lerp(old.float(),low.float(),w[:,None]).T.to(old.dtype)
            coarse[-1,row,col] = (1-null*(1-w)).to(coarse.dtype)
            age[row,col] = (snapshot["ns"]-shot.time)/1.e9
            alpha[row,col] = w
            extra[row,col] = 1

            # Recheck present occlusion and past correspondence on each fine ray.
            yy = 2*row.repeat_interleave(4)+row.new_tensor([0,0,1,1]).repeat(len(row))
            xx = 2*col.repeat_interleave(4)+col.new_tensor([0,1,0,1]).repeat(len(row))
            key = k[4*yy+2,4*xx+2]
            dep = z[4*yy+2,4*xx+2]
            xyz = self.fine_rays[:,yy,xx].T*dep[:,None]+origin
            blocked,_ = hidden(xyz,key,request,rig)
            grid,agree = recover(xyz,key,pose,shot,rig)
            lens = cam.repeat_interleave(4)
            ok = blocked&(key==ids[chosen].repeat_interleave(4))&(dep>0)
            ok &= agree[lens,torch.arange(len(lens),device=z.device)]
            val = point_features(shot.high,grid,lens)
            value = detail[:,yy,xx].T
            blend = ok*w.repeat_interleave(4)
            detail[:,yy,xx] = torch.lerp(value.float(),val.float(),blend[:,None]).T.to(value.dtype)
        return torch.cat([stats,extra[None]])
