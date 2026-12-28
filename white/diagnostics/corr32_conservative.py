"""Opposite decision under uncertainty. Release box risk only on verified parallax."""
import torch

from bearing_recall import ContactGenerator
from fine_recall import FineGenerator
from motion_visibility import moving_surface
from volume_visibility import conservative,source_rays,volumes


def release(bound,evidence):
    where,score,count,patch,_ = evidence
    keep = (count>0)&(score<0)&(patch< -1/3)
    filtered = bound.clone()
    cam,y,x = (a[keep] for a in where)
    filtered[cam,0,y,x] = torch.inf
    filtered[cam,1,y,x] = 0
    return filtered,(where,score,count,patch,~keep)


class ConservativeGenerator(FineGenerator):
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
                candidate,record = release(bound,record)
                decisions.append(candidate)
                self.evidence.append(record)
                self.bank.append((image,src.clone(),sr))
            s.bound = torch.stack(decisions)
            self.requests = conservative(source,s.bound)
        try:
            return ContactGenerator.observe(self,fish,q,z,k)
        finally:
            del s.bound,self.requests,self.boxes
