"""Hold the clean motion decisions fixed. Perturb only rays favouring the actor hypothesis."""
import gc
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from bearing_recall import ContactGenerator
from collect24 import digest,read,write
from diagnostics.corr32_boundary import BoundaryPair
from diagnostics.corr32_spread import record,NullGenerator
from observation_choice import VerifiedGenerator
from diagnostics.echo31_score import check
from diagnostics.layer_readout import Recorder
from diagnostics.trail30 import load,pixels,save,setup,windows
from diagnostics.trail30_score import load_frame
from source_visibility import first_surface,support_surface


class Capture(Recorder):
    def __call__(self,x,history):
        v,state = super().__call__(x,history)
        grid = v["fineGrid"][:,:,None]
        mass = v["mass"]
        rays = torch.stack([self.mask.float(),torch.zeros_like(self.mask,dtype=torch.float32)],2)
        centre = first_surface(rays,grid)[0][:,:,0]>0
        patch = support_surface(rays,grid,2)[0][:,:,0].isfinite()
        key = x[4][:,None,2::4,2::4]
        relevant = ((key==0)|(key>=1024))&(x[1][:,None,2::4,2::4]>0)&(mass>0)
        self.coverage = torch.stack([(relevant&mask).sum(1) for mask in (centre,patch)],1).byte().cpu().numpy()
        return v,state


class ControlledPair(BoundaryPair):
    def __init__(self,cfg,weights):
        self.rec = Capture(load(VerifiedGenerator,cfg,weights))
        self.empty = load(NullGenerator,cfg,weights)
        self.primary = self.secondary = None


def sparse(path,meta,t):
    p = check(path/f"sensor{t:03}.npz",meta["frames"][t]["sensor"])
    with np.load(p) as data:
        return torch.from_numpy(data["cyx"]).cuda().long(),torch.from_numpy(data["blocked"]).cuda()


@torch.inference_mode()
def replay(out,base,final):
    ref = read(final/"audit.json")
    a = read(base/"audit.json")
    assert digest(base/"audit.json")==ref["base"]
    assert all(digest(Path(p))==sha for p,sha in ref["source"].items())
    old = Path("runs/trail30g")
    contact = read(old/"audit.json")
    cfg,weights,info = setup(out,Path(ref["views"]))
    assert all(ref[k]==contact[k]==info[k] for k in ("weights","spec","sources","seed","config"))
    info["source"].update(ref["source"])
    info["source"][str(Path(__file__).relative_to(Path.cwd()))] = digest(Path(__file__))
    frames = [dict(ns=stamp,png={},reads={}) for _,stamp in info["spec"]["times"]]
    for kind in ("contact","boundary"):
        if kind=="contact":
            rec = Capture(load(ContactGenerator,cfg,weights))
        else:
            pair = ControlledPair(cfg,weights)
            rec = pair.rec
        for active in (False,True):
            if kind=="boundary" and active:
                pair.primary = pair.secondary = None
            state = None
            for start,x,src,sr in windows(cfg,info):
                mask = torch.zeros_like(src[:,:,0],dtype=torch.bool)
                locked = {}
                for i,row in enumerate(sr):
                    t = start+i
                    pos,vote = sparse(base,a,t)
                    idx,block = sparse(final,ref,t)
                    assert torch.equal(pos,idx) and not (vote&~block).any()
                    mask[i][tuple(pos)] = vote
                    locked[row["ns"]] = idx,block
                    frames[t]["rays"] = int(vote.sum())
                rec.mask = mask
                if active:
                    x = (torch.where(mask[:,:,None],(x[0]+40/127.5).clamp_max(1),x[0]),*x[1:])
                if kind=="contact":
                    v,state = record(rec,x,state,src,sr)
                    outputs = {"contact":v["H2"]}
                else:
                    def frozen(evidence,bound,source,pose,rays,rig):
                        positions,use = locked[sr[len(rec.net.evidence)]["ns"]]
                        assert torch.equal(torch.stack(evidence[0]),positions)
                        selected = torch.zeros_like(bound)
                        selected[:,0] = torch.inf
                        i,j,k = positions[:,use]
                        selected[i,:,j,k] = bound[i,:,j,k]
                        return selected,(*evidence[:4],use)
                    rec.net.decide = frozen
                    outputs = pair.step(x,src,sr)
                for key,batch in outputs.items():
                    for i,im in enumerate(pixels(batch)):
                        t = start+i
                        if active:
                            frames[t]["png"][key] = save(out,key,t,im)
                        else:
                            root,receipt = (old,contact) if key=="contact" else (final,ref)
                            assert np.array_equal(im,load_frame(root,key,t,receipt))
                if not active:
                    for i,bands in enumerate(rec.coverage):
                        p = out/f"{kind}{start+i:03}.npy"
                        with p.open("xb") as stream:
                            np.save(stream,bands)
                        frames[start+i]["reads"][kind] = digest(p)
            gc.collect()
        if kind=="contact":
            del v
        else:
            del pair
        del rec
        gc.collect()
    write(out/"audit.json",dict(**info,frames=frames,paths=[str(old),str(final)],
          clean=[digest(p/"audit.json") for p in (old,final)]))


def score(out,root):
    cv2.setNumThreads(1)
    probe = read(root/"audit.json")
    assert read(root/"execution.json")["exit_code"]==0
    old,new = map(Path,probe["paths"])
    left,right = [read(check(p/"audit.json",sha)) for p,sha in zip((old,new),probe["clean"],strict=True)]
    dst = Path(probe["spec"]["dst"])
    labels = read(check(dst/"supervision.json",probe["spec"]["labels"]))
    y,x = np.ogrid[:720,:1280]
    rows = []
    for t,row in enumerate(probe["frames"]):
        with np.load(check(dst/f"{t:03}.npz",labels[t]["mask"])) as data:
            sem = data["semantic"]
            static = data["target"]==0
        areas = dict(background=static,wall=(sem==4)&(x>=1050),rail=(sem==28)&(x<640),
                     crown=(x>=1060)&(x<1240)&(y>=340)&(y<407)&(sem==4),
                     rock=(x>=364)&(x<474)&(y>=166)&(y<243),
                     pole=(x>=455)&(x<550)&(y>=175)&(y<225))
        reads = [np.load(check(root/f"{k}{t:03}.npy",row["reads"][k])) for k in ("contact","boundary")]
        delta = []
        for key,p,r in (("contact",old,left),("verified",new,right),("boundary",new,right)):
            delta.append(cv2.absdiff(load_frame(root,key,t,probe),load_frame(p,key,t,r)))
        values = {}
        for k,m in areas.items():
            q = m[2::4,2::4]
            values[k] = [int(m.sum()),*[int(v[q].sum()) for bands in reads for v in bands],
                         *[float(e[m].sum()/3) for e in delta]]
        rows.append(values)
    summary = {}
    for key in rows[0]:
        value = np.sum([row[key] for row in rows],0)
        summary[key] = [*value[:5].astype(int).tolist(),*(value[5:]/value[0]).tolist()]
        print(key,summary[key])
    write(out/"result.json",dict(source=digest(Path(__file__)),probe=digest(root/"audit.json"),
          summary=summary,rows=rows))


if __name__=="__main__":
    out,mode,*args = sys.argv[1:]
    {"trace":replay,"score":score}[mode](Path(out),*map(Path,args))
