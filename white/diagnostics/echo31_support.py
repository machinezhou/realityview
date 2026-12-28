"""Audit the lost fine observations on a fixed replay and a development counterexample."""
from pathlib import Path
import sys

import numpy as np

from collect24 import digest, read, write


def trace(out,prev,new):
    import torch
    from torch.nn import functional as F
    from bearing_recall import ContactGenerator
    from diagnostics.layer_readout import Recorder
    from diagnostics.trail30 import load, pixels, setup, windows
    from diagnostics.trail30_score import load_frame
    from volume_visibility import VolumeGenerator

    refs = [read(p/"audit.json") for p in (prev,new)]
    cfg,weights,info = setup(out,Path(refs[0]["views"]))
    for r in refs:
        assert all(r[k]==info[k] for k in ("spec","weights","sources","config","seed"))
        assert all(digest(Path(p))==sha for p,sha in r["source"].items())
    frames = []
    with torch.inference_mode():
        nets = [Recorder(load(cls,cfg,weights)) for cls in (ContactGenerator,VolumeGenerator)]
        states = [None,None]
        for start,x,src,sr in windows(cfg,info):
            fields = {}
            for j,(root,key) in enumerate(((prev,"contact"),(new,"volume"))):
                rec = nets[j]
                hook = rec.net.register_forward_pre_hook(
                    lambda m,a,kw:(a,dict(kw,source=src,snapshots=sr)),with_kwargs=True)
                try:
                    v,states[j] = rec(x,states[j])
                    for i,im in enumerate(pixels(v["H2"])):
                        assert np.array_equal(im,load_frame(root,key,start+i,refs[j]))
                    fields[key] = v["mass"].sum(1)
                    fields[key+"_post"] = v["E3"][:,-1].float()
                    if j==0:
                        # Raw RGB at the most heavily weighted lens's selected D4 centre.
                        sample = F.grid_sample(x[0].flatten(0,1),v["fineGrid"].flatten(0,1),
                                               mode="nearest",align_corners=False)
                        best = v["mass"].argmax(1,keepdim=True)
                        rgb = sample.unflatten(0,(len(sr),4)).gather(1,best[:,:,None].expand(-1,-1,3,-1,-1))
                        fields["raw"] = ((rgb[:,0].permute(0,2,3,1)+1)*127.5).round().byte()
                        fields["static"] = (x[1][:,2::4,2::4]>0)&((x[4][:,2::4,2::4]==0)|(x[4][:,2::4,2::4]>=1024))
                finally:
                    hook.remove()
                    rec.data = {}
                del v
            for i in range(len(sr)):
                p = out/f"{start+i:03}.npz"
                np.savez(p,**{k:a[i].cpu().numpy() for k,a in fields.items()})
                frames.append(digest(p))
    write(out/"support.json",dict(source=digest(Path(__file__)),frames=frames,
        roots=[[str(p),digest(p/"audit.json")] for p in (prev,new)]))


def evaluate(path):
    from diagnostics.echo31_score import check
    from diagnostics.trail30_score import load_frame
    from rebuild.codec import decode_rgb

    receipt = read(path/"support.json")
    assert receipt["source"]==digest(Path(__file__)) and len(receipt["frames"])==100
    pair = [(Path(p),read(check(Path(p)/"audit.json",sha))) for p,sha in receipt["roots"]]
    spec = pair[0][1]["spec"]
    src,dst = Path(spec["src"]),Path(spec["dst"])
    labels = read(check(dst/"supervision.json",spec["labels"]))
    rows = []
    for t,sha in enumerate(receipt["frames"]):
        target = decode_rgb((src/f"{t:03}_gt.png").read_bytes(),(720,1280,3),labels[t]["gt"])[2::4,2::4]
        with np.load(check(dst/f"{t:03}.npz",labels[t]["mask"])) as data:
            sem = data["semantic"][2::4,2::4]
            bg = data["target"][2::4,2::4]==0
        def error(im):
            return abs(im.astype("i2")-target).mean(2)
        a,b = [error(load_frame(p,key,t,r)[2::4,2::4]) for (p,r),key in zip(pair,("contact","volume"),strict=True)]
        with np.load(check(path/f"{t:03}.npz",sha)) as stored:
            d = dict(stored)
        raw = error(d["raw"])
        lost = bg&d["static"]&(d["contact"]>.5)&(d["volume"]==0)
        hole = lost&(d["volume_post"].repeat(2,0).repeat(2,1)==0)
        y,x = np.ogrid[2:720:4,2:1280:4]
        groups = dict(all=bg,lost=lost,hole=hole,retained=lost&~hole,similar=lost&(raw<=10),
                      different=lost&(raw>30))
        for label in np.unique(sem[lost]):
            groups["class"+str(label)] = lost&(sem==label)
        if spec["split"]=="blind":
            groups["wall"] = lost&(x>=1050)&(sem==4)
            groups["crown"] = lost&(x>=1060)&(x<1240)&(y>=340)&(y<407)&(sem==4)
        rows.append({k:[int(m.sum()),float(a[m].sum()),float(b[m].sum()),
                        float(raw[m].sum()) if k!="all" else None] for k,m in groups.items() if m.any()})
    summary = {}
    for k in sorted(set().union(*rows)):
        vectors = [r[k] for r in rows if k in r]
        n = sum(v[0] for v in vectors)
        summary[k] = [n,len(vectors),sum(v[2]<v[1] for v in vectors),
                      *[sum(v[i] for v in vectors)/n for i in range(1,3 if k=="all" else 4)]]
    return dict(clip=spec["name"],support=digest(path/"support.json"),summary=summary,rows=rows)


if __name__=="__main__":
    mode,out,*paths = sys.argv[1:]
    if mode=="trace":
        trace(Path(out),*map(Path,paths))
    elif mode=="score":
        write(Path(out)/"loss.json",dict(source=digest(Path(__file__)),clips=[evaluate(Path(p)) for p in paths]))
    else:
        raise ValueError(mode)
