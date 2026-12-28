"""Seal actual fine selections and compare only after replay to reference and earlier losses."""
from pathlib import Path
import sys

import numpy as np

from collect24 import digest, read, write
from diagnostics.echo31_score import check
from diagnostics.trail30_score import load_frame


def trace(out,path):
    import importlib
    import torch
    from diagnostics.layer_readout import Recorder
    from diagnostics.trail30 import load, pixels, setup, windows
    from source_visibility import first_surface
    from temporal import Surround

    ref = read(path/"audit.json")
    cfg,weights,info = setup(out,Path(ref["views"]))
    assert all(ref[k]==info[k] for k in ("spec","sources","weights","config","seed"))
    assert all(digest(Path(p))==sha for p,sha in ref["source"].items())
    module,name = ref["entry"].rsplit(".",1)
    net = load(getattr(importlib.import_module(module),name),cfg,weights)
    record = Recorder(net)
    state = None
    frames = []
    with torch.inference_mode():
        for start,x,src,sr in windows(cfg,info):
            hook = net.register_forward_pre_hook(
                lambda m,a,kw:(a,dict(kw,source=src,snapshots=sr)),with_kwargs=True)
            try:
                v,state = record(x,state)
                z = x[1][:,None,2::4,2::4]
                ids = x[4][:,None,2::4,2::4]
                nominal,_ = Surround.project_depth(net.surround,z,net.fine_rays)
                uv = v["fineGrid"][:,:,None]
                d0,k0 = first_surface(src,nominal)
                d1,k1 = first_surface(src,uv)
                p = z*net.fine_rays+z.new_tensor([-8.,0.,6.])[:,None,None]
                origin = net.surround.rig[:,:3]*z.new_tensor([1.,-1.,1.])
                r = torch.linalg.vector_norm(p[:,None]-origin[None,:,:,None,None],dim=2)
                tol = (.03*r).clamp_min(.15)
                def matches(d,k):
                    return (k[:,:,0]==ids)&(d[:,:,0]>0)&((d[:,:,0]-r).abs()<=tol)
                fields = dict(mass=v["mass"].half(),coarse=v["E3"][:,-1].half(),
                              detail=v["D6"].abs().amax(1).half(),empty=(v["D6"]==0).all(1),
                              agree=matches(d0,k0)&matches(d1,k1),key=ids[:,0].int())
                for i,im in enumerate(pixels(v["H2"])):
                    t = start+i
                    assert np.array_equal(im,load_frame(path,ref["variant"],t,ref))
                    values = {key:value[i].cpu().numpy() for key,value in fields.items()}
                    if t in (0,25,49,85):
                        values.update(uv=((uv[i,:,0]+1)*320).cpu().numpy(),
                                      nominal=((nominal[i,:,0]+1)*320).cpu().numpy(),
                                      seen=d1[i,:,0].cpu().numpy(),observed=k1[i,:,0].int().cpu().numpy(),
                                      expected=r[i].cpu().numpy(),gate=v["G2"][i,0].float().cpu().numpy())
                    fname = out/f"{t:03}.npz"
                    with fname.open("xb") as f:
                        np.savez(f,**values)
                    frames.append(digest(fname))
            finally:
                hook.remove()
                record.data = {}
            del v
    write(out/"sensor.json",dict(base=str(path),audit=digest(path/"audit.json"),source=digest(Path(__file__)),frames=frames))


def measure(root,path):
    from diagnostics.corr32_score import baseline
    from rebuild.codec import decode_rgb

    rec = read(path/"sensor.json")
    trial = Path(rec["base"])
    ref = read(check(trial/"audit.json",rec["audit"]))
    spec = ref["spec"]
    a,b,_ = baseline(spec)
    old = read(root/"support.json")
    assert all(sha==digest(p/"audit.json") for p,(_,sha) in zip((a,b),old["roots"],strict=True))
    src,dst = Path(spec["src"]),Path(spec["dst"])
    labels = read(check(dst/"supervision.json",spec["labels"]))
    versions = [(a,"contact",read(a/"audit.json")),(b,"volume",read(b/"audit.json")),(trial,ref["variant"],ref)]
    rows = []
    for t in range(100):
        with np.load(check(root/f"{t:03}.npz",old["frames"][t])) as data:
            prev = dict(data)
        with np.load(check(path/f"{t:03}.npz",rec["frames"][t])) as data:
            total = data["mass"].astype("f4").sum(0)
            empty = data["empty"]
            confirmed = (data["agree"]&(data["mass"]>0)).any(0)
        with np.load(check(dst/f"{t:03}.npz",labels[t]["mask"])) as data:
            bg = data["target"][2::4,2::4]==0
            sem = data["semantic"][2::4,2::4]
        gt = decode_rgb((src/f"{t:03}_gt.png").read_bytes(),(720,1280,3),labels[t]["gt"])[2::4,2::4]
        def err(im):
            return abs(im.astype("i2")-gt).mean(2)
        errors = [err(load_frame(p,key,t,r)[2::4,2::4]) for p,key,r in versions]
        original = bg&prev["static"]&(prev["contact"]>.5)
        lost = original&(prev["volume"]==0)
        regions = dict(lost=lost,similar=lost&(err(prev["raw"])<=10),new_loss=original&(total==0),
                       building=lost&(sem==3),wall=lost&(sem==4),road=lost&(sem==1))
        row = {}
        for k,m in regions.items():
            if m.any():
                row[k] = [int(m.sum()),int((m&(total>0)).sum()),int((m&confirmed).sum()),
                          int((m&empty).sum()),*[float(e[m].sum()) for e in errors]]
        rows.append(row)
    summary = {k:np.sum([r[k] for r in rows if k in r],0).tolist() for k in sorted(set().union(*rows))}
    for k,v in summary.items():
        print(spec["name"],k,v[:4],np.round(np.array(v[4:])/v[0],3))
    return dict(name=spec["name"],old=digest(root/"support.json"),sensor=digest(path/"sensor.json"),
                summary=summary,rows=rows)


if __name__=="__main__":
    out,mode,*args = sys.argv[1:]
    if mode=="trace":
        trace(Path(out),Path(args[0]))
    elif mode=="score":
        write(Path(out)/"support.json",dict(source=digest(Path(__file__)),
              clips=[measure(Path(p),Path(q)) for p,q in zip(args[::2],args[1::2],strict=True)]))
    else:
        raise ValueError(mode)
