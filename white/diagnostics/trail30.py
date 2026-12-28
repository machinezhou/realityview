"""Freeze M and intervene at the recorded E1, D6, E3 and E5 boundaries.

No evaluation arrays loaded in this process. Diagnostic branches never feed replay.
"""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from collect24 import digest, guard, read, write
from diagnostics.layer_readout import Recorder
from diagnostics.occlusion29 import CLIP, STAGE, read_sources, run_recorded
from diagnostics.report27 import verify
from expand.reader import MixedReader
from fit_data import to_device
from history_visibility import HistoryGenerator
from overfit import pixels
from rebuild.reader import model_tuple
from rebuild.windows import stack
from source_visibility import VisibleGenerator, first_surface

ARCHIVE = Path("runs/occ29c")
VIEWS = Path("runs/src29a")


def setup(out, views):
    if not (out/"execution.json").is_file():
        raise ValueError("Use bounded_run.py")
    guard(12_000_000_000)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cfg,res = verify(STAGE)
    torch.manual_seed(cfg["seed"])
    meta = read(views/"sources.json")
    spec = next(s for s in read(Path(cfg["catalog"])) if s["name"]==meta["clip"])
    assert spec["split"] in {"dev","blind"} and spec["input_sha"]==meta["inputs"]
    assert res["best_epoch"]==16 and cfg["catalog_sha"]==meta["catalog"]
    assert meta["rig"]==digest(Path(spec["src"])/"rig.json")
    assert read(Path(spec["src"])/"rig.json")["rig"]==cfg["rig"]
    assert meta["lut"]==digest(Path("white/capture.py"))
    assert meta["script"]==digest(Path("white/rebuild/source_views.py"))
    assert len(spec["times"])==len(meta["frames"])==100
    assert all(b[0]==a[0]+1 and abs(b[1]-a[1]-10**8)<1000
               for a,b in zip(spec["times"],spec["times"][1:]))
    weights = torch.load(STAGE/"best16.pt",map_location="cpu",weights_only=True)["net"]
    paths = [Path(__file__),Path("white/history_visibility.py"),Path("white/source_visibility.py"),
             Path("white/diagnostics/layer_readout.py"),Path("white/diagnostics/occlusion29.py")]
    receipt = dict(spec=spec,weights=res["best_sha"],config=digest(STAGE/"config.json"),
                   source={str(p):digest(p) for p in paths},views=str(views),
                   sources=digest(views/"sources.json"),seed=cfg["seed"],torch=str(torch.__version__))
    return cfg,weights,receipt


def load(cls,cfg,weights):
    net = cls(cfg["rig"]).cuda().to(memory_format=torch.channels_last)
    net.load_state_dict(weights,strict=True)
    return net.eval().requires_grad_(False)


def windows(cfg, receipt):
    spec,views = receipt["spec"],Path(receipt["views"])
    meta = read(views/"sources.json")
    with MixedReader(Path(cfg["catalog"])) as reader:
        for start in range(0,100,4):
            source = read_sources(views,meta,spec,start)
            steps = range(start,start+4)
            sr = [read(Path(spec["dst"])/"input"/f"{t:03}.json") for t in steps]
            cpu = stack([model_tuple(reader.read(spec["name"],t)) for t in steps])
            x = to_device(cpu)
            assert torch.equal(((x[0]+1)*127.5).round().byte().permute(0,1,3,4,2),cpu[0].cuda())
            yield start,x,source,sr


def save(root,key,t,im):
    path = root/key/f"{t:03}.png"
    path.parent.mkdir(exist_ok=True)
    with path.open("xb") as f:
        f.write(cv2.imencode(".png",im[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,1])[1])
    return digest(path)


def archive(t,idx):
    path = ARCHIVE/("before","after")[idx]/f"{t:03}.png"
    assert digest(path)==read(ARCHIVE/"result.json")["frames"][t]["sha"][idx]
    return cv2.imread(str(path))[:,:,::-1]


def intervention(net,x,source,state,base,alt,branch):
    # Reuse exactly the reference tensors. Replace one branch only. In the
    # history-only branch inject perturbed E5 for each step, never the current fish.
    coarse,detail = base["E3"].clone(),base["D6"]
    if branch=="D6":
        detail = alt["D6"]
    elif branch=="E1":
        coarse[:,:48] = alt["E1"]
    elif branch=="context":
        coarse[:,48:] = alt["E3"][:,48:]
    elif branch in ("past","reset"):
        e5 = alt["E5"] if branch=="past" else torch.zeros_like(base["E5"])
        stream = iter(e5.split(1))
        net.warp_history = lambda *args: next(stream)
        state = torch.zeros_like(e5[:1])
    else:
        raise ValueError(branch)
    net.observe = lambda *args: (coarse,detail)
    try:
        rgb,_,state,_,_ = net(x,state,source=source)
        return pixels(rgb),state
    finally:
        del net.observe
        if branch in ("past","reset"):
            del net.warp_history


def tables(data,source,x,net):
    n = len(source)
    outputs = {}
    for step in (8,4):
        sl = slice(step//2,None,step)
        z = x[1][:,None,sl,sl]
        ids = x[4][:,None,None,sl,sl]
        rays = net.surround.rays if step==8 else net.fine_rays
        uv,ok = super(type(net.surround),net.surround).project_depth(z,rays)
        xyz = z*rays+z.new_tensor([-8,0,6])[:,None,None]
        centres = net.surround.rig[:,:3]*z.new_tensor([1,-1,1])
        dist = torch.linalg.vector_norm(xyz[:,None]-centres[None,:,:,None,None],dim=2,keepdim=True)
        slack = (.03*dist).clamp_min(.15)
        dep,owner = first_surface(source,uv)
        visible = ok&(z[:,None]>0)&(dep>0)
        match = visible&(ids==owner)&((dep-dist).abs()<=slack)
        blocked = visible&(ids!=owner)&(dep+slack<dist)
        if step==8:
            g,w = data["coarseGrid"],data["weights"].reshape(n,4,4,90,160)
        else:
            g,w = data["fineGrid"][:,:,None],data["mass"][:,:,None]
        d,k = first_surface(source,g)
        outputs[f"m{step}"] = w.sum((1,2))
        outputs[f"seen{step}"] = match.any((1,2))
        outputs[f"blocked{step}"] = ok.any((1,2))&(~ok|blocked).all((1,2))
        outputs[f"conflict{step}"] = (w*blocked).sum((1,2))
        outputs[f"cross{step}"] = (w*(d>0)*(ids!=k)*(d+slack<dist)*(z[:,None]>0)).sum((1,2))
        for idx in (2,3):
            outputs[f"b{idx}_{step}"] = (blocked&(owner==idx)).any((1,2))
            outputs[f"hit{idx}_{step}"] = (w*(d>0)*(k==idx)).sum((1,2))
    outputs["keep"] = data["E6"].float().mean(1)
    outputs["gate"] = data["G2"][:,0].float()
    return outputs


def patch(x,source,idx):
    mask = source[:,:,1:2]==idx
    return (torch.where(mask,(x[0]+40/127.5).clamp(max=1),x[0]),*x[1:])


def minimal(data):
    return {k:data[k] for k in ("E1","E3","D6","E5","H2")}


@torch.inference_mode()
def run(out,views):
    cfg,weights,receipt = setup(out,views)
    main = receipt["spec"]["name"]==CLIP
    net,corrected = [load(cls,cfg,weights) for cls in (VisibleGenerator,HistoryGenerator)]
    recorder = Recorder(net)
    states,frames = {},[]
    for start,x,source,sr in windows(cfg,receipt):
        data,states["base"] = run_recorded(recorder,x,states.get("base"),source)
        base = minimal(data)
        ims = {"base":pixels(base["H2"])}
        if main:
            assert all(np.array_equal(im,archive(start+i,1)) for i,im in enumerate(ims["base"]))
        fields = tables(data,source,x,net)
        recorder.data = {}
        del data
        with torch.autocast("cuda",torch.bfloat16):
            rgb,_,states["safe"],_,_ = corrected(x,states.get("safe"),source=source,snapshots=sr)
            ims["safe"] = pixels(rgb)
            fields["mixed"] = torch.cat(corrected.mixed)
            ims["reset"],_ = intervention(net,x,source,None,base,None,"reset")
        if start==0:
            assert np.array_equal(ims["reset"][0],ims["base"][0])
        if main:
            for idx in (2,3):
                tag = f"car{idx}"
                alt,states[tag] = run_recorded(recorder,patch(x,source,idx),states.get(tag),source)
                alt = minimal(alt)
                recorder.data = {}
                ims[tag] = pixels(alt["H2"])
                for branch in ("D6","E1","context","past"):
                    key = tag+branch
                    with torch.autocast("cuda",torch.bfloat16):
                        ims[key],states[key] = intervention(net,x,source,states.get(key),base,alt,branch)
                if start==0:
                    assert np.array_equal(ims[tag+"past"][0],ims["base"][0])
                del alt
        fields.update(z=x[1],c=x[3].half(),k=x[4],m=x[5].half(),valid=(x[6][:,3]&2)>0)
        arrays = {key:v.cpu().numpy() for key,v in fields.items()}
        for i in range(4):
            t = start+i
            p = out/f"{t:03}.npz"
            np.savez(p,**{key:a[i] for key,a in arrays.items()})
            frames.append(dict(geom=digest(p),ns=sr[i]["ns"],
                               png={k:save(out,k,t,v[i]) for k,v in ims.items()}))
        del arrays,fields,base,ims,x,source
    write(out/"audit.json",dict(**receipt,frames=frames,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
