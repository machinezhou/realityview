"""Frozen probe of the moving front car and its shadow in source-camera visibility."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from collect24 import digest, guard, read, write
from diagnostics.layer_readout import Recorder
from diagnostics.occlusion29 import CLIP, STAGE, frame_path, read_sources, run_recorded
from diagnostics.report27 import verify
from expand.windows import Windows
from fit_data import to_device
from gen_trial import model
from overfit import pixels
from source_visibility import VisibleGenerator, first_surface


def inspect(source, records, batch, labels, clean, changed):
    n = len(source)
    _,_,_,cat,ids,*_ = batch
    _,inst,_,_,sem,*_ = labels
    valid_car = ((inst==2)&(ids==2)).cuda()
    ground = ((cat==1)&((sem==1)|(sem==24))).cuda()
    carrier = records[0]["uv"][:,:,:1]
    # First hits on the unshifted, real-depth rays of the blue car or road.
    distance,owner = first_surface(source,carrier)
    nominal = (owner==2)&(distance>0)&(carrier.square().sum(-1)<1)
    divider = ((sem==28)&(torch.arange(sem.shape[-1])<sem.shape[-1]//2)&(ids!=2)).cuda()
    def behind_car(area):
        exposed = area[:,4::8,4::8]&nominal.any((1,2))
        return area & exposed.repeat_interleave(8,1).repeat_interleave(8,2)

    road,rail = map(behind_car,(ground,divider))
    totals = []
    for fine in (False,True):
        step = 4 if fine else 8
        sub = slice(step//2,None,step)
        car = valid_car[:,None,None,sub,sub]
        lane = ground[:,None,None,sub,sub]
        barrier = divider[:,None,None,sub,sub]
        cameras = []
        for r in records:
            if fine:
                uv = r["fineGrid"][:,:,None]
                mass = r["mass"][:,:,None]
                valid = r["fineOK"][:,:,None]
            else:
                uv = r["coarseGrid"]
                mass = r["weights"].reshape(n,4,4,90,160)
                valid = r["valid"]
            dist,tag = first_surface(source,uv)
            blue = (tag==2)&(dist>0)
            car_hits = car&blue
            channels = [mass*car,mass*car_hits,mass*lane*blue,mass*car*(tag==0)*(dist>0),
                        valid*car_hits]
            if not fine:
                channels.append(valid*car_hits*nominal)
            channels.append(mass*barrier*blue)
            cameras.append(torch.stack([v.sum((2,3,4)) for v in channels],2).cpu().numpy())
        totals.append((car.sum((1,2,3,4)).tolist(),np.stack(cameras,1).tolist()))
    rows = []
    for i in range(n):
        responses = {}
        for key,mask in (("body",valid_car[i]),("road",road[i]),("rail",rail[i])):
            m = mask.cpu().numpy()
            responses[key] = [int(m.sum()),*[float(np.abs(a[i].astype("i2")-b[i])[m].mean())
                              if m.any() else 0 for a,b in zip(clean,changed,strict=True)]]
        rows.append(dict(response=responses,
                         coarse=[totals[0][0][i],totals[0][1][i]],
                         fine=[totals[1][0][i],totals[1][1][i]]))
    return rows


@torch.inference_mode()
def run(out,root,views):
    guard(300_000_000)
    torch.set_num_threads(2)
    cfg,res = verify(STAGE)
    spec = next(s for s in read(Path(cfg["catalog"])) if s["name"]==CLIP)
    data = read(root/"result.json")
    meta = read(views/"sources.json")
    assert data["sha"]==res["best_sha"] and data["inputs"]==spec["input_sha"]
    assert data["views"]==digest(views/"sources.json")
    assert data["source"]["white/source_visibility.py"]==digest(Path("white/source_visibility.py"))
    torch.manual_seed(cfg["seed"])
    nets = [model(cfg["rig"],"full",48),VisibleGenerator(cfg["rig"]).cuda().to(
            memory_format=torch.channels_last)]
    weights = torch.load(STAGE/"best16.pt",map_location="cpu",weights_only=True)["net"]
    for net in nets:
        net.load_state_dict(weights,strict=True)
        net.eval().requires_grad_(False)
    rec = [Recorder(net) for net in nets]
    base,alt = [None,None],[None,None]
    frames = []
    windows = Windows([spec],Path(cfg["catalog"]))
    try:
        for j in range(25):
            start = 4*j
            _,batch,labels = windows[j]
            x = to_device(batch)
            source = read_sources(views,meta,spec,start)
            mask = source[:,:,1:2]==2
            perturbed = (torch.where(mask,(x[0]+40/127.5).clamp(max=1),x[0]),*x[1:])
            clean,changed,records = [],[],[]
            for i,key in enumerate(("before","after")):
                record,base[i] = (run_recorded(rec[i],x,base[i],source) if i else rec[i](x,base[i]))
                records.append({k:record[k] for k in
                                ("uv","coarseGrid","valid","weights","fineGrid","mass","fineOK")})
                clean.append(pixels(record["H2"]))
                for h,im in enumerate(clean[-1]):
                    path = frame_path(root,key,start+h)
                    assert digest(path)==data["frames"][start+h]["sha"][i]
                    assert np.array_equal(im,np.asarray(Image.open(path)))
                rec[i].data = {}
                del record
                with torch.autocast("cuda",torch.bfloat16):
                    rgb,_,alt[i],_,_ = nets[i](perturbed,alt[i],**({"source":source} if i else {}))
                changed.append(pixels(rgb))
            frames.extend(inspect(source,records,batch,labels,clean,changed))
    finally:
        windows.reader.close()
    for level in ("coarse","fine"):
        count = sum(row[level][0] for row in frames)
        stats = np.sum([row[level][1] for row in frames],0)
        print(level,count,stats.sum(1),stats[:,:,2],stats[:,:,-1])
    for name in ("body","road","rail"):
        a = np.array([r["response"][name] for r in frames])
        print(name,a[:,0].sum(),np.average(a[:,1:],weights=a[:,0],axis=0))
    write(out/"probe.json",dict(root=digest(root/"result.json"),script=digest(Path(__file__)),
          rig=cfg["rig"],frames=frames,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
