"""Same clip, M weights and window ordering, with and without source visibility."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch

from collect24 import digest,guard,read,write
from diagnostics.detail27 import detail
from diagnostics.layer_readout import Recorder
from diagnostics.projection28 import CLIP,STAGE,WINDOW,RIGHT,OLD,hit,pix,cpu
from diagnostics.report27 import verify
from expand.windows import Windows
from fit_data import to_device
from gen_trial import model
from overfit import pixels
from source_visibility import VisibleGenerator

PREVIOUS=Path("runs/projection28c")


def read_sources(folder,meta,spec,start):
    frames=[]
    for i in range(start,start+4):
        item=meta["frames"][i]
        path=folder/f"{i:03}.npy"
        if (item["ns"]!=spec["times"][i][1] or item["sha"]!=digest(path)
                or item["sr"]!=digest(Path(spec["dst"])/"input"/f"{i:03}.json")):
            raise ValueError(f"Not paired: {path}")
        frames.append(np.load(path))
    return torch.from_numpy(np.stack(frames)).cuda().permute(0,1,4,2,3).contiguous()


def path_stats(data,h,wall,support):
    coarse=wall[4::8,4::8]
    fine=wall[2::4,2::4]
    uv=pix(data["coarseGrid"][h,RIGHT])
    weights=cpu(data["weights"][h]).reshape(4,4,90,160)
    fine_uv=pix(data["fineGrid"][h,RIGHT])
    valid=cpu(data["fineOK"][h,RIGHT]).astype(bool)
    mass=cpu(data["mass"][h,RIGHT])
    coarse_car=hit(uv,support)
    fine_car=hit(fine_uv,support)
    return dict(coarse=int(coarse.sum()),fine=int(fine.sum()),
                coarse_leak=float((weights[RIGHT]*coarse_car)[:,coarse].sum()),
                fine_leak=float(mass[fine_car&fine].sum()),
                fine_valid=int((valid&fine_car&fine).sum()),
                coarse_null=float((1-weights.sum((0,1)))[coarse].sum()),
                fine_all=float(cpu(data["mass"][h]).sum(0)[fine].sum()))


def scores(pair,target,ids,sem,sr):
    yy,xx=np.ogrid[:720,:1280]
    areas=dict(all=np.ones_like(ids,bool),wall=(sem==4)&(xx>=1050),
               adjacent=(sem==4)&(xx>=900)&(xx<1050),road=sem==1,paint=sem==24,
               trees=sem==9,ego=ids==1,front=ids==2,side=ids==3)
    mae={}
    for key,area in areas.items():
        if area.any():
            mae[key]=[int(area.sum()),*[float(np.abs(im[area].astype("i2")-target[area]).mean()) for im in pair]]
    edges={str(k):detail([target,*pair],(ids==k)&(sr==k)) for k in (1,2,3)}
    return mae,edges


def frame_path(root,key,t):
    return root/key/f"{t:03}.png"


def run_recorded(rec,x,history,source):
    # Pass the visibility side input without changing the frozen layer recorder.
    def add_source(mod,args,kwargs):
        return args,dict(kwargs,source=source)
    hook=rec.net.register_forward_pre_hook(add_source,with_kwargs=True)
    try:
        return rec(x,history)
    finally:
        hook.remove()


@torch.inference_mode()
def replay(out,views):
    guard(5_000_000_000)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    cfg,res=verify(STAGE)
    meta=read(views/"sources.json")
    spec=next(s for s in read(Path(cfg["catalog"])) if s["name"]==CLIP)
    previous=read(PREVIOUS/"audit.json")
    assert res["best_epoch"]==16 and res["best_sha"]==previous["weights"]
    assert meta["catalog"]==cfg["catalog_sha"] and meta["clip"]==CLIP
    assert meta["inputs"]==spec["input_sha"]==previous["inputs"]
    assert meta["rig"]==digest(Path(spec["src"])/"rig.json")
    assert meta["script"]==digest(Path("white/rebuild/source_views.py"))
    assert len(meta["frames"])==100 and list(WINDOW)==previous["patch"]
    support=np.asarray(Image.open(PREVIOUS/"support.png"))>0
    for sub in ("before","after"):
        (out/sub).mkdir()
    torch.manual_seed(cfg["seed"])
    baseline=model(cfg["rig"],"full",48)
    changed=VisibleGenerator(cfg["rig"]).cuda().to(memory_format=torch.channels_last)
    weights=torch.load(STAGE/"best16.pt",map_location="cpu",weights_only=True)["net"]
    for net in (baseline,changed):
        net.load_state_dict(weights,strict=True)
        net.eval().requires_grad_(False)
    assert all(torch.equal(v,changed.state_dict()[k]) for k,v in baseline.state_dict().items())
    before,after=Recorder(baseline),Recorder(changed)
    win=Windows([spec],Path(cfg["catalog"]))
    compare=Path("runs/s27compareA")/(CLIP+".npy")
    assert digest(compare)==read(compare.with_suffix(".json"))["middle"]
    archive=np.load(compare)[:,:,2560:]
    hb=ha=hp=None
    rows=[]
    a,b,c,d=WINDOW
    try:
        for j in range(25):
            t0=4*j
            _,batch,labels=win[j]
            x=to_device(batch)
            source=read_sources(views,meta,spec,t0)
            old,hb=before(x,hb)
            new,ha=run_recorded(after,x,ha,source)
            raw,corrected=pixels(old["H2"]),pixels(new["H2"])
            if t0==48:
                assert np.array_equal(raw,archive)
            perturbed=x[0].clone()
            perturbed[:,RIGHT,:,b:d,a:c].add_(40/127.5).clamp_(max=1)
            after.data={}
            with torch.autocast("cuda",torch.bfloat16):
                alt,_,hp,_,_=changed((perturbed,*x[1:]),hp,source=source)
            response=np.abs(pixels(alt).astype("i2")-corrected).mean(3)
            for h in range(4):
                t=t0+h
                prior=OLD/f"frame{t}.npz"
                if prior.exists():
                    with np.load(prior) as p:
                        assert np.array_equal(raw[h],p["pred"])
                pair=[raw[h],corrected[h]]
                hashes=[]
                for key,im in zip(("before","after"),pair,strict=True):
                    path=frame_path(out,key,t)
                    with path.open("xb") as f:
                        Image.fromarray(im).save(f,format="PNG",compress_level=1)
                    hashes.append(digest(path))
                # Labels first enter here, after both predictions and the dependency test.
                gt,ids,sem=[labels[k][h].numpy() for k in (0,1,4)]
                cat,sr=[batch[k][h].numpy() for k in (3,4)]
                mae,edges=scores(pair,gt,ids,sem,sr)
                wall=(sem==4)&(np.arange(1280)>=1050)
                both=wall&(cat==8)
                paths=[path_stats(r,h,both,support) for r in (old,new)]
                prior_row=previous["frames"][t]
                assert paths[0]["fine_valid"]==prior_row["D4"]
                assert np.isclose(paths[0]["coarse_leak"],prior_row["C6_car_mass"])
                row=dict(t=t,ns=meta["frames"][t]["ns"],sha=hashes,paths=paths,mae=mae,edges=edges,
                         window=[prior_row["window_wall"],float(response[h][wall].mean())],
                         window_side=[prior_row["window_right"],float(response[h][ids==3].mean())])
                if t==49:
                    row["ray"]=[dict(coarse=float(cpu(r["weights"][h,12:,48,145]).sum()),
                                     fine=float(cpu(r["mass"][h,3,97,291]))) for r in (old,new)]
                rows.append(row)
            before.data={}
            after.data={}
            del old,new,source
    finally:
        win.reader.close()
    code={str(p):digest(p) for p in (Path(__file__),Path("white/source_visibility.py"),
          Path("white/rebuild/source_views.py"),Path("white/diagnostics/layer_readout.py"),
          Path("white/diagnostics/projection28.py"))}
    write(out/"result.json",dict(clip=CLIP,seed=cfg["seed"],sha=res["best_sha"],views=digest(views/"sources.json"),
          source=code,labels=spec["labels"],inputs=spec["input_sha"],frames=rows,
          peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print("Verified",len(rows),"frames",rows[49]["ray"])


@torch.inference_mode()
def style(out,root):
    from style28 import gan
    guard(2_000_000_000)
    data=read(root/"result.json")
    torch.manual_seed(data["seed"])
    config={}
    run=gan("nuscenes",config)
    prior=read(Path("runs/style28nuscenes/config.json"))
    assert all(config[k]==prior[k] for k in ("source","weights","precision","parameters"))
    shot=[]
    for idx,key in enumerate(("before","after")):
        (out/key).mkdir()
        output=[]
        for i,row in enumerate(data["frames"]):
            src=frame_path(root,key,i)
            assert row["t"]==i and digest(src)==row["sha"][idx]
            result=run(np.array(Image.open(src)))
            path=frame_path(out,key,i)
            with path.open("xb") as f:
                Image.fromarray(result).save(f,format="PNG",compress_level=1)
            output.append(digest(path))
        assert len(set(output))==100
        shot.append(output)
    write(out/"result.json",dict(gan=config,input=digest(root/"result.json"),frames=shot,
          script=digest(Path(__file__)),gan_script=digest(Path("white/diagnostics/style28.py"))))
    print("Paired nuScenes",len(shot[0]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["replay","style"])
    p.add_argument("out",type=Path)
    p.add_argument("inputs",type=Path)
    args=p.parse_args()
    if not (args.out/"execution.json").is_file():
        sys.exit("Use bounded_run.py")
    (replay if args.action=="replay" else style)(args.out,args.inputs)
