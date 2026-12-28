"""Follow the P/S/X, A-H, V data path of the e27blind14b0a1 wall reflection.

This is a frozen diagnostic. Labels only select evaluation regions after forward.
The altered-input and branch-swapping runs are dependency tests, not predictions.
"""
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch
from PIL import Image

from collect24 import digest, guard, read, write
from diagnostics.layer_readout import Recorder, STRIDE
from diagnostics.report27 import verify
from expand.windows import Windows
from fit_data import to_device
from gen_trial import model
from overfit import pixels

CLIP = "e27blind14b0a1"
STAGE = Path("runs/m27train01")
OLD = Path("runs/inspect27_14b0a1/trace")
RIGHT = 3
# Same source patch as the prior 100-frame sensitivity check. xyxy, half-open.
WINDOW = (282,305,423,325)
# Conservative hand-traced interior on the raw right image, separate from white geometry.
INNER = [[165,350],[178,334],[238,333],[277,311],[330,297],[395,297],[427,303],
         [470,324],[493,332],[502,357],[490,382],[437,389],[401,399],[173,401]]


def car_mask(sr, rig, out):
    # The inference worker uses white11 for the same glTF loader.
    code = """import sys,json,numpy as np
from rebuild.actors import actor_mesh,body_class
actor=json.loads(sys.stdin.read())
vertices,tag=actor_mesh(body_class(actor),tuple(actor['size']))
assert tag==2
np.save(sys.argv[1],vertices[:,:3])
"""
    import json
    a=sr["actors"][2]
    path=out/"mesh.npy"
    subprocess.run([".conda/envs/white11/bin/python","-B","-c",code,str(path)],
                   input=json.dumps(a),text=True,check=True)
    vertices=np.load(path)@np.array(a["rotation"]).T+a["bottom"]
    vertices[:,1]*=-1  # ego FLU -> CARLA
    uv,ranges=project(vertices,rig)
    silhouette=np.zeros((2560,2560),np.uint8)
    for tri in np.rint((uv+.5)*4).astype("i4").reshape(-1,3,2):
        cv2.fillConvexPoly(silhouette,tri,1)
    solid=silhouette[2::4,2::4].copy()
    inner=np.zeros_like(solid)
    cv2.fillPoly(inner,[np.array(INNER,"i4")],1)
    both=(solid & inner).astype(bool)
    Image.fromarray(both.astype("u1")*255).save(out/"support.png")
    return both,float(ranges.max()+.01)


def project(points,rig):
    # Independent CARLA camera matrices, no network rays, yaw constants or offsets.
    cam=np.asarray(rig["sensors"]["rightforward"][0])
    local=(points-(cam[:3,3]-rig["base"]))@cam[:3,:3]
    direction=local[:,1:]*[1,-1]
    radial=np.linalg.norm(direction,axis=1)
    angles=np.arctan2(radial,local[:,0])
    uv=319.5+direction*(640/np.pi*angles/np.maximum(radial,1e-12))[:,None]
    return uv,np.linalg.norm(local,axis=1)


def independent(x,y,z,rig):
    mat,settings=rig["sensors"]["target"]
    mat=np.asarray(mat)
    focal=640/np.tan(np.deg2rad(float(settings["fov"])/2))
    rays=np.column_stack([np.ones_like(x),(x+.5-640)/focal,(360-y-.5)/focal])
    xyz=(rays*z[:,None])@mat[:3,:3].T+(mat[:3,3]-rig["base"])
    return project(xyz,rig)


def cpu(tensor):
    return tensor.float().cpu().numpy()


def pix(g):
    return (cpu(g)+1)*320-.5


def hit(uv,mask):
    u,v=np.moveaxis(uv,-1,0)
    return (u>=0)&(v>=0)&(u<639.5)&(v<639.5)&mask[np.rint(v).astype(int).clip(0,639),
                                                              np.rint(u).astype(int).clip(0,639)]


def count(mask):
    return int(mask.sum())


def evaluate(base,alt,h,batch,wall,mask,rig,far):
    # Use only samples that land on the wall in BOTH the target and the SR render.
    w=cpu(base["weights"][h]).reshape(4,4,90,160)
    valid=cpu(base["valid"][h,RIGHT]).astype(bool)
    uv=pix(base["uv"][h,RIGHT])
    grid=pix(base["coarseGrid"][h,RIGHT])
    cg=wall[4::8,4::8]
    y,x=np.where(cg)
    y,x=y*8+4,x*8+4
    projection,ranges=independent(x,y,batch[1][h].numpy()[y,x],rig)
    error=np.linalg.norm(projection-uv[0,cg],axis=1)
    assert error.max()<.01 and ranges.min()>far
    initial=hit(uv[0],mask)
    sampled=hit(grid,mask)&valid
    right=w[RIGHT]
    index=np.argmax(right,axis=0)
    top=np.argmax(w.reshape(16,90,160),axis=0)
    top_right=(top//4==RIGHT)&(w.max((0,1))>1-w.sum((0,1)))
    selected=np.take_along_axis(sampled,index[None],0)[0]
    fg=wall[2::4,2::4]
    fine=pix(base["fineGrid"][h,RIGHT])
    fine_ok=cpu(base["fineOK"][h,RIGHT]).astype(bool)
    mass=cpu(base["mass"][h,RIGHT])
    gate=cpu(base["G2"][h,0])
    inside=hit(fine,mask)
    a,b,c,d=WINDOW
    band=(fine[...,0]>=a)&(fine[...,0]<c)&(fine[...,1]>=b)&(fine[...,1]<d)
    values=dict(C1=count(cg),C2=count(cg&initial),C2_max_error_px=float(error.max()),
        nearest_wall_m=float(ranges.min()),C3_slot0=count(cg&sampled[0]),
        C4_any=count(cg&sampled.any(0)),C5_right_top=count(cg&top_right),
        C5_car_top=count(cg&top_right&selected),C6_car_mass=float((right*sampled)[:,cg].sum()),
        D2=count(fg),D3=count(fg&inside),D4=count(fg&inside&fine_ok),
        D5_mass=float(mass[fg&inside].sum()),D5_over_half=count(fg&inside&(mass>.5)),
        D5_window=count(fg&band&fine_ok),G2_gate_sum=float(gate[fg&inside&fine_ok].sum()),
        D3_slot=[count(cg&(index==i)) for i in range(4)])
    # Supports, not claims that intermediate channels are RGB.
    for key,stride in {**STRIDE,"D6":4,"G2":4,"H1":1,"H2":1}.items():
        if key in ("A3","A4","D1"):
            m=np.s_[b//stride:d//stride,a//stride:c//stride]
            j=h*4+RIGHT
        else:
            m=wall[stride//2::stride,stride//2::stride]
            j=h
        diff=cpu((alt[key][j].float()-base[key][j].float()).abs().mean(0))
        if key not in ("A3","A4","D1"):
            # The partial bottom tile of F5 has no in-frame centre.
            diff=diff[:m.shape[0],:m.shape[1]]
        values[key+"_delta"]=float(diff[m].mean())
    return values


def swapped(net,x,history,ref,alt,which):
    # Intervene at one causal boundary while keeping other branches at the base value.
    coarse=ref["E3"].clone()
    detail=ref["D6"]
    if which=="fine":
        detail=alt["D6"]
    elif which=="coarse":
        coarse[:,:48]=alt["E1"]
    elif which=="context":
        coarse[:,48:]=alt["E3"][:,48:]
    else:
        raise ValueError(which)
    net.observe=lambda *args:(coarse,detail)
    try:
        with torch.autocast("cuda",torch.bfloat16):
            rgb,_,state,_,_=net(x,history)
        return pixels(rgb),state
    finally:
        del net.observe


@torch.inference_mode()
def audit(out):
    guard(3_000_000_000)
    torch.set_num_threads(2)
    cfg,res=verify(STAGE)
    assert res["best_epoch"]==16
    torch.manual_seed(cfg["seed"])
    spec=next(s for s in read(Path(cfg["catalog"])) if s["name"]==CLIP)
    src,dst=Path(spec["src"]),Path(spec["dst"])
    rig=read(src/"rig.json")
    assert rig["rig"]==cfg["rig"]
    raw=read(src/"raw.json")["frames"]
    win=Windows([spec],Path(cfg["catalog"]))
    sr0=read(dst/"input/000.json")
    mask,far=car_mask(sr0,rig,out)
    net=model(cfg["rig"],"full",48)
    net.load_state_dict(torch.load(STAGE/"best16.pt",map_location="cpu",weights_only=True)["net"],strict=True)
    net.eval().requires_grad_(False)
    rec=Recorder(net)
    comparison=Path("runs/s27compareA")/(CLIP+".npy")
    assert digest(comparison)==read(comparison.with_suffix(".json"))["middle"]
    archived=np.load(comparison)[:,:,2560:]
    hist={k:None for k in ("base","window","coarse","fine","context")}
    records=[]
    a,b,c,d=WINDOW
    for j in range(25):
        _,batch,targets=win[j]
        x=to_device(batch)
        base,hist["base"]=rec(x,hist["base"])
        alt_fish=x[0].clone()
        alt_fish[:,RIGHT,:,b:d,a:c].add_(40/127.5).clamp_(max=1)
        alt,hist["window"]=rec((alt_fish,*x[1:]),hist["window"])
        pred=pixels(base["H2"])
        if j==12:
            assert np.array_equal(archived,pred)
        tests={"window":pixels(alt["H2"])}
        for k in ("coarse","fine","context"):
            rec.data={}
            tests[k],hist[k]=swapped(net,x,hist[k],base,alt,k)
        for h in range(4):
            t=j*4+h
            obs=read(src/f"{t:03}.json")
            sr=read(dst/"input"/f"{t:03}.json")
            assert digest(src/f"{t:03}.json")==raw[t]["source"]
            assert set(obs["exposure_ns"]+obs["sensor_ns"])=={sr["ns"]}=={obs["ns"]}
            assert obs["frame"]==sr["frame"] and sr["actors"][2]["track"]==obs["ids"][2]
            assert np.linalg.norm(np.subtract(sr["actors"][2]["bottom"],sr0["actors"][2]["bottom"]))<.001
            assert sr["actors"][2]["rotation"]==sr0["actors"][2]["rotation"]
            assert sr["actors"][2]["size"]==sr0["actors"][2]["size"]
            assert torch.equal(((x[0][h]+1)*127.5).round().byte().permute(0,2,3,1).cpu(),batch[0][h])
            sem=targets[4][h].numpy()
            label=targets[1][h].numpy()
            cat=batch[3][h].numpy()
            ids=batch[4][h].numpy()
            cols=np.arange(1280)
            wall=(sem==4)&(cols>=1050)
            both=wall&(cat==8)
            row=dict(t=t,ns=sr["ns"],wall=count(wall),matched=count(both),wall_as_car=count(wall&(ids==3)),
                     right_union=count((label==3)|(ids==3)),right_match=count((label==3)&(ids==3)))
            row.update(evaluate(base,alt,h,batch,both,mask,rig,far))
            for k,im in tests.items():
                change=np.abs(im[h].astype("i2")-pred[h]).mean(2)
                for zone,sel in {"wall":wall,"right":label==3,"other":(sem==4)&(cols>=900)&(cols<1050)}.items():
                    row[k+"_"+zone]=float(change[sel].mean())
            prior=OLD/f"frame{t}.npz"
            if prior.exists():
                with np.load(prior) as p:
                    assert np.array_equal(pred[h],p["pred"]) and np.array_equal(tests["window"][h],p["window"])
            if t in [0,49,99]:
                np.savez_compressed(out/f"tap{t}.npz",rgb=pred[h],gt=targets[0][h].numpy(),
                    fish=batch[0][h,RIGHT].numpy(),category=cat,instance=ids,wall=both,z=batch[1][h].numpy(),
                    initial=pix(base["uv"][h,RIGHT,0]),shifted=pix(base["coarseGrid"][h,RIGHT,0]),
                    fine_uv=pix(base["fineGrid"][h,RIGHT]),mass=cpu(base["mass"][h,RIGHT]),
                    gate=cpu(base["G2"][h,0]),**{k:v[h] for k,v in tests.items()})
            records.append(row)
        del base,alt,tests
    win.reader.close()
    write(out/"audit.json",dict(weights=res["best_sha"],catalog=cfg["catalog_sha"],inputs=spec["input_sha"],
        labels=spec["labels"],seed=cfg["seed"],script=digest(Path(__file__)),mesh=digest(out/"mesh.npy"),
        max_range_m=far,patch=WINDOW,inner=INNER,frames=records))
    print("audited",len(records),far)


if __name__=="__main__":
    audit(Path(sys.argv[1]))
