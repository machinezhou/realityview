"""Read the existing M instance head and score the sealed result separately."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from collect24 import digest,read,write
from diagnostics.echo31_score import check
from diagnostics.trail30 import VIEWS,archive,load,pixels,setup,windows
from generator import Generator


@torch.inference_mode()
def replay(out):
    cfg,weights,info = setup(out,VIEWS)
    net = load(lambda rig:Generator(rig,width=48),cfg,weights)
    frames = []
    state = None
    for start,x,_,sr in windows(cfg,info):
        with torch.autocast("cuda",torch.bfloat16):
            rgb,aux,state,_,_ = net(x,state)
        decisions = aux[:,:4].argmax(1).byte().cpu().numpy()
        for i,im in enumerate(pixels(rgb)):
            t = start+i
            assert np.array_equal(im,archive(t,0))
            assert sr[i]["ns"]==info["spec"]["times"][t][1]
            p = out/f"{t:03}.npz"
            with p.open("xb") as stream:
                np.savez(stream,decision=decisions[i],white=x[4][i].int().cpu().numpy())
            frames.append(digest(p))
    for p in map(Path,["white/temporal.py","white/generator.py",__file__]):
        info["source"][str(p.resolve().relative_to(Path.cwd()))] = digest(p)
    write(out/"audit.json",dict(**info,frames=frames))


def score(out,root):
    cv2.setNumThreads(1)
    info = read(root/"audit.json")
    assert read(root/"execution.json")["exit_code"]==0
    dst = Path(info["spec"]["dst"])
    labels = read(check(dst/"supervision.json",info["spec"]["labels"]))
    rows = []
    y,x = np.ogrid[:720,:1280]
    for t in range(100):
        with np.load(check(root/f"{t:03}.npz",info["frames"][t])) as data:
            ids,k = data["decision"],data["white"]
        with np.load(check(dst/f"{t:03}.npz",labels[t]["mask"])) as data:
            truth,sem = data["target"],data["semantic"]
        valid = ~np.isin(sem,[12,13,18,19])&~((sem>=14)&(sem<=17)&(truth==0))
        other = (truth>1)&valid
        obj = (k>1)&(k<1024)
        around = cv2.dilate(other.astype("u1"),np.ones((49,49),"u1"))>0
        regions = dict(valid=valid,near=valid&around&~other,body=other,missed=other&~obj,
                       extra=valid&~other&obj,crown=(x>=1060)&(x<1240)&(y>=340)&(y<407)&(sem==4),
                       rock=valid&(x>=364)&(x<474)&(y>=166)&(y<243),
                       pole=valid&(x>=455)&(x<550)&(y>=175)&(y<225))
        def confusion(mask):
            code = truth[mask].astype("i4")*4+ids[mask]
            return np.bincount(code,minlength=16).reshape(4,4).tolist()
        rows.append({key:confusion(mask) for key,mask in regions.items()})
    summary = {key:np.sum([r[key] for r in rows],axis=0).tolist() for key in rows[0]}
    for key,matrix in summary.items():
        m = np.array(matrix)
        print(key,m.sum(),m[2:].sum(),m[:,2:].sum(),m[2:,2:].sum())
    write(out/"aux.json",dict(source=digest(Path(__file__)),base=digest(root/"audit.json"),summary=summary,rows=rows))


if __name__=="__main__":
    if len(sys.argv)==2:
        replay(Path(sys.argv[1]))
    else:
        score(*map(Path,sys.argv[1:]))
