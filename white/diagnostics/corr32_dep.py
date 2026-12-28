"""A target instance class is different from the owner of a source texel."""
from pathlib import Path
import sys

import numpy as np
import torch

from collect24 import digest,read,write
from diagnostics.echo31_score import check
from diagnostics.trail30 import CLIP,archive,load,pixels,setup,windows
from generator import Generator


@torch.inference_mode()
def replay(out,views):
    cfg,weights,info = setup(out,views)
    net = load(lambda rig:Generator(rig,width=48),cfg,weights)
    frames = []
    full = blank = None
    for start,x,_,sr in windows(cfg,info):
        with torch.autocast("cuda",torch.bfloat16):
            rgb,aux,full,_,_ = net(x,full)
            _,removed,blank,_,_ = net((torch.zeros_like(x[0]),*x[1:]),blank)
        decisions = torch.stack([v[:,:4].argmax(1).byte() for v in (aux,removed)],1).cpu().numpy()
        for i,im in enumerate(pixels(rgb)):
            t = start+i
            if info["spec"]["name"]==CLIP:
                assert np.array_equal(im,archive(t,0))
            assert sr[i]["ns"]==info["spec"]["times"][t][1]
            speed = [np.nan if a["velocity"] is None else np.linalg.norm(a["velocity"])
                     for a in sr[i]["actors"][1:]]
            p = out/f"{t:03}.npz"
            with p.open("xb") as stream:
                np.savez(stream,decision=decisions[i],speed=speed)
            frames.append(digest(p))
    for p in map(Path,["white/temporal.py","white/generator.py",__file__]):
        info["source"][str(p.resolve().relative_to(Path.cwd()))] = digest(p)
    write(out/"audit.json",dict(**info,frames=frames))


def score(root):
    info = read(root/"audit.json")
    assert read(root/"execution.json")["exit_code"]==0
    dst = Path(info["spec"]["dst"])
    labels = read(check(dst/"supervision.json",info["spec"]["labels"]))
    rows = []
    for t in range(100):
        with np.load(check(root/f"{t:03}.npz",info["frames"][t])) as data:
            ids = data["decision"]>1
            speed = data["speed"]
        with np.load(check(dst/f"{t:03}.npz",labels[t]["mask"])) as data:
            truth,sem = data["target"],data["semantic"]
        valid = ~np.isin(sem,[12,13,18,19])&~((sem>=14)&(sem<=17)&(truth==0))
        def confusion(mask):
            return [int((v&valid).sum()) for v in (mask,ids[0],ids[1],ids[0]&mask,ids[1]&mask,ids[0]!=ids[1])]
        rows.append(dict(t=t,speeds=[float(v) if np.isfinite(v) else None for v in speed],counts=confusion(truth>1)))
    counts = np.sum([row["counts"] for row in rows],0)
    print(info["spec"]["name"],counts,counts[3:5]/counts[0])
    return dict(name=info["spec"]["name"],audit=digest(root/"audit.json"),counts=counts.tolist(),rows=rows)


if __name__=="__main__":
    out,mode,*args = sys.argv[1:]
    if mode=="trace":
        replay(Path(out),Path(args[0]))
    else:
        assert mode=="score"
        write(Path(out)/"result.json",dict(source=digest(Path(__file__)),clips=[score(Path(a)) for a in args]))
