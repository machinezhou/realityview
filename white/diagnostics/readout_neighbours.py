"""Sensitivity check for the affine visualisations. Same clips, sites, labels and ridge, 3x3 support."""
from collections import defaultdict
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from collect24 import digest, guard, read, write
from diagnostics.compare24 import checkpoint
from diagnostics.layer_readout import (STAGE, FISH, GEOM, STRIDE, RIDGE, TARGET, Recorder,
                                       Readout, tiles, geometry)
from diagnostics.side_validation import verify
from fit_data import to_device
from multi_train import loader
from overfit import truth, pixels

CHECK = ("A3", "A4", "B5", "B6", "D1", "G3", "G4", "G5", "G6")


def patch_rows(feature, rows):
    b,c,h,w = feature.shape
    pad = F.pad(feature.float(),(1,1,1,1),mode="replicate").permute(0,2,3,1)
    i, y, x = rows//(h*w), rows//w%h, rows%w
    return torch.cat([pad[i, y+a, x+b] for a in range(3) for b in range(3)],1)


def image(probe, feature):
    kernel = probe.weight.T.reshape(-1,3,3,feature.size(1)).permute(0,3,1,2)
    x = F.conv2d(F.pad(feature.float(),(1,1,1,1),mode="replicate"), kernel, probe.bias.flatten())
    return F.pixel_shuffle(x,probe.stride).clamp(0,1)


def collect(probes, r, batch, gt, rng):
    for names, target in [(FISH, (batch[0].flatten(0,1)+1)*.5),
                          (GEOM, geometry(batch[1],batch[2])), (TARGET,gt)]:
        for stride in sorted({STRIDE[k] for k in names}):
            h,w = (-(-target.size(-2)//stride),target.size(-1)//stride)
            count = target.size(0)*h*w
            rows = (torch.arange(count, device=target.device) if count<=8192 else
                    torch.randint(count, (8192,), generator=rng, device=target.device))
            active = [k for k in names if k in probes and STRIDE[k]==stride]
            if not active:
                continue
            y = tiles(target,stride).permute(0,2,3,1)[rows//(h*w),rows//w%h,rows%w]
            for k in active:
                x = patch_rows(r[k],rows)
                probes[k].collect(x[:,:,None,None], y[:,:,None,None],
                                  torch.arange(len(rows),device=x.device))


@torch.inference_mode()
def run(base, out, reuse=None):
    assert read(out/"execution.json")["kind"]=="model"
    guard(1_000_000_000)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    plan, ref = read(base/"plan.json"), read(base/"report.json")
    assert digest(base/"plan.json")==ref["config"] and plan["ridge"]==RIDGE
    assert all(digest(Path(f))==value for f,value in plan["scripts"].items())
    assert plan["base"]==digest(STAGE/"config.json")
    cfg = read(STAGE/"config.json")
    assert all(digest(Path(f))==value for f,value in cfg["source"].items())
    assert cfg["torch"]==torch.__version__
    train, test = plan["train"],plan["heldOut"]
    assert all(c["split"]=="train" for c in train) and all(c["split"]!="train" for c in test)
    for clip in train+test:
        verify(clip)
    torch.manual_seed(plan["seed"])
    rng = torch.Generator(device="cuda").manual_seed(plan["seed"])
    net,rec = checkpoint(STAGE,cfg["rig"])
    assert rec["best_sha"]==plan["checkpoint"] and not any(p.requires_grad for p in net.parameters())
    recorder = Recorder(net)
    probes = {k:Readout(STRIDE[k]) for k in CHECK}
    source = {}
    if reuse is not None:
        assert read(reuse/"execution.json")["kind"]=="model"
        prior = (reuse/"source.py").read_text()
        current = Path(__file__).read_text()
        # The interruption was in the held-out numerical check after all maps were sealed.
        for start, end in [("def patch_rows", "@torch.inference_mode()"),
                           ("    torch.manual_seed", "    source = {}")]:
            assert current[current.index(start):current.index(end)] in prior
        source = {str(reuse/f):digest(reuse/f) for f in ["execution.json","source.py","coefficients.npz"]}
        with np.load(reuse/"coefficients.npz") as weights:
            for k,p in probes.items():
                p.weight = torch.from_numpy(weights[k+"_weight"]).cuda()
                p.bias = torch.from_numpy(weights[k+"_bias"]).cuda()
    else:
        for j,(paired,inp,targets) in enumerate(loader(train,2)):
            assert not paired
            batch = to_device(inp)
            features, history = recorder(batch,None if not j%25 else history)
            collect(probes,features,batch,truth([targets[0].cuda()]),rng)
        for k,p in probes.items():
            assert p.n==ref["n"][k]
            p.seal()
    np.savez(out/"coefficients.npz", **{k+"_"+field:getattr(p,field).cpu().numpy()
        for k,p in probes.items() for field in ("weight","bias")})
    metrics = {}
    for j,(paired,inp,targets) in enumerate(loader(test,2)):
        assert not paired
        idx,step = divmod(j,25)
        name = test[idx]["name"]
        if not step:
            sums=defaultdict(int)
        batch = to_device(inp)
        r,history = recorder(batch,None if not step else history)
        frames={k:image(probes[k], r[k][3::4] if k in FISH else r[k]) for k in CHECK}
        gt = truth([targets[0].cuda()])
        region = targets[1].cuda()>0
        clay = geometry(batch[1], batch[2])
        for k,x in frames.items():
            y = (batch[0][:,3]+1)*.5 if k in FISH else clay if k in GEOM else gt
            err = (x-y).abs().mean(1)*255
            sums[k] += torch.stack([err.sum(),err.new_tensor(err.numel()),
                                    (err*region).sum() if k in TARGET else err.new_zeros(()),
                                    region.sum() if k in TARGET else err.new_zeros(())]).double()
        if step==14:
            d = out/name
            d.mkdir()
            assert np.array_equal(pixels(r["H2"]),np.load(Path("runs/sideVal01")/(name+"_14.npy"))[:,:,2560:])
            for k,x in frames.items():
                rows = torch.tensor([0,17,652,8789],device=x.device)
                check = patch_rows(r[k][3::4] if k in FISH else r[k], rows)
                expected = (check@probes[k].weight+probes[k].bias).clamp(0,1)
                actual = tiles(x,STRIDE[k]).permute(0,2,3,1).reshape(-1,expected.size(1))[rows]
                torch.testing.assert_close(actual,expected,atol=2e-4,rtol=1e-4)
                for t,pic in enumerate(pixels(x[:1 if idx else 4])):
                    Image.fromarray(pic).save(d/f"{k}_{56+t}.webp",lossless=True,method=2)
        if step==24:
            metrics[name]={}
            for k,t in sums.items():
                a,b,c,d=t.tolist()
                metrics[name][k]=[a/b,c/d if d else None]
    write(out/"report.json",dict(base=digest(base/"report.json"),checkpoint=plan["checkpoint"],
        script=digest(Path(__file__)),coefficients=digest(out/"coefficients.npz"),
        reuse=source,mae=metrics,peakBytes=torch.cuda.max_memory_allocated(),
        images={str(p.relative_to(out)):digest(p) for p in sorted(out.glob("*/*.webp"))}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("base",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--reuse",type=Path)
    args=parser.parse_args()
    run(args.base,args.out,args.reuse)
