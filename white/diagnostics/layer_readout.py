"""Offline RGB readouts. No optimiser, gradients or changes to Generator.forward.

Run via work/scripts/bounded_run.py. The inputs for tracing are the same as in
side_validation. Estimate one affine map per layer on the training split only.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from collect24 import digest, guard, read, write
from diagnostics.compare24 import checkpoint
from diagnostics.side_validation import verify
from fit_data import to_device
from generator import Generator
from multi_train import loader
from overfit import pixels, truth
from temporal import Surround, Temporal

STAGE = Path("runs/m25train01")
CALIBRATION = [0, 40, 80, 120, 240, 360, 410, 412, 414, 416, 424, 432, 436, 444, 448, 451]
HELD_OUT = ["side4p059", "side4p069", "m5r04"]
FISH = ("A3", "A4", "D1")
GEOM = ("B4", "B5", "B6")
TARGET = ("E1", "E2", "E3", "E4", "E5", "F1", "F2", "F3", "F4", "F5", "F6",
          "G1", "G3", "G4", "G5", "G6")
STRIDE = dict(A3=2, A4=4, D1=2, B4=2, B5=4, B6=8, E1=8, E2=8, E3=8, E4=8,
              E5=8, F1=8, F2=8, F3=8, F4=16, F5=32, F6=16, G1=8, G3=4, G4=4, G5=2, G6=2)
RIDGE = .001
BLOCKS = {a+str(b) for a in "ABCDEFGH" for b in range(1, 3 if a == "H" else 7)}


def tiles(x, stride):
    """One non-overlapping RGB tile per spatial site. F5 has one partial bottom row."""
    pad = -x.shape[-2] % stride
    if pad:
        x = F.pad(x, (0, 0, 0, pad), mode="replicate")
    return F.pixel_unshuffle(x, stride)


class Readout:
    """Centred ridge regression. Each location sees only its own channels, never xy or its neighbours."""

    def __init__(self, stride):
        self.stride = stride
        self.xtx = self.xty = 0
        self.n = 0

    def collect(self, feature, target, rows):
        # Deterministically sample spatial sites, shared across same-grid probes.
        assert feature.shape[0] == target.shape[0] and feature.shape[2:] == target.shape[2:]
        n, _, h, w = feature.shape
        idx = (rows // (h*w), rows // w % h, rows % w)
        x, y = (m.permute(0, 2, 3, 1)[idx].float() for m in (feature, target))
        x = torch.cat((x, torch.ones_like(x[:, :1])), 1)
        self.xtx = self.xtx + (x.T @ x).double()
        self.xty = self.xty + (x.T @ y).double()
        self.n += len(rows)

    def seal(self):
        xx, xy = self.xtx/self.n, self.xty/self.n
        mean, color = xx[-1:, :-1], xy[-1:]
        cov = xx[:-1, :-1] - mean.T@mean
        # Scale the regulariser by the mean activation variance. Leave the intercept free.
        cov.diagonal().add_(RIDGE * cov.diagonal().mean().clamp_min(1e-9))
        weight = torch.linalg.solve(cov, xy[:-1] - mean.T@color)
        self.weight = weight.float()
        self.bias = (color - mean@weight).float()
        assert torch.isfinite(self.weight).all() and torch.isfinite(self.bias).all()
        self.xtx = self.xty = None

    def decode(self, feature, mass=None):
        # For a weighted sum of features the intercept is also weighted.
        x = feature.permute(0, 2, 3, 1).float() @ self.weight
        x = x + self.bias * (1 if mass is None else mass[..., None])
        x = F.pixel_shuffle(x.permute(0, 3, 1, 2), self.stride)
        return x[:, :, :720].clamp(0, 1)


class Recorder:
    """Tap the frozen forward without substituting any layer."""
    def __init__(self, net):
        self.net = net
        self.methods = {f.__code__: f.__name__ for f in
                        (Surround.aggregate, Generator.context, Generator.observe,
                         Generator.refine, Temporal.forward)}
        for key, layer in {
                "A2":"surround.encoder.0", "A3":"surround.encoder.1",
                "A4":"surround.encoder.3", "D1":"reduce",
                "B4":"stem.1", "B5":"stem.2", "B6":"down", "E4":"fuse",
                "F4":"middle", "F5":"deep", "F6":"up16", "G1":"up8",
                "G4":"up4", "G5":"rgb.up", "H1":"rgb.out"}.items():
            net.get_submodule(layer).register_forward_hook(self.hook(key))

    def hook(self, key):
        def save(module, inputs, result):
            self.data[key] = result
            if key == "H1":
                self.data["G6"] = inputs[0]
        return save

    def returned(self, frame, event, result):
        if event != "return" or frame.f_code not in self.methods or result is None:
            return
        vals, kind, r = frame.f_locals, self.methods[frame.f_code], self.data
        if kind == "aggregate":
            r.update(scene=vals["scene"], uv=vals["uv"], ok=vals["ok"],
                     coarseGrid=vals["grid"], valid=vals["valid"], scores=vals["logits"],
                     sampled=vals["values"], weights=result[1], E1=result[0][:, :48])
        elif kind == "context":
            r.update(bins=vals["bins"], binOK=vals["valid"])
        elif kind == "observe":
            r.update(E2=result[0][:, 48:96], E3=result[0], fineGrid=vals["grid"],
                     fineOK=vals["valid"], mass=vals["mass"], D6=result[1])
        elif kind == "refine":
            r.update(G2=vals["gate"], G3=result)
        elif kind == "forward":
            r.update(B3=vals["geom"], F2=vals["skip"][:, 144:], F3=vals["skip"], H2=result[0])

    def __call__(self, batch, previous):
        self.data = {}
        prevs, gates, proposals = [], [], []
        def remember(module, inputs, result):
            prevs.append(inputs[0][:, 144:])
            gates.append(result.sigmoid()[:, 144:])
        def propose(module, inputs, result):
            proposals.append(result.tanh())
        taps = [self.net.gates.register_forward_hook(remember),
                self.net.update.register_forward_hook(propose)]
        assert sys.getprofile() is None
        try:
            sys.setprofile(self.returned)
            with torch.autocast("cuda", torch.bfloat16):
                output = self.net(batch, previous)
        finally:
            sys.setprofile(None)
            for tap in taps:
                tap.remove()
        r = self.data
        r.update(E5=torch.cat(prevs), E6=torch.cat(gates), F1=torch.cat(proposals))
        assert torch.equal(r["F2"], r["E6"]*r["E5"]+(1-r["E6"])*r["F1"])
        assert torch.equal(r["H2"], r["H1"].float().sigmoid())
        assert torch.equal(F.pixel_shuffle(r["A2"], 2), batch[0].flatten(0, 1))
        return r, output[2]


def geometry(z, normal):
    # Diagnostic clay shading, using measured axial depth and normals only.
    luma = (.45 + .38*normal[:, 2] - .24*normal[:, 0] + .13*normal[:, 1]).clamp(.12, 1)
    gray = torch.where(z>0, luma*(.45+.55*torch.exp(-z/26)), .11)
    return gray[:, None].expand(-1, 3, -1, -1)


def training_samples(probes, r, batch, gt, rng):
    for names, target in [(FISH, (batch[0].flatten(0, 1)+1)*.5),
                          (GEOM, geometry(batch[1], batch[2])), (TARGET, gt)]:
        for stride in sorted({STRIDE[k] for k in names}):
            y = tiles(target, stride)
            count = y.shape[0]*y.shape[2]*y.shape[3]
            rows = (torch.arange(count, device=y.device) if count<=8192 else
                    torch.randint(count, (8192,), generator=rng, device=y.device))
            for k in names:
                if STRIDE[k] == stride:
                    probes[k].collect(r[k], y, rows)


def direct(tensor, xy):
    return F.grid_sample(tensor.float(), xy.float(), align_corners=False)


def map_view(rgb, coords, valid):
    return direct(rgb, coords)*valid[:, None]


def control_views(r, fish, probes, v):
    """Visualise routing decisions with measured input colour. These are explicitly labelled proxies."""
    n = len(fish)
    right = fish[:, 3]
    q = probes["A4"]
    def cell_rgb(tensor):
        # Average the sixteen RGB predictions within a tile, preserving the angular layout.
        x = tensor.permute(0, 2, 3, 1).float() @ q.weight + q.bias
        return x.view(n, *x.shape[1:3], 3, 16).mean(-1).permute(0, 3, 1, 2).clamp(0,1)
    v["A5"] = cell_rgb(r["scene"][:, :, :1, :1])
    v["A6"] = cell_rgb(r["bins"].reshape(n, 48, 8, 32))*r["binOK"].reshape(n, 1, 8, 32)
    for key, coords in [("C2",r["uv"]), ("C3",r["coarseGrid"])]:
        uv = coords[:, 3, 0]
        ok = r["ok"][:, 3, 0] & (uv.square().sum(-1)<1)
        v[key] = map_view(right, uv, ok)
    v["C4"] = q.decode(r["sampled"][:, 3, 0]) * F.interpolate(
        r["valid"][:, 3, 0, None].float(), scale_factor=4)
    weights = r["weights"].view(n, 4, 4, 90, 160)
    best = r["scores"].argmax(1)
    winner = torch.zeros_like(v["C2"])
    composite = torch.zeros_like(winner)
    for i in range(4):
        xy = r["coarseGrid"][:, i].reshape(n, 360, 160, 2)
        colors = direct(fish[:, i], xy).reshape(n, 3, 4, 90, 160)
        selected = (best[:, None]==(4*i+torch.arange(4, device=best.device)[:,None,None]))
        winner += (colors * (selected&r["valid"][:, i])[:,None]).sum(2)
        composite += (colors * weights[:, i, None]).sum(2)
    v["C5"], v["C6"] = winner, composite
    grid = r["fineGrid"][:, 3]
    v["D3"] = direct(right, grid)
    v["D4"] = v["D3"]*r["fineOK"][:, 3, None]
    v["D5"] = v["D3"]*r["mass"][:, 3, None]
    v["D6"] = probes["D1"].decode(r["D6"], r["mass"].sum(1))
    v["G2"] = v["D6"]*F.interpolate(r["G2"].float(), scale_factor=2)
    # The actual retention term for the linear part of the state readout, without the intercept.
    q = probes["F2"]
    term = (r["E6"]*r["E5"]).permute(0, 2, 3, 1).float() @ q.weight
    v["E6"] = (F.pixel_shuffle(term.permute(0, 3, 1, 2), 8)+.5).clamp(0,1)


def reconstruct(probes, r, batch):
    # No labels, masks or target RGB are accepted by this function.
    fish = (batch[0]+1)*.5
    n = len(fish)
    v = {k:probes[k].decode(r[k]) for k in TARGET+GEOM}
    for k in FISH:
        v[k] = probes[k].decode(r[k][3::4])
    v["A1"] = fish[:, 3]
    v["A2"] = (F.pixel_shuffle(r["A2"][3::4],2)+1)*.5
    v["B2"] = geometry(batch[1], batch[2])
    v["B3"] = geometry(torch.expm1(5*r["B3"][:,1]), r["B3"][:,13:16])
    for k, step in [("C1",8), ("D2",4)]:
        d = batch[1][:,step//2::step,step//2::step]
        depth = torch.where(d>0, torch.exp(-d/24), 0.)
        v[k] = depth[:,None].expand(-1,3,-1,-1)
    control_views(r, fish, probes, v)
    v["H1"] = r["H1"].float().sigmoid()
    v["H2"] = r["H2"]
    assert set(v)==BLOCKS-{"B1"} and all(len(m)==n for m in v.values())
    return v


def scores(sums, views, gt, region):
    for key in FISH+GEOM+TARGET+("H2",):
        x = views[key]
        y = views["A1"] if key in FISH else views["B2"] if key in GEOM else gt
        err = (x-y).abs().mean(1)*255
        sums[key] += torch.stack([err.sum(), err.new_tensor(err.numel()),
                                  (err*region).sum() if key in TARGET+("H2",) else err.new_zeros(()),
                                  region.sum() if key in TARGET+("H2",) else err.new_zeros(())]).double()


def save_views(folder, views, gt, n):
    folder.mkdir()
    for key, tensor in {**views, "reference":gt}.items():
        for j, image in enumerate(pixels(tensor[:n])):
            Image.fromarray(image).save(folder/f"{key}_{56+j}.webp", lossless=True, method=2)


@torch.inference_mode()
def run(out):
    assert read(out/"execution.json")["kind"]=="model"
    guard(3_000_000_000)
    torch.set_num_threads(2)
    torch.manual_seed(4127)
    rng = torch.Generator(device="cuda").manual_seed(4127)
    cfg = read(STAGE/"config.json")
    assert cfg["torch"] == torch.__version__ and cfg["seed"] == 4127
    assert all(digest(Path(p))==v for p,v in cfg["source"].items())
    train = [cfg["clips"][i] for i in CALIBRATION]
    test = [next(c for c in cfg["clips"] if c["name"]==name) for name in HELD_OUT]
    assert all(c["split"]=="train" for c in train)
    assert [c["split"] for c in test]==["development","development","validation"]
    assert len({c["src"] for c in train+test})==len(train+test)
    net, rec = checkpoint(STAGE, cfg["rig"])
    assert rec["best_epoch"]==15 and rec["config"]==digest(STAGE/"config.json")
    assert not any(p.requires_grad for p in net.parameters()) and not net.training
    write(out/"plan.json", dict(checkpoint=rec["best_sha"],base=rec["config"],scripts={
        name:digest(Path(name)) for name in [__file__, "white/diagnostics/side_validation.py",
                                            "white/diagnostics/compare24.py"]},
        precision="BF16 frozen, FP32 products and FP64 normal equations",seed=4127,
        updates=0,train=train,heldOut=test,ridge=RIDGE,limitPerWindow=8192,
        selection="all 25 chronological windows per clip",stride=STRIDE))
    for c in train+test:
        verify(c)
    recorder = Recorder(net)
    probes = {k:Readout(v) for k,v in STRIDE.items()}
    for step, (paired, inp, targets) in enumerate(loader(train, 2)):
        assert not paired
        if step%25==0:
            history = None
        batch = to_device(inp)
        data, history = recorder(batch, history)
        training_samples(probes, data, batch, truth([targets[0].cuda()]), rng)
    for k,p in probes.items():
        p.seal()
    np.savez(out/"coefficients.npz", **{k+"_"+field:getattr(p,field).cpu().numpy()
        for k,p in probes.items() for field in ("weight","bias")})
    print("Readouts sealed", time.time(), flush=True)
    metrics = {}
    for step, (paired, inp, targets) in enumerate(loader(test, 2)):
        assert not paired
        idx, t = divmod(step,25)
        name = test[idx]["name"]
        if not t:
            history = None
            sums = defaultdict(int)
        batch = to_device(inp)
        data, history = recorder(batch,history)
        views = reconstruct(probes,data,batch)
        gt = truth([targets[0].cuda()])
        scores(sums, views, gt, targets[1].cuda()>0)
        if t==14:
            archive = np.load(Path("runs/sideVal01")/(name+"_14.npy"))
            assert np.array_equal(pixels(views["H2"]),archive[:,:,2560:])
            assert np.array_equal(pixels(gt),archive[:,:,:1280])
            assert np.array_equal(pixels(views["A2"]),inp[0][:,3].numpy())
            assert torch.allclose(views["B2"],views["B3"],atol=1e-5)
            save_views(out/name, views, gt, 4 if idx==0 else 1)
        if t==24:
            metrics[name]={}
            for k,s in sums.items():
                a,b,c,d = s.tolist()
                metrics[name][k] = [a/b,c/d if d else None]
    write(out/"report.json", dict(config=digest(out/"plan.json"),checkpoint=rec["best_sha"],
        coefficients=digest(out/"coefficients.npz"), n={k:v.n for k,v in probes.items()},
        framesPerClip=100, mae=metrics, peakBytes=torch.cuda.max_memory_allocated(),
        images={str(p.relative_to(out)):digest(p) for p in sorted(out.glob("*/*.webp"))}))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
