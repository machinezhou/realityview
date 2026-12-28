"""2.16. Input-only frozen interventions. No labels, targets or target depths."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from collect24 import digest, write
from diagnostics.echo31 import module_hashes
from diagnostics.layer_readout import Recorder
from diagnostics.trail30 import CLIP, archive, load, pixels, save, setup, windows
from generator import Generator
from source_visibility import first_surface
from temporal import sample


def nominal(net, x, source, stride):
    """An unshifted same-surface proposal. Do not give mass to unused views."""
    sl = slice(stride//2, None, stride)
    z = x[1][:, None, sl, sl]
    ids = x[4][:, None, None, sl, sl]
    rays = net.fine_rays if stride == 4 else net.surround.rays
    uv, ok = net.surround.project_depth(z, rays)
    dep, owner = first_surface(source, uv)
    xyz = z*rays + z.new_tensor([-8, 0, 6])[:, None, None]
    centres = net.surround.rig[:, :3]*z.new_tensor([1, -1, 1])
    dist = torch.linalg.vector_norm(xyz[:, None]-centres[None, :, :, None, None],
                                   dim=2, keepdim=True)
    mask = ok & (z[:, None] > 0) & (dep > 0) & (ids == owner)
    mask &= (dep-dist).abs() <= (.03*dist).clamp_min(.15)
    return uv, mask & (ids > 1) & (ids < 1024)


def fine(high, grid, mass):
    values = high.reshape(len(grid), 4, -1, 320, 320)
    return sum(sample(values[:, i], grid[:, i])*mass[:, i:i+1].to(high.dtype)
               for i in range(4))


def coarse(low, grid, weights):
    n, _, _, h, w = weights.shape
    f = sample(low, grid.reshape(n*4, 4*h, w, 2))
    values = f.reshape(n, 4, low.shape[1], 4, h, w).transpose(2, 3)
    return (values*weights.unsqueeze(3).to(low.dtype)).sum((1, 2))


def branches(net, x, r, unshifted4, unshifted8):
    """Hold other direct paths fixed. Each branch evolves its own recurrent state."""
    grid4, mass = r["fineGrid"], r["mass"]
    grid8, weights = r["coarseGrid"], r["weights"].reshape(len(grid4), 4, 4, 90, 160)
    e3, d6 = r["E3"], r["D6"]
    assert torch.equal(fine(r["D1"], grid4, mass), d6)
    assert torch.equal(coarse(r["A4"], grid8, weights), r["E1"])
    yield "raw", x, (e3, d6)
    yield "reset", x, (e3, d6)
    yield "zeroFish", (torch.zeros_like(x[0]), *x[1:]), None
    a = x[6].clone()
    a[:, 1:3] = 0
    yield "noPaint", (*x[:6], a, x[7]), (e3, d6)
    yield "noD6", x, (e3, torch.zeros_like(d6))

    def replace(value):
        e = e3.clone()
        e[:, :48] = value
        return e

    # Change the image entering only one encoder path, with the original routing.
    smooth = F.avg_pool2d(x[0].flatten(0, 1), 7, 1, 3, count_include_pad=False)
    high = net.surround.encoder[:2](smooth)
    d = fine(net.reduce(high), grid4, mass)
    e = replace(coarse(net.surround.encoder[2:](high), grid8, weights))
    yield "smoothD", x, (e3, d)
    yield "smoothE", x, (e, d6)
    d = fine(r["D1"], unshifted4, mass)
    e = replace(coarse(r["A4"], unshifted8, weights))
    yield "snapD", x, (e3, d)
    yield "snapE", x, (e, d6)
    yield "snapBoth", x, (e, d)


@torch.inference_mode()
def run(out, views):
    cfg, weights, info = setup(out, views)
    info["source"].update(module_hashes(Generator))
    info["source"][str(Path(__file__).relative_to(Path.cwd()))] = digest(Path(__file__))
    rec = Recorder(load(lambda rig: Generator(rig, width=48), cfg, weights))
    net = load(lambda rig: Generator(rig, width=48), cfg, weights)
    frames = [dict(ns=t[1], png={}) for t in info["spec"]["times"]]
    states = {}
    for start, x, source, _ in windows(cfg, info):
        r, states["ref"] = rec(x, states.get("ref"))
        uv4, ok4 = nominal(net, x, source, 4)
        uv8, ok8 = nominal(net, x, source, 8)
        snap4 = torch.where(ok4.squeeze(2)[..., None], uv4.squeeze(2), r["fineGrid"])
        snap8 = torch.where(ok8[..., None], uv8, r["coarseGrid"])
        for i, im in enumerate(pixels(r["H2"])):
            t = start+i
            if info["spec"]["name"] == CLIP:
                assert np.array_equal(im, archive(t, 0))
            path = out/f"{t:03}.npz"
            values = dict(k=x[4], z=x[1], m=x[5], valid=(x[6][:, 3] & 2) > 0,
                          mass=r["mass"], grid=r["fineGrid"], nominal=uv4.squeeze(2),
                          agree=ok4.squeeze(2), gate=r["G2"].squeeze(1).float(),
                          weights=r["weights"], coarse=r["coarseGrid"],
                          agree8=ok8.squeeze(2), nominal8=uv8.squeeze(2))
            with path.open("xb") as f:
                np.savez(f, **{k: v[i].cpu().numpy() for k,v in values.items()})
            frames[t]["trace"] = digest(path)
        with torch.autocast("cuda", torch.bfloat16):
            for key, data, obs in branches(net, x, r, snap4, snap8):
                if obs is not None:
                    net.observe = lambda *args: obs
                if key == "reset":
                    net.warp_history = lambda h, *args: torch.zeros_like(h)
                try:
                    rgb, _, states[key], _, _ = net(data, states.get(key))
                    if key == "raw":
                        assert torch.equal(rgb, r["H2"])
                    for i, im in enumerate(pixels(rgb)):
                        frames[start+i]["png"][key] = save(out, key, start+i, im)
                finally:
                    if obs is not None:
                        del net.observe
                    if key == "reset":
                        del net.warp_history
        del r
        rec.data = {}
    info.update(frames=frames, peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(out/"audit.json", info)
    print(info["spec"]["name"], len(frames), list(frames[0]["png"]), info["peak_mib"])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
