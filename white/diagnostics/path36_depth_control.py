"""NON-DEPLOYABLE CARLA DEPTH CONTROL. Never import from an inference path.

Use actor axial depth ONLY as a diagnostic sampling address. Never use target
RGB, never replace the geometry stream, never fill previously absent observations.
"""
from pathlib import Path
import sys

import numpy as np
import torch

from collect24 import digest, read, write
from diagnostics.echo31_score import check
from diagnostics.layer_readout import Recorder
from diagnostics.path36 import coarse, fine, nominal
from diagnostics.trail30 import load, pixels, save, setup, windows
from diagnostics.trail30_score import load_frame
from generator import Generator


def reference(inputs, net, x, source, stride):
    agree = nominal(net, x, source, stride)[1]
    uv, hit = nominal(net, inputs, source, stride)
    return uv, agree & hit


def controlled(net, x, source, r, inputs):
    n = len(x[0])
    uv, ok = reference(inputs, net, x, source, 4)
    ok = ok.squeeze(2)
    mass = r["mass"]
    loc = torch.where(ok[..., None], uv.squeeze(2), r["fineGrid"])
    high = r["D1"]
    d = fine(high, loc, mass)
    gate = (mass*ok).amax(1, keepdim=True) >= .25
    # Keep the original total mass including the null option. Redistribute
    # only when a supported lens previously had substantial weight.
    accepted = mass*ok
    restricted = torch.where(gate, accepted*(mass.sum(1, keepdim=True) /
                             accepted.sum(1, keepdim=True).clamp_min(.25)), mass)
    torch.testing.assert_close(restricted.sum(1), mass.sum(1))
    uv8, ok8 = reference(inputs, net, x, source, 8)
    grid = torch.where(ok8[..., None], uv8, r["coarseGrid"])
    e = r["E3"].clone()
    e[:, :48] = coarse(r["A4"], grid, r["weights"].reshape(n, 4, 4, 90, 160))

    yield "open", r["E3"], r["D6"], gate
    yield "refD", r["E3"], d, None
    yield "refBoth", e, d, None
    yield "refOpen", r["E3"], d, gate
    yield "refViews", r["E3"], fine(high, loc, restricted), None


def probe(net, x, state, obs, gate):
    net.observe = lambda *args: obs
    # A single scalar gate controls all D6 channels at one destination.
    hook = None
    if gate is not None:
        hook = net.gate.register_forward_hook(lambda m, a, y: y.masked_fill(gate, torch.inf))
    try:
        with torch.autocast("cuda", torch.bfloat16):
            rgb, _, state, _, _ = net(x, state)
        assert torch.isfinite(rgb).all()
        return pixels(rgb), state
    finally:
        del net.observe
        if hook is not None:
            hook.remove()


@torch.inference_mode()
def run(out, root):
    baseline = read(root/"audit.json")
    assert read(root/"execution.json")["exit_code"] == 0
    cfg, weights, info = setup(out, Path(baseline["views"]))
    assert all(info[k] == baseline[k] for k in ("spec", "seed", "config", "sources", "weights"))
    info["source"].update(baseline["source"])
    for p, sha in info["source"].items():
        check(Path(p), sha)
    src = Path(info["spec"]["src"])
    raw = read(src/"raw.json")
    info.update(reference="diagnostic_only_CARLA_depth", raw=digest(src/"raw.json"),
                baseline=digest(root/"audit.json"))
    info["source"][str(Path(__file__))] = digest(Path(__file__))
    rec = Recorder(load(lambda rig: Generator(rig, width=48), cfg, weights))
    net = load(lambda rig: Generator(rig, width=48), cfg, weights)
    states = {}
    frames = [dict(ns=t[1], png={}) for t in info["spec"]["times"]]
    for start, x, source, _ in windows(cfg, info):
        r, states["raw"] = rec(x, states.get("raw"))
        surfaces = []
        for i, im in enumerate(pixels(r["H2"])):
            t = start+i
            assert np.array_equal(im, load_frame(root, "raw", t, baseline))
            with np.load(check(src/f"{t:03}_seg.npz", raw["frames"][t]["seg"])) as arr:
                depth = arr["depth"].astype("f4")
                surfaces.append(np.where(depth < 65535, depth*.001, 0.))
        # Only this tuple goes to the projection probe, never to B3 or forward.
        ref = (x[0], torch.from_numpy(np.stack(surfaces)).cuda(), *x[2:])
        for key, e, d, gate in controlled(net, x, source, r, ref):
            result, states[key] = probe(net, x, states.get(key), (e, d), gate)
            for i, im in enumerate(result):
                frames[start+i]["png"][key] = save(out, key, start+i, im)
        rec.data = {}
        del r
    write(out/"audit.json", dict(**info, frames=frames, peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print(info["reference"], list(frames[0]["png"]))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
