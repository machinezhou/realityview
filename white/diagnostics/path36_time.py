"""Counterfactuals at E5 in the exact 2.12 candidate, including its second G4 stream."""
from pathlib import Path
import sys

import numpy as np
import torch

from collect24 import digest, read, write
from diagnostics.corr32_boundary import protect_last
from diagnostics.corr32_fallback import EvidencePair
from diagnostics.corr32_pair import background_fraction, route
from diagnostics.corr32_spread import abstain, null_features, record, tracked
from diagnostics.trail30 import pixels, save, setup, windows
from diagnostics.trail30_score import load_frame


def observe(pair, x, src, sr):
    v, pair.primary = record(pair.rec, x, pair.primary, src, sr)
    net = pair.empty
    # The secondary branch reuses observations, so it does not execute A2.
    gates = []
    hook = net.gates.register_forward_pre_hook(lambda m, args: gates.append(args[0]))
    try:
        data, pair.secondary = null_features(net, x, v, pair.secondary, src, sr)
        b = dict(B5=v["B5"], G4=data["G4"])
        b["E4"], b["E5"] = torch.cat(gates).chunk(2, 1)
        _, b["D6"] = abstain(v["E3"], v["D6"], x[4], net.width)
        return v, b
    finally:
        hook.remove()


def replay(net, rec, e5):
    states = []
    for cur, prev in zip(rec["E4"].split(1), e5.split(1), strict=True):
        reset, keep = net.gates(torch.cat([cur, prev], 1)).sigmoid().chunk(2, 1)
        update = net.update(torch.cat([cur, reset*prev], 1)).tanh()
        states.append(keep*prev+(1-keep)*update)
    f3 = torch.cat([rec["E4"], torch.cat(states)], 1)

    def merge(lower, skip):
        up = torch.nn.functional.interpolate(lower, size=skip.shape[-2:], mode="bilinear",
                                             align_corners=False)
        return torch.cat([up, skip], 1)

    mid = net.middle(f3)
    f6 = net.up16(merge(net.deep(mid), mid))
    g1 = net.up8(merge(f6, f3))
    g3 = net.refine(rec["B5"], g1, rec["D6"])
    return net.up4(merge(g1, g3))


def output(net, feature, past, fraction, static):
    a, b = [replay(net, r, torch.zeros_like(r["E5"]) if past is None else past[i]["E5"])
            for i, r in enumerate(feature)]
    if feature is past:
        assert torch.equal(a, feature[0]["G4"]) and torch.equal(b, feature[1]["G4"])
    return protect_last(net.rgb, a, route(a, b, fraction), static)


@torch.inference_mode()
def run(out, base, pulse):
    ref, probe = [read(p/"audit.json") for p in (base, pulse)]
    assert all(read(p/"execution.json")["exit_code"] == 0 for p in (base, pulse))
    assert probe["base"] == digest(base/"audit.json")
    cfg, weights, info = setup(out, Path(ref["views"]))
    assert all(ref[k] == probe[k] == info[k] for k in ("spec", "sources", "weights", "config", "seed"))
    info["source"].update(ref["source"])
    assert all(digest(Path(p)) == sha for p, sha in info["source"].items())
    for p in (Path(__file__), Path("white/diagnostics/corr32_pulse.py")):
        info["source"][str(p)] = digest(p)
    info.update(base=digest(base/"audit.json"), pulse=digest(pulse/"audit.json"))
    frames = [dict(ns=t[1], png={}) for t in info["spec"]["times"]]
    normal, alt = [EvidencePair(cfg, weights) for _ in range(2)]
    net = normal.rec.net
    for start, x, src, sr in windows(cfg, info):
        inject = ((torch.arange(len(sr), device=src.device)+start)%10 == 0)[:, None, None, None]
        mask = inject & tracked(src[:, :, 1])
        fish = torch.where(mask[:, :, None], (x[0]+40/127.5).clamp_max(1), x[0])
        clean = observe(normal, x, src, sr)
        changed = observe(alt, (fish, *x[1:]), src, sr)
        fraction = background_fraction(x[1], x[4])
        static = (x[1] > 0) & ((x[4] == 0) | (x[4] >= 1024))
        with torch.autocast("cuda", torch.bfloat16):
            for key, obs, history in (("clean", clean, clean), ("pulse", changed, changed),
                                      ("past", clean, changed), ("observations", changed, clean),
                                      ("reset", clean, None)):
                rgb = output(net, obs, history, fraction, static)
                for i, im in enumerate(pixels(rgb)):
                    t = start+i
                    if key in ("clean", "pulse"):
                        path, record_ = (base, ref) if key == "clean" else (pulse, probe)
                        assert np.array_equal(im, load_frame(path, "boundary", t, record_))
                    else:
                        frames[t]["png"][key] = save(out, key, t, im)
        del clean, changed
    write(out/"audit.json", dict(**info, frames=frames, peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print("100 frames, normal and pulsed replays verified")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
