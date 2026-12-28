"""Separate post-warp E5 cells with a current tracked destination from the rest."""
from pathlib import Path
import sys

import numpy as np
import torch

from collect24 import digest, read, write
from diagnostics.corr32_fallback import EvidencePair
from diagnostics.corr32_pair import background_fraction
from diagnostics.corr32_spread import tracked
from diagnostics.path36_time import observe, output
from diagnostics.trail30 import pixels, save, setup, windows
from diagnostics.trail30_score import load_frame


def replace(normal, altered, where):
    """Surgical one-step substitution only. Never write into either input history."""
    return [dict(E5=torch.where(where, b["E5"] if b else torch.zeros_like(a["E5"]), a["E5"]))
            for a, b in zip(normal, altered or [None]*len(normal), strict=True)]


@torch.inference_mode()
def run(out, previous):
    ref = read(previous/"audit.json")
    assert read(previous/"execution.json")["exit_code"] == 0
    cfg, weights, info = setup(out, Path(ref["views"]))
    assert all(ref[k] == info[k] for k in ("spec", "sources", "weights", "config", "seed"))
    info["source"].update(ref["source"])
    assert all(digest(Path(p)) == sha for p, sha in info["source"].items())
    info["source"][str(Path(__file__))] = digest(Path(__file__))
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
        actors = tracked(x[4][:, None, 4::8, 4::8])
        with torch.autocast("cuda", torch.bfloat16):
            for key, history in (("past", changed), ("own", replace(clean, changed, actors)),
                                 ("other", replace(clean, changed, ~actors)),
                                 ("resetOwn", replace(clean, None, actors)),
                                 ("resetOther", replace(clean, None, ~actors))):
                rgb = output(net, clean, history, fraction, static)
                for i, im in enumerate(pixels(rgb)):
                    t = start+i
                    if key == "past":
                        assert np.array_equal(im, load_frame(previous, key, t, ref))
                    else:
                        frames[t]["png"][key] = save(out, key, t, im)
        del clean, changed
    write(out/"audit.json", dict(**info, frames=frames, previous=digest(previous/"audit.json"),
          peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print("100 E5 swaps reproduced")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
