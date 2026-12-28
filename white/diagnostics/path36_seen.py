"""Replay only the training clips selected by the pre-existing coverage rule.

Frozen checkpoint, no target access. Compare the actual training window lengths
with full chronological inference on exactly the same frames.
"""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from collect24 import digest, guard, read, write
from diagnostics.report27 import verify
from diagnostics.trail30 import STAGE, load, pixels, save
from expand.windows import Windows
from fit_data import to_device
from generator import Generator
from rebuild.reader import model_tuple
from rebuild.windows import frame_indices, stack


def cuts(dataset, order):
    """Decode the sealed sampling schedule without opening a target."""
    result = {}
    for index in order:
        paired, frames = frame_indices(int(index), len(dataset), dataset.pairs)
        length = 2 if paired else 4
        for n in range(0, 4, length):
            j, start = frames[n]
            assert frames[n:n+length] == [(j, start+i) for i in range(length)]
            assert (j, start) not in result
            result[j, start] = length
    for j in range(len(dataset.clips)):
        assert [t for start in range(100) for t in range(start, start+result.get((j, start), 0))] == list(range(100))
    return result


@torch.inference_mode()
def run(out, coverage):
    assert read(out/"execution.json")["kind"] == "model"
    guard(4_000_000_000)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cfg, result = verify(STAGE)
    torch.manual_seed(cfg["seed"])
    assert result["best_epoch"] == 16
    matches = read(coverage/"coverage.json")
    assert matches["source"] == digest(Path("white/diagnostics/trail30_coverage.py"))
    assert matches["catalog"] == cfg["catalog_sha"]
    all_clips = read(Path(cfg["catalog"]))
    clips = [s for s in all_clips if s["split"] == "train"]
    assert [s["name"] for s in clips] == cfg["train"]
    dataset = Windows(clips, Path(cfg["catalog"]))
    assert digest(STAGE/"schedule.npy") == cfg["order"]
    schedule = cuts(dataset, np.load(STAGE/"schedule.npy")[0])
    selected = {j for key in ("2Moving", "3Moving") for j, *_ in matches["groups"][key]}
    chosen = [all_clips[j] for j in sorted(selected)]
    assert all(s["split"] == "train" and s["name"] in cfg["train"] for s in chosen)
    weights = torch.load(STAGE/"best16.pt", map_location="cpu", weights_only=True)["net"]
    net = load(lambda rig: Generator(rig, width=48), cfg, weights)
    records = {}
    with dataset.reader as reader:
        for spec in sorted(chosen, key=lambda s: s["map"]):
            name = spec["name"]
            j = cfg["train"].index(name)
            state = None
            root = out/name
            root.mkdir()
            rows = []
            for start in range(0, 100, 4):
                cpu = stack([model_tuple(reader.read(name, t)) for t in range(start, start+4)])
                x = to_device(cpu)
                with torch.autocast("cuda", torch.bfloat16):
                    full, _, state, _, _ = net(x, state)
                    length = schedule[j, start]
                    short = torch.cat([net(tuple(v[i:i+length] for v in x))[0]
                                       for i in range(0, 4, length)])
                for i, (a, b) in enumerate(zip(pixels(full), pixels(short), strict=True)):
                    t = start+i
                    path = root/f"{t:03}.npz"
                    with path.open("xb") as f:
                        np.savez_compressed(f, k=cpu[4][i].numpy())
                    rows.append(dict(ns=spec["times"][t][1], geometry=digest(path),
                                     start=(j, t) in schedule,
                                     png=dict(full=save(root, "full", t, a), short=save(root, "short", t, b))))
            records[name] = dict(frames=rows, spec=spec)
    write(out/"audit.json", dict(clips=records, source=digest(Path(__file__)), seed=cfg["seed"],
          schedule=cfg["order"], catalog=cfg["catalog_sha"], config=digest(STAGE/"config.json"),
          coverage=digest(coverage/"coverage.json"), weights=result["best_sha"],
          peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print(len(records), "matched training clips, full and short, frozen")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
