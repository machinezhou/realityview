"""Frozen 2.12, one continuous state, camera inputs and white geometry only."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from collect24 import digest, guard, read, write
from diagnostics.corr32_fallback import EvidencePair
from diagnostics.trail30 import STAGE, pixels, save, verify
from fit_data import to_device
from rebuild.codec import decode_rgb
from rebuild.reader import model_tuple
from rebuild.windows import stack


def inputs(geom, take, meta, records, t):
    row, geo = meta["frames"][t], records[t]
    path = take/f"{t:03}.json"
    assert digest(path) == row["sr"]
    sr = read(path)
    assert sr["ns"] == row["ns"] == geo["ns"] and sr["frame"] == row["frame"]
    if t:
        prev = records[t-1]["ns"]
        assert abs(sr["ns"]-prev-10**8)<1000 and sr["frame"]==meta["frames"][t-1]["frame"]+1
    fish = decode_rgb((take/f"{t:03}_fish.png").read_bytes(),(4,640,640,3),row["fish"])
    ego = np.array([float(v or 0) for v in sr["ego_lights"]]+sr["ego_valid"],"f4")
    src,rt = geom/f"src{t:03}.npy",geom/f"rt{t:03}.npz"
    assert digest(src)==geo["src"] and digest(rt)==geo["rt"]
    with np.load(rt) as f:
        x = model_tuple((fish,*(f[key] for key in ("z","n","c","k","m","a")),ego))
    return x,np.load(src),sr


@torch.inference_mode()
def run(out, geom):
    guard(3_000_000_000)
    assert read(out/"execution.json")["kind"]=="model" and read(geom/"execution.json")["exit_code"]==0
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cfg,res = verify(STAGE)
    torch.manual_seed(cfg["seed"])
    checkpoint = STAGE/"best16.pt"
    prior = Path("runs/corr32pick/audit.json")
    assert digest(prior)==read(Path("reports/white/corr32.json"))["clips"]["e27blind14b0a1"]["audits"][-1]
    ref = read(prior)
    assert ref["entry"]=="observation_choice.ChoiceGenerator" and ref["weights"]==res["best_sha"]==digest(checkpoint)
    assert all(digest(Path(p))==sha for p,sha in ref["source"].items())
    info = read(geom/"geometry.json")
    take = Path(info["take"])
    assert digest(take/"take.json")==info["input_sha"] and read(take/"execution.json")["exit_code"]==0
    meta = read(take/"take.json")
    assert len(meta["frames"])==len(info["records"])==201
    assert digest(take/"rig.json")==meta["rig"] and read(take/"rig.json")["rig"]==cfg["rig"]
    weights = torch.load(checkpoint,map_location="cpu",weights_only=True)["net"]
    pair = EvidencePair(cfg,weights)
    frames = []
    for start in range(0,201,4):
        indices = range(start,min(start+4,201))
        cpu,src,sr = zip(*(inputs(geom,take,meta,info["records"],i) for i in indices))
        x = to_device(stack(cpu))
        sources = torch.from_numpy(np.stack(src)).cuda().permute(0,1,4,2,3).contiguous()
        outputs = pair.step(x,sources,sr)["boundary"]
        assert len(outputs)==len(indices) and torch.isfinite(outputs).all()
        for t,image in zip(indices,pixels(outputs),strict=True):
            assert np.ptp(image)>0
            frames.append(dict(t=t,ns=meta["frames"][t]["ns"],png=save(out,"frames",t,image)))
    assert len(frames)==201
    write(out/"sealed.json",dict(script=digest(Path(__file__)),entry=ref["entry"],variant="boundary",
          reference_replay=digest(prior),source=ref["source"],weights=res["best_sha"],seed=cfg["seed"],
          geom=str(geom),geometry=digest(geom/"geometry.json"),fps=10,display_frames=200,frames=frames,
          torch=str(torch.__version__),peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
