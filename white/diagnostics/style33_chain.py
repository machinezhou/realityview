"""Offline REGEN nuScenes on sealed Difix PNGs. Export the native clip only."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch

from style28 import gan, probe, save, sha, SEED, W, H, N
from occlusion29_review import encoder


def read(path):
    return json.loads(path.read_text())


@torch.no_grad()
def run(out, source, direct):
    assert read(out/"execution.json")["kind"] == "model"
    for path in (source, direct):
        assert read(path/"execution.json")["exit_code"] == 0
        assert sha(path/"config.json") == read(path/"sealed.json")["config"]
    prior = read(direct/"config.json")
    cfg = read(source/"config.json")
    assert prior["key"] == "nuScenes" and cfg["key"] == "Difix"
    assert prior["audit"] == cfg["audit"] and prior["seed"] == cfg["seed"] == SEED
    assert sha(Path(__file__).with_name("style28.py")) == prior["scripts"]["style28.py"]
    inputs = read(source/"sealed.json")["frames"]
    audit = Path(cfg["base"])/"audit.json"
    assert sha(audit) == cfg["audit"] and len(inputs) == N
    frames = read(audit)["frames"]
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    config = dict(key="Difix-to-nuScenes", seed=SEED, updates=0, precision="fp32",
                  source_dir=str(source), input_seal=sha(source/"sealed.json"),
                  direct_config=sha(direct/"config.json"), clip=cfg["clip"],
                  script=sha(__file__), torch=str(torch.__version__))
    model = gan("nuscenes", config)
    assert all(config[k] == prior[k] for k in ("weights", "source", "precision", "parameters", "torch"))
    save(out/"config.json", config)
    folder = out/"frames"
    folder.mkdir()
    records = []
    video = out/"Difix-nuScenes.mp4"
    handle = encoder(video, (W, H))
    try:
        for t, row in enumerate(inputs):
            assert row["t"] == t and row["ns"] == frames[t]["ns"]
            assert row["input"] == frames[t]["png"]["boundary"]
            p = source/"frames"/f"{t:03}.png"
            assert sha(p) == row["png"]
            with Image.open(p) as im:
                assert im.size == (W,H) and im.mode == "RGB"
                result = model(np.array(im))
            assert result.shape == (H,W,3) and result.dtype == np.uint8 and result.max() > result.min()
            target = folder/p.name
            with target.open("xb") as f:
                Image.fromarray(result).save(f, format="PNG", compress_level=1)
            records.append(dict(t=t, ns=row["ns"], input=row["png"], png=sha(target)))
            handle.stdin.write(result.tobytes())
    finally:
        handle.stdin.close()
        assert handle.wait() == 0
    info = probe(video, (W,H))
    assert info["codec_name"] == "h264" and len({r["png"] for r in records}) == N
    cap = cv2.VideoCapture(str(video))
    try:
        for r in records:
            ok, image = cap.read()
            assert ok
            ref = cv2.imread(str(folder/f"{r['t']:03}.png"))
            r["mae"] = float(cv2.absdiff(image,ref).mean())
            assert r["mae"] < 5
        assert not cap.read()[0]
    finally:
        cap.release()
    save(out/"sealed.json",dict(config=sha(out/"config.json"), video=info, frames=records))
    print(video, info["duration"], len(records), max(r["mae"] for r in records))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
