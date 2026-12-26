"""Read-only data for the pixel animation. Run through bounded_run.py, never train."""
from pathlib import Path
import argparse
import numpy as np
import torch

from collect24 import digest, guard, read, write
from diagnostics.compare24 import checkpoint
from diagnostics.side_validation import verify
from diagnostics.feature_tour import Gallery
from fit_data import to_device
from multi_train import loader
from overfit import pixels

STAGE = Path("runs/m25train01")
CLIP = "side4p059"
POINTS = [(892, 532), (868, 476), (996, 524), (996, 460), (1060, 500)]


def numbers(tensor):
    return tensor.float().cpu().numpy().round(7).tolist()


def describe(x, y, batch, net, features, stored):
    _, z, _, _, ids, flow, flags, _ = batch
    i, j = y // 8, x // 8
    w, delta, uv, ok = features["samples"]
    w = w[0, :, i, j].reshape(4, 4)
    a, b = divmod(int(w.argmax()), 4)
    uv, delta = [arr[0, :, :, i, j] for arr in (uv, delta)]
    grid = uv + delta
    valid = ok[0, :, :, i, j] & (grid.square().sum(-1) < 1)
    # grid_sample with align_corners=False. Use pixel centres for all displayed coordinates.
    pos = (grid[a, b] + 1) * 320 - .5
    u, v = map(int, pos.round().long().tolist())
    assert 6 <= u < 634 and 6 <= v < 634 and valid[a, b]
    r, s = v // 2, u // 2
    fish = pixels((batch[0][0, a:a+1] + 1) * .5)[0]
    block = features["surround.encoder.0"][a, :, r, s]
    assert np.array_equal(((block+1)*127.5).round().byte().cpu().numpy(),
                          fish[2*r:2*r+2, 2*s:2*s+2].transpose(2, 0, 1).flatten())
    def vector(name, stride, count=16):
        return numbers(features[name][0, :count, y//stride, x//stride])
    def shuffle(name, step):
        t = features[name][0, :4, y//step, x//step]
        flat = features[name[:-1]+"1"][0, 0, y//step*2:y//step*2+2, x//step*2:x//step*2+2]
        assert torch.equal(t, flat.flatten())
        return numbers(t)
    return dict(
        xy=[x, y], depth=float(z[0, y, x]), instance=int(ids[0, y, x]),
        backward=numbers(flow[0, :, y, x]), historyValid=bool(flags[0, 3, y, x] & 2),
        weights=numbers(w), valid=valid.tolist(), offset=numbers(delta*320),
        samples=numbers((grid+1)*320-.5), source=[a, b, u, v], patch=fish[v-9:v+10, u-9:u+10].tolist(),
        packed=numbers(block), high=numbers(features["surround.encoder.1"][a, :, r, s]),
        low=numbers(features["surround.encoder.3"][a, :, v//4, u//4]),
        appearance=vector("appearance", 8, 48), geometry=vector("down", 8),
        fused=vector("fuse", 8), update=numbers(features["gates"][0, 144:160, i, j].sigmoid()),
        gate=float(features["gate"][0, 0, y//4, x//4].sigmoid()),
        memory=vector("memory", 8), first=shuffle("rgb.up.0", 4), second=shuffle("rgb.out.0", 2),
        logits=vector("rgb.out.4", 1), rgb=stored[0, y, x+2560].tolist(),
        gt=stored[0, y, x].tolist(), parent=stored[0, y, x+1280].tolist())


@torch.inference_mode()
def main(out):
    assert read(out/"execution.json")["kind"] == "model"
    guard(500_000_000)
    cfg = read(STAGE/"config.json")
    assert all(digest(Path(f)) == value for f, value in cfg["source"].items())
    assert cfg["seed"] == 4127 and cfg["torch"] == torch.__version__
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    clip, = [item for item in cfg["clips"] if item["name"] == CLIP]
    assert clip["split"] == "development"
    verify(clip)
    net, meta = checkpoint(STAGE, cfg["rig"])
    assert meta["config"] == digest(STAGE/"config.json") and meta["best_epoch"] == 15
    features = {}

    def watch(name):
        def capture(module, inputs, output):
            features.setdefault(name, output)
            if name == "middle":
                features["memory"] = inputs[0][:, 144:]
        return capture

    original = net.surround.aggregate

    def record(f, q, z):
        values, weights, shift = original(f, q, z)
        features["samples"] = (weights, shift, *net.surround.project(z))
        features["appearance"] = values
        return values, weights, shift

    gallery = Gallery(out)
    history = None
    for step, (paired, inputs, _) in enumerate(loader([clip], 2)):
        assert not paired
        if step == 14:
            for name in ("surround.encoder.0", "surround.encoder.1", "surround.encoder.3",
                         "down", "fuse", "gates", "middle", "gate", "rgb.up.0", "rgb.up.1",
                         "rgb.out.0", "rgb.out.1", "rgb.out.4"):
                net.get_submodule(name).register_forward_hook(watch(name))
            net.surround.aggregate = record
        batch = to_device(inputs)
        if step == 14:
            gallery.start(net, batch, history)
        with torch.autocast("cuda", torch.bfloat16):
            rgb, _, history, _, _ = net(batch, history)
        if step == 14:
            break
    # Only open the stored comparisons AFTER frozen inference.
    path = Path("runs/sideVal01") / (CLIP + "_14.npy")
    stored = np.load(path, allow_pickle=False)
    assert np.array_equal(stored[:, :, 2560:], pixels(rgb))
    write(out/"trace.json", dict(checkpoint=meta["best_sha"], config=meta["config"],
          script=digest(Path(__file__)), clip=CLIP, frame=56, time=clip["times"][56],
          seed=4127, precision="BF16 autocast", updates=0, reference=digest(path),
          points=[describe(x, y, batch, net, features, stored) for x,y in POINTS]))
    gallery.finish(clip, stored, out)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("out", type=Path)
    main(args.parse_args().out)
