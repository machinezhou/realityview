"""Native-pixel diagnostic clips. Labels and timestamps are outside image content."""
from pathlib import Path
import sys

import cv2
from PIL import Image

from collect24 import digest, guard, read, write
from diagnostics.occlusion29_review import encoder
from diagnostics.path36_score import context
from diagnostics.trail30_review import join, panel
from diagnostics.trail30_score import load_frame
from rebuild.codec import decode_rgb
from style28 import probe


def layout(t, frames):
    def row(keys, labels, box):
        return panel([frames[k].crop(box) for k in keys.split()], labels, t)
    body = (364, 230, 940, 590)
    a = row("gt raw zeroFish", ["CARLA 参考", "原始 M", "诊断 · 鱼眼置灰"], body)
    b = row("noPaint noD6 reset", ["移除标线提示", "移除细路 D6", "清空历史 E5"], body)
    c = row("refD open refOpen", ["诊断 · 真值深度定位细路", "诊断 · 打开 G2", "真值深度 + 开门"], body)
    labels = ["CARLA 参考", "原始 M", "2.12 候选", "2.12 清空 E5"]
    keys = "gt raw boundary resetLatest"
    left = row(keys, labels, (226, 40, 746, 546))
    right = row(keys, labels, (740, 210, 1260, 716))
    return dict(detail=join(join(a, b), c), trail=join(left, right))


def run(out, root, control, latest, time):
    guard(500_000_000)
    cv2.setNumThreads(1)
    audit, src, _, labels, _ = context(root)
    paths = [root, control, latest, time]
    assert all(read(p/"execution.json")["exit_code"] == 0 for p in paths)
    records = [read(p/"audit.json") for p in paths]
    assert all(r["spec"] == audit["spec"] and r["weights"] == audit["weights"] for r in records)
    assert records[1]["baseline"] == digest(root/"audit.json")
    assert records[3]["base"] == digest(latest/"audit.json")
    groups = ["raw zeroFish noPaint noD6 reset", "refD open refOpen", "boundary", "reset"]
    streams = {}
    results = {}
    checks = (0, 50, 83, 84, 85, 86, 87, 99)
    try:
        for t in range(100):
            gt = decode_rgb((src/f"{t:03}_gt.png").read_bytes(), (720, 1280, 3), labels[t]["gt"])
            frames = {"gt": Image.fromarray(gt)}
            for p, r, keys in zip(paths, records, groups, strict=True):
                assert r["frames"][t]["ns"] == audit["spec"]["times"][t][1]
                for key in keys.split():
                    name = key if p != time else "resetLatest"
                    frames[name] = Image.fromarray(load_frame(p, key, t, r))
            for name, im in layout(t, frames).items():
                if t == 0:
                    streams[name] = encoder(out/(name+".mp4"), im.size)
                streams[name].stdin.write(im.tobytes())
                if t in checks:
                    im.save(out/f"{name}-{t:03}.png")
    finally:
        for v in streams.values():
            v.stdin.close()
        assert all(code == 0 for code in [v.wait() for v in streams.values()])
    for name in streams:
        path = out/(name+".mp4")
        with Image.open(out/f"{name}-085.png") as im:
            results[name] = probe(path, im.size)
        cap = cv2.VideoCapture(str(path))
        mae = {}
        try:
            for t in range(100):
                ok, frame = cap.read()
                assert ok
                if t in checks:
                    ref = cv2.imread(str(out/f"{name}-{t:03}.png"))
                    mae[str(t)] = float(cv2.absdiff(frame, ref).mean())
            assert not cap.read()[0] and max(mae.values()) < 5
        finally:
            cap.release()
        results[name]["mae"] = mae
    write(out/"review.json", dict(videos=results, source=digest(Path(__file__)),
          audits={str(p): digest(p/"audit.json") for p in paths}))
    print("Verified 2 x 100 frames")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
