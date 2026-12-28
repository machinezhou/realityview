"""Compare the two independent restored sequences only after their PNGs are sealed."""
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

from collect24 import digest, guard, read, write
from diagnostics.corr32_score import baseline, l1, means
from diagnostics.echo31_score import check
from diagnostics.occlusion29_review import encoder
from diagnostics.trail30_evidence import selected
from diagnostics.trail30_review import join, panel
from diagnostics.trail30_score import load_frame, summarize
from rebuild.codec import decode_rgb
from style28 import probe
from style28_review import lamp

KEYS = ("Difix", "nuScenes")
CHECKS = (0, 43, 44, 49, 63, 85, 86)


def layout(arrays, t, state):
    images = list(map(Image.fromarray, arrays))
    tags = ["CARLA", "M  ·  2.12", *KEYS]
    full = join(panel(images[:2], ["CARLA  ·  参考", tags[1]], t),
                panel(images[2:], ["Difix", "REGEN  ·  nuScenes"], t))

    def region(box):
        return panel([im.crop(box) for im in images], tags, t)

    details = join(region((202, 47, 762, 537)), region((720, 228, 1280, 718)))
    lamps = [im.crop((532, 435, 748, 571)).resize((432, 272), Image.Resampling.NEAREST)
             for im in images]
    tags[0] += {True:"  ·  制动", False:"  ·  未制动", None:"  ·  过渡"}[state]
    return dict(Difix=images[2], nuScenes=images[3], compare=full, detail=details,
                brake=panel(lamps, tags, t))


def verify(path, size):
    info = probe(path, size)
    assert info["codec_name"] == "h264"
    cap = cv2.VideoCapture(str(path))
    info["mae"] = {}
    try:
        for t in range(100):
            ok, frame = cap.read()
            assert ok and frame.shape[:2] == size[::-1]
            if t in CHECKS:
                ref = cv2.imread(str(path.with_name(f"{path.stem}-{t:03}.png")))
                value = float(cv2.absdiff(frame, ref).mean())
                assert value < 5
                info["mae"][str(t)] = value
        assert not cap.read()[0]
    finally:
        cap.release()
    return info


def restore_record(path, key, audit):
    receipt = selected(path/"sealed.json")
    seal = read(path/"sealed.json")
    cfg = read(check(path/"config.json", seal["config"]))
    assert cfg["key"] == key and cfg["audit"] == audit and cfg["variant"] == "boundary"
    assert cfg["updates"] == 0 and len(seal["frames"]) == 100
    receipt.update(config=cfg, init_s=seal["init_s"], peak_bytes=seal["peak_bytes"],
                   predict_s=sum(r["seconds"] for r in seal["frames"]))
    return receipt, seal["frames"]


def restored(path, record, t, ns, source):
    assert (record["t"], record["ns"], record["input"]) == (t, ns, source)
    p = check(path/"frames"/f"{t:03}.png", record["png"])
    with Image.open(p) as image:
        assert image.size == (1280, 720) and image.mode == "RGB"
        return np.array(image)


def temporal(errors, previous, xy, valid, ids, sem):
    x, y, u, v = xy
    others = ids > 1
    regions = dict(all=np.ones_like(others), others=others,
                   near=(ids == 0) & (cv2.dilate(others.astype("u1"), np.ones((49, 49), "u1")) > 0),
                   wall=(sem == 4) & (x >= 1050),
                   pole=(x >= 455) & (x < 550) & (y >= 175) & (y < 225))
    return means([l1(e - cv2.remap(old, u, v, cv2.INTER_LINEAR))
                  for e, old in zip(errors, previous, strict=True)],
                 {k:np.flatnonzero(mask & valid) for k, mask in regions.items()})


def review(out, base, *paths):
    guard(1_000_000_000)
    cv2.setNumThreads(1)
    audit = selected(base/"audit.json")["sha256"]
    main = read(base/"audit.json")
    spec = main["spec"]
    assert audit == read(Path("reports/white/corr32.json"))["clips"][spec["name"]]["audits"][-1]
    runs, records = {}, []
    for key, path in zip(KEYS, paths, strict=True):
        runs[key], rows = restore_record(path, key, audit)
        records.append(rows)
    src, dst = Path(spec["src"]), Path(spec["dst"])
    geom = baseline(spec)[2]
    original = read(geom/"audit.json")
    assert original["spec"] == spec
    labels = read(check(dst/"supervision.json", spec["labels"]))
    yy, xx = np.indices((720, 1280), dtype="f4")
    videos, sizes, rows = {}, {}, []
    try:
        for t in range(100):
            ns = spec["times"][t][1]
            source = main["frames"][t]["png"]["boundary"]
            assert ns == main["frames"][t]["ns"]
            images = [load_frame(base, "boundary", t, main),
                      *[restored(p, rec[t], t, ns, source) for p, rec in zip(paths, records, strict=True)]]
            gt = decode_rgb((src/f"{t:03}_gt.png").read_bytes(), (720, 1280, 3), labels[t]["gt"])
            arrays = [gt, *images]
            state = labels[t]["optical"]["actors"][0]["state"][0]
            row = dict(t=t, ns=ns, brake=state, red=[float(lamp(a)[0]) for a in arrays], time={})
            errors = [im.astype("f4") - gt for im in images]
            if t:
                with np.load(check(dst/f"{t:03}.npz", labels[t]["mask"])) as d:
                    ids, sem = d["target"], d["semantic"]
                with np.load(check(geom/f"{t:03}.npz", original["frames"][t]["geom"])) as d:
                    valid = d["valid"]
                    dx, dy = d["m"].astype("f4")
                row["time"] = temporal(errors, old, (xx, yy, xx+dx, yy+dy), valid, ids, sem)
            old = errors
            rows.append(row)
            for name, im in layout(arrays, t, state).items():
                if t == 0:
                    sizes[name] = im.size
                    videos[name] = encoder(out/(name+".mp4"), im.size)
                videos[name].stdin.write(im.tobytes())
                if t in CHECKS:
                    im.save(out/f"{name}-{t:03}.png", compress_level=1)
    finally:
        for handle in videos.values():
            handle.stdin.close()
        assert all(code == 0 for code in [handle.wait() for handle in videos.values()])
    results = {name:verify(out/(name+".mp4"), size) for name, size in sizes.items()}
    on, off = [np.array([r["red"] for r in rows if r["brake"] is k]) for k in (True, False)]
    assert len(on) == 20 and len(off) == 78
    lamps = dict(columns=["CARLA", "M", *KEYS], on=len(on), off=len(off),
                 delta=(on.mean(0)-off.mean(0)).tolist(), gap=(on.min(0)-off.max(0)).tolist())
    timing = dict(columns=["pixels", "M", *KEYS], values=summarize(rows, "time"))
    scripts = ["style33_review.py", "style28_review.py", "occlusion29_review.py", "trail30_review.py",
               "corr32_score.py", "trail30_score.py", "trail30_evidence.py", "echo31_score.py"]
    sources = {k:digest(Path(__file__).with_name(k)) for k in scripts}
    write(out/"review.json", dict(clip=spec["name"], audit=audit, geometry=digest(geom/"audit.json"),
          sources=sources, runs=runs, videos=results, lamps=lamps, temporal=timing, rows=rows))
    print(lamps, timing)


def evidence(path, out):
    receipt = selected(path)
    data = read(path)
    data.pop("rows")
    for v in data["videos"].values():
        v["frames"] = len(v.pop("pts_s"))
    write(out, dict(review=receipt, **data))


if __name__ == "__main__":
    if sys.argv[1] == "evidence":
        evidence(*map(Path, sys.argv[2:]))
    else:
        review(*map(Path, sys.argv[1:]))
