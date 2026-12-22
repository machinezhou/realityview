"""Read sealed fields only, verify fingerprints and report rule reach. No pipeline imports."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def checked(path, digest):
    assert sha(path.read_bytes()) == digest, path
    return path


def target_vehicle(route, t, pins, actor):
    if route == "turn":
        def load_mid(layer):
            path = Path(f"runs/transfer01/raw/{layer}/{t + 100:03d}.npz")
            with np.load(checked(path, pins[str(path)])) as record:
                return record["mid"]
        depth, labels = load_mid("depth"), load_mid("instance_segmentation")
    else:
        path = Path(f"runs/space01/truth_8m/{t:03d}.npz")
        with np.load(checked(path, pins[str(path)])) as record:
            depth, labels = record["depth"], record["instance_segmentation"]
    z = ((depth[:, :, 0].astype("f") * 256 + depth[:, :, 1]) * 256 + depth[:, :, 2]) * (1000. / 16777215)
    obj = labels[:, :, 0].astype("uint16") * 256 + labels[:, :, 1]
    tag = labels[:, :, 2]
    if route == "straight":
        actor = np.bincount(obj[270:320, 410:421].ravel()).argmax()
    traffic = (z > .25) & (z <= 120) & (((tag == 14) & (obj != actor)) | (tag == 15))
    return traffic, z, tag


def measure(route, gt_dir):
    root = Path("runs")
    a = root / f"night_pair_{route}"
    iv = root / "phase4_5a" / route / "prefer"
    b = root / "phase4_5b" / route
    first = root / "phase4_5c" / route / "sweep"
    second = root / "phase4_5c_checked" / route
    proof = read(Path("reports/phase4/surfaces/receipt.json"))["proof"]
    for arm in ("sweep", "patch", "votes", "score"):
        checked(second / arm / "freeze.json", proof[arm + "_" + route])
    ranging = read(iv / "ranges.json")["frames"]
    up = read(b / "sources/manifest.json")
    mask = np.load(checked(b / "sources/mask.npy", up["mask"]))
    ref = read(b / "mixlocal/ranges.json")["frames"]
    seed, final, projected, votes = (read(p / "freeze.json") for p in
                                    (first, second / "sweep", second / "patch", second / "votes"))
    assert final["parent"] == sha((first / "freeze.json").read_bytes())
    for code in (seed, final, votes, read(iv / "input.json"), read(second / "patch/input.json")):
        for file, digest in code["code"].items():
            checked(Path(file), digest)
    for path, key in [(iv / "ranges.json", "prior/ranges.json"),
                      (b / "sources/manifest.json", "sources/manifest.json"),
                      (b / "mixlocal/ranges.json", "mixlocal/ranges.json")]:
        checked(path, final["inputs"][key])
    parent = read(second / "score/freeze.json")
    pins = read(checked(second / "score/inputs.json", parent["manifest"]))
    actor = read(root / gt_dir / "review/audit.json")["actors"][0] if route == "turn" else None
    flat = root / "phase4_4a" / route / "flat/data"
    before_plane = read(flat / "study/roadview/frozen.json")["source_range"]
    baseline = read(checked(a / "study/roadview/frozen.json", pins["runs/input/a/road.json"]))["source_range"]
    src = read(checked(b / "sources/input.json", up["input"]))
    for name, digest in src["code"].items():
        checked(Path("work/scripts/canopy") / name, digest)
    for name, digest in final["space"].items():
        checked(Path("work/scripts/space") / name, digest)
    spec = read(flat / "study/native5/frozen.json")
    assert spec["arm"] == "flat" and spec["baseline"] == pins["runs/input/a/native5/frozen.json"]
    checked(Path("work/scripts/controls/prepare.py"), spec["code44"]["prepare.py"])
    counts = Counter()
    source_tags = {}
    native = read(checked(a / "study/native5/frozen.json", pins["runs/input/a/native5/frozen.json"]))

    def compare(group, old, new, gt):
        take = (gt > .25) & (gt <= 120) & (new != old)
        before = np.abs((old[take] - gt[take]) / gt[take])
        after = np.abs((new[take] - gt[take]) / gt[take])
        for label, flags in [("n", take), ("better", after < before), ("worse", after > before),
                             ("fixed20", (before > .2) & (after <= .2)),
                             ("broken20", (before <= .2) & (after > .2))]:
            counts[f"{group}_{label}"] += int(np.count_nonzero(flags))

    for t in range(101):
        name = f"{t:03d}.npz"
        path = root / gt_dir / f"distance/{t:03d}.npy"
        gt = np.load(checked(path, pins[str(path)]), mmap_mode="r")
        orig = np.load(checked(a / f"distance/{t:03d}.npy", baseline[t]), mmap_mode="r")
        free = np.load(checked(flat / f"distance/{t:03d}.npy", before_plane[t]), mmap_mode="r")
        audit = root / "phase4_1" / route / "audit" / name
        with np.load(checked(audit, pins[str(audit)])) as source:
            ground, tag = source["ground"], source["tag"]
        source_tags[t] = tag.ravel()
        source_tags.pop(t - 51, None)
        assert ground.sum() == native["counts"][t][1] and not np.any((orig != free) & ~ground)
        counts["baseline_ground"] += int(ground.sum())
        near = ground & (gt > .25) & (gt <= 120)
        counts["ground_gt"] += int(near.sum())
        for label, code in (("road", 1), ("sidewalk", 2)):
            sel = near & (tag == code)
            truth = gt[sel].astype("d")
            before, after = abs(free[sel] / truth - 1), abs(orig[sel] / truth - 1)
            counts[label + "_ground"] += len(before)
            counts[label + "_worse10"] += int(((before < .1) & (after >= .1)).sum())
            counts[label + "_better10"] += int(((after < .1) & (before >= .1)).sum())
        row = ranging[t]
        with np.load(checked(iv / ("d" + name), row["digest"])) as data:
            d = (orig.view("u4") ^ data["xor"]).view("f")
        assert sha(d) == row["raw"] and row["long"] == row["different"]
        conflict = (orig > 0) & (d > 0) & (np.abs(orig - d) > .15 * np.minimum(orig, d))
        assert conflict.sum() == row["conflict"] and row["mixed"] == 0
        counts["interval_changes"] += row["different"]
        counts["interval_conflicts"] += row["conflict"]
        compare("conflict", orig[conflict], d[conflict], gt[conflict])
        sky = up["frames"][t]
        for lens in sky["lenses"]:
            counts["upper_used"] += lens["used"]
            if lens["used"] and all(c == 1 for c in lens["coeff"]):
                counts["upper_all_neutral"] += lens["used"]
        for arm in ("raw", "local"):
            with np.load(checked(b / "sources" / arm / name, sky["arms"][arm]["sha"])) as data:
                if arm == "raw":
                    wide = data["d"]
                else:
                    local = data["d"]
        eligible = (gt[mask] > .25) & (gt[mask] <= 120) & (wide > 0)
        truth = gt[mask][eligible].astype("d")
        before, after = abs(wide[eligible] / truth - 1), abs(local[eligible] / truth - 1)
        counts["upper_vs_raw_worse"] += int((after > before + 1e-6).sum())
        counts["upper_vs_raw_better"] += int((before > after + 1e-6).sum())
        counts["upper_valid"] += len(truth)
        d[mask] = local
        assert sha(d) == ref[t]["raw"]
        with np.load(checked(first / name, seed["frames"][t]["sha"])) as data:
            initial = data["kind"] == 1
            proposed = data["key"][initial]
            alt = data["range"][initial].astype("f")
        with np.load(checked(second / "sweep" / name, final["frames"][t]["sha"])) as data:
            use = data["kind"] == 1
            key = data["key"][use]
            value = data["range"][use].astype("f")
        assert np.all(d.flat[key] > 0)
        absent = ~np.isin(key, proposed, assume_unique=True)
        common, i, j = np.intersect1d(key, proposed, assume_unique=True, return_indices=True)
        assert len(common) + absent.sum() == len(key)
        opposite = (value[i] - d.flat[common]) * (alt[j] - d.flat[common]) < 0
        counts["patch_records"] += len(key)
        counts["patch_no_proposal"] += int(absent.sum())
        compare("patch", d.flat[key], value, gt.flat[key])
        compare("no_proposal", d.flat[key[absent]], value[absent], gt.flat[key[absent]])
        compare("opposite", d.flat[common[opposite]], value[i[opposite]], gt.flat[common[opposite]])
        d.flat[key] = value
        assert sha(d) == final["frames"][t]["patch"] == projected["frames"][t]["raw"]
        sidewalk = near & (tag == 2)
        truth = gt[sidewalk].astype("d")
        damaged = (abs(free[sidewalk] / truth - 1) < .1) & (abs(orig[sidewalk] / truth - 1) >= .1)
        counts["sidewalk_same_as_A"] += int((damaged & (d[sidewalk] == orig[sidewalk])).sum())
        counts["sidewalk_still_ge10"] += int((damaged & (abs(d[sidewalk] / truth - 1) >= .1)).sum())
        vr = votes["records"]["patch"][t]
        with np.load(checked(second / "votes" / ("patch_" + name), vr["sha"])) as data:
            chosen = data["policy"] > 0
        with np.load(checked(second / "patch" / name, projected["frames"][t]["sha"])) as data:
            traffic, target_z, target_tag = target_vehicle(route, t, pins, actor)
            with np.load(checked(b / "mixlocal" / name, pins["runs/input/mixlocal/" + name])) as prior:
                owners = prior["owner"].T.copy().view("i").reshape(480, 832)
                was = owners >= 0
                then = t - prior["age"].astype("i")
                z0 = prior["depth"].T.copy().view("f").reshape(480, 832)
            has = data["owner"].T.copy().view("i").reshape(480, 832) >= 0
            lost = traffic & was & ~has
            counts["traffic_lost"] += int(lost.sum())
            counts["traffic_filled"] += int((traffic & ~was & has).sum())
            counts["traffic_total"] += int(traffic.sum())
            correct = lost & (z0 > 0) & (abs(z0 - target_z) <= np.maximum(.2, .02 * target_z))
            for when in np.unique(then[correct]):
                sel = correct & (then == when)
                correct[sel] &= source_tags[when][owners[sel]] == target_tag[sel]
            counts["traffic_lost_old_pass"] += int(correct.sum())
            for number, amount in enumerate(np.bincount(data["status"][correct], minlength=10)):
                counts[f"traffic_pass_to_hole_status{number}"] += int(amount)
            for number, amount in enumerate(np.bincount(data["status"][lost], minlength=10)):
                counts[f"traffic_lost_status{number}"] += int(amount)
            pos = data["f"][chosen]
            age = data["age"].ravel()
            status = data["status"].ravel()
            old = age[pos]
            new = data["h"][chosen]
            assert len(pos) == vr["guard"] and np.all(status[pos] == 0)
            counts["guard_eligible"] += len(chosen)
            counts["guard_pass"] += len(pos)
            counts["guard_current_to_history"] += int((old == 0).sum())
            counts["guard_history_to_history"] += int((old > 0).sum())
            counts["guard_same_age"] += int((new == old).sum())
            counts["old_history_status0"] += int(((status == 0) & (age > 0)).sum())
            counts["old_history_total"] += int((age > 0).sum())
            counts["direction_only"] += int((status == 6).sum())
    assert counts["guard_pass"] == counts["guard_current_to_history"] + counts["guard_history_to_history"]
    assert counts["sidewalk_same_as_A"] <= counts["sidewalk_still_ge10"] <= counts["sidewalk_worse10"]
    return counts


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("File verification requires assertions.")
    straight = measure("straight", "space01")
    turn = measure("turn", "transfer01_turn")
    print(json.dumps({k: [straight[k], turn[k], straight[k] + turn[k]]
                      for k in sorted(set(straight) | set(turn))}, indent=2))
