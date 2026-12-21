"""Post-run byte comparison with the approved interval and canopy results. No scoring."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "runs"
EVIDENCE = ROOT / "reports/phase4"
N = 101


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, expected):
    assert sha(path) == expected, path
    return path


def check_route(route, name, sources_only):
    current = RUN / f"follow8_{name}_{route}"
    early = RUN / "phase4_5a" / route / "prefer"
    approved = RUN / "phase4_5b" / route / "mixlocal"
    interval = read(EVIDENCE / "interval/receipt.json")
    canopy = read(EVIDENCE / "canopy/receipt.json")
    assert canopy["pick"] == "mixlocal"
    for category, receipt in (("interval", interval), ("canopy", canopy)):
        checked(EVIDENCE / category / "overview.csv", receipt["files"]["overview.csv"])
    assert canopy["interval"] == sha(EVIDENCE / "interval/receipt.json")
    prior = interval["predictions"]["prefer_" + route]
    start = read(checked(early / "freeze.json", prior["freeze"]))
    selected = read(checked(early / "ranges.json", start["ranges"]))["frames"]
    frozen = read(checked(approved / "freeze.json", canopy["proof"]["mixlocal_" + route]))
    expected = read(checked(approved / "ranges.json", frozen["ranges"]))
    old = read(checked(approved / "input.json", expected["input"]))
    assert old["arm"] == "mixlocal" and old["winner"] == "prefer" and old["prior"] == start["ranges"]
    source = read(current / "source.json")
    for file, h in source["code"].items():
        checked(HERE / file, h)
    assert source["space"] == old["space"] and source["policy"] == "mixlocal"
    for file, h in source["space"].items():
        checked(HERE.parent / "space" / file, h)
    native = current / "study/native5"
    spec = read(checked(native / "frozen.json", source["native"]))
    assert spec["pose"] == prior["inputs"]["a"][2] == sha(native / "pose.npy")
    assert spec["streams"] == prior["inputs"]["camera"] == old["camera"]
    assert spec["sources"]["joint"] == prior["inputs"]["main"]
    assert spec["sources"]["long"] == prior["inputs"]["long"]
    assert spec["lookahead"] == source["lookahead"] == 0
    assert len(selected) == len(expected["frames"]) == len(source["frames"]) == N
    for t, row in enumerate(source["frames"]):
        path = checked(current / "distance" / f"{t:03d}.npy", row["file"])
        assert row["t"] == t and row["prefer"] == selected[t]["raw"], (route, t, "interval")
        assert row["mixlocal"] == expected["frames"][t]["raw"], (route, t, "upper")
        assert hashlib.sha256(np.load(path, mmap_mode="r")).hexdigest() == row["mixlocal"]
    summary = dict(route=route, source=sha(current / "source.json"), interval_frames=N, upper_frames=N)
    for job in (["depth"] if sources_only else ["depth", "render"]):
        log = current / "logs" / job
        execution = read(log / "execution.json")
        assert execution["exit_code"] == 0 and not execution["stop_reason"]
        summary[job + "_execution"] = sha(log / "execution.json")
        summary[job + "_resources"] = sha(log / "resources.csv")
        summary[job + "_seconds"] = round(execution["elapsed_s"], 2)
    if not sources_only:
        result = read(current / "result.json")
        assert result["source"] == summary["source"] and result["lookahead"] == 0
        checked(HERE / "render.py", result["render"])
        checked(HERE.parent / "controls/replay.py", result["replay"])
        checked(current / "follow_8m.mp4", result["video"])
        assert len(result["frames"]) == len(frozen["frames"]) == N
        for t in range(N):
            filename = f"{t:03d}.npz"
            ref = checked(approved / filename, frozen["frames"][t])
            out = checked(current / "frames" / filename, result["frames"][t])
            with np.load(ref) as a, np.load(out) as b:
                assert set(a.files) == set(b.files) == {"color", "owner", "age", "depth", "status"}
                for field in a.files:
                    x, y = a[field], b[field]
                    assert x.dtype == y.dtype and np.array_equal(x, y), (route, t, field)
        summary.update(follow_frames=N, result=sha(current / "result.json"), video=result["video"])
    return summary


def main():
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--sources-only", action="store_true")
    args = parser.parse_args()
    assert args.name.isascii() and args.name.replace("_", "").isalnum()
    routes = [check_route(r, args.name, args.sources_only) for r in ("straight", "turn")]
    with (EVIDENCE / "canopy/overview.csv").open() as f:
        totals = {q["arm"]: q for q in csv.DictReader(f) if q["route"] == "all"}
    counts = {}
    for arm in ("A_verify", "prefer", "mixlocal"):
        row = totals[arm]
        counts[arm] = {k: int(row[k]) for k in ("n", "correct", "strict", "holes")}
        assert counts[arm]["n"] == 68_814_380
    print(json.dumps(dict(status="PASS", scope="source" if args.sources_only else "source_and_follow",
                          references=counts, routes=routes), indent=2))


if __name__ == "__main__":
    main()
