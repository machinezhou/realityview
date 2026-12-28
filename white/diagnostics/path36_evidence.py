"""Reconcile the sealed experiments and export only lightweight diagnostic data."""
import csv
from pathlib import Path
import sys

import numpy as np

from collect24 import digest, read, write


def collect():
    files = {"path36"+name: "audit.json" for name in ("a", "parking", "time2", "split", "depth", "seen")}
    files.update(path36score="scores.json", path36check="scores.json", path36rays="rays.json",
                 path36raysP="rays.json", path36cover="coverage.json", path36align="result.json",
                 path36after="result.json", path36dissect="split.json", path36review2="review.json",
                 path36matched="seen.json")
    receipts, data = {}, {}
    for folder, name in files.items():
        root = Path("runs")/folder
        path = root/name
        entry = data[folder] = read(path)
        exe = read(root/"execution.json")
        assert exe["exit_code"] == 0
        with (root/"resources.csv").open() as f:
            peak = max(int(r["gpu_used_mib"]) for r in csv.DictReader(f))
        receipts[str(path)] = dict(sha256=digest(path), seconds=round(exe["elapsed_s"], 3),
                                   device_mib=peak, command=exe["command"])
        if isinstance(entry["source"], dict):
            assert all(digest(Path(p)) == sha for p, sha in entry["source"].items())
        else:
            job = exe["command"]
            module = job[job.index("-Bu")+1]
            source = Path("white/"+job[3].replace(".", "/")+".py") if module == "-m" else Path(module)
            assert digest(source) == entry["source"]
        for p, sha in entry.get("audits", {}).items():
            assert digest(Path(p)/"audit.json") == sha
    return receipts, data


def range_scores(spec, rows, rays):
    dst = Path(spec["dst"])
    assert digest(dst/"audit.json") == spec["audit"]
    assert digest(dst/"coverage.npz") == read(dst/"audit.json")["coverage"]
    with np.load(dst/"coverage.npz") as data:
        obs = data["observations"]
    lead = obs[obs[:, 1] == 2]
    assert np.array_equal(lead[:, 0], np.arange(100))
    d = np.hypot(lead[:, 2], lead[:, 3])
    groups = []
    for mask in (d >= 20, (d >= 8) & (d < 20), d < 8):
        idx = np.where(mask)[0]
        rr = [rays[t]["4_2"] for t in idx]
        groups.append(dict(frames=idx.tolist(), cells=sum(r["n"] for r in rr), both=sum(r["both"] for r in rr),
                      pairs=np.sum([r["edge"][1] for r in rr], 0).tolist(),
                      edges=np.sum([rows[t]["edge"]["common2"] for t in idx], 0).tolist()))
    return groups


def export(out):
    receipts, data = collect()
    old = read(Path("reports/white/corr32.json"))
    assert all(digest(Path(p)) == v["sha256"] for p, v in old["receipts"].items())
    dev = [v for v in old["clips"].values() if v["split"] == "dev"]
    assert len(dev) == 10 and old["versions"][-2:] == ["verified", "boundary"]
    regress = {f: {k: sum(v[f][k]["means"][-1] > v[f][k]["means"][-2] for v in dev)
                   for k in ("others", "near")} for f in ("score", "time")}
    j = data["path36a"]
    for replay, rays in (("a", "rays"), ("parking", "raysP")):
        assert data["path36"+rays]["audit"] == receipts[f"runs/path36{replay}/audit.json"]["sha256"]
    assert data["path36matched"]["audit"] == receipts["runs/path36seen/audit.json"]["sha256"]
    assert data["path36cover"] == read(Path("runs/trail30cover2/coverage.json"))
    assert data["path36dissect"]["summary"]["pulse"][1]["near"][1] == data["path36after"]["summary"]["pulse"][1]["near"][2]
    evidence = dict(source=digest(Path(__file__)), receipts=receipts, weights=j["weights"],
                    seed=j["seed"], config=j["config"], prior=digest(Path("reports/white/corr32.json")),
                    regressions=regress, coverage=data["path36cover"]["summary"])
    for name in ("path36score", "path36check", "path36rays", "path36raysP", "path36align",
                 "path36after", "path36dissect"):
        record = data[name]
        evidence[name] = {k: record[k] for k in ("names", "summary", "pulse", "score") if k in record}
    evidence["distance"] = range_scores(j["spec"], data["path36score"]["rows"], data["path36rays"]["rows"])
    evidence["screenshot"] = {k: data[k]["rows"][85]["tint"]["shot"] for k in ("path36score", "path36after")}
    evidence["reset_wins"] = {f: sum(r[f]["near"][2] < r[f]["near"][1]
                                     for r in data["path36after"]["rows"] if "near" in r[f])
                              for f in ("score", "time")}
    evidence["tests"] = {}
    for name in ("path36tests", "path36gl"):
        folder = Path("runs")/name
        exe = read(folder/"execution.json")
        assert exe["exit_code"] == 0
        evidence["tests"][name] = dict(command=exe["command"], log=digest(folder/"stdout.log"))
    evidence["tests"]["source"] = digest(Path("white/tests/test_path36.py"))
    evidence["seen"] = [{k: v for k, v in r.items() if k != "rows"} for r in data["path36matched"]["results"]]
    for name in ("path36a", "path36parking"):
        a = data[name]
        spec = a["spec"]
        evidence[name] = dict(clip=spec["name"], start=spec["times"][0], end=spec["times"][-1],
                              inputs=spec["input_sha"], labels=spec["labels"], sources=a["sources"])
    for name in ("path36time", "path36review"):
        root = Path("runs")/name
        assert read(root/"execution.json")["exit_code"] != 0
        evidence[name] = dict(status="FAIL", log=digest(root/"stdout.log"))
    for name, info in data["path36review2"]["videos"].items():
        assert info["sha256"] == digest(Path("runs/path36review2")/(name+".mp4"))
    evidence["videos"] = {name: v["sha256"] for name, v in data["path36review2"]["videos"].items()}
    follow = data["path36dissect"]["rows"]
    def aggregate(key):
        rows = np.array([r["pulse"][key] for r in follow if r["t"] % 10])
        return dict(closer_own=int((rows[:, 4] < rows[:, 5]).sum()),
                    closer_other=int((rows[:, 4] > rows[:, 5]).sum()),
                    means=(rows[:, 1:].sum(0)/rows[:, 0].sum()).tolist())
    evidence["delayed"] = {k: aggregate(k) for k in ("near", "band2", "band3", "wall", "rail", "shot", "trail")}
    write(out/"path36.json", evidence)
    print(len(receipts), "results checked", regress)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
