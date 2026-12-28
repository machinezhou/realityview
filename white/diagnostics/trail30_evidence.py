"""Compact the selected receipts for Git. No image arrays, weights or device paths."""
import csv
import hashlib
import json
from pathlib import Path
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected(path):
    job = json.loads((path.parent/"execution.json").read_text())
    assert job["exit_code"]==0 and job["stop_reason"] is None
    with (path.parent/"resources.csv").open() as f:
        peak = max(int(row["gpu_used_mib"]) for row in csv.DictReader(f))
    return dict(sha256=digest(path),seconds=round(job["elapsed_s"],3),device_mib=peak)


def export(out):
    receipts = {}
    def receipt(name,filename):
        path = Path("runs")/("trail30"+name)/(filename+".json")
        receipts[str(path)] = selected(path)
        return json.loads(path.read_text())

    evidence = dict(receipts=receipts,clips={})
    for clip in ("","e27dev05b0a1","e27dev01b0a1"):
        base = receipt(clip or "a","audit")
        fixed = receipt("b"+clip,"audit")
        chosen = receipt("g"+clip,"audit")
        scores = receipt("judgeG"+clip,"scores")
        spec = chosen["spec"]
        assert all(base[k]==fixed[k]==chosen[k] for k in ("spec","weights","sources","config","seed"))
        assert scores["root"]==digest(Path("runs/trail30"+(clip or "a"))/"audit.json")
        assert scores["source"]==digest(Path("white/diagnostics/trail30_score.py"))
        assert scores["extra"]=={"runs/trail30g"+clip:digest(Path("runs/trail30g"+clip)/"audit.json")}
        for item in (base,fixed,chosen):
            assert len(item["frames"])==100
            assert all(digest(Path(p))==sha for p,sha in item["source"].items())
        areas = {"all","blue","right","blueBand","rightBand","leak2","rail","wall","shot","trail",
                 "blueReveal","rightReveal","blueBack","far","blueRoad","rightRoad","road","paint"}
        if not clip:
            evidence.update({k:chosen[k] for k in ("weights","config","seed","torch")})
        values = {}
        for field in ("score","timing","screen","probe"):
            values[field] = {k:[v[0],*[round(a,6) for a in v[1:]]] for k,v in scores["summary"][field].items()
                             if k in areas}
        evidence["clips"][spec["name"]] = dict(map=spec["map"],split=spec["split"],input_sha=spec["input_sha"],
            ns=[t[1] for t in spec["times"]],sources=chosen["sources"],keys=scores["keys"],probes=scores["probes"],
            rt4=scores["summary"]["rt4"],edges=scores["summary"]["edges"],**values)
    for suffix,name in (("split","split"),("cover2","coverage"),("causal","causal"),("appearance","appearance")):
        receipt(suffix,name)
    review = receipt("reviewG","review")
    assert review["variant"]=="contact" and review["audit"]==digest(Path("runs/trail30g/audit.json"))
    evidence["videos"] = {k:v["sha256"] for k,v in review["videos"].items()}
    evidence["source"] = {str(p):digest(p) for p in sorted(Path("white").glob("**/trail30*.py"))}
    for filename in ("background_visibility","history_visibility","static_recall","bearing_recall",
                     "temporal","generator","source_visibility","tests/test_trail30"):
        p = Path("white")/(filename+".py")
        evidence["source"][str(p)] = digest(p)
    with out.open("x") as f:
        json.dump(evidence,f,ensure_ascii=False,indent=1)
        f.write("\n")


if __name__=="__main__":
    export(Path(sys.argv[1]))
