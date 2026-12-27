"""Package one lossless development-frame gallery. Keep all probe coefficients local."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import shutil

import numpy as np
from PIL import Image


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def package(base, check, dest):
    def read(file):
        return json.loads(file.read_text())
    a,b = [read(root/"report.json") for root in (base,check)]
    plan = read(base/"plan.json")
    assert digest(base/"plan.json")==a["config"]
    assert b["base"]==digest(base/"report.json")
    assert all(digest(Path(p))==sha for p,sha in plan["scripts"].items())
    assert b["script"]==digest(Path("white/diagnostics/readout_neighbours.py"))
    assets = Path("docs/design/architecture/tensors")
    trace = json.loads((assets/"sample.js").read_text().split("=",1)[1].strip().rstrip(";"))["trace"]
    assert a["checkpoint"]==b["checkpoint"]==trace["checkpoint"]==plan["checkpoint"]
    assert plan["heldOut"][0]["name"]==trace["clip"]=="side4p059"
    assert plan["heldOut"][0]["times"][56]==trace["time"]
    dest.mkdir(parents=True)
    same = dict(A1="fish3",A2="fish3",H1="result",H2="result",reference="reference",B3="B2")
    result = {}
    for folder,report,suffix in [(base,a,""),(check,b,"n")]:
        assert read(folder/"execution.json")["exit_code"]==0
        assert digest(folder/"coefficients.npz")==report["coefficients"]
        for name,sha in report["images"].items():
            assert digest(folder/name)==sha
            if not name.startswith("side4p059/") or not name.endswith("_56.webp"):
                continue
            key = Path(name).stem.split("_")[0]
            if key in same:
                compare = assets/(same[key]+".webp") if key!="B3" else base/"side4p059/B2_56.webp"
                assert np.array_equal(np.asarray(Image.open(folder/name)), np.asarray(Image.open(compare)))
            else:
                target = dest/(key+suffix+".webp")
                shutil.copyfile(folder/name,target)
                result[target.name] = digest(target)
    meta = dict(checkpoint=trace["checkpoint"],config=plan["base"],seed=plan["seed"],updates=plan["updates"],
                source={Path(k).name:v for k,v in plan["scripts"].items()},supportScript=b["script"],
                reports=[digest(path/"report.json") for path in (base,check)],
                calibration=[c["name"] for c in plan["train"]],split={c["name"]:c["split"] for c in plan["heldOut"]},
                siteCounts=a["n"],ridge=plan["ridge"],stride=plan["stride"],time=trace["time"],
                mae={"single":a["mae"],"neighbours":b["mae"]},images=result)
    (dest/"evidence.json").write_text(json.dumps(meta,ensure_ascii=False,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for arg in ["base","check","dest"]:
        ap.add_argument(arg,type=Path)
    args=ap.parse_args()
    package(args.base,args.check,args.dest)
