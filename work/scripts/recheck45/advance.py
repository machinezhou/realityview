"""Advance only sealed steps. Retain failed and partial jobs and stop at a failure."""
import json,hashlib,sys,subprocess,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).parent
base=ROOT/"runs/phase4_5f"
limits=json.loads((ROOT/"work/configs/resource_limits.json").read_text())
def sha(p):
    with p.open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()
checks=json.loads((base/"straight/checks_precision/checks.json").read_text())
def step(route,arm):
    path=base/route/arm
    if not path.exists():
        subprocess.run(["bash",str(HERE/"run.sh"),route,arm],cwd=ROOT,check=True)
    rec=json.loads((base/"logs"/(arm+"_"+route)/"execution.json").read_text())
    assert rec["exit_code"]==0 and rec["stop_reason"] is None
    if arm=="score":
        return
    spec=json.loads((path/"freeze.json").read_text())
    assert len(spec["frames"])==101 and spec["lookahead"]==0 and spec["arm"]==arm
    if arm=="measure":
        assert checks["binary"]==spec["binary"]
        assert spec["code"]["work/scripts/recheck45/select_range.py"]==checks["code"]["select_range.py"]
        assert spec["code"]["work/scripts/recheck45/run.sh"]==sha(HERE/"run.sh")
        for p,h in checks["code"].items():
            assert sha(HERE/p)==h
        rows=spec["frames"]
        flags=[sum(r["flags"][k] for r in rows) for k in range(6)]
        assert sum(flags)==sum(r["tested"] for r in rows)
        print(route,"shadow",flags,flush=True)
    if arm=="range":
        assert sum(r["edited"] for r in spec["frames"])>0
def run(route):
    if sys.argv[1]=="distance":
        for arm in ("measure","range","project_range"):
            step(route,arm)
    elif sys.argv[1]=="sources":
        for arm in ("fresh","history","both"):
            step(route,arm)
    elif sys.argv[1]=="score":
        step(route,"score")
    else:
        raise ValueError(sys.argv)
if __name__=="__main__":
    used=int(subprocess.check_output(["du","-sB1",str(ROOT)]).split()[0])
    need={"distance":24,"sources":8,"score":5}[sys.argv[1]]*10**9
    assert used+need<limits["project_disk_bytes"] and shutil.disk_usage(ROOT).free>need
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run,("straight","turn")))
