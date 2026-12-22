"""Run each stage once. Both development routes use exactly the same code."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent
root = here.parents[2]
name = sys.argv[1]
assert re.fullmatch(r"phase4_5d[a-z0-9_]*", name) and root == Path.cwd()
exp = root / "runs" / name
cfg = root / "work/configs/resource_limits.json"
limits = json.loads(cfg.read_text())
routes = ("straight","turn")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def guard(estimate, memory):
    used = int(subprocess.check_output(["du","-sB1",str(root)]).split()[0])
    ram = int(next(s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:")).split()[1])*1024
    if used + estimate >= limits["project_disk_bytes"] or shutil.disk_usage(root).free <= estimate or ram <= memory:
        raise RuntimeError((used, estimate, ram, memory))
    return used


def run(route, arm):
    if (exp/route/arm).exists():
        raise FileExistsError(exp/route/arm)
    subprocess.run(["bash",str(here/"run.sh"),name,route,arm],check=True)
    assert (exp/route/arm/"freeze.json").is_file()


if __name__ == "__main__":
    pins = {k:sha(here/k) for k in ("plan.json","run.sh","batch.py","shared.py")}
    pins["limits"] = sha(cfg)
    for group in sys.argv[2:]:
        if group == "init":
            estimate = 49_000_000_000
            used = guard(estimate, 27_000_000_000)
            exp.mkdir()
            (exp / "logs").mkdir()
            with (exp / "start.json").open("x") as f:
                json.dump(dict(pins=pins, disk=used, peak_added_estimate=estimate,
                     commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                     working_tree=subprocess.check_output(["git","status","-sb"],text=True)),f,indent=2)
            continue
        assert pins == json.loads((exp/"start.json").read_text())["pins"]
        arms = group.split("+")
        assert 1 <= len(arms) <= 2
        guard(sum(9_000_000_000 if a.startswith("project_") else 4_500_000_000 for a in arms),
              13_500_000_000*len(arms))
        with ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(run,r,a) for a in arms for r in routes]
            for job in jobs:
                job.result()
        print("PASS",group,flush=True)
