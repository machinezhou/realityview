"""Advance after bounded projection jobs; never restart an incomplete job."""
from batch import exp, routes, here, name, limits, subprocess, sys, json
import time


def wait_for(arms):
    deadline = time.monotonic()+limits["model_experiment_seconds"]
    while time.monotonic() < deadline:
        complete = True
        for a in arms:
            for r in routes:
                p = exp/"logs"/(a+"_"+r)/"execution.json"
                try:
                    stamp = json.loads(p.read_text())
                except json.JSONDecodeError:
                    complete = False
                    continue
                if "exit_code" not in stamp:
                    complete = False
                elif stamp["exit_code"] or not (exp/r/a/"freeze.json").exists():
                    raise RuntimeError(str(p))
        if complete:
            return
        time.sleep(10)
    raise TimeoutError("Projection has not sealed.")


if __name__ == "__main__":
    wait_for(["project_local"])
    subprocess.run([sys.executable,"-IB",str(here/"batch.py"),name,"history"],check=True)
    wait_for(["project_ground","project_timing","project_upper","history"])
    subprocess.run([sys.executable,"-IB",str(here/"batch.py"),name,"score"],check=True)
