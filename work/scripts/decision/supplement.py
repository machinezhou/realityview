"""One predeclared height-evidence control, preserving all four original branches."""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from batch import exp, routes, name, here, guard, sha

def launch(r,a):
    sh = (here/"run.sh").read_text()
    sh = sh.replace("ground|timing|upper|local","ground|timing|upper|local|contact")
    sh = sh.replace("|history|score","|history|contact_history|score|contact_score")
    sh = sh.replace("case \"$arm\" in", """case "$arm" in
contact)
 mount_ro "$run/local" runs/input/local;;""")
    sh = sh.replace("history)\n", "contact_history)\n script=history\n")
    sh = sh.replace('mount_ro "$run/project_local" runs/input/projection\n mount_ro "$run/local" runs/input/local',
                    'mount_ro "$run/project_contact" runs/input/projection\n mount_ro "$run/contact" runs/input/local')
    sh = sh.replace("score)\n","contact_score)\n script=contact_score\n")
    sh = sh.replace("project_local history;","project_local history contact project_contact contact_history;")
    assert "contact_history)" in sh and "project_contact" in sh
    subprocess.run(["bash","-c",sh,"contact",name,r,a],check=True)
    assert (exp/r/a/"freeze.json").is_file()

if __name__ == "__main__":
    pins = {k:sha(here/k) for k in ("supplement.py","run.sh","contact.py","evidence.py")}
    for arm in sys.argv[2:]:
        if arm == "init":
            with (exp/"control.json").open("x") as f:
                json.dump(dict(code=pins,disk=guard(14_000_000_000,13_500_000_000),
                    hypothesis="Only a swept footprint or distinct RGB plane-transfer evidence may extend the datum to uncertain near-ground returns. Preserve steps and negative evidence. Test against local with and without history. No further tuning."),f)
            continue
        assert json.loads((exp/"control.json").read_text())["code"]==pins
        assert arm in ("contact","project_contact","contact_history","contact_score")
        guard(9_000_000_000 if arm=="project_contact" else 4_500_000_000,13_500_000_000)
        with ThreadPoolExecutor(2) as pool:
            pending=[pool.submit(launch,r,arm) for r in routes]
            for p in pending:
                p.result()
        print("PASS",arm,flush=True)
