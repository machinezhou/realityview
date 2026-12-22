"""Isolate images from labels for one distance-origin sensitivity test."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from batch import exp, routes, name, here, guard, sha, json


def pair(r):
    sh = (here/"run.sh").read_text()
    sh = sh.replace("|history|score","|history|score|witness")
    sh = sh.replace('timing)\n mount_ro', '''witness)
 mount_ro "$run/timing" runs/input/timing
 mount_ro "runs/phase4_4a/$route/longflat/data/study/roadview/frozen.json" runs/input/longflat/road.json
 mount_ro "runs/phase4_4a/$route/longflat/data/distance" runs/input/longflat/distance
 mount_ro''')
    assert 'witness)' in sh
    subprocess.run(["bash","-c",sh,"witness",name,r,"witness"],check=True)


if __name__=="__main__":
    assert name=="phase4_5d_symmetric"
    used = guard(900_000_000,12_000_000_000)
    with (exp/"witness.json").open("x") as f:
        json.dump(dict(disk=used,code={k:sha(here/k) for k in ("witness.py","witness_batch.py","symmetric.py","evidence.py")},
            question="How often does the same set of held-out views change its temporal vote under different pre-flattened distance estimates? No change to any candidate."),f)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(pair,routes))
