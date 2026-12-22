"""One protocol change only. No threshold sweep, no feedback to the original runs."""
from concurrent.futures import ThreadPoolExecutor
from batch import exp,root,guard,here,routes,name,run,sha,subprocess,json,sys

base = root/"runs/phase4_5d"


def launch(r,a):
    if a=="timing":
        sh = (here/"run.sh").read_text().replace('timing)\n mount_ro','timing)\n script=symmetric\n mount_ro')
        assert "script=symmetric" in sh
        subprocess.run(["bash","-c",sh,"symmetry",name,r,a],check=True)
        assert (exp/r/a/"freeze.json").is_file()
    else:
        run(r,a)


def pair(a):
    with ThreadPoolExecutor(2) as pool:
        pending = [pool.submit(launch,r,a) for r in routes]
        for job in pending:
            job.result()
    print("PASS",a,flush=True)


def prepare():
    assert not exp.exists()
    used = guard(32_000_000_000,35_000_000_000)
    exp.mkdir()
    (exp/"logs").mkdir()
    parents = {}
    for r in routes:
        (exp/r).mkdir()
        for a in ("ground","project_ground"):
            source = base/r/a
            parents[r+"/"+a] = sha(source/"freeze.json")
            (exp/r/a).symlink_to(source,target_is_directory=True)
    info = dict(disk=used,peak_added_estimate=32_000_000_000,
        original=sha(base/"start.json"),parents=parents,limits=sha(root/"work/configs/resource_limits.json"),
        plan="Swap-symmetric challenges. Both pass the same evidence threshold. Where undetermined retain the inherited ground value (long on dual inputs), coded zero, not a vote. Run the entire downstream chain once. No contact propagation or tuning.",
        code={k:sha(here/k) for k in ("symmetry_batch.py","symmetric.py","evidence.py","upper.py","local.py",
             "history.py","score.py","project.py","run.sh","shared.py","batch.py")})
    with (exp/"start.json").open("x") as f:
        json.dump(info,f,indent=2)


if __name__ == "__main__":
    assert name=="phase4_5d_symmetric"
    if sys.argv[2:]==["init"]:
        prepare()
    pin = json.loads((exp/"start.json").read_text())
    assert pin["limits"]==sha(root/"work/configs/resource_limits.json")
    assert all(sha(here/k)==h for k,h in pin["code"].items())
    assert all(sha(exp/k/"freeze.json")==h for k,h in pin["parents"].items())
    if sys.argv[2:]==["init"]:
        pair("timing")
        with ThreadPoolExecutor(3) as pool:
            temporal = pool.submit(pair,"project_timing")
            pair("upper")
            sky = pool.submit(pair,"project_upper")
            pair("local")
            pair("project_local")
            pair("history")
            temporal.result()
            sky.result()
        pair("score")
    else:
        for a in sys.argv[2:]:
            assert a in ("timing","upper","local","project_timing","project_upper","project_local","history","score")
            guard(9_000_000_000,13_500_000_000)
            pair(a)
