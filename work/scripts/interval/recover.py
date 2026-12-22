"""Recover a missing projection from sealed distances, without rerunning the selector."""
import json,subprocess,time,sys,os,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
here=Path(__file__).resolve().parent
root=here.parents[2]
def read(p):
    return json.loads(p.read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def replay():
    # Same bwrap mounts and project() as the original launch. Original files
    # stay untouched. Create the missing deliverables only after byte checks.
    import numpy as np
    out=Path(sys.argv[1])
    rec=read(out/'input.json')
    assert all(sha(root/k)==h for k,h in rec['code'].items())
    assert not (out/'freeze.json').exists()
    src=here/'run.py'
    txt=src.read_text()
    original="save(out/'input.json',dict("
    assert txt.count(original)==1
    txt=txt.replace(original,"save(out/'replayed_input.json',dict(")
    g={'__file__':str(src),'__name__':'restore'}
    exec(compile(txt,str(src),'exec'),g)
    assert read(out/'replayed_input.json')==rec
    obj=read(out/'ranges.json')
    assert obj['input']==sha(out/'input.json') and len(obj['frames'])==g['N']
    for t,z in enumerate(obj['frames']):
        p=out/f'd{t:03d}.npz'
        assert z['t']==t and z['digest']==sha(p)
        with np.load(p) as d:
            delta=d['xor']
        native=(g['read']('a',t).view('u4')^delta).view('f')
        assert g['checksum'](native)==z['raw']
        np.save(g['BASE']/f'distance/{t:03d}.npy',native)
    print('PASS restored distances',out.name,sha(here/'recover.py'),flush=True)
    g['project']()

def restore(exp,route,arm):
    name=arm+'_'+route
    prefix=root/'runs'/exp
    log=prefix/'logs'/name
    d=prefix/route/arm
    assert (d/'ranges.json').is_file() and not (d/'freeze.json').exists()
    assert not list(d.glob('[0-9]*.npz'))
    assert not (prefix/'logs'/('project_'+name)).exists()
    old=read(log/'execution.json')
    assert 'exit_code' not in old
    assert sha(d/'ranges.json')==read(prefix/route/'ranges/inputs.json')[str(d.relative_to(root)/'ranges.json')]
    assert int(subprocess.check_output(['du','-sB1',str(root)]).split()[0])+3200000000<cfg['project_disk_bytes']
    already=int(time.time()-old['started_unix'])+2
    left=cfg['model_experiment_seconds']-already
    assert 0<left<old['timeout_s']
    cmd=(here/'run.sh').read_text()
    cmd=cmd.replace('mkdir "$out" "$out/tmp"','mkdir "$out/restore_tmp"').replace('HOME=$out/tmp TMPDIR=$out/tmp','HOME=$out/restore_tmp TMPDIR=$out/restore_tmp')
    cmd=cmd.replace('logs/${arm}_$route','logs/project_${arm}_$route').replace('work/scripts/interval/run.py "$out"','work/scripts/interval/recover.py "$out"')
    cmd=cmd.replace('--name "$log" -- bwrap','--name "$log" --seconds '+str(left)+' -- bwrap')
    assert 'recover.py' in cmd and '--seconds' in cmd and 'project_' in cmd
    subprocess.run(['bash','-c',cmd,str(here/'run.sh'),arm,route,exp],env=dict(os.environ,INTERVAL_RESTORE='1'),check=True,cwd=root)
def resume(route):
    with ThreadPoolExecutor(2) as pool:
        for j in [pool.submit(restore,exp,route,a) for a in ('angle','witness')]:
            j.result()
    subprocess.run(['bash',str(here/'evaluate.sh'),exp,route,'follow'],check=True,cwd=root)
if os.environ.get('INTERVAL_RESTORE'):
    replay()
else:
    exp=sys.argv[1]
    assert exp=='phase4_5a'
    cfg=read(root/'work/configs/resource_limits.json')
    with ThreadPoolExecutor(2) as p:
        list(p.map(resume,['straight','turn']))
