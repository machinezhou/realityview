"""Publish an alternative comparison using the existing score and projections.
The original ranking remains intact. No depth or selection experiment is run."""
from pathlib import Path
import sys, json, csv, hashlib,subprocess,os,re
here=Path(__file__).resolve().parent
root=here.parents[2]
assert re.fullmatch('phase4_5c[a-z0-9_]*',sys.argv[1])
run=root/'runs'/sys.argv[1]
dest=run.with_name(run.name+'_local')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,s):
    with p.open('x') as f:json.dump(s,f,indent=2)
def relative_link(orig,target):
    target.symlink_to(os.path.relpath(orig,target.parent),target_is_directory=orig.is_dir())
routes=['straight','turn']
if '--check' in sys.argv:
    receipt=read(dest/'receipt.json')
    for f,h in receipt.items():assert sha(root/f)==h,f
    for r in routes:
        path=dest/r/'review'
        review=read(path/'freeze.json')
        assert review['arm']==read(dest/'selection.json')['pick']
        for file,h in review['files'].items():assert sha(path/file)==h
    print('PASS local review',dest)
    raise SystemExit
assert int(subprocess.check_output(['du','-sB1',str(root)]).split()[0])+415000000<read(root/'work/configs/resource_limits.json')['project_disk_bytes']
selection=read(run/'selection.json')
assert selection['pick']=='layers_guard' and not selection['rejected']['patch_guard']
# Compare source-depth and motion regressions for identical history policies.
counts={}
for r in routes:
    with (run/r/'score/source.csv').open() as f:
        rows={(p['arm'],p['group']):p for p in csv.DictReader(f)}
    for arm in ('base','patch','layers'):
        counts[r,arm]=int(rows[arm,'moving']['over20'])
        if arm=='patch':
            assert float(rows[arm,'common']['abs_sum'])<float(rows['base','common']['abs_sum'])
            assert int(rows[arm,'all']['over20'])<int(rows['base','all']['over20'])
assert all(counts[r,'patch']<counts[r,'layers'] for r in routes)
dest.mkdir()
relative_link(run/'plan.json',dest/'plan.json')
for r in routes:
    (dest/r).mkdir()
    for step in ('sweep','base','patch','layers','votes','score'):relative_link(run/r/step,dest/r/step)
save(dest/'selection.json',dict(selection,pick='patch_guard',surface='patch',ranking=sha(run/'selection.json'),
   reason='Existing candidate with less motion damage and a fixed-set improvement on each route. Post-hoc risk review.'))
subprocess.run([sys.executable,'-B',str(here/'validated.py'),dest.name,'review'],check=True)
subprocess.run([sys.executable,'-IB',str(here/'page.py'),dest.name],check=True)
paths=[Path(__file__),dest/'selection.json',dest/'index.html',run/'selection.json']
for r in routes:
    log=dest/'logs'/('review_'+r)
    assert read(log/'execution.json')['exit_code']==0
    paths.extend([dest/r/'review/freeze.json',dest/r/'review/inputs.json',log/'execution.json',log/'resources.csv',log/'stdout.log'])
save(dest/'receipt.json',{str(p.relative_to(root)):sha(p) for p in paths})
