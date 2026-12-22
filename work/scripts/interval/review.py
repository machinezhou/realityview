"""Package a small local review page using existing lossless frames only."""
import csv,hashlib,json,sys,re,subprocess
from pathlib import Path
import cv2 as cv
import numpy as np
here=Path(__file__).resolve().parent
root=here.parents[2]
exp=sys.argv[1]
assert re.fullmatch('phase4_5[a-zA-Z0-9_]+',exp)
base=root/'runs'/exp
read=lambda p:json.loads(p.read_text())
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def pin(p,h):
    assert digest(p)==h,p
    return p
limit=read(root/'work/configs/resource_limits.json')['project_disk_bytes']
assert int(subprocess.check_output(['du','-sB1',str(root)]).split()[0])+30000000<limit
report=root/'reports/phase4/interval'
manifest=read(report/'receipt.json')
def rows(name):
    with pin(report/name,manifest['files'][name]).open() as f:
        return list(csv.DictReader(f))
scores=rows('overview.csv')
win=max((r for r in scores if r['route']=='all'),key=lambda r:int(r['strict_net']))['arm']
out=base/'review'
out.mkdir()
images={}
primary='follow2' if (base/'turn/follow2').is_dir() else 'follow'
for route,frames in [('straight',[40,41,42,64,65,66]),('turn',[31,32,33,47,48,49,79,80,81])]:
    tr={}
    for sub in [primary,'morefollow']:
        f=base/route/sub/'trace.json'
        tr[sub]=read(pin(f,manifest['evaluation'][sub+'_'+route]))
    inputs=read(pin(base/route/primary/'inputs.json',tr[primary]['manifest']))
    for t in frames:
        turn=route=='turn'
        src=root/'runs'/(f'transfer01/raw/rgb/{t+100:03d}.npz' if turn else f'space01/truth_8m/{t:03d}.npz')
        with np.load(pin(src,inputs[str(src.relative_to(root))])) as a:
            im=a['mid' if turn else 'rgb']
        ref=out/f'{route}_{t}.png'
        assert cv.imwrite(str(ref),im) and np.array_equal(cv.imread(str(ref)),im)
        images[ref.name]=digest(ref)
        for a in scores:
            if a['route']!='all':
                continue
            arm=a['arm']
            sub='morefollow' if arm in ('fill','prefer') else primary
            p=base/route/sub/f'{arm}_{t:03d}.png'
            pin(p,tr[sub]['outputs'][p.name])
            assert cv.imread(str(p)).shape==im.shape
snapshot=[r for r in rows('frames.csv') if (base/r['route']/primary/('A_verify_%03d.png'%int(r['t']))).exists() and r['group']=='environment']
html=(here/'review.html').read_text().replace("'follow'",repr(primary)).replace('DATA_HERE',json.dumps(dict(win=win,scores=scores,frames=snapshot)))
with (base/'index.html').open('x') as f:
    f.write(html)
with (out/'receipt.json').open('x') as f:
    json.dump(dict(index=digest(base/'index.html'),references=images,tables=digest(report/'receipt.json')),f,indent=2)
print('PASS review',len(images),win)
