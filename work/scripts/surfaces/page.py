"""Assemble a local review page from the same lossless frames as the scored records."""
from pathlib import Path
import json,sys,csv,hashlib,re
here=Path(__file__).resolve().parent
root=here.parents[2]
name=sys.argv[1]
assert re.fullmatch('phase4_5c[a-z0-9_]*',name)
exp=root/'runs'/name
info=json.loads((exp/'selection.json').read_text())
data={}
samples=[['turn',80,'右转 80　桥、草坡和水面'],['straight',65,'直行 65　红车和树冠']]
for site,cn in [('turn','右转'),('straight','直行')]:
    p=exp/site
    by_t=[]
    with (p/'score/frames.csv').open() as f:
        for row in csv.DictReader(f):
            if row['group']=='environment' and row['arm']==info['pick']:
                by_t.append({k:int(row[k]) for k in ('t','n','gain','loss','strict_gain','strict_loss','gainS','lossS','coverage_plus','coverage_minus','rgb_change')})
    assert [v['t'] for v in by_t]==list(range(101))
    data[site]=by_t
    for fn,what in [(max,'最大净增'),(min,'最小净增')]:
        z=fn(by_t,key=lambda x:x['gain']-x['loss'])
        n=z['t']
        if z['gain']<z['loss']:what='最大净损'
        samples.append([site,n,f'{cn} {n}　{what}'])
    proof=json.loads((p/'review/freeze.json').read_text())
    assert proof['arm']==info['pick']
    for file,h in proof['files'].items():
        assert hashlib.sha256((p/'review'/file).read_bytes()).hexdigest()==h
src=(here/'viewer.html').read_text()
css=(here.parent/'visual_review/index.html').read_text().split('<style>')[1].split('</style>')[0]
page=src.replace('STYLE_HERE',css).replace('FRAME_DATA',json.dumps(data,separators=(',',':'))).replace('SHORTCUTS',json.dumps(samples,ensure_ascii=False))
page=page.replace('CHOICE',json.dumps([info['surface'],info['pick']]))
dest=exp/'index.html'
if dest.exists():assert dest.read_text()==page
else:
    with dest.open('x') as f:f.write(page)
print('PASS',dest)
