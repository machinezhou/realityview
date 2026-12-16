"""Pre-model scene acceptance. Freeze labels separately from RGB."""
from pathlib import Path
import json,hashlib
from collections import Counter
import numpy as np
from PIL import Image
def read(p):return json.loads(Path(p).read_text())
root=Path('data/carla/g3_scale')
out=Path('reports/g3_scale')
m=read(root/'manifest.json')
base=read('data/carla/g3_smoke_v1/manifest.json')
for k in ['rig','input_names','target_name','fov','follow_fov','sample_fps','height','width']:
    assert m[k]==base[k]
config=read('work/configs/g3_scale.json')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
routes={}
for name,split,town,idx,seed in m['scene_specs']:
    assert name not in routes and config['maps'][town][0]==split
    folder=root/name
    qc=read(folder/'qc.json')
    assert not qc['failures'] and qc['spawn']==idx and qc['seed']==seed
    rows=[r for r in m['frames'] if r['scene']==name]
    assert [r['index'] for r in rows]==list(range(64))
    assert np.allclose(np.diff([r['timestamp'] for r in rows]),.1,atol=.0001)
    for i,r in enumerate(rows):
        assert r['split']==split and set(r['camera_frame_ids'].values())=={r['world_frame']}
        for v in m['input_names']+['follow']:
            p=root/r['files'][v]
            assert p==folder/v/f'{i:04d}.png' and digest(p)==r['sha256'][v]
            with Image.open(p) as im:assert im.size==(384,256) and im.mode=='RGB'
    tags=['turn' if qc['yaw']>=30 else 'straight' if qc['yaw']<10 else 'bend']
    if qc['junction']:tags.append('junction')
    if qc['side']>=3:tags.append('side')
    events=len({x[0] for x in qc['events']})
    if events>=3:tags.append('extra')
    routes[name]={k:v for k,v in qc.items() if k not in ['poses','traffic','events']}
    routes[name].update(tags=tags,event_frames=events,traffic_frames=len(set(i for i,v in qc['traffic'])),
                        labels_sha=digest(folder/'instances.npz'),qc_sha=digest(folder/'qc.json'))
coverage={}
for split,n in [('train',180),('val',20),('test',20)]:
    items=[r for r in routes.values() if r['split']==split]
    assert len(items)==n and len(set((r['town'],r['spawn']) for r in items))==n
    coverage[split]=dict(Counter(t for r in items for t in r['tags']))
excluded={p.parent.name:read(p)['failures'] for p in root.glob('*/qc.json') if p.parent.name not in routes}
frozen=dict(routes=routes,excluded=excluded,coverage=coverage,manifest=digest(root/'manifest.json'))
(out/'freeze.json').write_text(json.dumps(frozen,indent=2)+'\n')
print(coverage,flush=True)
for split,counts in coverage.items():
    assert all(counts.get(tag,0)>=2 for tag in ['turn','straight','junction','extra']),split
