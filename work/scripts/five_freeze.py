"""Audit capture and recompute route overlap against old and new accepted routes."""
from collections import Counter,defaultdict
from pathlib import Path
import json
from PIL import Image
import numpy as np
from continuity_metrics import read,sha

out=Path('reports/g3_five')
root=Path('data/carla/g3_five')
base=Path('data/carla/g3_scale')
old=read('reports/g3_scale/freeze.json')
assert sha(base/'manifest.json')==old['manifest']
history=defaultdict(list)
used=set()
inv=read(out/'expanded.json')['towns']
inv.update(read(out/'supplement.json')['towns'])
for d in ['g3_smoke_v1','g3_train_increment_v1','g3_growth','g3_scale']:
    m=read(root.parent/d/'manifest.json')
    for n,s,t,i,_ in m['scene_specs']:
        if t in inv:
            used.add((t,i%inv[t]['spawns']))
            if d=='g3_scale':
                assert s=='train' and sha(base/n/'qc.json')==old['routes'][n]['qc_sha']
                history[t].append(np.array(read(base/n/'qc.json')['poses'])[:,:2])
            elif 'routes' in m:
                history[t].append(np.array(m['routes'][n]['samples'])[:,:2])
orig=m
m=read(root/'manifest.json')
for k in ['rig','input_names','target_name','fov','follow_fov','sample_fps','width','height','gamma',
          'world_delta_seconds','motion_blur_intensity','rgb_postprocess','carla_version']:
    assert m[k]==orig[k]
assert len(m['scene_specs'])==720 and len(m['frames'])==720*64
routes={}
for j,(n,s,t,i,seed) in enumerate(m['scene_specs']):
    p=root/n
    assert t in inv and t not in ('Town02','Town03') and (t,i) not in used
    used.add((t,i))
    assert n not in routes and n not in old['routes'] and s=='train'
    q=read(p/'qc.json')
    assert [q[k] for k in ('name','split','town','spawn','seed')]==[n,s,t,i,seed]
    assert not q['failures'] and q['meters']>=8 and q['max_dark']<=.25
    xy=np.array(q['poses'])[:,:2]
    overlap=max([float((np.linalg.norm(xy[:,None]-a,axis=2).min(1)<4).mean()) for a in history[t]] or [0])
    assert overlap==q['overlap'] and overlap<=.75
    history[t].append(xy)
    ids=np.load(p/'instances.npz')['ids']
    assert ids.shape==(64,7,128,192)
    hero=(ids[:,6]==q['hero']).sum((1,2))
    assert hero.min()>=max(100,.6*np.median(hero))
    rows=m['frames'][64*j:64*j+64]
    assert np.allclose(np.diff([r['timestamp'] for r in rows]),.1,atol=.0001)
    for k,r in enumerate(rows):
        assert r['scene']==n and r['index']==k and r['split']=='train'
        assert len(r['camera_frame_ids'])==7 and set(r['camera_frame_ids'].values())=={r['world_frame']}
        for view in m['input_names']+['follow']:
            f=root/r['files'][view]
            assert f==p/view/f'{k:04d}.png' and sha(f)==r['sha256'][view]
            with Image.open(f) as im:assert im.size==(384,256) and im.mode=='RGB'
    tags=['turn' if q['yaw']>=30 else 'straight' if q['yaw']<10 else 'bend']
    if q['junction']:tags.append('junction')
    if q['side']>=3:tags.append('side')
    if len({i for i,v in q['events']})>=3:tags.append('extra')
    if sum(c>=2 for c in Counter(i for i,v in q['traffic']).values())>=3:tags.append('multi')
    # Partial visibility proxy, not a physical occlusion label.
    for v in {v for _,v in q['traffic']}:
        sizes=(ids[:,6]==v).sum((1,2))
        if any(min(sizes[k-3],sizes[k+3])>=max(48,2*sizes[k]) for k in range(3,61)):
            tags.append('visibility_dip')
            break
    tracks=np.load(p/'tracks.npy')
    assert len(tracks)==64 and np.allclose(tracks[:,0,:2],xy,atol=.01)
    rel=tracks[:,1:,:3]-tracks[:,0:1,:3]
    ang=np.deg2rad(tracks[:,0:1,3])
    along=rel[:,:,0]*np.cos(ang)+rel[:,:,1]*np.sin(ang)
    side=rel[:,:,1]*np.cos(ang)-rel[:,:,0]*np.sin(ang)
    heading=np.cos(np.deg2rad(tracks[:,1:,3]-tracks[:,0:1,3]))
    near=(np.abs(rel[:,:,2])<2)&(np.abs(along)<15)
    for tag,x,mask in [('pass',along,near&(heading>.87)&(np.abs(side)<6)&(np.abs(side)>1.5)),
                       ('cross',side,near&(np.abs(heading)<.5)&(np.abs(side)<12))]:
        if ((np.where(mask,x,0).max(0)>2)&(np.where(mask,x,0).min(0)<-2)).any():tags.append(tag)
    routes[n]=dict(town=t,spawn=i,seed=seed,tags=tags,overlap=overlap,
                   qc=sha(p/'qc.json'),labels=sha(p/'instances.npz'),tracks=sha(p/'tracks.npy'))
coverage=Counter(tag for r in routes.values() for tag in r['tags'])
assert all(coverage[k]>=2 for k in ('turn','straight','junction','extra'))
excluded={p.name:read(p/'qc.json')['failures'] if (p/'qc.json').exists() else ['incomplete']
          for p in root.glob('train_five*') if p.name not in routes}
assert all(excluded.values())
result=dict(manifest=sha(root/'manifest.json'),base=old['manifest'],routes=routes,excluded=excluded,
            coverage=coverage,towns=Counter(r['town'] for r in routes.values()))
(out/'freeze.json').write_text(json.dumps(result,indent=2)+'\n')
print('Frozen',len(routes),coverage,result['towns'],len(excluded))
