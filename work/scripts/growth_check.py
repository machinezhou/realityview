"""Freeze data and reject duplicates before training, without using model scores."""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
from collections import Counter

out=Path('reports/g3_growth')
out.mkdir(exist_ok=True)
old=json.load(open('reports/g3_controlled_v2/integrity.json'))['data_manifests_unchanged']
new='data/carla/g3_growth'
seen={}
result={'manifests':{},'routes':{},'excluded':[]}
counts=Counter()
for folder in [*old,new]:
    root=Path(folder)
    raw=(root/'manifest.json').read_bytes()
    h=hashlib.sha256(raw).hexdigest()
    if folder in old: assert old[folder]==h
    result['manifests'][folder]=h
    m=json.loads(raw)
    if not seen: base=m
    for k in ['rig','input_names','fov','follow_fov','width','height','world_delta_seconds','sample_fps','target_name']:
        assert base[k]==m[k]
    for name,split,town,idx,seed in m['scene_specs']:
        assert town in dict(train=['Town01','Town04'],val=['Town02'],test=['Town03'])[split]
        rows=[r for r in m['frames'] if r['scene']==name]
        assert name not in seen and [r['index'] for r in rows]==list(range(64))
        assert np.allclose(np.diff([r['timestamp'] for r in rows]),.1,atol=.0001)
        counts[split]+=len(rows)
        sig=[]; follow=[]
        for i,r in enumerate(rows):
            assert set(r['camera_frame_ids'].values())=={r['world_frame']} and r['split']==split
            for view in m['input_names']+['follow']:
                path=root/r['files'][view]
                assert path==root/name/view/f'{i:04d}.png'
                assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256'][view]
                if folder!=new and view!='front':continue
                with Image.open(path) as im:
                    assert im.size==(384,256) and im.mode=='RGB'
                    if view=='front':sig.append(np.array(im.resize((24,16)),dtype=np.float32))
                    if view=='follow':follow.append(np.asarray(im,dtype=np.float32))
        sig=np.stack(sig)
        if folder==new:
            route=m['routes'][name]
            q=np.array(route['samples'])
            assert q.shape==(64,5)
            distance=np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1).sum()
            yaw=np.ptp(np.unwrap(np.deg2rad(q[:,2])))*180/np.pi
            motion=np.abs(np.diff(np.stack(follow),axis=0)).mean()
            overlaps={}
            for other,(city,images,xy) in seen.items():
                if city!=town:continue
                visual=(np.abs(sig[:,None]-images).mean((2,3,4)).min(1)<8).mean()
                geographic=0 if xy is None else (np.linalg.norm(q[:,None,:2]-xy,axis=2).min(1)<4).mean()
                overlaps[other]=float(max(visual,geographic))
            high=max(overlaps.values())
            if high>.75 or distance<1 or motion<=.1:
                result['excluded'].append([name,high,float(distance),float(motion)])
            result['routes'][name]=dict(town=town,spawn=idx,seed=seed,separation_m=route['start_separation'],distance_m=float(distance),yaw_span=float(yaw),junction_frames=int(q[:,3].sum()),side_frames=int(q[:,4].sum()),motion=float(motion),max_overlap=high)
        seen[name]=(town,sig,q[:,:2] if folder==new else None)
result['counts']=counts
result['status']='PASS' if counts==dict(train=2304,val=320,test=320) and not result['excluded'] else 'FAIL'
(out/'data.json').write_text(json.dumps(result,indent=2)+'\n')
assert result['status']=='PASS',result['excluded']
