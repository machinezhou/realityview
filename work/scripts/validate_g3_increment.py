"""Check newly captured training-only increment; existing held-out data stays immutable."""
from pathlib import Path
import json,hashlib,numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];new=ROOT/'data/carla/g3_train_increment_v1';old=ROOT/'data/carla/g3_smoke_v1'
original_hash='e617745d109ec9358fe06a86ca5bf2e89231e2330cdad9a99e2b8cc8b36f60cf'
assert hashlib.sha256((old/'manifest.json').read_bytes()).hexdigest()==original_hash
m=json.loads((new/'manifest.json').read_text());base=json.loads((old/'manifest.json').read_text());rows=m['frames'];assert len(rows)==960
assert {r['split'] for r in rows}=={'train'}
assert {s[2] for s in m['scene_specs']}<={'Town01','Town04'}
assert not {r['scene'] for r in rows}&{r['scene'] for r in base['frames']}
assert m['rig']==base['rig'] and m['fov']==base['fov'] and m['follow_fov']==base['follow_fov']
images=0;motion={}
for name in dict.fromkeys(r['scene'] for r in rows):
 seq=[r for r in rows if r['scene']==name];assert len(seq)==64
 assert np.allclose(np.diff([r['timestamp'] for r in seq]),.1,atol=1e-6)
 follows=[]
 for r in seq:
  assert len(set(r['camera_frame_ids'].values()))==1 and next(iter(r['camera_frame_ids'].values()))==r['world_frame']
  assert len(r['files'])==7
  for view,file in r['files'].items():
   p=new/file;assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'][view]
   im=np.array(Image.open(p));assert im.shape==(256,384,3) and im.std()>5;images+=1
   if view=='follow':follows.append(im.astype(np.float32))
 motion[name]=float(np.abs(np.diff(np.stack(follows),axis=0)).mean());assert motion[name]>.1
report={'status':'PASS','new_training_groups':len(rows),'total_groups':len(rows)+len(base['frames']),'new_images_verified':images,'existing_manifest_unchanged':True,'test_validation_maps_not_used_for_training':True,'follow_frame_difference_255':motion,'manifest_sha256':hashlib.sha256((new/'manifest.json').read_bytes()).hexdigest()}
out=ROOT/'reports/g3_six_adapter';out.mkdir(exist_ok=True);(out/'increment_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
