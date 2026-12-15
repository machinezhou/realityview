"""Validate synchronization, scene independence, file hashes and capture visuals."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2];d=ROOT/'data/carla/g3_smoke_v1';m=json.loads((d/'manifest.json').read_text());r=ROOT/'reports/g3_carla';r.mkdir(exist_ok=True)
assert len(m['frames'])==320 and len(m['input_names'])==6 and 'follow' not in m['input_names']
checks=[];seen=set();scene_summaries={}
for spec in m['scene_specs']:
 name,split,town,*_=spec;rows=[x for x in m['frames'] if x['scene']==name];assert len(rows)==64
 stamps=[x['timestamp'] for x in rows];assert np.allclose(np.diff(stamps),.1,atol=1e-6)
 pixels=[]
 for row in rows:
  assert len(row['files'])==7 and len(set(row['camera_frame_ids'].values()))==1 and next(iter(row['camera_frame_ids'].values()))==row['world_frame']
  for cam,f in row['files'].items():
   p=d/f;assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'][cam];im=np.asarray(Image.open(p));assert im.shape==(256,384,3) and im.std()>2
   assert f not in seen;seen.add(f)
  pixels.append(np.asarray(Image.open(d/row['files']['follow'])))
 arr=np.array(pixels).astype(float);motion=float(np.abs(np.diff(arr,axis=0)).mean());assert motion>.05,'Stationary capture requires review'
 scene_summaries[name]={'split':split,'town':town,'groups':64,'follow_temporal_mae_255':motion}
 sheet=Image.new('RGB',(384*4,280*2),'white');draw=ImageDraw.Draw(sheet)
 for i,cam in enumerate(m['input_names']+['follow']):
  x=(i%4)*384;y=(i//4)*280;sheet.paste(Image.open(d/rows[32]['files'][cam]),(x,y+24));draw.text((x+5,y+4),f'{name} / {cam}',fill='black')
 sheet.save(r/f'{name}_rig.jpg')
assert set(s[2] for s in m['scene_specs'] if s[1]=='train').isdisjoint(set(s[2] for s in m['scene_specs'] if s[1]!='train'))
(r/'capture_validation.json').write_text(json.dumps({'status':'PASS','groups':320,'images':len(seen),'same_frame_all_seven':True,'all_hashes_verified':True,'heldout_maps_disjoint':True,'scenes':scene_summaries},indent=2)+'\n')
(r/'capture_manifest.json').write_text(json.dumps(m,indent=2)+'\n');print('PASS 320 groups / 2240 RGB images')
