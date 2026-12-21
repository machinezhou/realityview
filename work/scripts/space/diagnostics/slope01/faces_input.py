"""Export only the four forward source faces before fisheye sampling. No target or labels."""
from pathlib import Path
import numpy as np
import json
from paired_common import RIG,pose,k_matrix,digest,save
root=Path('runs/slope01')
src=Path('runs/transfer01/raw/rgb')
spec=json.loads((src/'sensors.json').read_text())
mounts=np.load('runs/transfer01_turn/camera/rig.npz')['mounts']
keys=[s+'_forward' for s in RIG]
for j,k in enumerate(keys):
 a=spec[k]
 assert a['wh']==[480,480] and a['fov']==93.0
 np.testing.assert_array_equal(pose(a),mounts[j])
out=[]
for i in (148,142):
 with np.load(src/f'{i}.npz') as a:
  out.append(np.stack([a[k][2:478,2:478].copy() for k in keys]))
k=k_matrix(480,480,93)
k[:2,2]-=2
np.savez(root/'faces.npz',images=np.stack(out),k=k)
save(root/'source.json',dict(keys=keys,frames=[148,142],center_crop_each_side=2,sha=digest(root/'faces.npz')))
