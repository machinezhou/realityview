"""Raw face and fisheye roundtrip comparison, fixed angular grid and exact intrinsics."""
from pathlib import Path
from common import BASE,ROOT,isolate,np,frame,cv,camera,digest,save,pixels
from estimate import load,pi3x
import torch
isolate()
assert not (ROOT/'runs/transfer01').exists() and not (BASE/'distance').exists()
rig=camera()
mounts=rig['mounts']
poses=np.load(BASE/'visual.npz')['pose']
with np.load(BASE/'faces.npz') as a:
    k,raw=a['k'],a['images']
y,x=np.mgrid[:476,:476]
r=np.stack([x,y,np.ones_like(x)],-1).astype('f')@np.linalg.inv(k).T
uv=pixels(r)
resampled=np.stack([np.stack([cv.remap(image,uv,None,cv.INTER_LINEAR) for image in frame(t)]) for t in (48,42)])
model,weights=load()
capture={}
def take(model,args,out):
    capture['raw_z']=out['local_points'][0,3,:,:,2].float().cpu().numpy().copy()
    capture['pose']=out['camera_poses'][0].float().cpu().numpy().copy()
hook=model.register_forward_hook(take)
out=BASE/'direct'
records=[]
for n in (2,1):
  prior=mounts if n==1 else np.concatenate([mounts,np.linalg.inv(poses[48])@poses[42]@mounts])
  for name,images in [('forward',raw),('remap',resampled)]:
    rgb=[im[:,:,::-1].copy() for time in images[:n] for im in time]
    z,score,kin=pi3x.predict(model,rgb,prior,np.stack([k]*len(rgb)),size=(476,476))
    np.testing.assert_allclose(kin[0],k)
    scale=pi3x.pose_scale(prior,capture['pose'])
    np.testing.assert_allclose(capture['raw_z']*scale,z[3])
    key=name+str(n)
    np.savez(out/(key+'.npz'),z=z[3],score=score[3],pixels=rgb[3],k=k,prior=prior,**capture)
    records.append(dict(name=key,scale=scale,hash=digest(out/(key+'.npz'))))
hook.remove()
torch.cuda.synchronize()
save(out/'manifest.json',dict(code=digest(Path(__file__)),seed=0,weights=weights,sources=digest(BASE/'faces.npz'),
    peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),records=records))
print(len(records),'direct tests',torch.cuda.max_memory_reserved())
