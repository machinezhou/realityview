"""Source-only per-window Pi3X probes. No target data or cached reference distance."""
import sys
from pathlib import Path
from common import BASE,CAM,ROOT,isolate,np,frame,cv,camera,digest,meta,save,pixels
from paired_common import k_matrix
from paired_depth import geometry,Rotation
from estimate import infer,load,pi3x
import torch
isolate()
assert not (ROOT/'runs/transfer01').exists() and not (BASE/'distance').exists()
mode=sys.argv[1]
assert mode in ('vision','pose_control')
output=BASE/mode
rig=camera()
if mode=='vision':
    assert not (BASE/'sim.npy').exists()
    trajectory=np.load(BASE/'visual.npz')['pose']
else:
    trajectory=np.load(BASE/'sim.npy')
maps0,mounts0=geometry(rig,2)
model,weights=load()
store={}
def capture(model,args,out):
    store['poses']=out['camera_poses'].float().cpu().numpy()[0].copy()
    store['z']=out['local_points'][0,:,:,:,2].float().cpu().numpy().copy()
    store['metric']=out['metric'].float().cpu().numpy().copy()
hook=model.register_forward_hook(capture)
def views(fov,yaw):
    maps=[m.copy() for m in maps0]
    mounts=mounts0.copy()
    if fov!=115 or yaw!=32:
        k=k_matrix(504,294,fov)
        y,x=np.mgrid[:294,:504]
        d=np.stack([x,y,np.ones_like(x)],-1).astype('f')@np.linalg.inv(k).T
        d/=np.linalg.norm(d,axis=-1,keepdims=True)
        for j,angle in [(6,-yaw),(7,yaw)]:
            r=Rotation.from_euler('YX',[angle,-14.],degrees=True).as_matrix().astype('f')
            mounts[j,:3,:3]=rig['mounts'][3,:3,:3]@r
            uv=pixels(d@r.T)
            maps[j]=dict(c=3,k=k,uv=uv,valid=np.linalg.norm(uv-383.5,axis=-1)<383)
    return maps,mounts

def one(name,lag,fov,yaw,inter=cv.INTER_LINEAR):
    maps,mounts=views(fov,yaw)
    images=[]
    for t in ([48,48-lag] if lag else [48]):
        im=frame(t)
        for m in maps:
            a=cv.remap(im[m['c']],m['uv'],None,inter)
            a[~m['valid']]=0
            images.append(a[:,:,::-1].copy())
    intr=np.stack([m['k'] for m in maps])
    allposes=mounts
    if lag:
        older=np.linalg.inv(trajectory[48])@trajectory[48-lag]@mounts
        allposes=np.concatenate([mounts,older])
        intr=np.tile(intr,(2,1,1))
    result=infer(model,images,allposes,intr)
    scale=pi3x.pose_scale(allposes,store['poses'])
    assert np.array_equal((store['z']*scale).astype('f2'),result['z'])
    saveto=output/(name+'.npz')
    # For the two base cases keep the complete first 8 outputs to compare hashes numerically.
    which=np.arange(8) if name in ('base','single') else np.array([6,7])
    np.savez(saveto,indices=which,z=result['z'][which],raw=store['z'][which],
             conf=result['confidence'][which],pred=store['poses'],prior=allposes,metric=store['metric'],
             scale=scale,images=np.stack(images)[[6,7]],intr=intr)
    return dict(name=name,lag=lag,fov=fov,yaw=yaw,scale=scale,interpolation=inter,
                sha256=digest(saveto))
with torch.no_grad():
    records=[one('base',6,115,32)]
    if mode=='vision':
        records += [one('single',0,115,32),one('nearest',6,115,32,cv.INTER_NEAREST)]
        for lag in (1,3,9,12):
            records.append(one('lag'+str(lag),lag,115,32))
        for yaw,fs in [(32,(95,80,70)),(10,(115,95,80,70,50,40))]:
            for f in fs:
                records.append(one('yaw%d_fov%d'%(yaw,f),6,f,yaw))
hook.remove()
torch.cuda.synchronize()
save(output/'manifest.json',dict(mode=mode,sources=digest(CAM/'streams.json'),seed=0,
       model=weights,wrapper=digest(Path(pi3x.__file__)),code=digest(Path(__file__)),torch=torch.__version__,
       peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),records=records))
print('finished',len(records),'peak',torch.cuda.max_memory_reserved())
