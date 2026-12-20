"""Two additional polar tangents per lens, with the original bank as scale context."""
from common import BASE,CAM,N,cv,np,frame,freeze,camera,file_at,isolate,digest,pixels
from paired_depth import geometry,Rotation
from pathlib import Path

def polar(rig):
    maps,mt = geometry(rig,2)
    k = maps[0]['k']
    y,x = np.mgrid[:294,:504]
    rays = np.stack([x,y,np.ones_like(x)],-1).astype('f')@np.linalg.inv(k).T
    transforms = list(mt)
    for j,m in enumerate(rig['mounts']):
        for pitch in (48.,-62.):
            R = Rotation.from_euler('X',pitch,degrees=True).as_matrix().astype('f')
            uv = pixels(rays@R.T)
            valid = np.linalg.norm(uv-383.5,axis=-1)<383
            mount = m.copy()
            mount[:3,:3] = m[:3,:3]@R
            transforms.append(mount)
            maps.append(dict(c=j,k=k,uv=uv,valid=valid))
    return maps,np.stack(transforms)


def run():
    from estimate import load,infer
    import torch
    isolate()
    maps,mt = polar(camera())
    model,weights = load()
    for t in range(N):
        im = frame(t)
        inputs = []
        for m in maps:
            a = cv.remap(im[m['c']],m['uv'],None,cv.INTER_LINEAR)
            a[~m['valid']] = 0
            inputs.append(a[:,:,::-1].copy())
        p = infer(model,inputs,mt,np.stack([m['k'] for m in maps]))
        np.savez(file_at(BASE/'wide',t),**{k:v[8:] for k,v in p.items()})
    freeze(BASE/'wide',weights=weights,seed=0,lookahead=0,pose='static only',
           peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
           pi3x=digest(Path('upstream/driverender_161/realityview/preprocessing/pi3x.py')),torch=torch.__version__)
    print('polar bank complete',torch.cuda.max_memory_reserved())

if __name__=='__main__':
    run()
