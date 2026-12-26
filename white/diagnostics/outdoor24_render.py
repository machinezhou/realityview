"""White G-buffer for short outdoor runs with verified static parking anchors."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from diagnostics.real24_camera import local,read,save,sha
from diagnostics.real24_render import follow,actor,surfaces
from geometry import Renderer,OPT,ASSET
from scenery import BOX,PALETTE
from pair import save_geometry


def parked_mesh(size):
    """Coarse parked vehicle with a roof volume. No invented light positions."""
    x,y,z=size
    chassis=(BOX+[0,0,1])*[x/2,y/2,z*.32]
    roof=(BOX+[0,0,1])*[x*.32,y*.43,z*.18]+[-.055*x,0,.64*z]
    vertices=np.vstack([chassis,roof])
    return np.column_stack([vertices,np.zeros(len(vertices))]).astype('f4')


def environment(scene,ego,lines):
    """World-aligned terrain and coarse surfaces, restricted to the causal scene."""
    ids=scene['cells']
    cell,half=float(scene['cell']),int(scene['half'])
    corners=ids[:,None,:]+np.array([[0,0],[0,1],[1,0],[1,1]])
    elevation=scene['z']
    i,j=corners.transpose(2,0,1)
    z=(elevation[i,j]+elevation[i-1,j]+elevation[i,j-1]+elevation[i-1,j-1])*.25
    tiles=np.concatenate([(corners-half)*cell,z[:,:,None],np.zeros((*z.shape,1))],axis=2)
    terrain=tiles[:,[0,1,2,2,1,3]].reshape(-1,4)
    # Keep only the road-paint strips from the local representation.
    paint=surfaces(ego,lines,[])[6:]
    if len(paint):
        u,v=np.floor(paint[:,:2]/cell+half).astype(int).T
        paint[:,2]+=elevation[u,v]
        mask=np.zeros_like(elevation,dtype=bool)
        mask[tuple(ids.T)]=True
        supported=mask[u,v].reshape(-1,6).all(1)
        paint=paint.reshape(-1,6,4)[supported].reshape(-1,4)
    x,y,bottom,top,semantic,instance=scene['boxes'].T
    assert np.all((instance>=1024)&(instance<65536))
    center=np.stack([x,y,(bottom+top)/2],axis=1)
    size=np.stack([np.full_like(x,cell),np.full_like(y,cell),top-bottom],axis=1)
    xyz=center[:,None,:]+BOX[None]*size[:,None,:]*.5
    tags=-(semantic*65536+instance)
    env=np.column_stack([xyz.reshape(-1,3),np.repeat(tags,len(BOX))])
    return np.vstack([terrain,paint,env]).astype('f4')


def render(source,out,scene=None):
    data=read(source/'observations.json')
    assert data['format']=='ocam' and len(data['odometry'])==len(data['records'])
    assert sha(source/'domain.npy')==data['domain']
    (out/'domain.npy').hardlink_to(source/'domain.npy')
    size=data['size']
    renderer=Renderer(dict(size=size),[([[0,0,0],[0,1,0]],[[1,0,0],[1,1,0]],('NONE',0),('NONE',0))])
    if scene:
        geometry=read(scene/'scene.json')
        assert geometry['observations']==sha(source/'observations.json')
        assert len(geometry['records'])==len(data['records'])
    buffer=renderer.ctx.buffer(reserve=2**25 if scene else 2**18,dynamic=True)
    renderer.mesh[0]=renderer.ctx.simple_vertex_array(renderer.program,buffer,'vertex')
    files=['domain.npy']
    counts=[]
    for t,r in enumerate(data['records']):
        assert r['reset']==(t==0)
        ego=np.array(r['pose'])
        actors=[actor(1,size,np.eye(4))]
        for item in r['parked']:
            assert item['support']>=10
            dims=tuple(item['size'])
            assert dims!=tuple(size)
            if dims not in renderer.vehicles:
                vertices=parked_mesh(dims)
                mesh=renderer.ctx.buffer(vertices.tobytes())
                renderer.vehicles[dims]=renderer.ctx.simple_vertex_array(renderer.program,mesh,'vertex')
            actors.append(dict(actor(item['track'],item['size'],np.array(item['matrix'])),
                               category='parked_vehicle',support=item['support']))
        sr=dict(frame=t,ns=r['ns'],ego=ego.tolist(),actors=actors,ego_lights=[None]*3,
                ego_valid=[False]*3,lines=r['lines'],previous_scan=r['previous_scan'])
        if scene:
            info=geometry['records'][t]
            file=scene/f'{t:03}.npz'
            assert sha(file)==info['file'] and info['time']<r['ns']
            assert info['scan']==r['previous_scan']
            with np.load(file) as layer:
                v=environment(layer,ego,r['lines'])
            sr['surface']=info['file']
        else:
            v=surfaces(ego,r['lines'],[])
        assert v.nbytes<=buffer.size
        buffer.write(v.tobytes()+bytes(buffer.size-v.nbytes))
        z,n,c,k,m,a=renderer.draw(sr,OPT@np.linalg.inv(ego@follow()))
        valid=z>0
        history=(a[:,:,3]&2)>0
        assert (k==1).any() and np.array_equal(valid,c>0)
        assert np.array_equal(valid,(a[:,:,3]&1)>0) and not m[~history].any()
        assert not (r['reset'] and history.any())
        assert all(np.isfinite(x).all() for x in (z,n,m))
        assert np.allclose(np.linalg.norm(n[:,:,:3][valid].astype('f4'),axis=1),1,atol=.002)
        fish=source/f'{t:03}_fish.npy'
        assert sha(fish)==r['fish']
        (out/fish.name).hardlink_to(fish)
        save_geometry(out/f'{t:03}.npz',True,z=z,normal=n,semantic=c,instance=k,backward=m,attributes=a)
        save(out/f'{t:03}.json',sr)
        counts.append(dict(valid=int(valid.sum()),history=int(history.sum()),road=int((c==1).sum()),
            parked=int(((k>1)&(c==2)).sum()),mark=int((a[:,:,1]>0).sum())))
        if t%10==0 or t==len(data['records'])-1:
            preview=PALETTE[c].copy()
            preview[a[:,:,1]>0]=255
            Image.fromarray(preview).save(out/f'{t:03}_sr.png')
        files.extend([fish.name,f'{t:03}.npz',f'{t:03}.json'])
    paths=[Path(__file__),Path('white/diagnostics/real24_render.py'),Path('white/diagnostics/real24_camera.py'),
           Path('white/pair.py'),Path('white/scenery.py'),Path('white/geometry.py'),ASSET]
    save(out/'sealed.json',dict(causal=True,lights='unknown',observations=sha(source/'observations.json'),
         scene=sha(scene/'scene.json') if scene else None,
         calibration=data['calibration'],anchors=data['anchors'],sources={str(p):sha(p) for p in paths},
         rig=data['rig'],times=[r['ns'] for r in data['records']],reset=[r['reset'] for r in data['records']],
         counts=counts,files={p:sha(out/p) for p in files},renderer=renderer.ctx.info['GL_RENDERER'],
         follow=follow().tolist()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('out')
    parser.add_argument('--scene')
    args=parser.parse_args()
    render(local(args.input),local(args.out),local(args.scene) if args.scene else None)
