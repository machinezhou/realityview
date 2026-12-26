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


def render(source,out):
    data=read(source/'observations.json')
    assert data['format']=='ocam' and len(data['odometry'])==len(data['records'])
    assert sha(source/'domain.npy')==data['domain']
    (out/'domain.npy').hardlink_to(source/'domain.npy')
    size=data['size']
    renderer=Renderer(dict(size=size),[([[0,0,0],[0,1,0]],[[1,0,0],[1,1,0]],('NONE',0),('NONE',0))])
    buffer=renderer.ctx.buffer(reserve=2**18,dynamic=True)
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
        counts.append(dict(valid=int(valid.sum()),history=int(history.sum()),
            parked=int((k>1).sum()),mark=int((a[:,:,1]>0).sum())))
        if t%10==0 or t==len(data['records'])-1:
            preview=PALETTE[c].copy()
            preview[a[:,:,1]>0]=255
            Image.fromarray(preview).save(out/f'{t:03}_sr.png')
        files.extend([fish.name,f'{t:03}.npz',f'{t:03}.json'])
    paths=[Path(__file__),Path('white/diagnostics/real24_render.py'),Path('white/diagnostics/real24_camera.py'),
           Path('white/pair.py'),Path('white/scenery.py'),Path('white/geometry.py'),ASSET]
    save(out/'sealed.json',dict(causal=True,lights='unknown',observations=sha(source/'observations.json'),
         calibration=data['calibration'],anchors=data['anchors'],sources={str(p):sha(p) for p in paths},
         rig=data['rig'],times=[r['ns'] for r in data['records']],reset=[r['reset'] for r in data['records']],
         counts=counts,files={p:sha(out/p) for p in files},renderer=renderer.ctx.info['GL_RENDERER'],
         follow=follow().tolist()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('out')
    args=parser.parse_args()
    render(local(args.input),local(args.out))
