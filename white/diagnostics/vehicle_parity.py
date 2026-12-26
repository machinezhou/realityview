"""Use the CARLA renderer and its vehicle meshes on already verified passenger-car anchors."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from diagnostics.outdoor24_render import environment
from diagnostics.real24_camera import local,read,save,sha
from diagnostics.real24_render import follow
from geometry import ASSET,Renderer,OPT
from pair import save_geometry
from scenery import PALETTE


def check_control(ref,z,n,c,k,m,a):
    """A shape-only run is optional. It is never a source of model input."""
    for key,actual in [('z',z),('normal',n),('semantic',c),('instance',k),('backward',m)]:
        if not np.array_equal(ref[key],actual):
            raise ValueError(key)
    expected=ref['attributes']
    park=(c==2)&(k>1)
    assert np.array_equal(expected[:,:,1:],a[:,:,1:])
    assert np.array_equal(expected[:,:,0][~park],a[:,:,0][~park])
    assert not expected[:,:,0][park].any()


def render(base,scene,out,control=None):
    original=read(base/'sealed.json')
    manifest=read(scene/'scene.json')
    assert sha(scene/'scene.json')==original['scene']
    assert original['observations']==manifest['observations']
    assert original['causal'] and original['lights']=='unknown'
    assert np.allclose(follow(),original['follow'])
    for file,digest in original['sources'].items():
        assert sha(Path(file))==digest
    ref=read(control/'sealed.json') if control else None
    if ref:
        for field in ('times','reset','scene','observations','rig','anchors'):
            assert original[field]==ref[field]
    geometry=Path('white/geometry.py')
    assert original['sources'][str(geometry)]==sha(geometry)
    assert original['sources'][str(ASSET)]==sha(ASSET)
    assert len(manifest['records'])==len(original['times'])
    def link(name):
        assert original['files'][name]==sha(base/name)
        (out/name).hardlink_to(base/name)
        return name
    files=[link('domain.npy')]
    counts=[]
    renderer=None
    for t,record in enumerate(manifest['records']):
        stem=f'{t:03}'
        srfile=link(stem+'.json')
        fish=link(stem+'_fish.npy')
        sr=read(out/srfile)
        assert sr['frame']==t and sr['ns']==original['times'][t]
        assert sr['ego_valid']==[False]*3 and sr['ego_lights']==[None]*3
        assert sr['ns']>record['time'] and sr['previous_scan']==record['scan']
        assert all(item['category']=='parked_vehicle' and item['support']>=10 for item in sr['actors'][1:])
        assert len({item['track'] for item in sr['actors']})==len(sr['actors'])
        ego=np.array(sr['ego'])
        name=stem+'.npz'
        assert sha(scene/name)==record['file']==sr['surface']
        with np.load(scene/name) as layer:
            vertices=environment(layer,ego,sr['lines'])
        if renderer is None:
            rig=dict(size=sr['actors'][0]['size'])
            renderer=Renderer(rig,[([[0,0,0],[0,1,0]],[[1,0,0],[1,1,0]],('NONE',0),('NONE',0))])
            buf=renderer.ctx.buffer(reserve=2**25,dynamic=True)
            renderer.mesh[0]=renderer.ctx.simple_vertex_array(renderer.program,buf,'vertex')
        if original['reset'][t]:
            renderer.last.clear()
        assert vertices.nbytes<=buf.size
        buf.write(vertices.tobytes()+bytes(buf.size-vertices.nbytes))
        # Deliberately use the same automatic size -> vehicle mesh path as CARLA.
        z,n,c,k,m,a=renderer.draw(sr,OPT@np.linalg.inv(ego@follow()))
        valid=z>0
        history=(a[:,:,3]&2)>0
        assert np.array_equal(valid,c>0) and np.array_equal(valid,(a[:,:,3]&1)>0)
        assert (k==1).any() and not m[~history].any()
        assert not (original['reset'][t] and history.any())
        assert all(np.isfinite(x).all() for x in (z,n,m))
        assert np.allclose(np.linalg.norm(n[:,:,:3][valid].astype('f4'),axis=1),1,atol=.002)
        assert not ((c!=2)&(a[:,:,0]!=0)).any()
        if ref:
            assert sha(control/name)==ref['files'][name]
            with np.load(control/name) as layer:
                check_control(layer,z,n,c,k,m,a)
        save_geometry(out/name,True,z=z,normal=n,semantic=c,instance=k,backward=m,attributes=a)
        park=(c==2)&(k>1)
        lights=park&(a[:,:,0]!=0)
        counts.append(dict(valid=int(valid.sum()),history=int(history.sum()),road=int((c==1).sum()),
                     parked=int(park.sum()),mark=int((a[:,:,1]>0).sum()),lamp_zone=int(lights.sum())))
        if t%10==0 or t==len(original['times'])-1:
            image=PALETTE[c].copy()
            image[a[:,:,1]>0]=255
            Image.fromarray(image).save(out/(stem+'_sr.png'))
        files.extend([name,srfile,fish])
    sources=dict(original['sources'])
    sources[str(Path(__file__))]=sha(Path(__file__))
    save(out/'sealed.json',dict(original,counts=counts,files={f:sha(out/f) for f in files},
         renderer=renderer.ctx.info['GL_RENDERER'],sources=sources,prior=sha(base/'sealed.json'),
         shape_control=sha(control/'sealed.json') if control else None,
         vehicle='CARLA generic scaled mesh. Lamp regions are geometry only. States unknown.'))
    print('frames, with parked vehicle, with parked lamp region',len(counts),
          sum(r['parked']>0 for r in counts),sum(r['lamp_zone']>0 for r in counts))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('base','scene','out'):
        parser.add_argument(key)
    parser.add_argument('--control')
    args=parser.parse_args()
    render(local(args.base),local(args.scene),local(args.out),local(args.control) if args.control else None)
