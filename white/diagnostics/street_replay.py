"""Rerender only the surveyed cars and substitute independently verified sensor rays."""
import argparse
from pathlib import Path

import numpy as np

from diagnostics.outdoor24_render import environment
from diagnostics.real24_camera import local,read,save,sha
from diagnostics.real24_render import actor,follow
from diagnostics.street_scene import FIRST,active,residual,vertices
from diagnostics.street_unknown import withhold
from geometry import Renderer,OPT
from pair import save_geometry


def render(base,scene,fit,lens,out):
    old=read(base/'sealed.json')
    locations=read(fit/'fit.json')
    maps=read(lens/'lens.json')
    layer=read(base/'static.json')
    manifest=read(scene/'scene.json')
    assert old['causal'] and old['lights']=='unknown' and old['withholding']
    assert old['static']==sha(base/'static.json') and old['scene']==sha(scene/'scene.json')
    assert maps['original']==sha(base/'sealed.json')
    assert old['observations']==locations['observations']==maps['observations']==manifest['observations']
    assert np.allclose(follow(),old['follow'])
    sources=old['sources'].copy()
    for name,digest in [('street_fit.py',locations['source']),('street_lens.py',maps['source']),
                        ('outdoor24.py',locations['registration'])]:
        sources[str(Path(__file__).with_name(name))]=digest
    sources[str(Path(__file__))]=sha(Path(__file__))
    for path,digest in sources.items():
        assert sha(Path(path))==digest
    files=old['files'].copy()
    for name,digest in files.items():
        assert sha(base/name)==digest
        if name in maps['files']:
            assert sha(lens/name)==maps['files'][name]
            (out/name).hardlink_to(lens/name)
            files[name]=maps['files'][name]
        elif name.startswith(('static','active')):
            (out/name).hardlink_to(base/name)
    assert set(maps['files'])=={'domain.npy'}|{f'{i:03}_fish.npy' for i in range(len(old['times']))}
    renderer=None
    rows=[]
    for t,(stamp,f) in enumerate(zip(manifest['records'],locations['records'],strict=True)):
        name=f'{t:03}.npz'
        meta=f'{t:03}.json'
        sr=read(base/meta)
        assert sr['frame']==t and sr['ns']==old['times'][t]==f['ns']>f['latest']>=stamp['time']
        assert sr['previous_scan']==stamp['scan']==f['digest']
        assert sha(scene/name)==stamp['file']==sr['surface']
        assert sr['ego_lights']==[None]*3 and sr['ego_valid']==[False]*3
        sr['actors']=sr['actors'][:1]
        for p in f['parked']:
            assert p['support']>=10
            item=actor(p['track'],p['size'],np.array(p['matrix']))
            sr['actors'].append(dict(item,category='parked_vehicle',support=p['support']))
        assert len({x['track'] for x in sr['actors']})==len(sr['actors'])
        save(out/meta,sr)
        ego=np.array(sr['ego'])
        elements=active(layer,t,sr['ns'])
        assert elements==read(out/sr['static_layer'])['elements']
        with np.load(scene/name) as src:
            terrain=dict(src)
        terrain['boxes']=residual(terrain['boxes'],elements)
        v=np.vstack([environment(terrain,ego,sr['lines']),vertices(elements)])
        if renderer is None:
            rig=dict(size=sr['actors'][0]['size'])
            renderer=Renderer(rig,[([[0,0,0],[0,1,0]],[[1,0,0],[1,1,0]],('NONE',0),('NONE',0))])
            buf=renderer.ctx.buffer(reserve=2**25,dynamic=True)
            renderer.mesh[0]=renderer.ctx.simple_vertex_array(renderer.program,buf,'vertex')
        if old['reset'][t]:
            renderer.last.clear()
        assert v.dtype==np.float32 and v.nbytes<=buf.size
        buf.write(v.tobytes()+bytes(buf.size-v.nbytes))
        z,n,c,k,m,a=[x.copy() for x in renderer.draw(sr,OPT@np.linalg.inv(ego@follow()))]
        fields=dict(z=z,normal=n,semantic=c,instance=k,backward=m,attributes=a)
        hidden=withhold(fields)
        valid=z>0
        history=(a[:,:,3]&2)>0
        park=(c==2)&(k>1)
        surveyed=k>=FIRST
        assert np.array_equal(valid,c>0) and np.array_equal(valid,(a[:,:,3]&1)>0)
        assert (k==1).any() and not m[~history].any()
        assert not (old['reset'][t] and history.any())
        assert not ((c!=2)&(a[:,:,0]!=0)).any()
        assert all(np.isfinite(x).all() for x in (z,n,m))
        with np.load(base/name) as prior:
            unaffected=~(park|((prior['semantic']==2)&(prior['instance']>1)))
            for key in ['z','normal','semantic','instance']:
                assert np.array_equal(fields[key][unaffected],prior[key][unaffected]),(t,key)
            assert np.array_equal(a[unaffected,:3],prior['attributes'][unaffected,:3])
        save_geometry(out/name,True,**fields)
        files[name]=sha(out/name)
        files[meta]=sha(out/meta)
        rows.append(dict(valid=int(valid.sum()),history=int(history.sum()),road=int((c==1).sum()),
             parked=int(park.sum()),mark=int((a[:,:,1]>0).sum()),lamp_zone=int((park&(a[:,:,0]!=0)).sum()),
             surveyed=np.bincount(c[surveyed],minlength=12).tolist(),withheld=int(hidden.sum()),
             coarse=int(((c>=3)&~surveyed).sum()),strips=len(sr['lines']),
             visible={str(x['track']):int((k==i).sum()) for i,x in enumerate(sr['actors'],1)}))
    assert len(rows)==len(old['times']) and all(sha(out/name)==v for name,v in files.items())
    save(out/'sealed.json',dict(old,files=files,counts=rows,sources=sources,prior=maps['original'],
         registration=sha(fit/'fit.json'),survey=locations['survey'],aperture=sha(lens/'lens.json'),
         renderer=renderer.ctx.info['GL_RENDERER']))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('base','scene','fit','lens','out'):
        parser.add_argument(name)
    args=parser.parse_args()
    render(*(local(v) for v in vars(args).values()))
