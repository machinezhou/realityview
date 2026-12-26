"""Replay verified parked anchors, temporal road stripes and a surveyed static layer."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from diagnostics.outdoor24_render import environment
from diagnostics.real24_camera import local,read,save,sha
from diagnostics.real24_render import follow
from diagnostics.street_scene import FIRST,active,residual,vertices
from geometry import ASSET,Renderer,OPT
from pair import save_geometry
from scenery import PALETTE


class Paint:
    """Associate short painted strips in the world frame without extending their ends."""
    def __init__(self):
        self.old=[]
        self.confirmed=[]

    def update(self,lines,ego,filtered):
        origin=ego[:2,3]
        rotation=ego[:2,:2]
        current=[]
        for line in lines:
            a,b=np.asarray(line)@rotation.T+origin
            length=np.linalg.norm(b-a)
            if length<.8:
                continue
            u=(b-a)/length
            v=np.array([-u[1],u[0]])
            samples=a+np.arange(.05,length,.10)[:,None]*u
            current.append((samples,u))
            if line not in filtered:
                continue
            # One vote per distinct frame, never two edges of a stripe in one view.
            support=np.zeros(len(samples),int)
            for frame in self.old:
                match=np.zeros(len(samples),bool)
                for points,direction in frame:
                    if abs(direction@u)<.995:
                        continue
                    cross=abs((points-a)@v)
                    span=(points[cross<.09]-a)@u
                    if len(span):
                        along=(samples-a)@u
                        match |= (along>=span.min()-.05)&(along<=span.max()+.05)
                support+=match
            seen=np.flatnonzero(support>=1)
            for ids in np.split(seen,np.where(np.diff(seen)>1)[0]+1):
                if len(ids)<7:
                    continue
                first,last=samples[ids[[0,-1]]]
                if any(np.max(abs((np.array([first,last])-p)@v))<.09
                       and np.max(np.abs((np.array([first,last])-(p+q)/2)@u))<=np.linalg.norm(p-q)/2+.15
                       for p,q in self.confirmed):
                    continue
                self.confirmed.append((first,last))
        self.old=(self.old+[current])[-10:]
        return [((np.array(pair)-origin)@rotation).tolist() for pair in self.confirmed]


def render(base,scene,static,stripes,out):
    original=read(base/'sealed.json')
    manifest=read(scene/'scene.json')
    layer=read(static/'static.json')
    profiles=read(stripes/'paint.json')
    assert profiles['observations']==original['observations']
    assert sha(Path(__file__).with_name('street_paint.py'))==profiles['source']
    assert sha(scene/'scene.json')==original['scene']
    assert original['observations']==manifest['observations']==layer['observations']
    assert original['causal'] and original['lights']=='unknown'
    assert np.allclose(follow(),original['follow']) and layer['first_ns']==original['times'][0]
    sources={**original['sources'],**layer['sources']}
    for name,digest in sources.items():
        assert sha(Path(name))==digest
    assert sources[str(ASSET)]==sha(ASSET)
    sources[str(Path(__file__))]=sha(Path(__file__))
    sources[str(Path('white/diagnostics/outdoor24_render.py'))]=sha(Path('white/diagnostics/outdoor24_render.py'))
    def link(name):
        assert original['files'][name]==sha(base/name)
        (out/name).hardlink_to(base/name)
        return name
    (out/'static.json').hardlink_to(static/'static.json')
    sources[str(Path(__file__).with_name('street_paint.py'))]=profiles['source']
    files=[link('domain.npy'),'static.json']
    counts=[]
    paint=Paint()
    renderer=None
    for t,record in enumerate(manifest['records']):
        stem=f'{t:03}'
        srfile=stem+'.json'
        assert sha(base/srfile)==original['files'][srfile]
        sr=read(base/srfile)
        assert sr['frame']==t and sr['ns']==original['times'][t]
        assert sr['ns']>record['time'] and sr['previous_scan']==record['scan']
        assert sr['ego_valid']==[False]*3 and sr['ego_lights']==[None]*3
        assert all(a['category']=='parked_vehicle' and a['support']>=10 for a in sr['actors'][1:])
        ego=np.asarray(sr['ego'])
        if original['reset'][t]:
            paint=Paint()
        profile=profiles['rows'][t]
        assert profile['ns']==sr['ns']
        sr['lines']=paint.update(sr['lines'],ego,profile['lines'])
        elements=active(layer,t,sr['ns'])
        fixed=vertices(elements)
        sr['static_layer']=f"active{max(o['since'] for o in elements):03}.json"
        if sr['static_layer'] not in files:
            save(out/sr['static_layer'],dict(elements=elements,coordinates=layer['coordinates']))
            files.append(sr['static_layer'])
        save(out/srfile,sr)
        name=stem+'.npz'
        assert sha(scene/name)==record['file']==sr['surface']
        with np.load(scene/name) as data:
            terrain=dict(data)
        terrain['boxes']=residual(terrain['boxes'],elements)
        v=np.vstack([environment(terrain,ego,sr['lines']),fixed])
        if renderer is None:
            rig=dict(size=sr['actors'][0]['size'])
            renderer=Renderer(rig,[([[0,0,0],[0,1,0]],[[1,0,0],[1,1,0]],('NONE',0),('NONE',0))])
            buf=renderer.ctx.buffer(reserve=2**25,dynamic=True)
            renderer.mesh[0]=renderer.ctx.simple_vertex_array(renderer.program,buf,'vertex')
        if original['reset'][t]:
            renderer.last.clear()
        assert v.dtype==np.float32 and v.nbytes<=buf.size
        buf.write(v.tobytes()+bytes(buf.size-v.nbytes))
        z,n,c,k,m,a=renderer.draw(sr,OPT@np.linalg.inv(ego@follow()))
        valid=z>0
        history=(a[:,:,3]&2)>0
        assert np.array_equal(valid,c>0) and np.array_equal(valid,(a[:,:,3]&1)>0)
        assert (k==1).any() and not m[~history].any()
        assert not (original['reset'][t] and history.any())
        assert all(np.isfinite(x).all() for x in (z,n,m))
        assert not ((c!=2)&(a[:,:,0]!=0)).any()
        save_geometry(out/name,True,z=z,normal=n,semantic=c,instance=k,backward=m,attributes=a)
        park=(c==2)&(k>1)
        surveyed=k>=FIRST
        counts.append(dict(valid=int(valid.sum()),history=int(history.sum()),road=int((c==1).sum()),
                     parked=int(park.sum()),mark=int((a[:,:,1]>0).sum()),lamp_zone=int((park&(a[:,:,0]!=0)).sum()),
                     surveyed=np.bincount(c[surveyed],minlength=12).tolist(),
                     coarse=int(((c>=3)&~surveyed).sum()),strips=len(sr['lines'])))
        if t%10==0 or t==len(original['times'])-1:
            image=PALETTE[c].copy()
            image[a[:,:,1]>0]=255
            Image.fromarray(image).save(out/(stem+'_sr.png'))
        files.extend([name,srfile,link(stem+'_fish.npy')])
    assert len(counts)==len(original['times'])
    save(out/'sealed.json',dict(original,counts=counts,files={f:sha(out/f) for f in files},
         renderer=renderer.ctx.info['GL_RENDERER'],sources=sources,prior=sha(base/'sealed.json'),
         static=sha(static/'static.json'),paint=sha(stripes/'paint.json'),shape_control=None,
         limits='Surveyed objects plus coarse residuals. Paint has repeated support, type and width estimated.'))
    print(len(counts),'frames',np.sum([r['surveyed'] for r in counts],axis=0),counts[-1]['strips'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('base','scene','static','stripes','out'):
        parser.add_argument(key)
    args=parser.parse_args()
    render(*(local(v) for v in vars(args).values()))
