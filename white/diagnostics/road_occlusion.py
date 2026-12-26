"""Check the effect of roadside voxels on the rasterized car proxies without running M."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from diagnostics.real24_camera import local,read,save,sha
from diagnostics.outdoor24_render import environment,parked_mesh
from geometry import Renderer,OPT
from scenery import PALETTE


def report(root,scene,out,review):
    cfg=read(root/'sealed.json')
    assert sha(scene/'scene.json')==cfg['scene']
    for file,digest in cfg['sources'].items():
        assert sha(Path(file))==digest
    size=read(root/'000.json')['actors'][0]['size']
    renderer=Renderer(dict(size=size),[([[0,0,0],[0,1,0]],[[1,0,0],[1,1,0]],('NONE',0),('NONE',0))])
    buf=renderer.ctx.buffer(reserve=2**23,dynamic=True)
    renderer.mesh[0]=renderer.ctx.simple_vertex_array(renderer.program,buf,'vertex')
    rows=[]
    for t in range(len(cfg['times'])):
        srfile=f'{t:03}.json'
        name=f'{t:03}.npz'
        for f in (srfile,name):
            assert sha(root/f)==cfg['files'][f]
        sr=read(root/srfile)
        assert sha(scene/name)==sr['surface']
        ego=np.array(sr['ego'])
        for item in sr['actors'][1:]:
            dims=tuple(item['size'])
            if dims not in renderer.vehicles:
                mesh=renderer.ctx.buffer(parked_mesh(dims).tobytes())
                renderer.vehicles[dims]=renderer.ctx.simple_vertex_array(renderer.program,mesh,'vertex')
        with np.load(scene/name) as layer:
            terrain={k:layer[k] for k in ('cells','z','cell','half')}
        terrain['boxes']=np.empty((0,6))
        vertices=environment(terrain,ego,sr['lines'])
        assert vertices.nbytes<=buf.size
        buf.write(vertices.tobytes()+bytes(buf.size-vertices.nbytes))
        z,n,c,k,m,a=renderer.draw(sr,OPT@np.linalg.inv(ego@np.array(cfg['follow'])))
        with np.load(root/name) as g:
            sem=g['semantic']
            before=(sem==2)&(g['instance']>1)
            after=(c==2)&(k>1)
            assert not (before&~after).any()
            assert np.array_equal(g['instance'][before],k[before])
            assert np.array_equal(g['z'][before],z[before])
            assert np.array_equal(g['normal'][before],n[before])
            assert not ((after&~before)&~np.isin(sem,[7,8])).any()
            rows.append(dict(frame=t,original=int(before.sum()),without=int(after.sum()),
                             recovered=int((after&~before).sum()),changed_history=int(
                                ((g['attributes'][:,:,3]!=a[:,:,3])&before).sum())))
            if t in review:
                side=[]
                for label,attrs in [(sem,g['attributes']),(c,a)]:
                    rgb=PALETTE[label].copy()
                    rgb[attrs[:,:,1]>0]=255
                    side.append(rgb)
                Image.fromarray(np.hstack(side)).save(out/f'{t:03}.png')
    totals={k:sum(r[k] for r in rows) for k in ('original','without','recovered','changed_history')}
    print(totals,[r for r in rows if r['frame'] in review])
    save(out/'mask.json',dict(input=sha(root/'sealed.json'),source=sha(Path(__file__)),totals=totals,rows=rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('root','scene','output'):
        parser.add_argument(name)
    parser.add_argument('--review',type=int,nargs='*',default=[])
    args=parser.parse_args()
    report(local(args.root),local(args.scene),local(args.output),args.review)
