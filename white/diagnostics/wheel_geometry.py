"""Generate sparse G-buffer changes when only the non-ego wheel meshes are omitted."""
import argparse
from pathlib import Path

import numpy as np

from collect24 import digest, guard, read, write
from diagnostics.vehicle_parts import parts
from geometry import ASSET, Renderer, sedan, snapshot


class VehicleMesh:
    """Identical car dimensions can occur on ego and other vehicles."""
    def __init__(self,renderer,size):
        full=sedan(size)
        tags=parts(size)
        assert np.array_equal(full[:,:3],tags[:,:3])
        keep=tags[:,3]>4
        assert keep.any() and not keep.all() and (keep.reshape(-1,3)==keep[::3,None]).all()
        self.index=renderer.program['idx']
        self.meshes=[renderer.ctx.simple_vertex_array(renderer.program,
                     renderer.ctx.buffer(points.tobytes()),'vertex') for points in (full,full[keep])]

    def render(self):
        assert self.index.value>=1
        self.meshes[int(self.index.value>1)].render()


def replay(clip,out,baseline):
    root=Path(clip['dst'])
    src=Path(clip['src'])
    manifest=read(root/'manifest.json')
    assert digest(root/'manifest.json')==read(root/'audit.json')['manifest']
    assert digest(ASSET)==manifest['asset']
    for key in ('rig','roads','markings'):
        assert digest(src.parent/(key+'.json'))==manifest[key]
    assert digest(root/'input/static.json')==manifest['static']
    assert digest(root/'inputs.json')==baseline
    rig=read(src.parent/'rig.json')
    marks=read(src.parent/'markings.json')
    render=Renderer(rig,read(src.parent/'roads.json'),
        None if marks.get('method')=='OpenDRIVE' else marks,read(root/'input/static.json'))
    out.mkdir()
    frames=[]
    for t,(row,f) in enumerate(zip(manifest['frames'],read(root/'inputs.json')['frames'],strict=True)):
        name=f'{t:03}'
        assert digest(src/(name+'.json'))==row['source']
        assert digest(root/'input'/(name+'.json'))==f['sr_sha']
        sr=read(root/'input'/(name+'.json'))
        _,_,view=snapshot(read(src/(name+'.json')),rig)
        for a in sr['actors']:
            size=tuple(a['size'])
            if not isinstance(render.vehicles.get(size),VehicleMesh):
                render.vehicles[size]=VehicleMesh(render,size)
        z,n,c,k,m,a=render.draw(sr,view)
        full=root/'input'/(name+'.npz')
        assert digest(full)==row['geometry']
        with np.load(full) as g:
            changed=z!=g['z']
            old=g['instance']
            assert not (changed&((old<=1)|(old>=1024))).any()
            touched=changed|(g['attributes'][:,:,3]!=a[:,:,3])
            assert np.array_equal(k[~changed],old[~changed])
            assert np.array_equal(n[~changed],g['normal'][~changed])
            assert np.array_equal(c[~changed],g['semantic'][~changed])
            assert np.array_equal(m[~touched],g['backward'][~touched])
            assert np.array_equal(a[~touched],g['attributes'][~touched])
        dst=out/(name+'.npz')
        np.savez(dst,indices=np.flatnonzero(touched),changed=changed[touched],
                 z=z[touched],n=n[touched,:3],c=c[touched],k=k[touched],m=m[touched],a=a[touched])
        frames.append(dict(digest=digest(dst),support=int(changed.sum()),touched=int(touched.sum())))
    return frames


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('baseline',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    guard(2_000_000_000)
    assert read(args.out/'execution.json')['kind']=='setup'
    plan=read(args.baseline/'plan.json')
    assert digest(args.baseline/'plan.json')==read(args.baseline/'report.json')['plan']
    files=[Path(__file__),Path('white/diagnostics/vehicle_parts.py'),Path('white/geometry.py'),Path('white/scenery.py')]
    sources={str(p):digest(p) for p in files}
    result={}
    for clip in plan['clips']:
        name=clip['name']
        result[name]=replay(clip,args.out/name,plan['inputs'][name])
        print(name,sum(f['support'] for f in result[name]),flush=True)
    write(args.out/'report.json',dict(plan=digest(args.baseline/'plan.json'),files=sources,clips=result))
