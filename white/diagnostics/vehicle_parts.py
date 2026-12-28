"""Label mesh triangles for a diagnostic rerender only. No labels enter inference."""
import argparse
from pathlib import Path
import json
import struct

import numpy as np
from PIL import Image

from collect24 import digest, read, write
from geometry import ASSET, Renderer, sedan, snapshot

WHEELS = ('Wheel_FL','Wheel_FR','Wheel_RL','Wheel_RR')


def parts(size):
    # Keep the production vertex positions and ordering, replace only the debug attribute.
    draw = sedan(size)
    with ASSET.open('rb') as stream:
        stream.seek(12)
        doc = json.loads(stream.read(struct.unpack('<I4x',stream.read(8))[0]))
    pos = 0
    for node in doc['nodes']:
        name = node['name']
        if name=='Steering_Wheel':
            continue
        for primitive in doc['meshes'][node['mesh']]['primitives']:
            mat = doc['materials'][primitive['material']]['name']
            n = doc['accessors'][primitive['indices']]['count']
            key = (1+WHEELS.index(name)) if name in WHEELS else (5 if mat=='Glass' else 6)
            draw[pos:pos+n,3] = key
            pos += n
    assert pos==len(draw)
    return draw


def check(run,out):
    assert read(out/'execution.json')['kind']=='setup'
    plan = read(run/'plan.json')
    clip = next(c for c in plan['clips'] if c['name']=='side4p059')
    dst,src = Path(clip['dst']),Path(clip['src'])
    rig = read(src.parent/'rig.json')
    assert digest(dst/'inputs.json')==plan['inputs'][clip['name']]
    assert digest(dst/'manifest.json')==read(dst/'audit.json')['manifest']
    info = read(dst/'manifest.json')
    assert digest(ASSET)==info['asset'] and digest(src.parent/'rig.json')==info['rig']
    assert read(src.parent/'markings.json')['method']=='OpenDRIVE'
    renderer = Renderer(rig,read(src.parent/'roads.json'),layer=read(dst/'input/static.json'))
    for a in rig['fleet']:
        buf = renderer.ctx.buffer(parts(a['size']).tobytes())
        renderer.vehicles[tuple(a['size'])] = renderer.ctx.simple_vertex_array(renderer.program,buf,'vertex')
    rows = {}
    for i in range(56,60):
        name = f'{i:03}'
        sr = read(dst/'input'/(name+'.json'))
        assert digest(dst/'input'/(name+'.json'))==read(dst/'inputs.json')['frames'][i]['sr_sha']
        assert digest(src/(name+'.json'))==info['frames'][i]['source']
        _,_,view = snapshot(read(src/(name+'.json')),rig)
        z,n,c,ids,_,attr = renderer.draw(sr,view)
        vehicle = ids==3
        assert digest(dst/'input'/(name+'.npz'))==info['frames'][i]['geometry']
        with np.load(dst/'input'/(name+'.npz')) as raw:
            assert np.array_equal(ids,raw['instance']) and np.array_equal(z,raw['z'])
            assert np.array_equal(n,raw['normal']) and np.array_equal(c,raw['semantic'])
            assert not np.any(raw['attributes'][vehicle,1:3])
        code = attr[:,:,0]*vehicle
        row = {k:int((code==i).sum()) for i,k in enumerate((*WHEELS,'glass','rest'),1)}
        if i==56:
            row['point'] = int(code[532,892])
            palette = np.array([[8,15,28],[251,192,83],[251,192,83],[251,192,83],[251,192,83],
                                [112,223,211],[79,104,141]],np.uint8)
            Image.fromarray(palette[code]).save(out/'parts.webp',lossless=True)
        rows[name] = row
    write(out/'parts.json',dict(asset=info['asset'],source=digest(Path(__file__)),frames=rows,
        renderer=digest(Path('white/geometry.py')),image=digest(out/'parts.webp'),
        verified=['z','normal','semantic','instance'],input=digest(dst/'inputs.json')))


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('run',type=Path)
    ap.add_argument('out',type=Path)
    p=ap.parse_args()
    check(p.run,p.out)
