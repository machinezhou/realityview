"""Prepare full simulator parking geometry without accessing the evaluation images."""
import argparse
from pathlib import Path

import numpy as np

from diagnostics.real24_camera import local,read,save,sha
from pair import build


def prepare(src, out):
    assert read(src/'execution.json')['exit_code']==0
    assert read(out/'execution.json')['kind']=='setup'
    rig=read(src/'rig.json')
    assert rig['map']=='Town04' and rig['split']=='diagnostic'
    names=('parked','empty_slot')
    rows=[]
    for i in range(100):
        a,b=[read(src/key/f'{i:03}.json') for key in names]
        assert a['ids'][:-1]==b['ids'] and len(a['ids'])==len(rig['fleet'])
        np.testing.assert_allclose(a['poses'][:-1],b['poses'],atol=.0002,rtol=0)
        for x in [a,b]:
            assert all(abs(t-x['ns'])<1000 for t in x['exposure_ns'])
        rows.append([a['frame'],b['frame']])
    sources={str(p):sha(p) for p in [Path(__file__),Path('white/geometry.py'),Path('white/pair.py'),
             Path('white/scenery.py'),src/'plan.json',src/'rig.json',src/'surface.json']}
    seals={}
    for key in names:
        cap=read(src/key/'capture.json')
        assert len(cap)==100
        for t,rec in enumerate(cap):
            for suffix in ('.json','_fish.npy','_ego2.json'):
                name=f'{t:03}'+suffix
                assert sha(src/key/name)==rec['files'][name]
        dst=out/key
        dst.mkdir()
        build(src/key,dst,rig,src/'inventory.json',compressed=True)
        records=[]
        for t,row in enumerate(read(dst/'manifest.json')['frames']):
            sr=read(dst/'input'/f'{t:03}.json')
            assert sr['ns']==row['ns'] and row['frame']==cap[t]['frame']
            assert sr['ego_valid']==[x is not None for x in sr['ego_lights']]
            records.append(dict(time=row['ns'],signal=[float(x or 0) for x in sr['ego_lights']]+sr['ego_valid'],
                          geometry=row['geometry'],fish=cap[t]['files'][f'{t:03}_fish.npy']))
        seals[key]=dict(frames=records,manifest=sha(dst/'manifest.json'),capture=sha(src/key/'capture.json'))
    assert all(sha(Path(k))==v for k,v in sources.items())
    save(out/'inputs.json',dict(sources=sources,clips=seals,rig=rig['rig'],pairs=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('capture')
    p.add_argument('out')
    args=p.parse_args()
    prepare(local(args.capture),local(args.out))
