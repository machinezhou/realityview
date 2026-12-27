"""Input-only stage 2.7 clips. Target pixels, depth and instance codes stay outside."""
from functools import lru_cache
from pathlib import Path
import json

import numpy as np

from geometry import FLIP,OPT
from rebuild.codec import decode_rgb
from rebuild.replay import checked,clips,require
from rebuild.scene import SurveyClip

ASSETS = Path('runs/s26pack05')


@lru_cache(maxsize=4)
def template(town):
    require(town in ('Town01','Town02','Town03','Town04'),town)
    ref=SurveyClip(next(v for v in clips() if v['map']==town))
    require(not ref.hidden,town)
    return ref


def verify(rig):
    ref=template(rig['map'])
    require(rig['template']==ref.spec['name'] and rig['rig']==ref.rig['rig'],'rig')
    require(rig['version']==ref.rig['version'] and rig['size']==ref.rig['size'],'vehicle')
    np.testing.assert_allclose(rig['base'],ref.rig['base'],atol=.00001,rtol=0)
    for name,(matrix,attrs) in ref.rig['sensors'].items():
        if name.startswith('witness') or name not in rig['sensors']:
            continue
        m,a=rig['sensors'][name]
        np.testing.assert_allclose(m,matrix,atol=.00001,rtol=0)
        for key in ('image_size_x','image_size_y','fov'):
            require(float(a[key])==float(attrs[key]),(key,name))
    require(len([k for k in rig['sensors'] if not k.startswith('witness')])==23,'sensors')
    return ref


class ExpandedClip:
    def __init__(self,spec):
        self.spec=spec
        self.src=Path(spec['src'])
        self.root=Path(spec['dst']).resolve(strict=True)
        meta=json.loads(checked(self.root/'inputs.json',spec['input_sha']))
        self.frames=meta['frames']
        self.rig=json.loads(checked(self.src/'rig.json',meta['rig']))
        self.ref=verify(self.rig)
        self.resource=self.ref.resource
        self.manifest=self.ref.manifest
        self.scene_key=self.ref.scene_key
        self.hidden=[]
        self.camera=self.ref.camera
        require(spec['map']==self.rig['map'] and spec['split']==self.rig['split'],'split')
        require(meta['template']==self.ref.spec['audit'] and len(self.frames)==100,'template')
        require(spec['times']==[[r['frame'],r['ns']] for r in self.frames],'times')

    def snapshot(self,t):
        row=self.frames[t]
        sr=json.loads(checked(self.root/'input'/f'{t:03}.json',row['sr_sha']))
        require([sr['frame'],sr['ns']]==self.spec['times'][t],'frame')
        return sr,OPT@np.linalg.inv(sr['ego']@self.camera)

    def fish(self,t):
        return decode_rgb((self.src/f'{t:03}_fish.png').read_bytes(),(4,640,640,3),self.frames[t]['fish'])

    def inputs(self,reader,t):
        sr,_=self.snapshot(t)
        signal=[float(v or 0) for v in sr['ego_lights']]+sr['ego_valid']
        require(signal==self.spec['signals'][t],'ego lamp validity')
        z,n,c,k,m,a=reader.read(self,t)
        return (self.fish(t),z,n[...,:3],c.astype('u1'),k.astype('i4'),m,a,np.array(signal,'f4'))
