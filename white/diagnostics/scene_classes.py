"""Audit SR categories and visible RT2 classes. No prediction, no camera labels."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from scenery import NAMES


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, expected=None):
    raw = path.read_bytes()
    if expected:
        assert hashlib.sha256(raw).hexdigest()==expected, path
    return json.loads(raw)


def counter():
    return dict(frames=0, ego=Counter(), others=Counter(), visible=Counter(), pixels=Counter())


def record(row,actors,static):
    assert len(static)==len(NAMES)-3 and len(actors)>=1
    row['frames']+=1
    row['ego'][actors[0]['category']]+=1
    row['others'].update(a['category'] for a in actors[1:])
    for kind,n in zip(NAMES[3:],static,strict=True):
        row['visible'][kind]+=int(n>0)
        row['pixels'][kind]+=int(n)


def simulation(config):
    splits=defaultdict(counter)
    maps={}
    assets=Counter()
    for clip in read(config)['clips']:
        root=Path(clip['dst'])
        audit=read(root/'audit.json',clip['audit'])
        inputs=read(root/'inputs.json',audit['inputs'])
        manifest=read(root/'manifest.json',audit['manifest'])
        assets[manifest['asset']]+=1
        assert manifest['static']==inputs['static_sha']
        key=inputs['static_sha']
        if key not in maps:
            layer=read(Path(inputs['static']),key)
            maps[key]=dict(town=layer['map'],forms=Counter(
                NAMES[e['semantic']]+'/'+e['form'] for e in layer['elements']))
        assert maps[key]['town']==clip['map']
        for f,g,time in zip(inputs['frames'],manifest['frames'],clip['times'],strict=True):
            sr=read(Path(f['sr']),f['sr_sha'])
            assert [sr['frame'],sr['ns']]==[g['frame'],g['ns']]==time
            record(splits[clip['split']],sr['actors'],g['static_pixels'])
    return dict(config=sha(config),clips=sum(assets.values()),assets=assets,maps=maps,splits=splits)


def public(root,baseline):
    result=counter()
    cfg=read(root/'sealed.json',read(baseline)['sealed'])
    for t,ns in enumerate(cfg['times']):
        name=f'{t:03}.json'
        sr=read(root/name,cfg['files'][name])
        assert sr['ns']==ns and sr['frame']==t
        data=root/f'{t:03}.npz'
        assert sha(data)==cfg['files'][data.name]
        with np.load(data) as db:
            static=np.bincount(db['semantic'].ravel(),minlength=len(NAMES))[3:]
        record(result,sr['actors'],static)
    return dict(sealed=sha(root/'sealed.json'),counts=result)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('--config',type=Path)
    ap.add_argument('--observed',type=Path)
    args=ap.parse_args()
    assert bool(args.config)!=bool(args.observed)
    assert read(args.out/'execution.json')['kind']=='setup'
    if args.config:
        summary=simulation(args.config)
    else:
        from diagnostics.real24_camera import local
        args.out, observed = local(args.out),local(args.observed)
        summary={key:public(local(observed.parent/key/'road08'),local(observed/(key+'.json')))
                 for key in ('park14','park19')}
    with (args.out/'classes.json').open('x') as f:
        json.dump(dict(summary=summary,source=sha(Path(__file__)),scenery=sha(Path('white/scenery.py'))),f,indent=2)
