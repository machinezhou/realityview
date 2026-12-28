"""Publish the mesh groups, wheel intervention and evaluation-only distance masks."""
from pathlib import Path
import argparse
import shutil

import numpy as np

from diagnostics.scene_views import SIM, catalogue, read, save, sha


def export(scene,vehicle,pairs,geometry,response,out):
    data = read(vehicle/'parts.json')
    stats = read(pairs/'report.json')
    raw = read(scene/'report.json')
    assert all(read(folder/'execution.json')['exit_code']==0 for folder in (scene,vehicle,pairs,geometry,response))
    assert data['source']==sha(Path('white/diagnostics/vehicle_parts.py'))
    assert data['renderer']==sha(Path('white/geometry.py'))
    assert data['image']==sha(vehicle/'parts.webp')
    assert data['input']==read(scene/'plan.json')['inputs'][SIM]
    assert stats['plan']==sha(pairs/'plan.json') and stats['counts']==sha(pairs/'pairs.npz')
    assert read(pairs/'plan.json')['baseline']==sha(scene/'report.json')
    assert read(pairs/'plan.json')['source']==sha(Path('white/diagnostics/distance_pairs.py'))
    assert sha(scene/'validation.npy')==raw['artifacts']['validation.npy']
    wheels=read(response/'report.json')
    plan=read(response/'plan.json')
    assert wheels['plan']==sha(response/'plan.json')
    assert plan['baseline']==raw['plan'] and plan['updates']==0
    assert plan['patches']==sha(geometry/'report.json')
    assert plan['source']==sha(Path('white/diagnostics/wheel_response.py'))
    # The original run can record an absolute __file__. Publish repository paths only.
    root = Path(__file__).resolve().parents[2]
    sources = {}
    for name, expected in read(geometry/'report.json')['files'].items():
        path = Path(name).resolve()
        key = path.relative_to(root).as_posix()
        assert key not in sources and sha(path)==expected
        sources[key] = expected
    assert all(sha(response/name)==v for name,v in wheels['artifacts'].items())
    info=read(response/'example.json')
    wheel=data['frames']['056']
    assert info['changed'] and info['wheel']['pixels']==wheel['Wheel_FL']+wheel['Wheel_RL']
    info['clips']={k:row['totals'] for k,row in wheels['clips'].items()}
    info.update(plan=plan,geometry=sources,report=sha(response/'report.json'))
    out.mkdir()
    for name in ['without.webp','geometry.webp','delta.webp']:
        shutil.copyfile(response/name,out/name)
    shutil.copyfile(vehicle/'parts.webp',out/'parts.webp')
    t = 56
    disk = np.load('runs/sideVal01/validation_14.npy',mmap_mode='r')
    results = np.load(scene/'validation.npy',mmap_mode='r')
    assert np.array_equal(results[0],disk[:,:,2560:])
    save(out,'truth',disk[0,:,:1280])
    save(out,'prediction',results[0,0])
    clip = next(c for c in read(scene/'plan.json')['clips'] if c['name']=='validation')
    path = Path('runs/trace_depth01/validation/056.npz')
    assert sha(path)==raw['clips']['validation']['depth'][t]
    with np.load(path) as db:
        z = db['target'].astype('f4')*.01
    with np.load(Path(clip['dst'])/'056.npz') as f:
        sem = f['semantic']
    y,x = np.mgrid[:720,:1280].astype('f4')+.5
    focal = 640/np.tan(np.deg2rad(55))
    a = np.deg2rad(21)
    depth = np.hypot(z*(np.cos(a)-(y-360)*np.sin(a)/focal)-8,z*(640-x)/focal)
    snapshot = {}
    with np.load(pairs/'pairs.npz') as measurements:
        for kind,code in [('building',3),('marking',24),('vegetation',9)]:
            counts = measurements['validation_'+kind][t]
            assert (counts[:,0]>=100).all()
            snapshot[kind]=(counts[:,2]/counts[:,1]).tolist()
            color=np.zeros((720,1280,3),np.uint8)
            for (lo,hi),ink in zip([(0,15),(30,60)],[[94,229,203],[255,196,96]]):
                color[(sem==code)&(depth>=lo)&(depth<hi)&(z>0)&(z<655.35)] = ink
            save(out,kind,color)
    catalogue(out,'RV_CASES',dict(parts=data,wheels=info,example=snapshot,results=stats['results']['combined'],
                 generator=sha(Path(__file__)),baseline=read(scene/'plan.json')['source'],
                 proof=sha(pairs/'report.json'),source=read(pairs/'plan.json')['source'],
                 archived=sha(scene/'report.json'),counts=stats['counts']))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for key in ('scene','vehicle','pairs','geometry','response','out'):
        ap.add_argument(key,type=Path)
    export(*vars(ap.parse_args()).values())
