"""Offline shape control: change only parked proxies, never supply synthetic lamp evidence."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from diagnostics import outdoor24_render
from diagnostics.real24_camera import local,read,save,sha
from geometry import sedan


def generic_car(size):
    vertices=sedan(size)
    vertices[:,3]=0.
    return vertices


def control(obs,scene,base,out):
    original=read(base/'sealed.json')
    assert sha(obs/'observations.json')==original['observations']
    assert sha(scene/'scene.json')==original['scene']
    for key,digest in original['sources'].items():
        assert sha(Path(key))==digest
    # This process renders a separate diagnostic clip. Do not change the renderer on disk.
    with patch.object(outdoor24_render,'parked_mesh',generic_car):
        outdoor24_render.render(obs,out,scene)
    test=read(out/'sealed.json')
    for key in ('times','rig','reset','calibration','anchors','scene','observations','follow','sources'):
        assert original[key]==test[key]
    for name,digest in original['files'].items():
        if not name.endswith('.npz'):
            assert digest==test['files'][name]
    rows=[]
    for t in range(len(test['times'])):
        name=f'{t:03}.npz'
        assert sha(base/name)==original['files'][name]
        with np.load(base/name) as a,np.load(out/name) as b:
            first=(a['instance']>1)&(a['semantic']==2)
            second=(b['instance']>1)&(b['semantic']==2)
            assert not b['attributes'][:,:,0][second].any()
            outside=~(first|second)
            for key in ('z','normal','semantic','instance'):
                assert np.array_equal(a[key][outside],b[key][outside])
            rows.append(dict(t=t,original=int(first.sum()),proxy=int(second.sum()),
                             common=int((first&second).sum())))
    save(out/'control.json',dict(source=sha(Path(__file__)),base=sha(base/'sealed.json'),
         input=sha(out/'sealed.json'),rows=rows,description='Parked geometry only. Generic sedan. Lamp tags zero.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('obs','scene','base','out'):
        parser.add_argument(key)
    args=parser.parse_args()
    control(local(args.obs),local(args.scene),local(args.base),local(args.out))
