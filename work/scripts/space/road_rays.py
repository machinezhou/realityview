"""Check the analytic cube mapping against static source calibration at rounding ties."""
from pathlib import Path
import sys
from common import BASE, N, camera, isolate, file_at, digest, verify, freeze, np, meta, save
from paired_common import FACES, RIG, SIZE, k_matrix, pose
from paired_lenses import EXPOSURE, make_grid
from roadview import DEST, VIEWS, samples
from road_sight import VIEWSHED

CHECKED = BASE/'study/road_checked'
CAL = BASE/'study/road_calibration'


def pack():
    # Export only unreliable source indices, no pixels, times, poses or target records.
    rig = camera()
    sensors = meta(EXPOSURE/'rgb/sensors.json')
    specs = {name+'_'+f:sensors[name+'_'+f] for name in RIG for f in FACES}
    analytic = samples(rig)[1]
    uncertain = np.zeros(analytic.shape[:-1],bool)
    for j,groups in enumerate(make_grid(specs)):
        np.testing.assert_allclose(pose(specs[RIG[j]+'_forward']),rig['mounts'][j])
        for key,y,x,uv,factor in groups:
            spec = specs[key]
            k = k_matrix(*spec['wh'],spec['fov'])
            physical = (np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(k).T
                        @pose(spec)[:3,:3].T)/factor[:,None]
            uncertain[j,y,x] = np.linalg.norm(physical-analytic[j,y,x],axis=1)>1.e-5
    CAL.mkdir()
    table = CAL/'ties.npy'
    np.save(table,np.flatnonzero(uncertain).astype('i'))
    save(CAL/'index.json',dict(table=digest(table),count=int(uncertain.sum()),script=digest(Path(__file__)),
                               projection=digest(DEST/'frozen.json')))


def apply():
    isolate()
    verify(DEST)
    prior = verify(VIEWSHED)
    proof = meta(CAL/'index.json')
    assert proof['projection']==prior['projection']==digest(DEST/'frozen.json')
    assert proof['table']==digest(CAL/'ties.npy') and proof['script']==digest(Path(__file__))
    ambiguous = np.zeros(len(RIG)*SIZE*SIZE,bool)
    ambiguous[np.load(CAL/'ties.npy')] = True
    CHECKED.mkdir()
    removed = {b:0 for b in VIEWS}
    for t in range(N):
        out = {}
        with np.load(file_at(DEST,t)) as rec,np.load(file_at(VIEWSHED,t)) as mask:
            for b in VIEWS:
                i = rec[f'p{b}']
                ok = mask[str(b)]
                bad = ((i>=0)&ambiguous[i]&(rec[f'w{b}']>0)).any(axis=1)
                removed[b] += int((bad&ok).sum())
                out[str(b)] = ok&~bad
        np.savez(file_at(CHECKED,t),**out)
    freeze(CHECKED,projection=proof['projection'],parent=digest(VIEWSHED/'frozen.json'),
           calibration=digest(CAL/'index.json'),removed=removed,views=VIEWS)
    print('Excluded colour samples at ray rounding ties',removed)


if __name__=='__main__':
    assert sys.argv[1:] in (['pack'],['apply'])
    pack() if sys.argv[1]=='pack' else apply()
