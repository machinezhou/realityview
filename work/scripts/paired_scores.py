"""Paired source and target measurements. Evaluation only, after inputs were frozen."""
from pathlib import Path
import numpy as np
import cv2

from paired_common import OUT, N, SIZE, save, meta, digest
from paired_depth import geometry
from paired_volume import lookup_grid


def run():
    data = dict(np.load(OUT/'poses.npz'))
    maps,_ = geometry(data,2)
    lookup = lookup_grid(maps)
    y,x = np.mgrid[:294,:504]
    cos = 1/np.linalg.norm(np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(maps[0]['k']).T,axis=2)
    records = []
    names = ['pi2x1','pi2x3']
    manifests = [meta(OUT/name/'info.json') for name in names]
    for t in range(N):
        src = OUT/f'source_truth/{t:03d}.npz'
        assert digest(src)==meta(OUT/'labels.json')['frame_hashes'][t][0]
        with np.load(src) as raw:
            cls = raw['category'].ravel()[lookup]
            distance = raw['d'].ravel()[lookup]
        z = distance*cos
        good = (lookup>=0)&(distance>=.5)&(distance<80)
        values = []
        for name,m in zip(names,manifests):
            file = OUT/name/f'{t:03d}.npz'
            assert m['frames'][t]==digest(file)
            with np.load(file) as dep:
                estimated = dep['z'].astype('f')
                good &= (dep['confidence']>.1)&(estimated>.25)&(estimated<120)
                values.append(estimated)
        error = np.abs(np.stack(values)/np.maximum(z,.001)-1)
        stats = dict(t=t)
        for name,keep in [('all',good),('road',good&(cls==1)),('sedan',good&(cls==14)),
                          ('truck',good&(cls==15)),('vegetation',good&(cls==9))]:
            stats[name] = {'n':int(keep.sum()),'errors':error[:,keep].sum(1).tolist()}
        records.append(stats)
    result = {}
    for name in ['all','road','truck','sedan','vegetation']:
        size = sum(r[name]['n'] for r in records)
        mean = np.sum([r[name]['errors'] for r in records],0)/max(size,1)
        result[name] = dict(n=size,absrel=mean.tolist())
    save(OUT/'depth_accuracy.json',dict(order=names,summary=result,rows=records))
    print(result)


if __name__=='__main__':
    run()
