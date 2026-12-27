"""Unique training rows, not sampler repetitions. Estimate compressed V3 size in memory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path

import numpy as np

from rebuild.replay import KEYS, CONFIG_SHA, archive, checked, clips, digest
from rebuild.scene import survey_reader,SurveyClip


def count(c):
    folder = Path(c['dst'])
    labels = json.loads(checked(folder/'supervision.json',c['labels']))
    stats = np.zeros((3,4,8,3),'i8')
    totals = np.zeros(4,'i8')
    for t,row in enumerate(labels):
        sr = json.loads((folder/'input'/f'{t:03}.json').read_bytes())
        counts = row['pixels']
        totals += [counts[0],sum(counts[1:]),sum(counts[len(sr['actors']):]),len(sr['actors'])-1]
        for k,actor in enumerate(sr['actors'][1:],1):
            px = counts[k]
            x,y,_ = actor['bottom']
            r = actor['rotation']
            angle = np.arctan2(r[1][0],r[0][0])
            yaw = int(np.floor(angle*4/np.pi+.5))%8
            dist = int(np.searchsorted([8,20,40],np.hypot(x,y),side='right'))
            lateral = 0 if y>2 else 2 if y< -2 else 1
            stats[lateral,dist,yaw] += [px>0,px>500,px]
    return totals,stats


def zipped(arrays):
    raw = archive(arrays,True)
    with np.load(io.BytesIO(raw),allow_pickle=False) as f:
        for k,a in zip(KEYS,arrays,strict=True):
            assert f[k].tobytes()==a.tobytes()
    return len(raw)


def main(out,assets):
    cfg = [s for s in clips() if s['split']=='train']
    with ThreadPoolExecutor(max_workers=5) as pool:
        totals,stats = map(np.stack,zip(*pool.map(count,cfg)))
        assert int(totals[:,0].sum())==634582448 and int(totals[:,1].sum())==198040544
        np.savez(out/'counts.npz',totals=totals,stats=stats)
        reader = survey_reader(assets)
        tasks = {}
        for i,c in sorted(enumerate(cfg),key=lambda item:item[1]['map']):
            t = int(digest(c['name'].encode())[:8],16)%100
            arrays = reader.read(SurveyClip(c),t)
            tasks[i] = (t,pool.submit(zipped,arrays))
            if len(tasks)>8:
                # Bound the backlog even on slower CPUs.
                list(tasks.values())[-9][1].result()
        reader.close()
    size = [tasks[i][1].result() for i in range(len(cfg))]
    result = dict(config=CONFIG_SHA,geometry=str(assets),labels=['ego','scripted','missing','sr_actors'],
                  axes=['clip','left/centre/right','distance 0/8/20/40+ m','yaw 0..315 step 45',
                        'present / over 500 pixels / all pixels'],
                  totals=totals.sum(0).tolist(),summary=stats.sum((0,1,3)).tolist(),
                  bytes_mean=float(np.mean(size)),bytes_p95=float(np.percentile(size,95)),
                  sample=[[c['name'],tasks[i][0],size[i]] for i,c in enumerate(cfg)])
    with (out/'coverage.json').open('x') as f:
        json.dump(result,f)
    print('PASS',result['summary'],result['totals'],result['bytes_mean'],result['bytes_p95'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('assets',type=Path)
    a = p.parse_args()
    main(a.out,a.assets)
