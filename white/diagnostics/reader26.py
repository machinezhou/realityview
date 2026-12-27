"""End-to-end input check in white_fit. No network, target or optimizer access."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from rebuild.reader import FrameReader, model_tuple

NAMES = ('avenue','t1r25_missing','follow','city','t4r17','side4p068','side4p059','m5r00')


def fingerprint(frame):
    h = hashlib.sha256()
    for x in frame:
        h.update(np.ascontiguousarray(x).data)
    return h.hexdigest()


def test(assets,reference,upgrade=False):
    if upgrade and not reference:
        raise ValueError('A map upgrade needs a previous reader baseline')
    cfg = json.loads(Path('runs/m25train01/config.json').read_bytes())
    specs = {c['name']:c for c in cfg['clips']}
    values = {}
    samples = {}
    for version in ('legacy',str(assets)):
        times = []
        with FrameReader(version) as reader:
            for name in NAMES:
                s = specs[name]
                partial = {}
                for t in (0,1,55,56,57,58,2,56):
                    start = time.monotonic()
                    frame = reader.read(name,t)
                    if t in (1,57,58):
                        times.append(time.monotonic()-start)
                    fish,z,n,c,k,m,a,signal = frame
                    assert np.isfinite(z).all() and np.isfinite(n).all() and np.isfinite(m).all()
                    assert np.array_equal(z>0,c>0) and np.array_equal(z>0,(a[:,:,3]&1)>0)
                    assert not t==0 or not (a[:,:,3]&2).any()
                    assert np.array_equal(model_tuple(frame)[3]==2,c==2)
                    if version=='legacy' and not reference:
                        from fit_data import model_input
                        old = model_input(Path(s['src']),Path(s['dst'])/'input',t,s['signals'][t])
                        assert all(x.dtype==y.dtype and np.array_equal(x,y) for x,y in zip(frame,old,strict=True))
                    if reference and s['split']=='train':
                        assert not (Path(s['dst'])/'input'/f'{t:03}.npz').exists()
                    sha = fingerprint(frame)
                    assert partial.setdefault(t,sha)==sha,(name,t)
                values[version+'/'+name] = partial
            window = reader.window(NAMES[-1],55,4)
            assert window[0].shape==(4,4,640,640,3) and window[1].shape==(4,720,1280)
        samples[version] = float(np.median(times))
    if reference:
        baseline = json.loads(reference.read_bytes())['values']
        result = json.loads(json.dumps(values))
        if upgrade:
            for name in NAMES:
                assert result['legacy/'+name]==baseline['legacy/'+name]
        else:
            assert result==baseline
    return dict(status='PASS',values=values,median_contiguous_s=samples,
                reader=hashlib.sha256(Path('white/rebuild/reader.py').read_bytes()).hexdigest())


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('assets',type=Path)
    p.add_argument('--reference',type=Path)
    p.add_argument('--upgrade',action='store_true',help='Only the new map version changes')
    a = p.parse_args()
    result = test(a.assets,a.reference,a.upgrade)
    with (a.out/'comparison.json').open('x') as f:
        json.dump(result,f,indent=2)
    print('PASS',result['median_contiguous_s'])
