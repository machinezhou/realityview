"""Frozen G3 diagnostic paths. All nine outputs share the same val order."""
from pathlib import Path
from continuity_metrics import read
import numpy as np

O=Path('reports/g3_diagnostic')
R=Path('runs/diag_eval')
config=read('work/configs/g3_diagnostic.json')
seeds=config['seeds']
meta=read('runs/five_replay/result.json')
names=meta['names']
assert meta['status']=='PASS' and len(set(names))==20 and seeds==meta['seeds']
assert meta['starts']==[0,14,28,42,50]
sources={'full':'temporal_replay/A','A18':'five_replay/A','B18':'five_replay/B'}
for job,arms in config['jobs'].items():
    sources.update({k:f'diag_{job}/{k}' for k in arms})
masks=['full','front','noLeft','noRight','noRear']
points=['full','A13','A18','B13','B18']

def source(k,n,s):
    assert n in names and s in seeds
    return Path('runs')/f'{sources[k]}_{s}_{n}.npz'

def windows(k,n,s):
    with np.load(source(k,n,s)) as f:
        w=f['windows']
    assert w.dtype==np.uint8 and w.shape==(5,14,256,384,3)
    return w
