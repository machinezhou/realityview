"""Deterministic low-grade training sample, independent of model outputs."""
from pathlib import Path
import hashlib, json
from collections import Counter
import numpy as np

root = Path(__file__).resolve().parents[2]
data = root/'data/carla/g3_five'
f = json.loads((root/'reports/g3_five/freeze.json').read_text())
v = json.loads((root/'reports/g3_scale/freeze.json').read_text())
candidates = {}
for n, route in f['routes'].items():
    path = data/n/'tracks.npy'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == route['tracks']
    p = np.load(path)[:41,0].astype(float)
    delta = p[5:] - p[:-5]
    distance = np.linalg.norm(delta[:,:2], axis=1)
    grade = float(np.max(np.abs(np.degrees(np.arctan2(delta[:,2],distance)))))
    dz = float(np.ptp(p[:,2]))
    if distance.min()>.3 and grade<1 and dz<.25:
        candidates[n] = dict(grade=grade, dz=dz, town=route['town'], tags=route['tags'])
chosen = {}
towns = Counter()
for tag in ['cross','turn','pass','straight','multi','turn','junction','extra']*4:
    options = [n for n,r in candidates.items() if n not in chosen and tag in r['tags']]
    key = lambda n: (towns[candidates[n]['town']],hashlib.sha256(('1234'+n).encode()).hexdigest())
    name = min(options,key=key)
    chosen[name] = candidates[name]
    towns[chosen[name]['town']] += 1
val = sorted(k for k,r in v['routes'].items() if r['split']=='val')
pick = [f'val_scale{i:03}' for i in [1,3,5,8,11,21]]
assert len(val)==20 and set(pick)<=set(val) and len(chosen)==32
assert set(towns).isdisjoint(v['routes'][n]['town'] for n in val)
plan = dict(train=chosen,eligible=len(candidates),select=pick,confirm=sorted(set(val)-set(pick)),
            train_manifest=f['manifest'],val_manifest=v['manifest'])
(root/'reports/av32/plan.json').write_text(json.dumps(plan,indent=2)+'\n')
print(len(candidates),towns,Counter(t for r in chosen.values() for t in r['tags']),max(r['grade'] for r in chosen.values()))
