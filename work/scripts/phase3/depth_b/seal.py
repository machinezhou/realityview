"""Seal both native streams before mounting evaluation data."""
import subprocess
from pathlib import Path
from paired_common import ROOT, meta, digest, save, verify_video

out = ROOT/'runs/phase3_B'
old = ROOT/'runs/phase3_8m'
receipt = ROOT/'reports/phase3/native.json'
assert digest(receipt) == meta(out/'baseline.json')['native']
result = {}
for route, a in meta(receipt)['routes'].items():
    here = out/route
    m = Path('native/model/measurements.json')
    assert digest(old/route/m) == a['measurements']
    prev, data = meta(old/route/m), meta(here/m)
    assert prev.keys() == data.keys()
    assert data['status'] == 'PASS' and data['no_source_video']
    assert data['args'] == [x.replace(str(old/route),str(here)) for x in prev['args']]
    for k in data.keys()-{'args','timelog','alpha_mean'}:
        assert data[k] == prev[k], k
    check = meta(here/'check/pass.json')
    assert check['status'] == 'PASS' and check['prompt'] == a['check']['prompt']
    assert check['script'] == digest(Path(__file__).with_name('prepare_b.py'))
    assert check['conditions'] == digest(here/'conditions.json')
    assert check['input_list'] == digest(here/'check/sha256.txt')
    subprocess.run(['sha256sum','--quiet','-c',here/'check/sha256.txt'],check=True)
    for field in ('alpha_mean','dynamic_mean'):
        assert abs(check[field]-data[field]) < 1e-6
    native = f'native/model/{route}_input/generated.mp4'
    result[route] = dict(native=verify_video(here/native),measures=digest(here/m),check=check,
                         rollout=data['result'],timelog=data['timelog'])
    assert result[route]['native'] != a['outputs'][native]
    print(route,result[route]['native'],data['result'])
save(out/'sealed.json',dict(script=digest(Path(__file__)),baseline=digest(out/'baseline.json'),routes=result))
