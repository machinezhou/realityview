"""Seal all four outputs. The only changed inference field is dynamic_mean."""
from pathlib import Path
import subprocess
from paired_common import ROOT, digest, meta, save, verify_video

base=ROOT/'runs/phase3_C'
pre=meta(base/'inputs.json')
assert pre['baseline']==digest(base/'baseline.json')
assert meta(base/'baseline.json')['B']==digest(ROOT/'reports/phase3/depth_b.json')
assert meta(base/'baseline.json')['native']==digest(ROOT/'reports/phase3/native.json')
result={}
for route,groups in pre['routes'].items():
    result[route]={}
    for tag,check in groups.items():
        dest=ROOT/'runs'/('phase3_'+tag)/route
        old=ROOT/'runs'/check['source']/route
        receipt='native' if tag=='C1' else 'depth_b'
        origin=meta(ROOT/f'reports/phase3/{receipt}.json')['routes'][route]
        assert check==meta(dest/'check/pass.json')
        assert check['script']==digest(Path(__file__).with_name('prepare.py'))
        assert check['input_list']==digest(dest/'check/sha256.txt')
        subprocess.run(['sha256sum','--quiet','-c',dest/'check/sha256.txt'],check=True)
        m='native/model/measurements.json'
        assert digest(old/m)==origin['measurements']
        a,b=meta(old/m),meta(dest/m)
        assert a.keys()==b.keys() and b['status']=='PASS'
        for k in a.keys()-{'args','dynamic_mean','timelog'}:
            assert a[k]==b[k],k
        assert b['args']==[x.replace(str(old),str(dest)) for x in a['args']]
        assert b['dynamic_mean']==0<a['dynamic_mean'] and abs(b['alpha_mean']-check['alpha_mean'])<1e-6
        assert b['no_source_video'] and not any(b['result']['reference_indices'])
        video=f'native/model/{route}_input/generated.mp4'
        parent=origin['outputs'][video] if tag=='C1' else origin['hashes']['native']
        assert parent==digest(old/video)
        result[route][tag]=dict(native=verify_video(dest/video),parent=parent,measurement=digest(dest/m),
            alpha_mean=b['alpha_mean'],dynamic_mean=b['dynamic_mean'],rollout=b['result'],timelog=b['timelog'])
        print(route,tag,result[route][tag]['native'],flush=True)
save(base/'sealed.json',dict(inputs=digest(base/'inputs.json'),routes=result,script=digest(Path(__file__))))
