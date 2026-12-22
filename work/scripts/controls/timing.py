"""Ablate early release only. Keep the original ledger entry if the new offer fails stale()."""
from replay import *
from pathlib import Path
import hashlib
isolate()
np.savez=compressed
source=ROOT/'runs/policy_before'
ref=verify(source)
assert ref['visual']
text=inspect.getsource(clean.run)
needle='        status.flat[f[why!=0]] = 7'
assert text.count(needle)==1
text=text.replace(needle,needle+"""
        # Base policy may already have removed some entries for independent reasons.
        # Those entries must remain removed. Do not read any previous output image.
        with np.load(file_at(source,t)) as record:
            before=record['removed']
        assert np.isin(before,old['removed']).all()
        contested=np.setdiff1d(old['removed'],before)
        assert np.isin(contested,f).all()
        declined=contested[np.isin(contested,f[why!=0])]
        status.flat[declined]=0
        old['removed']=old['removed'][~np.isin(old['removed'],declined)]
        trace.append([len(contested),len(declined)])
""")
clean.__dict__.update(source=source,trace=[])
exec(compile(text,'timing_only','exec'),clean.__dict__)
clean.run()
only_lateral()
new=verify(BASE/'lateral')
save(BASE/'lateral/switch.json',dict(mode='hold',edits=hashlib.sha256(text.encode()).hexdigest(),
       script=digest(Path(__file__)),launcher=digest(Path(__file__).with_name('timing.sh')),
       replay=digest(Path(__file__).with_name('replay.py')),trace=clean.trace,base=digest(source/'frozen.json'),
       result=digest(BASE/'lateral/frozen.json')))
print('PASS timing',BASE.name,np.sum(clean.trace,axis=0))
