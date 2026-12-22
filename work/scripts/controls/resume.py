"""One recovery after a terminated shell, preserving unsealed candidates and all frozen inputs."""
from replay import *
import environment
isolate()
np.savez=compressed
rec=meta(BASE/'study/native5/frozen.json')
assert rec['arm'] in ('skygt','skyfill') and rec['code44']['replay.py']==digest(Path(__file__).with_name('replay.py'))
assert not (environment.CAND/'frozen.json').exists()
assert not (BASE/'legacy/complete.json').exists()
environment.check_sources()
for k in ('roadview','road_sight','road_roof','road_valid','road_checked'):
    verify(BASE/'study'/k)
environment.CAND.rename(BASE/'study/env_candidates_interrupted')
legacy.prepare=lambda:None
legacy.main()
for fn in (scene.run,policy.run,clean.run,only_lateral):
    fn()
verify(BASE/'lateral')
print('PASS resumed',BASE.name)
