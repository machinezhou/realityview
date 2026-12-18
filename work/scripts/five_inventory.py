"""Audit only independent training maps. Never count optimized twins."""
from pathlib import Path
import carla,json,hashlib
import numpy as np
c=carla.Client('127.0.0.1',2200,worker_threads=2)
c.set_timeout(120)
maps=c.get_available_maps()
print(maps,flush=True)
result=dict(version=c.get_server_version(),available=maps,towns={})
prior={}
for d in ('g3_smoke_v1','g3_train_increment_v1','g3_growth','g3_scale'):
    for n,split,town,i,_ in json.load(open('data/carla/'+d+'/manifest.json'))['scene_specs']:
        prior.setdefault(town,set()).add(i)
import sys
more='--config' in sys.argv
for town in (('Town15','Town12','Town11') if more else ('Town01','Town04','Town05','Town10HD','Town06','Town07')):
    if not any(p.endswith('/'+town) for p in maps):
        continue
    world=c.load_world(town)
    m=world.get_map()
    spawns=m.get_spawn_points()
    xy=np.array([(p.location.x,p.location.y) for p in spawns])
    used={i%len(xy) for i in prior.get(town,[])}
    eligible=[i for i in range(len(xy)) if i not in used]
    result['towns'][town]=dict(spawns=len(xy),available=len(eligible),lane_samples_50m=len(m.generate_waypoints(50)),
        junction_near=sum(any(w.is_junction for d in [18,28,38,48] for w in m.get_waypoint(spawns[i].location).next(d)) for i in eligible),
        xy_hash=hashlib.sha256(xy.tobytes()).hexdigest())
    print(town,result['towns'][town],flush=True)
    if more and len(eligible)>=40:break
p=Path('reports/g3_five')/('expanded.json' if 'Town06' in result['towns'] else 'initial.json')
if more:
    p=p.with_name('supplement.json')
p.write_text(json.dumps(result,indent=2)+'\n')
