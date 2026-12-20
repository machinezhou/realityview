"""Read-only event audit for the last recovery layer. Confirm which source object was used."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import common
from common import BASE,cv,np,N,file_at,verify,meta,digest,save
from paired_common import decode_z,decode_id,verify_video
from paired_lenses import make_grid
from recover_replay import RESULT,REPLAY

common.CAM = BASE/'camera'
raw = BASE.parent/sys.argv[1]/'raw'
folder = BASE/'review'
audit = meta(folder/'audit.json')
start = audit['start']
verify(RESULT)
assert digest(REPLAY/'audit.json')==audit['replay']
assert verify_video(folder/'compare.mp4')==audit['hashes']['compare']
actors = {k:v for k,v in zip(audit['actors'],('ego','lead','truck','oncoming')) if k is not None}
maps = make_grid(meta(common.CAM/'rgb/sensors.json'))
face = np.full((4,768,768),-1,'i')
uv = np.zeros((4,768,768,2),'i')
names = []
for j,group in enumerate(maps):
    for key,y,x,coords,_ in group:
        face[j,y,x] = len(names)
        uv[j,y,x] = coords
        names.append(key)
requests = defaultdict(list)
for t in range(N):
    if not audit['frames'][t]['added_vehicle_through']:
        continue
    with np.load(file_at(RESULT,t)) as a,np.load(file_at(raw/'instance_segmentation',t+start)) as b, \
         np.load(file_at(raw/'depth',t+start)) as c:
        flat = a['flat']
        instance,tag = decode_id(b['mid'])
        z = decode_z(c['mid']).flat[flat]
        who = instance.flat[flat]
        hit = (np.isin(who,[k for k in actors if actors[k]!='ego'])&np.isin(tag.flat[flat],[14,15])&
               (a['z']>z+.15+.01*z))
        assert hit.sum()==audit['frames'][t]['added_vehicle_through']
        for i in np.flatnonzero(hit):
            key = a['owner'][i]
            f = face.flat[key]
            assert f>=0
            x,y = uv.reshape(-1,2)[key]
            dt = int(a['age'][i])
            requests[t-dt,names[f]].append((t,actors[who[i]],x,y))
counts = Counter()
times = Counter()
ages = Counter()
for (s,key),rows in requests.items():
    with np.load(file_at(raw/'instance_segmentation',s+start)) as a:
        src,cat = decode_id(a[key])
    for t,target,x,y in rows:
        counts[f'{target}/source_class_{cat[y,x]}/same_object_{actors.get(src[y,x])==target}'] += 1
        times[t] += 1
        ages[t-s] += 1
assert sum(counts.values())==audit['total']['added_vehicle_through']
save(folder/'events.json',dict(audit=digest(folder/'audit.json'),code=digest(Path(__file__)),
                              added_behind=counts,frames=times,ages=ages))
print('Deep additions behind other vehicles',counts,sorted(times.items()),ages)
