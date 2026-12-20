"""Evaluation only. Register the independent 8 m replay to frozen source frames."""
from collections import Counter
import json
from pathlib import Path

from common import BASE, ROOT, N, np, cv, camera, digest, file_at, save, meta, verify
from environment import CAND, setup_view, check_sources, rig_table
from env_fusion import FUSED
from env_history import HIST
from env_body import sources, OLD, ADD as PRIOR
from env_shift_project import ADD, STATIC, TEXTURE, COLUMNS
from paired_common import OUT, UE_TO_FLU, decode_z, decode_id, pose, k_matrix, verify_video

TARGET = BASE/'truth_8m'
REVIEW = BASE/'review/visibility_8m'
OLD_DIR = BASE/'review/shift_8m'
CAUSES = ('absent','ego','contradiction','motion','weak','change','sight','texture')


def holes(t, audit):
    with np.load(file_at(CAND,t)) as orig, np.load(file_at(FUSED,t)) as fu, \
         np.load(file_at(STATIC,t)) as final, np.load(file_at(TEXTURE,t)) as tc, \
         np.load(file_at(COLUMNS,t)) as cols, np.load(file_at(ADD,t)) as add, \
         np.load(file_at(PRIOR,t)) as pr, np.load(file_at(HIST,t)) as hist:
        f = orig['f8']
        mask = np.zeros((480,832),'uint8')
        mask.flat[f] = 1
        mask.flat[tc['flat']] = 0
        mask.flat[cols['flat']] = 0
        assert len(add['blocked'])==0 and mask.sum()==audit['frames'][t]['impact']['unknown']
        ref = np.zeros_like(mask)
        ref.flat[f] = 1
        for z in (sources(OLD,t)['flat'],pr['flat'],add['flat']):
            ref.flat[z] = 0
        np.testing.assert_array_equal(ref,mask)
        _,lab,st,_ = cv.connectedComponentsWithStats(mask,connectivity=8)
        sm = (st[lab.flat[f],cv.CC_STAT_AREA]<=64)&(mask.flat[f]>0)
        mode,decision = fu['decision'][:,:2].T
        why = final['why']
        ids,z = orig['id8'],orig['z8']
        age = np.zeros_like(mode)
        i = hist['i']
        take = mode[i]==5
        ids[i[take]],age[i[take]],z[i[take]] = [hist[k][take] for k in ('ids','age','z')]
        ids[mode==6] = orig['sky8'][mode==6]
        sky = hist['sky']
        take = mode[sky]==6
        ids[sky[take]],age[sky[take]] = hist['sid'][take],hist['sage'][take]
        assert np.all((ids[sm&(mode>0)]>=0)&(ids[sm&(mode>0)]<4*768**2))
        reason = np.stack([mode==0,decision==-1,decision==-4,decision==-5,
                           (why==0)&np.isin(decision,[-2,-3]),why==-6,why==-7,why>0])
        assert (reason[:,sm].sum(0)==1).all()
        return mask,dict(f=f[sm],block=lab.flat[f[sm]],mode=mode[sm],cause=reason[:,sm].argmax(0).astype('B'),
                         owner=ids[sm],age=age[sm],proposal=z[sm])


def align(a,vec,rig,target,mask,z,obj,cat):
    # Use already coloured pixels only. Hold all missing pixels out of instance association.
    # Vote separately on even and odd frames to reject unstable assignments.
    d = a['d'][:,::3,::3]
    j,y,x = np.where((d>.25)&(d<175))
    p = vec[j,y*3,x*3]*d[j,y,x,None]+rig['mounts'][j,:3,3]
    w = (p-target[:3,3])@target[:3,:3]@rig['mid_k'].T
    u,v = np.rint(w[:,:2]/np.maximum(w[:,2:],.1)).astype('i').T
    keep = (w[:,2]>.25)&(u>=0)&(u<832)&(v>=0)&(v<480)
    u,v = u[keep],v[keep]
    src = j[keep],y[keep]*3,x[keep]*3
    tag = a['category'][src]
    same = (mask[v,u]==0)&(cat[v,u]==tag)&(abs(w[keep,2]-z[v,u])<.025+.002*z[v,u])
    keys = tag.astype(np.int64)*2**32+obj[v,u].astype(np.int64)*65536+a['instance'][src]
    counts = np.unique(keys[same],return_counts=True)
    return Counter(dict(zip(*[a.tolist() for a in counts])))


def mappings(counts):
    votes = []
    for c in counts:
        left,right = Counter(),Counter()
        for key,num in c.items():
            left[key>>16] += num
            right[(key>>32,key%65536)] += num
        votes.append({k:(v,round(v/left[k>>16],5),round(v/right[(k>>32,k%65536)],5))
                      for k,v in c.items()})
    return [dict(tag=k>>32,replay=(k>>16)%65536,source=k%65536,even=votes[0][k],odd=votes[1][k])
            for k in sorted(votes[0].keys()&votes[1].keys())
            if all(v[k][0]>=5 and min(v[k][1:])>=.90 for v in votes)]


def trace():
    a = [json.loads(l) for l in (TARGET/'trace.jsonl').read_text().splitlines()]
    assert [b['t'] for b in a]==list(range(N))
    np.testing.assert_allclose(np.diff([b['seconds'] for b in a]),.1,rtol=0,atol=1e-6)
    return a


def register():
    before = meta(TARGET/'before.json')
    for name,sha in before.items():
        assert digest(ROOT/name)==sha
    audit = meta(OLD_DIR/'audit.json')
    assert verify_video(OLD_DIR/'after.mp4')==audit['films']['after']
    for folder in (CAND,FUSED,HIST,PRIOR,STATIC,TEXTURE,COLUMNS,ADD,*OLD):
        verify(folder)
    rig = camera()
    vec,_ = rig_table(rig)
    target = setup_view(rig,8)
    for s in meta(TARGET/'sensors.json').values():
        np.testing.assert_allclose(pose(s),target,atol=1.e-6,rtol=0)
        np.testing.assert_allclose(k_matrix(*s['wh'],s['fov']),rig['mid_k'])
    actors = trace()
    ego = UE_TO_FLU@np.array([a['actors'][0] for a in actors])@UE_TO_FLU
    np.testing.assert_allclose(np.linalg.inv(ego[0])@ego,check_sources(),atol=.0001,rtol=0)
    labels = meta(OUT/'labels.json')['frame_hashes']
    counts = [Counter(),Counter()]
    data = []
    REVIEW.mkdir()
    for t in range(N):
        assert digest(file_at(TARGET,t))==actors[t]['sha256']
        assert digest(file_at(OUT/'source_truth',t))==labels[t][0]
        mask,row = holes(t,audit)
        with np.load(file_at(TARGET,t)) as a,np.load(file_at(OUT/'source_truth',t)) as b:
            np.testing.assert_array_equal(b['d'],np.load(BASE/f'distance/{t:03d}.npy'))
            z = decode_z(a['depth'])
            obj,cat = decode_id(a['instance_segmentation'])
            counts[t%2].update(align(b,vec,rig,target,mask,z,obj,cat))
            f = row['f']
            row.update(t=np.full(len(f),t,'B'),z=z.flat[f],obj=obj.flat[f],cat=cat.flat[f])
            data.append(row)
    lookup = mappings(counts)
    combined = {k:np.concatenate([row[k] for row in data]) for k in data[0]}
    mapping = {(v['tag'],v['replay']):v['source'] for v in lookup}
    combined['sid'] = np.array([mapping.get(key,-1) for key in zip(combined['cat'].tolist(),
                                                                   combined['obj'].tolist())],'i')
    assert len(combined['f'])==796084
    assert len(np.unique(combined['block']+combined['t'].astype('i')*832*480))==240391
    np.savez(REVIEW/'points.npz',**combined)
    save(REVIEW/'registration.json',dict(code=digest(Path(__file__)),targets=digest(TARGET/'trace.jsonl'),
         result=digest(OLD_DIR/'after.mp4'),source=digest(OUT/'labels.json'),camera=rig['mid_k'].tolist(),
         control=digest(TARGET/'before.json'),points=digest(REVIEW/'points.npz'),mapping=lookup))
    print('IDs',len(lookup),'registered',np.sum(combined['sid']>=0),'far',np.sum(combined['z']>=999))
    print('categories',Counter(combined['cat'].tolist()))
    missing = combined['sid']<0
    print('unmapped',Counter(zip(combined['cat'][missing].tolist(),combined['obj'][missing].tolist())).most_common(5))
    print('vehicles',[l for l in lookup if l['tag'] in (14,15)])


if __name__=='__main__':
    register()
