"""Post hoc audit of selected static surfaces, with only current and earlier source frames."""
import json
import sys
from collections import Counter
from pathlib import Path
from numba import njit,prange

import common
from common import BASE,SIZE,np,cv,file_at,frame,digest,save,meta
from paired_common import decode_z,decode_id
from paired_lenses import make_grid
from environment import setup_view,grid_for,rig_table
from recover_samples import SAMPLES
from recover_sight import SIGHT
from recover_consensus import RESULT
from truth_visibility import sample


@njit(cache=True,parallel=True)
def project(t,kk,vec,mount,ds,labels,ids,colors,lookup,zref,inst,category,rgb):
    # Project every physical source texel. Keep distinct same-time/past witnesses.
    n = len(zref)
    out = np.full((len(kk),n),-1,np.int32)
    errs = np.full((len(kk),n),1.e4,np.float32)
    for age in prange(len(kk)):
        s = t-age
        m = kk[age]
        for j in range(4):
            for y in range(SIZE):
                for x in range(SIZE):
                    d = ds[s,j,y,x]
                    if not .25<d<999:
                        continue
                    a,b,c = vec[j,y,x]
                    a,b,c = mount[j,0]+a*d,mount[j,1]+b*d,mount[j,2]+c*d
                    z = m[2,0]*a+m[2,1]*b+m[2,2]*c+m[2,3]
                    if z<.25:
                        continue
                    v = (m[1,0]*a+m[1,1]*b+m[1,2]*c+m[1,3])/z
                    if v<-.5 or v>=479.5:
                        continue
                    u = (m[0,0]*a+m[0,1]*b+m[0,2]*c+m[0,3])/z
                    if u<-.5 or u>=831.5:
                        continue
                    i = lookup[round(v),round(u)]
                    if i<0 or abs(z-zref[i])>=.025+.002*zref[i]:
                        continue
                    if labels[s,j,y,x]!=category[i] or ids[s,j,y,x]!=inst[i]:
                        continue
                    diff = 0.
                    for k in range(3):
                        diff += abs(float(colors[s,j,y,x,k])-float(rgb[i,k]))
                    if diff<errs[age,i]:
                        out[age,i] = (j*SIZE+y)*SIZE+x
                        errs[age,i] = diff
    return out,errs


@njit(cache=True,parallel=True)
def occlusion(t,pos,transforms,rig,d,tags,ids,vec,inst,category):
    flags = np.zeros((len(pos),2),'uint8')
    for i in prange(len(pos)):
        for age in range(len(transforms)):
            a,b,c = pos[i]
            m = transforms[age]
            x = m[0,0]*a+m[0,1]*b+m[0,2]*c+m[0,3]
            y = m[1,0]*a+m[1,1]*b+m[1,2]*c+m[1,3]
            z = m[2,0]*a+m[2,1]*b+m[2,2]*c+m[2,3]
            s = t-age
            for j in range(4):
                flags[i,min(1,age)] |= sample(x,y,z,rig[j],d[s,j],tags[s,j],ids[s,j],vec[j],inst[i],category[i])
    return flags


def run():
    common.CAM = BASE/'camera'
    audit = meta(BASE/'review/audit.json')
    start = audit['start']
    raw = BASE.parent/sys.argv[1]/'raw'
    dest = BASE/'review'/sys.argv[2]
    dest.mkdir()
    times = [*range(43,53)]+([80] if start else [])
    trace = [json.loads(row) for row in (raw/'instance_segmentation/trace.jsonl').read_text().splitlines()]
    specs = meta(common.CAM/'rgb/sensors.json')
    maps = make_grid(specs)
    rig = dict(np.load(common.CAM/'rig.npz'))
    vec,_ = rig_table(rig)
    view = setup_view(rig,8).astype('d')
    poses = np.load(BASE/'study/native5/pose.npy').astype('d')
    grid = grid_for(rig).astype('d')
    shape = (max(times)+1,4,SIZE,SIZE)
    labels,ids,ds = [np.empty(shape,k) for k in ('B','H','f')]
    colors = np.empty((*shape,3),'B')
    streams = meta(common.CAM/'streams.json')
    refs = {p:meta(p/'frozen.json') for p in (SAMPLES,SIGHT,RESULT)}
    rows = []
    loaded = -1
    for t in times:
        for s in range(loaded+1,t+1):
            p = file_at(raw/'instance_segmentation',start+s)
            assert trace[start+s]['sha256']==digest(p)
            assert streams['frames'][s]==digest(common.CAM/f'lenses/{s:03d}.npy')
            ds[s] = np.load(BASE/f'distance/{s:03d}.npy')
            colors[s] = frame(s)
            with np.load(p) as a:
                for j,groups in enumerate(maps):
                    for key,y,x,uv,_ in groups:
                        src,tag = decode_id(a[key])
                        ids[s,j,y,x] = src[uv[:,1],uv[:,0]]
                        labels[s,j,y,x] = tag[uv[:,1],uv[:,0]]
        loaded = t
        for p,record in refs.items():
            assert digest(file_at(p,t))==record['frames'][t]
        with np.load(file_at(raw/'rgb',start+t)) as a,np.load(file_at(raw/'depth',start+t)) as b, \
             np.load(file_at(raw/'instance_segmentation',start+t)) as c:
            rgb = a['mid']
            z = decode_z(b['mid'])
            obj,cat = decode_id(c['mid'])
        with np.load(file_at(SAMPLES,t)) as a,np.load(file_at(SIGHT,t)) as b,np.load(file_at(RESULT,t)) as c:
            f,proposals,reason,stop = a['f'],a['rows'],a['why'],b['decision']
            missing = np.zeros(z.shape,bool)
            missing.flat[f] = True
            missing.flat[c['flat']] = False
        assert int(missing.sum())==audit['frames'][t]['unknown']
        xyz = grid*z[:,:,None]+view[:3,3]
        y,x = np.indices(z.shape)
        if t==80:
            # Two hand-inspected grass patches and one water patch, fixed on the native reference.
            grass = (((x>=45)&(x<150)&(y>=185)&(y<250))|((x>=630)&(x<810)&(y>=185)&(y<222)))
            masks = dict(grass=grass&(cat==23),water=(x>=740)&(x<815)&(y>=308)&(y<370)&(cat==23),
                         trees=(x>=16)&(x<312)&(y>=82)&(y<159)&(cat==9)&(xyz[:,:,2]>2)&(z<120))
        else:
            # Identify the passing vehicle solely from this frame, without the full-clip association.
            car = (cat==(14 if start else 15))&(x<390)&(y>190)
            if not car.any():
                continue
            who = np.bincount(obj[car]).argmax()
            vehicle = (obj==who)&car
            cy,cx = np.where(vehicle)
            zone = (x<np.median(cx))&(x>=np.median(cx)-190)&(abs(y-np.median(cy))<90)
            # Isolate holes on the road and sidewalk connected to the passing silhouette.
            region = zone&np.isin(cat,[1,2,24])
            _,cc = cv.connectedComponents((region&missing).astype('B'))
            adjacent = np.unique(cc[cv.dilate(vehicle.astype('B'),np.ones((11,11),'B'))>0])
            masks = dict(fan=region&np.isin(cc,adjacent[adjacent>0]))
        loc = np.flatnonzero(missing&np.logical_or.reduce(list(masks.values())))
        if not len(loc):
            continue
        ii = np.searchsorted(f,loc)
        assert np.array_equal(f[ii],loc)
        lookup = np.full(z.shape,-1,'i')
        lookup.flat[loc] = np.arange(len(loc))
        q = np.arange(min(t,50)+1)
        tx = np.linalg.inv(poses[t])@poses[t-q]
        k = rig['mid_k'].astype('d')@np.linalg.inv(view)[:3]@tx
        ix,err = project(t,k,vec,rig['mounts'][:,:3,3],ds,labels,ids,colors,lookup,
                         z.flat[loc],obj.flat[loc],cat.flat[loc],rgb.reshape(-1,3)[loc])
        flags = occlusion(t,xyz.reshape(-1,3)[loc],np.linalg.inv(tx),rig['mounts'],ds,labels,ids,vec,
                          obj.flat[loc],cat.flat[loc])
        now = ix[0]>=0
        hit = (ix>=0).any(0)
        blind = ~hit&((flags[:,0]|flags[:,1])<=3)
        chosen = proposals[ii]
        source = chosen[:,0].astype('i')
        age = chosen[:,1].astype('i')
        same = (chosen[:,2]>0)&(abs(chosen[:,2]-z.flat[loc])<.025+.002*z.flat[loc])
        same &= (ids.reshape(len(ids),-1)[t-age,source]==obj.flat[loc])&(labels.reshape(len(ids),-1)[t-age,source]==cat.flat[loc])
        low = view[2,3]+grid.reshape(-1,3)[loc,2]*chosen[:,2]<-.22
        types = np.zeros(len(loc),'B')
        for j,(name,mask) in enumerate(masks.items()):
            take = mask.flat[loc]
            types[take] = j
            metrics = dict(n=take,now=now,past=hit&~now,matched_rgb=err.min(0)<=120,blocked=blind,
                           unclear=~(hit|blind),nearby=~(hit|blind)&(((flags[:,0]|flags[:,1])&64)>0),
                           found=hit&same,height=hit&same&low&(stop[ii]==-3),
                           guard=hit&same&(stop[ii]==-1),occluded_now_past_hit=~now&hit&(flags[:,0]<=3))
            row = dict(t=t,region=name,total=int(mask.sum()),**{n:int((a&take).sum()) for n,a in metrics.items()})
            row['reason'] = dict(Counter(map(str,reason[ii][take&hit].tolist())))
            row['screen'] = dict(Counter(map(str,stop[ii][take&hit].tolist())))
            rows.append(row)
        best = np.argmin(err,axis=0)
        np.savez_compressed(dest/f'{t:03d}.npz',flat=loc,group=types,now=now,age=best.astype('B'),
             owner=ix[best,np.arange(len(loc))],error=err.min(0),flags=flags,chosen=same,low=low,stop=stop[ii])
    save(dest/'counts.json',dict(audit=digest(BASE/'review/audit.json'),code=digest(Path(__file__)),rows=rows))
    print('Evaluated',len(rows),'regions at',times)


if __name__=='__main__':
    run()
