"""Independent negative test and photometric checks for the 8 m witnesses. No render writes."""
import math
from pathlib import Path
from numba import njit,prange
from common import BASE,N,SIZE,np,cv,camera,frame,digest,file_at,meta,save
from environment import setup_view,grid_for,rig_table
from paired_common import FC, OUT
from truth_match import TARGET,REVIEW,OLD_DIR,trace


@njit(cache=True)
def sample(x,y,z,m,d,tag,ids,vec,who,label):
    # Results are OR-ed over cameras and time. A single ambiguous view
    # invalidates a claim that every lens is blocked.
    dx,dy,dz = x-m[0,3],y-m[1,3],z-m[2,3]
    a = dx*m[0,0]+dy*m[1,0]+dz*m[2,0]
    b = dx*m[0,1]+dy*m[1,1]+dz*m[2,1]
    c = dx*m[0,2]+dy*m[1,2]+dz*m[2,2]
    h = math.sqrt(a*a+b*b)
    rho = math.atan2(h,c)*FC
    if rho>=SIZE/2+2:
        return 0
    if rho>=SIZE/2-2:
        return 4
    u = (SIZE-1)*.5+rho*a/max(h,1.e-9)
    v = (SIZE-1)*.5+rho*b/max(h,1.e-9)
    r = math.sqrt(dx*dx+dy*dy+dz*dz)
    if r<.25:
        return 4
    margin = max(.25,.03*r)
    near,far = True,True
    vehicle,other = False,False
    close,same = False,False
    for j in range(round(v)-1,round(v)+2):
        for i in range(round(u)-1,round(u)+2):
            dist = d[j,i]
            if dist<=.25:
                return 4
            qx,qy,qz = vec[j,i]
            measured = dist*math.sqrt(qx*qx+qy*qy+qz*qz)
            near &= measured<r-margin
            far &= measured>r+margin
            vehicle |= tag[j,i]==14 or tag[j,i]==15
            other |= tag[j,i]!=14 and tag[j,i]!=15
            if abs(measured-r)<.05+.006*r:
                close = True
                same |= ids[j,i]==who and tag[j,i]==label
    if near:
        return (1 if other else 0)|(2 if vehicle else 0)
    if far:
        return 8
    return 16|(32 if close else 0)|(64 if same else 0)


@njit(cache=True,parallel=True)
def inspect(pos,times,group,z,sid,labels,mounts,delta,d,cat,ids,vec):
    flags = np.zeros((len(times),2),np.uint8)
    for i in prange(len(times)):
        t = int(times[i])
        g = group[i]
        if z[i]>=999 or g==4:
            flags[i,:] = 128
            continue
        for s in range(max(0,t-50),t+1):
            p = pos[i]
            r = delta[t,s,g]
            x,y,h = p[0]+r[0],p[1]+r[1],p[2]+r[2]
            col = 0 if t==s else 1
            for j in range(4):
                flags[i,col] |= sample(x,y,h,mounts[j],d[s,j],cat[s,j],ids[s,j],vec[j],sid[i],labels[i])
    return flags


def evaluate():
    reg = meta(REVIEW/'matches.json')
    assert digest(REVIEW/'matches.npz')==reg['file']
    assert digest(REVIEW/'registration.json')==reg['registration']
    m = meta(REVIEW/'registration.json')
    assert digest(REVIEW/'points.npz')==m['points'] and digest(OUT/'labels.json')==m['source']
    assert digest(TARGET/'trace.jsonl')==m['targets']
    p = dict(np.load(REVIEW/'points.npz'))
    p.update(np.load(REVIEW/'matches.npz'))
    rig = camera()
    vec,_ = rig_table(rig)
    target = setup_view(rig,8)
    d,cat,ids = [np.empty((N,4,SIZE,SIZE),dt) for dt in ('f','B','H')]
    raw = np.empty((N,4*SIZE**2,3),'B')
    truth = np.empty((len(p['t']),3),'B')
    labels = meta(OUT/'labels.json')['frame_hashes']
    records = trace()
    for t in range(N):
        assert digest(file_at(OUT/'source_truth',t))==labels[t][0]
        assert digest(file_at(TARGET,t))==records[t]['sha256']
        ix = p['t']==t
        with np.load(file_at(OUT/'source_truth',t)) as b,np.load(file_at(TARGET,t)) as a:
            d[t],cat[t],ids[t] = b['d'],b['category'],b['instance']
            raw[t] = frame(t).reshape(-1,3)
            truth[ix] = a['rgb'].reshape(-1,3)[p['f'][ix]]
    flags = inspect(p['pos'],p['t'].astype('i'),p['group'],p['z'],p['sid'],p['cat'],
                    rig['mounts'],p['delta'],d,cat,ids,vec)
    combined = flags[:,0]|flags[:,1]
    hit = (p['hits'][:,:3]>=0).any(1)
    direct = np.zeros((len(hit),6),bool)
    rgb = np.zeros((len(hit),6,3),'B')
    dif = np.full((len(hit),6),np.nan,'f')
    depth = np.full_like(dif,np.nan)
    pixel = np.full_like(dif,np.nan)
    orig = (p['t'].astype('i')-p['age'])*(4*SIZE**2)+p['owner']
    orig[~np.isin(p['mode'],[1,2,3,4,5])] = -1
    # Independent inverse check of every forward witness including actor motion.
    for h,owner in enumerate([*p['hits'].T,orig]):
        take = (owner>=0)&(p['group']<4)&(p['z']<999)
        s,w = np.divmod(owner[take],4*SIZE**2)
        j,v = np.divmod(w,SIZE**2)
        y,x = np.divmod(v,SIZE)
        t,g = p['t'][take],p['group'][take]
        q = s,j,y,x
        agrees = (ids[q]==p['sid'][take])&(cat[q]==p['cat'][take])
        xyz = rig['mounts'][j,:3,3]+vec[j,y,x].astype('d')*d[q][:,None]
        xyz -= p['delta'][t,s,g]
        proj = (xyz-target[:3,3])@target[:3,:3].astype('d')@rig['mid_k'].T
        f = p['f'][take]
        duv = proj[:,:2]/np.maximum(.001,proj[:,2:])-np.stack([f%832,f//832],axis=1)
        delta = np.max(abs(duv),axis=1)
        dz = abs(proj[:,2]-p['z'][take])
        direct[take,h] = agrees&(delta<=.500001)&(dz<=.025+.002*p['z'][take])
        depth[take,h],pixel[take,h] = dz,delta
        if h<5:
            assert np.array_equal(direct[:,h],owner>=0)
        rgb[take,h] = raw[s,w]
        dif[take,h] = abs(raw[s,w].astype('f')-truth[take]).mean(1)
    assert (direct[:,:3].any(1)==hit).all()
    np.testing.assert_array_equal(p['times']>0,p['hits']>=0)
    any_depth = (p['loose'][:,:3]>0).any(1)
    # Missing forward matches alone never suffice. Require ALL in-field
    # footprints to be nearer, with a two-pixel margin at every fisheye rim.
    blind = (combined<=3)&~any_depth
    assert not (hit&blind).any()
    path = REVIEW/'visibility.npz'
    assert not path.exists()
    np.savez(path,flags=flags,direct=direct,truth=truth,rgb=rgb,dif=dif,depth=depth,pixel=pixel,blind=blind)
    save(REVIEW/'verification.json',dict(file=digest(path),script=digest(Path(__file__)),
         prior=digest(REVIEW/'matches.json')))
    print('hits blind unknown',hit.sum(),blind.sum(),(~(hit|blind)).sum())
    print('blind',np.bincount(combined[blind]),'raw hits with nearer neighbourhood',((combined<=3)&hit).sum())
    print('mismatch flags',np.bincount(combined[~(hit|blind)])[:36])
    print('original direct',direct[:,5].sum(),np.bincount(p['cause'][direct[:,5]]))


if __name__=='__main__':
    evaluate()
