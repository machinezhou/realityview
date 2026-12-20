"""Resolve subpixel front layers and stale/mixed source colours before freezing additions."""
import math
import sys
from yaw import relative,rotate
from numba import njit, prange
from common import N,SIZE,np,cv,file_at,digest,verify,freeze
from paired_common import FC
from environment import STUDY,grid_for
from env_texture import risks
from env_shift_project import GUARD
from env_shift import SHIFT
from recover_samples import SAMPLES,DEPS,HORIZON,H,W,isolated,load_rig,inputs
from recover_sight import SIGHT,occupied,known_depth,corridor,context
from recover_faces import FACES

CENTER = STUDY/'recovery_center8'
CLEAN = STUDY/'recovery_clean8'


@njit(cache=True)
def centre(u,v,s,p,m,vec,d,k,org,risk,lens,transform=None):
    # Test real source directions. The nearest point in an output pixel can
    # lie on a different branch at the edge. Independently seek triangles
    # which actually cover its centre. Retain unfiltered raw RGB provenance.
    dx,dy,dz = p[0]-m[0,3],p[1]-m[1,3],p[2]-m[2,3]
    a = dx*m[0,0]+dy*m[1,0]+dz*m[2,0]
    b = dx*m[0,1]+dy*m[1,1]+dz*m[2,1]
    c = dx*m[0,2]+dy*m[1,2]+dz*m[2,2]
    h = math.sqrt(a*a+b*b)
    rho = math.atan2(h,c)*FC
    if rho>SIZE/2-2:
        return -1,0.,0.,0,0.
    x = round((SIZE-1)*.5+rho*a/max(h,1.e-9))
    y = round((SIZE-1)*.5+rho*b/max(h,1.e-9))
    hit,dep,best,rad = -1,0.,10.,0.
    tri = np.zeros((9,3),np.float64)
    tol = .025+.003*s
    for i in range(9):
        ix,iy = x+i%3-1,y+i//3-1
        r = d[iy,ix]
        if not .25<r<=120 or risk[iy,ix]&1:
            continue
        vx,vy = vec[iy,ix,0],vec[iy,ix,1]
        if transform is not None:
            vx,vy = rotate(transform,vx,vy)
        tx = m[0,3]+r*vx-org[0]
        ty = m[1,3]+r*vy-org[1]
        tz = m[2,3]+r*vec[iy,ix,2]-org[2]
        z = tx*k[0,2]+ty*k[1,2]+tz*k[2,2]
        if z<.25 or abs(z-s)>3*tol:
            continue
        du = (tx*k[0,0]+ty*k[1,0]+tz*k[2,0])/z-u
        dv = (tx*k[0,1]+ty*k[1,1]+tz*k[2,1])/z-v
        if max(abs(du),abs(dv))>3.:
            continue
        tri[i,0],tri[i,1],tri[i,2] = du,dv,z
        if max(abs(du),abs(dv))>=.4999 or abs(s-z)>tol:
            continue
        r2 = du*du+dv*dv
        score = r2+.06*(abs(s-z)/tol)**2+.04*(risk[iy,ix]&2)
        if score<best:
            best,hit,dep,rad = score,(lens*SIZE+iy)*SIZE+ix,z,r2
    if hit<0:
        return -1,0.,0.,0,0.
    for i in (0,1,3,4):
        for j in (i+1,i+3):
            ax,ay,az = tri[i]
            bx,by,bz = tri[j]
            cx,cy,cz = tri[i+4]
            if min(az,bz,cz)<=0 or max(az,bz,cz)-min(az,bz,cz)>2*tol:
                continue
            det = (bx-ax)*(cy-ay)-(cx-ax)*(by-ay)
            if abs(det)<.001:
                continue
            wb = (cx*ay-cy*ax)/det
            wc = (ax*by-ay*bx)/det
            wa = 1-wb-wc
            if min(wa,wb,wc)>=0 and abs(1/(wa/az+wb/bz+wc/cz)-s)<.6*tol:
                return hit,dep,best,1,rad
    return hit,dep,best,0,rad


@njit(cache=True,parallel=True)
def certify(t,f,depth,prior,grid,org,cams,d,vec,k,risk,raw,guard,field,priority,refined,transforms):
    out = np.zeros((len(f),12),np.float32)
    for i in prange(len(f)):
        g,s = grid[f[i]],depth[i]
        p = org+g*s
        if s<=0 or p[2]<-.22 or occupied(g,org,s,guard[t]):
            continue
        u,v = f[i]%W,f[i]//W
        close,near,across,aligned = context(f[i],s,field)
        if near>=3 or (near and not across and aligned<3):
            continue
        evidence = np.empty((len(cams),6),np.float64)
        n = 0
        for lag in range(len(cams)):
            score,key,shape,z,r2 = 10.,-1,0,0.,0.
            for j in range(4):
                idx,dep,q,face,rad = centre(u,v,s,p,cams[lag,j],vec[j],d[t-lag,j],
                                            k,org,risk[t-lag,j],j,transforms[lag])
                if idx>=0 and q-.07*face<score:
                    score,key,shape,z,r2 = q-.07*face,idx,face,dep,rad
            if key<0:
                continue
            evidence[n,0],evidence[n,1],evidence[n,2] = key,lag,z
            evidence[n,3],evidence[n,4],evidence[n,5] = score,shape,r2
            n += 1
        if n==0:
            continue
        # Robust colour support. Do not average between observations.
        chosen,best = -1,10.
        for j in range(n):
            key,lag = int(evidence[j,0]),int(evidence[j,1])
            votes,faces,centred,strict,lo,hi = 0,0,0,0,51,0
            for a in range(n):
                idx,age = int(evidence[a,0]),int(evidence[a,1])
                err = 0.
                for c in range(3):
                    err += abs(float(raw[t-lag,key,c])-float(raw[t-age,idx,c]))
                if err<=72:
                    votes += 1
                    faces += int(evidence[a,4])
                    centred += int(evidence[a,5]<.25**2)
                    strict += int(evidence[a,5]<.13**2)
                    lo,hi = min(age,lo),max(age,hi)
            if lag>0 and (votes<2 or hi-lo<2):
                continue
            if .22<p[2]<4.2:
                # Before sufficient baseline for a displacement test, do not
                # transfer potentially moving objects at vehicle heights.
                if votes<3 or hi-lo<4 or t-lag<6:
                    continue
                if lo>0 and (votes<4 or hi-lo<6 or near):
                    continue
            continuous = (faces>=2 and votes>=2 and (centred or close>=4))
            point = (centred>=2 and strict>=1 and votes>=3 and aligned>=2 and not near)
            present = (lo==0 and lag==0 and faces and aligned>=3 and not near)
            # At a silhouette one neighbouring depth may be closer. A
            # contemporaneous central hit on a real triangle with matching
            # independent raw returns need not be surrounded on both sides.
            edge = (refined and lo==0 and lag==0 and votes>=3 and hi>=3 and
                    evidence[j,4]>0 and evidence[j,5]<.25**2 and aligned>=2 and near<=1)
            # A grazing plane may have no small projected triangles. Allow
            # multiple close, same-height texels in a continuous low patch.
            low = (refined and abs(p[2])<.22 and aligned>=2 and not near and across
                   and close>=4 and votes>=3 and centred and hi-lo>=3)
            if not (continuous or point or present or edge or low):
                continue
            if prior[i]<0 and not (edge or low or (faces>=2 and centred and across and not near) or
                                    (lo==0 and strict and votes>=3 and aligned>=2 and not near)):
                continue
            cost = evidence[j,3]-.025*min(votes,6)+.002*lag-.035*(lag==0)
            if cost<best:
                best,chosen = cost,j
                out[i,3] = votes
                out[i,4] = faces
                out[i,5] = centred
                out[i,6] = strict
                out[i,7] = hi-lo
                out[i,8] = lo
        if chosen<0:
            continue
        dep = evidence[chosen,2]
        if occupied(g,org,dep,guard[t]):
            continue
        if prior[i]<0:
            gap,total,extra = corridor(t,g,org,dep,cams,d,priority)
            if gap<0 or gap>2.5 or total>3.5:
                continue
            out[i,9] = gap
        out[i,0] = evidence[chosen,0]
        out[i,1] = evidence[chosen,1]
        out[i,2] = dep
        out[i,10] = n
        out[i,11] = close
    return out


def foreground_risk(d,risk,vec,rig):
    # RGB may contain a close surface while the depth ray sees through a
    # window or a thin edge. Reject a far colour in the vicinity of a much
    # closer elevated return even when a movement seed is not available yet.
    for t in range(N):
        for j in range(4):
            r = d[t,j]
            h = vec[j,:,:,2]*r+rig['mounts'][j,2,3]
            close = np.where((r>.25)&(h>.15)&(h<4.2),r,1.e4).astype('f')
            low = cv.erode(close,np.ones((11,11),'B'))
            risk[t,j] |= ((low<.68*r)&(h>.2)).astype('B')


def run(refined):
    isolated()
    rig,poses,view,k,vec,factor = load_rig()
    dist,raw,guard = inputs()
    for path in (*DEPS,SAMPLES,SIGHT,FACES,SHIFT):
        verify(path)
    risk = risks(rig,vec,factor,dist,GUARD)
    grid = grid_for(rig).reshape(-1,3)
    dest = CLEAN if refined else CENTER
    if refined:
        foreground_risk(dist,risk,vec,rig)
    dest.mkdir()
    counts = np.zeros(6,'int64')
    for t in range(N):
        with np.load(file_at(SAMPLES,t)) as a,np.load(file_at(SIGHT,t)) as b,np.load(file_at(FACES,t)) as l:
            f,r,mesh = a['f'],a['rows'],a['mesh']
            why = b['decision']
            reserved = np.isin(f,l['flat'])
        _,field = known_depth(t,rig,view,vec,dist[t])
        depth = r[:,2].copy()
        front = np.stack((r[:,11],depth,mesh))
        local = np.where(front>0,front,1.e4).min(0)
        field.flat[f] = np.where(local<1.e4,local,0)
        depth[why==2] = mesh[why==2]
        alt = np.isin(why,[-3,-4,-7])&(depth>0)&(r[:,8]==0)&(r[:,3]>=3)
        safe = (local>=depth-.045-.005*depth)
        take = ((why>0)|alt)&safe&~reserved
        steps = np.arange(min(t,HORIZON)+1)
        transforms = relative(poses,t,steps)
        cams = transforms[:,None]@rig['mounts']
        cams[0] = rig['mounts']
        pref = [v for v in (3,8,14,21,30,40,50) if v<=t]
        priority = np.asarray(pref+[v for v in steps[1:] if v not in pref],'i')
        result = certify(t,f[take],depth[take],why[take],grid,view[:3,3],
                         cams,dist,vec,k,risk,raw,guard,field,priority,refined,transforms)
        good = result[:,2]>0
        out = result[good]
        at = np.flatnonzero(take)[good]
        counts += [int(take.sum()),len(out),int((why[at]<0).sum()),int((out[:,1]==0).sum()),
                   int((out[:,4]>0).sum()),int((out[:,0]!=r[at,0]).sum())]
        np.savez_compressed(file_at(dest,t),flat=f[at],owner=out[:,0].astype('i'),age=out[:,1].astype('B'),
                z=out[:,2],kind=np.where(why[at]>0,5,6).astype('B'),evidence=out[:,3:])
    freeze(dest,refined=refined,back=8,horizon=HORIZON,future=0,prior=digest(FACES/'frozen.json'),
           fields=['votes','faces','centred','strict','span','first','gap','total','adjacent'])
    print('attempts, accepted, requalified, now, face-supported, new owner',counts)


if __name__=='__main__':
    assert sys.argv[1:] in ([],['--first'])
    run(not sys.argv[1:])
