"""Reselect historical texels and directional sky samples without actor labels."""
import math
from numba import njit, prange
from common import np,cv,BASE,N,camera,isolate,verify,digest,file_at,freeze,frame
from environment import STUDY,setup_view,grid_for,check_sources,rig_table
from env_history import LAGS
from env_recheck import FINAL
from env_motion import MOTION
from env_recheck import change as altered
from paired_common import FC

SAFE = STUDY/'env_texture8'


@njit(cache=True)
def change_pixels(vec,rig,d,change):
    mask = np.zeros(d.shape,np.uint8)
    for j in range(4):
        for y in range(d.shape[1]):
            for x in range(d.shape[2]):
                s = d[j,y,x]
                if not .25<s<61:
                    continue
                a,b,h = vec[j,y,x]
                height = rig[j,2,3]+s*h
                if .10<height<4.25 and altered(change,rig[j,0,3]+s*a,rig[j,1,3]+s*b):
                    mask[j,y,x] = 1
    return mask


def risks(rig,vec,factor,fields,motion=MOTION):
    out = np.empty(fields.shape,'uint8')
    k3 = np.ones((3,3),'uint8')
    k9 = np.ones((9,9),'uint8')
    for t in range(N):
        with np.load(file_at(motion,t)) as a:
            moving = change_pixels(vec,rig['mounts'],fields[t],a['dynamic'])
        for j in range(4):
            d = fields[t,j]
            # A single sample on the far side of a contour can carry mixed
            # colour. The far field additionally needs an intact sky footprint.
            lo = cv.erode(d,k3)
            hi = cv.dilate(d,k3)
            uncertain = cv.dilate(moving[j],k9)
            uncertain |= ((lo<.78*d)|(hi>1.28*d)).astype('uint8')*2
            uncertain |= (cv.erode(d*factor[j],k3)<999).astype('uint8')*4
            out[t,j] = uncertain
    return out


@njit(cache=True,parallel=True)
def choose(t,indices,sources,ages,z,kinds,grid,origin,mounts,vectors,k,dist,risks,times,fc):
    n = dist.shape[-1]
    picked = sources.copy()
    lag = ages.copy()
    flags = np.zeros(len(sources),np.uint8)
    for i in prange(len(sources)):
        sky = kinds[i]==6
        if not sky and kinds[i]!=5:
            continue
        sid = sources[i]
        j0 = sid//(n*n)
        flag = risks[t-ages[i],j0,sid//n%n,sid%n]
        bad = flag&7 if sky else flag&3
        if not bad:
            continue
        flags[i] = bad
        picked[i] = -1
        a,b,c = grid[indices[i]]
        x,y,h = origin[0]+a*z[i],origin[1]+b*z[i],origin[2]+c*z[i]
        best = 1.e4
        for step in range(len(times)):
            when = t-times[step]
            for j in range(4):
                m = mounts[step,j]
                if sky:
                    dx,dy,dh = a,b,c
                else:
                    dx,dy,dh = x-m[0,3],y-m[1,3],h-m[2,3]
                uu = dx*m[0,0]+dy*m[1,0]+dh*m[2,0]
                vv = dx*m[0,1]+dy*m[1,1]+dh*m[2,1]
                ww = dx*m[0,2]+dy*m[1,2]+dh*m[2,2]
                rr = math.sqrt(uu*uu+vv*vv)
                rho = math.atan2(rr,ww)*fc
                if rho>=n/2-1:
                    continue
                u = (n-1)/2+rho*uu/max(rr,1.e-9)
                v = (n-1)/2+rho*vv/max(rr,1.e-9)
                ix,iy = round(u),round(v)
                risk = risks[when,j,iy,ix]
                if (risk&3) or (sky and risk&4):
                    continue
                if sky:
                    cost = (ix-u)**2+(iy-v)**2+.015*times[step]
                else:
                    r = dist[when,j,iy,ix]
                    if not .25<r<=120:
                        continue
                    # Verify the calibrated measured point, not just nearby colour.
                    vx,vy,vh = vectors[j,iy,ix]
                    px = m[0,3]+r*vx-origin[0]
                    py = m[1,3]+r*vy-origin[1]
                    ph = m[2,3]+r*vh-origin[2]
                    ex = px*k[0,0]+py*k[1,0]+ph*k[2,0]
                    ey = px*k[0,1]+py*k[1,1]+ph*k[2,1]
                    ez = px*k[0,2]+py*k[1,2]+ph*k[2,2]
                    if ez<.1 or abs(ez-z[i])>.055+.008*z[i]:
                        continue
                    du,dv = ex/ez-indices[i]%832,ey/ez-indices[i]//832
                    if abs(du)>.5 or abs(dv)>.5:
                        continue
                    cost = du*du+dv*dv+.006*times[step]
                if cost<best:
                    best = cost
                    picked[i] = (j*n+iy)*n+ix
                    lag[i] = times[step]
    return picked,lag,flags


def run(*, motion=MOTION, final=FINAL, safe=SAFE):
    isolate()
    rig = camera()
    poses = check_sources()
    verify(final)
    verify(motion)
    vec,factor = rig_table(rig)
    grid = grid_for(rig).reshape(-1,3)
    target = setup_view(rig,8)
    fields = np.stack([np.load(BASE/f'distance/{t:03d}.npy',mmap_mode='r') for t in range(N)])
    risk = risks(rig,vec,factor,fields,motion)
    safe.mkdir()
    for t in range(N):
        times = np.asarray([0]+[dt for dt in LAGS if dt<=t],'i')
        mats = (np.linalg.inv(poses[t])@poses[t-times])[:,None]@rig['mounts']
        # This straight recording has no relative yaw. Other drives must rotate
        # physical rays as well as translating the source optical centre.
        np.testing.assert_allclose(poses[t-times,:3,:3]-poses[t,:3,:3],0,atol=1.e-6)
        with np.load(file_at(final,t)) as a:
            f,ids,age,z,kind = [a[k] for k in ('flat','owner','age','z','kind')]
        source,dt,flags = choose(t,f,ids,age,z,kind,grid,target[:3,3],mats,vec,
                                 target[:3,:3]@rig['mid_k'].T,fields,risk,times,FC)
        ok = source>=0
        assert (dt[ok]<=t).all() and not np.any((flags==0)&~ok)
        np.savez(file_at(safe,t),flat=f[ok],owner=source[ok],age=dt[ok],kind=kind[ok],z=z[ok],flags=flags,kept=ok)
    freeze(safe,back=8,future=0,prior=digest(final/'frozen.json'),motion=digest(motion/'frozen.json'))
    print('Texel selection frozen',N)


if __name__=='__main__':
    run()
