"""Causal static memory. Keep original source coordinates, never recycle filled pixels."""
from common import (np, cv, sys, BASE, N, camera, file_at, verify, freeze,
                    isolate, digest, frame, SIZE)
from numba import njit
from synthetic import setup
from surface import native_depth
from paired_common import FC
import math


@njit(cache=True)
def crosscheck(z,owner,grid,target,mounts,ranges,focal,quality):
    # Target to physical lens check. A nearer source surface blocks that source only.
    votes = np.zeros(z.shape,np.uint8)
    w = ranges.shape[-1]
    for y in range(z.shape[0]):
        for x in range(z.shape[1]):
            p = owner[y,x]
            if p<0:
                continue
            src = p//(w*w)
            for j in range(4):
                dx = target[0,3]+z[y,x]*grid[y,x,0]-mounts[j,0,3]
                dy = target[1,3]+z[y,x]*grid[y,x,1]-mounts[j,1,3]
                dz = target[2,3]+z[y,x]*grid[y,x,2]-mounts[j,2,3]
                d = math.sqrt(dx*dx+dy*dy+dz*dz)
                a = dx*mounts[j,0,0]+dy*mounts[j,1,0]+dz*mounts[j,2,0]
                b = dx*mounts[j,0,1]+dy*mounts[j,1,1]+dz*mounts[j,2,1]
                c = dx*mounts[j,0,2]+dy*mounts[j,1,2]+dz*mounts[j,2,2]
                h = math.sqrt(a*a+b*b)
                rho = focal*math.atan2(h,c)
                if rho >= w/2:
                    continue
                u,v = round((w-1)/2+rho*a/max(1e-8,h)),round((w-1)/2+rho*b/max(1e-8,h))
                if not (0<=u<w and 0<=v<w):
                    continue
                obs = ranges[j,v,u]
                if obs<=0:
                    continue
                eps = .10+.022*d
                if abs(d-obs)<eps:
                    if j==src:
                        votes[y,x] |= 1
                    else:
                        votes[y,x] |= 2
                elif d+eps < obs:
                    votes[y,x] |= 4
                else:
                    votes[y,x] |= 8
    return votes


@njit(cache=True)
def transfer(coords,ids,q,colors,mat,k,gap,lower,upper,valid,history,ages,zout,owners,conf,dist):
    # Same local plane must be supported at the receiving pixel's neighbourhood.
    # First passing time wins, then nearest surface. No colour propagation across gaps.
    for i in range(len(coords)):
        x,y,z = coords[i]
        depth = x*mat[2,0]+y*mat[2,1]+z*mat[2,2]+mat[2,3]
        if depth<.25:
            continue
        u = round(k[0,2]+k[0,0]*(x*mat[0,0]+y*mat[0,1]+z*mat[0,2]+mat[0,3])/depth)
        v = round(k[1,2]+k[1,1]*(x*mat[1,0]+y*mat[1,1]+z*mat[1,2]+mat[1,3])/depth)
        if not (0<=v<valid.shape[0] and 0<=u<valid.shape[1]) or not valid[v,u]:
            continue
        if lower[v,u]>depth or upper[v,u]<depth or ages[v,u]<gap:
            continue
        if ages[v,u]==gap and depth>=zout[v,u]:
            continue
        ages[v,u] = gap
        owners[v,u] = ids[i]
        zout[v,u] = depth
        conf[v,u],dist[v,u] = q[i,0],q[i,1]
        history[v,u] = colors[i]


def run(arm,path,window):
    isolate()
    rig = camera()
    if path=='product':
        assert arm in ('visual','ground') and not (BASE/'study').exists() and not (BASE/'distance').exists()
        import vision_odometry as vo
        vo.OUT = BASE/'product/odometry'
        if window==5:
            vo.run()
        poses = np.load(vo.OUT/'poses.npz')['ego']
    else:
        poses = np.load(BASE/'study/trajectory.npy')
    raw = BASE/('depth' if arm in ('visual','ground') else 'study')/arm
    verify(raw)
    folder = BASE/path/(arm+str(window))
    folder.mkdir()
    height = rig['mid'][2,3]-6
    cams = poses @ rig['mid']
    y,x = np.mgrid[:480,:832].astype('f')
    k = rig['mid_k']
    grid = np.stack([x,y,np.ones_like(x)],-1) @ np.linalg.inv(k).T
    flu = grid @ rig['mid'][:3,:3].T
    _,idx,factor,_ = setup(rig)
    memory = {}
    for t in range(N):
        memory.pop(t-window-1,None)
        with np.load(file_at(raw,t)) as a:
            z,owner,conf,dist,flags = [a[key] for key in ('z','owner','conf','distance','flags')]
        if window==5:
            if arm in ('visual','ground'):
                with np.load(file_at(BASE/'depth',t)) as a:
                    ranges,_ = native_depth(a['z'],a['confidence'],idx,factor)
                if arm=='ground':
                    with np.load(file_at(raw,t)) as model:
                        ranges *= model['scale']
            else:
                ranges = np.load(BASE/f'distance/{t:03d}.npy')
                ranges[ranges>120] = 0
                if arm=='matched':
                    ranges[idx<0] = 0
            votes = crosscheck(z,owner,flu,rig['mid'],rig['mounts'],ranges,FC,conf.astype('f'))
        else:
            with np.load(file_at(BASE/path/(arm+'5'),t)) as rec:
                votes = rec['votes']
        # Reject contradictory free space on inverse lookup; log unsupported angular samples separately.
        good = (owner>=0)&((votes&1)>0)&((votes&4)==0)
        zz = np.where(good,z,0)
        lo = cv.erode(np.where(good,z,1e4),np.ones((9,9),'uint8'))
        hi = cv.dilate(zz,np.ones((9,9),'uint8'))
        # Only locally shallow slopes. Exclude vertical surfaces and occlusion transitions.
        above = rig['mid'][2,3]+flu[...,2]*z-height
        road = good & (abs(above)<.16) & (conf>.32) & (flags==0)
        local = cv.boxFilter(road.astype('f'),-1,(9,9),normalize=False)
        steep = cv.dilate((good & (above>.28)).astype('uint8'),np.ones((11,11),'uint8'))
        stable = (hi-lo<.15+.045*lo)&(steep==0)&(local>=6)
        empty = (owner<0)&stable
        ages = np.full(z.shape,255,'uint8')
        owners = np.full(z.shape,-1,'i')
        history = np.zeros((*z.shape,3),'uint8')
        depths = np.zeros_like(z)
        score = np.zeros_like(z)
        distance = np.zeros_like(z)
        lower,upper = lo-.12,hi+.12
        inv = np.linalg.inv(cams[t])
        for j in reversed(memory):
            transfer(*memory[j],inv@cams[j],k,t-j,lower,upper,empty,history,ages,depths,owners,score,distance)
        v = ages<=window
        assert np.all(~v | (owner<0))
        if window>5:
            with np.load(file_at(BASE/path/(arm+'5'),t)) as a:
                np.testing.assert_array_equal(np.flatnonzero(ages<=5),a['flat'])
                np.testing.assert_array_equal(owners[ages<=5],a['owner'])
        np.savez(file_at(folder,t),votes=votes,flat=np.flatnonzero(v).astype('i'),z=depths[v],
                 age=ages[v],owner=owners[v],conf=score[v],distance=distance[v],bgr=history[v])
        use = road & stable
        oid = owner[use]
        memory[t] = (grid[use]*z[use,None],oid,np.stack([conf[use],dist[use]],1).astype('f'),
                     frame(t).reshape(-1,3)[oid])
    np.save(folder/'pose.npy',poses)
    freeze(folder,arm=arm,path=path,window=window,lookahead=0,pose=digest(folder/'pose.npy'),
           projection=digest(raw/'frozen.json'))


if __name__=='__main__':
    run(*sys.argv[1:3],int(sys.argv[3]))
