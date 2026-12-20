"""Re-test a source-supported front layer in the Follow camera, without an evaluation view."""
import math
from numba import njit, prange

from common import N, np, verify, freeze, file_at, digest
from environment import STUDY, previous, grid_for
from env_visibility import inspect
from env_recheck import change
from env_history import HIST
from env_shift_project import TEXTURE, COLUMNS
from paired_common import FC
from recover_samples import (SAMPLES, H, W, HORIZON, DEPS, isolated, inputs, load_rig, support)

SIGHT = STUDY/'recovery_sight8'


def known_depth(t,rig,view,vec,dist):
    # Existing samples supply context only. Never copy from a rendered pixel.
    ok,base,idx,_,_,sz = previous(t,8)
    z = np.zeros((H,W),'f')
    k = base>=0
    keys = base[k]
    xyz = rig['mounts'][keys//768**2,:3,3]+vec.reshape(-1,3)[keys]*dist.ravel()[keys,None]
    z[k] = (xyz-view[:3,3])@view[:3,2]
    z.flat[idx] = sz
    for folder in (TEXTURE,COLUMNS):
        with np.load(file_at(folder,t)) as a:
            assert not ok.flat[a['flat']].any()
            ok.flat[a['flat']] = True
            z.flat[a['flat']] = a['z']
    return ok,z


@njit(cache=True)
def context(f,s,field):
    y,x = f//W,f%W
    close = nearer = opposite = linked = 0
    for dy,dx in ((-1,0),(0,-1),(-1,1),(-1,-1)):
        pair = 0
        for sign in (-1,1):
            u,v = x+dx*sign,y+dy*sign
            if 0<=u<W and 0<=v<H:
                z = field[v,u]
                if z<=0:
                    continue
                if z<s-.13-.025*s:
                    nearer += 1
                if abs(z-s)<.055+.015*s:
                    close += 1
                    pair += 1
                if abs(z-s)<.035+.006*s:
                    linked += 1
        if pair==2:
            opposite += 1
    return close,nearer,opposite,linked


@njit(cache=True)
def occupied(ray,org,s,mask):
    # Strictly retain the ego volume and changed/ambiguous object columns.
    # Traverse only the part below the motion-height ceiling. No historical
    # free ray may overrule an occupied moving column.
    if org[2]+s*ray[2]>=4.2:
        return False
    start = (4.2-org[2])/ray[2]
    steps = max(1,math.ceil((s-start)*math.sqrt(ray[0]**2+ray[1]**2+ray[2]**2)/.075))
    for i in range(steps+1):
        p = start+(s-start)*i/steps
        x,y,h = org[0]+ray[0]*p,org[1]+ray[1]*p,org[2]+ray[2]*p
        if (-2.6<x<2.65 and abs(y)<1.25 and h<1.85) or change(mask,x,y):
            return True
    return False


@njit(cache=True)
def corridor(t,ray,org,s,cams,dist,priority):
    # Test the actual virtual sightline. A nearer return on a *source*
    # ray may hide an empty part of this line. Separate a crossing surface
    # from the lack of a free measurement. Use dense causal time samples.
    length = s*math.sqrt(ray[0]**2+ray[1]**2+ray[2]**2)
    stop = length-(.12+.009*length)
    steps = max(1,math.ceil(min(length,32.)/.21+max(0.,length-32.)/.55))
    step = stop/steps
    longest = gap = total = 0.
    extra = 0
    for n in range(steps,0,-1):
        a = s*(n*step/length)
        x,y,h = org[0]+a*ray[0],org[1]+a*ray[1],org[2]+a*ray[2]
        here = inspect(x,y,h,cams[0],dist[t],FC,False)
        if (here>0 and here&1) or (here<0 and -2.6<x<2.65 and abs(y)<1.25 and h>=1.85):
            gap = 0.
            continue
        free = 0
        cross = int(here>0 and (here&4)>0)
        for j in priority:
            v = inspect(x,y,h,cams[j],dist[t-j],FC,False)
            if v>0:
                if v&2:
                    free += 1
                    if free==2:
                        break
                elif v&4:
                    cross += 1
        if free>=2:
            extra += 1
            gap = 0.
            continue
        if cross>=2:
            return -1.,total,extra
        gap += step
        total += step
        longest = max(longest,gap)
        if longest>2.5 or total>3.5:
            break
    return longest,total,extra


@njit(cache=True,parallel=True)
def screen(t,f,rows,mesh,mid,mode,field,grid,org,cams,d,raw,vec,mounts,guard,priority):
    # 1: measured point; 2: same-time continuous source face.
    out = np.zeros((len(f),12),np.float32)
    for i in prange(len(f)):
        ray = grid[f[i]]
        key,age,s,hits,span,colors,side,old,near,tight,err,now,current_side = rows[i]
        shape = 1
        if s<=0 and mode[i]>=2 and mesh[i]>0:
            shape,key,s,age = 2,mid[i],mesh[i],0
            side = support(t,int(key),d,vec,mounts,guard,raw)
        if s<=0:
            continue
        out[i,0] = -1
        if side<0 or occupied(ray,org,s,guard[t]):
            continue
        # Check both all current points and the current mesh independently.
        out[i,0] = -2
        eps = .045+.005*s
        if (now>0 and now+eps<s) or (mesh[i]>0 and mesh[i]+eps<s) or near>0:
            continue
        x,y,h = org[0]+s*ray[0],org[1]+s*ray[1],org[2]+s*ray[2]
        out[i,0] = -3
        if h<-.22:
            continue
        nearby,closer,across,aligned = context(f[i],s,field)
        live = (age==0 or (now>0 and abs(now-s)<eps) or (mesh[i]>0 and abs(mesh[i]-s)<eps))
        stable = hits>=3 and span>=4 and colors>=3 and tight>=1
        dense = hits>=5 and span>=7 and colors>=4 and tight>=2
        # At a discontinuity, do not bridge from the far side. Ask for
        # a locally supported side or an independently repeated close hit.
        if closer>=4 or (closer>=2 and nearby<3):
            continue
        if not (across or nearby>=3 or (stable and aligned>=1) or (dense and not closer)):
            continue
        out[i,0] = -4
        if shape==2:
            if side<3 or nearby<4 or not across or closer:
                continue
        elif side<2 and not (colors>=2 and tight>=1 and err<.16 and aligned>=2):
            continue
        if not live and not (stable or (colors>=2 and tight>=1 and span>=3 and
                                         nearby>=4 and across and side>=4)):
            continue
        if not live and .22<h<4.2 and not (dense or (stable and nearby>=4 and across)):
            continue
        out[i,0] = -5
        obs = inspect(x,y,h,cams[0],d[t],FC,True)
        if not live and (obs<0 or (obs&2 and not obs&4)):
            continue
        if age>0 and h<4.2 and not live and not (obs&4) and not dense:
            continue
        out[i,0] = -6
        gap,blind,extra = corridor(t,ray,org,s,cams,d,priority)
        if gap<0:
            continue
        out[i,0] = -7
        if gap>0:
            # Require a supported front layer on the target footprint. No
            # extrapolation across a silhouette, no relaxing moving masks.
            local = (nearby>=4 and across>0 and closer==0 and side>=3)
            repeated = (stable and aligned>=2 and closer<=1 and err<.24)
            if not (local or repeated):
                continue
            allowed = min(2.5,.65+.055*s) if (dense and local) else min(1.25,.43+.035*s)
            if gap>allowed or blind>allowed*1.5:
                continue
        out[i,0] = shape
        out[i,1] = key
        out[i,2] = age
        out[i,3] = s
        out[i,4] = gap
        out[i,5] = blind
        out[i,6] = extra
        out[i,7] = nearby
        out[i,8] = aligned
        out[i,9] = closer
        out[i,10] = live
        out[i,11] = obs
    return out


def run():
    isolated()
    cfg = verify(SAMPLES)
    for path in DEPS:
        assert cfg['dependencies'][path.name]==digest(path/'frozen.json')
        verify(path)
    rig,poses,view,_,vec,_ = load_rig()
    dist,raw,guard = inputs()
    SIGHT.mkdir()
    grid = grid_for(rig).reshape(-1,3)
    totals = np.zeros(10,'int64')
    for t in range(N):
        with np.load(file_at(SAMPLES,t)) as a:
            f,mesh,mid,mode,r = (a[k] for k in ('f','mesh','mid','mode','rows'))
        ok,field = known_depth(t,rig,view,vec,dist[t])
        np.testing.assert_array_equal(f,np.flatnonzero(~ok))
        rival = np.where((mesh>0)&((r[:,2]<=0)|(mesh<r[:,2])),mesh,r[:,2])
        field.flat[f] = np.where((r[:,11]>0)&((rival<=0)|(r[:,11]<rival)),r[:,11],rival)
        steps = np.arange(min(t,HORIZON)+1)
        cams = (np.linalg.inv(poses[t])@poses[t-steps])[:,None]@rig['mounts']
        cams[0] = rig['mounts']
        # Start with displaced viewpoints on both sides of a short interval.
        pref = [v for v in (3,8,14,21,30,40,50) if v<=t]
        priority = np.asarray(pref+[v for v in steps[1:] if v not in pref],'i')
        answer = screen(t,f,r,mesh,mid,mode,field,grid,view[:3,3],cams,dist,raw,vec,
                        rig['mounts'],guard,priority)
        reason = answer[:,0].astype('int8')
        totals += np.bincount(reason+7,minlength=10)
        take = reason>0
        add = answer[take]
        assert (add[:,2]<=min(t,HORIZON)).all() and (add[:,1]>=0).all()
        np.savez_compressed(file_at(SIGHT,t),flat=f[take],owner=add[:,1].astype('i'),
                 age=add[:,2].astype('B'),z=add[:,3],kind=reason[take],evidence=add[:,4:],decision=reason)
    freeze(SIGHT,back=8,prior=digest(SAMPLES/'frozen.json'),future=0,horizon=HORIZON,
           fields=['gap','blind','past_steps','nearby','aligned','closer','live','endpoint'])
    print('reasons -7 to 2',totals)


if __name__=='__main__':
    run()
