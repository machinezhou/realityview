"""Locate remaining motion vetoes in the frozen result; no changes to inference."""
import math
from collections import Counter
from pathlib import Path

from numba import njit
from common import BASE,N,np,cv,verify,camera,digest,meta,save,file_at
from env_body import CHANGE,STATIC,ADD,OLD,sources
from env_body_review import SCENE,OUTDIR,boxes,tags,motion_audit
from env_fusion import FUSED
from env_history import HIST
from env_motion import OFFSET,RES,column
from environment import CAND,check_sources,grid_for,setup_view,rig_table


@njit(cache=True)
def evidence(field,x,y):
    u,v = column(x,y)
    if 0<=u<2*OFFSET and 0<=v<2*OFFSET:
        return field[u,v]
    return 0


@njit(cache=True)
def first_veto(f,z,age,mode,rays,origin,masks,transforms):
    # Only consider rows already stopped with -6. By construction no earlier
    # depth or free-space veto could have halted those rays.
    result = np.zeros(len(f),'uint8')
    for i in range(len(f)):
        ray = rays[f[i]]
        norm = math.sqrt(ray[0]**2+ray[1]**2+ray[2]**2)
        depth = 98/norm if mode[i]==6 else z[i]
        if mode[i]==5:
            x,y,h = origin+ray*depth
            if h<4.2:
                tr = transforms[age[i]]
                a = tr[0,0]*x+tr[0,1]*y+tr[0,2]*h+tr[0,3]
                b = tr[1,0]*x+tr[1,1]*y+tr[1,2]*h+tr[1,3]
                support = evidence(masks[age[i]],a,b)|evidence(masks[0],x,y)
                if support:
                    result[i] = 1 if support==2 else 2
                    continue
        length = depth*norm
        steps = max(1,math.ceil(min(length,32.)/.21+max(0.,length-32.)/.55))
        end = 1-(.12+.009*length)/length
        for n in range(steps,0,-1):
            x,y,h = origin+ray*(depth*n/steps*end)
            if -2.6<x<2.65 and abs(y)<1.25 and h<1.85:
                result[i] = 5
                break
            if h<4.2:
                reason = evidence(masks[0],x,y)
                if reason:
                    result[i] = 3 if reason==2 else 4
                    break
    return result


def run():
    ref = meta(OUTDIR/'audit.json')
    assert digest(ADD/'frozen.json')==ref['frozen']
    for folder in (CAND,HIST,STATIC,FUSED,CHANGE,ADD):
        verify(folder)
    rig = camera()
    poses = check_sources()
    vec,_ = rig_table(rig)
    origin = setup_view(rig,8)[:3,3]
    rays = grid_for(rig).reshape(-1,3)
    bounds = boxes(meta(SCENE)['actors'])
    masks = np.zeros((N,2*OFFSET,2*OFFSET),'uint8')
    summary,rows = Counter(),[]
    case = {}
    for t in range(N):
        d = np.load(BASE/f'distance/{t:03d}.npy',mmap_mode='r')
        group = tags(t)
        _,other,only = motion_audit(t,rig,vec,group,d,bounds)
        with np.load(file_at(CHANGE,t)) as m:
            masks[t] = m['dynamic']+only
            keep = np.setdiff1d(m['seeds'],m['removed'])
            # A real programmed actor can cross the expanded mask. Check
            # whether a retained seed actually contains a host-body hit.
            q = (group[:,::2,::2]==14)&(d[:,::2,::2]>.25)
            p = vec[:,::2,::2][q]*d[:,::2,::2][q][:,None]+rig['mounts'][np.where(q)[0],:3,3]
            near = ((p[:,2]>.16)&(p[:,2]<4.2)&
                    (p>=bounds[0][0]).all(1)&(p<=bounds[0][1]).all(1))
            u,v = np.rint(p[near,:2]*RES).astype(int).T+OFFSET
            remaining = np.isin(u*2*OFFSET+v,keep)
            assert not remaining.any()
        with np.load(file_at(CAND,t)) as a,np.load(file_at(HIST,t)) as h, \
             np.load(file_at(FUSED,t)) as b,np.load(file_at(STATIC,t)) as s:
            f,z,mode,why = a['f8'],a['z8'],b['decision'][:,0],s['why']
            hist = h['i']
            use = mode[hist]==5
            age = np.zeros_like(mode)
            age[hist[use]],z[hist[use]] = h['age'][use],h['z'][use]
        if t==55:
            mask = np.zeros((480,832),'uint8')
            mask.flat[f] = 1
            mask.flat[sources(OLD,t)['flat']] = 0
            _,component = cv.connectedComponents(mask)
            selected = component==component[311,509]
            with np.load(file_at(ADD,t)) as add:
                selected.flat[add['flat']] = False
            case = {str(k):int((why[selected.flat[f]]==k).sum()) for k in np.unique(why[selected.flat[f]])}
        ix = why==-6
        reason = first_veto(f[ix],z[ix],age[ix],mode[ix],rays,origin,
                            masks[t::-1],np.linalg.inv(poses[t::-1])@poses[t])
        assert np.all(reason>0)
        rejected = f[ix][(reason==1)|(reason==3)]
        x,y = rejected%832,rejected//832
        row = dict(surface=int((reason==1).sum()),sight=int((reason==3).sum()),
                   left=int((x<416).sum()),right=int((x>=416).sum()),
                   upper=int((y<240).sum()),lower=int((y>=240).sum()))
        summary.update(row)
        rows.append(dict(t=t,**row))
    save(OUTDIR/'scan.json',dict(summary=summary,case=case,frames=rows,
         script=digest(Path(__file__)),audit=digest(OUTDIR/'audit.json')))
    print('Non-traffic vetoes',summary,'5.5s remaining reasons',case)


if __name__=='__main__':
    run()
