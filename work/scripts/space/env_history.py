"""Historical surface confirmation for an 8 m Follow view, past frames only."""
import math
from numba import njit
from common import np,BASE,N,SIZE,frame,file_at,verify,digest,freeze,camera,isolate
from environment import (STUDY, CAND, grid_for, setup_view, check_sources, rig_table,
                         sky_table, target_vectors, points, raster)
from env_visibility import VIS

HIST = STUDY/'env_history8'
LAGS = (2,4,6,8,10,12,14,16,18,20,23,26,30,35,40,45,50)


@njit(cache=True)
def cluster(z,ids,kind,color,age):
    # Independent hits with nearby 3-D position and compatible RGB. Prefer
    # well-sampled surfaces, then the most recent view in the nearest cluster.
    n,total = z.shape
    result = np.zeros((total,6),np.float32)
    for i in range(total):
        cutoff = 1.e4
        strength = 0
        for j in range(n-1):
            s = z[j,i]
            eps = .045+.008*s
            if s<=0 or s>cutoff+eps:
                continue
            hits = 1
            last = 0
            for k in range(j+1,n):
                if abs(s-z[k,i])>eps:
                    continue
                e = 0
                for c in range(3):
                    e += abs(float(color[j,i,c])-float(color[k,i,c]))
                if e>78:
                    continue
                hits += 1
                last = k
            if hits<2 or age[last]-age[j]<3:
                continue
            if s>=cutoff-eps and hits<=strength:
                continue
            cutoff,strength = s,hits
            result[i,0],result[i,1],result[i,2] = s,ids[j,i],kind[j,i]
            result[i,3],result[i,4],result[i,5] = age[j],age[last],hits
    return result


def run():
    isolate()
    rig = camera()
    poses = check_sources()
    assert verify(VIS)['candidates']==digest(CAND/'frozen.json')
    verify(CAND)
    vec,factor = rig_table(rig)
    camera8 = setup_view(rig,8)
    origins = rig['mounts'][:,:3,3]
    sky = sky_table(grid_for(rig),rig['mounts'])
    vectors,_ = target_vectors(vec,origins,camera8)
    HIST.mkdir()
    for t in range(N):
        with np.load(file_at(CAND,t)) as c:
            f,sky_now = c['f8'],c['sky8']
        holes = np.zeros((480,832),bool)
        holes.flat[f] = True
        levels = []
        sky_id = np.full(len(f),-1,'i')
        sky_age = np.zeros(len(f),'uint8')
        count = np.zeros(len(f),'uint8')
        dirs = sky.reshape(4,-1)[:,f]
        for lag in LAGS:
            if lag>t:
                break
            r = np.load(BASE/f'distance/{t-lag:03d}.npy')
            m = np.linalg.inv(poses[t-lag])@poses[t]@camera8
            if np.max(abs(m[:3,:3]-camera8[:3,:3]))<1.e-7:
                v = vectors
                offsets = (origins-m[:3,3])@m[:3,:3]
            else:
                v,offsets = target_vectors(vec,origins,m)
            uvz = points(r.ravel(),v,offsets,rig['mid_k'],832,480,np.empty(0,'f'))
            axis = (factor*r).ravel()
            alt = (origins[:,2,None,None]+vec[...,2]*r).ravel()
            z,idx,mode = raster(uvz,r.ravel(),axis,alt,holes,SIZE)
            ids = idx.ravel()[f]
            levels.append((z.ravel()[f],ids,mode.ravel()[f],frame(t-lag).reshape(-1,3)[ids]))
            # This capture has constant heading. Never transfer sky across rotation.
            if np.max(abs(m[:3,:3]-camera8[:3,:3]))<1.e-7:
                valid = (dirs>=0)&(axis[dirs]>999)
                hit = valid.any(axis=0)&(sky_now<0)
                new = hit&(count==0)
                sky_id[new] = dirs[np.argmax(valid[:,new],axis=0),new]
                sky_age[new] = lag
                count[hit] += 1
        if len(levels)>1:
            data = cluster(*[np.stack(a) for a in zip(*levels)],np.asarray(LAGS,'i'))
        else:
            data = np.zeros((len(f),6),'f')
        i = np.flatnonzero(data[:,0]>0)
        s = np.flatnonzero(count>=2)
        np.savez(file_at(HIST,t),i=i.astype('i'),z=data[i,0],ids=data[i,1].astype('i'),
                 mode=data[i,2].astype('uint8'),age=data[i,3].astype('uint8'),
                 proof=data[i,4].astype('uint8'),hits=data[i,5].astype('uint8'),
                 sky=s.astype('i'),sid=sky_id[s],sage=sky_age[s],seen=count[s])
    freeze(HIST,candidates=digest(CAND/'frozen.json'),lags=LAGS,back=8,future=0)
    print('Past observations frozen',N)


if __name__=='__main__':
    run()
