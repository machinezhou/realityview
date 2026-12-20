"""Separate actual displacement from changes in depth on an anchored surface."""
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from common import BASE,N,cv,camera,verify,isolate,digest,freeze,file_at
from environment import STUDY,check_sources,rig_table
from env_body import CHANGE
from env_motion import RES,OFFSET,expand

SHIFT = STUDY/'shift_change8'
LAGS = (3,6,9)
UNKNOWN,TRANSLATING,ANCHORED = 0,1,2
VOXEL = .16


def surface(t,mounts,vec,pose):
    # One vote per world voxel instead of weighting by lens density.
    d = np.load(BASE/f'distance/{t:03d}.npy',mmap_mode='r')[:,::2,::2]
    p = vec[:,::2,::2]*d[...,None]+mounts[:,None,None,:3,3]
    x,y,h = p.transpose(3,0,1,2)
    valid = (d>.25)&(d<61)&(h>.28)&(h<4.2)
    valid &= ~((x>-2.6)&(x<2.65)&(abs(y)<1.25)&(h<1.85))
    xyz = p[valid]
    world = xyz@pose[:3,:3].T+pose[:3,3]
    ix = np.rint(world/VOXEL).astype('int64')
    key = (ix[:,0]*8192+ix[:,1])*8192+ix[:,2]
    keep = np.unique(key,return_index=True)[1]
    return xyz[keep],world[keep]


def hypotheses():
    # Displacements over one lag. Each hypothesis must fit the same surface
    # at three earlier instants, along one direction at constant speed.
    angle = np.arange(24)*np.pi/12
    unit = np.column_stack([np.cos(angle),np.sin(angle),np.zeros_like(angle)])
    offsets = [unit*d for d in (.24,.45,.75,1.05,1.35,1.65,2.1,2.7,3.6,4.5)]
    return np.concatenate([np.zeros((1,3)),*offsets])


OFFSETS = hypotheses()


def evidence(points,history):
    if len(points)<6 or len(history)!=len(LAGS):
        return np.zeros(9,'f')
    # A bounded, deterministic sample of the local 3-D patch.
    p = points[np.linspace(0,len(points)-1,min(80,len(points)),dtype=int)]
    scores,baseline = [],[]
    for lag,tree in zip(LAGS,history):
        query = p[None]-OFFSETS[:,None,:]*(lag/LAGS[0])
        d = tree.query(query,k=1,distance_upper_bound=1.05)[0]
        scores.append(np.mean(np.maximum(0,1-(d/.4)**2),axis=1))
        baseline.append(d[0])
    scores = np.array(scores)
    # Favor the poorest lag so an accidental alignment is insufficient.
    strength = .5*scores.min(0)+.5*scores.mean(0)
    best = 1+strength[1:].argmax()
    d = np.array(baseline)
    anchored = np.mean((d<.28).sum(0)>=2)
    envelope = np.min(np.mean(d<.9,axis=1))
    return np.array([len(p),strength[0],strength[best],anchored,envelope,
                     *OFFSETS[best,:2],np.ptp(p[:,2]),p[:,2].max()],'f')


def classify(e):
    n,fixed,shift,anchors,envelope,dx,dy,span,top = e
    if n<6:
        return UNKNOWN
    if shift>=.42 and shift>fixed+.14:
        return TRANSLATING
    # Only release the broad motion margin when a stable surrounding
    # surface is supported. A newly exposed or sparse region stays guarded.
    if n>=14 and anchors>=.5 and envelope>=.75 and shift<=fixed+.09:
        return ANCHORED
    return UNKNOWN


def partition(keys,local,world,history):
    grid = np.zeros((2*OFFSET,2*OFFSET),'uint8')
    grid.flat[keys] = 1
    _,regions = cv.connectedComponents(cv.dilate(grid,np.ones((5,5),'uint8')))
    groups = regions.ravel()[keys]
    metrics = np.zeros((len(keys),9),'f')
    states = np.full(len(keys),UNKNOWN,np.uint8)
    if len(history)!=len(LAGS):
        return states,groups,metrics
    tree = cKDTree(local[:,:2])
    for group in np.unique(groups):
        sel = groups==group
        xy = (np.column_stack(np.unravel_index(keys[sel],grid.shape))-OFFSET)/RES
        indices = tree.query_ball_point(xy,r=.85)
        sample = np.unique(np.concatenate(indices).astype('i'))
        e = evidence(world[sample],history)
        metrics[sel] = e
        states[sel] = classify(e)
    return states,groups,metrics


def protection(keys,states):
    # Keep the original dilation for motion and ambiguity, and protect the
    # changed cells and one neighbour even for stable surroundings.
    core = np.zeros((2*OFFSET,2*OFFSET),'uint8')
    core.flat[keys[states!=ANCHORED]] = 1
    wide = expand(core)
    core.flat[keys] = 1
    return wide | cv.dilate(core,np.ones((3,3),'uint8'))


def run():
    isolate()
    rig = camera()
    poses = check_sources()
    vec,_ = rig_table(rig)
    verify(CHANGE)
    SHIFT.mkdir()
    trees = {}
    summary = Counter()
    for t in range(N):
        local,world = surface(t,rig['mounts'],vec,poses[t])
        history = [trees[t-k] for k in LAGS if t>=k]
        with np.load(file_at(CHANGE,t)) as b:
            keys = np.setdiff1d(b['seeds'],b['removed'])
            old = b['dynamic']
        states,groups,scores = partition(keys,local,world,history)
        dynamic = protection(keys,states)
        assert np.all(dynamic<=old) and dynamic.ravel()[keys].all()
        np.savez_compressed(file_at(SHIFT,t),dynamic=dynamic,keys=keys,state=states,
                            group=groups,metrics=scores)
        summary.update(states.tolist())
        trees[t] = cKDTree(world)
        trees.pop(t-max(LAGS),None)
    freeze(SHIFT,back=8,prior=digest(CHANGE/'frozen.json'),voxel=VOXEL,lags=LAGS,
           future=0,seed=None,poses=digest(STUDY/'native5/pose.npy'))
    print('Uncertain, moving and stationary-context seeds',summary)


if __name__=='__main__':
    run()
