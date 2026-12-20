"""Causal SE(2) odometry. Reuse the original ground consensus and add
short loop constraints to reduce drift, with no motion sensors."""
from common import BASE,CAM,N,isolate,digest,save,np,cv,camera
import vision_odometry as vo
from pathlib import Path
from scipy.optimize import least_squares


def solve(frames, mounts, ground):
    maps = [vo.grid(m,b,ground) for m,b in zip(mounts,vo.PATCHES)]
    seq = [np.eye(4)]
    raw = [np.eye(4)]
    prev,log = [],[]
    for t in range(N):
        strips = vo.strips(t,maps,frames)
        if t:
            terms = []
            for age in range(1,min(3,t)+1):
                try:
                    pairs = vo.pairs(prev[-age],strips)
                    delta,s = vo.motion(pairs)
                except ValueError:
                    if age==1:
                        raise
                    continue
                if age==1:
                    raw.append(raw[-1]@delta)
                    guess = seq[-1]@delta
                    state = s
                # Reproject inlier positions onto one common ground tangent.
                match = np.linalg.norm(pairs[:,2:4]@delta[:2,:2].T+delta[:2,3]-pairs[:,:2],axis=1)<.045
                p,q = pairs[match,:2],pairs[match,2:4]
                terms.append((p@seq[-age][:2,:2].T+seq[-age][:2,3],q,pairs[match,4:5]**2))
            def to_pose(x):
                c,s = np.cos(x[2]),np.sin(x[2])
                return np.array([[c,-s,0,x[0]],[s,c,0,x[1]],[0,0,1,0],[0,0,0,1]])
            def residual(x):
                m = to_pose(x)
                return np.concatenate([((q@m[:2,:2].T+m[:2,3]-p)*w).ravel() for p,q,w in terms])
            x0 = [*guess[:2,3],np.arctan2(guess[1,0],guess[0,0])]
            opt = least_squares(residual,x0,loss='soft_l1',f_scale=.008,max_nfev=12)
            seq.append(to_pose(opt.x))
            log.append(dict(**state,links=[len(p) for p,_,_ in terms]))
        prev = (prev+[strips])[-3:]
    return np.stack(raw),np.stack(seq),log


if __name__=='__main__':
    cv.setRNGSeed(0)
    isolate()
    from common import meta
    rig = camera()
    raw,poses,stats = solve(meta(CAM/'streams.json'),rig['mounts'],rig['mid'][2,3]-6)
    out = BASE/'motion'
    np.savez(out/'poses.npz',raw=raw,pose=poses)
    save(out/'record.json',dict(stream=digest(CAM/'streams.json'),steps=stats,lookahead=0,
         code=digest(Path(__file__)),vo=digest(Path(vo.__file__)),poses=digest(out/'poses.npz')))
    print(poses[-1])
