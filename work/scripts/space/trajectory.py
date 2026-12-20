"""Only evaluation can compare trajectories, after both memories have been frozen."""
from common import BASE, N, verify, np, meta, save, file_at, digest
import cv2 as cv

a,b = BASE/'study/visual5', BASE/'product/visual5'
for p in [a,b]:
    assert verify(p)['pose']==digest(p/'pose.npy')
ref,pred = (np.load(p/'pose.npy') for p in (a,b))
err = np.linalg.inv(ref)@pred
dist = np.linalg.norm(err[:,:3,3],axis=1)
angles = np.rad2deg(np.arctan2(err[:,1,0],err[:,0,0]))
windows = {}
for gap in (1,5,20,50):
    d,e = [np.linalg.inv(p[gap:])@p[:-gap] for p in (ref,pred)]
    dx = np.linalg.norm(d[:,:3,3]-e[:,:3,3],axis=1)
    windows[gap] = dict(mean=float(dx.mean()),max=float(dx.max()))
def dense(p,t):
    m = np.full(480*832,-1,'i')
    with np.load(file_at(p,t)) as f:
        m[f['flat']] = f['owner']+f['age'].astype('i')*4*768**2
    return m
rows = []
for t in range(N):
    l,r = dense(a,t),dense(b,t)
    rows.append(dict(common=int(((l>=0)&(r>=0)).sum()),different=int((l!=r).sum()),t=t))
summary = dict(position_rmse=float(np.mean(dist**2)**.5),end=float(dist[-1]),end_deg=float(angles[-1]),
               changed=sum(x['different'] for x in rows),windows=windows)
print(summary)
save(BASE/'review/trajectory.json',dict(summary=summary,rows=rows,distance=dist.tolist(),yaw=angles.tolist()))
