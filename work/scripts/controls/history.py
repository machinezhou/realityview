"""Single history index per frame. A fixed mechanical diagnostic, no Follow or source GT."""
from common import *
from synthetic import setup
from paired_common import FC
from numba import njit,prange
import math


@njit(parallel=True)
def counts(t,keys,d,vec,idx,mount,tr):
    # Sample all four primary-view banks on a fixed stride. Use P as a proxy
    # for visibility, accepting the same time-independent relative tolerance.
    ans=np.zeros(len(tr),'i4')
    for h in prange(1,len(tr)):
        m=tr[h]
        hits=0
        for k in keys:
            v=vec[k]
            cam=mount[k//589824]
            x,y,z=cam[0,3]+d[t,k]*v[0],cam[1,3]+d[t,k]*v[1],cam[2,3]+d[t,k]*v[2]
            xp=m[0,0]*x+m[0,1]*y+m[0,2]*z+m[0,3]
            yp=m[1,0]*x+m[1,1]*y+m[1,2]*z+m[1,3]
            zp=m[2,0]*x+m[2,1]*y+m[2,2]*z+m[2,3]
            vx=m[0,0]*v[0]+m[0,1]*v[1]+m[0,2]*v[2]
            vy=m[1,0]*v[0]+m[1,1]*v[1]+m[1,2]*v[2]
            vz=m[2,0]*v[0]+m[2,1]*v[1]+m[2,2]*v[2]
            for j in range(4):
                b=mount[j]
                dx,dy,dz=xp-b[0,3],yp-b[1,3],zp-b[2,3]
                r=math.sqrt(dx*dx+dy*dy+dz*dz)
                if r<=.25 or r>120 or abs(vx*dx+vy*dy+vz*dz)>r*math.cos(math.radians(8.)):
                    continue
                c=dx*b[0,2]+dy*b[1,2]+dz*b[2,2]
                a=dx*b[0,0]+dy*b[1,0]+dz*b[2,0]
                f=dx*b[0,1]+dy*b[1,1]+dz*b[2,1]
                length=math.sqrt(a*a+f*f)
                rho=FC*math.atan2(length,c)
                if rho>=382:
                    continue
                q=j*589824+round(383.5+a*rho/max(1.e-8,length))+768*round(383.5+f*rho/max(1.e-8,length))
                if idx[q]>=0 and abs(d[t-h,q]-r)<=.10*r:
                    hits+=1
                    break
        ans[h]=hits
    return ans


isolate()
rig=camera()
path=BASE/'motion/poses.npz'
m=meta(BASE/'motion/record.json')
assert digest(path)==m['poses'] and m['stream']==digest(CAM/'streams.json')
poses=np.load(path)['pose']
ref=meta(BASE/'road.json')['source_range']
assert len(ref)==N and ref==[digest(BASE/f'distance/{t:03d}.npy') for t in range(N)]
d=np.stack([np.load(BASE/f'distance/{t:03d}.npy').ravel() for t in range(N)])
v,_=rays()
vec=np.stack([v@cam[:3,:3].T for cam in rig['mounts']]).reshape(-1,3)
idx=setup(rig)[1].ravel()
sel=np.arange(len(idx)).reshape(4,768,768)[:,::5,::5].ravel()
sel=sel[idx[sel]>=0]
rows=[]
for t in range(N):
    lag=np.arange(min(t,50)+1)
    tr=np.linalg.inv(poses[t])@poses[t-lag]
    keys=sel[(d[t,sel]>=20)&(d[t,sel]<=120)]
    a=counts(t,keys,d,vec,idx,rig['mounts'],tr)
    h=int(a.argmax()) if a.max() else min(t,6)
    rows.append(dict(t=t,n=len(keys),lag=h,hits=a.tolist()))
save(BASE/'new/history.json',dict(protocol=digest(Path(__file__)),camera=m['stream'],pose=m['poses'],
     distances=ref,selection=rows,lookahead=0))
print('PASS history',BASE.name,np.median([r['lag'] for r in rows]))
