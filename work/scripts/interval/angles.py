"""Look back in the measured camera trajectory. No simulator labels or target images."""
import math
from numba import njit, prange
from common import np, cv, frame
from paired_common import FC

P=768*768

@njit(cache=True,inline='always')
def project(m,x,y,z):
    u=x-m[0,3]
    v=y-m[1,3]
    w=z-m[2,3]
    a=u*m[0,0]+v*m[1,0]+w*m[2,0]
    b=u*m[0,1]+v*m[1,1]+w*m[2,1]
    c=u*m[0,2]+v*m[1,2]+w*m[2,2]
    h=math.sqrt(a*a+b*b)
    r=FC*math.atan2(h,c)
    if r>378:
        return 0.,0.,0.
    return 383.5+a*r/max(1.e-9,h),383.5+b*r/max(1.e-9,h),math.sqrt(h*h+c*c)

@njit(cache=True)
def strength(origin,ray,d,cams,idx,ranges):
    # Each previous rig is expressed in current coordinates. Rotation alone
    # cannot create parallax. Reject camera rays missing the same surface.
    x=origin[0]+d*ray[0]
    y=origin[1]+d*ray[1]
    z=origin[2]+d*ray[2]
    best=0.
    for j in range(4):
        m=cams[j]
        u,v,r=project(m,x,y,z)
        if r<.25 or r>120:
            continue
        q=j*P+round(v)*768+round(u)
        if idx[q]<0:
            continue
        residual=abs(ranges[q]-r)/(.12+.12*r)
        if residual>=1:
            continue
        cs=(ray[0]*(x-m[0,3])+ray[1]*(y-m[1,3])+ray[2]*(z-m[2,3]))/r
        sn=math.sqrt(max(0.,1.-cs*cs))
        if sn<.022:
            continue
        quality=min(sn/.24,1.)*(1.-.55*residual)
        best=max(quality,best)
    return best

@njit(cache=True,inline='always')
def gray(img,j,u,v):
    ix,iy=int(u),int(v)
    du,dv=u-ix,v-iy
    p=j*P+iy*768+ix
    return (1-dv)*((1-du)*img[p]+du*img[p+1])+dv*((1-du)*img[p+768]+du*img[p+769])

@njit(cache=True)
def patch(k,origin,vec,d,cam,j,now,past):
    # Five by five spherical patch, locally constant range. Downweight
    # exposure offsets, and reject patches with almost no usable contrast.
    avg=0.
    err=0.
    energy=0.
    level=0.
    for iy in range(-2,3):
        for ix in range(-2,3):
            p=k+iy*768+ix
            x=origin[0]+d*vec[p,0]
            y=origin[1]+d*vec[p,1]
            z=origin[2]+d*vec[p,2]
            u,v,r=project(cam,x,y,z)
            if r<=.25:
                return 1e4
            a=float(now[p])
            diff=a-gray(past,j,u,v)
            level+=a
            energy+=a*a
            avg+=diff
            err+=diff*diff
    if energy/25.-(level/25.)**2 < 16.:
        return 1e4
    return math.sqrt(max(0.,err/25.-.8*(avg/25.)**2))

@njit(cache=True)
def check(k,origin,vec,a,b,cams,now,past):
    if min(k%768,k//768%768)<2 or max(k%768,k//768%768)>765:
        return 0
    # Use a shared lens for both hypotheses. No range from the witness frame
    # participates in this comparison. Require distinct image predictions.
    best=0.
    chosen=-1
    for j in range(4):
        x,y,z=vec[k,0],vec[k,1],vec[k,2]
        u,v,r=project(cams[j],origin[0]+a*x,origin[1]+a*y,origin[2]+a*z)
        p,q,s=project(cams[j],origin[0]+b*x,origin[1]+b*y,origin[2]+b*z)
        if min(r,s)<.25 or (p-u)**2+(q-v)**2<1:
            continue
        quality=1./(1.+(u-383.5)**2+(v-383.5)**2)
        if quality>best:
            chosen=j
            best=quality
    if chosen<0:
        return 0
    j=chosen
    ea=patch(k,origin,vec,a,cams[j],j,now,past)
    eb=patch(k,origin,vec,b,cams[j],j,now,past)
    if max(ea,eb)>=1e4 or min(ea,eb)>16 or abs(ea-eb)<max(2.,.25*max(ea,eb)):
        return 2
    return 1 if eb<ea else -1

@njit(cache=True,parallel=True)
def choose(keys,a,b,sa,sb,vec,origins,cams,idx,ps,pl,extra,now,past):
    w=np.zeros(len(keys),np.float32)
    status=np.zeros(len(keys),np.int8)
    for i in prange(len(keys)):
        k=keys[i]
        o=origins[k//P]
        sl=strength(o,vec[k],b[i],cams[1],idx,pl)
        if sl<=0:
            continue
        ss=strength(o,vec[k],a[i],cams[0],idx,ps)
        # Prefer the recent estimate in a tie. Compare parallax and matching
        # confidence smoothly; if measurements conflict run.py selects one.
        la=sl*math.sqrt(min(1.,sb[i]))
        sh=max(.12,ss*math.sqrt(min(1.,sa[i])))
        prob=la**2/(la**2+1.15*sh**2)
        w[i]=prob
        status[i]=3
        if extra:
            hit=check(k,o,vec,a[i],b[i],cams[2],now,past)
            status[i]=hit
            if hit==-1:
                w[i]=0.
            if hit==1:
                w[i]=1.
    return w,status

class Observer:
    def __init__(self,root,poses,rig,v,idx):
        self.path=root/'a/distance'
        self.poses=poses.astype('d')
        self.mount=rig['mounts'].astype('d')
        self.origins=self.mount[:,:3,3].copy()
        self.vec=v.reshape(-1,3)
        self.idx=idx.ravel()

    def weights(self,t,f,s,h,q,r,arm):
        extra=arm=='witness'
        lag=min(t,30)
        other=lag//2
        if other==6:
            other=5
        if t<=6:
            assert not len(f)
            return np.empty(0,'f'),{}
        assert 0<other<lag and other!=6
        refs=[t-6,t-lag,t-other]
        cams=(np.linalg.inv(self.poses[t])@self.poses[refs])[:,None]@self.mount
        def ranges(i):
            return np.load(self.path/f'{i:03d}.npy',mmap_mode='r').ravel()
        def mono(i):
            if not extra:
                return np.empty(0,'B')
            return cv.cvtColor(frame(i).reshape(-1,768,3),cv.COLOR_BGR2GRAY).ravel()
        w,c=choose(f,s,h,q,r,self.vec,self.origins,cams,self.idx,ranges(refs[0]),
                   ranges(refs[1]),extra,mono(t),mono(t-other))
        return w,dict(long_supported=int((c!=0).sum()) if not extra else int((w>0).sum()+(c==-1).sum()),
                      witness_lag=other if extra else 0,photo_short=int((c==-1).sum()),
                      photo_long=int((c==1).sum()),photo_unclear=int((c==2).sum()))
