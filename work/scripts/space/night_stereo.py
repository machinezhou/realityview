"""Angular epipolar rectification for equidistant cameras on a rigid rig.
Disparity is an ANGLE. Both triangulated outputs are along unit rays."""
from common import cv,np,pixels
from scipy.optimize import least_squares

WIDTH = 576
FOCAL = WIDTH/np.pi
PAIRS = ((0,2),(0,3),(1,2),(1,3))
ALPHA = (np.arange(WIDTH,dtype='f')-(WIDTH-1)/2)/FOCAL


def rectify(m,n):
    b = n[:3,3]-m[:3,3]
    length = np.linalg.norm(b)
    if length<.05:
        return None
    a = b/length
    u = m[:3,2]+n[:3,2]
    u = u-a*np.dot(a,u)
    if np.linalg.norm(u)<.2:
        u = np.cross(a,[0.,0.,1.])
    u /= np.linalg.norm(u)
    v = np.cross(a,u)
    beta = np.arange(-WIDTH,WIDTH,dtype='f')/FOCAL
    orth = np.cos(beta[:,None])*u+np.sin(beta[:,None])*v
    # Remove unused rows, retaining their epipolar order.
    center = np.array([m[:3,2],n[:3,2]])
    keep = np.min(orth@center.T,axis=1)>-.14
    if keep.sum()<16:
        return None
    vec = orth[keep,None,:].astype('f')*np.cos(ALPHA)[None,:,None]+np.sin(ALPHA)[None,:,None]*a.astype('f')
    def uv(mount):
        p = pixels(vec@mount[:3,:3])
        return p,((p[:,:,0]-383.5)**2+(p[:,:,1]-383.5)**2<377**2)
    return length,uv(m),uv(n)


def ranges(alpha,delta,length):
    f = length/np.sin(delta)
    return f*np.cos(alpha-delta),f*np.cos(alpha)


def match(rect,left,right,j,k,d0,d1,temporal):
    if rect is None:
        return None
    length,(uv,v0),(other,v1) = rect
    a,b = [cv.remap(im[c],xy,None,cv.INTER_LINEAR) for im,c,xy in
           [(left,j,uv),(right,k,other)]]
    # Pad the left image boundary so the backward looking camera is usable too.
    disp = 144
    a[~v0] = 0
    b[~v1] = 0
    def pad(im):
        return cv.copyMakeBorder(im,0,0,disp,0,cv.BORDER_CONSTANT)
    solver = cv.StereoSGBM_create(0,disp,5,P1=120,P2=650,disp12MaxDiff=1,
                     preFilterCap=31,uniquenessRatio=12,speckleWindowSize=40,
                     speckleRange=2,mode=cv.STEREO_SGBM_MODE_SGBM)
    disparity = solver.compute(pad(a),pad(b))[:,disp:].astype('f')/16
    texture = cv.boxFilter(cv.convertScaleAbs(cv.Sobel(a,cv.CV_16S,1,0)),-1,(5,5))
    y,x = np.where((disparity>3)&v0&(texture>8))
    gap = disparity[y,x]
    second = x-np.rint(gap).astype(int)
    sample = (second>=2)&v1[y,second]&(abs(a[y,x].astype('f')-b[y,second])<30)
    y,x,gap,second = [s[sample] for s in (y,x,gap,second)]
    r,s = ranges(ALPHA[x],gap/FOCAL,length)
    # Subpixel coordinate on the second ray for local pose refinement.
    l = uv[y,x]
    i = (x-gap).astype(int)
    alpha = (x-gap-i)[:,None]
    rr = other[y,i]*(1-alpha)+other[y,i+1]*alpha
    def idx(p,c):
        x,y = np.rint(p).astype('i').T
        return c*768**2+y*768+x
    i,o = idx(l,j),idx(rr,k)
    p,q = d0.flat[i],d1.flat[o]
    # Wide symmetric prior gate guards repetitive markings and epipolar poles.
    ok = (p>0)&(q>0)&(r>.45)&(r<105)&(s>.45)&(s<110)
    ok &= (p>.56*r)&(p<1.72*r)&(q>.56*s)&(q<1.72*s)
    if temporal:
        ok &= abs((r-p)-(s-q))<.16+.09*np.minimum(p,q)
    return i[ok],o[ok],r[ok],s[ok],gap[ok]


def fuse_measurements(pairs,base,bilateral):
    anchor = np.zeros_like(base)
    for pair in pairs:
        if pair is None:
            continue
        i,j,d,e,_ = pair
        anchor.flat[i] = d
        if bilateral:
            anchor.flat[j] = e
    return anchor


def solve_pose(initial,tracks,prior,vec,mounts):
    # Sparse local bundle adjustment. Solve the nuisance ray distances
    # analytically for every trial SE(2), keeping all older states fixed.
    pieces = []
    for track in tracks:
        if track is not None and len(track[0])>50:
            step = max(1,len(track[0])//260)
            pieces.append(np.stack([a[::step] for a in track[:2]]))
    if not pieces:
        return initial,0.
    f,g = np.concatenate(pieces,axis=1)
    d = vec.reshape(-1,3)[f].astype('d')
    u = vec.reshape(-1,3)[g].astype('d')
    height = mounts[f//768**2,:3,3].astype('d')
    second = mounts[g//768**2,:3,3].astype('d')
    pred = prior.flat[f].astype('d')
    def transform(step):
        c,s = np.cos(step[2]),np.sin(step[2])
        update = np.array([[c,-s,0,step[0]],[s,c,0,step[1]],[0,0,1,0],[0,0,0,1]])
        return update@initial
    def residual(step):
        m = transform(step)
        delta = height@m[:3,:3].T+m[:3,3]-second
        ray = d@m[:3,:3].T
        def perp(v):
            return v-(v*u).sum(axis=1,keepdims=True)*u
        x,y = perp(ray),perp(delta)
        var = (.011/.16)**2
        r = (pred*var-(x*y).sum(1))/((x*x).sum(1)+var)
        return np.r_[((x*r[:,None]+y)/(.011*pred[:,None])).ravel(),
                     (r-pred)/(.16*pred),step/[.009,.009,.0015]]
    opt = least_squares(residual,np.zeros(3),loss='soft_l1',f_scale=.6,max_nfev=8,
                        bounds=([-.04,-.04,-.005],[.04,.04,.005]))
    return transform(opt.x),float(np.linalg.norm(opt.x[:2]))


def correct(base,anchor,blend=.9):
    # Estimate a log correction locally and by distance band within each lens.
    out = base.copy()
    for src,meas,dst in zip(base,anchor,out):
        y,x = np.where(meas>0)
        if len(x)<100:
            continue
        v = src[y,x]
        dif = np.log(meas[y,x]/v)
        field = np.zeros_like(src)
        weight = np.zeros_like(src)
        for lo,hi in ((0.,4.),(4.,9.),(9.,20.),(20.,120.01)):
            band = (v>=lo)&(v<hi)
            if band.sum()<100:
                continue
            mid = np.median(dif[band])
            reliable = band&(abs(dif-mid)<.19)
            if reliable.sum()<100:
                continue
            f = np.zeros_like(src)
            w = np.zeros_like(src)
            f[y[reliable],x[reliable]] = dif[reliable]
            w[y[reliable],x[reliable]] = 1
            local = cv.boxFilter(f,-1,(25,25),normalize=False)
            n = cv.boxFilter(w,-1,(25,25),normalize=False)
            # Taper distance bands to avoid invented surface discontinuities.
            support = np.clip(np.minimum((src-lo)/max(.45,.25*lo),(hi-src)/(.25*hi))+.5,0,1)
            field += (local+mid*8)/(n+8)*support
            weight += support
        dst *= np.exp(np.clip(field/np.maximum(weight,1)*blend,-.27,.27))
        confident = (meas>0)&(abs(meas-dst)<.12*dst)
        dst[confident] += .32*(meas[confident]-dst[confident])
    return np.minimum(out,120.)
