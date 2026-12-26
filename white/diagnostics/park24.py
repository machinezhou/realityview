"""ParkOcc OCam lenses and causal short-range SR. No poses, semantic or OCC labels."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from diagnostics.real24_camera import Camera,ORDER,local,read,save,sha
from diagnostics.real24_prepare import floor_mask,ground_grid,markings,motion,track


class OCam(Camera):
    """Fit no intrinsics. Invert the supplied direct polynomial on the front hemisphere."""
    def __init__(self,spec,base):
        pol,inv,centre,affine,shape=spec['ocam']
        if pol[0]!=len(pol)-1 or inv[0]!=len(inv)-1:
            raise ValueError('Incomplete ocam polynomial')
        c,d,e=affine
        row,col=centre
        # OCam convention is (row, col, negative optical depth).
        K=np.array([[1.,e,col],[d,c,row],[0.,0.,1.]])
        extrinsic=np.array(spec['matrix'])@base
        R=np.array([[0.,-1.,0.],[0.,0.,-1.],[1.,0.,0.]])@extrinsic[:3,:3]
        center=np.linalg.inv(extrinsic)[:3,3]
        self.radius=np.linspace(0,inv[1]+1,16385)
        poly=np.polynomial.polynomial.polyval
        self.theta=np.arctan2(self.radius,-poly(self.radius,pol[1:]))
        if self.theta[-1]<np.pi/2 or np.min(np.diff(self.theta))<=0:
            raise ValueError('Invalid direct lens polynomial')
        theta=np.linspace(0,np.pi/2,8193)
        err=np.abs(poly(theta-np.pi/2,inv[1:])-self.radial(theta))
        self.inverse_error_px=float(err.max())
        if err.max()>.1:
            raise ValueError('Inconsistent inverse lens polynomial')
        super().__init__(spec['name'],K,np.zeros(4),R,center,int(shape[1]),int(shape[0]))

    def radial(self,theta):
        return np.interp(theta,self.theta,self.radius)


def points(base,file,digest):
    path=local(base/file)
    if sha(path)!=digest:
        raise ValueError('LiDAR source changed')
    xyz=np.fromfile(path,dtype='<f4').reshape(-1,4)[:,:3].astype('f8')
    if not np.isfinite(xyz).all():
        raise ValueError('Bad point cloud')
    return xyz


def calibrate(spec,xyz):
    """Estimate the road below the rig from one earlier scan, in metres."""
    centers=[np.linalg.inv(c['matrix'])[:3,3] for c in spec['cameras']]
    mid=(centers[0]+centers[1])/2
    forward=centers[0]-centers[1]
    forward[2]=0
    forward/=np.linalg.norm(forward)
    across=np.cross([0.,0.,1.],forward)
    road=xyz[(np.abs(xyz@across)<3.3)&(np.abs(xyz@forward)<12)&(xyz[:,2]<-1.65)]
    B=np.c_[road[:,:2],np.ones(len(road))]
    ok=np.ones(len(B),bool)
    for _ in range(5):
        if ok.sum()<100:
            raise ValueError('Insufficient road support')
        a,b,h=np.linalg.lstsq(B[ok],road[ok,2],rcond=None)[0]
        ok=np.abs(B@[a,b,h]-road[:,2])<.055
    if ok.sum()<100 or ok.mean()<.65 or not 1.6<-h<2.4 or np.hypot(a,b)>.1:
        raise ValueError('Unreliable road plane')
    up=np.array([-a,-b,1.])
    up/=np.linalg.norm(up)
    left=np.cross(up,forward)
    left/=np.linalg.norm(left)
    base=np.eye(4)
    base[:3,:3]=np.stack([np.cross(left,up),left,up],axis=1)
    base[:3,3]=[mid[0],mid[1],mid[:2]@[a,b]+h]
    return base,dict(road_points=len(road),inliers=int(ok.sum()),base=base.tolist())


def cameras(path):
    spec=read(path)
    xyz=points(path.parent,spec['prior_scan'],spec['prior_sha'])
    base,fit=calibrate(spec,xyz)
    cams=[OCam(c,base) for c in spec['cameras']]
    if [c.name for c in cams]!=list(ORDER):
        raise ValueError('Four ordered cameras required')
    return cams,base,fit


def barriers(xyz):
    """Coarse wall proposals from a past scan. Require length and vertical support."""
    p=xyz[(xyz[:,2]>.2)&(xyz[:,2]<3.5)&(np.abs(xyz[:,0])<13)&(np.abs(xyz[:,1])<10)]
    rng=np.random.default_rng(4127)
    walls=[]
    for _ in range(5):
        if len(p)<100:
            break
        a,b=p[rng.integers(0,len(p),(2,120)),:2]
        tangent=b-a
        tangent/=np.maximum(1.e-8,np.linalg.norm(tangent,axis=1,keepdims=True))
        normal=tangent[:,::-1]*[-1,1]
        gap=np.sum(normal*a,axis=1)
        close=np.abs(p[:,:2]@normal.T-gap)<.075
        k=np.argmax(close.sum(0)*(np.abs(gap)>1.5))
        if abs(gap[k])<=1.5 or close[:,k].sum()<100:
            break
        q,p=p[close[:,k]],p[~close[:,k]]
        d=q[:,:2]@tangent[k]
        # Adjacent half-metre columns each need low and high returns.
        bins=np.floor(d*2).astype(int)
        good=[]
        for i in np.unique(bins):
            z=q[bins==i,2]
            if len(z)>=5 and z.min()<1.1 and z.max()>1.7:
                good.append(i)
        for run in np.split(good,np.where(np.diff(good)>1)[0]+1):
            if len(run)<7:
                continue
            u,v=run[0]/2,(run[-1]+1)/2
            height=float(np.percentile(q[(d>=u)&(d<v),2],90))
            xy=normal[k]*gap[k]+tangent[k]*(u+v)/2
            walls.append(dict(xy=xy.tolist(),axis=tangent[k].tolist(),size=[float(v-u),.12,height]))
    return walls


def texture(gray,grid):
    """Metric high-pass patches for the three odometry lenses only."""
    images=[]
    for im,(u,valid) in zip(gray[:3],grid[:3]):
        g=cv2.remap(im,u,None,cv2.INTER_LINEAR).astype('f4')
        g-=cv2.GaussianBlur(g,(13,13),2.)
        g[~valid]=0.
        images.append(g)
    return images


def patch_matches(a,b):
    # Match distinctive texture in metric patches, allowing for motion larger than LK's capture range.
    mask=cv2.erode((a!=0).astype('u1'),np.ones((23,23),'u1'))
    centers=cv2.goodFeaturesToTrack(a,110,.0001,17,mask=mask,blockSize=7)
    pairs=[]
    if centers is not None:
        for x,y in centers[:,0].astype(int):
            if min(x,y,800-x,800-y)<53:continue
            patch=a[y-11:y+12,x-11:x+12]
            if patch.std()<2:continue
            search=b[y-52:y+53,x-52:x+53]
            score=cv2.matchTemplate(search,patch,cv2.TM_CCORR_NORMED)
            _,peak,_,(u,v)=cv2.minMaxLoc(score)
            if peak<.46:continue
            if min(u,v)<1 or max(u,v)>=len(score)-1:continue
            def offset(a,b):
                return .5*(a-b)/min(-1e-6,a+b-2*peak)
            du=offset(score[v,u-1],score[v,u+1])
            dv=offset(score[v-1,u],score[v+1,u])
            score[max(0,v-3):v+4,max(0,u-3):u+4]=0
            if peak<score.max()+.07:continue
            pairs.append([[y,x],[y+v+dv-41,x+u+du-41]])
    pts=(400-np.array(pairs).reshape(-1,2,2))*.02
    return pts[:,0],pts[:,1]



def paint(view,lines,scan):
    """Reject projected vertical texture, narrow seams and non-paint colours."""
    if scan is None:
        return []
    def polar(xy):
        return np.rint(np.degrees(np.arctan2(xy[:,1],xy[:,0]))).astype(int)%360
    limit=np.full(360,8.)
    obstacles=scan[(scan[:,2]>.18)&(scan[:,2]<2.4),:2]
    np.minimum.at(limit,polar(obstacles),np.linalg.norm(obstacles,axis=1))
    limit=np.min([np.roll(limit,i) for i in range(-5,6)],axis=0)
    accepted=[]
    for a,b in np.asarray(lines):
        xy=np.linspace(a,b,24)
        if np.any(np.linalg.norm(xy,axis=1)+.25>=limit[polar(xy)]):
            continue
        tangent=(b-a)/np.linalg.norm(b-a)
        cross=np.arange(-4,5)[:,None]*.02*tangent[::-1]*[1,-1]
        u,v=np.rint(400-50*(xy[:,None,:]+cross)).astype(int).transpose(2,0,1)
        if min(u.min(),v.min())<0 or max(u.max(),v.max())>=len(view):
            continue
        bgr=view[u,v].astype(float)
        blue,green,red=bgr.transpose(2,0,1)
        white=(np.ptp(bgr,axis=2)<38)&(np.min(bgr,axis=2)>148)
        yellow=(red>145)&(green>120)&(red>blue+24)&(green>blue+14)
        if np.count_nonzero((white|yellow).sum(1)>=3)>=18:
            accepted.append([a.tolist(),b.tolist()])
    return accepted


def prepare(base,out):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(4127)
    seq=read(base/'sequence.json')
    calibration=base/'calibration.json'
    if sha(calibration)!=seq['calibration'] or sha(base/'body.json')!=seq['body']:
        raise ValueError('Rig changed')
    cams,frame,fit=cameras(calibration)
    rows=seq['records']
    if read(calibration)['prior_ns']>=rows[0]['ns']:
        raise ValueError('Rig needs an earlier calibration scan')
    size=seq['size']
    masks=read(base/'body.json')['masks']
    maps=[c.lookup() for c in cams]
    grid=ground_grid(cams,size)
    regions=[]
    for k,c in enumerate(cams):
        item=masks[c.name]
        if rows[0]['hashes'][k]!=item['source']:
            raise ValueError('Body mask must use first frame')
        keep=np.ones((c.height,c.width),'u1')
        cv2.fillPoly(keep,[np.array(item['polygon'],dtype='i4')],0)
        u,m,diag=maps[k]
        m &= cv2.remap(keep,u,None,cv2.INTER_NEAREST).astype(bool)
        u[~m]=-1
        diag.update(usable_square=float(m.mean()),inverse_error_px=c.inverse_error_px)
        grid[k][1][:] &= cv2.remap(keep,grid[k][0],None,cv2.INTER_NEAREST).astype(bool)
        regions.append(floor_mask(c,size)*keep)
    np.save(out/'domain.npy',np.stack([m for _,m,_ in maps]))
    prev=None
    records=[]
    seen=set()
    for t,r in enumerate(rows):
        paths=[local(base/file) for file in r['files']]
        if (len(paths)!=4 or len(set(r['hashes']))!=4 or [sha(p) for p in paths]!=r['hashes']
            or seen.intersection(r['hashes'])):
            raise ValueError('Missing, repeated or altered image')
        seen.update(r['hashes'])
        raw=[cv2.imread(str(p)) for p in paths]
        if any(x is None or x.shape!=(c.height,c.width,3) or x.std()<1 for x,c in zip(raw,cams)):
            raise ValueError(('Invalid lens',t))
        gray=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in raw]
        current=texture(gray,grid)
        step=None
        quality=dict(reason='first')
        walls=[]
        cloud=None
        if prev is not None:
            old=rows[t-1]
            dt=(r['ns']-old['ns'])*1e-9
            if dt<=0:
                raise ValueError('Exposure order')
            if dt>.25:
                quality=dict(reason='gap')
            else:
                step,quality=motion([patch_matches(a,b) for a,b in zip(previous,current)])
                quality['method']='ground patches'
                if step is None:
                    step,quality=motion([track(*args) for args in zip(cams[:3],prev,gray,regions)])
                    quality['method']='raw LK'
            if step is not None:
                # Never use the current sweep tail for geometry at this exposure.
                scan=points(base,old['scan'],old['scan_sha'])
                T=np.linalg.inv(step)@np.linalg.inv(frame)
                cloud=scan@T[:3,:3].T+T[:3,3]
                walls=barriers(cloud)
        pose=np.eye(4) if step is None else pose@step
        fish=np.stack([cv2.remap(x,u,None,cv2.INTER_LINEAR)[:,:,::-1] for x,(u,_,_) in zip(raw,maps)])
        np.save(out/f'{t:03}_fish.npy',fish)
        lines,view=markings(raw,grid)
        lines=paint(view,lines,cloud)
        if t%10==0 or t==len(rows)-1:
            cv2.imwrite(str(out/f'plane{t:03}.png'),view)
            cv2.imwrite(str(out/f'lenses{t:03}.png'),np.vstack([
                np.hstack([cv2.resize(x,(480,270)) for x in pair]) for pair in (raw[:2],raw[2:])]))
        records.append(dict(ns=r['ns'],files=r['files'],hashes=r['hashes'],reset=step is None,
                       pose=pose.tolist(),fit=quality,lines=lines,walls=walls,
                       previous_scan=old['scan_sha'] if step is not None else None,
                       fish=sha(out/f'{t:03}_fish.npy')))
        prev,previous=gray,current
    save(out/'observations.json',dict(format='ocam',rig=[c.rig for c in cams],records=records,
        calibration=seq['calibration'],body=seq['body'],size=size,domain=sha(out/'domain.npy'),
        fit=fit,checks=[d for _,_,d in maps],sequence=sha(base/'sequence.json'),seed=4127,
        sources={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('real24_camera.py'),
                 Path(__file__).with_name('real24_prepare.py')]}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base')
    parser.add_argument('out')
    args=parser.parse_args()
    prepare(local(args.base),local(args.out))
