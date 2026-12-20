"""Post-hoc explanation of missing pixels in 2.1. Never used by inference."""
import math
from collections import Counter, defaultdict
from pathlib import Path

from numba import njit
from common import BASE, CAM, ROOT, N, SIZE, camera, verify, frame, file_at, digest, meta, save, np, cv
from paired_assess import masks
from paired_environment import read_gt
from paired_common import FC, RIG, OUT, k_matrix, pixels, pose, verify_video
from paired_lenses import make_grid, EXPOSURE

RAW = BASE/'study/native'
VOTES = BASE/'study/native5'
TRACE = BASE/'study/line_probe'
FILM = BASE/'review/study_native5'
RESULT = ROOT/'runs/line01/audit'
KINDS = ['same_pixel','nearby','between','blocked','uncertain','outside']


def actual_rays(rig):
    # Fisheye RGB and depth are nearest samples from the same cube face.
    # Recover the physical ray at its integer pixel, undoing the factor in d.
    specs = meta(EXPOSURE/'rgb/sensors.json')
    a = np.zeros((4,SIZE,SIZE,3),'f')
    for j,groups in enumerate(make_grid(specs)):
        np.testing.assert_allclose(pose(specs[RIG[j]+'_forward']),rig['mounts'][j])
        for key,y,x,uv,factor in groups:
            spec = specs[key]
            k = k_matrix(*spec['wh'],spec['fov'])
            a[j,y,x] = (np.column_stack([uv,np.ones(len(uv))]) @ np.linalg.inv(k).T
                        @ pose(spec)[:3,:3].T)/factor[:,None]
    return a


@njit(cache=True)
def forward(distance,labels,tags,vec,offset,k,missing,depth,ids,classes):
    # Count real samples, no faces, dilation, neighbourhood search or interpolation.
    out = np.full(missing.shape,-1,np.int32)
    n = distance.shape[1]
    for j in range(4):
        for y in range(n):
            for x in range(n):
                r = distance[j,y,x]
                if not .25<r<=120:
                    continue
                z = offset[j,2]+vec[j,y,x,2]*r
                if z<=.1:
                    continue
                i = round(k[0,2]+k[0,0]*(offset[j,0]+vec[j,y,x,0]*r)/z)
                if not 0<=i<out.shape[1]:
                    continue
                v = round(k[1,2]+k[1,1]*(offset[j,1]+vec[j,y,x,1]*r)/z)
                if (0<=v<out.shape[0] and missing[v,i] and labels[j,y,x]==ids[v,i]
                        and tags[j,y,x]==classes[v,i] and abs(z-depth[v,i])<=max(.2,.02*depth[v,i])):
                    out[v,i] = (j*n+y)*n+x
    return out


@njit(cache=True,inline='always')
def family(c):
    return 1 if c==24 else c


@njit(cache=True)
def spans(p,q,r):
    # Same-side test in XY. Exclude zero-area triangles from duplicated samples.
    a = p[0]*q[1]-q[0]*p[1]
    b = q[0]*r[1]-r[0]*q[1]
    c = r[0]*p[1]-p[0]*r[1]
    return abs(a+b+c)>1.e-8 and (min(a,b,c)>=-1.e-7 or max(a,b,c)<=1.e-7)


@njit(cache=True)
def reverse(xyz,ids,classes,missing,mounts,dist,labels,tags,vec,focal):
    n = dist.shape[1]
    bits = np.zeros(missing.shape,'uint8')
    xy = np.empty((4,2),np.float64)
    for y in range(missing.shape[0]):
        for x in range(missing.shape[1]):
            if not missing[y,x]:
                continue
            target = family(classes[y,x])
            any_view = near = bracket = False
            all_blocked = True
            for j in range(4):
                m = mounts[j]
                dx,dy,dz = xyz[y,x,0]-m[0,3],xyz[y,x,1]-m[1,3],xyz[y,x,2]-m[2,3]
                a = dx*m[0,0]+dy*m[1,0]+dz*m[2,0]
                b = dx*m[0,1]+dy*m[1,1]+dz*m[2,1]
                c = dx*m[0,2]+dy*m[1,2]+dz*m[2,2]
                h = math.sqrt(a*a+b*b)
                rho = math.atan2(h,c)*focal
                if rho>=n/2:
                    continue
                any_view = True
                u = (n-1)/2+rho*a/max(h,1.e-8)
                v = (n-1)/2+rho*b/max(h,1.e-8)
                ix,iy = round(u),round(v)
                r = math.sqrt(h*h+c*c)
                if (0<=ix<n and 0<=iy<n and labels[j,iy,ix]==ids[y,x]
                        and tags[j,iy,ix]==classes[y,x] and abs(dist[j,iy,ix]-r)<=max(.2,.02*r)):
                    near = True
                # Only call occlusion if every in-view lens has all four closer,
                # different-instance samples. Ground of the same kind does not count.
                for k in range(4):
                    i,g = math.floor(u)+k%2,math.floor(v)+k//2
                    if (i<0 or g<0 or i>=n or g>=n or not .25<dist[j,g,i]<r-max(.35,.04*r)
                            or labels[j,g,i]==ids[y,x]
                            or (target in (1,2) and family(tags[j,g,i])==target)):
                        all_blocked = False
                if target not in (1,2) or bracket:
                    continue
                # Four candidate adjacent 2x2 cells sharing the closest sample.
                # Each must straddle the target on the measured ground, not just in image UV.
                for cell in range(4):
                    u0,v0 = ix-1+cell%2,iy-1+cell//2
                    if u0<0 or v0<0 or u0+1>=n or v0+1>=n:
                        continue
                    valid = True
                    for k in range(4):
                        i,g = u0+k%2,v0+k//2
                        s = dist[j,g,i]
                        if (family(tags[j,g,i])!=target or not .25<s<=120
                                or abs(s*vec[j,g,i,2]-dz)>.035):
                            valid = False
                            break
                        xy[k,0],xy[k,1] = s*vec[j,g,i,0]-dx,s*vec[j,g,i,1]-dy
                    if valid and (spans(xy[0],xy[1],xy[3]) or spans(xy[0],xy[2],xy[3])):
                        bracket = True
                        break
            bits[y,x] = int(near)+2*int(bracket)+4*int(any_view and all_blocked)+8*int(not any_view)
    return bits


def bands(good,width):
    def close(shape):
        return (cv.morphologyEx(good.astype('uint8'),cv.MORPH_CLOSE,np.ones(shape,'uint8'),
                                borderType=cv.BORDER_CONSTANT,borderValue=0)>0)&~good
    v = close((width+1,1))
    h = close((1,width+1))
    long = cv.morphologyEx(v.astype('uint8'),cv.MORPH_OPEN,np.ones((1,9),'uint8'),
                           borderType=cv.BORDER_CONSTANT,borderValue=0)>0
    return h|v,long


def detail(t,x,y,xyz,rig,gt,r,sid,tag,owner,point,v,kind,probe):
    p = xyz[y,x]
    f = frame(t)
    views = {}
    for j,m in enumerate(rig['mounts']):
        rel = (p-m[:3,3])@m[:3,:3]
        uv = pixels(rel)
        if np.linalg.norm(uv-(SIZE-1)/2)>=SIZE/2:
            continue
        four = []
        for k in range(4):
            i,g = np.floor(uv).astype(int)+[k%2,k//2]
            if 0<=g<SIZE and 0<=i<SIZE:
                four.append(dict(uv=[int(i),int(g)],d=float(r[j,g,i]),rgb=f[j,g,i,::-1].tolist(),
                                 label=int(tag[j,g,i]),instance=int(sid[j,g,i])))
        views[RIG[j]] = dict(uv=uv.tolist(),expected=float(np.linalg.norm(rel)),samples=four)
    return dict(t=t,xy=[int(x),int(y)],xyz=p.tolist(),z=float(gt['z'][y,x]),label=int(gt['class'][y,x]),
                instance=int(gt['id'][y,x]),owner=int(owner[y,x]),point=int(point[y,x]),votes=int(v[y,x]),
                kind=KINDS[kind[y,x]-1],gate=bool(probe[y,x]),views=views)


def run():
    rig = camera()
    raw = verify(RAW)
    votes = verify(VOTES)
    assert votes['projection']==digest(RAW/'frozen.json')
    base = meta(FILM/'audit.json')
    assert base['frozen']==digest(VOTES/'frozen.json')
    assert verify_video(FILM/'current.mp4')==base['films']['current']
    trace = meta(TRACE/'index.json')
    assert trace['surface']==raw['code']['surface.py'] and trace['base']==votes['projection']
    assert meta(OUT/'inputs.json')['frames']==meta(CAM/'streams.json')['frames']
    labels = meta(OUT/'labels.json')['frame_hashes']
    vec = actual_rays(rig)
    mid,k = rig['mid'],rig['mid_k']
    y,x = np.mgrid[:480,:832].astype('f')
    grid = np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(k).T@mid[:3,:3].T
    inv = np.linalg.inv(mid)
    fvec = vec@inv[:3,:3].T
    origins = rig['mounts'][:,:3,3]@inv[:3,:3].T+inv[:3,3]
    RESULT.mkdir(exist_ok=True)
    assert not any(RESULT.iterdir())
    stats,rows,samples = defaultdict(Counter),[],[]
    for t in range(N):
        gt = read_gt(t,labels)
        z,ids,tags = gt['z'],gt['id'],gt['class']
        scene = masks(gt)['scene']
        xyz = grid*z[...,None]+mid[:3,3]
        source = file_at(OUT/'source_truth',t)
        assert digest(source)==labels[t][0] and digest(file_at(TRACE,t))==trace['hashes'][t]
        with np.load(source) as a:
            r,sid,tag = a['d'],a['instance'],a['category']
        np.testing.assert_array_equal(r,np.load(BASE/f'distance/{t:03d}.npy'))
        with np.load(file_at(RAW,t)) as a:
            owner,point,depth = a['owner'],a['point_id'],a['z']
        with np.load(file_at(VOTES,t)) as a:
            v = a['votes']
        good = (owner>=0)&((v&1)>0)&((v&4)==0)
        assert int((scene&good).sum())==base['rows'][t]['current']['support']
        missing = scene&~good
        direct = forward(r,sid,tag,fvec,origins,k,missing,z,ids,tags)
        bits = reverse(xyz,ids,tags,missing,rig['mounts'],r,sid,tag,vec,FC)
        near,between,block,outside = [(bits&i)>0 for i in (1,2,4,8)]
        # Disagreements at silhouette boundaries stay unresolved.
        conflict = (block|outside)&((direct>=0)|near|between)
        kind = np.select([~missing,conflict,direct>=0,near,between,block,outside],
                         [0,5,1,2,3,4,6],default=5).astype('uint8')
        road = (tags==1)|(tags==24)
        thin,long = bands(good,6)
        strict,ls = bands(good,2)
        loose,ll = bands(good,10)
        probe = np.zeros_like(good)
        gate = np.zeros_like(good)
        with np.load(file_at(TRACE,t)) as a:
            flat,tri,dist = a['flat'],a['ids'],a['depth']
        assert np.all(owner.flat[flat]<0)
        family_gt = np.where(tags.flat[flat]==24,1,tags.flat[flat])
        family_src = tag.ravel()[tri]
        family_src[family_src==24] = 1
        gate.flat[flat] = True
        probe.flat[flat] = (np.all(family_gt[:,None]==family_src,axis=1)&
                            (abs(z.flat[flat]-dist)<=np.maximum(.2,.02*z.flat[flat])))
        removed_match = ((owner>=0)&(sid.ravel()[owner]==ids)&(abs(depth-z)<=np.maximum(.2,.02*z)))
        row = {}
        for label,area in dict(all=scene,thin=thin,terrain=road,road_thin=thin&road,road_long=long&road,
                road_strict=ls&road,road_loose=ll&road,thin_2=strict,thin_10=loose,
                sidewalk=thin&(tags==2),vegetation=thin&(tags==9),building=thin&(tags==3),
                vehicle=thin&((tags==14)|(tags==15)),long=long,
                centre=long&road&(x>=348)&(x<438)&(y>=155)&(y<230),
                truck_shadow=(34<=t<=50)&road&~thin&(x<320)&(y>240)).items():
            m = missing&area
            counts = np.bincount(kind[m],minlength=7)
            sums = dict(zip(KINDS,map(int,counts[1:])))
            assert sum(sums.values())==int(m.sum())
            sums.update(n=int(m.sum()),projected=int((m&(owner>=0)).sum()),
                        removed_match=int((m&removed_match).sum()),gate=int((m&gate).sum()),
                        gate_depth=int((m&probe).sum()),both=int((m&probe&(kind==3)).sum()),
                        bracket_any=int((m&between).sum()),ambiguous=int((m&conflict).sum()),
                        sampled=int((m&(point>=0)).sum()),veto=int((m&((v&4)>0)).sum()))
            stats[label].update(sums)
            row[label] = sums
        if t==0:
            samples.append(detail(0,409,164,xyz,rig,gt,r,sid,tag,owner,point,v,kind,probe))
        if t in (0,41,64):
            for j in (1,2,3,4,5):
                mask = (kind==j)&road
                if j!=4:
                    mask &= long
                if mask.any():
                    yy,xx = np.nonzero(mask)
                    pos = np.argmin((xx-400)**2+(yy-200)**2) if j!=4 else np.argmax(cv.distanceTransform(
                        mask.astype('uint8'),cv.DIST_L2,5)[yy,xx])
                    samples.append(detail(t,xx[pos],yy[pos],xyz,rig,gt,r,sid,tag,owner,point,v,kind,probe))
        out = file_at(RESULT,t)
        np.savez_compressed(out,kind=kind,thin=thin&missing,long=long&road&missing,road=road,
                            direct=direct,reverse=bits,gate=probe,filtered=missing&(owner>=0))
        rows.append(dict(t=t,counts=row,sha256=digest(out)))
    assert stats['all']['n']==base['stats']['current/scene']['missing']
    save(RESULT/'index.json',dict(rows=rows,stats=stats,kinds=KINDS,samples=samples,script=digest(Path(__file__)),
         film=base['films']['current'],frozen=base['frozen'],trace=digest(TRACE/'index.json'),
         sensors=digest(EXPOSURE/'rgb/sensors.json'),labels=digest(OUT/'labels.json'),camera=digest(CAM/'streams.json')))
    print('Verified',len(rows),'frames',stats['road_long'])


if __name__=='__main__':
    run()
