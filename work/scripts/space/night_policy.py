"""Second occupancy pass. Refine over-broad bounds using the measured surface.
A voxel provides candidate conflicts, never RGB. Source indices survive replay."""
import math
from numba import njit,prange
from common import BASE,N,cv,np,camera,file_at,verify,digest,frame,freeze
from paired_common import FC
from environment import grid_for,rig_table,STUDY
from night_scene import HW,PIX,ledger,OLD
from roadview import setup_view
from yaw import relative
from recover_samples import isolated,project


@njit(cache=True,inline='always')
def sample(cam,x,y,z,direction):
    if not direction:
        x,y,z = x-cam[0,3],y-cam[1,3],z-cam[2,3]
    a = x*cam[0,0]+y*cam[1,0]+z*cam[2,0]
    b = x*cam[0,1]+y*cam[1,1]+z*cam[2,1]
    c = x*cam[0,2]+y*cam[1,2]+z*cam[2,2]
    h = math.sqrt(a*a+b*b)
    if c<-.075*h:
        return -1,0.
    rho = FC*math.atan2(h,c)/max(h,1.e-7)
    u,v = round(a*rho+383.5),round(b*rho+383.5)
    if not (1<=u<767 and 1<=v<767):
        return -1,0.
    return v*768+u,math.sqrt(h*h+c*c)


@njit(cache=True,inline='always')
def diff(a,b):
    return abs(float(a[0])-float(b[0]))+abs(float(a[1])-float(b[1]))+abs(float(a[2])-float(b[2]))


@njit(cache=True)
def support(t,x,y,z,dt,cams,dist,raw,rgb,uncertainty):
    # A source looking at a nearer object contributes no vote either way.
    # Positive evidence of free space contradicts the proposed static sample.
    count,last = 0,-10
    for k in (0,1,3,5,8,12,16,20,25,30,35,40,45,50):
        if k>t:
            break
        if k==dt or k-last<2:
            continue
        agree,far = False,False
        for j in range(4):
            pos,d = sample(cams[k,j],x,y,z,False)
            if pos<0:
                continue
            y0,x0 = pos//768,pos%768
            s = dist[t-k,j,y0,x0]
            tol = .07+d*uncertainty
            if s>d+2*tol and s<120 and k==0:
                far = True
            if s>.25 and abs(s-d)<tol and diff(rgb,raw[t-k,j*PIX+pos])<66:
                agree = True
                break
        if agree:
            count += 1
            last = k
        elif far:
            return -1
        if count>=2:
            return count
    return count


@njit(cache=True,parallel=True)
def extra(t,flat,zs,keys,first,body,current,grid,eye,cams,dist,raw,visual):
    # Re-open actual point hits when their pixel centres fall in different
    # target bins at different epochs. Validate in the original cameras instead.
    out = np.zeros((len(flat),4),np.float32)
    for i in prange(len(flat)):
        f = flat[i]
        dx,dy,dz = grid[f]
        tol = .045 if visual else .011
        if body[f]>0:
            continue
        previous = 0.
        attempts = 0
        for h in range(zs.shape[1]):
            s = zs[i,h]
            if keys[i,h]<0 or s<=.25 or s>=120 or abs(previous-s)<.04:
                continue
            if first[f]>0 and first[f]+.46+s*tol<s:
                continue
            if current[f]>0 and current[f]+.12+s*tol<s:
                continue
            if zs[i,0]>0 and zs[i,0]+.12+s*tol<s:
                continue
            previous = s
            attempts += 1
            if attempts>4:
                break
            x,y,z = eye[0]+s*dx,eye[1]+s*dy,eye[2]+s*dz
            count = support(t,x,y,z,h,cams,dist,raw,raw[t-h,keys[i,h]],tol)
            if count>=2:
                out[i,0],out[i,1],out[i,2],out[i,3] = keys[i,h],h,s,count
                break
    return out


@njit(cache=True,parallel=True)
def angular(t,flat,grid,cams,dist,raw):
    # Direction-only layer. Require a colour-consistent native observation
    # over multiple camera positions and no measured foreground at any vote.
    result = np.full(len(flat),-1,np.int32)
    for i in prange(len(flat)):
        x,y,z = grid[flat[i]]
        if z<.018 or t<4:
            continue
        owner,agree,last = -1,0,-1
        for h in (0,2,4,7,10,15):
            if h>t:
                break
            found = False
            for j in range(4):
                p,r = sample(cams[h,j],x,y,z,True)
                if p<0:
                    continue
                v,u = p//768,p%768
                d = dist[t-h,j,v,u]
                if d>0 and d<85:
                    if h==0:
                        owner = -1
                        found = False
                        break
                    continue
                q = j*PIX+p
                rgb = raw[t-h,q]
                if h==0 and owner<0:
                    owner = q
                if owner>=0 and diff(rgb,raw[t,owner])<25:
                    found = True
            if owner<0:
                break
            if found:
                agree += 1
                last = h
        if agree>=3 and last>=4 and owner>=0:
            result[i] = owner
    return result


def policy(t,rig,view,vec,poses,dist,raw,grid,base,visual):
    old,p,age,_,_,_ = ledger(t,dist[t],vec,rig,view)
    first,body,status,cur = (base[k] for k in ('first','envelope','status','current'))
    first,body = first.astype('f'),body.astype('f')
    # Treat the ego extent as an upper bound on missing surfaces, not proof
    # that previously seen road is behind metal. Keep the original ego exclusion.
    # The face of a moving vehicle may lie inside its conservative envelope.
    height = view[2,3]+grid[:,2].reshape(HW)*old
    raised = (height>.18)&(height<4.6)&(old-body<4.8)&(age==0)
    drop = np.zeros(HW,bool)
    drop.flat[base['removed']] = True
    drop &= (status!=2)&~raised
    drop &= ((body>0)&(old>body+.42))|((age>0)&(first>0)&(old>first+.6))
    # Preserve original color in the absence of an intervening surface.
    new = base['added']
    use = ((p.flat[new]<0)|drop.flat[new])&(body.flat[new]==0)
    f,ids,ages,z = [base[k][use] for k in ('added','owner','age','z')]
    # Travel through the estimated object must remain blocked even in a gap
    # between rays. Conversely, ego pose alone cannot delete a measured endpoint.
    available = (p<0)&(status!=2)&(body==0)
    available.flat[f] = False
    flat = np.flatnonzero(available).astype('i')
    tx = relative(poses,t,np.arange(min(50,t)+1))
    cams = tx[:,None]@rig['mounts']
    basis = view[:3,:3].astype('d')@rig['mid_k'].T
    lookup = np.full(HW,-1,'i')
    lookup.flat[flat] = np.arange(len(flat))
    off = (cams[:,:,:3,3]-view[:3,3])@basis
    depths,keys,_ = project(t,dist,vec,off,lookup,len(flat),tx[:,:3,:3].transpose(0,2,1)@basis)
    closest = np.zeros(HW,'f')
    sel = cur>=0
    k = cur[sel]
    xyz = rig['mounts'][k//PIX,:3,3]+vec.reshape(-1,3)[k]*dist[t].ravel()[k,None]
    closest[sel] = (xyz-view[:3,3])@view[:3,2]
    evidence = extra(t,flat,depths,keys,first.ravel(),body.ravel(),closest.ravel(),
                     grid,view[:3,3],cams,dist,raw,visual)
    supported = evidence[:,2]>.25
    f2 = flat[supported]
    i2,h2,z2,_ = evidence[supported].T
    available.flat[f2] = False
    far = np.flatnonzero(available&(first==0)&(cur<0)).astype('i')
    direction = angular(t,far,grid,cams,dist,raw)
    f3 = far[direction>=0]
    added = np.concatenate([f,f2,f3])
    source = np.concatenate([ids,i2.astype('i'),direction[direction>=0]])
    dt = np.concatenate([ages,h2.astype('B'),np.zeros(len(f3),'B')])
    depths = np.concatenate([z,z2,np.zeros(len(f3),'f')])
    mark = np.zeros(HW,'B')
    mark[(p<0)&(body>0)] = 3
    mark[(p<0)&(status==2)] = 2
    mark[drop] = 1
    mark.flat[added] = np.where(dt==0,4,5)
    mark.flat[f3] = 6
    assert np.unique(added).size==len(added) and np.all(dt<=min(50,t))
    return dict(removed=np.flatnonzero(drop).astype('i'),added=added,owner=source,
                age=dt,z=depths,status=mark,current=cur,verified=len(f2),angular=len(f3))


def run():
    isolated()
    visual = (BASE/'scene').is_dir()
    output = BASE/('final' if visual else 'control')
    inp = BASE/('scene' if visual else 'oracle')
    spec = verify(inp)
    assert spec['visual']==visual and spec['pose']==digest(STUDY/'native5/pose.npy')
    for layer,h in spec['prior'].items():
        verify(STUDY/layer)
        assert digest(STUDY/layer/'frozen.json')==h
    poses = np.load(STUDY/'native5/pose.npy').astype('d')
    rig = camera()
    view = setup_view(rig,8)
    vec,_ = rig_table(rig)
    grid = grid_for(rig).reshape(-1,3)
    d = np.stack([np.load(BASE/f'distance/{t:03d}.npy',mmap_mode='r') for t in range(N)])
    raw = np.stack([frame(t).reshape(-1,3) for t in range(N)])
    counts = np.zeros(4,'int64')
    for t in range(N):
        with np.load(file_at(inp,t)) as old:
            a = policy(t,rig,view,vec,poses,d,raw,grid,old,visual)
        np.savez(file_at(output,t),**a)
        counts += [len(a['added']),len(a['removed']),a['verified'],a['angular']]
    freeze(output,lookahead=0,visual=visual,prior=digest(inp/'frozen.json'),counts=counts.tolist())
    print('added, removed, rechecked, directional',counts)

if __name__=='__main__':
    run()
