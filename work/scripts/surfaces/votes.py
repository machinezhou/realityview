"""Second-pass history consent on visual projections. Endpoints include the original
choice, also checked against independent RGB and range witnesses in its own right."""
from base45 import *
from numba import njit,prange
from night_policy import sample,diff
from environment import grid_for
from roadview import setup_view
from yaw import relative

out=Path(sys.argv[1])
here=Path(__file__).parent
root=ROOT/'runs/input'
isolate()
assert not any((ROOT/k).exists() for k in ('reports','runs/phase4_1','runs/transfer01/raw','private'))
source=Source(root)
rig=camera()
view=setup_view(rig,8)
grid=grid_for(rig).reshape(-1,3)
prior=meta(root/'mixlocal/freeze.json')
proposals=meta(root/'sweep/freeze.json')
assert source.pins==proposals['inputs']
inputs={a:digest(root/a/'freeze.json') for a in ('base','patch','layers','sweep','mixlocal')}
refs=meta(here/'protocol.json')['surface']
files={str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__),here/'job.sh',here/'validated.py',
    here/'base45.py',here/'validation.json',here/'protocol.json',here.parent/'bounded_run.py')}
raw=np.stack([frame(t).reshape(-1,3) for t in range(N)])
d=np.empty((N,4,768,768),'f')
poses=source.poses.astype('d')

@njit
def support(t,grid,eye,z,age,rgb,cams,dist,raw):
    x=eye[0]+z*grid[0]
    y=eye[1]+z*grid[1]
    w=eye[2]+z*grid[2]
    strength=0.
    first=90
    last=-1
    count=0
    conflicts=0
    for h in (0,2,4,6,8,10,13,16,19,22,25,28,32,36,40,45,50):
        if h>t:break
        if abs(h-age)<2:continue
        strongest=0.
        clear=False
        for j in range(4):
            p,r=sample(cams[h,j],x,y,w,False)
            if p<0 or r<.25 or r>120:continue
            u=p//768;v=p%768
            a=dist[t-h,j,u,v]
            tol=.065+.022*r
            if a>r+3*tol:
                if min(dist[t-h,j,u-1,v],dist[t-h,j,u+1,v],
                       dist[t-h,j,u,v-1],dist[t-h,j,u,v+1])>r+tol:
                    clear=True
            e=abs(a-r)/tol
            if e>1.7 or a<=.25:continue
            dc=diff(raw[t-h,j*768*768+p],rgb)/3.
            if dc>22:continue
            v0=1./((1.+.65*e*e)*(1.+.004*dc*dc))
            strongest=max(strongest,v0)
        if strongest>.08:
            first=min(first,h)
            last=h
            count+=1
            strength+=strongest
        elif clear and h<age:conflicts+=1
    return strength,count,last-first,conflicts

@njit(parallel=True)
def decide(t,f,age,alt,rgb,old,orig,orig_age,tight,grid,eye,cams,dist,raw):
    out=np.zeros(len(f),'B')
    for i in prange(len(f)):
        ray=grid[f[i]]
        delta=old[i]-alt[i]
        if delta<.085+.031*alt[i]:continue
        h=6+alt[i]*ray[2]
        # Do not exchange road / low horizontal texture or push stale foreground
        # into a current motor-vehicle-sized object close to the rig.
        if abs(h)<.34 or abs(6+old[i]*ray[2])<.28:continue
        strength,n,span,bad=support(t,ray,eye,alt[i],age[i],rgb[i],cams,dist,raw)
        if bad>0 or n<3 or span<6 or strength<1.35:continue
        old_score,m,_,_=support(t,ray,eye,old[i],orig_age[i],orig[i],cams,dist,raw)
        if strength<1.25*old_score+.65 or (m>=3 and old_score>strength*.54):continue
        if .2<h<3.5 and alt[i]<16 and (span<10 or n<4):continue
        out[i]=1
        if tight[i] and n>=4 and span>=10 and strength>2*old_score+1 and delta>.105+.046*alt[i]:
            out[i]=2
    return out

records={}
for arm in refs:
    entries=meta(root/arm/'freeze.json')['frames']
    rows=[]
    for t in range(N):
        d[t]=apply(source.get(t),root/'sweep',proposals,t,arm)
        assert sha(d[t])==entries[t]['raw']
        mats=relative(poses,t,np.arange(min(50,t)+1))[:,None]@rig['mounts']
        path=checked(file_at(root/arm,t),entries[t]['sha'])
        before=checked(file_at(root/'mixlocal',t),prior['frames'][t]) if arm=='base' else path
        with np.load(path) as a: f,g,s,c,q,k=[a[j] for j in ('f','h','s','rgb','tight','k')]
        np.testing.assert_array_equal(raw[t-g.astype('i'),k],c)
        with np.load(before) as a:
            z=a['depth'].T.copy().view('f').ravel()[f]
            o=a['color'].reshape(-1,3)[f]
            times=a['age'].ravel()[f]
        pick=decide(t,f,g,s,c,z,o,times,q,grid,view[:3,3],mats,d,raw)
        file=out/f'{arm}_{t:03d}.npz'
        np.savez_compressed(file,policy=pick)
        rows.append(dict(guard=int((pick>0).sum()),front=int((pick>1).sum()),sha=digest(file)))
    records[arm]=rows
assert all(digest(ROOT/p)==h for p,h in files.items())
save(out/'freeze.json',dict(code=files,inputs=inputs,records=records,lookahead=0))
print('PASS votes',[[sum(r[k] for r in records[a]) for k in ('guard','front')] for a in refs])
