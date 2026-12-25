"""Offline source and output signed contrast on common depth-visible building sites."""
from scale_check import *
pair=Path('runs/res_pair02')
dst=Path('runs/res_eval01')
rows=[]
for t in range(100):
    gt=np.load(p/f'{t:03}_gt.npy').mean(2)
    with np.load(p/f'{t:03}_seg.npz') as db:s0=db['semantic']==3
    delta=gt[:,4:]-gt[:,:-4]
    y,x=np.where((s0[:,4:]&s0[:,:-4]&(abs(delta)>20))[2::4,2::4])
    x=x*4+2;y=y*4+2
    with np.load(f'runs/trace_depth01/valcurve/{t:03}.npz') as db:depth={k:db[k] for k in db.files if not k in ('frame','poses')}
    both=list(project(depth,np.r_[x,x+4],np.r_[y,y]))
    best=np.full(len(x),1e6)
    idx=np.full(len(x),-1)
    for i,uv,v in both:
        radius=np.linalg.norm(uv[:len(x)]-319.5,axis=1)
        keep=v[:len(x)]&v[len(x):]&(radius<best)
        best[keep]=radius[keep];idx[keep]=i
    ok=idx>=0
    d=delta[y,x]
    fields=[int(ok.sum()),float(abs(d[ok]).sum())]
    for n in (640,1280):
        z=n/640
        a=np.load(pair/f'{t:03}_{n}.npy',mmap_mode='r')
        total=0.
        for i,uv,v in both:
            u=(uv[np.tile(idx==i,2)]+.5)*z-.5
            lo,hi=np.split(scan(a[i],u),2)
            total+=((hi-lo)*np.sign(d[idx==i])).sum()
        fields.append(float(total))
    for k in ['native','large','down','up']:
        a=np.load(dst/f'{k}_{t//4*4:03}.npy',mmap_mode='r')[t%4]
        diff=a[y,x+4].mean(1)-a[y,x].mean(1)
        fields.append(float((diff[ok]*np.sign(d[ok])).sum()))
    rows.append(fields)
v=np.sum(rows,0)
print(v[0],v[2:]/v[1])
(dst/'edges.json').write_text(json.dumps(rows))
