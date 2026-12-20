"""One explicit metric scale control. No trajectory or labels."""
from common import BASE,N,frame,file_at,freeze,verify,camera,isolate,np,digest,save,rays
from synthetic import setup
from surface import native_depth,render,texture_score

isolate()
assert not (BASE/'study').exists()
verify(BASE/'depth')
rig = camera()
(vec,off),idx,factor,cosine = setup(rig)
out = BASE/'depth/ground'
out.mkdir()
u = rays()[0]
vertical = np.stack([u@m[2,:3] for m in rig['mounts']])
heights = rig['mounts'][:,2,3]-rig['mid'][2,3]+6
rows = []
for t in range(N):
    with np.load(file_at(BASE/'depth',t)) as a:
        r,q = native_depth(a['z'],a['confidence'],idx,factor)
    ratio = -r*vertical/heights[:,None,None]
    use = (vertical<-.40)&(cosine>.2)&(q>.3)&(ratio>.60)&(ratio<1.50)
    estimates = [float(np.median(b[v])) for b,v in zip(ratio,use) if v.sum()>1200]
    scale = float(1/np.median(estimates)) if len(estimates)>=3 else 1.
    r *= scale
    score = texture_score(frame(t),r,q,cosine)
    rec = render(r,q,score,vec,off,rig['mid_k'],(480,832))
    np.savez(file_at(out,t),**rec,scale=scale)
    rows.append(dict(t=t,scale=scale,ratios=estimates))
freeze(out,rows=rows,lookahead=0,depth=digest(BASE/'depth/frozen.json'))
