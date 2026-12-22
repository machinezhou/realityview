"""Raw modalities vs recorded vehicle geometry. No estimated depth used to flag contradictions."""
import re
from frozen import *
from paired_common import decode_z,k_matrix,UE_TO_FLU

scene=meta(old(RAW/'case.json'))
trace=[json.loads(x)['actors'] for x in old(TRUTH/'trace.jsonl').read_text().splitlines()]
specs=meta(pin(TRUTH/'sensors.json'))
for mod in ('depth','instance_segmentation'):
    other=meta(pin(RAW/mod/'sensors.json'))
    assert all(other[k][key]==specs[k][key] for k in specs for key in ('local','wh','fov'))
assert REF['source_actors'][3]==52395 and TURN
box=scene['actors'][3]['bbox']
values=np.array(list(map(float,re.findall(r'=(-?\d+\.\d+)',box))))
assert len(values)==9 and np.all(values[6:]==0)
center,extent=values[:3],values[3:6]
vec=np.load(PREV/'audit/tables.npz')['vec']
mount=RIG_DATA['mounts']
summary=defaultdict(Counter)
points=[]
windows=[]


def outside(points):
    local=points@rel[:3,:3].T+rel[:3,3]
    return (abs(local-center)-extent).max(axis=-1)


def metrics(key,bad,g,p,keep=None):
    ok=p>0
    err=abs((p-g)/g)
    row=dict(n=len(g),covered=ok.sum(),beyond25=(bad>.25).sum(),beyond1=(bad>1).sum(),
             bad20=(ok&(err>.2)).sum(),outside_bad20=(ok&(err>.2)&(bad>.25)).sum(),
             bad50=(ok&(err>.5)).sum(),outside_bad50=(ok&(err>.5)&(bad>.25)).sum())
    summary[key].update({k:int(v) for k,v in row.items()})
    if keep is not None and len(g):
        windows.append(dict(t=t,region=key,median_truth=np.median(g),median_outside_m=np.median(bad),**row))


for t in range(N):
    r=trace[t+100]
    rel=np.linalg.inv(r[3])@r[0]@UE_TO_FLU
    gt=dist(PRIOR,t)
    pred=dist(PAIR,t)
    ids,tags,common5=audit(t,'obj','tag','common')
    sel=(ids==52395)&(tags==14)&(gt>.25)&(gt<=120)
    c,y,x=np.where(sel)
    pts=vec[sel]*gt[sel,None]+mount[c,:3,3]
    margin=outside(pts)
    metrics('silver',margin,gt[sel],pred[sel])
    lattice=common5[sel]
    metrics('common_silver',margin[lattice],gt[sel][lattice],pred[sel][lattice])
    if t not in (47,48,49):
        continue
    # Independent unprojection from the original cube face, before fish-eye resampling.
    with np.load(old(file_at(RAW/'depth',t+100))) as zd,np.load(old(file_at(RAW/'instance_segmentation',t+100))) as inst, \
            np.load(old(file_at(RAW/'rgb',t+100))) as color:
        for name,ys,xs,uv,factor in GRID[2]:
            for key,x0,y0,x1,y1 in [('window',268,378,325,391),('door',260,418,325,446)]:
                m=(xs>=x0)&(xs<=x1)&(ys>=y0)&(ys<=y1)&sel[2,ys,xs]
                if not m.any():
                    continue
                u,v=uv[m].T
                x,y=xs[m],ys[m]
                z=decode_z(zd[name])[v,u]
                o,lab=decode_id(inst[name])
                assert np.all(o[v,u]==52395) and np.all(lab[v,u]==14)
                np.testing.assert_array_equal(color[name][v,u],rgb(t)[2,y,x])
                np.testing.assert_array_equal(z*factor[m],gt[2,y,x])
                f=specs[name]
                directions=np.stack((u,v,np.ones_like(u)),1)@np.linalg.inv(k_matrix(*f['wh'],f['fov'])).T
                mat=pose(f)
                delta=outside((directions*z[:,None])@mat[:3,:3].T+mat[:3,3])
                metrics(key,delta,gt[2,y,x],pred[2,y,x],True)
                j=np.argmin((x-(x0+x1)/2)**2+(y-(y0+y1)/2)**2)
                points.append(dict(t=t,area=key,lens='left',xy=[x[j],y[j]],face=name,uv=[u[j],v[j]],
                    raw_z=z[j],truth=gt[2,y[j],x[j]],p=pred[2,y[j],x[j]],outside_m=delta[j],bgr=color[name][v[j],u[j]]))
bank=[]
grid=grid_for(RIG_DATA).reshape(480,832,3)
for t in (79,80,81):
    im,z,oid,cat,_=truth(t)
    for w in CASES['windows']:
        if w['t']!=t or w['tag']!=23:
            continue
        x,y,x1,y1=w['xyxy']
        roi=np.s_[y:y1+1,x:x1+1]
        assert (cat[roi]==23).all()
        ht=grid[roi][...,2]*z[roi]+6
        bank.append(dict(t=t,area=w['title'],id=np.unique(oid[roi]),height_range=[ht.min(),ht.max()],
            z_range=[z[roi].min(),z[roi].max()],median_bgr=np.median(im[roi],axis=(0,1)),xyxy=w['xyxy']))
finish(box=box,counts=summary,raw_samples=points,windows=windows,bank=bank)
