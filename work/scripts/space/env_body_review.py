"""Audit frozen 8 m changes with source labels and actor boxes, never Follow truth."""
import json
import re
from collections import Counter,defaultdict
from pathlib import Path

from PIL import Image,ImageFont,ImageDraw
from common import BASE,N,np,cv,camera,file_at,verify,save,meta,digest,frame,Video
from paired_common import FC,OUT,RAW,UE_TO_FLU,verify_video
from paired_video import FONT
from roadview import restore
from environment import CAND,previous,grid_for,setup_view,check_sources,rig_table
from env_body import CHANGE,ADD,OLD,NEW,sources
from env_motion import MOTION,expand,RES,OFFSET
from env_review import OUTPUT as PREVIOUS,holdout,record,tags,lookup,rgb,GROUPS

OUTDIR = BASE/'review/body_8m'
SCENE = RAW/'case.json'
TRACE = RAW/'depth/trace.jsonl'


def boxes(actors):
    # Ground-truth actor boxes are conservative: a ray entering the box
    # does not necessarily intersect the body. Use only after freezing.
    bounds = []
    for v in actors:
        values = [float(s) for s in re.findall(r'=(-?[0-9.]+)',v['bbox'])]
        assert len(values)==9 and not any(values[6:])
        center,extent = np.array(values[:3]),np.array(values[3:6])
        bounds.append((center-extent,center+extent))
    return bounds


def intersections(o,dirs,z,actors,bounds):
    result = []
    for pose,(low,high) in zip(actors,bounds):
        transform = np.linalg.inv(pose)@actors[0]@UE_TO_FLU
        origin = transform[:3,:3]@o+transform[:3,3]
        rays = dirs@transform[:3,:3].T
        # Zero components never intersect a slab if the origin is outside it.
        with np.errstate(divide='ignore'):
            a,b = (low-origin)/rays,(high-origin)/rays
        enter = np.maximum(np.minimum(a,b).max(1),0)
        leave = np.maximum(a,b).min(1)
        result.append(int(((enter<leave)&(enter<z)).sum()))
    return result


def nearer_surface(f,z,d,vec,rig,target,classes):
    # A nearer sample inside the same pixel is a warning at edges, not GT.
    hit = (d>.25)&(d<120)&np.isin(classes,[6,8,14,15,28])
    xyz = vec[hit]*d[hit,None]+rig['mounts'][np.where(hit)[0],:3,3]
    proj = (xyz-target[:3,3])@target[:3,:3]@rig['mid_k'].T
    valid = proj[:,2]>.25
    proj,tag = proj[valid],classes[hit][valid]
    x,y = np.rint(proj[:,:2]/proj[:,2:]).astype('i').T
    valid = (x>=0)&(x<832)&(y>=0)&(y<480)
    ix = y[valid]*832+x[valid]
    depths = np.zeros(832*480,'f')
    depths[f] = z
    risk = depths[ix]-proj[valid,2]>np.maximum(.15,.01*depths[ix])
    return {GROUPS[k]:len(np.unique(ix[risk&(tag[valid]==k)])) for k in (6,8,14,15,28)}


def motion_audit(t,rig,vec,classes,d,bounds):
    with np.load(file_at(CHANGE,t)) as m,np.load(file_at(MOTION,t)) as old:
        keys,remove,ids = m['seeds'],m['removed'],m['body']
        seeds = np.zeros((2*OFFSET,2*OFFSET),bool)
        seeds.flat[keys] = True
        np.testing.assert_array_equal(expand(seeds),old['dynamic'])
        assert seeds.flat[remove].all()
        seeds.flat[remove] = False
        np.testing.assert_array_equal(expand(seeds),m['dynamic'])
        assert (m['dynamic']<=old['dynamic']).all()
        lost = (old['dynamic']>m['dynamic']).sum()
    # Check every removed observation against the original physical ego box
    # and class. Do not assume simulator actor IDs equal pixel instance IDs.
    if len(ids):
        p = vec.reshape(-1,3)[ids]*d.ravel()[ids,None]+rig['mounts'][ids//768**2,:3,3]
        p[:,1] *= -1
        assert np.all(classes.ravel()[ids]==14)
        assert np.all((p>=bounds[0][0])&(p<=bounds[0][1]))
    # Identify retained seeds supported only by non-traffic categories.
    raw = d[:,::2,::2]
    p = vec[:,::2,::2]*raw[...,None]+rig['mounts'][:,None,None,:3,3]
    use = (raw>.25)&(raw<61)&(p[...,2]>.16)&(p[...,2]<4.2)
    u,v = np.rint(p[use][:,:2]*RES).astype(int).T+OFFSET
    assert (u>=0).all() and (v>=0).all() and (u<2*OFFSET).all() and (v<2*OFFSET).all()
    k = u*2*OFFSET+v
    labels = classes[:,::2,::2][use]
    assert np.isin(keys,k).all()
    assert (np.isin(k,remove).sum()==len(ids))
    actors = np.unique(k[np.isin(labels,[12,13,14,15,16,17,18,19,21])])
    retained = np.setdiff1d(keys,remove)
    other = np.setdiff1d(retained,actors)
    nontraffic = labels[np.isin(k,other)]
    unprotected = np.zeros_like(seeds)
    unprotected.flat[np.intersect1d(retained,actors)] = True
    static_only = expand(seeds)>expand(unprotected)
    return (dict(body_observations=len(ids),removed=len(remove),retained=len(retained),
                 nontraffic=len(other),released=int(lost)),Counter(map(int,nontraffic)),static_only)


def overlay():
    im = Image.new('RGB',(1664,582),'#101922')
    dr = ImageDraw.Draw(im)
    def caption(x,y,txt,c='#dce6ef',size=20):
        dr.text((x,y),txt,fill=c,font=ImageFont.truetype(FONT,size,index=2),anchor='lm')
    caption(18,25,'修正前    /    上一版', '#ffce85',24)
    caption(850,25,'修正后    /    排除自车误判', '#65edd3',24)
    for x in (676,1508):
        caption(x,25,'后移 8 米')
    caption(18,556,'同一机位与时刻    ·    高度 6 米    ·    俯角 21°    ·    水平视场 110°')
    caption(850,556,'四路原始取色    ·    未确认区域与自车留黑    ·    无生成')
    return cv.cvtColor(np.asarray(im),cv.COLOR_RGB2BGR)


def render_before(t):
    valid,base,idx,src,w,_ = previous(t,8)
    image = rgb(t)[base]
    image[base<0] = 0
    image.reshape(-1,3)[idx] = restore(frame(t),src,w)
    prior = sources(OLD,t)
    f = prior['flat']
    assert not valid.flat[f].any()
    valid.flat[f] = True
    image.reshape(-1,3)[f] = lookup(t,prior['owner'],prior['age'])[0]
    return image,valid


def run():
    manifest = verify(ADD)
    for folder in (CHANGE,MOTION,CAND,*OLD,*NEW):
        verify(folder)
    for key,sha in manifest['dependencies'].items():
        assert digest(ADD.parent/key/'frozen.json')==sha
    ref = meta(PREVIOUS/'audit.json')
    for key,sha in ref['frozen'].items():
        assert digest(ADD.parent/key/'frozen.json')==sha
    before_hash = verify_video(PREVIOUS/'after.mp4')
    assert ref['films']['after']==before_hash
    labels = meta(OUT/'labels.json')['frame_hashes']
    assert all(digest(file_at(OUT/'source_truth',t))==labels[t][0] for t in range(N))
    bounds = boxes(meta(SCENE)['actors'])
    poses = check_sources()
    rig = camera()
    vec,_ = rig_table(rig)
    target = setup_view(rig,8)
    grid = grid_for(rig).reshape(-1,3)
    origin = target[:3,3]
    trace = [json.loads(l) for l in TRACE.read_text().splitlines()]
    assert len(trace)==N
    OUTDIR.mkdir()
    movies = {k:Video(OUTDIR/(k+'.mp4'),832,480) for k in ('before','after','changes')}
    movies['compare'] = Video(OUTDIR/'compare.mp4',1664,582)
    panel = overlay()
    rows = []
    summary = defaultdict(Counter)
    case = None
    for t in range(N):
        assert trace[t]['t']==t
        before,valid = render_before(t)
        assert ref['frames'][t]['unknown']==int((~valid).sum())
        after = before.copy()
        with np.load(file_at(ADD,t)) as inc:
            f,ids,age,z,low = [inc[k] for k in ('flat','owner','age','z','low')]
        assert not valid.flat[f].any() and np.all(z>0)
        colors,tag = lookup(t,ids,age)
        after.reshape(-1,3)[f] = colors
        np.testing.assert_array_equal(after[valid],before[valid])
        np.testing.assert_array_equal(after.reshape(-1,3)[f],colors)
        if t==55:
            _,lab,stats,_ = cv.connectedComponentsWithStats((~valid).astype('uint8'),connectivity=8)
            case_mask = lab==lab[311,509]
            case = dict(original=int(case_mask.sum()),restored=int(case_mask.flat[f].sum()),
                        sample=bool(311*832+509 in f),bounds=stats[lab[311,509],:4].tolist())
        unknown = ~valid
        unknown.flat[f] = False
        assert not after[unknown].any()
        d = np.load(BASE/f'distance/{t:03d}.npy',mmap_mode='r')
        classes = tags(t)
        motion,other,static_only = motion_audit(t,rig,vec,classes,d,bounds)
        # Count uncertain non-traffic zones that actually touch rejected
        # endpoints. A spatial overlap alone does not prove an erroneous veto.
        from env_body import STATIC
        from env_history import HIST
        with np.load(file_at(STATIC,t)) as p,np.load(file_at(HIST,t)) as h,np.load(file_at(CAND,t)) as c:
            i = h['i']
            hit = p['why'][i]==-6
            pts = grid[c['f8'][i[hit]]]*h['z'][hit,None]+origin
            u,v = np.rint(pts[:,:2]*RES).astype(int).T+OFFSET
            inside = (u>=0)&(v>=0)&(u<2*OFFSET)&(v<2*OFFSET)
            motion['static_endpoint_overlap'] = int(static_only[u[inside],v[inside]].sum())
        box = intersections(origin,grid[f],z,np.asarray(trace[t]['actors']),bounds)
        near = nearer_surface(f,z,d,vec,rig,target,classes)
        test = np.zeros(len(f),'uint8')
        if t+1<N:
            m = np.linalg.inv(poses[t])@poses[t+1]@rig['mounts']
            test = holdout(f,z,grid,origin,m,np.load(BASE/f'distance/{t+1:03d}.npy'),tags(t+1),tag,FC)
        pos = f%832
        gains = dict(added=len(f),unknown=int(unknown.sum()),left=int((pos<416).sum()),
                     right=int((pos>=416).sum()),low=int(low.sum()),history=int((age>0).sum()))
        counts = dict(gains=gains,motion=motion,nontraffic_samples={GROUPS.get(k,str(k)):v for k,v in other.items()},
                      classes=Counter(GROUPS.get(int(k),str(k)) for k in tag),
                      boxes=dict(zip(('ego','truck','sedan'),box)),near=near,holdout=record(test,slice(None)))
        for name,values in counts.items():
            summary[name].update(values)
        rows.append(dict(t=t,**counts))
        view = before//3
        view.reshape(-1,3)[f] = (92,240,76)
        picture = panel.copy()
        picture[50:530,:832],picture[50:530,832:] = before,after
        cv.putText(picture,f'{t/10:04.1f} s',(1530,562),cv.FONT_HERSHEY_DUPLEX,.73,(210,205,190),1,cv.LINE_AA)
        for key,pic in zip(('before','after','changes','compare'),(before,after,view,picture)):
            movies[key].write(pic)
    films = {k:v.finish() for k,v in movies.items()}
    assert films['before']==before_hash
    assert summary['gains']['added']+summary['gains']['unknown']==ref['stats']['unknown']
    save(OUTDIR/'audit.json',dict(summary=summary,case=case,films=films,frames=rows,
         frozen=digest(ADD/'frozen.json'),source_labels=digest(OUT/'labels.json'),script=digest(Path(__file__)),
         trace=digest(TRACE),scene=digest(SCENE),prior=digest(PREVIOUS/'audit.json')))
    print('Audit',dict(summary),case,films['compare'])


if __name__=='__main__':
    run()
