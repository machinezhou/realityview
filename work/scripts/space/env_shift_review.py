"""Independent measurement of the frozen stationary-surface intervention."""
from collections import Counter,defaultdict
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from common import BASE,N,np,cv,camera,digest,meta,save,verify,file_at,Video
from paired_common import FC,OUT,verify_video
from paired_video import FONT
from environment import CAND,setup_view,grid_for,check_sources,rig_table
from env_review import lookup,tags,holdout,record,GROUPS
from env_motion import RES,OFFSET,expand
from env_body import STATIC as PRE_STATIC,CHANGE
from env_body_review import (OUTDIR as PRIOR_DIR,SCENE,TRACE,boxes,intersections,
                             nearer_surface,render_before,motion_audit)
from env_body_scan import first_veto
from env_shift import SHIFT,ANCHORED,TRANSLATING,UNKNOWN
from env_shift_project import ADD,GUARD,PRIOR,STATIC
from env_fusion import FUSED
from env_history import HIST

OUTDIR = BASE/'review/shift_8m'
# Evaluation-only ID of the rock in the same-instant control. Not exported.
ROCK = 48491


def earlier(t):
    pic,ok = render_before(t)
    with np.load(file_at(PRIOR,t)) as src:
        f = src['flat']
        assert not ok.flat[f].any()
        pic.reshape(-1,3)[f] = lookup(t,src['owner'],src['age'])[0]
        ok.flat[f] = True
    return pic,ok


def seed_check(t,rig,vec,d,bounds):
    classes = tags(t)
    with np.load(file_at(OUT/'source_truth',t)) as a:
        ids = a['instance'][:,::2,::2]
    with np.load(file_at(GUARD,t)) as a,np.load(file_at(CHANGE,t)) as b:
        keys,state,dyn = a['keys'],a['state'],a['dynamic']
        np.testing.assert_array_equal(keys,np.setdiff1d(b['seeds'],b['removed']))
    base,_,_ = motion_audit(t,rig,vec,classes,d,bounds)
    raw = d[:,::2,::2]
    p = vec[:,::2,::2]*raw[...,None]+rig['mounts'][:,None,None,:3,3]
    use = (raw>.25)&(raw<61)&(p[...,2]>.16)&(p[...,2]<4.2)
    u,v = np.rint(p[use][:,:2]*RES).astype(int).T+OFFSET
    k = u*2*OFFSET+v
    obj = ids[use]
    sampled = classes[:,::2,::2][use]
    mixed_or_actor = np.isin(keys,k[sampled!=9])
    rock = ~np.isin(keys,k[obj!=ROCK])
    assert np.isin(keys,k).all()
    assert int((~mixed_or_actor).sum())==base['nontraffic']
    traffic = np.zeros((2*OFFSET,2*OFFSET),bool)
    traffic.flat[keys[mixed_or_actor]] = True
    assert (dyn>=expand(traffic)).all()
    assert dyn.ravel()[keys].all()
    counts = {}
    for key,mask in [('traffic',mixed_or_actor),('environment',~mixed_or_actor),('case',rock)]:
        for name,kind in [('guarded',UNKNOWN),('motion',TRANSLATING),('local',ANCHORED)]:
            counts[key+'_'+name] = int(np.count_nonzero(mask&(state==kind)))
    # Mark only protection without a traffic contributor. This field is
    # exclusively a diagnostic used after inference is frozen.
    return counts,dyn+(dyn>expand(traffic))


def trace_veto(t,masks,poses,grid,origin):
    with np.load(file_at(STATIC,t)) as s,np.load(file_at(CAND,t)) as a, \
         np.load(file_at(FUSED,t)) as b,np.load(file_at(HIST,t)) as h, \
         np.load(file_at(PRE_STATIC,t)) as old:
        f,z,mode = a['f8'],a['z8'],b['decision'][:,0]
        hist = h['i']
        use = mode[hist]==5
        age = np.zeros_like(mode)
        age[hist[use]],z[hist[use]] = h['age'][use],h['z'][use]
        ix = s['why']==-6
        assert np.all(old['why'][ix]==-6)
    why = first_veto(f[ix],z[ix],age[ix],mode[ix],grid,origin,
                     masks[t::-1],np.linalg.inv(poses[t::-1])@poses[t])
    assert (why>0).all()
    return int(((why==1)|(why==3)).sum())


def layout():
    im = Image.new('RGB',(1664,922),'#101922')
    dr = ImageDraw.Draw(im)
    def text(x,y,s,color='#dce6ef',size=19):
        dr.text((x,y),s,fill=color,font=ImageFont.truetype(FONT,size,index=2),anchor='lm')
    text(18,25,'修正前    /    已排除自车误判','#ffce85',23)
    text(850,25,'修正后    /    核对连续位移','#65edd3',23)
    text(687,25,'后移 8 米')
    text(1506,25,'后移 8 米')
    text(18,555,'右侧局部    ·    同步放大 2 倍')
    text(850,555,'右侧局部    ·    同步放大 2 倍')
    return cv.cvtColor(np.asarray(im),cv.COLOR_RGB2BGR)


def run():
    frozen = verify(ADD)
    ref = meta(PRIOR_DIR/'audit.json')
    scan = meta(PRIOR_DIR/'scan.json')
    assert digest(PRIOR/'frozen.json')==ref['frozen']
    assert digest(PRIOR_DIR/'audit.json')==scan['audit']
    assert digest(SCENE)==ref['scene'] and digest(TRACE)==ref['trace']
    assert digest(OUT/'labels.json')==ref['source_labels']
    labels = meta(OUT/'labels.json')['frame_hashes']
    for folder in (SHIFT,GUARD,CHANGE,PRE_STATIC,STATIC,PRIOR,FUSED,CAND,HIST):
        verify(folder)
    assert meta(GUARD/'frozen.json')['prior']==digest(SHIFT/'frozen.json')
    for name,sha in frozen['dependencies'].items():
        assert digest(ADD.parent/name/'frozen.json')==sha
    assert verify_video(PRIOR_DIR/'after.mp4')==ref['films']['after']
    poses = check_sources()
    rig = camera()
    vec,_ = rig_table(rig)
    target = setup_view(rig,8)
    grid = grid_for(rig).reshape(-1,3)
    origin = target[:3,3]
    trace = [json.loads(l) for l in TRACE.read_text().splitlines()]
    bounds = boxes(meta(SCENE)['actors'])
    masks = np.zeros((N,2*OFFSET,2*OFFSET),'uint8')
    OUTDIR.mkdir()
    movies = {k:Video(OUTDIR/(k+'.mp4'),832,480) for k in ('before','after','changes')}
    movies['compare'] = Video(OUTDIR/'compare.mp4',1664,922)
    template = layout()
    frames,summary = [],defaultdict(Counter)
    for t in range(N):
        assert digest(file_at(OUT/'source_truth',t))==labels[t][0]
        before,valid = earlier(t)
        assert int((~valid).sum())==ref['frames'][t]['gains']['unknown']
        after = before.copy()
        with np.load(file_at(ADD,t)) as a:
            f,ids,age,z,blocked = [a[k] for k in ('flat','owner','age','z','blocked')]
        assert not valid.flat[f].any() and (z>0).all()
        color,tag = lookup(t,ids,age)
        after.reshape(-1,3)[f] = color
        np.testing.assert_array_equal(after[valid],before[valid])
        np.testing.assert_array_equal(after.reshape(-1,3)[f],color)
        valid.flat[f] = True
        assert not after[~valid].any()
        d = np.load(BASE/f'distance/{t:03d}.npy',mmap_mode='r')
        seeds,masks[t] = seed_check(t,rig,vec,d,bounds)
        veto = trace_veto(t,masks,poses,grid,origin)
        box = intersections(origin,grid[f],z,np.asarray(trace[t]['actors']),bounds)
        near = nearer_surface(f,z,d,vec,rig,target,tags(t))
        assert not any(box) and not any(near.values())
        test = np.zeros(len(f),'uint8')
        if t+1<N:
            m = np.linalg.inv(poses[t])@poses[t+1]@rig['mounts']
            test = holdout(f,z,grid,origin,m,np.load(BASE/f'distance/{t+1:03d}.npy'),tags(t+1),tag,FC)
        earlier_veto = scan['frames'][t]['left']+scan['frames'][t]['right']
        row = dict(seeds=seeds,impact=dict(veto_before=earlier_veto,veto_after=veto,
                   added=len(f),unknown=int((~valid).sum()),history=int((age>0).sum()),
                   blocked=len(blocked),detail=int(((f%832>=416)&(f//832>=90)&(f//832<262)).sum())),
                   classes=Counter(GROUPS.get(int(k),str(k)) for k in tag),
                   boxes=dict(zip(('ego','truck','sedan'),box)),near=near,
                   holdout=record(test,slice(None)))
        for key,values in row.items():
            summary[key].update(values)
        frames.append(dict(t=t,**row))
        marks = before//3
        marks.reshape(-1,3)[f] = (92,240,76)
        panel = template.copy()
        for x,pic in ((0,before),(832,after)):
            panel[50:530,x:x+832] = pic
            panel[578:,x:x+832] = cv.resize(pic[90:262,416:],(832,344),interpolation=cv.INTER_NEAREST)
        cv.putText(panel,f'{t/10:04.1f} s',(1516,562),cv.FONT_HERSHEY_DUPLEX,.76,(210,205,190),1,cv.LINE_AA)
        for k,pic in zip(('before','after','changes','compare'),(before,after,marks,panel)):
            movies[k].write(pic)
    films = {k:v.finish() for k,v in movies.items()}
    assert films['before']==ref['films']['after']
    assert summary['impact']['added']+summary['impact']['unknown']==ref['summary']['gains']['unknown']
    assert not summary['seeds']['traffic_local']
    save(OUTDIR/'audit.json',dict(summary=summary,frames=frames,films=films,script=digest(Path(__file__)),
         prior=digest(PRIOR_DIR/'audit.json'),scan=digest(PRIOR_DIR/'scan.json'),
         frozen=digest(ADD/'frozen.json'),source_labels=ref['source_labels'],scene=ref['scene'],trace=ref['trace']))
    print(dict(summary),films['compare'])


if __name__=='__main__':
    run()
