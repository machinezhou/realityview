"""Independent evaluation of a frozen repair. No outputs are mounted in the renderer."""
from collections import Counter,defaultdict
from pathlib import Path

from PIL import Image,ImageDraw,ImageFont
from common import BASE,N,np,cv,frame,meta,save,digest,verify,file_at,Video
from paired_common import OUT,decode_id,decode_z,verify_video
from paired_video import FONT
from environment import DEST,grid_for
from roadview import restore
from env_history import LAGS
from recover_consensus import RESULT
from recover_finish import PATHS,FINAL
from recover_center import CENTER,CLEAN
from recover_faces import FACES
from recover_sight import SIGHT
from recover_samples import SAMPLES,load_rig
from truth_match import TARGET,REVIEW,OLD_DIR,trace,CAUSES
from truth_review import current,read_evidence

DESTINATION = BASE/'review/recovered_8m'
EARLY = BASE/'review/roadview'


def first(t):
    with np.load(file_at(DEST,t)) as a:
        base,flat,ids,w = [a[k+'8'] for k in ('base','i','p','w')]
    rgb = frame(t)
    image = rgb.reshape(-1,3)[base]
    image[base<0] = 0
    assert (base.flat[flat]<0).all()
    image.reshape(-1,3)[flat] = restore(rgb,ids,w)
    return image,int((base<0).sum()-len(flat))


def strip(title):
    image = Image.new('RGB',(1664,56),'#101a25')
    draw = ImageDraw.Draw(image)
    for x,label,color in [(20,title,'#ffd395'),(686,'后移 8 米','#c3cdd8'),
                          (852,'修复后    /    当前帧与过去 5 秒','#62efc4')]:
        draw.text((x,28),label,anchor='lm',font=ImageFont.truetype(FONT,23,index=2),fill=color)
    return cv.cvtColor(np.asarray(image),cv.COLOR_RGB2BGR)


def panel(t,heading,before,after):
    canvas = np.vstack([heading,np.hstack((before,after))])
    cv.putText(canvas,f'{t/10:04.1f} s',(1514,37),cv.FONT_HERSHEY_DUPLEX,.77,(225,236,234),1,cv.LINE_AA)
    return canvas


def temporal(t,previous,now,grid,view,k,poses):
    # Pair static rays using independent same-view depths. Evaluate
    # appearance of the new and lost samples across adjacent times.
    old,add,z,obj,cat,im,gt = previous
    valid,new,d,sid,tag,pic,true = now
    sel = np.flatnonzero((z<120)&~np.isin(cat,[14,15]))
    xyz = grid[sel]*z.ravel()[sel,None]
    shift = (poses[t-1,:3,3]-poses[t,:3,3])@poses[t,:3,:3]
    proj = (xyz+shift)@k
    u,v = np.rint(proj[:,:2]/np.maximum(.25,proj[:,2:])).astype('i').T
    ok = (u>=0)&(u<832)&(v>=0)&(v<480)&(proj[:,2]>.25)
    x,y = sel[ok],v[ok]*832+u[ok]
    match = ((obj.flat[x]==sid.flat[y])&(cat.flat[x]==tag.flat[y])&
             (abs(proj[ok,2]-d.flat[y])<.04+.004*d.flat[y]))
    x,y = x[match],y[match]
    changed = add.flat[x]|new.flat[y]
    before = old.flat[x]^valid.flat[y]
    after = (old.flat[x]|add.flat[x])^(valid.flat[y]|new.flat[y])
    both = (old.flat[x]|add.flat[x])&(valid.flat[y]|new.flat[y])&changed
    def delta(a,b):
        return b.reshape(-1,3)[y[both]].astype('f')-a.reshape(-1,3)[x[both]]
    residual = abs(delta(im,pic)-delta(gt,true)).mean(1)
    return dict(pairs=len(x),involved=int(changed.sum()),toggle_before=int(before.sum()),
                toggle_after=int(after.sum()),common=int(both.sum()),jump40=int((residual>40).sum()))


def verify_inputs():
    cfg = verify(RESULT)
    assert cfg['future']==0 and cfg['prior']==digest(FINAL/'frozen.json')
    for p in PATHS:
        assert verify(FINAL)['dependencies'][p.name]==digest(p/'frozen.json')
        verify(p)
    for p in (SAMPLES,SIGHT,FACES,CLEAN,FINAL,RESULT):
        assert meta(p/'frozen.json')['future']==0
    verify(CENTER)
    assert verify_video(EARLY/'follow_8m.mp4')==meta(EARLY/'audit.json')['films']['8']
    assert verify_video(OLD_DIR/'after.mp4')==meta(OLD_DIR/'audit.json')['films']['after']
    assert digest(TARGET/'trace.jsonl')==meta(REVIEW/'registration.json')['targets']
    assert digest(OUT/'labels.json')==meta(REVIEW/'registration.json')['source']


def run():
    verify_inputs()
    rig,poses,view,k,vec,_ = load_rig()
    grid = grid_for(rig).reshape(-1,3)
    trace8 = trace()
    points = read_evidence()
    labels = meta(OUT/'labels.json')['frame_hashes']
    tags = np.empty((N,4*768**2),'B')
    for t in range(N):
        assert digest(file_at(OUT/'source_truth',t))==labels[t][0]
        with np.load(file_at(OUT/'source_truth',t)) as a:
            tags[t] = a['category'].ravel()
    dest = DESTINATION
    dest.mkdir()
    movies = {name:Video(dest/(name+'.mp4'),832,480) for name in ('first','before','after','sources')}
    for key in ('compare','from_first'):
        movies[key] = Video(dest/(key+'.mp4'),1664,536)
    old_heading = strip('本轮修复前    /    已复核运动区域')
    initial_heading = strip('最早的 8 米版本    /    路面重投影')
    counts = defaultdict(Counter)
    stats,examples = [],[]
    old = None
    for t in range(N):
        earliest,initial_empty = first(t)
        before,valid = current(t)
        with np.load(file_at(RESULT,t)) as a:
            f,owner,age,z,kind,reason,first_stop = [a[x] for x in
                            ('flat','owner','age','z','kind','original','first')]
        assert not valid.flat[f].any() and len(f)==len(np.unique(f))
        assert (age<=min(50,t)).all() and (owner>=0).all() and (owner<4*768**2).all()
        added = np.zeros_like(valid)
        added.flat[f] = True
        after = before.copy()
        colour = np.empty((len(f),3),'B')
        point = np.isin(kind,[3,5,6,7,9])
        source = t-age.astype('i')
        for lag in np.unique(age):
            take = age==lag
            s = t-int(lag)
            colour[take] = frame(s).reshape(-1,3)[owner[take]]
            q = take&point
            r = np.load(BASE/f'distance/{s:03d}.npy',mmap_mode='r').ravel()[owner[q]]
            shift = (poses[s,:3,3]-poses[t,:3,3])@poses[t,:3,:3]
            pos = rig['mounts'][owner[q]//768**2,:3,3].astype('d')-view[:3,3]+shift
            pos += vec.reshape(-1,3)[owner[q]].astype('d')*r[:,None]
            uvz = pos@k
            y,x = np.divmod(f[q],832)
            np.testing.assert_allclose(uvz[:,2],z[q],atol=.0001,rtol=0)
            assert np.max(abs(uvz[:,:2]/uvz[:,2:]-np.stack([x,y],1)),initial=0)<.5001
        after.reshape(-1,3)[f] = colour
        np.testing.assert_array_equal(after[valid],before[valid])
        assert not after[~(valid|added)].any()
        np.testing.assert_array_equal(after.reshape(-1,3)[f],colour)
        # Unannotated native outputs and both comparisons are independent of all reference pixels.
        for name,image in [('first',earliest),('before',before),('after',after)]:
            movies[name].write(image)
        movies['compare'].write(panel(t,old_heading,before,after))
        movies['from_first'].write(panel(t,initial_heading,earliest,after))
        mark = before//2
        mark.reshape(-1,3)[f] = np.where((age==0)[:,None],[164,245,44],[35,177,252])
        movies['sources'].write(mark)
        assert digest(file_at(TARGET,t))==trace8[t]['sha256']
        with np.load(file_at(TARGET,t)) as a:
            ref,zgt = a['rgb'],decode_z(a['depth'])
            obj,cat = decode_id(a['instance_segmentation'])
        now = valid,added,zgt,obj,cat,after,ref
        if old is not None:
            counts['temporal'].update(temporal(t,old,now,grid,view,k,poses))
        old = now
        labels_out = cat.flat[f]
        donor = tags[source,owner]
        traffic = np.isin(labels_out,[14,15])
        stale = np.isin(donor,[14,15])
        error = (z-zgt.flat[f])
        accurate = abs(error)<.025+.002*zgt.flat[f]
        front = error<-.15-.01*zgt.flat[f]
        back = error>.15+.01*zgt.flat[f]
        rgb = abs(colour.astype('f')-ref.reshape(-1,3)[f]).mean(1)
        code = np.zeros(valid.shape,'B')
        ix = points['t']==t
        code.flat[points['f'][ix]] = 1
        code.flat[points['f'][ix&points['direct'][:,:3].any(1)]] = 2
        code.flat[points['f'][ix&points['clear']]] = 3
        code.flat[points['f'][ix&points['blind']]] = 4
        status = code.flat[f]
        row = dict(t=t,initial=initial_empty,before=int((~valid).sum()),added=len(f),
                   remaining=int((~(valid|added)).sum()),current=int((age==0).sum()),
                   past=int((age>0).sum()),unscheduled=int((~np.isin(age,[0,*LAGS])).sum()),
                   strict=int(accurate.sum()),nearer=int(front.sum()),behind=int(back.sum()),
                   small=int((status>0).sum()),direct=int(point.sum()),face=int((~point).sum()),
                   vehicle=int(traffic.sum()),vehicle_source=int(stale.sum()),
                   through_vehicle=int((traffic&back).sum()),colour40=int((rgb>40).sum()),
                   ref_far=int((zgt.flat[f]>999).sum()),rgb_sum=int(round(float(rgb.astype('d').sum())*3)))
        assert row['before']==meta(OLD_DIR/'audit.json')['frames'][t]['impact']['unknown']
        stats.append(row)
        counts['all'].update({k:v for k,v in row.items() if k!='t'})
        counts['by_cause'].update(CAUSES[i] for i in reason)
        counts['by_kind'].update(map(str,kind.tolist()))
        counts['target'].update(map(str,labels_out.tolist()))
        counts['source'].update(map(str,donor.tolist()))
        for name,sub in [('prior_sight',status==3),('prior_blind',status==4),('small',status>0),
                         ('above_ground',np.isin(kind,[5,6])),('plane',~np.isin(kind,[5,6])),
                         ('was_motion_guard',first_stop==-1),('canopy_class',labels_out==9)]:
            counts[name].update(n=int(sub.sum()),strict=int((sub&accurate).sum()),
                                back=int((sub&back).sum()),front=int((sub&front).sum()))
        for name,path in [('first_pass',SIGHT),('check_pass',CENTER),('clean_pass',CLEAN)]:
            with np.load(file_at(path,t)) as a:
                flat,dep,idx,dt = a['flat'],a['z'],a['owner'],a['age']
                zref = zgt.flat[flat]
                counts[name].update(n=len(flat),strict=int((abs(dep-zref)<.025+.002*zref).sum()),
                    vehicle_source=int(np.isin(tags[t-dt,idx],[14,15]).sum()),
                    vehicle=int(np.isin(cat.flat[flat],[14,15]).sum()))
        for when,x,y in ((40,340,73),(48,476,240)):
            if t!=when:
                continue
            j, = np.flatnonzero(f==y*832+x)
            a,r = divmod(int(owner[j]),768**2)
            examples.append(dict(t=t,x=x,y=y,lens=a,s=int(source[j]),u=r%768,v=r//768,
                                 z=float(z[j]),reference=float(zgt[y,x]),bgr=colour[j].tolist()))
    films = {key:v.finish() for key,v in movies.items()}
    assert films['first']==digest(EARLY/'follow_8m.mp4')
    assert films['before']==digest(OLD_DIR/'after.mp4')
    assert counts['all']['before']==8016479
    save(dest/'audit.json',dict(code=digest(Path(__file__)),result=digest(RESULT/'frozen.json'),
         reference=digest(TARGET/'trace.jsonl'),source=digest(OUT/'labels.json'),counts=counts,
         examples=examples,frames=stats,films=films))
    print(dict(counts))
    print(examples)


if __name__=='__main__':
    run()
