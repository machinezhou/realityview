"""Four-way motion-channel ablation. Source and target trees are evaluation-only."""
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys

from measure import (ROOT, PRIOR, N, PIX, temporal, grid_for, setup_view, source_class, target,
                     cv, np, meta, digest, save, verify_video, Video, freeze, aggregate)
from scores import (SPEC, color_fields, color, structure, actor_links, time_state,
                    time_group, distance)
from panels import bar, BLUE, GREEN, AMBER, WHITE, DARK
from photometry import detail
from phase3.depth_b.compare import panel, read_pc
from report_fidelity import verify

PAIRS = [('A','C1'),('B','C2')]
TITLES = {'A':'A    视觉深度 · 运动开','C1':'C1    视觉深度 · 运动关',
          'B':'B    真实源深度 · 运动开','C2':'C2    真实源深度 · 运动关','GT':'CARLA    同机位真值'}
NAMES = dict(truck='货车',red='红车',lead='前车',silver='银车')


def views(route,t,imgs,obj,traffic,videos):
    cols = dict(A=BLUE,C1=GREEN,B=BLUE,C2=GREEN,GT=AMBER)
    def row(tags):
        return panel(route,t,[(TITLES[tag],cols[tag],imgs[tag]) for tag in tags])
    videos['comparison'].write(np.vstack([row(tags) for tags in PAIRS]))
    videos['reference'].write(np.vstack([row((*tags,'GT')) for tags in PAIRS]))
    # Use the very same crop for all clips. Follow the visible GT bounding box
    # without changing pixel size, and leave the row dark while GT is absent.
    lines=[]
    boxes={}
    for name,(oid,_) in SPEC[route]['actors'].items():
        y,x=np.where(traffic & (obj==oid))
        label=NAMES[name]
        if len(x):
            i=int(np.clip((x.min()+x.max())//2-208,0,416))
            j=int(np.clip((y.min()+y.max())//2-150,0,180))
            boxes[name]=[i,j,416,300]
        else:
            boxes[name]=None
            label+=' · 真值不可见'
        cells=[]
        for tag in ('A','C1','GT','B','C2'):
            short=dict(A='A  视觉 · 开',C1='C1  视觉 · 关',GT='真值',B='B  源深度 · 开',C2='C2  源深度 · 关')
            title=bar(((short[tag],cols[tag]),(label,WHITE)))[:,:416].copy()
            cv.putText(title,f'{t/10:04.1f}s',(339,30),cv.FONT_HERSHEY_DUPLEX,.55,WHITE,1,cv.LINE_AA)
            body=imgs[tag][j:j+300,i:i+416] if len(x) else np.full((300,416,3),DARK,'B')
            cells.append(np.vstack([title,body]))
        lines.append(np.hstack(cells))
    videos['vehicles'].write(np.vstack(lines))
    return boxes


def crosscheck(old,new):
    # Pixel set and all pre-generation values must agree exactly with 3.3/3.4 B.
    for key,v in old['color'].items():
        for field in ('n','before','replay','codec','pre10','pre20','pre30'):
            assert new['color'][key][field]==v[field],(key,field)
    for key,v in old['time'].items():
        for field in ('n','gt','before','pc'):
            assert new['time'][key][field]==v[field],(key,field)
    for key,v in old['edges'].items():
        for field in v.keys()-{'b','b_near','ref_b'}:
            assert new['edges'][key][field]==v[field],(key,field)


def analyze(pc,gen,gt,replay,masks,valid,previous,links,actors,light,t):
    fields=color_fields(pc,gen,gt,replay)
    masks['strong']=masks['match'] & fields['pre10']
    masks['wrong_color']=masks['mismatch'] & ~fields['pre30']
    colors={k:color(fields,v) for k,v in masks.items()}
    current=time_state(pc,gen,gt,masks,valid)
    time=time_group(previous,current,links,actors) if t else {}
    for k in ('match','road_match','green_match','traffic_seen','mismatch','hole'):
        ix=np.flatnonzero(masks[k])
        for name,field in [('pc','before'),('dr','after')]:
            light[k+'/'+name].update(detail(current[field].ravel()[ix]))
    row=dict(t=t,pts_ms=100*t,cut=t in SPEC['starts'],color=colors,
             edges=structure(pc,gen,gt,masks),time=time)
    return row,current,fields['after']


def paired_scores(imgs,errors,masks,motion,rows,t):
    a,b=masks['A'],masks['B']
    tr=a['traffic']
    assert np.array_equal(tr,b['traffic'])
    scopes=dict(zone=a['zone'],traffic=tr,static=a['static'],marked=tr&motion,unmarked=tr&~motion,
        conflict=tr&motion&b['hole'],marked_both=tr&motion&b['covered'],
        common=tr&a['covered']&b['covered'],blank=tr&a['hole']&b['hole'],
        A_only=tr&a['covered']&b['hole'],B_only=tr&a['hole']&b['covered'],
        same_match=a['match']&b['match'],same_traffic=a['traffic_match']&b['traffic_match'],
        A_hole=a['traffic_hole'],B_hole=b['traffic_hole'],A_seen=a['traffic_seen'],B_seen=b['traffic_seen'])
    scopes.update({k:v for k,v in a.items() if k.startswith('car_')})
    assert not (motion & ~a['frame']).any()
    values=errors.copy()
    for on,off in PAIRS:
        delta=errors[off]-errors[on]
        values[off+'_change']=distance(imgs[on],imgs[off])
        values[off+'_worse10']=delta>30
        values[off+'_better10']=delta< -30
    values['off_geometry_change']=distance(imgs['C1'],imgs['C2'])
    joint={name:color(values,region) for name,region in scopes.items()}
    for field,total in joint['traffic'].items():
        assert total==joint['marked'][field]+joint['unmarked'][field]
        assert joint['marked'][field]==joint['conflict'][field]+joint['marked_both'][field]
        assert total==sum(joint[k][field] for k in ['common','blank','A_only','B_only'])
    for k in ('zone','traffic','static',*(k for k in scopes if k.startswith('car_'))):
        for tag,seq in rows.items():
            v=seq[t]['color'][k]
            assert (joint[k]['n'],joint[k][tag])==(v['n'],v['after'])
    return joint


def run(out):
    route=out.name
    a,hashes,trace,cond_a,rig,_,native=freeze(route)
    root=ROOT/'runs'
    b=root/'phase3_B'/route
    bases=dict(A=a,B=b,C1=root/'phase3_C1'/route,C2=root/'phase3_C2'/route)
    gate=meta(out.parent/'baseline.json')
    seal=meta(out.parent/'sealed.json')
    assert seal['inputs']==digest(out.parent/'inputs.json')
    assert meta(out.parent/'inputs.json')['baseline']==digest(out.parent/'baseline.json')
    for field,name in [('native','native'),('metrics','fidelity'),('B','depth_b')]:
        assert digest(ROOT/f'reports/phase3/{name}.json')==gate[field]
    old=meta(ROOT/'reports/phase3/fidelity.json')
    assert old['config']==SPEC
    ah=old['routes'][route]['hashes']
    bh=meta(ROOT/'reports/phase3/depth_b.json')['routes'][route]['hashes']
    assert all(ah[k]==bh[k]==v for k,v in hashes.items() if k not in ('replay','native'))
    for name,h in ah['code'].items():
        assert digest(ROOT/'work/scripts/phase3/fidelity'/name)==h
    paths={'A':root/'phase3_fidelity'/route/'frames.json','B':b/'review/frames.json'}
    assert digest(paths['A'])==ah['per_frame'] and digest(paths['B'])==bh['per_frame']
    frames={k:meta(p) for k,p in paths.items()}
    frames.update(C1=[],C2=[])
    assert digest(b/'conditions.json')==bh['conditions']
    cond={'A':cond_a,'B':meta(b/'conditions.json')}
    caps={}
    alphas={}
    videos={}
    native_hash={}
    for on,off in PAIRS:
        src=bases[on]
        parent=ah if on=='A' else bh
        record=seal['routes'][route][off]
        assert verify_video(src/'replay.mp4')==parent['replay']
        caps[on+'_pc']=cv.VideoCapture(str(src/'replay.mp4'))
        assert parent['native']==record['parent']
        for k,h in [(on,record['parent']),(off,record['native'])]:
            assert verify_video(bases[k]/native)==h
            caps[k]=cv.VideoCapture(str(bases[k]/native))
            native_hash[k]=h
        with np.load(src/'input/masks.npz') as m:
            alphas[on]=np.unpackbits(m['alpha']).reshape(m['shape']).astype(bool)
            if on=='A':
                motion=np.unpackbits(m['dynamic']).reshape(m['shape']).astype(bool)
            else:
                np.testing.assert_array_equal(motion,np.unpackbits(m['dynamic']).reshape(m['shape']))
    assert not (motion & ~alphas['A']).any()
    assert all(c.isOpened() and c.get(cv.CAP_PROP_FPS)==10 for c in caps.values())
    for name,w,h in [('comparison',1664,1056),('reference',2496,1056),('vehicles',2080,696)]:
        videos[name]=Video(out/(name+'.mp4'),w,h)
    poses=np.load(PRIOR/'study/native5/pose.npy')
    view=setup_view(rig,8)
    intr=rig['mid_k']
    grid=grid_for(rig).reshape(-1,3)
    rays=grid@view[:3,:3]
    labels=np.empty((N,4*PIX),'B')
    previous=None
    states=dict(C1=None,C2=None)
    lights={tag:defaultdict(Counter) for tag in states}
    joint=[]
    for t in range(N):
        imgs={k:c.read()[1] for k,c in caps.items()}
        assert all(v.shape==(480,832,3) for v in imgs.values())
        labels[t]=source_class(t).ravel()
        truth=target(t)
        gt,_,obj,cat,ego=truth
        imgs['GT']=gt
        links=temporal(t,grid,view[:3,3],poses,view[:3,:3]@intr.T,previous,truth) if t else None
        actors=list(actor_links(route,trace[t-1],trace[t],intr,rays,previous,truth)) if t else None
        errors={}
        masks={}
        for on,off in PAIRS:
            pc,m,valid=read_pc(bases[on],cond[on],t,truth,labels)
            np.testing.assert_array_equal(valid,alphas[on][t])
            for name,(oid,_) in SPEC[route]['actors'].items():
                m['car_'+name]=m['traffic'] & (obj==oid)
            masks[on]=m
            errors[on]=distance(imgs[on],gt)
            row,states[off],errors[off]=analyze(pc,imgs[off],gt,imgs[on+'_pc'],m,valid,
                                                states[off],links,actors,lights[off],t)
            crosscheck(frames[on][t],row)
            frames[off].append(row)
        previous=truth
        scores=paired_scores(imgs,errors,masks,motion[t],frames,t)
        boxes=views(route,t,imgs,obj,masks['A']['traffic'],videos)
        joint.append(dict(t=t,pts_ms=100*t,marked=int(motion[t].sum()),boxes=boxes,stats=scores))
    for c in caps.values():
        assert not c.read()[0]
        c.release()
    media={k:v.finish() for k,v in videos.items()}
    assert hashlib.sha256(labels).hexdigest()==ah['source_categories']==bh['source_categories']
    assert all(digest(bases[k]/native)==h for k,h in native_hash.items())
    hashes.update(native_hash=native_hash,source_categories=ah['source_categories'],B_replay=bh['replay'],
                  A_frames=ah['per_frame'],B_frames=bh['per_frame'],seal=digest(out.parent/'sealed.json'))
    for tag in ('C1','C2'):
        seq=frames[tag]
        save(out/(tag+'_frames.json'),seq)
        hashes[tag+'_frames']=digest(out/(tag+'_frames.json'))
        for s in lights[tag].values():
            assert math.isclose(s['sse'],s['bias_sq']+s['centered_sq'],rel_tol=1.e-9)
    totals={}
    for tag,seq in frames.items():
        events={k:aggregate(seq[i:j+1]) for k,(i,j) in SPEC[route]['events'].items()}
        cuts={name:aggregate([r for r in seq[1:] if r['cut']==flag])['time']
              for name,flag in [('cut',True),('within',False)]}
        stats=dict(route=route,config=SPEC,totals=aggregate(seq),windows=cuts,events=events)
        verify(seq,stats)
        totals[tag]=stats
    sums=defaultdict(Counter)
    for r in joint:
        for k,v in r['stats'].items():
            sums[k].update(v)
    save(out/'joint.json',joint)
    hashes['joint']=digest(out/'joint.json')
    save(out/'scores.json',dict(route=route,hashes=hashes,media=media,groups=totals,joint=sums,
                                luminance=lights,opencv=cv.__version__,numpy=np.__version__))
    print('PASS',route,'4-way, 101 frames, identical inputs and 100 temporal links per pair')


if __name__=='__main__':
    run(Path(sys.argv[1]))
