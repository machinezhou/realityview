"""CPU-only paired audit. All masks, motion links, thresholds and events come from 3.3."""
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys

from measure import (ROOT, PRIOR, N, PIX, temporal, grid_for, setup_view, source_class, target,
                     cv, np, meta, digest, save, file_at, verify_video, Video, freeze, aggregate)
from scores import (SPEC, color_fields, color, regions, structure, actor_links, time_state,
                    time_group, distance, gray)
from panels import render, bar, BLUE, GREEN, AMBER, WHITE
from photometry import detail
from report_fidelity import verify


def panel(route,t,items):
    title = ('直行' if route == 'straight' else '右转') + '   /   8 m Follow'
    ribbon = np.hstack([bar(((name,col),(title,WHITE))) for name,col,im in items])
    for i in range(len(items)):
        cv.putText(ribbon,f'F{t:03d}     {t/10:04.1f} s',(832*i+600,32),cv.FONT_HERSHEY_DUPLEX,.69,WHITE,1,cv.LINE_AA)
    return np.vstack([ribbon,np.hstack([im for name,col,im in items])])


def read_pc(base,cond,t,truth,labels):
    row = cond['frames'][t]
    assert row['t'] == t and row['pts_ms'] == 100*t
    p,rec = base/f'input/frames_pc/{t:04d}.png',file_at(base/'provenance',t)
    assert digest(p) == row['rgb'] and digest(rec) == row['record']
    with np.load(rec) as f:
        record = f['owner'],f['age'],f['z']
    assert record[1].max() <= min(t,50)
    pc = cv.imread(str(p))
    valid = record[0] >= 0
    assert not pc[~valid].any()
    return pc,regions(truth,record,labels,t),valid


def joint(pc_a,gen_a,a,pc,gen,b,fields,truth,motion):
    gt,_,_,cat,_ = truth
    common = a['covered'] & b['covered']
    good = a['match'] & b['match']
    p,g = distance(pc_a,gt),distance(gen_a,gt)
    q,h = fields['before'],fields['after']
    dp,dg = distance(pc_a,pc),distance(gen_a,gen)
    masks = dict(full=b['zone'],common=common,road=common&(cat==1),nonroad=common&(cat!=1),
        traffic=common&b['traffic'],traffic_all=b['traffic'],same_match=good,
        same_road=a['road_match']&b['road_match'],same_traffic=good&b['traffic'],
        regained=b['match']&~a['match'],lost_match=a['match']&~b['match'],
        gained=b['covered']&a['hole'],lost=a['covered']&b['hole'],blank=a['hole']&b['hole'],
        same_rgb=common&(dp==0),large_change=common&(dp>90),motion_blank=motion&b['hole'])
    vals = dict(pa=p,ga=g,pb=q,gb=h,projection_change=dp,generated_change=dg,
                within10=dp<=30,gen_win10=g-h>30,gen_loss10=h-g>30)
    result = {k:color(vals,m) for k,m in masks.items()}
    for k,v in result['full'].items():
        assert v == sum(result[group][k] for group in ('common','gained','lost','blank'))
    return result


def run(out):
    base = out.parent
    route = base.name
    a,hashes,trace,cond_a,rig,_,native = freeze(route)
    rec = meta(base.parent/'sealed.json')['routes'][route]
    cond = meta(base/'conditions.json')
    assert digest(base/'conditions.json') == rec['check']['conditions']
    assert cond['camera_pose'] == digest(a/'input/camera_pose.npz') == digest(base/'input/camera_pose.npz')
    assert digest(base/'input/masks.npz') == cond['masks']
    assert digest(a/'input/masks.npz') == cond['A_masks']
    assert rec['native'] == verify_video(base/native)
    assert verify_video(base/'replay.mp4') == cond['replay'] == rec['check']['replay']
    old = meta(ROOT/'reports/phase3/fidelity.json')
    prev_hash = old['routes'][route]['hashes']
    assert old['config'] == SPEC and all(prev_hash[k] == val for k,val in hashes.items())
    for name,h in prev_hash['code'].items():
        assert digest(ROOT/'work/scripts/phase3/fidelity'/name) == h
    rows = ROOT/f'runs/phase3_fidelity/{route}/frames.json'
    assert digest(rows) == prev_hash['per_frame']
    rows_a = meta(rows)
    prior = ROOT/f'runs/depthswap/impact/{route}.json'
    impact = meta(prior)
    hashes.update(A_native=hashes['native'],A_replay=hashes['replay'],A_frames=digest(rows),
                  native=rec['native'],replay=cond['replay'],impact=digest(prior),conditions=rec['check']['conditions'])
    with np.load(base/'input/masks.npz') as m, np.load(a/'input/masks.npz') as ma:
        alpha = np.unpackbits(m['alpha']).reshape(m['shape']).astype(bool)
        np.testing.assert_array_equal(m['dynamic'],ma['dynamic'])
        motion = np.unpackbits(m['dynamic']).reshape(m['shape']).astype(bool)
    caps = [cv.VideoCapture(str(x)) for x in (a/native,base/native,base/'replay.mp4')]
    assert all(c.isOpened() and c.get(cv.CAP_PROP_FPS)==10 for c in caps)
    poses = np.load(PRIOR/'study/native5/pose.npy')
    view = setup_view(rig,8)
    intr = rig['mid_k']
    grid = grid_for(rig).reshape(-1,3)
    rays = grid @ view[:3,:3]
    labels = np.empty((N,4*PIX),'B')
    frames = []
    prev = previous = None
    light,signed = defaultdict(Counter),defaultdict(list)
    videos = {k:Video(out/(k+'.mp4'),w,h) for k,w,h in
              [('comparison',2496,528),('paired',1664,1056),('fidelity',2496,1056)]}
    for t in range(N):
        labels[t] = source_class(t).ravel()
        truth = target(t)
        gt,z,obj,cat,ego = truth
        pc_a,ma,_ = read_pc(a,cond_a,t,truth,labels)
        pc,masks,valid = read_pc(base,cond,t,truth,labels)
        np.testing.assert_array_equal(valid,alpha[t])
        gen_a,gen,replay = [c.read()[1] for c in caps]
        assert gen_a.shape == gen.shape == replay.shape == pc.shape == gt.shape == (480,832,3)
        for name,(oid,_) in SPEC[route]['actors'].items():
            masks['car_'+name] = masks['traffic'] & (obj == oid)
        fields = color_fields(pc,gen,gt,replay)
        masks['strong'] = masks['match'] & fields['pre10']
        masks['wrong_color'] = masks['mismatch'] & ~fields['pre30']
        stats = {k:color(fields,v) for k,v in masks.items()}
        edges = structure(pc,gen,gt,masks)
        ref = impact['frames'][t]['reference_depth']
        for k,item in [('zone','environment/n'),('hole','environment/unknown'),('match','environment/correct'),
                       ('traffic','traffic/n'),('traffic_match','traffic/correct'),('road_behind_car','traffic/road')]:
            assert stats[k]['n'] == ref[item],(t,k)
        assert stats['match']['before'] == ref['rgb_sum']
        current = time_state(pc,gen,gt,masks,valid)
        timing = {}
        if t:
            links = temporal(t,grid,view[:3,3],poses,view[:3,:3]@intr.T,previous,truth)
            actors = actor_links(route,trace[t-1],trace[t],intr,rays,previous,truth)
            timing = time_group(prev,current,links,actors)
            assert timing['static']['n'] == ref['common'] and timing['switch']['n'] == ref['flicker']
            assert timing['both']['n'] == ref['both'] and timing['both']['before'] == ref['change']
            for key in ('static','moving'):
                for field in ('n','gt'):
                    assert timing[key][field] == rows_a[t]['time'][key][field]
        prev,previous = current,truth
        for k in ('match','road_match','green_match','traffic_seen','mismatch','hole'):
            ix = np.flatnonzero(masks[k])
            for name,field in [('pc','before'),('dr','after')]:
                d = detail(current[field].ravel()[ix])
                light[k+'/'+name].update(d)
                signed[k+'/'+name].append(d['signed']/d['n'] if len(ix) else None)
        paired = joint(pc_a,gen_a,ma,pc,gen,masks,fields,truth,motion[t])
        for k,label in [('full','zone'),('traffic_all','traffic')]:
            old_stats = rows_a[t]['color'][label]
            assert (paired[k]['pa'],paired[k]['ga']) == (old_stats['before'],old_stats['after'])
            assert (paired[k]['pb'],paired[k]['gb']) == (stats[label]['before'],stats[label]['after'])
        frames.append(dict(t=t,pts_ms=t*100,cut=t in SPEC['starts'],color=stats,edges=edges,time=timing,joint=paired))
        generated = [('A    视觉深度  ·  原生生成',BLUE,gen_a),('B    真实源深度  ·  原生生成',GREEN,gen)]
        inputs = [('A    视觉深度  ·  投影',BLUE,pc_a),('B    真实源深度  ·  投影',GREEN,pc)]
        videos['comparison'].write(panel(route,t,generated+[('CARLA    同机位真值',AMBER,gt)]))
        videos['paired'].write(np.vstack([panel(route,t,inputs),panel(route,t,generated)]))
        videos['fidelity'].write(render(route,t,pc,gen,gt,masks,fields))
    for c in caps:
        assert not c.read()[0]
        c.release()
    hashes.update({k:v.finish() for k,v in videos.items()})
    hashes['source_categories'] = hashlib.sha256(labels).hexdigest()
    assert hashes['source_categories'] == prev_hash['source_categories']
    assert digest(base/native) == hashes['native'] and digest(a/native) == hashes['A_native']
    save(out/'frames.json',frames)
    hashes['per_frame'] = digest(out/'frames.json')
    events = {k:aggregate(frames[i:j+1]) for k,(i,j) in SPEC[route]['events'].items()}
    cuts = {name:aggregate([r for r in frames[1:] if r['cut']==flag])['time']
            for name,flag in [('cut',True),('within',False)]}
    pairs = defaultdict(Counter)
    for f in frames:
        for k,v in f['joint'].items():
            pairs[k].update(v)
    for group in ('full','common','road','nonroad','traffic'):
        for key,field in [('count','n'),('visual','pa'),('reference_depth','pb'),('within10','within10')]:
            assert pairs[group][field] == impact['joint'][group+'/'+key],(group,key)
    for s in light.values():
        assert math.isclose(s['sse'],s['bias_sq']+s['centered_sq'],rel_tol=1.e-9)
    data = dict(route=route,config=SPEC,case='phase3_B',hashes=hashes,totals=aggregate(frames),joint=pairs,
                events=events,windows=cuts,luminance=light,signs=signed,opencv=cv.__version__,numpy=np.__version__)
    verify(frames,data)
    save(out/'scores.json',data)
    print('PASS',route,len(frames),'B input and output, A/B, prior control, categories and motion links')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
