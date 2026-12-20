"""Diagnose identity changes, background leaks and collateral losses after tracking."""
from collections import Counter
from common import BASE,N,ROOT,SIZE,verify,file_at,frame,np,cv,Video,save,meta,digest
from paired_assess import masks,TRUCK,SEDAN
from paired_environment import read_gt
from assess import SRC,source,total


def evaluate(mode):
    path = BASE/mode/'motion'
    ref = verify(path)
    arm = ref['arm']
    base = BASE/('depth' if mode=='product' else 'study')/arm
    memory = BASE/mode/(arm+'5')
    assert digest(memory/'frozen.json')==ref['memory']
    verify(memory)
    verify(base)
    out = BASE/'review'/('objects_'+mode)
    out.mkdir()
    streams = {name:Video(out/(name+'.mp4'),832,480) for name in ('filtered','guard','motion','tracks')}
    labels = meta(SRC/'labels.json')['frame_hashes']
    rows = []
    totals = Counter()
    for t in range(N):
        gt = read_gt(t,labels)
        areas = masks(gt)
        env = areas['scene']
        cars = areas['truck']|areas['sedan']
        with np.load(file_at(path,t)) as a:
            mov,tid,occ,block,reject,idx,labels0 = (a[k] for k in
                ['motion','track','candidate','blocked','reject','source','tid'])
        with np.load(file_at(base,t)) as a:
            oid,z = a['owner'],a['z']
        with np.load(file_at(memory,t)) as a:
            valid = (oid>=0)&((a['votes']&1)>0)&((a['votes']&4)==0)
            past,age,pixel = a['flat'],a['age'],a['owner']
            bgr = frame(t).reshape(-1,3)[oid]
            bgr[~valid] = 0
            bgr.reshape(-1,3)[past] = a['bgr']
            z.flat[past] = a['z']
        sid = source(t)[0][oid]
        cls = source(t)[1][oid]
        hist = np.zeros_like(env)
        hist.flat[past] = True
        for dt in np.unique(age):
            use = age==dt
            sid.flat[past[use]] = source(t-int(dt))[0][pixel[use]]
            cls.flat[past[use]] = source(t-int(dt))[1][pixel[use]]
        same = sid==gt['id']
        dz = z-gt['z']
        tol = np.maximum(.20,.02*gt['z'])
        before = valid|hist
        after = before.copy()
        after.flat[past[reject]] = False
        guard = after&~block
        through = ~same&(dz>tol)&cars
        match = same&(abs(dz)<=tol)&env
        stale = hist&np.isin(cls,[14,15])&~cars&env
        assert np.all(~mov|valid) and not np.any(mov&block)
        row = dict(t=t,historical_rejected=int(reject.sum()),candidates=total(occ),
                   off_car=total(occ&~cars),correct_lost=total(before&~guard&match),
                   current_correct_lost=total(valid&~guard&match),detected=total(mov&cars),
                   gt_vehicle=total(cars),outside=total(mov&~cars),through_current=total(valid&through))
        for name,test in [('before',before),('filtered',after),('guard',guard)]:
            row[name+'_through'] = total(through&test)
            row[name+'_stale'] = total(stale&test)
            row[name+'_match'] = total(match&test&cars)
            row[name+'_hole'] = total(cars&~test)
        detail = {}
        for key,category in [('truck',15),('sedan',14)]:
            sub = labels0[source(t)[1][idx]==category]
            ids = Counter(sub[sub>0].tolist())
            detail[key] = dict(count=len(sub),tracked=sum(ids.values()),major=ids.most_common(1)[0][0] if ids else 0,
                              parts=len(ids),top=ids.most_common(4),correct=total(areas[key]&match&guard),
                              pixels=total(areas[key]),leak=total(areas[key]&through&guard))
        totals.update(row)
        rows.append(dict(row,identity=detail))
        masked = bgr.copy()
        masked[~after] = 0
        streams['filtered'].write(masked)
        masked[~guard] = 0
        streams['guard'].write(masked)
        mark = bgr//3
        mark[occ] = [37,171,242]
        mark[block&after] = [58,66,232]
        mark[mov] = [164,246,75]
        streams['motion'].write(mark)
        tracking = bgr//3
        for num in np.unique(tid[mov]):
            if not num:
                continue
            yy,xx = np.where(tid==num)
            col = tuple(int(v) for v in (np.array([57,99,170])*int(num))%155+100)
            tracking[yy,xx] = col
            cv.putText(tracking,'#'+str(num),(int(xx.mean()),max(20,int(yy.min())-4)),cv.FONT_HERSHEY_SIMPLEX,.58,col,2,cv.LINE_AA)
        streams['tracks'].write(tracking)
    films = {k:s.finish() for k,s in streams.items()}
    identity = {}
    for obj,interval in [('truck',TRUCK),('sedan',SEDAN)]:
        series = [rows[t]['identity'][obj] for t in interval]
        seq = [s['major'] for s in series]
        identity[obj] = dict(major=seq,distinct=len(set(seq)-{0}),missing=seq.count(0),
              adjacent_switch=sum(1 for x,y in zip(seq,seq[1:]) if x and y and x!=y),
              fragmented=sum(s['parts']>1 for s in series))
    save(out/'audit.json',dict(totals=totals,near=identity,rows=rows,films=films,tracking=digest(path/'frozen.json')))
    print(mode,dict(totals),identity,flush=True)


for mode in ['product','study']:
    evaluate(mode)
