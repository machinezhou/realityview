"""After projection, score surface depth and object identity separately from visual quality."""
import sys
import numpy as np
import cv2
from paired_common import OUT, N, meta, digest, save

TRUCK = range(34,51)
SEDAN = range(56,73)


def masks(target):
    z = target['z']
    ids,c = target['id'],target['class']
    # The ego is the mode at the analytically expected centre for either matched framing.
    sample = ids[280:293,412:420]
    ego = int(np.bincount(sample.ravel()).argmax())
    assert np.mean(c[ids==ego]==14)>.95
    return dict(truck=c==15,sedan=(c==14)&(ids!=ego),scene=(ids!=ego)&(z<120)&(z>.25),
                road=c==1,ego=ids==ego)


def pack(s):
    return {k:int(np.count_nonzero(v)) for k,v in s.items()}


def total(rows):
    def aggregate(key,group):
        recs = [r[key] for r in group]
        return {k:sum(r[k] for r in recs) for k in recs[0]}
    d = {name:aggregate(name,rows) for name in ['truck','sedan','scene','road']}
    for obj,rg in [('truck',TRUCK),('sedan',SEDAN)]:
        d[obj+'_near'] = aggregate(obj,[rows[t] for t in rg])
    return d


def frames(label):
    folder = OUT/label
    target = label.split('_')[0]
    log = meta(folder/'log.json')
    labels = meta(OUT/'labels.json')
    for t,record in enumerate(log['frames']):
        assert t==record['t']
        raw = OUT/f'source_truth/{t:03d}.npz'
        truth = OUT/f'target_truth/{t:03d}.npz'
        assert labels['frame_hashes'][t]==[digest(raw),digest(truth)]
        with np.load(truth) as d:
            gt = {k:d[target+'_'+k] for k in ('id','class','z','bgr')}
        file = folder/f'records/{t:03d}.npz'
        assert digest(file)==record['geometry']
        with np.load(file) as d:
            z,owner = d['z'],d['owner']
        ok = owner>=0
        assert np.array_equal(ok,np.isfinite(z))
        with np.load(raw) as d:
            sid = d['instance'].ravel()[owner]
            cls = d['category'].ravel()[owner]
        sid[~ok] = 0
        cls[~ok] = 0
        yield t,gt,z,ok,sid,cls


def assess(label):
    rows = []
    for t,gt,z,ok,sid,cls in frames(label):
        regions = masks(gt)
        dz = z-gt['z']
        tol = np.maximum(.20,.02*gt['z'])
        right = sid==gt['id']
        near = ok&(abs(dz)<=tol)
        behind = ok&(dz>tol)
        in_front = ok&(dz< -tol)
        row = dict(t=t)
        for key in ['truck','sedan','scene','road']:
            roi = regions[key]
            counts = pack(dict(pixels=roi,holes=roi&~ok,match=roi&near&right,
                               close_other=roi&near&~right,behind=roi&behind,
                               far_other=roi&behind&~right,front=roi&in_front,
                               road_behind=roi&behind&(cls==1)))
            assert counts['pixels']==sum(counts[k] for k in ['holes','match','close_other','behind','front'])
            if key in ['truck','sedan']:
                fg = cls==15 if key=='truck' else ((cls==14)&~np.isin(sid,gt['id'][regions['ego']][0]))
                core = cv2.erode(roi.astype('uint8'),np.ones((5,5),np.uint8))>0
                counts.update(pack(dict(spill=fg&~roi,vehicle=roi&fg,core=core,
                                        core_far=core&behind&~right,core_match=core&near&right,
                                        core_holes=core&~ok)))
            row[key] = counts
        rows.append(row)
    assert len(rows)==N
    summary = total(rows)
    print(label,flush=True)
    for key in ['scene','truck_near','sedan_near']:
        r = summary[key]
        print(key,[round(100*r[k]/max(r['pixels'],1),2) for k in ['match','holes','far_other','front']])
    save(OUT/(label+'_audit.json'),dict(summary=summary,rows=rows))


if __name__=='__main__':
    for case in sys.argv[1:]:
        assess(case)
