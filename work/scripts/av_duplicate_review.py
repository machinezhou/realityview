"""Compare same-source outputs with the frozen single and rear-left runs."""
import json
import numpy as np
import cv2 as cv
from av_duplicate import OUT as DUP, ROOT, inputs, get_input, sha
from av_near import OUT as NEAR
import sys
mode = sys.argv[1] if len(sys.argv)>1 else 'duplicate'
assert mode in ('duplicate','near')
OUT = DUP if mode=='duplicate' else NEAR
from av_camera_review import REPORT, down, frames_for, read
from av_pair_probe import PAIR

m,routes = inputs()
records = [json.loads(s) for s in (OUT/'records.jsonl').read_text().splitlines()]
assert len(records)==5
old = read(REPORT/'pair.json')
ref = read(ROOT/'reports/av32/confirm.json')['records']
sheets = []
for r in records:
    n = r['scene']
    rows,_,_ = get_input(m,n,routes[n])
    gt = frames_for(rows,'follow')
    cols = [gt]
    for tag,p,h in [('off',ROOT/'runs/av32_confirm'/n/'0.npy',ref[n]['0']['sha']),
                    (mode,OUT/(n+'.npy'),r['sha']),
                    ('correct',PAIR/n/'correct.npy',next(v['sha'] for v in old['outputs']
                                                        if v['scene']==n and v['tag']=='correct'))]:
        assert sha(p)==h
        a = down(np.load(p))
        e = a.astype('f')-gt
        r[tag] = dict(scene=float(np.abs(e).mean()),temporal=float(np.abs(np.diff(e,axis=0)).mean()))
        cols.append(a)
    strip = np.vstack([np.hstack([v[i] for v in cols]) for i in (0,10,20,30,40)])
    cv.imwrite(str(OUT/(n+'.jpg')),strip[:,:,::-1])
    sheets.append(cv.resize(np.vstack([strip[0:256],strip[-256:]]),(736,245),interpolation=cv.INTER_AREA))
cv.imwrite(str(OUT/'panel.jpg'),np.vstack(sheets)[:,:,::-1])
with (REPORT/(mode+'.json')).open('x') as f:
    json.dump(dict(records=records,script=sha(ROOT/'work/scripts'/('av_'+mode+'.py')),
                   review=sha(ROOT/'work/scripts/av_duplicate_review.py')),f,indent=2)
for r in records:
    print(r['scene'],r.get('passes'),r.get('max_projection_delta'),[(round(r[k]['scene'],2),round(r[k]['temporal'],2))
                                                           for k in ['off',mode,'correct']])
print(np.mean([list(r[mode].values()) for r in records],axis=0))
