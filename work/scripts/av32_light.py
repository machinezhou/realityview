"""Post-hoc diagnostics only. No output corrections or checkpoint reselection."""
from av32_eval import *

m = read(VAL/'manifest.json')
selected = str(read(REPORT/'confirm.json')['chosen'])
out = {}
for name in plan['confirm']:
    rows = [r for r in m['frames'] if r['scene']==name][:41]
    gt = frames_for(rows,'follow').astype('f')
    out[name] = {}
    for k in ['0',selected]:
        a = np.load(ROOT/'runs/av32_confirm'/name/(k+'.npy'))
        pred = np.stack([cv.resize(i,(384,256),interpolation=cv.INTER_AREA) for i in a]).astype('f')
        delta = pred-gt
        offset = delta.mean((1,2),keepdims=True)
        out[name][k] = dict(bias=float(offset.mean()),centered_mae=float(np.abs(delta-offset).mean()))
(REPORT/'light.json').write_text(json.dumps(out,indent=2)+'\n')
for k in ['0',selected]:
    print(k,np.mean([[r[k]['bias'],r[k]['centered_mae']] for r in out.values()],0))
print('wins',sum(r[selected]['centered_mae']<r['0']['centered_mae'] for r in out.values()))
