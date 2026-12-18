"""Evaluate the frozen camera panel only after generation."""
from av_camera_probe import OUT, ROOT, VAL, NAMES, TASKS, controls, inputs, read, sha
from av32_eval import frames_for
import numpy as np
import json
import cv2 as cv
import imageio_ffmpeg as ff
import subprocess
import av

REPORT = ROOT/'reports/av_camera'


def down(video):
    return np.stack([cv.resize(x,(384,256),interpolation=cv.INTER_AREA) for x in video])


def error(a,b):
    return np.abs(a.astype('f')-b).mean(-1)


def evaluate(a,b,ids,index,hero):
    diff = a.astype('f')-b
    e = np.abs(diff).mean(-1)
    result = dict(mae=float(e.mean()),temporal=float(np.abs(np.diff(diff,axis=0)).mean()),
                  first=float(e[0].mean()),drift=float(error(a[1:],a[:-1]).mean()))
    t = ids[:,index]
    other = (t!=hero)&(t!=0)
    same = np.stack([np.isin(v,ids[i,0]) for i,v in enumerate(t)])
    ever = np.isin(t,ids[:,0])
    for key,mask in [('same',other&same),('later_or_earlier',other&ever&~same),
                     ('unseen',other&~ever)]:
        valid = mask.sum((1,2))>=25
        region = mask.repeat(2,1).repeat(2,2)&valid[:,None,None]
        result[key] = dict(frames=int(valid.sum()),mae=float(e[region].mean()) if region.any() else None)
    return result


def panel(dest,cols):
    buf = np.zeros((41,4*280,3*384,3),np.uint8)
    for j,(label,v) in enumerate(cols):
        x,y = j%3*384,j//3*280
        buf[:,y+24:y+280,x:x+384] = v
        for i,f in enumerate(buf):
            cv.putText(f,label,(x+6,y+18),cv.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv.LINE_AA)
            if not j:
                cv.putText(f,f'{i/10:.1f}s',(300,18),cv.FONT_HERSHEY_SIMPLEX,.55,(255,235,110),1,cv.LINE_AA)
    p = dest/'controls.mp4'
    subprocess.run([ff.get_ffmpeg_exe(),'-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1152x1120',
                    '-r','10','-i','pipe:0','-an','-c:v','libx264rgb','-threads','4','-crf','0',
                    '-preset','veryfast',str(p)],input=buf.tobytes(),check=True)
    with av.open(str(p)) as v:
        assert np.array_equal(buf,np.stack([f.to_ndarray(format='rgb24') for f in v.decode(video=0)]))
    for j,k in enumerate(['source','synth','follow','static']):
        frames = [cv.resize(buf[i,j*280:(j+1)*280],(720,175),interpolation=cv.INTER_AREA) for i in (0,10,20,30,40)]
        assert cv.imwrite(str(dest/(k+'.jpg')),np.vstack(frames)[:,:,::-1])


def main():
    m,routes = inputs()
    ref = read(ROOT/'reports/av32/confirm.json')['records']
    logs = [json.loads(s) for s in (OUT/'records.jsonl').read_text().splitlines()]
    assert len(logs)==16
    results = {}
    for n in NAMES:
        dest = OUT/n
        r = routes[n]
        rows,_ = controls(m,n,r)
        p = VAL/n/'instances.npz'
        assert sha(p)==r['labels_sha']
        ids = np.load(p)['ids'][:41]
        cams = [v[0] for v in m['rig']]
        gt = {k:frames_for(rows,k) for k in (*TASKS[:3],'follow')}
        gen = {}
        for k in (*TASKS,'follow'):
            p = dest/(k+'.npy') if k!='follow' else ROOT/'runs/av32_confirm'/n/'0.npy'
            h = next(x['sha'] for x in logs if x['scene']==n and x['task']==k) if k!='follow' else ref[n]['0']['sha']
            assert sha(p)==h
            gen[k] = down(np.load(p))
        results[n] = {}
        for k in gt:
            score = evaluate(gen[k],gt[k],ids,cams.index(k),r['hero'])
            if k in TASKS[1:3]:
                opp = 'front_right' if k=='front_left' else 'front_left'
                score['wrong'] = float(error(gen[opp],gt[k]).mean())
                score['copy'] = float(error(gt['front'],gt[k]).mean())
            results[n][k] = score
        still = np.repeat(gt['follow'][:1],41,axis=0)
        results[n]['static'] = evaluate(gen['static'],still,np.repeat(ids[:1],41,axis=0),6,r['hero'])
        cols = [(prefix+k,a[k]) for prefix,a in [('GT ',gt),('AV ',gen)] for k in ('front_left','front','front_right')]
        cols.extend([('Follow GT',gt['follow']),('AV Follow',gen['follow']),
                     ('AV 250 reference',down(np.load(ROOT/'runs/av32_confirm'/n/'250.npy'))),
                     ('Frozen front',np.repeat(gt['front'][:1],41,axis=0)),('Frozen Follow GT',still),
                     ('AV frozen',gen['static'])])
        assert sha(ROOT/'runs/av32_confirm'/n/'250.npy')==ref[n]['250']['sha']
        panel(dest,cols)
    REPORT.mkdir(exist_ok=True)
    with (REPORT/'scores.json').open('x') as f:
        json.dump(dict(results=results,outputs=logs,probe=sha(ROOT/'work/scripts/av_camera_probe.py'),
                       review=sha(ROOT/'work/scripts/av_camera_review.py')),f,indent=2)


if __name__=='__main__':
    main()
