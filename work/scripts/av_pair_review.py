"""Full-window and event review for the frozen 2-input diagnostic."""
from av_pair_probe import PAIR,NAMES,ROOT,VAL,sha,inputs,get_input,read,frames_for
from av_camera_review import down,error,REPORT
import json
import numpy as np
import cv2 as cv
import av
import subprocess
import imageio_ffmpeg as ff


def video(dest,cols,end):
    b = np.zeros((41,560,1152,3),np.uint8)
    for j,(label,v) in enumerate(cols):
        x,y = j%3*384,j//3*280
        b[:,y+24:y+280,x:x+384] = v
        for i,f in enumerate(b):
            cv.putText(f,label,(x+6,y+18),cv.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv.LINE_AA)
            if j==0:
                cv.putText(f,f'{i/10:.1f}s',(300,18),cv.FONT_HERSHEY_SIMPLEX,.55,(255,235,110),1,cv.LINE_AA)
    path = dest/'event.mp4'
    subprocess.run([ff.get_ffmpeg_exe(),'-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1152x560',
                    '-r','10','-i','pipe:0','-an','-c:v','libx264rgb','-threads','4','-crf','0',
                    '-preset','veryfast',str(path)],input=b.tobytes(),check=True)
    with av.open(str(path)) as v:
        assert np.array_equal(b,np.stack([f.to_ndarray(format='rgb24') for f in v.decode(video=0)]))
    crops = []
    for i in [0,end//2,end,end+2,20,40]:
        row = np.hstack([v[i,96:,32:288] for _,v in cols[2:]])
        crops.append(cv.resize(row,(720,112),interpolation=cv.INTER_AREA))
    assert cv.imwrite(str(dest/'event.jpg'),np.vstack(crops)[:,:,::-1])


def main():
    m,routes = inputs()
    ref = read(ROOT/'reports/av32/confirm.json')['records']
    logs = [json.loads(s) for s in (PAIR/'records.jsonl').read_text().splitlines()]
    assert len(logs)==10
    results = {}
    for n in NAMES:
        r = routes[n]
        rows,front,_ = get_input(m,n,r)
        side = frames_for(rows,'rear_left')
        gt = frames_for(rows,'follow')
        p = VAL/n/'instances.npz'
        assert sha(p)==r['labels_sha']
        a = np.load(p)['ids'][:41]
        candidates = {}
        for idx in np.unique(a[:,6]):
            if idx in (0,r['hero']) or (a[:,0]==idx).any():
                continue
            mask = a[:,6]==idx
            valid = (mask.sum((1,2))>=25)&((a[:,4]==idx).sum((1,2))>=25)
            if (np.convolve(valid.astype(int),np.ones(3),'valid')==3).any():
                candidates[int(idx)] = mask & valid[:,None,None]
        assert len(candidates)==1
        idx,mask = next(iter(candidates.items()))
        times = np.where(mask.any((1,2)))[0].tolist()
        def up(x):
            return x.repeat(2,1).repeat(2,2)
        region = up(mask)
        ego = up(a[:,6]==r['hero'])
        info = dict(instance=idx,frames=times)
        cols = [('Front',front),('Rear left (matched)',side),('Follow GT',gt)]
        for tag in ['off','correct','wrong']:
            if tag=='off':
                p = ROOT/'runs/av32_confirm'/n/'0.npy'
                assert sha(p)==ref[n]['0']['sha']
            else:
                p = PAIR/n/(tag+'.npy')
                assert sha(p)==next(x['sha'] for x in logs if x['scene']==n and x['tag']==tag)
            pred = down(np.load(p))
            diff = pred.astype('f')-gt
            e = error(pred,gt)
            info[tag] = dict(event=float(e[region].mean()),scene=float(e.mean()),ego=float(e[ego].mean()),
                             temporal=float(np.abs(np.diff(diff,axis=0)).mean()))
            cols.append((tag,pred))
        results[n] = info
        video(PAIR/n,cols,max(times))
        print(n,times,[[round(v,2) for v in info[t].values()] for t in ('off','correct','wrong')])
    with (REPORT/'pair.json').open('x') as f:
        json.dump(dict(results=results,outputs=logs,probe=sha(ROOT/'work/scripts/av_pair_probe.py'),
                       review=sha(ROOT/'work/scripts/av_pair_review.py')),f,indent=2)


if __name__=='__main__':
    main()
