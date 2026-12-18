"""Post-selection paired analysis, with CARLA-only inspection videos."""
from av32_eval import *
import av
import subprocess
import imageio_ffmpeg


def video(path,cols):
    canvas = np.zeros((41,560,768,3),np.uint8)
    for i,(label,v) in enumerate(cols):
        y,x = i//2*280,i%2*384
        for t,frame in enumerate(v):
            tile = canvas[t,y:y+280,x:x+384]
            tile[24:] = cv.resize(frame,(384,256),interpolation=cv.INTER_AREA)
            cv.putText(tile,label,(8,17),cv.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv.LINE_AA)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-n','-f','rawvideo',
                    '-pix_fmt','rgb24','-s','768x560','-r','10','-i','pipe:0','-an',
                    '-c:v','libx264rgb','-crf','0','-threads','4','-preset','veryfast',str(path)],
                    input=canvas.tobytes(),check=True)
    with av.open(str(path)) as f:
        assert f.streams.video[0].average_rate==10
        assert np.array_equal(np.stack([im.to_ndarray(format='rgb24') for im in f.decode(video=0)]),canvas)


def compare(records,chosen):
    result = {}
    rng = np.random.default_rng(1234)
    for key in KEYS+['moving','hidden','ego_rgb','amplitude_gap','scene_edge','vehicle_edge','flow_error']:
        pairs = [[r['0'][key],r[str(chosen)][key]] for r in records if r['0'][key] is not None]
        if not pairs:
            continue
        a,b = np.array(pairs).T
        diff = b-a
        sample = rng.choice(diff,size=(10000,len(diff))).mean(1)
        result[key] = dict(n=len(diff),base=float(a.mean()),adapted=float(b.mean()),
                           delta=float(diff.mean()),wins=int((diff<0).sum()),
                           interval=np.percentile(sample,[2.5,97.5]).tolist())
    return result


def extra(pred,gt,ids,hero):
    def gray(v):
        return [cv.cvtColor(cv.resize(x,(384,256),interpolation=cv.INTER_AREA),cv.COLOR_RGB2GRAY) for x in v]
    def flow(g):
        return np.stack([cv.calcOpticalFlowFarneback(a,b,None,.5,4,17,3,5,1.1,0) for a,b in zip(g,g[1:])])
    def edges(g):
        return np.stack([cv.Canny(a,50,110)>0 for a in g])
    def dilate(e):
        return np.stack([cv.dilate(a.astype('uint8'),np.ones((7,7),'uint8'))>0 for a in e])
    p,q = gray(pred),gray(gt)
    a,b = edges(p),edges(q)
    error = np.linalg.norm(flow(p)-flow(q),axis=-1)
    mask = (ids!=0)&(ids!=hero)
    mask = np.repeat(np.repeat(mask,2,1),2,2)
    area = dilate(mask)
    misses = (a&~dilate(b)).astype(float)+(b&~dilate(a))
    denom = a.astype(float)+b
    return dict(scene_edge=float(misses.sum()/denom.sum()),
                vehicle_edge=float(misses[area].sum()/max(1,denom[area].sum())),
                flow_error=float(error[(mask[1:]|mask[:-1])].mean()))


def main():
    results = read(REPORT/'confirm.json')
    chosen = results['chosen']
    records = results['records']
    val = read(VAL/'manifest.json')
    routes = read(ROOT/'reports/g3_scale/freeze.json')['routes']
    out = ROOT/'runs/av32_review'
    out.mkdir(exist_ok=True)
    for n,r in records.items():
        rows,x,_ = get_input(val,n,routes[n])
        gt = frames_for(rows,'follow')
        cols = [('Front',x),('Follow GT',gt)]
        for step in [0,chosen]:
            path = ROOT/'runs/av32_confirm'/n/f'{step}.npy'
            assert sha(path)==r[str(step)]['sha']
            a = np.load(path)
            ids = np.load(VAL/n/'instances.npz')['ids'][:41,6]
            r[str(step)].update(extra(a,gt,ids,routes[n]['hero']))
            cols.append((f'LoRA {step}' if step else 'Official',a))
        if not (out/f'{n}.mp4').exists():
            video(out/f'{n}.mp4',cols)
    groups = dict(all=list(records),turn=[n for n in records if 'turn' in routes[n]['tags']])
    report = {g:compare([records[n] for n in names],chosen) for g,names in groups.items()}
    report['groups'] = groups
    report['extra'] = {n:{s:{k:v for k,v in a.items() if k in ('scene_edge','vehicle_edge','flow_error')}
                         for s,a in r.items()} for n,r in records.items()}
    (REPORT/'paired.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
