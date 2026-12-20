"""Check exact shared inputs, score all seeds, and export a synchronized seed review."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageFont,ImageDraw

from paired_common import N, OUT, meta, save, Video, digest, verify_video
from paired_assess import masks,TRUCK,SEDAN
from paired_video import red, FONT, WHITE, BLUE, GREEN

ARMS=('mid_moving','mid_estimated_guard','mid_estimated_guess')
COLS=('只标运动','去掉冲突背景','前景颜色提示')


def seed_run(seed):
    base = OUT/f'seed{seed}' if seed else OUT
    clips=[]
    hashes=[]
    for name in ARMS:
        path=base/('gen_'+name)
        original=OUT/('gen_'+name)
        m=meta(path/'measurements.json')
        ref=meta(original/'measurements.json')
        assert m['seed']==seed and m['status']=='PASS'
        assert m['args'][m['args'].index('--seed')+1]==str(seed)
        for k in ['result','source','weights','prompt_sha256','torch','device']:
            assert m[k]==ref[k]
        result=meta(path/'video.json')
        assert result['source_hashes']==meta(original/'video.json')['source_hashes']
        f,=path.glob('*/generated.mp4')
        assert verify_video(f)==result['generated.mp4']['sha256']
        clips.append(cv2.VideoCapture(str(f)))
        hashes.append(digest(f))
    return clips,hashes


def run():
    packs=[seed_run(i) for i in range(4)]
    assert all(len(set(items))==4 for items in zip(*(p[1] for p in packs)))
    # The same crop is shown in all 12 cells. Full-field originals remain available.
    canvas=Image.new('RGB',(1920,1080),'#101b25')
    draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype(FONT,24,index=2)
    for j,title in enumerate(('模拟器真值',*COLS)):
        draw.text((j*480+22,12),title,GREEN if not j else BLUE,font)
    for i in range(4):
        draw.text((24,69+i*252),'种子  '+str(i),WHITE,font)
    background=cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR)
    video=Video(OUT/'seeds.mp4',1920,1080)
    measurements=[[[] for _ in ARMS] for _ in packs]
    previous=[[None]*len(ARMS) for _ in packs]
    for t in range(N):
        with np.load(OUT/f'target_truth/{t:03d}.npz') as raw:
            gt={k:raw['mid_'+k] for k in ('id','class','z','bgr')}
        reg=masks(gt)
        fg=reg['truck']|reg['sedan']
        actor=fg & red(gt['bgr'])
        expanded=cv2.dilate((reg['ego']|fg).astype('uint8'),np.ones((11,11),'uint8'))>0
        env=reg['scene']&~expanded
        sheet=background.copy()
        cv2.putText(sheet,f'{t:03d}   /   {t/10:04.1f} s',(1700,39),0,.76,(243,235,222),1,cv2.LINE_AA)
        for i,(clips,_) in enumerate(packs):
            y=64+i*252
            # Same 360 x 246 crop in every column (x 80..439, y 234..479).
            sheet[y:y+246,110:470]=gt['bgr'][234:,80:440]
            for j,cap in enumerate(clips):
                ok,img=cap.read()
                assert ok
                x=(j+1)*480+60
                sheet[y:y+246,x:x+360]=img[234:,80:440]
                color=red(img)
                error=img.astype('int16')-gt['bgr']
                line=dict(t=t,outside=int((color&~fg).sum()),pixels=int(actor.sum()),
                          hit=int((color&actor).sum()),background=int(env.sum()),
                          mae_sum=int(np.abs(error[env]).sum()))
                for name in ('truck','sedan'):
                    live=actor&reg[name]
                    line[name+'_hit']=int((live&color).sum())
                    line[name+'_red']=int(live.sum())
                if t:
                    overlap=env&last_env
                    line.update(mutual=int(overlap.sum()),
                                diff_sum=int(np.abs((error-previous[i][j])[overlap]).sum()))
                previous[i][j]=error
                measurements[i][j].append(line)
        last_env=env
        video.write(sheet)
    for clips,_ in packs:
        for cap in clips:
            assert not cap.read()[0]
            cap.release()
    summary=[]
    for i,results in enumerate(measurements):
        summary.append({})
        for j,run in enumerate(results):
            def total(key,times=range(N)):
                return sum(run[t].get(key,0) for t in times)
            stats=dict(background_mae=total('mae_sum')/total('background')/3,
                       temporal_residual=total('diff_sum')/total('mutual')/3)
            for k,rg in [('truck',TRUCK),('sedan',SEDAN)]:
                stats[k]=dict(red_hit=total(k+'_hit',rg)/total(k+'_red',rg),outside=total('outside',rg))
            summary[i][ARMS[j]]=stats
    save(OUT/'seeds.json',dict(sha256=video.finish(),summary=summary,inputs=[p[1] for p in packs],
                               measurements=measurements,script=digest(Path(__file__))))
    for name in ARMS:
        print(name,[round(s[name]['truck']['red_hit']*100,1) for s in summary])


if __name__=='__main__':
    run()
