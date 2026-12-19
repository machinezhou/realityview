"""Verify native frame hashes before making full-field 20 fps H.264 review copies."""
import hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

root=Path(sys.argv[1])
out=root/'review'
out.mkdir()
summary={}
labels=['low','base','high']
fonts=Path('/usr/share/fonts/truetype/dejavu')
def font(px,bold=False):
    return ImageFont.truetype(str(fonts/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),px)
h1,sub,body,title,small=font(44,True),font(24),font(29),font(24,True),font(21)
colors=['#77d4ff','#73e0bd','#fac887']
def lines(im,rows,cams,i,j,dist):
    fg='#f6f9fb'
    muted='#acbfd0'
    d=ImageDraw.Draw(im)
    d.rectangle((960,540,1919,1079),fill='#0f1d2a')
    d.text((1010,580),'REALITYVIEW    /    CARLA    /    TOWN 02',fill=colors[1],font=title)
    d.text((1010,632),['01    Tree-lined approach','02    Intersection turn'][j],fill=fg,font=h1)
    for x,t in zip([1010,1220,1420,1630],['Height','Setback','Pitch down','Horizontal FOV']):
        d.text((x,725),t,fill=muted,font=small)
    for m,(key,x,y) in enumerate(zip(labels,[0,960,0],[0,0,540])):
        cam=cams[key]
        t=[f"{cam['height_m']:g} m",f"{cam['rear_m']:g} m",f"{cam['down_deg']:.2f}°",f"{cam['hfov_deg']:.2f}°"]
        for xx,s in zip([1010,1220,1420,1630],t):
            d.text((xx,764+m*52),s,fill=colors[m] if xx==1010 else fg,font=body)
        d.rounded_rectangle((x+19,y+19,x+143,y+67),radius=8,fill='#0f1d2a')
        d.text((x+81,y+43),t[0],anchor='mm',font=title,fill=colors[m])
    d.line((1010,945,1868,945),fill='#345169',width=5)
    d.line((1010,945,1010+858*(i+1)/len(rows),945),fill=colors[1],width=5)
    d.text((1010,970),f'{i/20:05.2f} s      Frame {i:03}      {dist[i]:.1f} m traveled',fill=fg,font=sub)
    d.text((1010,1014),'Synchronized RGB    /    960 × 540 per view    /    20 fps',fill=muted,font=small)

def writer(path,size):
    return subprocess.Popen(['ffmpeg','-nostdin','-n','-v','error','-f','rawvideo','-pix_fmt','rgb24',
                '-s',size,'-r','20','-i','pipe:0','-c:v','libx264','-crf','16','-pix_fmt','yuv420p',
                '-movflags','+faststart','-preset','veryfast','-threads','5',str(path)],stdin=subprocess.PIPE)

comparison=writer(out/'follow.mp4','1920x1080')
for j,name in enumerate(['straight','turn']):
    folder=root/name
    setup=json.loads((folder/'setup.json').read_text())
    rows=[json.loads(z) for z in (folder/'frames.jsonl').read_text().splitlines()]
    assert len(rows)==240 and np.all(np.diff([r['world'] for r in rows])==1)
    ts=np.array([[v['t'] for v in r['views'].values()] for r in rows])
    assert np.ptp(ts,axis=1).max()<1e-8 and np.allclose(np.diff(ts[:,0]),.05,atol=1e-6)
    assert all(v['id']==r['world'] for r in rows for v in r['views'].values())
    dist=np.r_[0,np.linalg.norm(np.diff(np.array([r['pose'] for r in rows])[:,:3,3],axis=0),axis=1).cumsum()]
    yaw=np.rad2deg(np.unwrap(np.deg2rad([r['yaw'] for r in rows])))
    res=summary[name]=dict(setup=setup,frames=len(rows),world=[rows[k]['world'] for k in [0,-1]],
            duration=len(rows)/20,max_skew_s=np.ptp(ts,axis=1).max(),distance_m=dist[-1],yaw_range_deg=np.ptp(yaw),
            yaw_first_10s_deg=np.ptp(yaw[:200]),junction_frames=sum(r['junction'] for r in rows),
            views={},manifest_sha256=hashlib.sha256((folder/'frames.jsonl').read_bytes()).hexdigest())
    streams=[]
    for key in labels:
        source=folder/(key+'.mkv')
        decoder=subprocess.Popen(['ffmpeg','-v','error','-threads','2','-i',str(source),'-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE)
        streams.append((decoder,writer(out/f'{name}_{key}.mp4','960x540')))
        view=[r['views'][key] for r in rows]
        area=np.array([v['area'] for v in view])
        res['views'][key]=dict(median_area_fraction=np.median(area)/(960*540),
            median_centroid=np.median([v['centroid'] for v in view if v['area']],axis=0).tolist(),
            other_vehicle_gt100px=sum(v['other_px']>100 for v in view),
            under90pct_of_median=np.where(area<.9*np.median(area))[0].tolist(),
            invisible=np.where(area==0)[0].tolist(),sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    for i,r in enumerate(rows):
        im=Image.new('RGB',(1920,1080))
        for (dec,enc),k,xy in zip(streams,labels,[(0,0),(960,0),(0,540)]):
            bgr=dec.stdout.read(960*540*3)
            assert hashlib.sha256(bgr).hexdigest()==r['views'][k]['bgr_sha256']
            panel=Image.frombytes('RGB',(960,540),bgr,'raw','BGR')
            enc.stdin.write(panel.tobytes())
            im.paste(panel,xy)
        lines(im,rows,setup['cameras'],i,j,dist)
        comparison.stdin.write(im.tobytes())
    for dec,enc in streams:
        assert not dec.stdout.read() and dec.wait()==0
        enc.stdin.close()
        assert enc.wait()==0
comparison.stdin.close()
assert comparison.wait()==0
summary['videos']={}
for p in sorted(out.glob('*.mp4')):
    meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries',
        'stream=width,height,codec_name,pix_fmt,nb_read_frames,r_frame_rate,duration','-of','json',str(p)]))['streams'][0]
    assert int(meta['nb_read_frames'])==(480 if p.stem=='follow' else 240) and meta['r_frame_rate']=='20/1'
    summary['videos'][p.name]=dict(**meta,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
with (out/'manifest.json').open('x') as f:
    json.dump(summary,f,indent=2)
