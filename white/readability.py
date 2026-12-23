"""Review-only matched lights-off controls, scale ladder and fence comparison."""
from pathlib import Path
import json,subprocess,sys,collections
from PIL import Image,ImageDraw
import numpy as np

sizes=(1280,960,832,512)
def read(p):return json.loads(p.read_text())
def source(e):
    d=Path('runs/pair06'+('' if e=='straight' else '_'+e))
    return Path(read(d/'manifest.json')['source'])
def raw(d,t,kind='gt'):return np.load(d/f'{t:03}_{kind}.npy')
def video(dst,name,frames):
    for i,im in enumerate(frames):
        if i==0:
            proc=subprocess.Popen(['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24',
                '-s','%dx%d'%im.size,'-r','10','-i','-','-c:v','libx264','-threads','3','-crf','12',
                '-pix_fmt','yuv444p',str(dst/(name+'.mp4'))],stdin=subprocess.PIPE)
        proc.stdin.write(im.tobytes())
        if i in (41,50,80):im.save(dst/f'{name}{i}.png')
    proc.stdin.close()
    assert proc.wait()==0 and i==99

def resize(img,w):
    return img if w==1280 else img.resize((w,w*9//16),Image.Resampling.LANCZOS)

def scales(root,stats):
    events=['straight','brake','left','right','hazard']
    paths={e:source(e) for e in events}
    data={e:read(root/(e+'.json')) for e in events}
    scores=collections.defaultdict(list)
    for t in range(100):
        images={e:Image.fromarray(raw(p,t)) for e,p in paths.items()}
        out=Image.new('RGB',(1280,600))
        draw=ImageDraw.Draw(out)
        draw.text((5,3),f't={t}   hazard + brake / left / right    ego then lead   |   B L R   ? unknown')
        for j,w in enumerate(sizes):
            x=j*320
            draw.text((x,22),str(w))
            s=w/1280
            scaled={e:resize(im,w) for e,im in images.items()}
            for k,e in enumerate(['hazard','left','right']):
                for a,(y,r) in enumerate([(526,64),(315,32)]):
                    rows=data[e][6*t+3*a:6*t+3*a+3]
                    label=''.join('?' if q['state'] is None else q['channel'] if q['state'] else '-' for q in rows)
                    top=40+k*184+a*92
                    crop=scaled[e].crop(tuple(round(v*s) for v in (640-r,y-r*.25,640+r,y+r*.25)))
                    out.paste(crop.resize((320,80),Image.Resampling.NEAREST),(x,top))
                    draw.text((x,top+80),e+' '+('lead' if a else 'ego')+' '+label)
            for c,e in enumerate(['brake','left','right']):
                for a in range(2):
                    idx=t*6+a*3+c
                    row=data[e][idx]
                    assert row['actor']==a and row['channel']=='BLR'[c] and data['straight'][idx]['state'] is False
                    if row['state'] is None:continue
                    values=[]
                    for p in row['regions']['target'].values():
                        box=np.array(p['box'])*s
                        region=tuple(np.r_[np.floor(box[:2]-2*s),np.ceil(box[2:]+2*s)].astype(int))
                        diff=np.abs(np.asarray(scaled[e].crop(region),float)-np.asarray(scaled['straight'].crop(region)))
                        values.append(diff.max())
                    scores[f"{w}/{a}/{row['channel']}/{int(row['state'])}"].append(max(values))
        yield out
    stats['peak_abs_rgb']={k:[len(v),*np.percentile(v,[5,50,95]).tolist()] for k,v in scores.items()}

def fences(stats):
    errors=[[],[]]
    for t in range(100):
        im=raw(Path('runs/fence01/fence'),t)
        with np.load(f'runs/visibility02/fence/{t:03}.npz') as f:ref=f['semantic']==5
        masks=[]
        for v in [1,2]:
            with np.load(f'runs/fence_pair0{v}/input/{t:03}.npz') as f:masks.append(f['semantic']==9)
        def bounds(m):return np.stack((m.argmax(0),719-m[::-1].argmax(0)))
        b=bounds(ref)
        valid=(ref.sum(0)>50)&(np.arange(1280)>=640)&masks[0].any(0)&masks[1].any(0)
        out=Image.new('RGB',(1280,780))
        for i,m in enumerate([None,*masks]):
            overlay=im.copy()
            if i:
                overlay[m]=[0,255,255]
                errors[i-1].append(abs(bounds(m)-b)[:,valid])
            out.paste(Image.fromarray(overlay[240:500]),(0,260*i))
            ImageDraw.Draw(out).text((5,260*i+5),str(t)+' '+['GT','v1','v2'][i],stroke_width=2,stroke_fill='black')
        yield out
    for i,v in enumerate(errors):
        a=np.hstack(v)
        stats['fence'+str(i+1)]=[a.shape[1],sum(x.shape[1]>0 for x in v),np.median(a,axis=1).tolist(),a.mean(1).tolist()]

def views(root):
    data=read(root/'occlusion.json')
    d=source('occlusion')
    for t in range(100):
        row=data[t*9+4]
        assert row['actor']==1 and row['channel']=='L'
        out=Image.new('RGB',(1280,660))
        out.paste(Image.fromarray(raw(d,t)[170:490]))
        for j,fish in enumerate(raw(d,t,'fish')):
            out.paste(Image.fromarray(fish).resize((320,320)),(320*j,340))
        draw=ImageDraw.Draw(out)
        for i,v in enumerate(['target','front','rear','left','right']):
            x,y,s=(0,-170,1) if not i else ((i-1)*320,340,.5)
            draw.text((x+5,5 if not i else 322),f"{t} lead L / {v} / "+row['views'][v],stroke_width=2,stroke_fill='black')
            for p in row['regions'][v].values():
                l,u,r,b=np.array(p['box'])*s
                draw.rectangle((x+l-4,y+u-4,x+r+4,y+b+4),outline='cyan')
        yield out

if __name__=='__main__':
    root,dst=map(Path,sys.argv[1:])
    dst.mkdir()
    stats={}
    video(dst,'views',views(root))
    video(dst,'fence',fences(stats))
    video(dst,'scale',scales(root,stats))
    (dst/'stats.json').write_text(json.dumps(stats,indent=2))
