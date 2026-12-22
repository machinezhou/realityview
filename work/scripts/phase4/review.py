"""Render evaluation panels from the frozen films, numeric masks and source pixels."""
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
from inputs import *
from paired_common import Video

RESULT=AUDIT.parent/'measure1'
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
SITE='Town01   右转' if TURN else 'Town02   直行'
INK=(28,35,46)
WHITE=(245,245,242)
MINT=(98,224,201)
GOLD=(255,194,109)
source_colors=np.array([[25,30,40],[134,145,160],[44,79,86],[51,125,135],[199,162,78],[229,92,59],[245,16,88]],'B')
target_colors=np.array([[25,30,40],[89,100,115],[230,111,78],[46,190,161],[240,188,79],[122,96,168]],'B')


@lru_cache(None)
def font(n):
    return ImageFont.truetype(FONT,n,index=2)


def strip(w,h,blocks):
    im=Image.new('RGB',(w,h),INK)
    draw=ImageDraw.Draw(im)
    for x,s,c,n in blocks:
        draw.text((x,h//2),s,c,font(n),anchor='lm')
    return np.asarray(im)[:,:,::-1].copy()


def scale(bgr,w,h):
    return cv.resize(bgr,(w,h),interpolation=cv.INTER_AREA)


def errors(t):
    g,p=distance(PRIOR,t),distance(PAIR,t)
    valid=(g>.25)&(g<=120)
    rel=abs(p-g)/np.maximum(g,.25)
    mask=np.where(valid,np.where(p>0,2+(rel>.05).astype('B')+(rel>.10)+(rel>.20)+(rel>.50),1),0)
    return source_colors[mask][...,::-1].copy()


def panels(t):
    gt,z,oid,tag,ego=target(t)
    zone=(z>.25)&(z<=120)&~ego
    with np.load(file_at(RESULT,t)) as f:
        a,b=f['a'],f['b']
    change=np.select([~zone,(a==3)&(b==3),(a!=3)&(b==3),(a==3)&(b!=3),(a==0)&(b==0)],[0,3,2,4,5],1)
    ab=[cv.imread(str(d/f'input/frames_pc/{t:04d}.png')) for d in AB]
    return *ab,gt,target_colors[change][...,::-1].copy()


def movie():
    video=Video(OUT/'comparison.mp4',1664,1120)
    top=strip(1664,42,[(14,'A    视觉估深  ·  无生成',MINT,21),(846,'B    仅替换为模拟器源距离',GOLD,21)])
    lower=strip(1664,42,[(14,'同机位参考   /   仅评估',WHITE,21),(845,'两组一致',tuple(map(int,target_colors[3])),20),
        (985,'仅 B 一致',(255,147,105),20),(1125,'仅 A 一致',GOLD,20),(1265,'均缺失',(191,161,248),20),
        (1400,'其余未通过',(172,187,208),20)])
    for t in range(N):
        a,b,gt,col=panels(t)
        band=strip(1664,76,[(14,SITE,MINT,25),(285,'8 米 Follow    /    类别与光轴深度',WHITE,23),
                              (1160,f'第 {t:03d} 帧      {t/10:.1f} s      10 Hz',WHITE,24)])
        video.write(np.vstack([band,top,np.hstack([a,b]),lower,np.hstack([gt,col])]))
    return video.finish()


def atlas():
    grid=np.load(RESULT/'maps.npy')
    canvas=[strip(1536,72,[(18,SITE+'    /    原生鱼眼   ·   101 帧',WHITE,26),
        (825,'按同一镜头坐标累计，非同一空间物体',MINT,21)])]
    for k,label in enumerate(['有效真值中缺少预测','已有预测中相对误差 > 20%','已有预测中相对误差 > 50%']):
        canvas.append(strip(1536,52,[(x*384+18,s+(('    '+label) if x==0 else ''),GOLD if not x else WHITE,19)
                     for x,s in enumerate(['前','后','左','右'])]))
        cells=[]
        for lens in grid:
            d=scale(lens,384,384)
            den=d[...,int(k!=0)]
            num=(d[...,0]-d[...,1]) if not k else d[...,k+1]
            values=np.clip(255*num/np.maximum(.01,den),0,255).astype('B')
            rgb=cv.applyColorMap(values,cv.COLORMAP_INFERNO)
            rgb[den==0]=INK[::-1]
            cells.append(rgb)
        canvas.append(np.hstack(cells))
    scale_bar=cv.applyColorMap(np.linspace(0,255,1536,dtype='B')[None,:],cv.COLORMAP_INFERNO)
    canvas.extend([np.repeat(scale_bar,18,axis=0),strip(1536,48,[(15,'0%',WHITE,18),(364,'25%',WHITE,18),
        (744,'50%',WHITE,18),(1120,'75%',WHITE,18),(1460,'100%',WHITE,18)])])
    assert cv.imwrite(str(OUT/'atlas.png'),np.vstack(canvas))


def boxcut(im,x,y,w,h):
    x0,y0=max(0,min(x-w//2,im.shape[1]-w)),max(0,min(y-h//2,im.shape[0]-h))
    crop=im[y0:y0+h,x0:x0+w].copy()
    cv.circle(crop,(x-x0,y-y0),6,(8,8,8),3,cv.LINE_AA)
    cv.circle(crop,(x-x0,y-y0),6,(255,255,255),1,cv.LINE_AA)
    return cv.resize(crop,(360,240),interpolation=cv.INTER_NEAREST)


def extract():
    # Fixed, descriptive ROIs from the reference footage. Select the central nearest eligible pixel.
    events=([(48,'银车',14,240,300,318,364),(48,'路灯杆',6,377,195,392,220),
             (48,'栏杆',5,638,272,810,306),(48,'标线',24,458,214,485,235),
             (80,'草岸',23,704,196,767,220),(80,'远路',1,394,142,415,164),
             (80,'建筑',3,456,108,503,138),(80,'桥边水面',23,726,285,780,310)]
            if TURN else [(41,'树干区域',9,320,147,334,174),(41,'路灯杆',6,301,184,311,221),
             (41,'限速牌',8,467,224,487,245),(41,'远路',1,381,157,404,180),
             (41,'货车',15,200,277,322,366),(41,'护栏',28,118,350,189,409),
             (41,'标线',24,320,341,344,392),(41,'人行道',2,490,301,536,362)])
    samples=[]
    rois=[]
    grid=grid_for(RIG_DATA)
    y,x=np.indices((480,832))
    for t,title,category,x0,y0,x1,y1 in events:
        for f in (t-1,t,t+1):
            rgb,z,oid,tag,_=target(f)
            with np.load(file_at(RESULT,f)) as d:
                a,b=d['a'],d['b']
            mask=(x>=x0)&(x<=x1)&(y>=y0)&(y<=y1)&(tag==category)
            height=z[mask]*grid[mask][:,2]+6
            if mask.any():
                rois.append(dict(t=f,title=title,xyxy=[x0,y0,x1,y1],tag=category,n=int(mask.sum()),
                    A_ok=int((a[mask]==3).sum()),B_ok=int((b[mask]==3).sum()),blank=int(((a[mask]==0)&(b[mask]==0)).sum()),
                    ids=[int(i) for i in np.unique(oid[mask])],median_height=float(np.median(height)),
                    min_z=float(z[mask].min()),max_z=float(z[mask].max())))
            if t!=f:
                continue
            im=panels(t)
            with np.load(file_at(RESULT,f)) as d:
                shifts=d['shift']
            for typ,take in [('gain',(a!=3)&(b==3)),('both',(a==3)&(b==3)),('loss',(a==3)&(b!=3))]:
                m=mask&take
                if not m.any():
                    continue
                dist=np.where(m,(x-(x0+x1)/2)**2+(y-(y0+y1)/2)**2,np.inf)
                v,u=map(int,np.unravel_index(dist.argmin(),dist.shape))
                with np.load(file_at(PAIR/'lateral',t)) as layer:
                    mark=int(layer['status'][v,u])
                record=dict(title=title,kind=typ,t=t,u=u,v=v,tag=category,instance=int(oid[v,u]),z=float(z[v,u]),
                    A=int(a[v,u]),B=int(b[v,u]),A_status=mark,offset_px=float(shifts[v,u]) if b[v,u]==3 else None)
                for name,root in zip('AB',AB):
                    with np.load(file_at(root/'provenance',t)) as src:
                        key=int(src['owner'][v,u])
                        if key<0:
                            record[name+'_owner']=None
                            continue
                        st=t-int(src['age'][v,u])
                        lens,idx=divmod(key,PIX)
                        sy,sx=divmod(idx,768)
                        q=lens,sy,sx
                        r=float(distance(PRIOR,st)[q])
                        p=float(distance(PAIR,st)[q])
                        with np.load(file_at(AUDIT,st)) as s:
                            item=dict(t=st,lens=RIG[lens],x=sx,y=sy,truth_m=r,visual_m=p or None,
                                 score_J=float(s['score'][q]),source=int(s['src'][q]),ground=bool(s['ground'][q]),
                                 tag=int(s['tag'][q]),instance=int(s['obj'][q]),z=float(src['z'][v,u]))
                        record[name+'_owner']=item
                        if name==('A' if typ=='loss' else 'B'):
                            crops=[boxcut(common.frame(st)[lens],sx,sy,180,120),
                                   boxcut(errors(st)[lens],sx,sy,180,120)]
                            caption=f'{title}   {typ}    目标 {t/10:.1f} s  ({u}, {v})     来源 {name}   {RIG[lens]}  {st/10:.1f} s  ({sx}, {sy})      估计 '
                            caption+=(f'{p:.2f} m' if p else '缺失')+f'     参考 {r:.2f} m'
                record['sheet']=f'case_{len(samples):02d}.png'
                head=strip(1800,48,[(15,caption,WHITE,21)])
                labels=strip(1800,40,[(i*360+16,text,MINT,18) for i,text in enumerate(['来源原色','来源误差','A    纯视觉','B    模拟器源距离','同机位参考'])])
                sheet=np.vstack([head,labels,np.hstack(crops+[boxcut(q,u,v,180,120) for q in im[:3]])])
                assert cv.imwrite(str(OUT/record['sheet']),sheet)
                samples.append(record)
    save(OUT/'cases.json',dict(cases=samples,windows=rois))
    return samples


def sequence():
    v=Video(OUT/'sources.mp4',1536,888)
    caption=strip(1536,48,[(i*384+16,t,WHITE,21) for i,t in enumerate(['前','后','左','右'])])
    for t in range(N):
        imgs=common.frame(t)
        err=errors(t)
        legend=strip(1536,72,[(15,f'{SITE}      第 {t:03d} 帧       {t/10:.1f} s',WHITE,22),
             (525,'下排为相对误差',WHITE,18)]+[(735+i*129,s,tuple(map(int,source_colors[i+1])),19)
                   for i,s in enumerate(['缺失','≤5%','5–10%','10–20%','20–50%','>50%'])])
        def row(frames):
            return np.hstack([scale(x,384,384) for x in frames])
        v.write(np.vstack([legend,caption,row(imgs),row(err)]))
    return v.finish()


if __name__=='__main__':
    results=meta(RESULT/'results.json')
    for f,h in results['files'].items():
        assert digest(RESULT/f)==h
    assert all(digest(file_at(RESULT,t))==row['sha256'] for t,row in enumerate(results['frames']))
    atlas()
    cases=extract()
    movies=dict(comparison=movie(),sources=sequence())
    save(OUT/'media.json',dict(inputs=digest(RESULT/'results.json'),movies=movies,code=script_hashes(),
         assets={p.name:digest(p) for p in sorted(OUT.iterdir()) if p.is_file()}))
    print('PASS',ROUTE,len(cases),movies)
