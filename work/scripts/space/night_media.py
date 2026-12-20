"""Read-only provenance replay and review videos. Reference pixels stay in evaluation."""
from collections import Counter
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
from common import cv,np,N,BASE,ROOT,Video,save,digest,meta,file_at,verify,camera,frame
from night_data import PRIOR,TURN,source_class,target
from night_scene import OLD,HW,PIX,recolor
from roadview import setup_view,restore
from environment import grid_for
import os

FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
ROUTE = 'turn' if TURN else 'straight'
PAIR = ROOT/'runs'/('night_pair_'+ROUTE)
SINGLE = ROOT/'runs'/('night_single_'+ROUTE)
SIDE = ['前','后','左','右']


@lru_cache(maxsize=60)
def title(labels,width=832):
    band = Image.new('RGB',(width*len(labels),44),'#0e1c2d')
    p = ImageDraw.Draw(band)
    font = ImageFont.truetype(FONT,21,index=2)
    for j,label in enumerate(labels):
        p.text((width*j+15,22),label,font=font,anchor='lm',
               fill='#f7c784' if '评估' in label else ('#6be4cb' if j%2 else '#dee9f6'))
    return cv.cvtColor(np.asarray(band),cv.COLOR_RGB2BGR)


def row(t,a,b,l,r):
    top = title((l,r),a.shape[1]).copy()
    cv.putText(top,f'{t/10:04.1f} s',(top.shape[1]-100,29),cv.FONT_HERSHEY_DUPLEX,.63,(232,239,235),1,cv.LINE_AA)
    return np.vstack([top,np.hstack([a,b])])


def tile(xs,w):
    views = [cv.resize(x,(w,w),interpolation=cv.INTER_AREA) for x in xs]
    return np.vstack([np.hstack(views[:2]),np.hstack(views[2:])])


def depth_tile(d):
    lum = (255*np.clip(np.log(np.maximum(.5,d)/.5)/np.log(120),0,1)).astype('B')
    img = cv.applyColorMap(lum.reshape(-1,768),cv.COLORMAP_TURBO).reshape(4,768,768,3)
    img[(d<=.25)|(d>120)] = 0
    return tile(img,320)


def require(folder):
    folders = [folder/'study'/s for s in (*OLD,'roadview','road_checked')]
    for p in folders:
        verify(p)
    for t,h in enumerate(meta(folders[-2]/'frozen.json')['source_range']):
        assert digest(folder/f'distance/{t:03d}.npy')==h
    return {p.name:digest(p/'frozen.json') for p in folders}


def rebuild(root,t,rig,view,vec,raw,changes=None):
    # Independently read each ledger including the exceptional weighted samples.
    with np.load(file_at(root/'study/roadview',t)) as rec,np.load(file_at(root/'study/road_checked',t)) as check:
        key = rec['base8']
        f,ids,weights,depth = [rec[k+'8'][check['8']] for k in 'ipwz']
    d = np.load(root/f'distance/{t:03d}.npy',mmap_mode='r')
    ok = key>=0
    initial = key[ok]
    xyz = rig['mounts'][initial//PIX,:3,3]+vec.reshape(-1,3)[initial]*d.ravel()[initial,None]
    z = np.zeros(HW,'f')
    z[ok] = (xyz-view[:3,3])@view[:3,2]
    z.flat[f] = depth
    key.flat[f] = ids[np.arange(len(ids)),weights.argmax(1)]
    age = np.zeros(HW,'B')
    for name in OLD:
        with np.load(file_at(root/'study'/name,t)) as a:
            idx = a['flat']
            assert (key.flat[idx]<0).all()
            key.flat[idx],age.flat[idx],z.flat[idx] = a['owner'],a['age'],a['z']
    assert (age<=min(t,50)).all()
    old = recolor(t,key,age,raw,f,ids,weights)
    orig = (old,z.copy(),key.copy(),age.copy())
    if changes is None:
        return orig,None
    im = old.copy()
    lost,new = changes['removed'],changes['added']
    assert (key.flat[lost]>=0).all()
    key.flat[lost],age.flat[lost],z.flat[lost] = -1,0,0
    im.reshape(-1,3)[lost] = 0
    assert (key.flat[new]<0).all() and len(np.unique(new))==len(new)
    p,dt = changes['owner'],changes['age']
    assert (dt<=min(t,50)).all() and ((p>=0)&(p<4*PIX)).all()
    key.flat[new],age.flat[new],z.flat[new] = p,dt,changes['z']
    im.reshape(-1,3)[new] = raw[t-dt.astype(int),p]
    assert not im[key<0].any()
    return orig,(im,z,key,age)


def statistics(t,render,truth,labels,delta=None):
    rgb,gt,obj,cat,selfmask = truth
    im,z,key,age = render
    valid = key>=0
    zone = (gt>.25)&(gt<=120)&~selfmask
    traffic = zone&np.isin(cat,[14,15])
    actual = labels[t-age.astype(int),key]
    dz = z-gt
    inside = valid&zone
    match = inside&(cat==actual)&(abs(dz)<=np.maximum(.20,.02*gt))
    far = inside&(dz>.15+.01*gt)
    cnt = Counter(all=key.size,unknown=int((~valid).sum()),history=int(((age>0)&valid).sum()))
    for label,region in [('environment',zone),('traffic',traffic),('road',zone&(cat==1)),
                         ('green',zone&np.isin(cat,[9,23])),('structures',zone&np.isin(cat,[3,5,6,7,8,11]))]:
        for name,m in [('n',region),('unknown',region&~valid),('correct',region&match),('behind',region&far)]:
            cnt[label+'/'+name] = int(m.sum())
    cnt['vehicle_history_off'] = int(((age>0)&inside&np.isin(actual,[14,15])&~traffic).sum())
    cnt['directional'] = int((valid&(z==0)).sum())
    cnt['directional_near'] = int((valid&(z==0)&zone).sum())
    cnt['far_error'] = int(cv.absdiff(im,rgb)[valid&(z==0)].sum())
    cnt['traffic/road'] = int((traffic&far&(actual==1)).sum())
    cnt['traffic/history_road'] = int((traffic&far&(actual==1)&(age>0)).sum())
    cnt['rgb_sum'] = int(cv.absdiff(im,rgb)[match].sum())
    if delta is not None:
        for name in ('added','removed'):
            f = delta[name]
            cnt[name] = len(f)
            for label,mask in [('valid',zone),('match',match),('traffic',traffic),('traffic_far',traffic&far)]:
                cnt[name+'/'+label] = int(mask.flat[f].sum())
    if TURN and t in (47,48):
        y,x = np.indices(HW)
        c = im.astype('i')
        roi = (x>310)&(x<620)&(y>200)&(y<300)&(cat==1)
        cnt['turn_red_audit'] = int((roi&(c[:,:,2]>1.42*c[:,:,1])&(c[:,:,2]>60)).sum())
    if TURN and t==80:
        y,x = np.indices(HW)
        slope = (((x>=45)&(x<150)&(y>=185)&(y<250))|((x>=630)&(x<810)&(y>=185)&(y<222)))&(cat==23)
        cnt.update(black_slope=int((slope&~valid).sum()),matched_slope=int((slope&match).sum()),
                   sample_id=int(key[215,731]),sample_age=int(age[215,731]),sample_correct=int(match[215,731]))
    return cnt


def temporal(t,grid,eye,poses,intr,previous,truth):
    _,z,obj,cat,_ = previous
    _,z2,obj2,cat2,_ = truth
    a = np.flatnonzero((z<120)&(z>.25)&~np.isin(cat,[14,15]))
    pos = grid[a]*z.ravel()[a,None]+eye
    m = np.linalg.inv(poses[t])@poses[t-1]
    p = (pos@m[:3,:3].T+m[:3,3]-eye)@intr
    x,y = np.rint(p[:,:2]/np.maximum(.1,p[:,2:])).astype('i').T
    ok = (x>=0)&(x<832)&(y>=0)&(y<480)&(p[:,2]>.25)
    a,b = a[ok],y[ok]*832+x[ok]
    ok = (obj.flat[a]==obj2.flat[b])&(cat.flat[a]==cat2.flat[b])&(abs(z2.flat[b]-p[ok,2])<.2+.01*z.flat[a])
    return a[ok],b[ok]


class Review:
    def __init__(self,path):
        self.path = path
        self.movies = {}
        self.frames = []
        self.sums = {}
        self.last = {}

    def emit(self,t,name,image):
        if name not in self.movies:
            self.movies[name] = Video(self.path/(name+'.mp4'),*image.shape[1::-1])
        self.movies[name].write(image)

    def measure(self,t,name,r,truth,labels,links,delta=None):
        cnt = statistics(t,r,truth,labels,delta)
        valid = r[2]>=0
        err = cv.cvtColor(r[0],cv.COLOR_BGR2GRAY).astype('i')-cv.cvtColor(truth[0],cv.COLOR_BGR2GRAY)
        if t:
            prev,e = self.last[name]
            a,b = links
            joint = prev.flat[a]&valid.flat[b]
            cnt.update(common=len(a),flicker=int((prev.flat[a]!=valid.flat[b]).sum()),
                       both=int(joint.sum()),change=int(abs(err.flat[b[joint]]-e.flat[a[joint]]).sum()))
        self.last[name] = (valid,err)
        self.sums.setdefault(name,Counter()).update(cnt)
        self.frames[t][name] = cnt

    def finish(self,deps):
        vids = {k:v.finish() for k,v in self.movies.items()}
        save(self.path/'result.json',dict(sources=deps,totals=self.sums,frames=self.frames,videos=vids))
        for name,c in self.sums.items():
            print(name,'missing, match, traffic behind, road on car, slope, sample',
                  round(c['unknown']/c['all'],4),round(c['environment/correct']/c['environment/n'],4),
                  c['traffic/behind'],c['traffic/road'],c['black_slope'],c['sample_correct'])


def run():
    product = os.environ.get('NIGHT_PRODUCT')=='1'
    control = os.environ.get('NIGHT_PRODUCT')=='2'
    checked = os.environ.get('NIGHT_PRODUCT')=='3'
    algo = 'checked' if checked else ('control' if control else 'oracle')
    out = BASE/('review' if product else ('recheck' if control else 'evaluation'))
    if checked:
        out = BASE/'delivery'
    rig = camera()
    view = setup_view(rig,8)
    grid = grid_for(rig).reshape(-1,3)
    intr = view[:3,:3]@rig['mid_k'].T
    raw = np.stack([frame(t).reshape(-1,3) for t in range(N)])
    poses = np.load(PRIOR/'study/native5/pose.npy')
    report = Review(out)
    labels = np.zeros((N,4*PIX),'B')
    pending = [PAIR,SINGLE,BASE] if product else [PRIOR]
    deps = {}
    tables = {}
    for path in pending:
        deps[path.name] = require(path)
        with np.load(path/'study/env_cal/lut.npz') as a:
            tables[path.name] = a['vec']
    variants = [PAIR,BASE] if product else [BASE]
    for b in variants:
        path = b/('scene' if product else algo)
        verify(path)
        deps['change/'+b.name] = digest(path/'frozen.json')
    if product:
        verify(PAIR/'final')
        deps['final'] = digest(PAIR/'final/frozen.json')
        verify(PAIR/'clean')
        deps['clean'] = digest(PAIR/'clean/frozen.json')
    last = None
    for t in range(N):
        truth = target(t)
        labels[t] = source_class(t).ravel()
        report.frames.append({})
        links = temporal(t,grid,view[:3,3],poses,intr,last,truth) if t else None
        last = truth
        def read(path,change):
            return rebuild(path,t,rig,view,tables[path.name],raw,change)
        def score(name,r,delta=None):
            report.measure(t,name,r,truth,labels,links,delta)
        if not product:
            with np.load(file_at(BASE/algo,t)) as f:
                old,new = read(PRIOR,f)
                score('prior',old,f)
                score('volume',new,f)
                report.emit(t,'compare',row(t,old[0],new[0],'上一版  /  模拟器源距离','加入空间占据复核  /  同一源距离'))
                report.emit(t,'after',new[0])
                report.emit(t,'reference',row(t,new[0],truth[0],'空间占据复核  /  模拟器源距离','同机位 CARLA 原片   /   仅评估'))
                report.emit(t,'before',old[0])
            continue
        a,_ = read(SINGLE,None)
        with np.load(file_at(PAIR/'scene',t)) as f,np.load(file_at(BASE/'scene',t)) as g:
            j,first = read(PAIR,f)
            with np.load(file_at(PAIR/'final',t)) as retry:
                _,pre = read(PAIR,retry)
                score('pair_recheck',pre,retry)
            with np.load(file_at(PAIR/'clean',t)) as final:
                _,v = read(PAIR,final)
                score('pair_volume',first,f)
                score('pair_final',v,final)
                status = final['status']
            e,ev = read(BASE,g)
            score('single',a)
            score('pair',j,f)

            score('fusion',e,g)
            score('fusion_volume',ev,g)
            report.emit(t,'compare',row(t,a[0],v[0],'四路 RGB   /   单时刻估深 + 上一版 8 米投影',
                                                  '四路 RGB   /   双时刻估深 + 扩展视场 + 空间占据'))
            report.emit(t,'follow',v[0])
            report.emit(t,'history',row(t,pre[0],v[0],'历史补回  /  复核前','历史补回  /  运动与空域复核后'))
            report.emit(t,'direct',row(t,j[0],v[0],'双时刻估深 + 上一版投影','同一深度 + 占据与历史复核'))
            report.emit(t,'diagnosis',np.vstack([row(t,a[0],e[0],'单时刻估深  /  上一版','传统视差校正  /  上一版'),
                        row(t,j[0],v[0],'双时刻与扩展视场  /  上一版','双时刻与扩展视场  /  加入空间占据')]))
            report.emit(t,'reference',row(t,v[0],truth[0],'四路 RGB   /   8 米重建','同机位 CARLA 原片   /   仅评估'))
            ds = [np.load(k/f'distance/{t:03d}.npy') for k in [SINGLE,PAIR,PRIOR]]
            report.emit(t,'depth',np.vstack([row(t,tile(raw[t].reshape(4,768,768,3),320),depth_tile(ds[0]),
                                                 '原始输入   /   前 后 左 右','单时刻距离   /   蓝近红远'),
                                             row(t,depth_tile(ds[1]),depth_tile(ds[2]),'双时刻与扩展视场','源距离真值   /   仅评估')]))
            current = f['current']
            same = raw[t,current]
            same[current<0] = 0
            src = np.array([[176,226,81],[16,166,242],[224,135,53],[190,83,220]],'B')[v[2]//PIX]
            src[v[2]<0] = 0
            src[v[3]>0] //= 2

            heat = cv.cvtColor(cv.cvtColor(j[0],cv.COLOR_BGR2GRAY)//2,cv.COLOR_GRAY2BGR)
            heat[j[2]<0] = [28,18,10]
            heat[status==1] = [45,65,239]
            heat[status==2] = [45,35,26]
            heat[status==3] = [60,137,252]
            heat[status==4] = [150,238,59]
            heat[status==5] = [238,179,51]
            heat[status==6] = [160,210,240]
            heat[status==7] = [80,44,174]
            heat[status==8] = [119,200,86]
            report.emit(t,'audit',np.vstack([row(t,same,v[0],'仅当前点与面  /  遮挡复核前','8 米最终重建  /  当前与过去 5 秒'),
                row(t,src,heat,'前绿 后橙 左蓝 右紫   /   暗色为历史','绿当前  蓝历史  黄远景方向  红撤回  橙保留空缺')]))
    report.finish(deps)

if __name__=='__main__':
    run()
