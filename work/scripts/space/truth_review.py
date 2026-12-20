"""Build a local evaluation-only explanation of the frozen 8 m holes."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
from common import BASE,N,np,cv,frame,digest,meta,save,file_at,Video
from paired_common import verify_video
from paired_video import FONT
from env_shift_review import earlier
from env_shift_project import ADD
from env_review import lookup
from truth_match import TARGET,REVIEW,OLD_DIR,CAUSES,trace

BG = '#101b26'
WHITE,GREEN,RED,GOLD = '#edf4fa','#34eca0','#ff5970','#fbc24d'
COLORS = np.array([[160,236,52],[112,89,255],[77,194,251]],'B')


@lru_cache(None)
def font(size):
    return ImageFont.truetype(FONT,size,index=2)


def line(canvas,x,y,text,color=WHITE,size=22):
    ImageDraw.Draw(canvas).text((x,y),text,font=font(size),fill=color,anchor='lm')


def bgr(im):
    return cv.cvtColor(np.asarray(im),cv.COLOR_RGB2BGR)


def current(t):
    im,valid = earlier(t)
    with np.load(file_at(ADD,t)) as a:
        f = a['flat']
        assert not valid.flat[f].any()
        im.reshape(-1,3)[f] = lookup(t,a['owner'],a['age'])[0]
        valid.flat[f] = True
    return im,valid


def read_evidence():
    p = dict(np.load(REVIEW/'points.npz'))
    assert digest(REVIEW/'points.npz')==meta(REVIEW/'registration.json')['points']
    for file,record in [('matches','matches'),('visibility','verification'),('veto','veto')]:
        path = REVIEW/(file+'.npz')
        assert digest(path)==meta(REVIEW/(record+'.json'))['file']
        p.update(np.load(path))
    assert digest(REVIEW/'gaps.npz')==meta(REVIEW/'gaps.json')['file']
    g = np.load(REVIEW/'gaps.npz')
    gap = np.zeros(len(p['f']),bool)
    gap[g['i']] = g['count']>=1
    p['gap'] = gap
    return p


def stats(p):
    current,selected,other,older,future,original = p['direct'].T
    match = current|selected|other
    blind = p['blind']
    unknown = ~(match|blind)
    assert not (original&~match).any() and not (p['gap']&~unknown).any()
    assert np.all(p['hits'][p['direct'][:,:5]]>=0)
    flags = p['flags'][:,0]|p['flags'][:,1]
    near = p['loose'][:,:3].any(1)
    strict = p['strict'][:,:3].any(1)
    color = (p['dif'][:,:3]<=20).any(1)
    repeat = p['times'][:,:3].sum(1)>=2
    def count(mask):
        return int(mask.sum())
    def table(mask):
        return dict(total=count(mask),by_reason=dict(zip(CAUSES,np.bincount(p['cause'][mask],minlength=8).tolist())),
                    by_category=Counter(map(str,p['cat'][mask].tolist())),
                    by_group=np.bincount(p['group'][mask],minlength=5).tolist())
    sets = dict(all=np.ones(len(match),bool),direct=match,current=current,selected_history_only=~current&selected,
                skipped_times_only=~current&~selected&other,original=original,sight=p['clear'],blind=blind,
                unknown=unknown,between=p['gap'],unknown_depth_near=unknown&near,
                unknown_no_depth_near=unknown&~near,unknown_same_neighbour=unknown&((flags&64)!=0),
                unscored=(flags==128),repeat=repeat,strict=strict,color=color,all_checks=color&strict&repeat,
                older_only_in_past=~match&older,later_only=~match&~older&future,never=~match&~older&~future)
    classes = np.where(match,0,np.where(blind,1,2))
    _,idx = np.unique(p['t'].astype('i')*832*480+p['block'],return_inverse=True)
    bits = np.zeros(idx.max()+1,'B')
    np.bitwise_or.at(bits,idx,1<<classes)
    counts = {k:table(a) for k,a in sets.items()}
    counts['components'] = dict(total=len(bits),contain_hit=count((bits&1)>0),only_hits=count(bits==1),
                                only_blind=count(bits==2),only_unknown=count(bits==4))
    counts['blocking'] = np.bincount(flags[blind]).tolist()
    counts['rejected_matched_rgb_mae20'] = count(p['clear']&(p['dif'][:,5]<=20))
    return classes,counts


def movie_frame(t,pic,gt,f,status):
    panel = Image.new('RGB',(1664,1092),BG)
    line(panel,18,26,'8 米重建    /    原样保留所有黑块')
    line(panel,850,26,'8 米模拟器原图    /    仅作核对')
    line(panel,1480,26,f'{t/10:04.1f} 秒',size=21)
    line(panel,18,561,'白框放大 2 倍    /    只标记不超过 64 像素的小黑块',size=21)
    line(panel,850,561,'● 有对应原像素',GREEN)
    line(panel,1120,561,'● 被挡或画外',RED)
    line(panel,1372,561,'● 暂无法判断',GOLD)
    canvas = bgr(panel)
    raw = pic.copy()
    mark = (pic*.48).astype('B')
    mark.reshape(-1,3)[f] = COLORS[status]
    x,y = 275,4
    for i,(top,bot) in enumerate([(raw,pic),(gt.copy(),mark)]):
        cv.rectangle(top,(x-1,y-1),(x+416,y+250),(238,238,238),1)
        start = 832*i
        canvas[52:532,start:start+832] = top
        canvas[590:1090,start:start+832] = cv.resize(bot[y:y+250,x:x+416],(832,500),interpolation=cv.INTER_NEAREST)
    return canvas


def crop(im,x,y):
    part = im[y-44:y+45,x-64:x+65]
    assert part.shape[:2]==(89,129)
    result = cv.resize(part,None,fx=4,fy=4,interpolation=cv.INTER_NEAREST)
    for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
        a,b = (258+dx*9,178+dy*9),(258+dx*26,178+dy*26)
        cv.line(result,a,b,(0,0,0),5,cv.LINE_AA)
        cv.line(result,a,b,(30,233,255),2,cv.LINE_AA)
    cv.rectangle(result,(255,175),(260,180),(30,233,255),1)
    return result


def example(p,t,x,y,pic,gt):
    i, = np.flatnonzero((p['t']==t)&(p['f']==y*832+x))
    assert p['clear'][i] and not pic[y,x].any()
    j,w = divmod(int(p['owner'][i]),768**2)
    v,u = divmod(w,768)
    s = int(t-p['age'][i])
    raw = frame(s)[j]
    np.testing.assert_array_equal(raw[v,u],p['rgb'][i,5])
    record = dict(t=t,x=x,y=y,s=s,camera=j,u=u,v=v,depth=float(p['z'][i]),
                  stop=float(p['result'][i,2]),prior=int(p['result'][i,1]),error=float(p['depth'][i,5]),
                  pixel=float(p['pixel'][i,5]),raw_rgb=raw[v,u,::-1].tolist(),gt_rgb=gt[y,x,::-1].tolist())
    panel = Image.new('RGB',(1620,550),BG)
    line(panel,22,34,f'{t/10:.1f} 秒    /    黄框中心是同一处位置',size=26)
    lens = ('前','后','左','右')[j]
    line(panel,22,88,'重建结果    ·    这里留黑了')
    line(panel,558,88,'模拟器 8 米原图    ·    这里可见')
    line(panel,1094,88,f'{s/10:.1f} 秒{lens}鱼眼原片    ·    程序已选中',GREEN)
    line(panel,22,511,f'投回原位置偏差 {record["pixel"]:.2f} 像素，深度相差 {record["error"]*100:.1f} 厘米。最后被遮挡检查拦下。',size=23)
    out = bgr(panel)
    for start,patch in [(22,crop(pic,x,y)),(558,crop(gt,x,y)),(1094,crop(raw,u,v))]:
        out[119:475,start:start+516] = patch
    return record,out


def run():
    p = read_evidence()
    status,counts = stats(p)
    assert verify_video(OLD_DIR/'after.mp4')==meta(REVIEW/'registration.json')['result']
    frames = trace()
    video = Video(REVIEW/'compare.mp4',1664,1092)
    examples,montage,rows = [],[],[]
    for t in range(N):
        assert digest(file_at(TARGET,t))==frames[t]['sha256']
        with np.load(file_at(TARGET,t)) as gt:
            ref = gt['rgb']
        pic,valid = current(t)
        ix = p['t']==t
        f = p['f'][ix]
        assert not valid.flat[f].any() and not pic.reshape(-1,3)[f].any()
        video.write(movie_frame(t,pic,ref,f,status[ix]))
        rows.append(np.bincount(status[ix],minlength=3).tolist())
        for when,x,y in [(40,340,73),(48,476,240)]:
            if t==when:
                rec,patch = example(p,t,x,y,pic,ref)
                examples.append(rec)
                montage.append(patch)
    sha = video.finish()
    assert cv.imwrite(str(REVIEW/'examples.png'),np.vstack(montage))
    save(REVIEW/'audit.json',dict(code=digest(Path(__file__)),counts=counts,examples=examples,frames=rows,
         video=sha,board=digest(REVIEW/'examples.png'),dependencies={s:digest(REVIEW/(s+'.json'))
              for s in ('registration','matches','verification','gaps','veto')}))
    print('components',counts['components'],'rejected with similar RGB',counts['rejected_matched_rgb_mae20'])
    print('examples',examples)


if __name__=='__main__':
    run()
