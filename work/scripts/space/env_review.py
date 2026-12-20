"""Review the frozen 8 m intervention. No Follow truth exists or is read at 8 m."""
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import math
from numba import njit
from PIL import Image,ImageFont,ImageDraw
from common import (BASE,N,cv,np,Video,camera,verify,file_at,digest,frame,meta,save)
from paired_video import FONT
from paired_common import FC,OUT,verify_video
from roadview import restore
from environment import CAND,grid_for,setup_view,previous,check_sources
from env_fusion import FUSED
from env_recheck import FINAL
from env_texture import SAFE
from env_columns import COLS

OUTPUT = BASE/'review/environment_8m'
BASELINE = BASE/'review/road_checked'
KEYS = ('flat','owner','age','z','kind')
GROUPS = {0:'other',1:'road',2:'sidewalk',3:'building',4:'wall',6:'pole',8:'sign',
          9:'vegetation',11:'sky_label',14:'car',15:'truck',20:'static',21:'dynamic',24:'marking',28:'rail'}


@njit(cache=True)
def holdout(f,z,grid,origin,mounts,d,labels,source_label,focal):
    # At t+1 use the independently measured four-camera distances as a
    # consistency check. Never send results back to the projection path.
    out = np.zeros(len(z),np.uint8)
    n = d.shape[1]
    for i in range(len(z)):
        if z[i]<=0 or source_label[i] in (14,15,21):
            continue
        ray = grid[f[i]]
        seen = matched = contradicted = False
        for j in range(4):
            m = mounts[j]
            dx = origin[0]+z[i]*ray[0]-m[0,3]
            dy = origin[1]+z[i]*ray[1]-m[1,3]
            dz = origin[2]+z[i]*ray[2]-m[2,3]
            a = dx*m[0,0]+dy*m[1,0]+dz*m[2,0]
            b = dx*m[0,1]+dy*m[1,1]+dz*m[2,1]
            c = dx*m[0,2]+dy*m[1,2]+dz*m[2,2]
            h = math.sqrt(a*a+b*b)
            rho = math.atan2(h,c)*focal
            if rho>=n/2-1:
                continue
            u = (n-1)/2+rho*a/max(h,1.e-9)
            v = (n-1)/2+rho*b/max(h,1.e-9)
            r = math.sqrt(h*h+c*c)
            if not .25<r<120:
                continue
            seen = True
            free = True
            for k in range(4):
                x,y = math.floor(u)+k%2,math.floor(v)+k//2
                s = d[j,y,x]
                if abs(s-r)<=max(.20,.02*r) and labels[j,y,x]==source_label[i]:
                    matched = True
                if s<r+max(.35,.04*r):
                    free = False
            contradicted |= free
        out[i] = 4 if matched and contradicted else 1 if matched else 2 if contradicted else 3 if seen else 5
    return out


@lru_cache(maxsize=52)
def tags(t):
    with np.load(file_at(OUT/'source_truth',t)) as f:
        return f['category']


@lru_cache(maxsize=52)
def rgb(t):
    return frame(t).reshape(-1,3)


def lookup(t,owner,age):
    colors = np.empty((len(age),3),'uint8')
    labels = np.empty(len(age),'uint8')
    assert np.all((age<=t)&(age<=50)) and np.all((owner>=0)&(owner<4*768**2))
    for dt in np.unique(age):
        sel = age==dt
        src = t-int(dt)
        colors[sel] = rgb(src)[owner[sel]]
        labels[sel] = tags(src).ravel()[owner[sel]]
    return colors,labels


def overlay():
    im = Image.new('RGB',(1664,582),'#101922')
    d = ImageDraw.Draw(im)
    def txt(x,y,s,c='#dce6ef',size=22):
        d.text((x,y),s,fill=c,font=ImageFont.truetype(FONT,size,index=2),anchor='lm')
    txt(18,25,'改进前    /    已修复主要路面横线','#ffce85',23)
    txt(850,25,'改进后    /    全环境观测重投影','#65edd3',23)
    txt(674,25,'后移 8 米',size=19)
    txt(1506,25,'后移 8 米',size=19)
    txt(18,555,'同一时刻、同一机位    ·    高度 6 米    ·    俯角 21°    ·    水平视场 110°',size=19)
    txt(854,555,'原始取色    ·    最多回看 5 秒    ·    自车与未知区域留黑',size=19)
    return cv.cvtColor(np.array(im),cv.COLOR_RGB2BGR)


def record(test,region):
    vals = np.bincount(test[region],minlength=6)
    return dict(zip(('excluded','consistent','free','other','conflicting','outside'),map(int,vals)))


def run():
    rig = camera()
    poses = check_sources()
    for p in (CAND,FUSED,FINAL,SAFE,COLS):
        verify(p)
    assert meta(COLS/'frozen.json')['prior']==digest(SAFE/'frozen.json')
    assert meta(SAFE/'frozen.json')['prior']==digest(FINAL/'frozen.json')
    before_hash = verify_video(BASELINE/'follow_8m.mp4')
    assert before_hash==meta(BASELINE/'audit.json')['films']['8']
    labels = meta(OUT/'labels.json')['frame_hashes']
    assert all(digest(file_at(OUT/'source_truth',t))==labels[t][0] for t in range(N))
    origin = setup_view(rig,8)[:3,3]
    rays = grid_for(rig).reshape(-1,3)
    OUTPUT.mkdir()
    panel = Video(OUTPUT/'compare.mp4',1664,582)
    movies = {k:Video(OUTPUT/(k+'.mp4'),832,480) for k in ('before','after','sources')}
    stats = Counter()
    breakdown = defaultdict(Counter)
    checks = defaultdict(Counter)
    template = overlay()
    rows = []
    for t in range(N):
        ok,base,previous_idx,src,w,_ = previous(t,8)
        before = rgb(t)[base]
        before[base<0] = 0
        before.reshape(-1,3)[previous_idx] = restore(frame(t),src,w)
        assert not before[~ok].any()
        with np.load(file_at(SAFE,t)) as a,np.load(file_at(COLS,t)) as b:
            f,ids,age,z,kind = [np.concatenate([a[k],b[k]]) for k in KEYS]
            extra = np.arange(len(f))>=len(a['flat'])
            flags,kept = a['flags'],a['kept']
        assert len(np.unique(f))==len(f) and not np.any(ok.flat[f])
        colors,tag = lookup(t,ids,age)
        after = before.copy()
        after.reshape(-1,3)[f] = colors
        np.testing.assert_array_equal(before[ok],after[ok])
        after_ok = ok.copy()
        after_ok.flat[f] = True
        assert not after[~after_ok].any()
        # The added samples have a single auditable source, including interpolated geometry.
        np.testing.assert_array_equal(after.reshape(-1,3)[f],colors)
        with np.load(file_at(FUSED,t)) as v,np.load(file_at(FINAL,t)) as p:
            reason = v['decision'][:,1]
            why = p['why']
            past = p['age']>0
            _,unfiltered = lookup(t,p['owner'][past],p['age'][past])
            old_vehicle = int(np.isin(unfiltered,[14,15]).sum())
        small = cv.connectedComponentsWithStats((~ok).astype('uint8'),connectivity=8)
        small = (~ok)&(small[2][:,cv.CC_STAT_AREA][small[1]]<=64)
        sky = kind==6
        old = age>0
        vehicle = (tag==14)|(tag==15)
        row = dict(holes=int((~ok).sum()),added=len(f),unknown=int((~after_ok).sum()),
                   small=int(small.sum()),small_added=int(small.flat[f].sum()),
                   exact=int((kind==1).sum()),local=int(((kind>=2)&(kind<=4)).sum()),
                   repeated=int((kind==5).sum()),directional=int(sky.sum()),
                   past=int(old.sum()),past_surface=int((old&~sky).sum()),columns=int(extra.sum()),
                   old_vehicle=old_vehicle,past_vehicle=int((vehicle&old).sum()),
                   direct_vehicle=int((vehicle&~old).sum()),other_source=int(((flags>0)&kept).sum()),
                   discarded=int((~kept).sum()),no_proposal=int((reason==0).sum()),
                   uncertain_motion=int((reason==-5).sum()),veto=int((reason==-4).sum()),
                   ego=int((reason==-1).sum()),changed=int((why==-6).sum()),
                   weak=int(((why==0)&((reason==-2)|(reason==-3))).sum()),
                   sightline=int((why==-7).sum())-int(extra.sum()))
        assert row['unknown']==sum(row[k] for k in ('no_proposal','uncertain_motion','veto','ego','changed','weak','sightline','discarded'))
        assert row['holes']==row['added']+row['unknown']
        stats.update(row)
        rows.append(dict(t=t,**row))
        test = np.zeros(len(f),'uint8')
        if t<N-1:
            m = np.linalg.inv(poses[t])@poses[t+1]@rig['mounts']
            test = holdout(f,z,rays,origin,m,np.load(BASE/f'distance/{t+1:03d}.npy'),tags(t+1),tag,FC)
        for label,region in {'finite':~sky,'past':old&~sky,'same_time':~old&~sky,'columns':extra}.items():
            checks[label].update(record(test,region))
        for c in np.unique(tag[~sky]):
            region = (tag==c)&~sky
            key = GROUPS.get(int(c),str(c))
            breakdown[key].update(n=int(region.sum()),past=int((region&old).sum()),**record(test,region))
        palette = np.zeros_like(after)
        palette[ok] = before[ok]//3
        legend = np.full_like(colors,(89,228,68))
        legend[old] = (24,163,250)
        legend[sky] = (252,159,59)
        palette.reshape(-1,3)[f] = legend
        for k,pic in zip(movies,(before,after,palette)):
            movies[k].write(pic)
        picture = template.copy()
        picture[50:530,:832] = before
        picture[50:530,832:] = after
        cv.putText(picture,f'{t/10:04.1f} s',(1540,562),cv.FONT_HERSHEY_DUPLEX,.73,(210,205,190),1,cv.LINE_AA)
        panel.write(picture)
    films = {k:v.finish() for k,v in movies.items()}
    films['compare'] = panel.finish()
    assert films['before']==before_hash
    save(OUTPUT/'audit.json',dict(stats=stats,groups=breakdown,holdout=checks,frames=rows,films=films,
         baseline=before_hash,evaluator=digest(Path(__file__)),sources=digest(OUT/'labels.json'),
         frozen={p.name:digest(p/'frozen.json') for p in (SAFE,COLS,FINAL,FUSED,CAND)}))
    print('Verified',films['compare'],stats)


if __name__=='__main__':
    run()
