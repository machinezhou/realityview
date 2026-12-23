"""Post-inference comparison. Inherit the sealed 4.5 denominators and verify original counts."""
import csv,sys,os
from numba import njit
from frozen import *
from night_media import row as panel,Video
here=Path(__file__).parent
approved=meta(pin(ROOT/'reports/phase4/follow8.json'))
prior=next(x for x in approved['routes'] if x['route']==ROUTE)
ref=ROOT/'reports/phase4/surfaces'
receipt=meta(pin(ref/'receipt.json'))
metrics=pin(here.parent/'surfaces/score.py',receipt['code']['score.py'])
body=metrics.read_text()
# Same definitions and instance registration as recheck45/score.py
exec(compile(body[body.index('source_names='):body.index('frozen_csv=')],str(metrics),'exec'))
with pin(ref/'frames.csv',receipt['files']['frames.csv']).open() as f:
    expected_rows={(int(r['t']),r['group']):r for r in csv.DictReader(f) if r['route']==ROUTE and r['arm']=='base'}
with pin(ref/'source.csv',receipt['files']['source.csv']).open() as f:
    expected_src={r['group']:r for r in csv.DictReader(f) if r['route']==ROUTE and r['arm']=='base'}
names=['original','updated']
receipts={}
for name in names:
    d=RUN/name
    s=pin(d/'source.json',prior['source'] if name=='original' else None)
    f=pin(d/'result.json',prior['result'] if name=='original' else None)
    assert meta(s)['policy']=='mixlocal' and meta(f)['source']==digest(s)
    assert meta(f)['lookahead']==meta(s)['lookahead']==0
    receipts[name]=meta(s)['frames'],meta(f)['frames']
    assert all(len(r)==N for r in receipts[name])
def unpack(name,t):
    d=RUN/name
    a,b=receipts[name]
    dist=np.load(pin(d/f'distance/{t:03d}.npy',a[t]['file']))
    with np.load(pin(file_at(d/'frames',t),b[t])) as r:
        return dist,r['color'],r['depth'].T.copy().view('f').reshape(480,832),r['owner'].T.copy().view('i').reshape(480,832),r['age']

def main():
    os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH']
    totals={k:np.zeros((len(source_names),len(source_cols))) for k in names}
    window=[];rows=[];temps=[];records=[];track={};previous=None
    movie=Video(OUT/'comparison.mp4',1664,524)
    review=Video(OUT/'reference.mp4',1664,1048)
    for t in range(N):
        lab,obj,edge,fixed=audit(t,'tag','obj','edge','common')
        cats[t],objs[t]=lab.ravel(),obj.ravel()
        moving=np.isin(obj,[v for v in REF['source_actors'][1:] if v is not None])&np.isin(lab,[14,15])
        gt=dist(PRIOR,t)
        data={k:unpack(k,t) for k in names}
        before,after=[data[n][0] for n in names]
        for name in names:
            part=source_stats(*[a.ravel() for a in (gt,data[name][0],before,lab,obj,edge,fixed,moving)],TURN)
            totals[name]+=part
            for group,v in zip(source_names,part):
                if group in ('all','common','moving','edge','far'):
                    records.append(dict(t=t,arm=name,group=group,**dict(zip(source_cols,v))))
        available=(gt>.25)&(gt<=120)&(before>0)&(after>0)
        old=abs(before[available]/gt[available]-1)
        new=abs(after[available]/gt[available]-1)
        window.append(dict(t=t,common=len(old),old_absrel_sum=old.sum(dtype='d'),new_absrel_sum=new.sum(dtype='d'),
            fixed20=((old>.2)&(new<=.2)).sum(),broken20=((old<=.2)&(new>.2)).sum(),
            fixed50=((old>.5)&(new<=.5)).sum(),broken50=((old<=.5)&(new>.5)).sum()))
        current=truth(t)
        gt_rgb,z0,who,tag,ego=current
        valid=(z0>.25)&(z0<=120)&~ego
        expected=lookup[tag,who]
        cls=idx[tag]
        sub=np.full_like(cls,-1)
        if TURN:
            sub[(who==49834)&(tag==23)]=13
            sub[(who==49836)&(tag==23)]=14
        roi=np.full_like(cls,-1)
        if t:i,j=temporal(t,grid,VIEW[:3,3],poses,VIEW[:3,:3]@K.T,previous,current)
        previous=current
        results={}
        for name in names:
            _,im,z,k,h=data[name]
            assert k.min()>=-1 and k.max()<4*PIX and h.max()<=min(50,t) and np.isfinite(z).all()
            dt=t-h.astype('i')
            src_tag=cats[dt,k]
            has=k>=0
            good=valid&has&(z>0)&(tag==src_tag)&(abs(z-z0)<=np.maximum(.20,.02*z0))
            same=good&(expected==objs[dt,k])
            error=cv.absdiff(im,gt_rgb).sum(-1,dtype=np.int32)
            strict=same&(error<=45)
            hist=valid&has&(h>0)
            leak=hist&np.isin(src_tag,[14,15])&~np.isin(tag,[14,15])
            results[name]=(has,good,strict,same,hist,leak,error)
            if t:
                ph,pg,pi=track[name]
                both=ph.flat[i]&has.flat[j]
                temps.append(dict(t=t,arm=name,pairs=len(i),flip=(pg.flat[i]!=good.flat[j]).sum(),
                    cover_flip=(ph.flat[i]!=has.flat[j]).sum(),covered=both.sum(),
                    color=cv.absdiff(pi.reshape(-1,3)[i[both]],im.reshape(-1,3)[j[both]]).sum()))
            track[name]=has,good,im
            base=results['original']
            delta=cv.absdiff(im,data['original'][1]).sum(-1,dtype=np.int32)
            counts=tally(*[a.ravel() for a in (cls,sub,roi,valid,*results[name],*base[:3],base[-1],*base[1:3],*base[1:3],delta)])
            for group,values in zip(group_names[:15],counts):
                q=dict(zip(fields,values))
                assert q['correct']+q['wrong']+q['holes']==q['n']
                if name=='original' and group=='environment':
                    assert all(q[m]==int(expected_rows[t,group][m]) for m in ('n','correct','strict','same','holes','history','leak'))
                rows.append(dict(t=t,arm=name,group=group,**{k:v for k,v in q.items() if k not in fields[12:20]}))
        top=panel(t,data['original'][1],data['updated'][1],'原版 Pi3X · mixlocal','微调 Pi3X · mixlocal')
        movie.write(top)
        diff=np.zeros_like(gt_rgb)
        a,b=results['original'][1],results['updated'][1]
        diff[a&~b]=(72,72,255);diff[b&~a]=(105,230,82)
        review.write(np.vstack([top,panel(t,gt_rgb,diff,'评估参考 · 模拟器真值','空间通过变化 · 绿色为改善　红色为退步')]))
    src=[]
    for name in names:
        for group,vals in zip(source_names,totals[name]):
            d=dict(zip(source_cols,vals))
            if name=='original':
                for k in ('n','covered','over20','over50'):assert int(expected_src[group][k])==d[k]
            src.append(dict(arm=name,group=group,**d))
    for f,table in [('frames',rows),('source',src),('transitions',window),('source_by_frame',records),('temporal',temps)]:
        csv_out(f+'.csv',table)
    finish(video=movie.finish(),diagnostic=review.finish(),frames=N,score=digest(Path(__file__)))
if __name__=='__main__':main()
