"""Evaluate frozen roadview geometry; closer viewpoints are for inspection only."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from PIL import Image, ImageDraw, ImageFont

from common import (np, cv, N, Video, camera, verify, frame, digest, file_at, BASE, ROOT, meta, save)
from roadview import DEST, VIEWS, restore
from road_sight import SIGHT, ROOF, VIEWSHED
from road_rays import CHECKED
from paired_video import FONT
from paired_common import OUT
from paired_environment import read_gt, luminance, correspond
from paired_assess import masks

AUDIT = ROOT/'runs/line01/audit'


def evaluate(mode):
    mask = {'checked':CHECKED,'valid':VIEWSHED,'roof':ROOF,'sight':SIGHT,'raw':None}[mode]
    return mask,BASE/'review'/(mask.name if mask else 'roadview')


def template():
    canvas = Image.new('RGB',(1664,1056),'#101c29')
    draw = ImageDraw.Draw(canvas)
    f = ImageFont.truetype(FONT,22,index=2)
    for x,y,txt,color in [(16,6,'10 米   /   原投影','#fcd38f'), (848,6,'10 米   /   路面重投影','#68e8cb'),
                          (16,534,'8 米   /   路面重投影','#68e8cb'),(848,534,'6 米   /   路面重投影','#68e8cb')]:
        draw.text((x,y),txt,font=f,fill=color)
    g = ImageFont.truetype(FONT,18,index=2)
    draw.text((504,10),'高度 6 米    俯角 21°    水平 110°',font=g,fill='#b9c7d0')
    draw.text((1448,538),'自车留空    无生成',font=g,fill='#b9c7d0')
    return cv.cvtColor(np.asarray(canvas),cv.COLOR_RGB2BGR)


def render_view(data,back,rgb,base):
    if back!=10:
        base = data[f'base{back}']
    flat,ids,w = [data[f'{key}{back}'] for key in 'ipw']
    assert (base.flat[flat]<0).all() and len(np.unique(flat))==len(flat)
    assert (ids[:,0]>=0).all() and np.all((w==0)|(ids>=0))
    np.testing.assert_allclose(w.sum(axis=1),1,atol=2.e-6)
    img = rgb.reshape(-1,3)[base]
    img[base<0] = 0
    added = restore(rgb,ids,w)
    direct = ids[:,1]<0
    np.testing.assert_array_equal(added[direct],rgb.reshape(-1,3)[ids[direct,0]])
    img.reshape(-1,3)[flat] = added
    return img


def run(mode):
    mask,outdir = evaluate(mode)
    rig = camera()
    manifest = verify(DEST)
    if mask:
        assert verify(mask)['projection']==digest(DEST/'frozen.json')
    assert manifest['code']['roadview.py']==digest(Path(__file__).with_name('roadview.py'))
    assert manifest['original']==digest(BASE/'study/native5/frozen.json')
    previous = verify(BASE/'study/native5')
    verify(BASE/'study/native')
    assert previous['projection']==digest(BASE/'study/native/frozen.json')
    for t,(_,sha) in enumerate(meta(BASE/'initial.json')['source']):
        assert sha==manifest['source_range'][t]
    audit = meta(AUDIT/'index.json')
    assert audit['frozen']==manifest['original']
    labels = meta(OUT/'labels.json')['frame_hashes']
    assert digest(OUT/'labels.json')==audit['labels']
    assert digest(BASE/'study/trajectory.npy')==meta(BASE/'initial.json')['trajectory']
    poses = np.load(BASE/'study/trajectory.npy')@rig['mid']
    y,x = np.mgrid[:480,:832].astype('f')
    grid = np.stack([x,y,np.ones_like(y)],-1)@np.linalg.inv(rig['mid_k']).T
    outdir.mkdir()
    streams = {b:Video(outdir/f'follow_{b}m.mp4',832,480) for b in VIEWS}
    panel = Video(outdir/'compare.mp4',1664,1056)
    steps = Video(outdir/'steps.mp4',1248,368)
    layout = template()
    stats,rows = defaultdict(Counter),[]
    time_stats = Counter()
    after = {}
    for t in range(N):
        with np.load(file_at(BASE/'study/native',t)) as data:
            oid = data['owner']
        with np.load(file_at(BASE/'study/native5',t)) as data:
            votes = data['votes']
        oid[((votes&1)==0)|((votes&4)>0)] = -1
        good = oid>=0
        rgb = frame(t)
        old = rgb.reshape(-1,3)[oid]
        old[~good] = 0
        with np.load(file_at(DEST,t)) as stored:
            data = dict(stored)
        if mask:
            with np.load(file_at(mask,t)) as accepted:
                for b in VIEWS:
                    keep = accepted[str(b)]
                    for k in 'ipwz':
                        data[f'{k}{b}'] = data[f'{k}{b}'][keep]
        images = {b:render_view(data,b,rgb,oid) for b in VIEWS}
        flat,ids,w,z = [data[k+'10'] for k in 'ipwz']
        for b in VIEWS:
            streams[b].write(images[b])
        np.testing.assert_array_equal(images[10][good],old[good])
        layout[48:528,:832],layout[48:528,832:] = old,images[10]
        layout[576:,:832],layout[576:,832:] = images[8],images[6]
        panel_img = layout.copy()
        cv.putText(panel_img,f'{t/10:04.1f} s',(1540,32),cv.FONT_HERSHEY_DUPLEX,.74,(218,215,190),1,cv.LINE_AA)
        panel.write(panel_img)
        point = ids[:,1]<0
        mid = old.copy()
        mid.reshape(-1,3)[flat[point]] = images[10].reshape(-1,3)[flat[point]]
        strip = np.hstack([im[149:241,348:452] for im in (old,mid,images[10])])
        steps.write(cv.resize(strip,(1248,368),interpolation=cv.INTER_NEAREST))
        # No target is passed to either renderer. Use native 10 m truth only from here.
        gt = read_gt(t,labels)
        regs = masks(gt)
        src = file_at(OUT/'source_truth',t)
        assert digest(src)==labels[t][0]
        with np.load(src) as f:
            tags,sid = f['category'].ravel(),f['instance'].ravel()
        af = file_at(AUDIT,t)
        assert digest(af)==audit['rows'][t]['sha256']
        with np.load(af) as a:
            lines,thin,kind,road = [a[k] for k in ('long','thin','kind','road')]
        added = np.zeros_like(good)
        added.flat[flat] = True
        assert not np.any(added&good)
        target = gt['class']
        vehicle = regs['truck']|regs['sedan']
        target_id = gt['id'].flat[flat]
        truth = gt['z'].flat[flat]
        group = np.where(target.flat[flat]==24,1,target.flat[flat])
        source_group = np.where(tags[ids]==24,1,tags[ids])
        compatible = np.all((source_group==group[:,None])|(w<=0),axis=1)
        identity = np.all((sid[ids]==target_id[:,None])|(w<=0),axis=1)
        dz = z-truth
        tol = np.maximum(.2,.02*truth)
        depth_ok = abs(dz)<=tol
        same = compatible&depth_ok
        lum = luminance(images[10]).astype('f')-luminance(gt['bgr'])
        err = abs(lum.ravel()[flat])
        regions = dict(scene=regs['scene']&~good,road=road&regs['scene']&~good,lines=lines,
                       line_source=lines&(kind==1),line_gap=lines&(kind==3),line_block=lines&(kind==4),
                       thin_road=road&thin,thin_walk=(target==2)&thin,
                       marking=(target==24)&~good&regs['scene'],vehicle=vehicle&~good,
                       truck=regs['truck']&~good,sedan=regs['sedan']&~good,
                       shadow=(34<=t<=50)&road&regs['scene']&~good&~thin&(x<320)&(y>240),
                       ego=regs['ego']&~good)
        row = {}
        for label,region in regions.items():
            sel = region.flat[flat]
            c = dict(n=int(region.sum()),added=int(sel.sum()),point=int((sel&point).sum()),
                     face=int((sel&~point).sum()),depth=int((sel&depth_ok).sum()),
                     strict=int((sel&identity&depth_ok).sum()),surface=int((sel&same).sum()),
                     through=int((sel&~identity&(dz>tol)).sum()),far=int((sel&(dz>tol)).sum()),
                     closer=int((sel&(dz< -tol)).sum()),luma_abs=int(err[sel].sum()),
                     large_error=int((sel&(err>30)).sum()))
            stats[label].update(c)
            row[label] = c
        rows.append(dict(t=t,stats=row))
        before = dict(now=gt,valid=good,filled=good|added,lum=lum,add=added,lines=lines)
        if t:
            xy,ok = correspond(gt,after['now'],np.linalg.inv(poses[t-1])@poses[t],grid,rig['mid_k'])
            def warp(key):
                val = after[key]
                return cv.remap(val.astype('f'),xy,None,cv.INTER_NEAREST)
            zone = ok&road
            old_vis = warp('valid')>0
            new_vis = warp('filled')>0
            common = zone&(good|added)&new_vis&(added|(warp('add')>0))
            diff = abs(lum-warp('lum'))
            time_stats.update(road=int(zone.sum()),before=int((zone&(good!=old_vis)).sum()),
                        after=int((zone&((good|added)!=new_vis)).sum()),tested=int(common.sum()),
                        residual=int(diff[common].sum()),large=int((common&(diff>30)).sum()))
        after = before
    assert stats['lines']['n']==audit['stats']['road_long']['n']
    films = {str(b):v.finish() for b,v in streams.items()}
    films.update(compare=panel.finish(),steps=steps.finish())
    save(outdir/'audit.json',dict(stats=stats,temporal=time_stats,rows=rows,films=films,
        evaluator=digest(Path(__file__)),sight=digest(mask/'frozen.json') if mask else None,
        frozen=digest(DEST/'frozen.json'),line_ref=digest(AUDIT/'index.json')))
    print('road stripe',stats['lines'])
    print('vehicle',stats['vehicle'])
    print('time',time_stats)


if __name__=='__main__':
    run(sys.argv[1] if len(sys.argv)>1 else 'raw')
