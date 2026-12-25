"""Score and display completed facade runs only. No reconstruction code is imported."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


H, W = 720, 1280
FX = 640/np.tan(np.deg2rad(55))
FC = 240/np.tan(np.deg2rad(46.5))
TAGS = ('white','current','history_geom','blend','phase')
CASES = ('city','cross','validation','valcurve','m5r02')
ARC = Path('runs/trace_depth01')
BASE = Path('runs/s23/pairs')


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, v):
    with p.open('x') as f:
        json.dump(v,f,indent=1,allow_nan=False)


def verify(root):
    sealed = read(root/'sealed.json')
    assert not sealed['check'] and sha(root/'config.json') == sealed['config']
    config = read(root/'config.json')
    assert tuple(config['tags'])==TAGS and tuple(config['clips'])==CASES
    assert all(sha(Path(p))==h for p,h in config['sha'].items())
    for c in CASES:
        m = sealed['clips'][c]
        assert m['frames']==100 and sha(root/c/'frames.json')==m['index']
        assert sha(root/c/'inventory.json')==m['inventory']
    return sealed


def records(root, name):
    folder = root/name
    review = read(BASE/name/'review.json')
    source = read(folder/'inventory.json')
    assert source['sha']==sha(BASE/name/'inputs.json')
    labels = read(BASE/name/'supervision.json')
    depth = read(Path('runs/blur_range01',name+'.json'))['depth']
    index = read(folder/'frames.json')
    assert len(source['frames'])==len(index)==100
    for t, (item, rec) in enumerate(zip(source['frames'],index)):
        path = folder/f'{t:03}.npz'
        assert rec['sha']==sha(path) and rec['t']==item['t']==t
        assert rec['ns']==item['ns'] and rec['support'][0]==t and max(rec['support'])==t
        with np.load(path) as f:
            data = dict(f)
        src = Path(item['fish']).parent
        assert sha(src/f'{t:03}_gt.npy')==review[t]['gt']
        assert sha(src/f'{t:03}_seg.npz')==labels[t]['raw']
        assert sha(ARC/name/f'{t:03}.npz')==depth[str(ARC/name/f'{t:03}.npz')]
        gt = np.load(src/f'{t:03}_gt.npy')
        assert gt.shape==(H,W,3) and len(data['cam'])==rec['n']
        assert data['rgb'].shape==(rec['n'],len(TAGS),3)
        assert np.all(np.diff(data['pixel'])>0)
        yield t,item,data,gt


def panel(a, j):
    raw = np.empty((H*W,3),'u1')
    raw[:] = [24,31,40]
    valid = a['cam']>=0
    raw[a['pixel'][valid]] = a['rgb'][valid,j]
    return raw.reshape(H,W,3)


def banner(titles):
    header = Image.new('RGB',(2*W,56),(10,18,28))
    draw = ImageDraw.Draw(header)
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc',24,index=2)
    for i,(tag,label) in enumerate(titles):
        x = i*W
        draw.text((x+22,8),tag,font=font,fill='#7edde0')
        draw.text((x+85,8),label,font=font,fill='#e9f2fa')
    return np.asarray(header)


def render(root, folder, name):
    upper = banner([('01','CARLA 参考画面     /     仅供对照'),('02','白模原位     /     当前鱼眼')])
    lower = banner([('03','墙面纠偏     /     当前鱼眼取色'),('04','墙面纠偏     /     多时刻纹理重建')])
    p = subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-n','-f','rawvideo',
            '-pix_fmt','rgb24','-s','2560x1552','-r','10','-i','-','-an','-vcodec','libx264',
            '-crf','13','-threads','4','-preset','veryfast','-pix_fmt','yuv420p',
            '-movflags','faststart',str(folder/(name+'.mp4'))],stdin=subprocess.PIPE)
    try:
        for t,item,data,gt in records(root,name):
            composite = np.vstack([upper,np.hstack([gt,panel(data,0)]),
                                   lower,np.hstack([panel(data,2),panel(data,4)])])
            p.stdin.write(composite.tobytes())
    finally:
        p.stdin.close()
        assert p.wait()==0

def reference(archive, rig, indices, z, expected, camera):
    """Independent reference through the original CARLA matrices, in double precision."""
    sensors = rig['sensors']
    P = np.array(sensors['target'][0])
    y,x = np.divmod(indices,W)
    rays = np.stack([np.ones_like(x), (x+.5-640)/FX, -(y+.5-360)/FX],1)
    pts = z[:,None]*rays
    vis = np.zeros((len(z),4),bool)
    gap = np.full(expected.shape,np.inf)
    for j,(cam,*_) in enumerate(rig['rig']):
        keys = [cam+k for k in ('forward','left','right','sky','ground')]
        T = np.stack([np.linalg.solve(sensors[k][0],P)[:3] for k in keys])
        cube = pts@T[:,:,:3].transpose(0,2,1)+T[:,None,:,3]
        which = cube[:,:,0].argmax(0)
        ax,u,h = cube[which,np.arange(len(z))].T
        ix = (240+FC*u/ax).astype(int).clip(0,479)
        iy = (240-FC*h/ax).astype(int).clip(0,479)
        stored = np.stack([archive[k] for k in keys])[which,iy,ix]*.01
        def fish(v):
            f,s,t = np.moveaxis(v,-1,0)
            rho = np.hypot(s,t)
            k = 640/np.pi*np.arctan2(rho,f)/np.maximum(rho,1e-12)
            return np.stack([k*s,-k*t],-1)
        uv = fish(cube[0])
        vis[:,j] = ((cube[0,:,0]>0)&((uv*uv).sum(1)<.99*320**2)
                    &(abs(stored-ax)<.1+.01*ax))
        used = (camera==j)&vis[:,j]
        obs = expected[used,:,None]*rays[used,None,:]
        v = obs@T[0,:,:3].T+T[0,:,3]
        estimate = fish(v)
        good = (v[:,:,0]>0)&((estimate*estimate).sum(2)<320**2)
        gap[used] = np.where(good,np.linalg.norm(estimate-uv[used,None],axis=2),np.inf)
    return vis.sum(1),gap


def geometry(data, domain, z, db, rig, totals):
    grid = np.flatnonzero(domain[2::4,2::4])
    idx = (grid // 320 * 4+2)*W + grid % 320*4+2
    # Include unrepresented walls, no selection and incorrect camera in the all denominator.
    lookup = np.full(H*W,-1,'i4')
    lookup[data['pixel']] = np.arange(len(data['cam']))
    site = lookup[idx]
    has = site>=0
    camera = np.full(len(idx),-1,'i4')
    est = np.zeros((len(idx),3),'f8')
    camera[has] = data['cam'][site[has]]
    est[has] = data['z'][site[has]]
    n,gap = reference(db,rig,idx,z.ravel()[idx],est,camera)
    valid = np.isfinite(gap[:,0])
    groups = dict(all=n>0, one=n==1, many=n>1, active=(n>0)&(camera>=0), verified=valid,
                  verified_single=valid&(n==1))
    for group,mask in groups.items():
        prefix = 'geo.'+group+'.'
        totals[prefix+'n'] = int(mask.sum())
        for rad in (1,2):
            hit = (gap<=rad)&mask[:,None]
            for i,tag in enumerate(TAGS[:3]):
                totals[prefix+tag+str(rad)] = int(hit[:,i].sum())
            totals[prefix+'gain'+str(rad)] = int((hit[:,2]&~hit[:,0]).sum())
            totals[prefix+'loss'+str(rad)] = int((~hit[:,2]&hit[:,0]).sum())
    assert totals['geo.one.n']+totals['geo.many.n']==totals['geo.all.n']
    # Common-visibility subset is determined by data and calibration, not output contrast.
    return idx[valid]


def contrast(data, gt, mask, domain, totals, verified):
    indices = data['pixel']
    usable = data['cam']>=0
    totals['pixels.reference'] = int(domain.sum())
    totals['pixels.white'] = int(usable.sum())
    totals['pixels.common'] = int(mask.sum())
    rows = mask.ravel()[indices]
    totals['pixels.memory'] = int((rows & data['history']).sum())
    totals['pixels.changed'] = int((rows & (data['z'][:,0]!=data['z'][:,2])).sum())
    idx = indices[rows]
    real = gt.reshape(-1,3)[idx].astype('i2')
    rgb = data['rgb'][rows].astype('i2')
    residual = rgb-real[:,None,:]
    mae = np.abs(residual).sum(axis=(0,2),dtype='i8')
    for key,n in zip(TAGS,mae):
        totals['abs.'+key] = int(n)
    # Signed horizontal edge contrast on fixed, co-located samples. Compare original pixels.
    lut = np.full(H*W,-1,'i4')
    lut[idx] = np.arange(len(idx))
    lum = real.sum(1,dtype='i2')
    pred = rgb.sum(2,dtype='i2')
    for stride in (1,4):
        if stride==1:
            left = np.flatnonzero(mask[:,:-1] & mask[:,1:])
            left += left//(W-1)
        else:
            ok = np.zeros(H*W,bool)
            ok[verified] = True
            left = verified[(verified%W < W-4) & ok[np.minimum(verified+4,H*W-1)]]
        i,j = lut[left],lut[left+stride]
        assert (i>=0).all() and (j>=0).all()
        target = lum[j]-lum[i]
        strong = np.abs(target)>3*20
        flat = np.abs(target)<3*5
        dx = pred[j]-pred[i]
        prefix = 'edge'+str(stride)+'.'
        totals[prefix+'n'] = int(strong.sum())
        totals[prefix+'gt'] = int(np.abs(target[strong]).sum())
        totals[prefix+'flat'] = int(flat.sum())
        signed = (np.sign(target[strong,None])*dx[strong]).sum(axis=0)
        false = (abs(dx[flat])>60).sum(axis=0)
        for tag,value,fake in zip(TAGS,signed,false):
            totals[prefix+tag] = int(value)
            totals[prefix+'fake.'+tag] = int(fake)
    return idx,residual


def temporal(last, target, z, idx, residual, totals):
    # Only for scoring: reproject actual static wall sites from this view to the previous one.
    # Require all four interpolation taps on the paired wall and check depth.
    memo = np.full(H*W,-1,'i4')
    memo[idx] = np.arange(len(idx))
    if last is not None:
        mat, prevz, lut, prev = last
        T = np.linalg.solve(mat,target)
        y,x = np.divmod(idx,W)
        pt = np.stack([np.ones_like(x),(x+.5-640)/FX,-(y+.5-360)/FX],1)*z.ravel()[idx,None]
        a,b,h = (pt@T[:3,:3].T+T[:3,3]).T
        u = 639.5+FX*b/a.clip(.01)
        v = 359.5-FX*h/a.clip(.01)
        x0 = np.floor(u).astype(int)
        y0 = np.floor(v).astype(int)
        p = np.clip(y0,0,H-2)*W+np.clip(x0,0,W-2)
        valid = (a>0)&(x0>=0)&(x0<W-1)&(y0>=0)&(y0<H-1)
        for off in (0,1,W,W+1):
            valid &= (lut[p+off]>=0)&(abs(prevz.ravel()[p+off]-a)<.1+.01*a)
        found = np.where(valid)[0]
        if len(found):
            s,t = (u-x0)[found,None,None],(v-y0)[found,None,None]
            x = p[found]
            past = ((1-t)*((1-s)*prev[lut[x]]+s*prev[lut[x+1]])
                    + t*((1-s)*prev[lut[x+W]]+s*prev[lut[x+W+1]]))
            mag = abs(residual[found]-past).sum(axis=(0,2))
            totals['tempo.n'] = len(found)
            for tag,m in zip(TAGS,mag):
                totals['tempo.'+tag] = float(m)
    return target,z,memo,residual


def ratio(a,b,factor=1.):
    return a*factor/b if b else None


def summary(totals):
    s = totals
    out = dict(coverage=ratio(s['pixels.common'],s['pixels.reference'],100),
               precision=ratio(s['pixels.common'],s['pixels.white'],100),
               memory=ratio(s['pixels.memory'],s['pixels.common'],100),
               changed=ratio(s['pixels.changed'],s['pixels.common'],100))
    for g in ('all','one','many','active','verified','verified_single'):
        p = 'geo.'+g+'.'
        for r in '12':
            out[g+r] = [ratio(s[p+k+r],s[p+'n'],100) for k in TAGS[:3]]
    for r in '14':
        p = 'edge'+r+'.'
        out['edge'+r] = [ratio(s[p+k],s[p+'gt'],100) for k in TAGS]
        out['false'+r] = [ratio(s[p+'fake.'+k],s[p+'flat'],1e6) for k in TAGS]
    out['mae'] = [ratio(s['abs.'+k],3*s['pixels.common'])for k in TAGS]
    out['tempo'] = [ratio(s['tempo.'+k],3*s['tempo.n'])for k in TAGS]
    return out


def evaluate(root,name):
    rows = []
    totals = Counter()
    last = None
    for t,item,data,gt in records(root,name):
        src = Path(item['fish']).parent
        rig = read(src.parent/'rig.json')
        now = Counter()
        with np.load(src/f'{t:03}_seg.npz') as seg:
            building = seg['semantic']==3
        with np.load(ARC/name/f'{t:03}.npz') as db:
            assert db['frame']==item['frame']
            target = db['poses'][0]@rig['sensors']['target'][0]
            z = db['target'].astype('f8')*.01
            domain = building & (z>0)&(z<60)
            verified = geometry(data,domain,z,db,rig,now)
        mask = np.zeros(H*W,bool)
        mask[data['pixel']] = data['cam']>=0
        mask = mask.reshape(H,W)&domain
        idx, residual = contrast(data,gt,mask,domain,now,verified)
        last = temporal(last,target,z,idx,residual,now)
        rows.append(dict(t=t,counts=now))
        totals.update(now)
    return dict(frames=rows,counts=totals,summary=summary(totals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('root',type=Path)
    parser.add_argument('--video-only',action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    root,out = args.root,args.out
    sealed = verify(root)
    save(out/'config.json',dict(sealed=sha(root/'sealed.json'),script=sha(Path(__file__)),
        tags=TAGS,depth_inputs={c:sha(Path('runs/blur_range01',c+'.json')) for c in CASES},
        reference={c:sha(BASE/c/'review.json') for c in CASES},videos=args.video_only))
    result = {}
    for name in CASES:
        if args.video_only:
            render(root,out,name)
            result[name]=sha(out/(name+'.mp4'))
        else:
            stats = evaluate(root,name)
            save(out/(name+'.json'),stats)
            result[name]=dict(counts=stats['counts'],summary=stats['summary'])
        print('completed',name,flush=True)
    if not args.video_only:
        for group,names in [('train_pool',CASES[:2]),('val_pool',CASES[2:])]:
            totals = Counter()
            for name in names:
                totals.update(result[name]['counts'])
            result[group] = dict(counts=totals,summary=summary(totals))
    assert verify(root)==sealed
    save(out/'result.json',result)


if __name__=='__main__':
    main()
