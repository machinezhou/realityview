"""Export numerical views of the recorded inputs and outputs. No checkpoint evaluation."""
import argparse
import io
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image

from diagnostics.real24_camera import read, sha
from scenery import PALETTE

ATLAS = Path('docs/design/architecture')
SIM = 'side4p059'
DARK = [8,15,28]


def save(root,key,data):
    assert data.ndim == 3 and data.shape[2] == 3
    Image.fromarray(np.ascontiguousarray(data.clip(0,255).astype('u1'))).save(
        root/(key+'.webp'),lossless=True,method=2)


def decoded(path,t,width):
    buf = subprocess.check_output(['ffmpeg','-nostdin','-loglevel','error','-i',str(path),
       '-vf',f'select=eq(n\\,{t})','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','-'])
    return np.frombuffer(buf,np.uint8).reshape(720,width,3)[:,-1280:]


def catalogue(folder, label, data):
    files = {f.name:sha(f) for f in sorted(folder.iterdir()) if f.is_file()}
    obj = dict(data,files=files,exporter=sha(Path(__file__)))
    with (folder/'catalog.js').open('x') as fh:
        fh.write('globalThis.'+label+'='+json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))+';\n')


def project(pixels,z):
    u,v = pixels
    a = np.deg2rad(21)
    f = 640/np.tan(np.deg2rad(55))
    c,s = np.cos(a),np.sin(a)
    d = (v+.5-360)/f
    return np.array([c-d*s,(640-u-.5)/f,-s-d*c])*z+[-8,0,6]


def fields(folder,root,t,sr,static,rig):
    with np.load(root/f'{t:03}.npz') as d:
        z,n,sem,ids,flow,attr = (d[k] for k in ('z','normal','semantic','instance','backward','attributes'))
    n = n[:,:,:3].astype('f4')
    valid = (z>0)
    assert np.array_equal(valid,sem>0)
    hist = (attr[:,:,3]&2)>0
    bg = np.full(n.shape,DARK,np.uint8)
    def show(k,v,mask=valid):
        save(folder,k,np.where(mask[:,:,None],v,bg))
    # Color scales are for reading only. Keep the RGB of measured outputs lossless.
    show('depth',255*np.exp(-z[:,:,None]/24))
    show('normal',(n*.5+.5)*255)
    show('class',PALETTE[sem])
    palette = np.random.default_rng(4127).integers(68,229,(65536,3),dtype='u1')
    palette[0],palette[1] = (57,73,87),(255,212,104)
    show('id',palette[ids])
    dx,dy = np.clip(flow.astype('f4')/12,-1,1).transpose(2,0,1)
    show('flow',np.stack([117+117*dx,130-115*abs(dy),117+117*dy],-1),hist)
    show('history',np.where(hist[:,:,None],[91,210,190],[193,101,62]))
    marks = (attr[:,:,1]>0)
    lamps = attr[:,:,0]>0
    show('paint',np.where(marks[:,:,None],np.where((attr[:,:,2]>0)[:,:,None],
            [102,239,215],[255,187,89]),PALETTE[sem]*.35))
    show('light',np.where(lamps[:,:,None],[255,137,77],PALETTE[sem]*.42))
    show('known',np.where((sem==2)[:,:,None],[102,220,211],[102,123,149]))
    clay = np.clip(.45+.38*n[:,:,2]-.24*n[:,:,0]+.13*n[:,:,1],.12,1)*(.45+.55*np.exp(-z/26))
    show('clay',np.round(255*clay[:,:,None]))
    def actors(people):
        return [[a['bottom'][0],a['bottom'][1],*a['size'][:2],
                 float(np.arctan2(a['rotation'][1][0],a['rotation'][0][0]))] for a in people]
    pose = np.array(sr['ego'])
    items = []
    for el in static['elements']:
        x,y,h = (el['center']-pose[:3,3])@pose[:3,:3]
        if abs(x)<20 and abs(y)<20:
            items.append([round(x,2),round(y,2),el['semantic']])
    return dict(frame=t,actors=actors(sr['actors']),rig=rig,lights=sr['ego_lights'],
        pixels=int(valid.size),geometry=int(valid.sum()),history=int(hist.sum()),paint=int(marks.sum()),
        lamp=int(lamps.sum()),classes=np.bincount(sem.ravel(),minlength=12).tolist(),
        nearMap=items,lines=sr.get('lines',[]),palette=PALETTE.tolist())


def cube_lut(run):
    cmd = "from capture import lut; import io,sys,numpy as np; f=io.BytesIO(); np.save(f,np.stack(lut()).astype('i2')); sys.stdout.buffer.write(f.getvalue())"
    raw = subprocess.check_output(['.conda/envs/white11/bin/python','-B','-c',cmd],
                                   env=dict(os.environ,RV_CAPTURE_PATH=str(run.resolve())))
    return np.load(io.BytesIO(raw))


def sim_views(run,out):
    report,plan = read(run/'report.json'),read(run/'plan.json')
    assert report['plan']==sha(run/'plan.json') and read(run/'execution.json')['exit_code']==0
    assert all(sha(run/p)==h for p,h in report['artifacts'].items())
    assert all(sha(Path('white/diagnostics')/k)==v for k,v in plan['source'].items())
    info = read(ATLAS/'readout/evidence.json')
    assert info['checkpoint']==plan['weights']
    c, = [c for c in plan['clips'] if c['name']==SIM]
    t = 56
    src,dst = Path(c['src']),Path(c['dst'])
    sr = read(dst/'input/056.json')
    assert c['times'][t]==[sr['frame'],sr['ns']]==info['time']
    assert sha(dst/'inputs.json')==plan['inputs'][SIM]
    assert sha(dst/'input/056.npz')==read(dst/'manifest.json')['frames'][t]['geometry']
    out.mkdir()
    meta = fields(out,dst/'input',t,sr,read(dst/'input/static.json'),read(dst/'inputs.json')['rig'])
    pose = np.array(sr['ego'])
    roads = np.asarray([r[:2] for r in read(src.parent/'roads.json')])
    xy = ((roads*[1,-1,1]-pose[:3,3])@pose[:3,:3])[...,:2]
    keep = (abs(xy)<20).all((1,2,3))
    meta['lines'] = xy[keep].transpose(0,2,1,3).reshape(-1,2,2).round(2).tolist()
    rgb = np.load(src/'056_fish.npy')
    for k,im in enumerate(rgb):
        assert np.array_equal(im,np.asarray(Image.open(ATLAS/f'tensors/fish{k}.webp')))
    face,y,x,bad = cube_lut(run)
    ok = bad==0
    lut = np.array([[133,152,191],[76,200,186],[249,182,86],[132,111,183],[179,109,134]],np.uint8)
    save(out,'faces',np.where(ok[:,:,None],lut[face],DARK))
    meta['faceCounts']=np.bincount(face[ok]).tolist()
    # Only the archived samples can be put back at the original input grid indices.
    for k in range(4):
        cross = np.full((3,3,480,480,3),DARK,np.uint8)
        for index,(row,col) in enumerate([(1,1),(1,0),(1,2),(0,1),(2,1)]):
            m = ok & (face==index)
            plane = cross[row,col]
            plane[:] = [24,36,52]
            plane[y[m],x[m]] = rgb[k,m]
            assert np.array_equal(plane[y[m],x[m]],rgb[k,m])
        save(out,'cross'+str(k),cross.transpose(0,2,1,3,4).reshape(1440,1440,3))
    with np.load(dst/'056.npz') as ref,np.load(dst/'input/056.npz') as geo:
        gt = ref['target']
        body = geo['instance']
        target = gt>1
        template = (geo['semantic']==2)&(body>1)
        inter = target & template
        overlay = np.full((*target.shape,3),DARK,np.uint8)
        overlay[template],overlay[target],overlay[inter] = [251,181,74],[235,97,142],[98,206,194]
        save(out,'outline',overlay)
        meta['iou'] = float(inter.sum()/(template|target).sum())
        meta['hint'] = np.where(geo['attributes'][600,990:1022,2]>0)[0].tolist()
        meta['label'] = np.where(ref['semantic'][600,990:1022]==24)[0].tolist()
        meta['z'] = float(geo['z'][532,892])
    with np.load(src/'056_seg.npz') as seg:
        meta['zref'] = float(seg['depth'][532,892])*.001
    car = sr['actors'][int(gt[532,892])-1]
    rot = np.array(car['rotation'])
    p = project([892,532],meta['zref'])
    meta['wheel']=dict(point=p.tolist(),local=((p-car['bottom'])@rot).tolist(),
        halfWidth=car['size'][1]/2,cameras=[((np.array([u,-v,h])-car['bottom'])@rot).tolist()
        for _,u,v,h,_ in meta['rig']+[['target',-8,0,6,0]]])
    with np.load(run/(SIM+'_grids.npz')) as f:
        meta['wheel'].update(uv=(f['fineGrid'][3,133,223]*320+319.5).tolist(),
            mass=f['mass'][:,133,223].tolist(),gate=float(f['G2'][0,133,223]))
    results = np.load(run/(SIM+'.npy'),mmap_mode='r')[:,0]
    assert np.array_equal(results[0],np.asarray(Image.open(ATLAS/'tensors/result.webp')))
    save(out,'erased',results[1])
    save(out,'nodetail',results[2])
    save(out,'prior',np.load(src/'055_fish.npy')[3])
    truth = np.load(src/'056_gt.npy')
    assert np.array_equal(truth,np.asarray(Image.open(ATLAS/'tensors/reference.webp')))
    movie = Path('runs/sideVal01')/(SIM+'.mp4')
    assert sha(movie)==read(movie.parent/'report.json')['rows'][SIM]['video']
    frame = decoded(movie,t,3840)
    save(out,'video',frame)
    meta['codec'] = float(abs(frame.astype('f4')-results[0]).mean())
    meta['stripe'] = [im[600,990:1022].mean(1).round(2).tolist() for im in [truth,*results]]
    meta.update(weights=plan['weights'],report=sha(run/'report.json'),raw=sr['frame'],
        review={k:v['sums'] for k,v in report['clips'].items()},source=sha(src/'056_seg.npz'))
    catalogue(out,'RV_SIM',meta)


def public_views(folder,run,out):
    # Only the two public ParkOcc examples. No user vehicle inputs are accepted.
    from diagnostics.real24_camera import local
    folder,run,out = local(folder),local(run),local(out)
    if folder!=Path('private/rv24').resolve():
        raise ValueError('Expected the archived public dataset workspace')
    from diagnostics.park24 import cameras,points
    from diagnostics.input_parity import disk
    from diagnostics.observed_inputs import lens_maps
    from diagnostics.appearance import neighbors
    from diagnostics.real24_eval import ground_points
    assert read(run/'execution.json')['exit_code']==0
    out.mkdir()
    data = {}
    for number,t in [(14,35),(19,48)]:
        key = 'park'+str(number)
        base = folder/key
        root = base/'road08'
        model = folder/'side'/key/'model'
        audit = read(run/(key+'.json'))
        cfg = read(root/'sealed.json')
        assert sha(root/'sealed.json')==audit['sealed'] and audit['model']==read(ATLAS/'readout/evidence.json')['checkpoint']
        assert len(audit['rows'])==100
        dest = out/key
        dest.mkdir()
        sr = read(root/f'{t:03}.json')
        meta = fields(dest,root,t,sr,read(root/sr['static_layer']),cfg['rig'])
        obs = read(base/'roadobs03/observations.json')
        rec = obs['records'][t]
        assert sr['ns']==rec['ns'] and sha(base/'roadobs03/observations.json')==cfg['observations']
        fish = np.load(root/f'{t:03}_fish.npy')
        for k,(uv,valid) in enumerate(lens_maps(base,cfg)):
            path = local(base/rec['files'][k])
            assert sha(path)==rec['hashes'][k] and path.suffix=='.jpg'
            shutil.copyfile(path,dest/f'raw{k}.jpg')
            save(dest,'fish'+str(k),fish[k])
            save(dest,'domain'+str(k),np.where(valid[:,:,None],[82,212,186],
                np.where(disk()[:,:,None],[179,79,60],DARK)))
        save(dest,'prior',np.load(root/f'{t-1:03}_fish.npy')[3])
        assert sha(model/'full.npy')==audit['replay'] and sha(model/'raw.mp4')==audit['video']
        for name in ['full','fixed','no_history','no_front']:
            save(dest,name,np.load(model/(name+'.npy'),mmap_mode='r')[t])
        assert np.array_equal(decoded(model/'raw.mp4',t,1280),np.load(model/'full.npy',mmap_mode='r')[t])
        scan = read(base/'sequence.json')['records'][t-1]
        assert sr['previous_scan']==scan['scan_sha'] and scan['ns']<sr['ns']
        _,b,_ = cameras(base/'calibration.json')
        xyz = (points(base,scan['scan'],scan['scan_sha'])-b[:3,3])@b[:3,:3]
        transform = np.eye(4)
        for j in range(1,t+1):
            transform = transform@obs['odometry'][j]['step']
        ego = np.array(sr['ego'])
        cloud = (xyz@transform[:3,:3].T+transform[:3,3]-ego[:3,3])@ego[:3,:3]
        keep = (abs(cloud[:,:2])<20).all(1)&(abs(cloud[:,2])<20)
        meta['cloud'] = cloud[keep][::2].round(2).tolist()
        meta['age'] = audit['rows'][t]['ageMs']
        meta['domain'] = audit['domain']
        meta['coverage'] = float(np.mean([r['geometricPixels']/r['pixels'] for r in audit['rows']]))
        meta['counts'] = cfg['counts'][t]
        meta['weights'] = audit['model']
        meta['audit'] = sha(run/(key+'.json'))
        meta['timing'] = round((cfg['times'][t]-cfg['times'][t-1])*1e-6,1)
        setup = model.parent/'setup'
        assert sha(setup/'samples.npz')==read(setup/'appearance.json')['samples_sha']
        with np.load(setup/'samples.npz') as samples:
            a,b = neighbors(samples['keys']).T
            i,j,k,y,x = samples['keys'].T
            z = 6/(np.sin(np.deg2rad(21))+(y+.5-360)*np.tan(np.deg2rad(55))/640*np.cos(np.deg2rad(21)))
            d = np.linalg.norm(ground_points(z,y,x)[:,:2],axis=1)
            gt = (samples['held'][a]-samples['held'][b]).mean(1)
            meta['support'] = [float(d.min()),float(d.max())]
            meta['nearby'] = []
            for lo,hi in [(0,5),(5,10)]:
                m = (np.abs(gt)>=15)&(np.minimum(d[a],d[b])>=lo)&(np.maximum(d[a],d[b])<hi)
                meta['nearby'].append([int(m.sum()),*[float((np.sign(gt[m])*(samples[k][a]-samples[k][b]).mean(1)[m]).sum()/np.abs(gt[m]).sum()) for k in ('fish','model')]])
        meta['files'] = {p.name:sha(p) for p in sorted(dest.iterdir())}
        data[key] = meta
    catalogue(out,'RV_PARK',data)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('run',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--park',type=Path)
    a = ap.parse_args()
    if a.park:
        public_views(a.park,a.run,a.out)
    else:
        sim_views(a.run,a.out)
