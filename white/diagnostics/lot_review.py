"""Post-replay vehicle alignment, same-slot control, and native-resolution comparisons."""
import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from diagnostics.real24_camera import local, read, save, sha
from scenery import PALETTE


def dominant_code(codes, proxy):
    """Use the modal nonzero simulator ID on the visible target proxy."""
    counts = np.bincount(codes[proxy].astype(int),minlength=2)
    counts[0] = 0
    winner = int(counts.argmax())
    if winner==0 or 2*counts[winner]<=proxy.sum():
        raise ValueError('No majority association for vehicle')
    return winner


def edges(gt, pred, mask):
    """Signed response at strong internal luminance differences in both axes."""
    energy = aligned = 0.
    for axis in (0,1):
        ref = np.diff(gt.astype('f').mean(2),axis=axis)
        delta = np.diff(pred.astype('f').mean(2),axis=axis)
        inside = np.swapaxes(mask,0,axis)
        valid = (np.abs(ref)>20)&np.swapaxes(inside[:-1]&inside[1:],0,axis)
        energy += float(np.abs(ref[valid]).sum(dtype='f8'))
        aligned += float((np.sign(ref[valid])*delta[valid]).sum(dtype='f8'))
    return energy,aligned


def statistics(rows):
    def ratio(a,b):
        n = sum(r[b] for r in rows)
        return sum(r[a] for r in rows)/n if n else None
    return dict(frames=len(rows),visible=sum(r['count']>0 for r in rows),
                proxy_iou=ratio('intersection','union'),rgb=ratio('error','count'),
                aligned_edges=ratio('aligned','energy'),motion=ratio('warp_error','valid'),
                change_gt=ratio('gt_delta','count'),change_pred=ratio('pred_delta','count'),
                off_car_change=ratio('outside_delta','outside'))


def title(width,labels,height=50):
    img = Image.new('RGB',(width*len(labels),height),'#11253b')
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc',22)
    for j,s in enumerate(labels):
        draw.text((j*width+16,height//2),s,font=font,anchor='lm',fill='#eaf4fe')
    return np.asarray(img)


def writer(out,name,wh):
    return subprocess.Popen(['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24',
        '-s',f'{wh[0]}x{wh[1]}','-r','10','-i','-','-c:v','libx264','-crf','12','-threads','3',
        '-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(out/(name+'.mp4'))],
        stdin=subprocess.PIPE)


def check_video(path,wh):
    stream = read_video(path)
    assert (stream['width'],stream['height'])==wh and stream['pix_fmt']=='yuv420p'
    assert stream['avg_frame_rate']=='10/1' and stream['nb_read_frames']=='100'
    return sha(path)


def read_video(path):
    import json
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams',
        'v:0','-show_streams','-of','json',str(path)]))['streams'][0]


def review(src,pair,run,out,keyframe,model='四万帧'):
    assert read(run/'execution.json')['exit_code']==0
    config = read(run/'config.json')
    result = read(run/'result.json')
    assert result['config']==sha(run/'config.json') and config['inputs']==sha(pair/'inputs.json')
    sealed = read(pair/'inputs.json')['clips']
    movies,receipts = {},{}
    for key,data in sealed.items():
        path = run/(key+'.npy')
        assert sha(path)==result['results'][key]['raw']
        movies[key] = np.load(path,mmap_mode='r')
        assert sha(src/key/'capture.json')==data['capture']
        receipts[key] = read(src/key/'capture.json')
    assert [r['signal'] for r in sealed['parked']['frames']]==[r['signal'] for r in sealed['empty_slot']['frames']]
    target = len(read(src/'rig.json')['fleet'])
    geom = pair/'parked/input'
    def image(key,t,suffix):
        name = f'{t:03}_{suffix}'
        p = src/key/name
        assert sha(p)==receipts[key][t]['files'][name]
        return np.load(p)
    with image('parked',keyframe,'seg.npz') as seg,np.load(geom/f'{keyframe:03}.npz') as g:
        code = dominant_code(seg['code'],g['instance']==target)
    sizes = dict(comparison=(2560,720),raw=(1280,720),truth=(1280,720),sr=(1280,720),
                 close=(1920,500),control=(1920,500))
    handles = {k:writer(out,k,size) for k,size in sizes.items()}
    close_header = title(640,['SR  ·  白模语义与标线','CARLA  ·  同帧真值',model+' M  ·  原始输出'])
    control_header = title(640,['CARLA  ·  同帧真值',model+' M  ·  有车',model+' M  ·  同一车位移走车辆'])
    sheet = [title(420,['白模输入','CARLA 真值',model+'原始输出'])]
    rows = []
    prev = None
    try:
        for t in range(100):
            gt,empty = [image(k,t,'gt.npy') for k in ('parked','empty_slot')]
            pred,other = [movies[k][t] for k in ('parked','empty_slot')]
            with image('parked',t,'seg.npz') as seg,image('empty_slot',t,'seg.npz') as base:
                mask = seg['code']==code
                assert not (base['code']==code).any()
            name = f'{t:03}.npz'
            assert sha(geom/name)==sealed['parked']['frames'][t]['geometry']
            with np.load(geom/name) as g:
                inst = g['instance']
                proxy = inst==target
                a = g['attributes']
                motion = g['backward'].astype('f')
                sr = PALETTE[g['semantic']]
                sr[a[:,:,1]>0] = [255,224,173]
            if mask.sum()>500:
                assert 2*(proxy&mask).sum()>mask.sum()
            m = read(src/'parked'/f'{t:03}.json')
            actor = read(geom/f'{t:03}.json')['actors'][-1]
            assert m['ids'][-1]==actor['track']
            x,y,_ = actor['bottom']
            bearing = float(np.degrees(np.arctan2(y,x)))
            err = pred.astype('f')-gt
            d = np.abs(pred.astype('f')-other).mean(2)
            diff = np.abs(gt.astype('f')-empty).mean(2)
            ref,aligned = edges(gt,pred,mask)
            warp_error = valid = 0
            if prev is not None:
                iy,ix = np.where(mask&proxy&((a[:,:,3]&2)!=0))
                # Apply the same backward displacement to the previous error and mask.
                if len(ix):
                    # OpenCV remap limits the number of rows, so use the whole raster.
                    xy = motion+np.stack(np.meshgrid(np.arange(1280,dtype='f'),np.arange(720,dtype='f')),2)
                    first = cv2.remap(prev,xy,None,cv2.INTER_LINEAR)
                    ok = first[iy,ix,3]>.9999
                    delta = np.abs(first[iy,ix,:3][ok]-err[iy,ix][ok]).mean(1)
                    warp_error,valid = float(delta.sum(dtype='f8')),len(delta)
            prev = np.dstack((err,(mask&proxy).astype('f')))
            row = dict(frame=t,bottom=actor['bottom'],bearing=bearing,proxy=int(proxy.sum()),
                count=int(mask.sum()),intersection=int((mask&proxy).sum()),union=int((mask|proxy).sum()),
                error=float(np.abs(err[mask]).sum(dtype='f8')/3),gt_delta=float(diff[mask].sum(dtype='f8')),
                pred_delta=float(d[mask].sum(dtype='f8')),outside_delta=float(d[~mask].sum(dtype='f8')),
                outside=int((~mask).sum()),aligned=aligned,energy=ref,warp_error=warp_error,valid=valid)
            rows.append(row)
            for key,arr in [('truth',gt),('raw',pred),('sr',sr),('comparison',np.hstack((gt,pred)))]:
                handles[key].stdin.write(arr.tobytes())
            for key,header,views in [('close',close_header,(sr,gt,pred)),('control',control_header,(gt,pred,other))]:
                panel = np.vstack((header,np.hstack([im[270:,:640] for im in views])))
                handles[key].stdin.write(panel.tobytes())
            if t in (20,keyframe,70,80):
                r,c = np.where(mask)
                j = int(np.clip((c.min()+c.max())//2-210,0,860))
                i = int(np.clip((r.min()+r.max())//2-100,0,520))
                sheet.append(title(1260,[f'第 {t} 帧     左侧方位角 {bearing:.1f}°'],38))
                sheet.append(np.hstack([im[i:i+200,j:j+420] for im in (sr,gt,pred)]))
            if t==keyframe:
                for key,arr in [('truth',gt),('raw',pred),('sr',sr),('empty',other),
                                ('left',image('parked',t,'fish.npy')[2])]:
                    Image.fromarray(arr).save(out/(key+'.png'))
    finally:
        for p in handles.values():
            p.stdin.close()
        status = [p.wait() for p in handles.values()]
        assert not any(status),status
    Image.fromarray(np.vstack(sheet)).save(out/'detail.png')
    verified = {k:check_video(out/(k+'.mp4'),size) for k,size in sizes.items()}
    groups = {'all':rows,'key':[rows[keyframe]],'front':[r for r in rows if r['bearing']<45],
              'side':[r for r in rows if 70<=r['bearing']<=100]}
    save(out/'score.json',dict(code=code,instance=target,source=sha(Path(__file__)),
        run=sha(run/'result.json'),videos=verified,stats={k:statistics(v) for k,v in groups.items()},rows=rows))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ['capture','pair','run','out']:
        p.add_argument(name)
    p.add_argument('--keyframe',type=int,default=65)
    opt = p.parse_args()
    review(local(opt.capture),local(opt.pair),local(opt.run),local(opt.out),opt.keyframe)
