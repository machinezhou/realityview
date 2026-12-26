"""Frozen comparison of a supplemental M with its parent on previously sealed inputs."""
import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image

from diagnostics.real24_camera import local, read, save, sha
from diagnostics.lot_review import check_video, review, title, writer
from diagnostics.real24_review import pts_filter, write_video


def selected(stage):
    parent = Path('runs/m24train01')
    cfg = read(stage/'config.json')
    result = read(stage/'result.json')
    assert result['config']==sha(stage/'config.json')
    assert cfg['checkpoint']==sha(parent/'best10.pt') and cfg['parent']==sha(parent/'config.json')
    assert cfg['start_step']==100000 and result['steps']==115000 and cfg['seed']==4127
    assert result['final_sha']==sha(stage/'final.pt')
    assert all(sha(Path(p))==h for p,h in cfg['source'].items())
    history = [read(stage/f'eval{i}.json') for i in range(11,16)]
    assert result['history']==history
    limit = read(parent/'eval10.json')['validation']
    cap = 1.02*(limit['mae']+limit['gradient'])
    for row in history:
        va = row['validation']
        assert row['eligible']==(va['mae']+va['gradient']<=cap)
        assert row['score']==row['side']['mae']+row['side']['gradient']
    best = min(history,key=lambda row:(not row['eligible'],row['score']))
    name = f"best{best['epoch']}.pt"
    assert result['best_epoch']==best['epoch'] and result['best_sha']==sha(stage/name)
    return dict(best_epoch=best['epoch'],best_sha=result['best_sha'],checkpoint=name,
                config=result['config'],within_tolerance=best['eligible'],parent=cfg['checkpoint'])


def infer(stage,base,out,kind):
    assert read(out/'execution.json')['kind']=='model'
    choice = selected(stage)
    save(out/'selection.json',dict(**choice,selector=sha(Path(__file__))))
    if kind=='lot':
        from diagnostics.lot_replay import replay
        replay(local(base/'lotcapture02'),local(base/'lotpair01'),out,stage)
    else:
        from diagnostics.real24_infer import replay
        replay(local(base/'road08'),out,stage)


def parking(base,run,out):
    src,pair,parent = [local(base/k) for k in ['lotcapture02','lotpair01','lotinfer01']]
    cfg = read(run/'config.json')
    earlier = read(parent/'config.json')
    assert cfg['checkpoint']['parent']==earlier['checkpoint']['best_sha']
    assert all(cfg[k]==earlier[k] for k in ['inputs','rig','seed','amp','torch','updates'])
    review(src,pair,run,out,65,model='侧方补训')
    before = read(base/'lotreview01/score.json')
    after = read(out/'score.json')
    assert before['code']==after['code'] and before['run']==sha(parent/'result.json')
    for d in [parent,run]:
        assert sha(d/'parked.npy')==read(d/'result.json')['results']['parked']['raw']
    a,b = [np.load(d/'parked.npy',mmap_mode='r') for d in (parent,run)]
    labels = ['CARLA 同帧真值','四万帧 M','侧方补训 M']
    header = title(640,labels)
    sheet = [title(420,labels)]
    process = writer(out,'side_by_side',(1920,500))
    try:
        for t in range(100):
            gt = np.load(src/'parked'/f'{t:03}_gt.npy')
            views = [gt,a[t],b[t]]
            panel = np.vstack([header,np.hstack([v[270:,:640] for v in views])])
            process.stdin.write(panel.tobytes())
            if t in [20,60,64,65,66,70,80]:
                with np.load(src/'parked'/f'{t:03}_seg.npz') as seg:
                    y,x = np.nonzero(seg['code']==after['code'])
                col = int(np.clip((x.min()+x.max())//2-210,0,860))
                row = int(np.clip((y.min()+y.max())//2-100,0,520))
                sheet.extend([title(1260,[f'第 {t} 帧'],34),
                              np.hstack([v[row:row+200,col:col+420] for v in views])])
    finally:
        process.stdin.close()
        assert process.wait()==0
    Image.fromarray(np.vstack(sheet)).save(out/'timeline.png')
    save(out/'side.json',dict(parent=before['stats'],supplement=after['stats'],source=sha(Path(__file__)),
                              video=check_video(out/'side_by_side.mp4',(1920,500))))


def compatible(source,path,times):
    ticks,_ = pts_filter(times)
    subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-i',str(source),'-c:v','libx264','-crf','12',
                    '-threads','3','-pix_fmt','yuv420p','-fps_mode','passthrough','-enc_time_base','1:1000000',
                    '-video_track_timescale','1000000','-movflags','faststart',str(path)],check=True)
    import json
    data = json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries',
            'frame=pts:stream=time_base,pix_fmt','-of','json',str(path)]))
    assert data['streams'][0]['time_base']=='1/1000000' and data['streams'][0]['pix_fmt']=='yuv420p'
    assert [int(x['pts']) for x in data['frames']]==ticks
    return sha(path)


def street(base,run,out):
    from diagnostics.appearance import analyze
    root,obs,reference,parent = [local(base/k) for k in ['road08','roadobs03','roadeval08','road_m2408']]
    runs = [parent,run]
    assert read(run/'selection.json')['parent']==read(parent/'config.json')['checkpoint']
    meta = read(root/'sealed.json')
    specs = [read(d/'config.json') for d in runs]
    assert all(specs[0][k]==specs[1][k] for k in ['input_sha','rig','reset','source','precision',
                                                 'torch','cuda','seed','updates'])
    assert specs[0]['updates']==0 and specs[0]['input_sha']==sha(root/'sealed.json')
    analyze(base,root,obs,reference,runs,out)
    seq = [np.load(d/'full.npy',mmap_mode='r') for d in runs]
    video = write_video(out/'lossless.mp4',seq,meta['times'])
    preview = compatible(out/'lossless.mp4',out/'comparison.mp4',meta['times'])
    start = 33 if base.name=='park14' else 47
    sheet = [title(480,['左鱼眼输入','四万帧 M 左侧局部','侧方补训 M 左侧局部'])]
    for t in range(start,start+4):
        left = np.load(root/f'{t:03}_fish.npy')[2]
        fish = cv2.resize(left,(480,480),interpolation=cv2.INTER_AREA)[60:420]
        images = [im[t,270:630,50:530] for im in seq]
        sheet.extend([title(1440,[f'第 {t} 帧'],34),np.hstack([fish,*images])])
    Image.fromarray(np.vstack(sheet)).save(out/'timeline.png')
    save(out/'side.json',dict(checkpoints=[c['checkpoint'] for c in specs],input_sha=specs[0]['input_sha'],
         source=sha(Path(__file__)),lossless=video,display=preview,
         effects=[{k:float(np.mean(v)) for k,v in read(d/'result.json')['delta'].items()} for d in runs]))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('kind',choices=['lot','street'])
    p.add_argument('base')
    p.add_argument('out')
    phase = p.add_mutually_exclusive_group(required=True)
    phase.add_argument('--stage')
    phase.add_argument('--review')
    args = p.parse_args()
    root,directory = local(args.base),local(args.out)
    if args.stage:
        assert args.stage.isalnum()
        infer(Path('runs')/args.stage,root,directory,args.kind)
    else:
        (parking if args.kind=='lot' else street)(root,local(args.review),directory)
