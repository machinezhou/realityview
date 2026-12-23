"""Full causal rollouts. Targets used for scoring and display only."""
import sys,json,subprocess
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from fit_data import Clips,read,sha,to_device
from temporal import Temporal
from fit import check

def write_video(folder,name,size):
    return subprocess.Popen(['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24',
        '-s',size,'-r','10','-i','-','-c:v','libx264','-preset','veryfast','-threads','4','-crf','13',
        '-movflags','faststart','-pix_fmt','yuv420p',str(folder/(name+'.mp4'))],stdin=subprocess.PIPE)

def rgb8(img):
    return (img[0].permute(1,2,0)*255).round().byte().cpu().numpy()

@torch.no_grad()
def run(root):
    cfg=read(root/'result.json')
    weights=root/f"epoch{cfg['epochs']}.pt"
    assert sha(weights)==cfg['weights'] and sha(root/'fit.json')==cfg['data']
    net=Temporal(cfg['rig']).cuda().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(weights,weights_only=True))
    net.eval()
    clips=[c for c in read(root/'fit.json') if not c['variant'] or
           (c['variant']==7 and c['event'] in ('turn','occlusion','straight'))]
    dst=root/'review'
    dst.mkdir()
    prefix=check(net,to_device(Clips(clips)[0][0]))
    net.eval()
    results=dict(prefix=prefix,clips={})
    loader=DataLoader(Clips(clips,1),batch_size=None,num_workers=2,prefetch_factor=3,pin_memory=True)
    streams=iter(loader)
    for clip in clips:
        name=Path(clip['source']).name
        folder=dst/name
        folder.mkdir()
        movie=write_video(folder,'compare','2560x720')
        pred_movie=write_video(folder,'prediction','1280x720')
        history=no_fish=None
        metrics=[]
        for t in range(100):
            inp,tgt=next(streams)
            x=to_device(inp)
            with torch.autocast('cuda',torch.bfloat16):
                rgb,aux,history,_,_=net(x,history)
                blank,_,no_fish,_,_=net((torch.zeros_like(x[0]),*x[1:]),no_fish)
                reset=net(x)[0]
            gt=tgt[0][0].numpy()
            pred=rgb8(rgb)
            np.save(folder/f'{t:03}.npy',pred)
            if t in (0,20,41,54,80,99):
                Image.fromarray(np.hstack([pred,gt])).save(folder/f'{t:03}.png')
            movie.stdin.write(np.hstack([pred,gt]).tobytes())
            pred_movie.stdin.write(pred.tobytes())
            mask=tgt[1][0].numpy()>0
            lamps=tgt[3][0].numpy()>0
            line=tgt[2][0].numpy()
            def score(im):
                delta=np.abs(im.astype('i2')-gt).mean(2)
                return [float(delta.mean()),float(delta[mask].mean()),float(delta[lamps].mean()),
                        float(delta[line].mean()) if line.any() else None]
            segment=aux[0,:4].argmax(0).cpu().numpy()>0
            metrics.append(dict(t=t,mae=score(pred),without_fish=score(rgb8(blank)),reset=score(rgb8(reset)),
                aux_iou=float((segment&mask).sum()/(segment|mask).sum()),sha=sha(folder/f'{t:03}.npy')))
        for proc in (movie,pred_movie):
            proc.stdin.close()
            assert proc.wait()==0
        (folder/'metrics.json').write_text(json.dumps(metrics,allow_nan=False))
        results['clips'][name]={k:np.nanmean(np.array([row[k] for row in metrics],float),0).tolist()
                               for k in ('mae','without_fish','reset','aux_iou')}
        results['clips'][name]['video']=sha(folder/'compare.mp4')
    (dst/'summary.json').write_text(json.dumps(results,indent=2))
    (dst/'index.html').write_text("""<!doctype html><meta charset=utf-8><title>RealityView · 02</title>
    <style>body{background:#10161e;color:#eee;font:16px system-ui;margin:auto;width:95%}
    a{color:#6de3da}video{width:100%;max-height:76vh} button{padding:9px;margin:3px}</style>
    <h2>第二阶段 · 拟合组回放</h2>左为预测，右为 CARLA 原始监督。07 为光照变体。<p>
    """+''.join(f'<button onclick="playClip(\'{name}\')">{name}</button>' for name in results['clips'])+
    """<p><a id=single>单独打开预测视频</a><p><video id=movie controls loop></video>
    <script>function playClip(n){movie.src=n+'/compare.mp4';single.href=n+'/prediction.mp4';movie.play()}
    playClip('straight')</script>""")
if __name__=='__main__':run(Path(sys.argv[1]))
