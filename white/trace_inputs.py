"""Read-only analysis of locked checkpoints. Run via bounded_run.py."""
import sys,json,subprocess
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from fit_data import read,sha,model_input,to_device
from gen_trial import model
from fit_review import write_video

DEPTH=Path('runs/trace_depth01')
CASES=['validation','valcurve','m5r02','cross','city']
def load(size):
    folder=Path('runs',size+'23train')
    config=read(folder/'config.json')
    result=read(folder/'result.json')
    weights=folder/'best15.pt'
    assert result['best_epoch']==15 and sha(weights)==result['best_sha']
    net=model(config['rig'],'full',config.get('width',32))
    net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True)['net'],strict=True)
    net.eval().requires_grad_(False)
    return net,config

def batch(clip,t,n):
    src=Path(clip['src'])
    dst=Path(clip['dst'])
    assert sha(dst/'audit.json')==clip['audit']
    rows=[model_input(src,dst/'input',s,clip['signals'][s]) for s in range(t,t+n)]
    return to_device(tuple(torch.from_numpy(np.stack(col)) for col in zip(*rows)))

def blur(x):
    a=x.flatten(0,1)
    return F.avg_pool2d(a,9,1,4,count_include_pad=False).view_as(x)

def pixels(x):
    return x.permute(0,2,3,1).round().clamp(0,255).byte().cpu().numpy()

def movie(folder,name):
    return write_video(folder,name,'1920x720')

@torch.inference_mode()
def run(out):
    torch.set_num_threads(2)
    for size in ['s','m']:
        net,cfg=load(size)
        stats={}
        for c in cfg['clips']:
            name=c['name']
            if c['split']!='validation' and name not in ('cross','city','occlusion','m1r05','m2r04_missing'):continue
            tags=['native','blur','front','swap','gray','fine_blur','coarse_blur']
            history=dict.fromkeys(tags)
            video=movie(out,size+'_'+name) if name in CASES else None
            numbers=[]
            for t in range(0,100,4):
                x=batch(c,t,4)
                fish=x[0]
                smooth=blur(fish)
                front=fish.clone()
                front[:,0]=0
                rgb=[]
                cached={}
                def grab(k):
                    def hook(mod,args,res):cached[k]=res
                    return hook
                # Only replace one path's source activation. Each pass keeps its own history.
                for tag,inp in zip(tags,[fish,smooth,front,fish[:,[1,0,3,2]],fish*0,fish,smooth]):
                    h=None
                    if tag in ('native','blur'):h=net.reduce.register_forward_hook(grab(tag))
                    if tag in ('fine_blur','coarse_blur'):
                        key='blur' if tag=='fine_blur' else 'native'
                        h=net.reduce.register_forward_hook(lambda mod,args,res:cached[key])
                    with torch.autocast('cuda',torch.bfloat16):
                        y,_,history[tag],_,_=net((inp,*x[1:]),history[tag])
                    if h:h.remove()
                    rgb.append(y*255)
                src=Path(c['src'])
                gt=torch.from_numpy(np.stack([np.load(src/f'{i:03}_gt.npy') for i in range(t,t+4)])).cuda().permute(0,3,1,2).float()
                lead=torch.from_numpy(np.stack([np.load(Path(c['dst'])/f'{i:03}.npz')['target']==2 for i in range(t,t+4)])).cuda()
                raw=rgb[0]
                delta=gt.mean(1).diff(dim=2)
                strong=delta.abs()>20
                vals=[]
                for y in rgb:
                    diff=(y-gt).abs().mean(1)
                    change=(y-raw).abs().mean(1)
                    edge=y.mean(1).diff(dim=2)
                    vals.append(torch.stack([diff.sum(),change.sum(),(edge*delta.sign()*strong).sum(),
                        (delta.abs()*strong).sum(),(diff*lead).sum(),lead.sum(),(change*lead).sum(),
                        (edge-raw.mean(1).diff(dim=2)).abs().sum(),(edge-delta).abs().sum(),((smooth-fish).abs()*127.5).mean()]))
                numbers.append(torch.stack(vals).cpu().numpy())
                if video:
                    tiles=[gt,raw,rgb[1],rgb[2],rgb[3],rgb[4]]
                    tiles=[F.interpolate(a,(360,640),mode='area') for a in tiles]
                    video.stdin.write(pixels(torch.cat([torch.cat(tiles[:3],3),torch.cat(tiles[3:],3)],2)).tobytes())
            if video:
                video.stdin.close()
                assert video.wait()==0
            stats[name]={}
            for tag,v in zip(tags,np.sum(numbers,axis=0,dtype=float)):
                stats[name][tag]=dict(mae=v[0]/92160000,change=v[1]/92160000,edge=v[2]/v[3],
                    lead_mae=v[4]/max(1,v[5]),lead_change=v[6]/max(1,v[5]),gradient_change=v[7]/92088000,
                    gradient_error=v[8]/92088000,input_blur=v[9]/25)
            ref=read(Path('runs',size+'23train','result.json'))['best'][name]['mae']
            assert abs(stats[name]['native']['mae']-ref)<.01,(name,ref,stats[name])
            (out/(size+'.json')).write_text(json.dumps(stats,indent=1))
            print(size,name,flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
