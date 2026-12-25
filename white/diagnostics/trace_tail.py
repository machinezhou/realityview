"""Frozen activation patching: causal response to real fine-band input. No GT in any forward."""
from trace_layers import *
import trace_layers as tl
from collections import defaultdict

def replay(net,ca,detail,held_gate=False):
    w=net.width
    near=ca['gate_in'][:,:2*w]
    up=ca['gate_in'][:,2*w:5*w]
    g=ca['gate'].sigmoid() if held_gate else net.gate(torch.cat([near,up,detail],1)).sigmoid()
    signal=net.inject(g*detail)
    return decode(net,ca,near,signal)

def decode(net,ca,near,signal):
    w=net.width
    z=net.up4(torch.cat([ca['join'][:,:3*w],near+signal],1))
    return net.rgb(z).float().sigmoid()*255

def diagnostics(net,ca,x,y):
    with torch.autocast('cuda',torch.bfloat16):
        low=net.reduce(net.surround.encoder[:2](blur(x[0]).flatten(0,1))).reshape_as(ca['high'])
        detail=sum(F.grid_sample(low[:,i].float(),ca['grid'][:,i].float(),align_corners=False).to(low.dtype)*
                   ca['mass'][:,i:i+1].to(low.dtype) for i in range(4))
    out={'clean':y*255}
    # Cache is frozen before any local block replay.
    frozen=ca.copy()
    ref=frozen['detail']
    with torch.autocast('cuda',torch.bfloat16):
        control=replay(net,frozen,ref)
        assert (control-out['clean']).abs().max()<.01
        out['blur']=replay(net,frozen,detail)
        out['fixed_gate']=replay(net,frozen,detail,True)
        out['boost']=replay(net,frozen,ref+.5*(ref-detail))
        out['mute']=replay(net,frozen,torch.zeros_like(ref))
        # Test sensitivity to the same high-frequency signal at isolated lattice sites.
        pattern=torch.zeros_like(ref[:,:1])
        pattern[:,:,6::12,6::12]=1
        spot=replay(net,frozen,torch.where(pattern.bool(),detail,ref))
        power=(spot-out['clean']).square().mean(1)
        yy,xx=torch.meshgrid(torch.arange(720,device='cuda'),torch.arange(1280,device='cuda'),indexing='ij')
        r=((yy%48-25.5).square()+(xx%48-25.5).square()).sqrt()
        dist=torch.stack([(power*(r<=radius)).sum() for radius in (2,4,8,12,24,40)])
    ca.update(frozen)
    return out,dist

def measure(net,clip,x,ca,preds,i,t,stats,vid):
    z,uv,vis,*_=read_depth(net,clip,t)
    # Exact same evidence criterion as trace_layers.
    mass,grid=ca['mass'][i],ca['grid'][i]
    score,best=mass.max(0)
    right=(score>1e-5)&(z<60)&(z>0)&(vis&(((grid-uv).norm(dim=-1)*320)<=2)).gather(0,best[None])[0]
    fish=(x[0][i]+1)*127.5
    source=strongest(sample(fish,uv),best)
    raw=strongest(sample(fish,grid),best)
    src=Path(clip['src'])
    gt=torch.tensor(np.load(src/f'{t:03}_gt.npy'),device='cuda').permute(2,0,1).float()
    with np.load(src/f'{t:03}_seg.npz') as a:
        sem=torch.tensor(a['semantic'],device='cuda')
    static=((sem==3)|(sem==9))
    s=sem[2::4,2::4].int()
    d=dx(gt[:,2::4,2::4].mean(0))
    align=both(right&static[2::4,2::4])&(dx(best)==0)&(dx(s)==0)
    evidence=align&(d.abs()>20)&(dx(raw.mean(0))*d.sign()>15)&(dx(source.mean(0))*d.sign()>15)
    stats['count']+=evidence.sum().double()
    stats['target']+=(d.abs()*evidence).sum().double()
    stats['gate']+=(ca['gate'][i,0,:,:-1].float().sigmoid()*evidence).sum().double()
    # Resolve actual 4px edge responses in adjacent one-pixel intervals.
    def strip(y):return dx(y.mean(0))[2::4,2:-1].unfold(1,4,4)
    assert strip(gt).shape[:2]==evidence.shape
    stats['gt_peak']+=(strip(gt).abs().amax(-1)*evidence).sum().double()
    for k,values in preds.items():
        y=values[i]
        local=dx(y[:,2::4,2::4].mean(0))*d.sign()
        stats[k+'.signed']+=(local*evidence).sum().double()
        stats[k+'.mae']+=(y-gt).abs().mean().double()
        stats[k+'.peak']+=(strip(y).abs().amax(-1)*evidence).sum().double()
        base=dx(gt.mean(0))
        yy=dx(y.mean(0))
        pos=both(static)&(base.abs()>20)
        stats[k+'.false']+=((base.abs()<5)&(yy.abs()>20)).float().mean().double()*1e6
        stats[k+'.strong']+=(yy*base.sign()*pos).sum().double()
        stats[k+'.den']+=(base.abs()*pos).sum().double()
    if vid:
        # Rows are crops of the same scene; left-to-right GT, normal, only fine blurred, detail contrast +50%.
        left,top=(0,90) if clip['name']=='valcurve' else (780,60)
        crop=torch.cat([v[:,top:top+320,left:left+480] for v in [gt,preds['clean'][i],preds['blur'][i],preds['boost'][i]]],2)
        vid.stdin.write(pixels(crop[None]).tobytes())

@torch.inference_mode()
def run(out):
    torch.set_num_threads(2)
    yy,xx=np.mgrid[4:720:8,4:1280:8]+.5
    a=math.radians(21)
    v=(yy-360)/(640/math.tan(math.radians(55)))
    tl.CRAYS=np.stack([math.cos(a)-v*math.sin(a),(640-xx)/(640/math.tan(math.radians(55))),-math.sin(a)-v*math.cos(a)])
    for size in ['s','m']:
        net,cfg=load(size)
        tl.RIG=cfg['rig']
        ca,log=capture(net)
        def tap(k):
            def fn(mod,inp):ca[k]=inp[0]
            return fn
        net.up4.register_forward_pre_hook(tap('join'))
        net.gate.register_forward_pre_hook(tap('gate_in'))
        for clip in cfg['clips']:
            name=clip['name']
            if name not in CASES:continue
            stats=defaultdict(lambda:torch.zeros((),device='cuda',dtype=torch.double))
            history=None
            video=write_video(out,size+'_'+name,'1920x320') if name in ('validation','valcurve','city') else None
            for t in range(0,100,4):
                x=batch(clip,t,4)
                sys.setprofile(log)
                try:
                    with torch.autocast('cuda',torch.bfloat16):
                        y,_,history,_,_=net(x,history)
                finally:sys.setprofile(None)
                preds,dist=diagnostics(net,ca,x,y)
                for j,v in enumerate(dist):stats['energy'+str(j)]+=v.double()
                for i in range(4):measure(net,clip,x,ca,preds,i,t+i,stats,video)
                ca.clear()
            if video:
                video.stdin.close()
                assert video.wait()==0
            assert stats['count'].item()==read(Path('runs/trace_layers02',size+'_'+name+'.json'))['evidence.edges']
            (out/(size+'_'+name+'.json')).write_text(json.dumps({k:v.item() for k,v in stats.items()},indent=1))
            print(size,name,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
