"""Activation counterfactuals. Freeze coarse weighting/history. No targets used in replay."""
from trace_tail import *
import trace_layers as tl
from collections import defaultdict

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
                frozen=ca.copy()
                base=ca['uv'].gather(2,ca['pick'][...,None].expand(-1,-1,-1,-1,-1,2)).squeeze(2)
                original=ca['grid']
                best=ca['mass'].argmax(1,keepdim=True)
                fields={'clean':y*255}
                with torch.autocast('cuda',torch.bfloat16):
                    def extract(grid,mass):
                        return sum(F.grid_sample(frozen['high'][:,k].float(),grid[:,k].float(),align_corners=False).to(frozen['high'].dtype)*mass[:,k:k+1].to(frozen['high'].dtype) for k in range(4))
                    ctrl=replay(net,frozen,extract(original,frozen['mass']))
                    assert (ctrl-fields['clean']).abs().max()<.01
                    for tag,rho in [('zero',0.),('half',.5)]:
                        grid=torch.lerp(base,original,rho)
                        grid=torch.where((grid.square().sum(-1)<1)[...,None],grid,original)
                        fields[tag]=replay(net,frozen,extract(grid,frozen['mass']))
                    mono=torch.zeros_like(frozen['mass']).scatter(1,best,frozen['mass'].sum(1,keepdim=True))
                    fields['mono']=replay(net,frozen,extract(original,mono))
                    # Only amplify the high frequency residual crossing the gate.
                    low=net.reduce(net.surround.encoder[:2](blur(x[0]).flatten(0,1))).reshape_as(frozen['high'])
                    low_detail=sum(F.grid_sample(low[:,i].float(),original[:,i].float(),align_corners=False).to(low.dtype)*
                                   frozen['mass'][:,i:i+1].to(low.dtype) for i in range(4))
                    near=frozen['gate_in'][:,:2*net.width]
                    passed=frozen['gate'].sigmoid()*low_detail+(frozen['detail']-low_detail)
                    fields['pass_band']=decode(net,frozen,near,net.inject(passed))
                ca.update(frozen)
                for i in range(4):
                    measure(net,clip,x,ca,fields,i,t+i,stats,None)
                    if video:
                        left,top=(0,90) if name=='valcurve' else (780,60)
                        line=torch.cat([fields[tag][i,:,top:top+320,left:left+480] for tag in ['clean','zero','mono','pass_band']],2)
                        video.stdin.write(pixels(line[None]).tobytes())
                ca.clear()
            if video:
                video.stdin.close()
                assert video.wait()==0
            (out/(size+'_'+name+'.json')).write_text(json.dumps({k:v.item() for k,v in stats.items()},indent=1))
            print(size,name,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
