"""Loss-only control on the same frozen decoder features. No masks at inference."""
from detail_trial import Trial,SEED,CLIPS,project,Clips,to_device,sha,Path,sys,json
from fit_review import write_video,rgb8
import torch,numpy as np
import torch.nn.functional as F
from PIL import Image,ImageDraw

def run(dst,masks):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    net=Trial('full')
    net.net.requires_grad_(False)
    net.net.eval()
    branch=net.detail
    init={k:v.clone() for k,v in branch.state_dict().items()}
    tap={}
    def capture(m,x,y):
        tap['features']=x[0]
        tap['logit']=y
    net.net.rgb.register_forward_hook(capture,prepend=True)
    cache=[]
    rng=np.random.default_rng(SEED)
    for name in ['straight','turn']:
        clip=next(c for c in CLIPS if c['event']==name and not c['variant'])
        state=None
        stream=torch.utils.data.DataLoader(Clips([clip],1),batch_size=None,num_workers=2,pin_memory=True)
        for t,(inp,target) in enumerate(stream):
            with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
                _,_,state,_,_=net(to_device(inp),state)
            mm=np.unpackbits(np.load(masks/name/f'{t:03}.npy'),axis=0,count=3).astype(bool)
            # Control set has the same number of edge pairs per frame.
            ctrl=np.zeros_like(mm[0])
            ctrl.flat[rng.choice(np.flatnonzero(mm[0]),mm[1].sum(),replace=False)]=True
            valid=np.stack([ctrl,*mm])
            cache.append((tap['features'],tap['logit'],net.detail.source.half(),target[0].cuda().permute(0,3,1,2),
                          torch.tensor(valid,device='cuda')))
    train=[j for j in range(200) if j%100<60 and cache[j][4][2].any()]
    order=np.concatenate([rng.permutation(train) for _ in range(10)])
    np.save(dst/'order.npy',order)
    def predict(i,low):
        feat,logit,source,gt,mask=cache[i]
        branch.source=source.float()
        if low:branch.source=F.interpolate(F.avg_pool2d(branch.source,8),scale_factor=8,mode='bilinear',align_corners=False)
        with torch.autocast('cuda',torch.bfloat16):
            rgb=branch(None,(feat,),logit).float().sigmoid()
        return rgb,gt.float()/255,mask
    results={}
    for mode,m,low in [('random',0,False),('aligned',2,False),('aligned_low',2,True)]:
        branch.load_state_dict(init)
        opt=torch.optim.AdamW(branch.parameters(),lr=.0005,fused=True)
        curve=[]
        for i in order:
            rgb,gt,mask=predict(i,low)
            e=(rgb-gt)[0]
            residual=e.diff(dim=2).abs().mean(0)+.2*e[:,:,:-1].abs().mean(0)
            loss=(residual*mask[m]).sum()/mask[m].sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(branch.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            curve.append(loss.item())
        np.save(dst/(mode+'.npy'),curve)
        torch.save(branch.state_dict(),dst/(mode+'.pt'))
        results[mode]=[p.clone() for p in branch.parameters()]
    for name,offset in [('straight',0),('turn',100)]:
        rows=[]
        movie=write_video(dst,name,'1440x720')
        with torch.no_grad():
            for t in range(100):
                i=t+offset
                feat,logit,source,gt,mask=cache[i]
                items=[gt.float()/255,source.float()*.5+.5,logit.float().sigmoid()]
                for mode,params in results.items():
                    for p,q in zip(branch.parameters(),params):p.copy_(q)
                    items.append(predict(i,mode=='aligned_low')[0])
                im=torch.cat(items)*255
                dx=im.diff(dim=3)
                err=(dx-dx[0]).abs().mean(1)
                signed=dx.mean(1)*dx[0].mean(0).sign()
                mae=(im-im[0]).abs().mean(1)
                vals=torch.stack([torch.ones_like(err),err,signed,dx.abs().mean(1),mae[:,:,:-1]],1)
                stats=(mask[1:].float().flatten(1)@vals.flatten(2).flatten(0,1).T).view(3,6,5)
                rows.append((stats.cpu().numpy(),mae.mean((1,2)).cpu().numpy()))
                canvas=Image.new('RGB',(1440,720))
                l=740 if name=='straight' else 0
                for j,label in enumerate(['CARLA','Projection','Initial','Random edges','Aligned edges','Aligned low-pass']):
                    pos=j%3*480,j//3*360
                    canvas.paste(Image.fromarray(rgb8(items[j])[140:500,l:l+480]),pos)
                    ImageDraw.Draw(canvas).text((pos[0]+5,pos[1]+5),str(t)+' '+label,stroke_width=2,stroke_fill='black')
                if t in (41,70,85):canvas.save(dst/f'{name}{t}.png')
                movie.stdin.write(canvas.tobytes())
        movie.stdin.close()
        assert movie.wait()==0
        scores,errors=map(np.stack,zip(*rows))
        np.savez(dst/(name+'.npz'),scores=scores,mae=errors)
        s=scores[60:].sum(0,dtype=float)
        print(name,len(order),s[:,0,0],s[:,:,1:]/s[:,:,:1].clip(min=1),errors[60:].mean(0),flush=True)
    (dst/'hashes.json').write_text(json.dumps({p.name:sha(p) for p in [Path(__file__),*dst.glob('*.pt'),dst/'order.npy']}))

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
