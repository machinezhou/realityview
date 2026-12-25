"""Frozen M. Resolution-only adapter for direction bins and native feature shape."""
from trace_inputs import *
from temporal import sample
from generator import Generator
from overfit import metrics
import types

class Adapter:
    def context(self,f,n):
        v=F.avg_pool2d(f,f.shape[-1]//40).view(n,4,self.width,-1).transpose(1,2).flatten(2).float()
        with torch.autocast("cuda",enabled=False):
            sums=v@self.directions
        bins=sums/self.counts.clamp_min(1)
        valid=(self.counts>0).expand(n,1,-1)
        if self.mode=='global':
            bins=valid*(sums.sum(2,keepdim=True)/self.counts.sum())
        env=torch.cat([bins,valid],1).reshape(n,self.width+1,8,32)
        env=torch.cat([env[:,:,:,-1:],env,env[:,:,:,:1]],3)
        return self.environment(sample(env,self.angular_grid.expand(n,-1,-1,-1)))

    def observe(self,fish,q,z,k):
        s=self.surround
        n=len(z)
        high=s.encoder[:2](fish.flatten(0,1))
        low=s.encoder[2:](high)
        coarse,weights,delta=s.aggregate(low,q,z[:,None,4::8,4::8])
        context=self.context(low,n)
        w=self.width
        coarse=torch.cat([coarse[:,:w],coarse[:,w:2*w]+context,coarse[:,2*w:]],1)
        if self.mode=='no_skip':
            return coarse,None
        if self.mode=='smooth':
            high=F.interpolate(F.avg_pool2d(high,2),scale_factor=2,mode='bilinear',align_corners=False)
        high=self.reduce(high).reshape(n,4,-1,*high.shape[-2:])
        # Reproject selected surface per view. Retain null mass and reject ID crossings.
        d=z[:,None,2::4,2::4]
        choices=torch.cat([d,d,d*.66,d.clamp(max=15)*.65],1)
        uv,ok=s.project_depth(choices,self.fine_rays)
        same=F.interpolate(k[:,None,4::8,4::8].float(),scale_factor=2)==k[:,None,2::4,2::4]
        w=weights.view(n,4,4,90,160)
        idx=w.argmax(2,keepdim=True)
        shift=delta.gather(2,idx[...,None].expand(-1,-1,-1,-1,-1,2))
        def expand(x):
            return x.repeat_interleave(2,3).repeat_interleave(2,4)
        pick=expand(idx)
        grid=(uv.gather(2,pick[...,None].expand(-1,-1,-1,-1,-1,2))+expand(shift)).squeeze(2)
        valid=ok.gather(2,pick).squeeze(2)&same&(d>0)&(grid.square().sum(-1)<1)
        mass=F.interpolate(w.sum(2),scale_factor=2)*valid
        detail=sum(sample(high[:,i],grid[:,i])*mass[:,i:i+1].to(high.dtype) for i in range(4))
        return coarse,detail

@torch.inference_mode()
def run(out):
    torch.set_num_threads(2)
    torch.manual_seed(4127)
    root=Path('runs/res_pair02')
    rec=read(root/'records.json')
    assert len(rec)==100
    net,cfg=load('m')
    clip=next(c for c in cfg['clips'] if c['name']=='valcurve')
    src=Path(clip['src'])
    tags=['native','large','down','up','original']
    hist=dict.fromkeys(tags)
    data={k:[] for k in tags}
    def adapt(on):
        cls=Adapter if on else Generator
        for m in ('observe','context'):setattr(net,m,types.MethodType(getattr(cls,m),net))
    def readfish(n,t):
        path=root/f'{t:03}_{n}.npy'
        assert sha(path)==rec[t][str(n)]
        return torch.from_numpy(np.load(path)).cuda().permute(0,3,1,2)/127.5-1
    for t in range(0,100,4):
        x=batch(clip,t,4)
        gt=torch.from_numpy(np.stack([np.load(src/f'{i:03}_gt.npy') for i in range(t,t+4)])).cuda().permute(0,3,1,2)/255
        sem=torch.from_numpy(np.stack([np.load(src/f'{i:03}_seg.npz')['semantic'] for i in range(t,t+4)])).cuda()
        wall=sem==3
        lo,hi=[torch.stack([readfish(n,i) for i in range(t,t+4)]) for n in (640,1280)]
        down=F.avg_pool2d(hi.flatten(0,1),2).reshape_as(lo)
        up=F.interpolate(lo.flatten(0,1),scale_factor=2,mode='bilinear',align_corners=False).reshape_as(hi)
        for k,fish in zip(tags,[lo,hi,down,up,x[0]]):
            adapt(k in ('large','up'))
            with torch.autocast('cuda',torch.bfloat16):
                pred,_,new,_,_=net((fish,*x[1:]),hist[k])
                if k=='native':
                    adapt(True)
                    test=net((fish,*x[1:]),hist[k])[0]
                    assert (test-pred).abs().max()*255<.01
            hist[k]=new
            a=metrics(pred,gt)
            d=gt.mean(1).diff(dim=2)*255
            y=pred.mean(1).diff(dim=2)*255
            mask=(d.abs()>20)&wall[:,:,1:]&wall[:,:,:-1]
            edge=(y*d.sign()*mask).sum((1,2))/(d.abs()*mask).sum((1,2)).clamp_min(1)
            data[k].extend(torch.cat([a,edge[:,None]],1).tolist())
            if k!='original':np.save(out/f'{k}_{t:03}.npy',pixels(pred*255))
    score={k:np.mean(v,axis=0).tolist() for k,v in data.items()}
    assert abs(score['original'][0]-read(Path('runs/m23train/result.json'))['best']['valcurve']['mae'])<.01
    (out/'result.json').write_text(json.dumps(dict(score=score,frames=data,weights=sha(Path('runs/m23train/best15.pt')),script=sha(Path(__file__)),config=sha(Path('runs/m23train/config.json')),records=sha(root/'records.json')),indent=1))
    print(score)
if __name__=='__main__':run(Path(sys.argv[1]))
