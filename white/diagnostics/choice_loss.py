"""Offline ambiguity counterexample on recorded RGB. No model or optimizer."""
import sys,json,subprocess
from pathlib import Path
import torch
import torch.nn.functional as F
from multi_train import supervised,structure,loader,read,sha,to_device


if __name__ == "__main__":
    root=Path(sys.argv[1])
    torch.set_num_threads(2)
    cfg=Path('runs/s23train/config.json')
    clips=[c for c in read(cfg)['clips'] if c['name'] in ('city','cross','valcurve','m5r02','validation')]
    assert len(clips)==5
    paths=[cfg,*[Path('white',p+'.py') for p in ('multi_train','multi_data','fit','fit_data','temporal','gen_trial')]]
    def write(name,content):
        with (root/name).open("x") as f:json.dump(content,f,allow_nan=False,indent=1)
    write('sources.json',dict(sha={str(p):sha(p) for p in paths},torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),base=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        data=sha(Path('runs/depth_choice01/config.json'))))
    @torch.inference_mode()
    def inspect():
        y,x=torch.meshgrid(torch.arange(720,device='cuda'),torch.arange(1280,device='cuda'),indexing='ij')
        xy=torch.stack([(x+.5)/640-1,(y+.5)/360-1])[None]
        aux=torch.zeros((4,9,720,1280),device='cuda')
        for j,(pair,inputs,targets) in enumerate(loader(clips,2)):
            assert not pair
            c=clips[j//25]
            t=j%25
            if not t:rows=[]
            _,_,_,_,_,motion,attr,_=to_device(inputs)
            grid=(xy+motion/xy.new_tensor([640,360])[None,:,None,None]).permute(0,2,3,1)
            valid=(attr[:,3]&2)>0
            gt,inst,line,bits,sem=[v.cuda() for v in targets]
            # No vehicle, marking or lamp pixels inside the changed region.
            clean=(inst==0)&(line==0)&(bits==0)
            def interior(k):
                a=clean&(sem==k)
                return (F.avg_pool2d(a[:,None].float(),9,1,4)[:,0]>.99999)
            mask=interior(3)|interior(9)
            alt=torch.where(mask[...,None],gt.roll(4,2),gt)
            A=gt.permute(0,3,1,2)/255.
            B=alt.permute(0,3,1,2)/255.
            M=(A+B)*.5
            def evaluate(pred,label):
                v=supervised((pred,aux,None,grid,valid),[label,inst,line,bits],sem)
                local=structure(pred,label,sem)
                return torch.stack([v[0]+.1*local,v[0],v[1],v[3],v[-1],local])
            losses=torch.stack([evaluate(p,l) for p in (A,B,M) for l in (gt,alt)]).reshape(3,2,-1)
            risk=losses.mean(1)
            assert torch.isfinite(risk).all() and torch.amax((risk[:,1:5]-risk[:1,1:5]).abs())<2e-6
            assert losses[0,0,0] < losses[2,0,0] and losses[1,1,0]<losses[2,1,0]
            # Compare changes relative to the true, matching (image, label) risks.
            baseline=(losses[0,0]+losses[1,1])*.5
            rows.append(dict(start=4*t,sites=mask.sum().item(),excess=(risk-baseline).tolist(),
                             known=baseline.tolist(),risks=risk.tolist()))
            if t==24:
                write(c['name']+'.json',dict(keys=['total','fit','mae','gradient','temporal','local'],order=['A','B','mean'],windows=rows))
                print(c['name'],len(rows),flush=True)
        assert j==124
        print("PASS",torch.cuda.max_memory_allocated())
    inspect()
