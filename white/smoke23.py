"""Bounded four-clip I/O, backpropagation and full replay benchmark."""
import sys,time,torch
from pathlib import Path
from multi_train import loader,model,evaluate,supervised,save,read,to_device,SEED,structure
out=Path(sys.argv[1])
torch.manual_seed(SEED)
torch.set_num_threads(2)
clips=[]
for dst in sorted(Path('runs/s23/pairs').glob('trial*')):
    src=Path(read(dst/'manifest.json')['source'])
    rig=read(src.parent/'rig.json')['rig']
    signals=[]
    for t in range(100):
        s=read(src/f'{t:03}_ego2.json')
        signals.append([float(v or 0) for v in s['state']]+s['valid'])
    clips.append(dict(name=src.name,src=str(src),dst=str(dst),signals=signals))
assert len(clips)==4
net=model(rig,'full',int(sys.argv[2]) if len(sys.argv)>2 else 32)
opt=torch.optim.AdamW(net.parameters(),lr=3e-5,fused=True)
batches=loader(clips,2)
times=[]
for i,(_,inp,target) in enumerate(batches):
    if i%25>=5:continue
    start=time.monotonic()
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',torch.bfloat16):
        pred=net(to_device(inp))
    loss=supervised(pred,target[:4],target[4])[0]+.1*structure(pred[0],target[0],target[4])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    torch.cuda.synchronize()
    times.append(time.monotonic()-start)
start=time.monotonic()
scores=evaluate(net,clips,batches)
save(out/'bench.json',dict(parameters=sum(p.numel() for p in net.parameters()),times=times,replay_seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),scores=scores))
