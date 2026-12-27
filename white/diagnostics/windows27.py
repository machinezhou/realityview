"""Random four-frame seek and map-switch benchmark, with mixed PNG/NPY supervision."""
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np
import torch

from collect24 import digest,read,write
from expand.windows import loader,order,Windows


def main(out,folder):
    torch.set_num_threads(2)
    path=folder/'catalog.json'
    assert read(folder/'sealed.json')['catalog']==digest(path)
    catalog=read(path)
    new=[c for c in catalog if 'input_sha' in c and c['split']=='train']
    old=[c for c in catalog if 'input_sha' not in c and c['split']=='train']
    items=[]
    for town in sorted(set(c['map'] for c in new)):
        rows=[c for c in new if c['map']==town][:6]
        items+=rows+[c for c in old if c['map']==town][:len(rows)]
    device=torch.cuda.is_available()
    seq=order(items,1)
    per_town=Counter()
    plan=[]
    for idx in seq:
        town=items[idx%len(seq)//25]['map']
        if per_town[town]<48:
            per_town[town]+=1
            plan.append(idx)
    frames=[]
    start=time.monotonic()
    prev=start
    batches=loader(items,path,2,plan)
    for idx,(pair,batch,targets) in zip(plan,batches,strict=True):
        spec=items[idx%len(seq)//25]
        assert batch[0].shape==(4,4,640,640,3) and targets[0].shape==(4,720,1280,3)
        assert targets[1].max()<=3 and batch[3].dtype==torch.float32
        assert batch[0].is_pinned()==device
        now=time.monotonic()
        frames.append([spec['map'],spec['name'],idx,pair,now-prev])
        prev=now
    del batches
    total=prev-start
    steady=[d for i,(*_,d) in enumerate(frames) if i and frames[i][0]==frames[i-1][0]]
    # Seek away and back. SR history warm-up must reproduce the full geometry exactly.
    ds=Windows(items,path)
    first=next(i for i,s in enumerate(items) if 'input_sha' in s)
    name=items[first]['name']
    with ds.reader as reader:
        reader.read(name,39)
        a=reader.read(name,40)
        reader.read(name,99)
        b=reader.read(name,40)
        require_equal=all(np.array_equal(x,y) for x,y in zip(a,b,strict=True))
        assert require_equal
    report=dict(catalog=digest(path),workers=2,windows=len(frames),seconds=total,mean=total/len(frames),
                steady=float(np.mean(steady)),seek_equal=require_equal,code=digest(Path(__file__)))
    print(report,flush=True)
    write(out/'windows.json',dict(**report,frames=frames))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
