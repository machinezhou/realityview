"""Two kinds of batches: chronological four frames, or two independent pairs."""
import itertools
from pathlib import Path
import numpy as np
import torch
from fit_data import read,sha,Clips,index


def prepare(out):
    clips,rig=index(None,out)
    extras=read(Path('runs/fit01/fit.json'))
    assert sha(Path('runs/fit01/fit.json'))==read(Path('runs/fit01/result.json'))['data']
    pairs=[]
    for v in range(1,10):
        group=[c for c in extras if c['group']=='straight' and c['variant']==v]
        states=[]
        for c in group:
            src=Path(c['source'])
            assert read(src.parent/'rig.json')['rig']==rig
            states.append(np.array([read(src/f'{t:03}_optical2.json')['actors'][1]['state']
                                    for t in range(100)],dtype=float))
        for i,j in itertools.combinations(range(len(group)),2):
            a,b=group[i],group[j]
            for t in range(100):
                if a['signals'][t-t%2:t-t%2+2]!=b['signals'][t-t%2:t-t%2+2]:continue
                for k in range(3):
                    x,y=states[i][t],states[j][t]
                    if not np.isfinite(x[k]+y[k]) or x[k]==y[k]:continue
                    # Check actual light requests too, so unknown other channels cannot confound.
                    records=[]
                    for c in (a,b):
                        src=Path(c['source'])
                        records.append([read(src/f'{u:03}_labels.json')['request'] for u in (t-t%2,t-t%2+1)])
                    diff=np.array(records[0])!=np.array(records[1])
                    diff[:,1,k]=False
                    if diff.any():continue
                    pairs.append((a,b,t-t%2,k))
    assert pairs
    used={}
    plan=[]
    for a,b,t,k in pairs:
        ids=[]
        for c in (a,b):
            src=Path(c['source'])
            for u in (t,t+1):
                frame=read(src/f'{u:03}.json')
                ref=read(Path(next(x['source'] for x in clips if x['event']==c['event']))/f'{u:03}.json')
                np.testing.assert_allclose(frame['poses'],ref['poses'],atol=.0001,rtol=0)
                assert sha(src/f'{u:03}.json')==c['frames'][u][2]
                for key,val in c['frames'][u][3].items():
                    assert sha(src/f'{u:03}_{key}')==val
            if str(src) not in used:
                used[str(src)]=len(clips)
                clips.append(c)
            ids.append(used[str(src)])
        plan.append([*ids,t,k])
    return clips,rig,[list(x) for x in sorted(set(tuple(r) for r in plan))]


class Screen:
    def __init__(self,clips,order):
        self.clips=clips
        self.regular=Clips(clips)
        self.short=Clips(clips,2)
        self.order=order

    def __len__(self):
        return len(self.order)

    def __getitem__(self,i):
        item=self.order[i]
        if len(item)==1:
            inp,target=self.regular[item[0]]
            c,t=divmod(item[0],25)
            name=self.clips[c]['group']
            sem=[]
            for j in range(4*t,4*t+4):
                with np.load(f'runs/visibility02/{name}/{j:03}.npz') as a:
                    sem.append(a['semantic'])
            return -1,inp,target,torch.from_numpy(np.stack(sem))
        a,b,t,k=item
        parts=[self.short[c*50+t//2] for c in (a,b)]
        inp,target=[tuple(torch.cat(u) for u in zip(*p)) for p in zip(*parts)]
        return k,inp,target,torch.empty(0)
