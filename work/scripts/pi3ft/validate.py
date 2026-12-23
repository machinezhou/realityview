"""Rank all five heads on validation only. Reuse the frozen features per window."""
from copy import deepcopy
import csv, json
from train import SAVE, STEPS, verify_split
from depth_model import build, features, prediction, sample, torch, np, load_file
from core import ROOT,RUN,DATA,PAIRS,put,read,sha
DEST=RUN/'validation'
@torch.no_grad()
def main():
    assert not (ROOT/'private').exists()
    assert not any((DATA/'packs'/n).exists() for n in read(DATA/'manifest.json')['splits']['test'])
    scenes=verify_split('val')
    m=build()
    heads={0:m.point_head}
    checks=read(SAVE/'complete.json')['checkpoints']
    assert [s['step'] for s in checks]==list(STEPS)
    assert read(SAVE/'setup.json')['manifest']==sha(DATA/'manifest.json')
    for s in checks:
        f=SAVE/s['head']
        assert sha(f)==s['weights']
        head=deepcopy(m.point_head)
        head.load_state_dict(load_file(f),strict=True)
        heads[s['step']]=head
    stats={v:{n:np.zeros(4) for n in scenes} for v in heads}
    with (DEST/'windows.csv').open('x') as f:
        csvout=csv.writer(f)
        csvout.writerow(['scene','window','step','valid','absrel_sum','over20','over50'])
        for n in scenes:
            for i in range(len(PAIRS)):
                feat,metric,scale,z=features(m,sample(n,i))
                mask=z>0
                for v,head in heads.items():
                    pred=prediction(head,feat,metric,scale)[:len(z)]
                    err=(pred[mask]/z[mask]-1).abs()
                    assert torch.isfinite(err).all()
                    a=[err.numel(),float(err.sum(dtype=torch.float64)),int((err>.2).sum()),int((err>.5).sum())]
                    stats[v][n]+=a
                    csvout.writerow([n,i,v,*a])
            f.flush()
    scores={}
    for v,by_scene in stats.items():
        av=np.array([a[1:]/a[0] for name,a in by_scene.items() if not name.startswith('Town')])
        ca=np.array([a[1:]/a[0] for name,a in by_scene.items() if name.startswith('Town')])
        assert len(av)==7 and len(ca)==3
        scores[v]=dict(av2=av.mean(0).tolist(),carla=ca.mean(0).tolist(),
                       mean=np.concatenate([av,ca]).mean(0).tolist())
    best=min(STEPS,key=lambda s:(scores[s]['mean'][0],s))
    result=dict(metrics=['AbsRel','over20','over50'],selection='lowest equal-scene mean AbsRel among tuned heads, earlier on tie',
                scores=scores,selected=best,source=sha(SAVE/'complete.json'),windows=sha(DEST/'windows.csv'),test='NOT_RUN')
    put(DEST/'selection.json',result)
    print(json.dumps(result))
if __name__=='__main__':main()
