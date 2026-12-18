"""Paired seed replay. No Follow pixels or labels enter the generation call."""
import json
import sys
import time
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image
import torch
from anyview_smoke import camera, load_vae, sha, train, ROOT
from av32_train import config, attach, REPORT, RUN, plan
from anyview.pipe import load_pipeline

infer = train.infer_lib
VAL = ROOT/'data/carla/g3_scale'
KEYS = ['rgb','vehicles','ego_miss','temporal']
cv.setNumThreads(2)


def read(path):
    return json.loads(path.read_text())


class Replay:
    def __init__(self):
        self.record = read(RUN/'train.json')
        assert self.record['plan']==sha(REPORT/'plan.json')
        self.cfg = config()
        self.device = torch.device('cuda')
        self.vae = load_vae(self.cfg.tokenizer_path,self.device)
        self.pipe = load_pipeline(self.cfg,self.device)
        self.pipe.dit.requires_grad_(False)
        self.layers = [b.self_attn for b in self.pipe.dit.blocks[-2:]]
        self.base = [(a.q_proj,a.v_proj) for a in self.layers]
        self.params = attach(self.pipe.dit)
        self.lora = [(a.q_proj,a.v_proj) for a in self.layers]
        self.pipe.dit.to(dtype=torch.bfloat16).eval()

    @torch.no_grad()
    def predict(self,step,frames,cams):
        for a,(q,v) in zip(self.layers,self.lora if step else self.base):
            a.q_proj,a.v_proj = q,v
        if step:
            p = RUN/f'{step}.pt'
            assert sha(p)==self.record['adapters'][str(step)]
            state = torch.load(p,weights_only=True,map_location='cpu')
            assert state.keys()==self.params.keys()
            for key,value in state.items():
                self.params[key].copy_(value)
        pred,info = infer.generate_target_view(self.pipe,self.vae,self.cfg,frames,cams,
                    scale_factor=1/16,seed=0,num_steps=35,guidance=0.,device=self.device)
        assert torch.isfinite(pred).all() and list(pred.shape)==[41,3,384,576]
        return pred


def frames_for(rows,cam):
    result = []
    for r in rows:
        f = VAL/r['files'][cam]
        assert sha(f)==r['sha256'][cam]
        with Image.open(f) as im:
            result.append(np.array(im))
    return np.stack(result)


def get_input(m,n,route):
    rows = [r for r in m['frames'] if r['scene']==n][:41]
    assert route['split']=='val' and [r['index'] for r in rows]==list(range(41))
    assert all(r['split']=='val' and set(r['camera_frame_ids'].values())=={r['world_frame']} for r in rows)
    assert np.allclose(np.diff([r['timestamp'] for r in rows]),.1,atol=.0001)
    qc = VAL/n/'qc.json'
    assert sha(qc)==route['qc_sha']
    xyh = np.array(read(qc)['poses'][:41],float)
    ego = np.column_stack([xyh[:,:2]-xyh[0,:2],np.zeros(41),xyh[:,2]])
    K,W = {},{}
    for i,cam in enumerate(('follow','front')):
        K[i],W[i] = camera(next(v for v in m['rig'] if v[0]==cam),
                            m['follow_fov'] if i==0 else m['fov'],ego)
    cams = dict(intrinsics=K,world2cam=infer.reanchor_world2cam(W))
    return rows, frames_for(rows,'front'), cams


def metrics(pred,gt,ids,hero):
    a = np.stack([cv.resize(x,(384,256),interpolation=cv.INTER_AREA) for x in pred])
    d = np.abs(a.astype('f')-gt).mean(-1)
    labels = ids[:,6]
    ego = labels==hero
    traffic = (labels!=0)&~ego
    hidden = np.stack([traffic[i]&~np.isin(l,np.unique(ids[i,0])) for i,l in enumerate(labels)])
    def up(mask):
        return np.repeat(np.repeat(mask,2,axis=1),2,axis=2)
    def region(err,mask):
        return float(err[up(mask)].mean()) if mask.any() else None
    def delta(x):
        return np.diff(x.astype('f'),axis=0)
    err_t = np.abs(delta(a)-delta(gt)).mean(-1)
    # Moving image support, including relative motion of parked vehicles.
    moving = (labels[1:]!=labels[:-1])&(traffic[1:]|traffic[:-1])
    hit,total = 0,0
    for im,mask in zip(a,up(ego)):
        edge = cv.Canny(cv.cvtColor(im,cv.COLOR_RGB2GRAY),50,110)
        rim = cv.morphologyEx(mask.astype('uint8'),cv.MORPH_GRADIENT,np.ones((3,3),'uint8'))>0
        hit += int((rim&(cv.dilate(edge,np.ones((7,7),'uint8'))>0)).sum())
        total += int(rim.sum())
    assert total and traffic.any()
    return dict(rgb=float(d.mean()),vehicles=region(d,traffic),ego_miss=1-hit/total,
                temporal=float(err_t.mean()),ego_rgb=region(d,ego),hidden=region(d,hidden),
                moving=region(err_t,moving),amplitude_gap=abs(float(np.abs(delta(a)).mean()-np.abs(delta(gt)).mean())),
                vehicle_pixels=int(traffic.sum()),moving_pixels=int(moving.sum()))


def score(records,steps):
    values = np.array([[[s[str(k)][metric] for metric in KEYS] for s in records.values()] for k in steps])
    assert np.isfinite(values).all()
    means = values.mean(1)
    scores = (means/means[0]).mean(1)
    return {str(k):dict(mean=dict(zip(KEYS,row.tolist())),score=float(v)) for k,row,v in zip(steps,means,scores)}


def main(stage,out):
    assert stage in ('select','confirm')
    if stage=='select':
        steps = [0,100,250,500]
    else:
        steps = [0,read(REPORT/'select.json')['chosen']]
    assert sha(VAL/'manifest.json')==plan['val_manifest']
    m = read(VAL/'manifest.json')
    routes = read(ROOT/'reports/g3_scale/freeze.json')['routes']
    records = {}
    model = Replay()
    for n in plan[stage]:
        r = routes[n]
        rows,frames,cams = get_input(m,n,r)
        records[n] = {}
        dest = out/n
        dest.mkdir(exist_ok=True)
        for k in steps:
            path = dest/f'{k}.npy'
            if not path.exists():
                start = time.monotonic()
                pred = model.predict(k,frames,cams)
                arr = (pred.permute(0,2,3,1).numpy()*255.).round().astype('uint8')
                infer.save_video(pred,str(dest/f'{k}.mp4'),10)
                print(n,k,round(time.monotonic()-start,2),flush=True)
                np.save(path,arr)
        gt = frames_for(rows,'follow')
        labels = VAL/n/'instances.npz'
        assert sha(labels)==r['labels_sha']
        ids = np.load(labels)['ids'][:41]
        for k in steps:
            path = dest/f'{k}.npy'
            records[n][str(k)] = dict(**metrics(np.load(path),gt,ids,r['hero']),sha=sha(path))
    scores = score(records,steps)
    chosen = min(steps[1:],key=lambda k:scores[str(k)]['score'])
    result = dict(chosen=chosen,scores=scores,records=records,script=sha(Path(__file__)),
                  plan=sha(REPORT/'plan.json'),train=sha(RUN/'train.json'))
    with (REPORT/f'{stage}.json').open('x') as f:
        json.dump(result,f,indent=2)
        f.write('\n')
    print(scores,flush=True)


if __name__=='__main__':
    main(sys.argv[1],ROOT/'runs'/('av32_'+sys.argv[1]))
