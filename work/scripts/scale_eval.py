"""Check RGB feature alignment or replay a locked model on held-out scenes."""
from g3_controlled_v2 import *
import sys
key=sys.argv[1]
out=ROOT/'runs'/('scale_'+key+('_eval' if key!='cache' else ''))
out.mkdir(exist_ok=False)
data=ROOT/'data/carla/g3_scale'
reports=ROOT/'reports/g3_scale'
freeze=json.loads((reports/'freeze.json').read_text())
raw=(data/'manifest.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()==freeze['manifest']
manifest=json.loads(raw)
starts=[0,14,28,42,50]
torch.manual_seed(1234)
model,bundle,cfg,meta=load_model()
old,info=setup(model,next(x for x in CONFIG['arms'] if x['name']=='six'))
del old
model.eval()
report={'weights':meta['output_sha256'],'scenes':{}}
def inputs(rows):
    return [{k:{v:r[k][v] for v in VIEWS} for k in ('files','sha256')} for r in rows]
def join(w):
    return np.concatenate([*w[:-1],w[-1][-8:]])
def region(pred,gt,mask):
    if not mask.any():return None
    return float(np.abs(pred.astype(np.float32)-gt)[mask].mean()/255)
def score(pred,gt,ids,q):
    d=metrics(pred,gt)
    delta=np.abs(np.diff(pred.astype(np.float32)-gt,axis=0)).mean((1,2,3))/255
    inside=np.ones(63,bool);inside[[13,27,41,55]]=False
    d.update(within=float(delta[inside].mean()),boundary=float(delta[~inside].mean()),
             change=float(np.abs(np.diff(pred.astype(np.float32),axis=0)).mean()/255),
             gt_change=float(np.abs(np.diff(gt.astype(np.float32),axis=0)).mean()/255))
    d['ego']=region(pred,gt,ids==q['hero'])
    d['other']=region(pred,gt,(ids!=q['hero'])&(ids!=0))
    # Equal object-frame weights, difference of tracked mean colours and contour contrast.
    rgb_error=[];contour=[];tracks={};jitter=[]
    for i,v in q['traffic']:
        mask=ids[i]==v
        error=pred[i][mask].mean(0)-gt[i][mask].mean(0)
        rgb_error.append(abs(error).mean()/255)
        if (i-1,v) in tracks:jitter.append(abs(error-tracks[i-1,v]).mean()/255)
        tracks[i,v]=error
        edge=mask[:,1:]!=mask[:,:-1]
        if edge.any():
            def contrast(x):return abs(np.diff(x[i].astype(np.float32),axis=1)[edge]).mean()
            contour.append(float(abs(contrast(pred)-contrast(gt))/255))
    for k,vals in [('object_color',rgb_error),('object_jitter',jitter),('edge_gap',contour)]:
        d[k]=float(np.mean(vals)) if vals else None
    d['objects']=len(rgb_error)
    return d
if key=='cache':
    encoded,_=cached_dataset(model,bundle,[data])
    assert len(encoded)==200
    for j,(name,scene) in enumerate(encoded.items()):
        assert scene['split']!='test'
        if j%10==0:
            rows=[r for r in manifest['frames'] if r['scene']==name]
            for i in [starts[j//10%4],50]:
                online=encode_inputs(model,bundle,data,inputs(rows),i,i+14)
                ref,_=window(scene,i)
                assert all(torch.equal(v,ref[k].cpu()) for k,v in online.items())
            report['scenes'][name]='PASS'
else:
    if key=='last':
        t=json.loads((ROOT/'runs/scale_large/result.json').read_text())
        spec=dict(path='runs/scale_large/last_adapter.pt',hash=t['last_adapter_sha256'])
    else:spec=json.loads((reports/'lock.json').read_text())['models'][key]
    report['adapter']=restore_adapter(model,ROOT/spec['path'])
    assert report['adapter']==spec['hash']
    donor=inputs([r for r in MANIFEST['frames'] if r['scene']=='train0'])
    wrong={i:sample_six(model,bundle,DATA,donor,i) for i in starts}
    np.savez_compressed(out/'wrong.npz',windows=list(wrong.values()))
    for name,split,*_ in manifest['scene_specs']:
        if split!='test':continue
        rows=[r for r in manifest['frames'] if r['scene']==name]
        clean=inputs(rows)
        w=[sample_six(model,bundle,data,clean,i) for i in starts]
        repeat=[sample_six(model,bundle,data,clean,i,'front_repeat') for i in starts]
        np.savez_compressed(out/(name+'.npz'),windows=w,repeat=repeat)
        gt=load_rgb(data,rows,'follow')
        q=json.loads((data/name/'qc.json').read_text())
        ids=np.load(data/name/'instances.npz')['ids'][:,6].repeat(2,1).repeat(2,2)
        mask=np.zeros_like(ids,dtype=bool)
        for i,v in q['events']:mask[i]|=ids[i]==v
        pred=join(w);rep=join(repeat)
        d=score(pred,gt,ids,q)
        d.update(repeat_mae=metrics(rep,gt)['mae'],wrong_mae=metrics(join(list(wrong.values())),gt)['mae'],
                 event=region(pred,gt,mask),repeat_event=region(rep,gt,mask),events=len(q['events']))
        report['scenes'][name]=d
    assert len(report['scenes'])==20
report['status']='PASS'
(out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
