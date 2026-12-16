"""Frozen features check and post-selection paired evaluation."""
import argparse
from g3_controlled_v2 import *
p=argparse.ArgumentParser()
p.add_argument('key')
key=p.parse_args().key
out=ROOT/'runs'/('growth_'+key)
out.mkdir(exist_ok=False)
frozen=json.loads((ROOT/'reports/g3_growth/data.json').read_text())
assert frozen['status']=='PASS'
for folder,h in frozen['manifests'].items():
    assert hashlib.sha256((ROOT/folder/'manifest.json').read_bytes()).hexdigest()==h
new=ROOT/'data/carla/g3_growth'
manifest=json.loads((new/'manifest.json').read_text())
starts=[0,14,28,42,50]
torch.manual_seed(1234)
model,bundle,cfg,meta=load_model()
old,info=setup(model,next(x for x in CONFIG['arms'] if x['name']=='six'))
del old
model.eval()
report={'weights':meta['output_sha256'],'scenes':{}}
if key=='cache':
    encoded,_=cached_dataset(model,bundle,[new])
    assert len(encoded)==22
    for name,data in encoded.items():
        rows=[r for r in manifest['frames'] if r['scene']==name]
        # Rotate interior windows across scenes; always check the straddling tail.
        for i in [starts[len(report['scenes'])%4],50]:
            online=encode_inputs(model,bundle,new,rows,i,i+14)
            ref,_=window(data,i)
            assert all(torch.equal(v,ref[k].cpu()) for k,v in online.items())
        report['scenes'][name]=[starts[len(report['scenes'])%4],50]
else:
    lock=json.loads((ROOT/'reports/g3_growth/lock.json').read_text())
    spec=lock['models'][key]
    report['adapter']=restore_adapter(model,ROOT/spec['path'])
    assert report['adapter']==spec['hash']
    def inputs(rows):
        return [{k:{v:r[k][v] for v in VIEWS} for k in ('files','sha256')} for r in rows]
    donor=inputs([r for r in MANIFEST['frames'] if r['scene']=='train0'])
    wrong={i:sample_six(model,bundle,DATA,donor,i) for i in (0,50)}
    for root,m in [(DATA,MANIFEST),(new,manifest)]:
        for name,split,*_ in m['scene_specs']:
            if split=='train':continue
            rows=[r for r in m['frames'] if r['scene']==name]
            clean=inputs(rows)
            raw=[sample_six(model,bundle,root,clean,i) for i in starts]
            repeated=[sample_six(model,bundle,root,clean,i,'front_repeat') for i in (0,50)]
            pred=np.concatenate(raw[:-1]+[raw[-1][-8:]])
            gt=load_rgb(root,rows,'follow')
            np.savez_compressed(out/(name+'.npz'),windows=raw,repeat=repeated)
            score=metrics(pred,gt)
            delta=np.abs(np.diff(pred.astype(float)-gt,axis=0)).mean((1,2,3))/255
            mask=np.ones(63,bool);mask[[13,27,41,55]]=False
            score.update(within=float(delta[mask].mean()),boundary=float(delta[~mask].mean()),split=split)
            score['checks']=[{k:metrics(v,gt[i:i+14])['mae'] for k,v in
                              [('six',raw[j]),('repeat',repeated[j]),('wrong',wrong[i])]}
                             for i,j in [(0,0),(50,-1)]]
            report['scenes'][name]=score
    np.savez_compressed(out/'wrong.npz',windows=list(wrong.values()))
    assert len(report['scenes'])==10
report['status']='PASS'
(out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
