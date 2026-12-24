"""Verify trajectory reuse, separate model inputs from supervision at the loader."""
from pathlib import Path
import hashlib,json
import numpy as np
import torch

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pair(event):return Path('runs/pair06'+('' if event=='straight' else '_'+event))

def index(extra,out):
    groups=read(Path('runs/visibility02/plan.json'))['groups']
    clips=[]
    rig=read(pair('straight')/'inputs.json')['rig']
    for group,events in groups.items():
        if group=='fence':continue
        for event in events:
            d=pair(event)
            manifest=read(d/'manifest.json')
            source=Path(manifest['source'])
            original=read(d/'review.json')
            inputs=read(d/'inputs.json')
            assert sha(d/'inputs.json')==read(d/'audit.json')['inputs']
            assert inputs['rig']==rig
            ref=read(source.parent/'rig.json')
            geometry=[]
            for t,item in enumerate(inputs['frames']):
                p=Path(item['geometry'])
                assert sha(p)==manifest['frames'][t]['geometry']
                assert sha(Path(item['sr']))==item['sr_sha']
                geometry.append(read(source/f'{t:03}.json'))
            for v in range(10 if extra else 1):
                src=extra/f'{v:02}_{event}' if v else source
                sensors=read(src.parent/'rig.json')
                assert sensors['rig']==rig and sensors['base']==ref['base']
                for k,m in ref['sensors'].items():
                    if k.startswith('witness'):continue
                    np.testing.assert_allclose(m[0],sensors['sensors'][k][0],atol=1e-6)
                    for attr in ('fov','image_size_x','image_size_y'):
                        assert m[1][attr]==sensors['sensors'][k][1][attr]
                frames=[]
                signals=[]
                for t,reference in enumerate(geometry):
                    path=src/f'{t:03}.json'
                    frame=read(path)
                    np.testing.assert_allclose(frame['poses'],reference['poses'],rtol=0,atol=.0001)
                    assert frame['ids']==reference['ids']
                    assert max(abs(x-frame['ns']) for x in frame['exposure_ns'])<1000
                    if t:
                        assert frame['frame']==last['frame']+1 and abs(frame['ns']-last['ns']-10**8)<1000
                    last=frame
                    digests={k:sha(src/f'{t:03}_{k}') for k in ['gt.npy','fish.npy','optical2.json','ego2.json']}
                    if not v:
                        for k in ['gt','fish']:assert digests[k+'.npy']==original[t][k]
                    for k in ['optical2','ego2']:
                        assert read(src/f'{t:03}_{k}.json')['frame']==frame['frame']
                    sig=read(src/f'{t:03}_ego2.json')
                    assert sig['valid']==[v is not None for v in sig['state']]
                    signals.append([float(x or 0) for x in sig['state']]+sig['valid'])
                    frames.append([frame['frame'],frame['ns'],sha(path),digests])
                clips.append(dict(signals=signals,event=event,group=group,variant=v,source=str(src),frames=frames,
                    geometry=sha(d/'manifest.json'),rig=sha(src.parent/'rig.json')))
    (out/'fit.json').write_text(json.dumps(clips))
    return clips,rig

def model_input(src,geometry,t,signal):
    rgb=np.load(src/f'{t:03}_fish.npy',allow_pickle=False)
    assert rgb.shape==(4,640,640,3) and rgb.dtype==np.uint8
    ego=np.array(signal,'f4')
    with np.load(geometry/f'{t:03}.npz',allow_pickle=False) as g:
        return (rgb,g['z'],g['normal'][...,:3],g['semantic'].astype('u1'),
                g['instance'].astype('i4'),g['backward'],g['attributes'],ego)

def supervision(src,group,t,regions):
    gt=np.load(src/f'{t:03}_gt.npy')
    assert gt.shape==(720,1280,3) and gt.dtype==np.uint8
    labels=read(src/f'{t:03}_optical2.json')['actors']
    with np.load(Path('runs/visibility02')/group/f'{t:03}.npz') as f:
        instance=f['target']
        line=f['semantic']==24
        # The segmentation includes transparent gaps in the yellow dash decal.
        r,g,b=gt.astype('i2').transpose(2,0,1)
        line &= (r>100)&(g>75)&(g-b>45)
    # Disjoint bit fields encode visible aperture, valid state and emission.
    lamps=np.zeros_like(instance,dtype='i2')
    for row in regions:
        a=row['actor']
        k='BLR'.index(row['channel'])
        states=labels[a]['state']
        state=states[k]
        if k and states[1]!=states[2]:
            # During a hazard request conflicting optical evidence is unknown.
            request=read(src/f'{t:03}_labels.json')['request'][a]
            if request[1] and request[2]:state=None
        for part in row['regions']['target'].values():
            if part['status']!='visible':continue
            x,y,r,b=part['box']
            area=np.s_[int(y):int(np.ceil(b)),int(x):int(np.ceil(r))]
            bits=(1+(2 if state is not None else 0)+(4 if state else 0))<<(3*k)
            lamps[area]|=(instance[area]==a+1).astype('i2')*bits
    return gt,instance,line,lamps

class Clips:
    def __init__(self,clips,length=4):
        self.clips=clips
        self.length=length
        assert 100%length==0
        self.regions={}
        for e in {c['event'] for c in clips}:
            rows=read(Path('runs/light_eval01')/(e+'.json'))
            self.regions[e]=[[] for _ in range(100)]
            for r in rows:self.regions[e][r['t']].append(r)
    def __len__(self):return len(self.clips)*100//self.length
    def __getitem__(self,i):
        idx,t=divmod(i*self.length,100)
        clip=self.clips[idx]
        e=clip['event']
        src=Path(clip['source'])
        inputs,targets=[],[]
        for j in range(t,t+self.length):
            inputs.append(model_input(src,pair(e)/'input',j,clip['signals'][j]))
            targets.append(supervision(src,clip['group'],j,self.regions[e][j]))
        def stack(seq):return tuple(torch.from_numpy(np.stack(x)) for x in zip(*seq))
        return stack(inputs),stack(targets)

def to_device(batch):
    rgb,z,n,c,k,m,a,ego=[x.cuda(non_blocking=True) for x in batch]
    return (rgb.permute(0,1,4,2,3)/127.5-1,z,n.permute(0,3,1,2).float(),c,k,
            m.permute(0,3,1,2).float(),a.permute(0,3,1,2),ego)
