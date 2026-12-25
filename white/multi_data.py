"""Index immutable clip sources, supervised labels and disposable geometry separately."""
from pathlib import Path
import numpy as np
import torch
from fit_data import read,sha,model_input,supervision

PAIRS={'avenue':'avenue_left','cross':'cross_right'}


def index(root,expanded=False,base_root=None):
    clips=[]
    rig=None
    folders=[root] if base_root is None else [base_root,root]
    if base_root is not None:
        assert expanded
    for path in (p for folder in folders for p in sorted(folder.glob('*/audit.json'))):
        dst=path.parent
        audit=read(path)
        assert sha(dst/'manifest.json')==audit['manifest']
        assert sha(dst/'inputs.json')==audit['inputs']
        frames=read(dst/'manifest.json')
        masks=read(dst/'supervision.json')
        src=Path(frames['source'])
        info=read(src.parent/'rig.json')
        if base_root is not None:
            assert len(frames['frames'])==len(masks)==100
            assert info['map'] in ('Town01','Town02','Town03','Town04','Town05')
            if dst.parent==root:assert info['split']=='train'
        if not rig:rig=info['rig']
        assert rig==info['rig']
        assert info['split']==('validation' if info['map']=='Town05' else 'train')
        signals=[]
        for t,f in enumerate(frames['frames']):
            assert sha(dst/'input'/f'{t:03}.npz')==f['geometry']
            assert sha(dst/f'{t:03}.npz')==masks[t]['mask']
            signal=read(src/f'{t:03}_ego2.json')
            assert signal['frame']==f['frame']
            signals.append([float(a or 0) for a in signal['state']]+signal['valid'])
        clips.append(dict(name=dst.name,map=info['map'],split=info['split'],src=str(src),
                          dst=str(dst),audit=sha(path),labels=sha(dst/'supervision.json'),
                          times=[[r['frame'],r['ns']] for r in frames['frames']],signals=signals))
    expected=(410,400) if base_root is not None else ((110,100) if expanded else (12,10))
    assert (len(clips),sum(c['split']=='train' for c in clips))==expected
    if expanded:
        for clip in clips:
            base,_,factor=clip['name'].partition('_')
            if factor in ('left','right','brake') and clip['split']=='train':
                clip['paired_with']=base
    names={c['name']:c for c in clips}
    assert len(names)==len(clips)
    compare=dict(PAIRS)
    compare.update({c['paired_with']:c['name'] for c in clips if 'paired_with' in c})
    for base,lit in compare.items():
        a,b=names[base],names[lit]
        assert a['map']==b['map'] and a['split']==b['split']=='train'
        for t in range(100):
            x,y=[read(Path(c['src'])/f'{t:03}.json') for c in (a,b)]
            np.testing.assert_allclose(x['poses'],y['poses'],atol=.0001,rtol=0)
            assert x['ego_request']==y['ego_request']
    return clips,rig


class Windows:
    def __init__(self,clips):
        self.clips=clips
        self.regions=[read(Path(c['dst'])/'supervision.json') for c in clips]
        names=[c['name'] for c in clips]
        self.partner={names.index(a):names.index(b) for a,b in PAIRS.items() if a in names and b in names}
        self.partner.update({names.index(c['paired_with']):i for i,c in enumerate(clips)
                             if c.get('paired_with') in names})

    def __len__(self):return 25*len(self.clips)

    def __getitem__(self,i):
        # Each epoch covers every frame once. Half of paired route windows use
        # two matched 2-frame sequences; never carry history across them.
        epoch,i=divmod(i,len(self))
        j,t=divmod(i,25)
        frames=[(j,4*t+k) for k in range(4)]
        paired=False
        for a,b in self.partner.items():
            if j in (a,b) and epoch>0 and (epoch+t)%2==0:
                start=4*t+2*(j==b)
                frames=[(clip,s) for clip in (a,b) for s in (start,start+1)]
                paired=True
        inputs,targets=[],[]
        for clip,s in frames:
            c=self.clips[clip]
            src,dst=Path(c['src']),Path(c['dst'])
            inputs.append(model_input(src,dst/'input',s,c['signals'][s]))
            labels=self.regions[clip][s]['labels']
            # Absolute path selects this clip's target-only mask directory.
            target=supervision(src,dst.resolve(),s,labels)
            with np.load(dst/f'{s:03}.npz') as data:
                targets.append((*target,data['semantic']))
        def stack(xs):return tuple(torch.from_numpy(np.stack(a)) for a in zip(*xs))
        return paired,stack(inputs),stack(targets)
