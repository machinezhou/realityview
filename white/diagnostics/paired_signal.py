"""Check paired turn-signal response on preselected, uncompressed Town05 replay frames."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from collect24 import digest,read,write
from fit_data import supervision


def response(base,lit,mask):
    """Absolute RGB change and projection onto the actual signed change."""
    assert mask.any()
    gt,a,b=[v[mask] for v in np.split(lit.astype('f8')-base,3,axis=1)]
    return [gt.size,*(float(np.abs(x).sum()) for x in [gt,a,b]),
            *(float(np.sum(x*gt)) for x in [gt,a,b])]


def audit(src,config,out):
    cfg=read(src/'config.json')
    assert digest(config)==cfg['config'][1]
    clips={c['name']:c for c in read(config)['clips'] if c['split']=='validation'}
    files={str(p):digest(p) for p in (Path(__file__),Path('white/fit_data.py'),src/'config.json')}
    result={}
    for name,suffix,channel in [('m5r00','_left',1),('m5r01','_right',2)]:
        pair=[name,name+suffix]
        subset=[clips[k] for k in pair]
        folders=[Path(c['src']) for c in subset]
        masks=[Path(c['dst']).resolve() for c in subset]
        regions=[read(p/'supervision.json') for p in masks]
        end=100
        for t in range(100):
            a,b=[read(p/f'{t:03}.json') for p in folders]
            np.testing.assert_allclose(a['poses'],b['poses'],atol=.0001,rtol=0)
            if a['ego_request']!=b['ego_request'] or subset[0]['signals'][t]!=subset[1]['signals'][t]:
                end=min(end,t)
        rows=[]
        preview=[]
        for step in [7,8,11,12,14,21,22]:
            paths=[src/f'{n}_{step:02}.npy' for n in pair]
            for p in paths:
                files[str(p)]=digest(p)
            frames=[np.load(p,mmap_mode='r') for p in paths]
            for j in range(4):
                t=step*4+j
                if t>=end:
                    continue
                images=[f[j] for f in frames]
                support=[]
                for i,p in enumerate(folders):
                    assert digest(masks[i]/'supervision.json')==subset[i]['labels']
                    assert digest(masks[i]/f'{t:03}.npz')==regions[i][t]['mask']
                    filename=p/f'{t:03}_optical2.json'
                    files[str(filename)]=digest(filename)
                    gt,instance,_,lamps=supervision(p,masks[i],t,regions[i][t]['labels'])
                    assert np.array_equal(gt,images[i][:,:1280])
                    bits=(lamps>>(channel*3))&7
                    support.append((instance==2)&(bits==3+4*i))
                valid=support[0]&support[1]
                if not valid.any():
                    continue
                values=response(*images,valid)
                rows.append(dict(frame=t,values=values))
                y,x=[int(x.mean()) for x in np.where(valid)]
                crop=np.vstack([np.hstack([im[y-16:y+16,x-42+dx:x+42+dx]
                                           for dx in (0,1280,2560)]) for im in images])
                if len(preview)<4:
                    preview.append(crop)
        if not rows:
            raise ValueError('No matched lamp pixels')
        count,truth,old,new,energy,p,q=np.sum([r['values'] for r in rows],0)
        assert energy>0
        result[name]=dict(frames=rows,stop_exclusive=end,sites=int(count/3),
             absolute_rgb_change=[truth/count,old/count,new/count],signed_gain=[p/energy,q/energy])
        grid=Image.fromarray(np.vstack(preview))
        grid.resize((grid.width*4,grid.height*4),Image.Resampling.NEAREST).save(out/(name+'.png'))
    write(out/'signals.json',dict(sources=files,results=result))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    opt=p.parse_args()
    audit(Path('runs/s24compare01'),Path('runs/m24train01/config.json'),opt.out)
