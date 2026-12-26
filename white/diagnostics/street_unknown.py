"""Withhold unresolved vertical clutter after occlusion, before any model exposure."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from diagnostics.real24_camera import local,read,save,sha
from diagnostics.street_scene import FIRST
from scenery import PALETTE


def withhold(data):
    # In this survey ONLY, 8 below FIRST is the label of the coarse vertical
    # fallback, with no confirmed wall. Never apply this rule to a CARLA map.
    ids=data['instance']
    mask=(data['semantic']==8)&(ids<FIRST)
    assert np.array_equal(mask,(ids>=FIRST//2)&(ids<FIRST))
    for field in data.values():
        field[mask]=0
    return mask


def prepare(source,out):
    from pair import save_geometry
    meta=read(source/'sealed.json')
    assert meta['static']==sha(source/'static.json') and meta['paint']
    assert meta['causal'] and meta['lights']=='unknown'
    files=meta['files'].copy()
    sources=meta['sources'].copy()
    assert all(sha(Path(p))==digest for p,digest in sources.items())
    sources[str(Path(__file__))]=sha(Path(__file__))
    for name,digest in files.items():
        assert sha(source/name)==digest
        if not name.endswith('.npz'):
            (out/name).hardlink_to(source/name)
    rows=[]
    for t,counts in enumerate(meta['counts']):
        name=f'{t:03}.npz'
        with np.load(source/name) as f:
            fields=dict(f)
        # Class-specific namespaces ensure no retained surface can have
        # inherited motion from a withheld ID on the previous frame.
        mask=withhold(fields)
        c=fields['semantic']
        a=fields['attributes']
        valid=c>0
        assert np.array_equal(valid,fields['z']>0)
        assert not (mask&valid).any()
        assert not (c==8).any()
        save_geometry(out/name,True,**fields)
        files[name]=sha(out/name)
        rows.append(dict(counts,valid=int(valid.sum()),history=int(((a[:,:,3]&2)>0).sum()),
                         coarse=counts['coarse']-int(mask.sum()),withheld=int(mask.sum())))
        if t%10==0 or t==len(meta['counts'])-1:
            picture=PALETTE[c].copy()
            picture[a[:,:,1]>0]=255
            Image.fromarray(picture).save(out/f'{t:03}_sr.png')
    save(out/'sealed.json',dict(meta,files=files,counts=rows,sources=sources,prior=sha(source/'sealed.json'),
          withholding='Unverified vertical fallback occludes, then leaves all six buffers unknown.'))
    print('frames, withheld pixels',len(rows),sum(r['withheld'] for r in rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('out')
    args=parser.parse_args()
    prepare(local(args.source),local(args.out))
