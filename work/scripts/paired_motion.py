"""Run the frozen motion head on four synthetic lens sequences or their paired tangent views."""
import sys
from pathlib import Path

from paired_common import ROOT, OUT, N, RIG, meta, save, digest
from paired_depth import geometry, lens, tangent
from PIL import Image
import numpy as np


def prepare(kind):
    # Existing frozen AV2 adapter expects a stream of JPEGs. Keep the lens masters untouched.
    dest = OUT/('motion_'+kind)
    (dest/'images').mkdir(parents=True)
    inputs = meta(OUT/'inputs.json')
    count = 1 if kind=='lens' else 2
    names = list(RIG) if count==1 else [k+'_'+str(j) for k in RIG for j in range(count)]
    if count==2:
        maps,_ = geometry(dict(np.load(OUT/'poses.npz')),2)
    frames = []
    for t in range(N):
        assert digest(OUT/f'lenses/{t:03d}.npy')==inputs['frames'][t]
        hashes = []
        errors = []
        for c,name in enumerate(names):
            src = lens(t)[c][:,:,::-1] if count==1 else tangent(t,maps[c])
            f = dest/f'images/{t:03d}_{c}.jpg'
            Image.fromarray(src).save(f,quality=100,subsampling=0)
            with Image.open(f) as readback:
                errors.append(float(abs(np.asarray(readback).astype('int16')-src).mean()))
            hashes.append(digest(f))
        frames.append(dict(sha256=hashes,mae=errors))
    save(dest/'inputs.json',dict(camera_order=names,frames=frames,count=N,source=digest(OUT/'inputs.json'),
                                 wrapper=digest(Path(__file__)),quality=100,subsampling=0))


def predict(kind):
    # Set this process's input path only. Preserve the frozen predictor and its recorded digest.
    import motion_gmos
    motion_gmos.BASE = OUT/('motion_'+kind)
    assert meta(motion_gmos.BASE/'inputs.json')['source']==digest(OUT/'inputs.json')
    motion_gmos.run(ROOT/'runs'/('paired_masks_'+kind),2)


if __name__=='__main__':
    assert sys.argv[2] in ['lens','tangent']
    {'prepare':prepare,'predict':predict}[sys.argv[1]](sys.argv[2])
