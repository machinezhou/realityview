"""Same native ray table and Follow rasterizer for all synthetic arms."""
from common import (BASE, ROOT, CAM, N, SIZE, camera, isolate, np, rays, pixels, frame,
                    file_at, freeze, digest, meta, sys, save, cv)
from paired_depth import geometry
from surface import target_vectors, texture_score, render, map_to_native, native_depth


def setup(rig):
    v,valid = rays()
    np.testing.assert_allclose(pixels(v)[valid],np.argwhere(valid)[:,::-1],atol=.00025)
    unit = np.stack([v @ m[:3,:3].T for m in rig['mounts']])
    directions = target_vectors(unit,rig['mounts'][:,:3,3],rig['mid'])
    maps,mt = geometry(rig,2)
    index,factor = map_to_native(unit,[(m['c'],rot[:3,:3]) for m,rot in zip(maps,mt)],
                                maps[0]['k'],np.stack([valid]*4),(504,294))
    index[~np.stack([m['valid'] for m in maps]).ravel()[index]] = -1
    return directions,index,factor,np.maximum(0,v[...,2])


def run(arm):
    isolate()
    rig = camera()
    assert arm in ('native','matched','visual')
    truth = arm!='visual'
    if not truth:
        assert not (BASE/'distance').exists()
        ref = meta(BASE/'depth/frozen.json')
    folder = BASE/('study' if truth else 'depth')/arm
    folder.mkdir()
    (vec,offsets),idx,factor,cosine = setup(rig)
    print('tangent footprint', (idx>=0).sum(), flush=True)
    for t in range(N):
        if truth:
            r = np.load(BASE/f'distance/{t:03d}.npy')
            r[(r<=.25)|(r>120)] = 0
            if arm=='matched':
                r[idx<0] = 0
            q = (r>0).astype('f')
        else:
            path = file_at(BASE/'depth', t)
            assert digest(path)==ref['frames'][t]
            with np.load(path) as d:
                r,q = native_depth(d['z'],d['confidence'],idx,factor)
        img = frame(t)
        score = texture_score(img,r,q,cosine)
        rec = render(r,q,score,vec,offsets,rig['mid_k'],(480,832),keep_point=arm=='native')
        np.savez(file_at(folder,t),**rec)
    freeze(folder,arm=arm,lookahead=0,rig=digest(CAM/'rig.npz'),
           depth=None if truth else digest(BASE/'depth/frozen.json'))
    print(arm,'complete',flush=True)


if __name__=='__main__':
    run(sys.argv[1])
