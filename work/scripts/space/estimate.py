"""Synchronous Pi3X, no world trajectory input. Single-frame camera baselines only."""
import random
import time
from common import (np,sys,BASE,ROOT,N,cv,camera,frame,file_at,freeze,isolate,digest,meta)
from paired_depth import geometry
from realityview.preprocessing import pi3x


def load():
    import torch
    from safetensors.torch import load_file
    from pi3.models.pi3x import Pi3X
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    model_dir = ROOT/'data/models/pi3x'
    weights = meta(model_dir/'verified.json')
    for item in weights:
        assert item['sha256']==digest(model_dir/item['file'])
    model = Pi3X(**meta(model_dir/'config.json'))
    model.load_state_dict(load_file(model_dir/'model.safetensors'),strict=True)
    return model.eval().requires_grad_(False).cuda(),weights


def infer(model,rgb,poses,intr):
    z,c,k = pi3x.predict(model,rgb,poses,intr)
    np.testing.assert_allclose(k,intr,atol=.0001,rtol=1e-5)
    assert np.isfinite(z).all() and np.isfinite(c).all()
    return dict(z=z.astype('f2'),confidence=c.astype('f2'))


def run():
    import torch
    isolate()
    assert not any((BASE/n).exists() for n in ('study','distance','product'))
    start = time.monotonic()
    rig = camera()
    model,weights = load()
    maps,mounts = geometry(rig,2)
    intr = np.stack([m['k'] for m in maps])
    for t in range(N):
        rgb = []
        im = frame(t)
        for m in maps:
            a = cv.remap(im[m['c']],m['uv'],None,cv.INTER_LINEAR)
            a[~m['valid']] = 0
            rgb.append(a[:,:,::-1].copy())
        dest = file_at(BASE/'depth',t)
        assert not dest.exists()
        np.savez(dest,**infer(model,rgb,mounts,intr))
    torch.cuda.synchronize()
    freeze(BASE/'depth',weights=weights,seed=0,lookahead=0,pose='static only',torch=torch.__version__,
           pi3x=digest(ROOT/'upstream/driverender_161/realityview/preprocessing/pi3x.py'),
           peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
           elapsed=time.monotonic()-start,units='tangent optical axis metres')
    print('independent simultaneous metric depth complete')


if __name__=='__main__':
    run()
