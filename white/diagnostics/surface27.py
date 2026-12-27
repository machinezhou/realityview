"""Local changes in brightness on independently tracked ground, after frozen replay."""
from pathlib import Path
import sys

import numpy as np

from diagnostics.real24_camera import local,read,save,sha


def triples(keys):
    # Each point must pass the original visibility, tracking and domain checks.
    index={tuple(k):i for i,k in enumerate(keys)}
    assert len(index)==len(keys)
    rows=[]
    for i,k in enumerate(keys):
        for shift in ([0,0,0,6,0],[0,0,0,0,6]):
            lo,hi=index.get(tuple(k-shift)),index.get(tuple(k+shift))
            if lo is not None and hi is not None:
                rows.append((lo,i,hi))
    return np.array(rows,dtype=int).reshape(-1,3)


def evaluate(keys,values):
    a,b,c=triples(keys).T
    # A linear ramp has zero response. A local light/dark stripe has a signed response.
    def response(rgb):
        y=rgb.astype('f8').mean(1)
        return y[b]-.5*(y[a]+y[c])
    delta={k:response(v) for k,v in values.items()}
    target=delta['held']
    stable=(abs(target)>=10)&(abs(delta['current']-target)<=5)
    def retained(d):
        return np.sign(target)*d>=.5*abs(target)
    def stats(valid):
        result=dict(count=int(valid.sum()),times=len(np.unique(keys[b[valid],0])))
        if valid.any():
            result['samples']={k:dict(hits=int((retained(v)&valid).sum()),
                signed=float(np.sum((np.sign(target)*v)[valid])/np.sum(abs(target[valid]))),
                mae=float(np.mean(abs((v-target)[valid])))) for k,v in delta.items()}
        return result
    return dict(total=len(a),strong=int((abs(target)>=10).sum()),stable=stats(stable),
                passed_fish=stats(stable&retained(delta['fish'])),
                front=stats(stable&(keys[b,2]==0)))


def run(replay,out):
    from diagnostics.side_motion import compare
    private=Path.cwd()/'private'
    manifest=local(out/'execution.json')
    assert read(manifest)['kind']=='setup' and read(replay/'execution.json')['exit_code']==0
    roots={sha(local(p)):p.parent for p in private.rglob('road08/sealed.json')}
    originals={}
    for path in private.rglob('model/config.json'):
        cfg=read(local(path))
        if (path.parent/'full.npy').exists():
            originals.setdefault((cfg.get('input_sha'),cfg.get('checkpoint')),path.parent)
    results=[]
    for j,checksum in enumerate(read(replay/'result.json')['records'],1):
        src=local(replay/f'sequence{j}')
        assert sha(src/'check.json')==checksum
        spec=read(src/'check.json')
        root=roots[spec['input']]
        parent=originals[spec['input'],spec['models'][0]]
        child=local(src/'continued')
        assert sha(src/'appearance.json')==spec['independent']
        assert sha(src/'samples.npz')==read(src/'appearance.json')['samples_sha']
        dst=out/src.name
        dst.mkdir()
        (dst/'execution.json').symlink_to(manifest)
        compare(root,parent,child,dst)
        assert read(dst/'motion.json')['weights']==spec['models']
        with np.load(src/'samples.npz') as f:
            keys=f['keys']
            colors={k:f[k] for k in f if k!='keys'}
        t,_,_,y,x=keys.T
        controls={}
        for mode in ('fixed','no_front','no_history'):
            path=local(child/(mode+'.npy'))
            controls[mode]=sha(path)
            colors[mode]=np.load(path,mmap_mode='r')[t,y,x]
        results.append(dict(appearance=spec['independent'],controls=controls,motion=sha(dst/'motion.json'),
                            brightness=evaluate(keys,colors)))
    assert len(results)==2
    save(out/'result.json',dict(source=sha(Path(__file__)),records=results,updates=0))


if __name__=='__main__':
    run(*map(local,sys.argv[1:]))
