"""Causal control: remove an actor at SR input, re-render, then restore it."""
from copy import deepcopy
import sys
from geometry import np,Renderer,Path,snapshot
from pair import load,save

def test(src,dst):
    rig=load(src.parent/'rig.json')
    renderer=Renderer(rig,load(src.parent/'roads.json'),load(src.parent/'markings.json'),load(dst/'input/static.json'))
    rows=[]
    last=None
    for t in range(38,53):
        path=src/f'{t:03}.json'
        frame=load(path)
        sr,last,view=snapshot(frame,rig,last)
        original=deepcopy(sr)
        deleted=40<=t<50
        if deleted: sr['actors'].pop()
        arrays=renderer.draw(sr,view)
        with np.load(dst/'input'/f'{t:03}.npz') as ref:
            region=ref['instance']==len(original['actors'])
            assert np.any(region)
            if deleted:
                assert not (arrays[3]==len(original['actors'])).any()
                if t==40:
                    # A moving occluder can reveal a different world point at the
                    # same pixel. Test the actual backward correspondence.
                    y,x=np.where(region & ((arrays[5][:,:,3]&2)>0))
                    uv=np.stack((x,y),1)+.5+arrays[4][y,x].astype(float)
                    u,v=np.floor(uv).astype(int).T
                    assert np.array_equal(before[v,u],arrays[3][y,x])
            else:
                for a,k in zip(arrays,['z','normal','semantic','instance']):
                    assert np.array_equal(a,ref[k])
                if t==50: assert not (arrays[5][region,3]&2).any()
        before=arrays[3]
        rows.append(dict(t=t,removed=deleted,area=int(region.sum()),reused=int(np.count_nonzero(arrays[5][region,3]&2))))
    save(dst/'removal.json',rows)

if __name__=='__main__':test(*map(Path,sys.argv[1:]))
