"""Read-only reproduction check against cached arrays. No cleanup operations."""
import sys
from pathlib import Path
from pair import load,save,sha,Renderer,ASSET,snapshot,np


def verify(dst):
    data=load(dst/'manifest.json')
    src=Path(data['source'])
    folder=dst/'input'
    for path,name in ((src.parent/'rig.json','rig'),(src.parent/'roads.json','roads'),
                      (src.parent/'markings.json','markings'),(folder/'static.json','static'),(ASSET,'asset')):
        assert sha(path)==data[name]
    rig=load(src.parent/'rig.json')
    marks=load(src.parent/'markings.json')
    renderer=Renderer(rig,load(src.parent/'roads.json'),
                      None if marks.get('method')=='OpenDRIVE' else marks,load(folder/'static.json'))
    index=load(dst/'inputs.json')
    files=[]
    for i,row in enumerate(data['frames']):
        sr=folder/f'{i:03}.json'
        raw=src/f'{i:03}.json'
        path=folder/f'{i:03}.npz'
        assert sha(raw)==row['source'] and sha(sr)==index['frames'][i]['sr_sha']
        assert sha(path)==row['geometry']
        _,_,view=snapshot(load(raw),rig)
        arrays=renderer.draw(load(sr),view)
        with np.load(path) as a:
            for k,value in zip(('z','normal','semantic','instance','backward','attributes'),arrays):
                assert a[k].dtype==value.dtype and np.array_equal(a[k],value),(path,k)
        files.append(dict(path=str(path),hash=row['geometry'],allocated=path.stat().st_blocks*512))
    return files


if __name__=='__main__':
    out=Path(sys.argv[1])
    files=[]
    for clip in load(out/'config.json')['clips']:
        files.extend(verify(Path(clip['dst'])))
    assert len(files)==1200
    save(out/'verified_cache.json',files)
    print(len(files),sum(f['allocated'] for f in files))
