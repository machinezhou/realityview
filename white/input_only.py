"""Causal input reader. No targets, witness images, simulator masks or annotations."""
from pathlib import Path
import json,hashlib
import numpy as np

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def frames(path):
    index=json.loads(path.read_text())
    assert set(index)=={'static','static_sha','rig','fish','frames'}
    assert [r[0] for r in index['rig']]==['front','rear','left','right']
    static=Path(index['static'])
    assert digest(static)==index['static_sha']
    last=None
    for i,item in enumerate(index['frames']):
        assert set(item)=={'t','frame','ns','fish','sr','sr_sha','geometry'}
        assert item['t']==i
        if last:
            assert item['frame']==last['frame']+1 and abs(item['ns']-last['ns']-10**8)<1000
        last=item
        p=Path(item['sr'])
        assert digest(p)==item['sr_sha']
        sr=json.loads(p.read_text())
        assert set(sr)=={'frame','ns','ego','actors','ego_lights','ego_valid','static_layer'}
        assert sr['frame']==item['frame'] and sr['ns']==item['ns']
        assert sr['static_layer']==static.name
        assert [x is not None for x in sr['ego_lights']]==sr['ego_valid']
        for actor in sr['actors']:
            assert set(actor)=={'track','bottom','category','rotation','size','confidence','velocity'}
        fish=Path(item['fish'])
        assert fish.name==f'{i:03}_fish.npy'
        rgb=np.load(fish,allow_pickle=False)
        assert rgb.shape==(4,640,640,3) and rgb.dtype==np.uint8
        with np.load(item['geometry'],allow_pickle=False) as g:
            assert set(g.files)=={'z','normal','semantic','instance','backward','attributes'}
            geometry={key:g[key] for key in g.files}
        yield rgb,sr,geometry

if __name__=='__main__':
    import sys
    index=Path(sys.argv[1])
    data=json.loads(index.read_text())
    h=hashlib.sha256()
    denied=0
    for i,(rgb,sr,geometry) in enumerate(frames(index)):
        item=data['frames'][i]
        h.update(rgb)
        h.update(json.dumps(sr,sort_keys=True).encode())
        for name in sorted(geometry):h.update(geometry[name])
        for suffix in ('gt.npy','witness.npy','labels.json','optical2.json','ego2.json'):
            probe=Path(item['fish'].replace('fish.npy',suffix))
            try:probe.open('rb').close()
            except (FileNotFoundError,PermissionError):denied+=1
            else:raise RuntimeError('supervision accessible')
    assert i==99 and denied==500
    print(json.dumps(dict(frames=i+1,denied=denied,digest=h.hexdigest())))
