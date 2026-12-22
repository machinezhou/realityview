"""Reconstruct only the verified native visual ranges used by mixlocal."""
from common import *
import hashlib

def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()

def checked(p,h):
    if digest(p)!=h:
        raise ValueError(f'input changed: {p}')
    return p

class Source:
    def __init__(self,root):
        self.root=root
        self.pins={x:digest(root/x) for x in ('a/road.json','a/native5/pose.npy','a/native5/frozen.json',
              'sources/manifest.json','prior/ranges.json','mixlocal/input.json','mixlocal/ranges.json','mixlocal/freeze.json')}
        self.pins['camera']=digest(CAM/'streams.json')
        spec=meta(root/'mixlocal/input.json')
        assert all(spec[k]==self.pins[v] for k,v in [('camera','camera'),('baseline','a/road.json'),
               ('upper','sources/manifest.json'),('prior','prior/ranges.json')])
        rec=meta(checked(root/'mixlocal/ranges.json',meta(root/'mixlocal/freeze.json')['ranges']))
        assert rec['input']==self.pins['mixlocal/input.json']
        self.expected=rec['frames']
        self.native=meta(root/'a/road.json')['source_range']
        self.poses=np.load(checked(root/'a/native5/pose.npy',meta(root/'a/native5/frozen.json')['pose']))
        self.long=meta(root/'prior/ranges.json')['frames']
        self.upper=meta(root/'sources/manifest.json')
        self.mask=np.load(checked(root/'sources/mask.npy',self.upper['mask']))

    def get(self,t):
        root=self.root
        a=np.load(checked(root/f'a/distance/{t:03d}.npy',self.native[t]))
        with np.load(checked(root/f'prior/d{t:03d}.npz',self.long[t]['digest'])) as p:
            d=(a.view('u4')^p['xor']).view('f')
        with np.load(checked(file_at(root/'sources/local',t),self.upper['frames'][t]['arms']['local']['sha'])) as f:
            d[self.mask]=f['d']
        assert sha(d)==self.expected[t]['raw']
        return d

def apply(d,folder,rec,t,kind):
    if kind!='base':
        with np.load(checked(file_at(folder,t),rec['frames'][t]['sha'])) as f:
            k=f['key']; z=f['range']; use=f['kind']<=(1 if kind=='patch' else 2)
            assert (d.flat[k]>0).all() and (z>0).all()
            d.flat[k[use]]=z[use]
        assert sha(d)==rec['frames'][t][kind]
    return d
