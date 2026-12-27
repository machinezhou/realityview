"""Replay the sealed SR without reading training targets or requiring a frame cache."""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import numpy as np

from geometry import ASSET, FLIP, OPT, Renderer

CONFIG = Path('runs/m25train01/config.json')
CONFIG_SHA = '0ce2ee29977d860753aa59c8d72e945de185ac999332414ca93cd65976da8ee2'
KEYS = ('z','normal','semantic','instance','backward','attributes')


def require(condition, msg):
    if not condition:
        raise ValueError(str(msg))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, path)
    return data


def clips():
    cfg = json.loads(checked(CONFIG,CONFIG_SHA))
    for name in ('white/geometry.py','white/scenery.py'):
        checked(Path(name),cfg['source'][name])
    return cfg['clips']


def archive(arrays, compressed):
    """Recreate the original six arrays including order, header and ZIP metadata."""
    stream = io.BytesIO()
    data = dict(zip(KEYS,arrays,strict=True))
    if compressed:
        with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for key,array in data.items():
                with z.open(key+'.npy','w') as entry:
                    np.lib.format.write_array(entry,array,allow_pickle=False)
    else:
        np.savez(stream,**data)
    return stream.getvalue()


class Clip:
    def __init__(self, spec):
        self.spec = spec
        self.src = Path(spec['src'])
        self.root = root = Path(spec['dst']).resolve(strict=True)
        self.folder = root/'input'
        require(self.folder.resolve(strict=True) == self.folder,self.folder)
        audit = json.loads(checked(root/'audit.json',spec['audit']))
        manifest = self.manifest = json.loads(checked(root/'manifest.json',audit['manifest']))
        self.inputs = json.loads(checked(root/'inputs.json',audit['inputs']))['frames']
        self.frames = manifest['frames']
        require(len(self.frames)==len(self.inputs)==len(spec['times'])==100,root)
        require(Path(manifest['source']).resolve()==self.src.resolve(),self.src)
        self.rig = json.loads(checked(self.src.parent/'rig.json',manifest['rig']))
        require(self.rig['map']==spec['map'] and
                ((spec['split']=='validation')==(spec['map']=='Town05')),spec['name'])
        self.compressed = Path(spec['dst']).parent != Path('runs/s23/pairs')
        self.resources = {'static':self.folder/'static.json', 'asset':ASSET}
        for key in ('roads','inventory','markings'):
            self.resources[key] = self.src.parent/(key+'.json')
        for key,path in self.resources.items():
            checked(path,manifest[key])
        self.scene_key = tuple(manifest[k] for k in ('static','asset','roads','markings'))
        base = np.eye(4)
        base[:3,3] = self.rig['base']
        self.camera = FLIP@np.linalg.inv(base)@self.rig['sensors']['target'][0]@FLIP
        np.testing.assert_allclose(self.camera[:3,3],[-8,0,6],atol=1e-5)
        for i,(row,ref) in enumerate(zip(self.frames,self.inputs,strict=True)):
            require([row['frame'],row['ns']]==spec['times'][i]==[ref['frame'],ref['ns']],(root,i))
            require(self.path(i)==Path(ref['geometry']).resolve(),(root,i))
            require(self.path(i).with_suffix('.json')==Path(ref['sr']).resolve(),(root,i))

    def resource(self, key):
        return json.loads(checked(self.resources[key],self.manifest[key]))

    def path(self, i):
        require(0<=i<len(self.frames),i)
        return self.folder/f'{i:03}.npz'

    def snapshot(self, i):
        ref = self.inputs[i]
        sr = json.loads(checked(self.path(i).with_suffix('.json'),ref['sr_sha']))
        require((sr['frame'],sr['ns'])==(ref['frame'],ref['ns']),(self.root,i))
        return sr, OPT@np.linalg.inv(sr['ego']@self.camera)

    def renderer(self):
        marks = self.resource('markings')
        return Renderer(self.rig,self.resource('roads'),
                        None if marks.get('method')=='OpenDRIVE' else marks,self.resource('static'))


class Replay:
    """One EGL context at a time. A seek warms the previous depth and ID only."""
    def __init__(self, factory=None):
        self.factory = factory or Clip.renderer
        self.renderer = None
        self.key = None
        self.last = None

    def close(self):
        if self.renderer is not None:
            self.renderer.ctx.release()
        self.renderer = self.key = self.last = None

    def read(self, clip, i):
        require(0<=i<len(clip.frames),i)
        if clip.scene_key!=self.key:
            self.close()
            self.renderer = self.factory(clip)
            self.key = clip.scene_key
        if self.last!=(clip.root,i-1):
            self.renderer.last = {}
            if i:
                self.renderer.draw(*clip.snapshot(i-1))
        self.last = None
        result = self.renderer.draw(*clip.snapshot(i))
        self.last = (clip.root,i)
        return result

    def inputs(self, clip, i):
        """Same input tuple as fit_data.model_input. Supervision stays outside."""
        sr,_ = clip.snapshot(i)
        fish = np.load(clip.src/f'{i:03}_fish.npy',allow_pickle=False)
        require(fish.shape==(4,640,640,3) and fish.dtype==np.uint8,'fish')
        z,n,c,k,m,a = self.read(clip,i)
        signal = [float(v or 0) for v in sr['ego_lights']]+sr['ego_valid']
        require(signal==clip.spec['signals'][i],'signal')
        return (fish,z,n[...,:3],c.astype('u1'),k.astype('i4'),m,a,np.array(signal,'f4'))
