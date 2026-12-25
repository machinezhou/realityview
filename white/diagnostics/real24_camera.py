"""Calibrated four-camera conversion. No supervision, checkpoint or trajectory reads."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import subprocess

import numpy as np


ORDER = ('front','rear','left','right')
YAWS = (0.,180.,-90.,90.)
# Vehicle right/forward/up from project forward/left/up.
RFU = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path,data):
    with path.open('x') as stream:
        json.dump(data,stream,ensure_ascii=False,allow_nan=False,indent=1)


def local(path):
    root = Path(__file__).resolve().parents[2]
    base = root/'private'
    if (Path.cwd()!=root or base.is_symlink() or not base.is_dir() or
        subprocess.check_output(['git','ls-files','private']) or
        not subprocess.check_output(['git','check-ignore','-v','private/check']).startswith(b'.gitignore:')):
        raise RuntimeError('Private directory is not isolated')
    for key in ['HOME','XDG_CACHE_HOME','TMPDIR','CUDA_CACHE_PATH','__GL_SHADER_DISK_CACHE_PATH']:
        if base not in Path(os.environ[key]).resolve().parents:
            raise RuntimeError('Non-private cache: '+key)
    p = Path(path).absolute()
    if p.resolve()!=p or base not in p.parents:
        raise ValueError('Path outside the isolated workspace')
    return p


def synced(streams,period_ns=100_000_000,tolerance_ns=5_000_000):
    """Exact exposure timestamps only. Missing observations break state."""
    if set(streams)!=set(ORDER):
        raise ValueError('Need four cameras')
    for times in streams.values():
        if len(set(times))!=len(times) or any(t<0 for t in times):
            raise ValueError('Duplicate or invalid exposure')
    common = sorted(set.intersection(*(set(v) for v in streams.values())))
    prev = None
    for t in common:
        yield t,prev is None or abs(t-prev-period_ns)>tolerance_ns
        prev = t


@dataclass
class Camera:
    name: str
    K: np.ndarray
    D: np.ndarray
    R: np.ndarray
    center: np.ndarray
    width: int
    height: int

    def __post_init__(self):
        if self.name not in ORDER or not np.isfinite(np.r_[self.K.flat,self.D,self.R.flat,self.center]).all():
            raise ValueError('Invalid calibration')
        np.testing.assert_allclose(self.R@self.R.T,np.eye(3),atol=1e-5)
        np.testing.assert_allclose(np.linalg.det(self.R),1.,atol=1e-5)
        if self.center[2]<=0 or min(self.K[0,0],self.K[1,1])<=0 or self.D.shape!=(4,):
            raise ValueError('Invalid camera or units')
        a = np.deg2rad(YAWS[ORDER.index(self.name)])
        if self.R[2]@np.array([np.cos(a),-np.sin(a),0])<=0:
            raise ValueError('Swapped camera direction')
        theta = np.linspace(0,np.pi/2,512)
        if np.any(np.diff(self.radial(theta))<=0):
            raise ValueError('Nonmonotonic lens')

    @property
    def rig(self):
        x,y,z = self.center
        return [self.name,float(x),float(-y),float(z),YAWS[ORDER.index(self.name)]]

    def radial(self,theta):
        a,b,c,d = self.D
        x = theta**2
        return theta*(1+x*(a+x*(b+x*(c+d*x))))

    def project(self,directions):
        # OpenCV pixel indices (integer centres) and Kannala-Brandt theta polynomial.
        cam = directions@self.R.T
        z = cam[...,2]
        r = np.linalg.norm(cam[...,:2],axis=-1)
        theta = np.arctan2(r,z)
        radial = self.radial(theta)
        xy = cam[...,:2]*(radial/np.maximum(r,1e-12))[...,None]
        uv = xy@self.K[:2,:2].T+self.K[:2,2]
        u,v = uv[...,0],uv[...,1]
        valid = (z>0)&(u>=1)&(u<self.width-2)&(v>=1)&(v<self.height-2)
        return uv.astype('f4'),valid

    def unproject(self,uv):
        xy = (uv-self.K[:2,2])@np.linalg.inv(self.K[:2,:2]).T
        r = np.linalg.norm(xy,axis=-1)
        x = np.linspace(0,np.pi/2,8193)
        theta = np.interp(r,self.radial(x),x)
        v = xy*(np.sin(theta)/np.maximum(r,1e-12))[...,None]
        return np.concatenate([v,np.cos(theta)[...,None]],axis=-1)@self.R

    def lookup(self):
        row,col = np.mgrid[:640,:640]
        x,y = (col+.5-320)/320,(row+.5-320)/320
        r = np.hypot(x,y)
        az = np.deg2rad(self.rig[-1])
        scale = np.sin(r*np.pi/2)/r
        f,l = np.cos(r*np.pi/2),-x*scale
        rays = np.stack([np.cos(az)*f+np.sin(az)*l,
                         -np.sin(az)*f+np.cos(az)*l,-y*scale],-1)
        uv,valid = self.project(rays)
        valid &= r<1
        uv[~valid] = -1.
        err = np.linalg.norm(self.unproject(uv[valid])-rays[valid],axis=-1)
        if len(err)==0 or err.max()>1e-5:
            raise ValueError('Ray round trip failed')
        return uv,valid,dict(max_ray_error=float(err.max()),coverage=float(valid.sum()/(r<1).sum()))


def avm_cameras(cfg):
    spec, = cfg['inputCfg']
    if spec['isUndistort']:
        raise ValueError('Expected raw fisheye streams')
    cameras = {}
    ids = {}
    for record in cfg['camParams']:
        name = record['camInfo']
        if name=='back':
            name='rear'
        if name in ids or record['camId'] in ids.values():
            raise ValueError('Ambiguous camera')
        ids[name] = int(record['camId'])
        transform = np.array(record['Extrinsics']).reshape(3,4)
        R = transform[:,:3]@RFU
        cameras[name] = Camera(name,np.array(record['oriIntrinsics']).reshape(3,3),
                               np.array(record['Distortion']),R,-R.T@transform[:,3],
                               int(spec['rgbImgW']),int(spec['rgbImgH']))
    if set(cameras)!=set(ORDER):
        raise ValueError('Missing camera')
    return [cameras[k] for k in ORDER],ids
