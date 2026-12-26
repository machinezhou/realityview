"""Recover verified peripheral rays inside a real OCam image, leaving the model grid unchanged."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from diagnostics.park24 import OCam,cameras
from diagnostics.real24_camera import local,read,save,sha


class Peripheral(OCam):
    """Permit a five-degree extension only where the supplied lens maps agree."""
    def __init__(self,spec,base):
        super().__init__(spec,base)
        pol,inv,*_=spec['ocam']
        poly=np.polynomial.polynomial.polyval
        self.limit=np.deg2rad(95.)
        radius=np.linspace(self.radius[-1],1.12*self.radius[-1],4097)[1:]
        angle=np.arctan2(radius,-poly(radius,pol[1:]))
        end=np.searchsorted(angle,self.limit)+1
        self.radius=np.r_[self.radius,radius[:end]]
        self.theta=np.r_[self.theta,angle[:end]]
        if self.theta[-1]<self.limit or np.any(np.diff(self.theta)<=0):
            raise ValueError('Outside monotonic OCam coverage')
        err=abs(poly(self.theta-np.pi/2,inv[1:])-self.radius)
        if err.max()>.1:
            raise ValueError('Unverified lens extension')
        self.inverse_error_px=float(err.max())

    def project(self,directions):
        uv,good=super().project(directions)
        p=directions@self.R.T
        theta=np.arctan2(np.linalg.norm(p[...,:2],axis=-1),p[...,2])
        u,v=uv[...,0],uv[...,1]
        extra=(theta<=self.limit)&(theta>=np.pi/2)
        extra&=(u>=1)&(u<self.width-2)&(v>=1)&(v<self.height-2)
        return uv,good|extra

    def unproject(self,uv):
        xy=(uv-self.K[:2,2])@np.linalg.inv(self.K[:2,:2]).T
        radius=np.linalg.norm(xy,axis=-1)
        theta=np.interp(radius,self.radius,self.theta)
        p=xy*(np.sin(theta)/np.maximum(radius,1.e-12))[...,None]
        return np.concatenate([p,np.cos(theta)[...,None]],axis=-1)@self.R


def prepare(base,original,body,out):
    cv2.setNumThreads(1)
    seal=read(original/'sealed.json')
    obs=read(base/'roadobs03/observations.json')
    assert sha(base/'roadobs03/observations.json')==seal['observations']
    assert sha(base/'calibration.json')==obs['calibration']==seal['calibration']
    assert sha(base/'body.json')==obs['body']
    assert sha(original/'domain.npy')==obs['domain']==seal['files']['domain.npy']
    masks=read(body)['masks']
    old=np.load(original/'domain.npy')
    _,B,_=cameras(base/'calibration.json')
    maps=[]
    for k,s in enumerate(read(base/'calibration.json')['cameras']):
        c=Peripheral(s,B)
        item=masks[c.name]
        assert obs['records'][0]['hashes'][k]==item['source']
        keep=np.ones((c.height,c.width),'u1')
        cv2.fillPoly(keep,[np.array(item['polygon'],dtype='i4')],0)
        for polygon in item.get("extra",[]):
            cv2.fillPoly(keep,[np.array(polygon,dtype="i4")],0)
        uv,valid,diag=c.lookup()
        # Keep support away from body boundaries, including bilinear neighbours.
        keep=cv2.erode(keep,np.ones((5,5),'u1'))
        valid &= cv2.remap(keep,uv,None,cv2.INTER_NEAREST).astype(bool)
        uv[~valid]=-1.
        diag.update(usable_square=float(valid.mean()),inverse_error_px=c.inverse_error_px,
                    added=int((valid&~old[k]).sum()),removed=int((~valid&old[k]).sum()))
        maps.append((uv,valid,diag))
    np.save(out/'domain.npy',np.stack([m for _,m,_ in maps]))
    files={'domain.npy':sha(out/'domain.npy')}
    for t,row in enumerate(obs['records']):
        assert row['ns']==seal['times'][t]
        name=f'{t:03}_fish.npy'
        assert sha(original/name)==row['fish']==seal['files'][name]
        before=np.load(original/name)
        result=[]
        for k,(uv,valid,_) in enumerate(maps):
            path=local(base/row['files'][k])
            assert sha(path)==row['hashes'][k]
            raw=cv2.imread(str(path))
            lens=cv2.remap(raw,uv,None,cv2.INTER_LINEAR)[:,:,::-1]
            shared=valid&old[k]
            assert np.array_equal(lens[shared],before[k][shared]) and not lens[~valid].any()
            result.append(lens)
        np.save(out/name,np.stack(result))
        files[name]=sha(out/name)
    save(out/'lens.json',dict(files=files,body=sha(body),original=sha(original/'sealed.json'),
          checks=[x[-1] for x in maps],source=sha(Path(__file__)),observations=seal['observations']))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('base','original','body','out'):
        parser.add_argument(name)
    args=parser.parse_args()
    prepare(*(local(v) for v in vars(args).values()))
