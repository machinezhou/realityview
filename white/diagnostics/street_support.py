"""Face orientation and actual valid ray coverage. No claim about the network's learned offsets."""
import argparse
from pathlib import Path

import numpy as np

from diagnostics.real24_camera import local,read,sha,save
from diagnostics.real24_eval import ground_points
from diagnostics.surface_visibility import directions


def opportunities(rig,domain,xyz,normals):
    """Require all four bilinear texels inside the calibrated mask."""
    values=[]
    for (_,x,y,z,yaw),valid in zip(rig,domain,strict=True):
        d=xyz-[x,-y,z]
        a=np.deg2rad(yaw)
        forward=d[:,0]*np.cos(a)-d[:,1]*np.sin(a)
        u=-d[:,0]*np.sin(a)-d[:,1]*np.cos(a)
        v=-d[:,2]
        r=np.hypot(u,v)
        scale=640./np.pi*np.arctan2(r,forward)/np.maximum(1.e-12,r)
        i,j=np.floor(np.stack([u,v])*scale+319.5).astype(int)
        ok=(forward>0)&((normals*d).sum(1)<0)&(i>=0)&(i<639)&(j>=0)&(j<639)
        q,p=i[ok],j[ok]
        ok[ok]=valid[p,q]&valid[p+1,q]&valid[p,q+1]&valid[p+1,q+1]
        values.append(ok)
    return np.array(values)


def audit(root,out):
    meta=read(root/'sealed.json')
    assert sha(root/'domain.npy')==meta['files']['domain.npy']
    domain=np.load(root/'domain.npy')
    assert domain.shape==(4,640,640) and domain.dtype==np.bool_
    follow=np.asarray(meta['follow'])
    angle=np.deg2rad(21)
    c,s=np.cos(angle),np.sin(angle)
    np.testing.assert_allclose(follow,[[c,0,s,-8],[0,1,0,0],[-s,0,c,6],[0,0,0,1]],atol=1.e-6)
    frames=[]
    lattice=np.zeros((720,1280),bool)
    lattice[2::4,2::4]=True
    for i in range(len(meta['times'])):
        name=f'{i:03}.npz'
        assert sha(root/name)==meta['files'][name]
        with np.load(root/name) as buf:
            sem=buf['semantic']
            park=(sem==2)&(buf['instance']>1)
            row,col=np.where(park|(lattice&(sem>0)&(sem!=2)))
            xyz=ground_points(buf['z'][row,col],row,col)
            normal=directions(buf['normal'][row,col,:3].astype(float),follow)
        assert np.all(((follow[:3,3]-xyz)*normal).sum(1)>-.01)
        allowed=opportunities(meta['rig'],domain,xyz,normal)
        category=sem[row,col]
        groups=dict(parked=category==2,upward=(category==2)&(normal[:,2]>.9),
                    ground=category==1,buildings=category==3,poles=(category==4)|(category==11),
                    vegetation=category==7)
        frames.append({k:[int(q.sum()),int(allowed[:,q].any(0).sum()),*allowed[:,q].sum(1).tolist()]
                       for k,q in groups.items()})
    totals={k:np.sum([r[k] for r in frames],axis=0).tolist() for k in frames[0]}
    code={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('real24_eval.py'),
                                 Path(__file__).with_name('surface_visibility.py')]}
    save(out/'support.json',dict(input=sha(root/'sealed.json'),source=code,totals=totals,frames=frames,
         samples='All parked proxy pixels, step 4 elsewhere. Occlusion may further reduce support.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root')
    parser.add_argument('out')
    args=parser.parse_args()
    audit(local(args.root),local(args.out))
