"""Measured object hypotheses from two completed sweeps and first-group visual review."""
import argparse
from pathlib import Path

import numpy as np

from diagnostics.real24_camera import local,read,save,sha
from scenery import NAMES,shape

FIRST=60000


def fit(row,cloud,instance):
    """Check evidence at the surveyed axis or face. Do not fit unobserved back faces."""
    xy=np.asarray(row['xy'],float)
    height=float(row['height'])
    code=row['semantic']
    if (xy.shape!=(2,) or not .5<height<30 or code not in (3,4,7,11)
            or row['extent'] not in ('estimate','partial') or not FIRST<=instance<65536):
        raise ValueError('Invalid static hypothesis')
    R=np.eye(3)
    if code==3:
        vector=np.asarray(row['end'])-xy
        length=np.linalg.norm(vector)
        if not 2.<length<50.:
            raise ValueError('Facade length')
        x,y=vector/length
        R[:2,:2]=[[x,-y],[y,x]]
        xy=xy+vector/2
        half=[length/2,.08,height/2]
        along,across=((cloud[:,:2]-xy)@R[:2,:2]).T
        ok=(abs(along)<length/2)&(abs(across)<.25)&(cloud[:,2]>.7)
        support=np.unique(np.floor(along[ok]+length/2)).size/np.ceil(length)
        if support<.65:
            raise ValueError('Discontinuous facade')
        form='box'
    else:
        r=float(row['radius'])
        if code==7:
            if not .4<=r<=5. or height<=4:
                raise ValueError('Tree extent')
            r/=.80  # scenery.shape applies this factor to the crown
            form='tree'
        else:
            if not .03<=r<=.15:
                raise ValueError('Shaft radius')
            form='post'  # no luminaire or arm without a measured orientation
        half=[r,r,height/2]
        ok=(np.linalg.norm(cloud[:,:2]-xy,axis=1)<.28)&(cloud[:,2]>.35)&(cloud[:,2]<height+.25)
    points=cloud[ok]
    if len(points)<6 or np.ptp(points[:,2])<1.3 or points[:,2].max()<2.1:
        raise ValueError('Insufficient vertical returns')
    element=dict(semantic=code,instance=instance,form=form,rotation=R.tolist(),half=half,
                 center=[*xy,height/2],anchor=[*xy,0.],source=row,
                 support=len(points),observed_z=[float(v) for v in np.percentile(points[:,2],[0,100])])
    if not np.isfinite(shape(element)).all():
        raise ValueError('Non-finite mesh')
    return element


def measure(base,obs,survey,out):
    from diagnostics.park24 import cameras,points
    data=read(obs/'observations.json')
    cfg=read(base/'calibration.json')
    prefix=read(base/'prefix.json')
    review=read(survey)
    row=data['records'][0]
    assert review['frame']==0 and review['ns']==row['ns']
    assert prefix['ns']<cfg['prior_ns']<row['ns']
    assert review['calibration']==data['calibration']==sha(base/'calibration.json')
    assert review['prior']==cfg['prior_sha']==row['previous_scan']
    assert review['prefix']==prefix['scan_sha']!=review['prior']
    assert review['images']==row['hashes']==[sha(local(base/f)) for f in row['files']]
    assert data['prior']==sha(base/'prefix.json')
    cameras_,B,_=cameras(base/'calibration.json')
    def sweep(path,digest):
        return (points(base,path,digest)-B[:3,3])@B[:3,:3]
    old=sweep(prefix['scan'],prefix['scan_sha'])
    transform=np.linalg.inv(data['odometry'][0]['step'])
    cloud=np.vstack([old@transform[:3,:3].T+transform[:3,3],sweep(cfg['prior_scan'],cfg['prior_sha'])])
    pose=np.asarray(row['pose'])
    elements=[]
    rejected=[]
    for i,annotation in enumerate(review['annotations']):
        try:
            element=fit(annotation,cloud,FIRST+i)
            index=annotation['lens']
            assert 0<=index<len(cameras_)
            cam=cameras_[index]
            axis=np.linspace(element['anchor'],element['center'],11)
            rays=(axis-pose[:3,3])@pose[:3,:3]-cam.center
            uv,ok=cam.project(rays)
            if ok.sum()<2:
                raise ValueError('No visible axis segment')
            element['image_axis_px']=uv[ok].tolist()
            elements.append(element)
        except ValueError as err:
            rejected.append(dict(index=i,reason=str(err)))
    assert elements
    sources=[Path(__file__),Path('white/scenery.py'),Path('white/diagnostics/park24.py'),
             Path('white/diagnostics/real24_camera.py')]
    save(out/'static.json',dict(semantics=NAMES,coordinates='prior sweep FLU world, metres',
        first_ns=row['ns'],sources={str(f):sha(f) for f in sources},survey=sha(survey),
        observations=sha(obs/'observations.json'),elements=elements,rejected=rejected,
        limits='Approximate ground contact, size and classification. No hidden surfaces or light states.'))
    print(len(elements),'accepted',rejected)


def residual(boxes,elements):
    """Remove overlapping coarse columns locally. Preserve separate height bands."""
    if len(boxes) and (boxes[:,5]>=FIRST).any():
        raise ValueError('Overlapping instance namespaces')
    keep=np.ones(len(boxes),bool)
    for obj in elements:
        center=np.array(obj['center'])
        half=np.array(obj['half'])
        d=(boxes[:,:2]-center[:2])@np.array(obj['rotation'])[:2,:2]
        vertical=(boxes[:,3]>center[2]-half[2])&(boxes[:,2]<center[2]+half[2])
        if obj['form']=='tree':
            radius=np.linalg.norm(d,axis=1)
            cover=(radius<.45)|((radius<half[0]*.80+.22)&(boxes[:,2]>=1.5))
        else:
            cover=(abs(d)<half[:2]+.32).all(axis=1)
        keep &= ~(vertical&cover)
    return boxes[keep]


def vertices(elements):
    """These arrays already use the post-conversion FLU frame of Renderer.draw."""
    blocks=[]
    for obj in elements:
        points=shape(obj)
        tag=-(obj['semantic']*65536+obj['instance'])
        blocks.append(np.column_stack([points,np.full(len(points),tag)]))
    return np.vstack(blocks).astype('f4')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('base','obs','survey','out'):
        parser.add_argument(k)
    args=parser.parse_args()
    measure(*(local(v) for v in vars(args).values()))
