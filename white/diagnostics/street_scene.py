"""Measured object hypotheses from completed sweeps and time-indexed visual reviews."""
import argparse
from pathlib import Path

import numpy as np

from diagnostics.real24_camera import local,read,save,sha
from scenery import NAMES,shape,bar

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
    seq=read(base/'sequence.json')
    assert sha(base/'sequence.json')==data['sequence']
    groups=[review,*review.get('groups',[])]
    assert all(a['frame']<b['frame'] for a,b in zip(groups,groups[1:]))
    elements=[]
    rejected=[]
    seen={review['prefix'],review['prior']}
    location=np.eye(4)
    start=0
    for group in groups:
        t=group['frame']
        row=data['records'][t]
        assert row['ns']==group['ns'] and row['previous_scan']==group['prior']
        assert row['hashes']==group['images']==[sha(local(base/f)) for f in row['files']]
        # Accumulate only completed sweeps. Review in chronological order. An
        # accepted object cannot change any vertex of an earlier time step.
        additions=[]
        for k in range(start+1,t+1):
            location=location@data['odometry'][k]['step']
            scan=seq['records'][k-1]
            assert scan['ns']<data['records'][k]['ns']<=row['ns']
            assert scan['scan_sha']==data['records'][k]['previous_scan']
            if scan['scan_sha'] in seen:
                continue
            seen.add(scan['scan_sha'])
            points_=sweep(scan['scan'],scan['scan_sha'])
            additions.append(points_@location[:3,:3].T+location[:3,3])
        cloud=np.vstack([cloud,*additions])
        start=t
        pose=np.asarray(row['pose'])
        for i,annotation in enumerate(group['annotations']):
            try:
                element=fit(annotation,cloud,FIRST+len(elements))
                index=annotation['lens']
                assert 0<=index<len(cameras_)
                cam=cameras_[index]
                axis=np.linspace(element['anchor'],element['center'],11)
                rays=(axis-pose[:3,3])@pose[:3,:3]-cam.center
                uv,ok=cam.project(rays)
                if ok.sum()<2:
                    raise ValueError('No visible axis segment')
                element.update(image_axis_px=uv[ok].tolist(),since=t,ns=row['ns'])
                elements.append(element)
            except ValueError as err:
                rejected.append(dict(frame=t,index=i,reason=str(err)))
    assert elements
    sources=[Path(__file__),Path('white/scenery.py'),Path('white/diagnostics/park24.py'),
             Path('white/diagnostics/real24_camera.py')]
    save(out/'static.json',dict(semantics=NAMES,coordinates='prior sweep FLU world, metres',
        first_ns=review['ns'],sources={str(f):sha(f) for f in sources},survey=sha(survey),
        observations=sha(obs/'observations.json'),elements=elements,rejected=rejected,
        limits='Approximate ground contact, size and classification. No hidden surfaces or light states.'))
    print(len(elements),'accepted',rejected)


def active(layer,t,ns):
    return [o for o in layer['elements'] if o['since']<=t and o['ns']<=ns]


def residual(boxes,elements):
    """Use observed crown bands, preserving free space. Never carry history across labels."""
    if len(boxes) and (boxes[:,5]>=FIRST/2).any():
        raise ValueError('Overlapping instance namespaces')
    boxes=boxes.copy()
    keep=np.ones(len(boxes),bool)
    # A single column can contain a low wall-like band and leaves above.
    boxes[boxes[:,4]==8,5]+=FIRST//2
    nearest=np.full(len(boxes),np.inf)
    for obj in elements:
        center=np.array(obj['center'])
        half=np.array(obj['half'])
        d=(boxes[:,:2]-center[:2])@np.array(obj['rotation'])[:2,:2]
        vertical=(boxes[:,3]>center[2]-half[2])&(boxes[:,2]<center[2]+half[2])
        if obj['form']=='tree':
            distance=np.linalg.norm(d,axis=1)
            own=(distance<half[0]*.8)&(distance<nearest)&vertical
            own &= (boxes[:,2]>=1.5)|(distance<.48)
            nearest[own]=distance[own]
            boxes[own,4:]=[7,obj['instance']]
            # Split off the stem instead of expanding it to a whole cell.
            stem=own&(distance<.48)
            boxes[stem,2]=np.maximum(boxes[stem,2],2.5)
            keep &= boxes[:,2]<boxes[:,3]
        else:
            cover=(abs(d)<half[:2]+.32).all(axis=1)
            keep &= ~(vertical&cover)
    return boxes[keep]


def structure(obj):
    if obj['form']!='tree':
        return shape(obj)
    base=np.array(obj['anchor'])
    # A trunk is supported along its axis. The upper envelope alone gives
    # no evidence that the intervening frustum is opaque.
    height=min(obj['observed_z'][1],obj['half'][2])
    return bar(base,base+[0.,0.,height],min(.37,obj['half'][0]*.055))


def vertices(elements):
    """The survey already uses the post-conversion FLU frame of Renderer.draw."""
    blocks=[]
    for obj in elements:
        points=structure(obj)
        tag=-(obj['semantic']*65536+obj['instance'])
        blocks.append(np.column_stack([points,np.full(len(points),tag)]))
    return np.vstack(blocks).astype('f4') if blocks else np.empty((0,4),'f4')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('base','obs','survey','out'):
        parser.add_argument(k)
    args=parser.parse_args()
    measure(*(local(v) for v in vars(args).values()))
