"""Post-replay validation using held-out future exposures, never imported by the renderer."""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from diagnostics.real24_camera import ORDER,avm_cameras,local,read,save,sha


def errors_camera(frames,uv,ref):
    # Track in adjacent raw images without initializing the search from a projected label.
    grays=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in frames]
    xy=uv.reshape(-1,1,2).astype('f4')
    valid=np.ones(len(xy),bool)
    flow=xy
    for a,b in zip(grays,grays[1:]):
        pos,ok,loss=cv2.calcOpticalFlowPyrLK(a,b,flow,None,winSize=(21,21),maxLevel=3,
                                            flags=cv2.OPTFLOW_LK_GET_MIN_EIGENVALS,minEigThreshold=.00015)
        back,good,_=cv2.calcOpticalFlowPyrLK(b,a,pos,None,winSize=(21,21),maxLevel=3)
        fb=np.linalg.norm((back-flow)[:,0],axis=1)
        valid &= (ok&good).astype(bool).ravel()&(fb<.65)&(loss.ravel()>.00015)
        flow=pos
    return valid,np.linalg.norm(flow[:,0]-ref,axis=1)


def clear_ray(cam,xyz,sr,body):
    # Conservative veto from known vehicle volumes. Unknown occluders can remain.
    origin=cam.center
    d=xyz-origin
    good=np.ones(len(xyz),bool)
    obstacles=sr['actors'][1:]
    for wall in sr.get('walls',[]):
        x,y=wall['axis']
        obstacles.append(dict(bottom=[*wall['xy'],0.],rotation=[[x,-y,0],[y,x,0],[0,0,1]],
                              size=wall['size']))
    for actor in obstacles:
        R=np.asarray(actor['rotation'])
        p=(origin-actor['bottom'])@R
        ray=d@R
        size=np.asarray(actor['size'])
        p=p-[0,0,size[2]/2]
        ray=np.where(np.abs(ray)<1e-8,1e-8,ray)
        a,b=(-size/2-p)/ray,(size/2-p)/ray
        near=np.maximum(0,np.minimum(a,b).max(1))
        far=np.minimum(1,np.maximum(a,b).min(1))
        good &= near>=far
    uv,ok=cam.project(d)
    if body is not None:
        valid=np.ones((cam.height,cam.width),'u1')
        cv2.fillPoly(valid,[np.array(body['masks'][cam.name]['polygon'],dtype='i4')],0)
        good &= cv2.remap(valid,uv[:,None,:],None,cv2.INTER_NEAREST).astype(bool).ravel()
    return uv,ok&good


def ground_points(z,rows,cols):
    x=(cols+.5-640)/ (640/np.tan(np.deg2rad(55)))
    y=(rows+.5-360)/ (640/np.tan(np.deg2rad(55)))
    angle=np.deg2rad(21)
    c,s=np.cos(angle),np.sin(angle)
    return np.stack([-8+z*(c-y*s),-x*z,6-z*(s+y*c)],-1)


def sample(image,uv):
    return cv2.remap(image,uv[:,None,:],None,cv2.INTER_LINEAR)[:,0].astype('f4')


def quantiles(a):
    if not len(a):
        return dict(n=0)
    return dict(n=len(a),median=float(np.median(a)),p90=float(np.percentile(a,90)),
                within_2px=float((np.asarray(a)<=2).mean()))


def evaluate(base,obs,root,runs,out,lag):
    cv2.setNumThreads(2)
    cfg=read(root/'sealed.json')
    assert sha(obs/'observations.json')==cfg['observations']
    observations=read(obs/'observations.json')
    is_ocam=observations.get('format')=='ocam'
    calibration=base/('calibration.json' if is_ocam else 'access/stitch')
    assert sha(calibration)==cfg['calibration']
    records=observations['records']
    body=None
    if observations.get('body'):
        assert sha(base/'body.json')==observations['body']
        body=read(base/'body.json')
    if is_ocam:
        from diagnostics.park24 import cameras
        cams,_,_=cameras(calibration)
        assert sha(Path(__file__).with_name('park24.py'))==observations['sources']['park24.py']
    else:
        cams,_=avm_cameras(read(calibration))
    predictions=[]
    for run in runs:
        assert read(run/'config.json')['input_sha']==sha(root/'sealed.json')
        assert sha(run/'full.npy')==read(run/'result.json')['full_sha']
        predictions.append(np.load(run/'full.npy',mmap_mode='r'))
    if len(runs)==2:
        for key in ['source','reset','rig','precision','seed','torch','cuda']:
            assert read(runs[0]/'config.json')[key]==read(runs[1]/'config.json')[key]
    stats=defaultdict(list)
    evaluated=[]
    errors=[]
    pairs=[]
    def raw(row,k):
        f=local(base/row['files'][k])
        assert sha(f)==row['hashes'][k]
        return cv2.imread(str(f))
    for i in range(len(records)-lag):
        j=i+lag
        if any(cfg['reset'][i+1:j+1]):
            continue
        a,b=records[i],records[j]
        T=np.linalg.inv(np.array(b['pose']))@np.array(a['pose'])
        baseline=float(np.linalg.norm(T[:3,3]))
        if baseline<.25:
            continue
        with np.load(root/f'{i:03}.npz') as data:
            z=data['z']
            ground=cv2.erode((data['semantic']==1).astype('u1'),np.ones((11,11),'u1'))
        row,col=np.nonzero(ground[::6,::6])
        row,col=row*6,col*6
        xyz=ground_points(z[row,col],row,col)
        xyz2=xyz@T[:3,:3].T+T[:3,3]
        valid=np.abs(xyz[:,2])<.02
        sr,sr2=[read(root/f'{t:03}.json') for t in (i,j)]
        choice=[]
        for cam in cams:
            d=xyz-cam.center
            e=xyz2-cam.center
            u,ok=clear_ray(cam,xyz,sr,body)
            v,ok2=clear_ray(cam,xyz2,sr2,body)
            go=ok&ok2&valid&(d[:,:2]@cam.center[:2]>.25)&(e[:,:2]@cam.center[:2]>.25)
            dist=np.maximum(np.linalg.norm(d,axis=-1),np.linalg.norm(e,axis=-1))
            choice.append((u,v,np.where(go&(dist<5.),dist,np.inf)))
        best=np.argmin([c[2] for c in choice],axis=0)
        hits=0
        for k,(u,v,dist) in enumerate(choice):
            ids=np.flatnonzero((best==k)&np.isfinite(dist))
            if not len(ids):
                continue
            frames=[raw(row,k) for row in records[i:j+1]]
            first,held=frames[0],frames[-1]
            support,residual=errors_camera(frames,u[ids],v[ids])
            name=ORDER[k]
            stats[name].extend(residual[support].tolist())
            for label,m in [('near',dist[ids]<3.),('far',dist[ids]>=3.)]:
                stats[name+'_'+label].extend(residual[support&m].tolist())
            # These are static-compatible candidates, not third-person GT.
            keep=support&(residual<=2.)
            ids=ids[keep]
            if not len(ids):
                continue
            current=sample(first,u[ids])[:,::-1]
            future=sample(held,v[ids])[:,::-1]
            stable=(np.abs(current-future).mean(1)<12)
            ids=ids[stable]
            if not len(ids):
                continue
            hits+=len(ids)
            errors.append(np.stack([np.abs(pred[i,row[ids],col[ids]].astype('f4')-future[stable]).mean(1)
                                    for pred in predictions],1))
            evaluated.extend([[i,j,k,int(y),int(x)] for y,x in zip(row[ids],col[ids])])
        pairs.append(dict(source=i,held=j,baseline=baseline,samples=hits,floor=len(row)))
    np.save(out/'support.npy',np.asarray(evaluated,dtype=np.int32))
    values=np.vstack(errors) if errors else np.empty((0,len(runs)))
    np.save(out/'errors.npy',values)
    save(out/'check.json',dict(lag=lag,pairs=pairs,geometry={k:quantiles(v) for k,v in stats.items()},
        samples=len(evaluated),coverage_grid=len(evaluated)/(len(records)*120*214),
        rgb_mae=values.mean(0).tolist() if len(values) else None,unobserved='unknown',
        input_sha=sha(root/'sealed.json'),models=[read(r/'config.json')['checkpoint'] for r in runs],
        source=sha(Path(__file__)),support_sha=sha(out/'support.npy')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('base','obs','root','out'):
        p.add_argument(key)
    p.add_argument('runs',nargs='+')
    p.add_argument('--lag',type=int,default=5)
    args=p.parse_args()
    assert args.lag>0
    evaluate(local(args.base),local(args.obs),local(args.root),[local(x) for x in args.runs],
             local(args.out),args.lag)
