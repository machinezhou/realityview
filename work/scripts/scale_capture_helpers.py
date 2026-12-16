"""Simulator-only data QC. No instance information enters model conditioning."""
import json, math, random
from pathlib import Path
import numpy as np
import carla

def rank(roadmap,spawns,prior):
    xy=np.array([(s.location.x,s.location.y) for s in spawns])
    dist=np.linalg.norm(xy[:,None]-xy[np.array(prior,dtype=int)%len(xy)],axis=2).min(1) if prior else np.full(len(xy),1000.)
    bonus=[]
    for s in spawns:
        wp=roadmap.get_waypoint(s.location)
        bonus.append(any(q.is_junction for d in [18,28,38,48] for q in wp.next(d)))
    return int(np.argmax(np.minimum(dist,100)+np.array(bonus)*24*(dist>15)))

def adjacent(world,roadmap,ego,actors,tm,options,seed):
    wp=roadmap.get_waypoint(ego.get_location())
    for other in [wp.get_left_lane(),wp.get_right_lane()]:
        if not other or other.lane_type!=carla.LaneType.Driving:continue
        same=other.lane_id*wp.lane_id>0
        choices=other.previous(random.choice([20,30,40])) if not same else [other]
        if not choices:continue
        tr=choices[0].transform
        tr.location.z+=.45
        v=world.try_spawn_actor(world.get_blueprint_library().find('vehicle.tesla.model3'),tr)
        if v:
            actors.append(v)
            world.tick(60)
            v.set_autopilot(True,8200)
            tm.auto_lane_change(v,False)
            tm.vehicle_percentage_speed_difference(v,25 if same else 10)
            break
    if seed%3:tm.set_route(ego,['Left' if seed%2 else 'Right'])

def measure(scene_dir,actors,poses,masks,dark,history):
    # Instance labels are render IDs, not actor serial numbers. Match only vehicle pixels.
    a=np.stack(masks)
    inst=a[...,0].astype('uint16')*256+a[...,1]
    sem=a[...,2]
    vote=inst[:,6,103:109,94:98]
    ids=int(np.bincount(vote.ravel()).argmax())
    category=int(np.bincount(sem[:,6,103:109,94:98].ravel()).argmax())
    if category not in (10,14):
        raise RuntimeError(f'Unexpected ego class {category}, instance {ids}')
    vehicle=np.isin(sem,[14,15,16,17,18,19] if category==14 else [10])
    inst[~vehicle]=0
    assert ids!=0
    hero=(inst[:,6]==ids).sum((1,2))
    np.savez_compressed(scene_dir/'instances.npz',ids=inst)
    events=[];traffic=[];side=set()
    for i,frame in enumerate(inst):
        labels,counts=np.unique(frame[6],return_counts=True)
        for v,n in zip(labels,counts):
            code=int(v)
            if code==0 or code==ids or n<24:continue
            traffic.append([i,code])
            if any(np.count_nonzero(cam==v)>=24 for cam in frame[1:6]):
                side.add(i)
                if not (frame[0]==v).any():events.append([i,code])
    q=np.array(poses)
    overlap=max([float((np.linalg.norm(q[:,None,:2]-old,axis=2).min(1)<4).mean()) for old in history] or [0])
    length=float(np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1).sum())
    failures=[]
    if hero.min()<100 or min(hero)<.6*np.median(hero) or max(dark)>.25:failures.append('occlusion')
    if length<8:failures.append('static')
    if overlap>.75:failures.append('duplicate')
    return dict(hero=ids,min_ego=int(min(hero)),max_dark=max(dark),overlap=overlap,meters=length,
        yaw=float(np.ptp(np.unwrap(np.deg2rad(q[:,2])))*180/np.pi),junction=int(q[:,3].sum()),
        side=len(side),traffic=traffic,events=events,failures=failures,poses=poses)
