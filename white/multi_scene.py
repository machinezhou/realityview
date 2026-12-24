"""Frozen pilot split. Choose short paths without consulting target images."""
import os
import numpy as np
from capture import xyz,ground,save,c

# event name, route family, m per frame, lead gap in steps, altitude, cloud, wet, lamp mode
PLAN={
'Town01':[('avenue','straight',.53,26,50,15,0,'off'),
          ('avenue_left','straight',.53,26,50,15,0,'left'),
          ('bend','curve',.36,30,24,75,20,'brake')],
'Town02':[('follow','straight',.4,20,60,40,0,'right'),
          ('grove','curve',.38,30,38,25,0,'both')],
'Town03':[('cross','curve',.4,24,38,65,10,'off'),
          ('cross_right','curve',.4,24,38,65,10,'right'),
          ('city','straight',.55,30,65,10,0,'brake')],
'Town04':[('occlusion','merge',.48,32,45,40,0,'hazard'),
          ('open','free',.72,26,27,80,35,'empty')],
'Town05':[('validation','straight',.5,26,38,35,0,'left'),
          ('valcurve','curve',.36,28,55,60,15,'both')]}
COLORS=['200,30,20','40,105,180','210,185,120','215,220,225','100,155,80']


def choose(m,w,plan,avoid=()):
    # Reject paths that drive the elevated virtual camera through signal heads.
    heads=np.array([xyz(o.bounding_box.location) for o in
                    w.get_environment_objects(c.CityObjectLabel.TrafficLight)])
    paths={}
    import json
    used=[]
    for file in avoid:
        with open(file) as f:
            used.extend(np.array(v)[:,3:6] for v in json.load(f).values())
    for event,kind,step,gap,*_ in plan:
        family=kind.split('_')[0]
        if kind in paths:continue
        candidates=[]
        # Order candidates independently per route, then apply geometric tests.
        for st in sorted(m.get_spawn_points()+([a.transform for a in m.generate_waypoints(8.)] if family in ('merge','slope') else []),key=lambda t:(t.location.x,t.location.y)):
            for selector in [0,-1]:
                p=[m.get_waypoint(st.location)]
                for _ in range(135):
                    opts=sorted(p[-1].next(step),key=lambda a:a.id)
                    if not opts:break
                    p.append(opts[selector])
                if len(p)!=136:continue
                yaw=np.unwrap(np.radians([a.transform.rotation.yaw for a in p]))
                if np.max(abs(np.diff(yaw)))>.135:continue
                xyzs=np.array([xyz(a.transform.location) for a in p])
                if any((np.linalg.norm(xyzs[:100:2,None,:2]-q[None,:100:2,:2],axis=-1).min(1)<3).mean()>=.25 for q in used):continue
                if family=='merge':
                    if np.ptp(yaw)>.06:continue
                    def good(a):
                        b=a.get_left_lane()
                        return b and b.lane_type==c.LaneType.Driving and b.lane_id*a.lane_id>0 and not a.is_junction
                    if not all(good(a) for a in p[32:80:4]):continue
                angle=np.ptp(yaw[:100])
                cost=abs(angle-1.55) if family=='curve' else angle
                if family=='bend':cost=abs(angle-.7)
                if family=='slope':cost=-np.ptp(xyzs[:100,2])
                else:cost+=min(2,np.ptp(xyzs[:,2])*10)
                if avoid:
                    if any(0.1<=abs(a.transform.rotation.pitch)<.16 for a in p):continue
                    cost+=np.random.default_rng(int(p[0].id)).random()*.04
                cost+=2*max(0,abs(yaw[20]-yaw[0])-.05)
                candidates.append((cost,p,xyzs))
        for cost,p,xyzs in sorted(candidates,key=lambda r:r[0]):
            if len(heads):
                camera=xyzs[:100]-np.array([xyz(a.transform.get_forward_vector()) for a in p[:100]])*8
                camera[:,2]+=6
                if np.linalg.norm(camera[:,None,:]-heads[None,:,:],axis=2).min()<1.8:continue
            if any(ground(w,pos) is None for pos in xyzs):continue
            if family=='merge':
                ok=True
                for i in range(100):
                    for off in (16,32):
                        a=p[i+off].transform
                        dist=3.5*(1+np.cos(np.pi*np.clip((i-15)/60,0,1)))/2
                        if ground(w,xyz(a.location)-dist*xyz(a.get_right_vector())) is None:ok=False
                if not ok:continue
            paths[kind]=p
            used.append(xyzs)
            break
        else:raise ValueError(('no valid route',event))
    return paths


def inventory(w,client,out):
    rows=[]
    for obj in w.get_environment_objects(c.CityObjectLabel.Any):
        box=obj.bounding_box
        rows.append(dict(id=str(obj.id),name=obj.name,label=str(obj.type),
            pose=obj.transform.get_matrix(),center=xyz(box.location).tolist(),
            half=xyz(box.extent).tolist(),axes=c.Transform(rotation=box.rotation).get_matrix()))
    save(out/'inventory.json',dict(map=w.get_map().name,version=client.get_server_version(),
        objects=rows,lamps=[[l.id,xyz(l.location).tolist()] for l in w.get_lightmanager().get_all_lights()]))


def schedule(mode,a,i):
    if a==0:return [42<=i<64,False,False]
    if mode.startswith('traffic'):
        # Two distinct requests separated by an unlit interval.
        variant=int(mode[-1])
        first=8<=i<37
        second=55<=i<88
        return [24<=i<49 or (variant==2 and 70<=i<87),
                first if variant%2 else second,second if variant%2 else first]
    blink=10<=i<88
    return [mode in ('both','brake','hazard') and 27<=i<62,
            blink and mode in ('left','both','hazard'),blink and mode in ('right','hazard')]


def label(folder,i,imgs,poses,rig):
    # Instance identifiers are recovered from same-tick segmented car interiors.
    b,g,r=imgs[-2].transpose(2,0,1)
    code=(b.astype('u2')<<8)+g
    b,g,d=imgs[-1].transpose(2,0,1)
    z=(d+g.astype('u4')*256+b.astype('u4')*65536)*(1e6/16777215)
    np.savez_compressed(folder/f'{i:03}_seg.npz',semantic=r,code=np.where(r==14,code,0),
                        depth=np.where(r==14,z,0).clip(0,65535).astype('u2'))
