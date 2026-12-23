"""Town02 development pairs. CARLA world coordinates are left handed."""
import json, os, queue, sys, hashlib
from pathlib import Path
import carla as c
import numpy as np

root = Path.cwd()
sys.path.insert(0,str(root/'work/scripts'))
from paired_capture import RIG, FACES
from space.truth_capture import launch

out = Path(os.environ['RV_CAPTURE_PATH'])
N = 100
def save(p,x):
    with p.open('x') as f:
        json.dump(x,f)

def xyz(v):
    return np.array([v.x,v.y,v.z])

def routes(m):
    found = {}
    for start in m.get_spawn_points():
        for choice in (0,-1):
            path = [m.get_waypoint(start.location)]
            for i in range(140):
                opts = sorted(path[-1].next(.4),key=lambda w:w.id)
                if not opts: break
                path.append(opts[choice])
            if len(path)!=141: continue
            yaw = np.unwrap(np.radians([w.transform.rotation.yaw for w in path]))
            if np.max(abs(np.diff(yaw)))>.13: continue
            if np.ptp(yaw)<.01 and all(not w.is_junction for w in path):
                found.setdefault('straight',path)
            if 1.4<abs(yaw[90]-yaw[10])<1.7 and np.ptp(yaw)<1.7:
                found.setdefault('turn',path)
            if len(found)==2: return found
    raise ValueError(list(found))

def ground(w, point):
    x,y,z=map(float,point)
    hits=w.cast_ray(c.Location(x,y,z+1.5),c.Location(x,y,z-1.5))
    heights=[a.location.z for a in hits if a.label==c.CityObjectLabel.Roads]
    return min(heights,key=lambda h:abs(h-z)) if heights else None

def roads(m,world):
    for a in m.generate_waypoints(1.0):
        for b in a.next(1.02):
            def edges(w):
                t=w.transform
                x=xyz(t.location)
                height=ground(world,x)
                if height is None: return None
                x[2]=height
                d=xyz(t.get_right_vector())*w.lane_width/2
                return [(x-d).tolist(),(x+d).tolist()]
            u,v=edges(a),edges(b)
            if u is None or v is None: continue
            yield [u,v,*[ [str(l.type),l.width] for l in (a.left_lane_marking,a.right_lane_marking)]]

def lut():
    v,u=np.mgrid[:640,:640]+.5-320
    r=np.hypot(u,v)
    a=r*np.pi/640
    ray=np.stack([np.cos(a),np.sin(a)*u/r,-np.sin(a)*v/r],-1)
    ray[r>320]=[1,0,0]
    rot=np.array([c.Transform(rotation=c.Rotation(yaw=y,pitch=p)).get_matrix() for _,y,p in FACES])[:,:3,:3]
    k=(ray@rot[:,:,0].T).argmax(-1)
    x,y,z=np.einsum('...i,...ij->...j',ray,rot[k]).T
    scale=240/np.tan(np.deg2rad(46.5))
    return k,(240-z.T/x.T*scale).astype(int),(240+y.T/x.T*scale).astype(int),r>320

def run():
    client=c.Client('127.0.0.1',2200)
    client.set_timeout(90)
    w=client.load_world('Town02')
    cfg=w.get_settings()
    cfg.synchronous_mode=True
    cfg.fixed_delta_seconds=.1
    w.apply_settings(cfg)
    m=w.get_map()
    tracks=routes(m)
    save(out/'roads.json',list(roads(m,w)))
    lib=w.get_blueprint_library()
    cars=[]
    for i,color in enumerate(['25,40,90','200,30,20','180,190,190']):
        bp=lib.find('vehicle.tesla.model3')
        bp.set_attribute('color',color)
        spawn=tracks['straight'][i*20].transform
        spawn.location.z+=.5
        actor=w.spawn_actor(bp,spawn)
        actor.set_simulate_physics(False)
        cars.append(actor)
    w.tick()
    box=cars[0].bounding_box
    base=xyz(box.location)-[0,0,box.extent.z]
    streams=[]
    spec={}
    def camera(name,pos,yaw,pitch,width,height,fov):
        bp=lib.find('sensor.camera.rgb')
        for key,val in dict(image_size_x=width,image_size_y=height,fov=fov,motion_blur_intensity=0,exposure_mode='manual',shutter_speed=1200,exposure_compensation=0).items():
            bp.set_attribute(key,str(val))
        tr=c.Transform(c.Location(*(base+pos)),c.Rotation(yaw=yaw,pitch=pitch))
        s=w.spawn_actor(bp,tr,attach_to=cars[0])
        q=queue.Queue()
        s.listen(q.put)
        streams.append((s,q,tr.get_matrix()))
        spec[name]=[tr.get_matrix(),s.attributes]
    for name,x,y,z,yaw in RIG:
        for face,az,el in FACES:
            camera(name+face,[x,y,z],yaw+az,el,480,480,93)
    camera('target',[-8,0,6],0,-21,1280,720,110)
    save(out/'rig.json',dict(sensors=spec,base=base.tolist(),size=(2*xyz(box.extent)).tolist(),rig=RIG,fish='equidistant 640 diameter 180deg',map='Town02',split='dev',seed=0,version=client.get_server_version()))
    k,row,col,invalid=lut()
    L=c.VehicleLightState
    events=['straight','left','right','hazard','brake','turn','turn_brake','cut','occlusion','empty']
    selected=os.environ.get('WHITE_EVENTS','straight').split(',')
    assert set(selected)<=set(events)
    save(out/'plan.json',dict(events=selected,height='Roads collision ray at lane and vehicle centers',
        seed=0,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),fps=10))
    for event in selected:
        j=events.index(event)
        folder=out/event
        folder.mkdir()
        path=tracks['turn' if event.startswith('turn') else 'straight']
        w.set_weather(c.WeatherParameters.ClearNoon if j!=6 else c.WeatherParameters.CloudyNoon)
        for t in range(-10,N):
            i=max(t,0)
            lights=[]
            active=3 if event=='occlusion' else 1 if event=='empty' else 2
            for a,car in enumerate(cars):
                raw=path[i+[0,32,16][a]].transform
                tr=c.Transform(raw.location,raw.rotation)

                if a>=active: tr.location.z-=100
                elif a==2 or (a==1 and event=='cut'):
                    frac=np.clip((i-15)/60,0,1)
                    offset=3.5*(1+np.cos(np.pi*frac))/2
                    tr.location-=tr.get_right_vector()*float(offset)
                    tr.rotation.yaw+=float(np.degrees(np.arctan(1.75*np.pi/24*np.sin(np.pi*frac))))
                if a<active:
                    h=ground(w,xyz(tr.location))
                    if h is None: raise ValueError(('no ground',event,t,a))
                    tr.location.z=h-base[2]
                car.set_transform(tr)
                brake=event in ('brake','hazard','turn_brake','occlusion') and 30<=i<70
                blink=15<=i<85 and i%10<5
                left=blink and event in ('left','hazard','turn')
                right=blink and event in ('right','hazard','cut','turn_brake')
                lights.append([brake,left,right])
                mask=sum(int(bit) for on,bit in zip(lights[-1],[L.Brake,L.LeftBlinker,L.RightBlinker]) if on)
                car.set_light_state(L(mask))
            fid=w.tick(60)
            snap=w.get_snapshot()
            assert snap.frame==fid
            poses=[snap.find(car.id).get_transform().get_matrix() for car in cars[:active]]
            imgs=[]
            times=[]
            for sensor,q,local in streams:
                im=q.get(timeout=30)
                while im.frame<fid: im=q.get(timeout=30)
                assert im.frame==fid and abs(im.timestamp-snap.timestamp.elapsed_seconds)<1e-6
                np.testing.assert_allclose(im.transform.get_matrix(),np.array(poses[0])@local,atol=.0002,rtol=0)
                times.append(round(im.timestamp*1e9))
                imgs.append(np.frombuffer(im.raw_data,np.uint8).reshape(im.height,im.width,4)[:,:,:3].copy())
            if t<0: continue
            fish=np.array([np.stack(imgs[n:n+5])[k,row,col] for n in range(0,20,5)])
            fish[:,invalid]=0
            stem=folder/f'{i:03}'
            np.save(str(stem)+'_fish.npy',fish[...,::-1].copy())
            np.save(str(stem)+'_gt.npy',imgs[-1][...,::-1].copy())
            save(stem.with_suffix('.json'),dict(frame=fid,ns=round(im.timestamp*1e9),poses=poses,ids=[car.id for car in cars[:active]],ego_request=lights[0],exposure_ns=times[:20:5]))
            save(folder/f'{i:03}_labels.json',dict(request=lights[:active],phase_valid=False))
        print(event,flush=True)
    for s,_,_ in streams: s.stop()

if __name__=='__main__':
    if os.getenv('WHITE_CHILD'): run()
    else:
        out.mkdir()
        os.environ['WHITE_CHILD']='1'
        launch(out,Path(__file__).resolve(),40*10**9)
