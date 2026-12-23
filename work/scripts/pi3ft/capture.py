"""New, metric synthetic labels. Scripted snapshots; UE render ticks are NOT the trajectory clock."""
import os,sys,math,random,queue,time
import carla
import numpy as np
import hashlib
from pathlib import Path
from core import RUN,ROOT,DATA,SEED,pin,put,read
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
sys.path.insert(0,str(ROOT/'work/scripts/space'))
from truth_capture import launch
OUT=DATA/'carla'
TOWNS={'train':['Town03','Town04','Town05','Town10HD'],'val':['Town06'],'test':['Town07']}
WEATHER=['ClearNoon','CloudyNoon','WetNoon','ClearSunset','SoftRainNoon']
RIG=[(2.48,0,.85,0),(-2.48,0,.85,180),(.65,-1.14,1.15,-90),(.65,1.14,1.15,90)]
W,H=504,294
def route_plan(mp,town,split,n):
    rng=random.Random(str(SEED)+town)
    starts=mp.get_spawn_points()
    rng.shuffle(starts)
    routes=[]
    for start in starts:
        wp=mp.get_waypoint(start.location)
        step=rng.choice([2.4,3.,3.6,4.2,4.8])
        track=[wp]
        for i in range(30):
            choices=sorted(track[-1].next(step),key=lambda x:x.id)
            if not choices:break
            track.append(rng.choice(choices))
        if len(track)<31:continue
        coords=np.array([[q.transform.location.x,q.transform.location.y,q.transform.location.z] for q in track])
        if np.min(np.linalg.norm(coords[5:]-coords[:-5],axis=1))<7:continue
        if np.max(np.linalg.norm(np.diff(coords,axis=0),axis=1))>step*1.6:continue
        if any(np.linalg.norm(coords[0]-np.array(q['xyz'][0]))<12 for q in routes):continue
        poses=[]
        for q in track:
            t=q.transform
            poses.append([t.location.x,t.location.y,t.location.z+.03,t.rotation.pitch,t.rotation.yaw,t.rotation.roll])
        routes.append(dict(town=town,split=split,id='%s_%02d'%(town,len(routes)),xyz=coords.tolist(),
                       step=step,poses=poses,offset=rng.randint(4,6),weather=WEATHER[len(routes)%len(WEATHER)]))
        if len(routes)==n:return routes
    raise RuntimeError(('short route inventory',town,len(routes)))
def tr(v):
    return carla.Transform(carla.Location(*v[:3]),carla.Rotation(pitch=v[3],yaw=v[4],roll=v[5]))
def collect(client,town,split,count):
    w=client.load_world(town)
    cfg=w.get_settings()
    cfg.synchronous_mode=True
    cfg.fixed_delta_seconds=.1
    cfg.max_substeps=10
    cfg.max_substep_delta_time=.01
    cfg.no_rendering_mode=False
    w.apply_settings(cfg)
    w.tick(60)
    actors=[];cams=[];locals_=[];streams=[]
    try:
        p=OUT/(town+'.json')
        if not p.exists():put(p,route_plan(w.get_map(),town,split,count))
        routes=read(p)
        assert len(routes)==count
        library=w.get_blueprint_library()
        for i,model in enumerate(('vehicle.tesla.model3','vehicle.audi.tt')):
            bp=library.find(model)
            bp.set_attribute('color','25,40,90' if i==0 else '185,195,200')
            a=w.spawn_actor(bp,tr(routes[0]['poses'][i*5]))
            actors.append(a)
            a.set_simulate_physics(False)
        w.tick(60)
        b=actors[0].bounding_box
        for x,y,z,yaw in RIG:
            for angle in (-32.,32.):
                local=tr([b.location.x+x,b.location.y+y,b.location.z-b.extent.z+z,-14.,yaw+angle,0.])
                for kind in ['rgb','depth']:
                    bp=library.find('sensor.camera.'+kind)
                    attrs=dict(image_size_x=W,image_size_y=H,fov=115.,sensor_tick=0.)
                    if kind=='rgb':
                        attrs.update(enable_postprocess_effects='True',gamma=2.2,motion_blur_intensity=0.,
                                     exposure_mode='manual',exposure_compensation=0.,shutter_speed=1200.)
                    for key,v in attrs.items():
                        if bp.has_attribute(key):bp.set_attribute(key,str(v))
                    s=w.spawn_actor(bp,local,attach_to=actors[0],attachment_type=carla.AttachmentType.Rigid)
                    cams.append(s);locals_.append(local.get_matrix());streams.append(queue.Queue())
                    s.listen(streams[-1].put)
        pin(OUT/(town+'_rig.json'),dict(town=town,version=client.get_server_version(),rig=RIG,
              local=locals_,attributes=[s.attributes for s in cams[:2]],source=sha(__file__)))
        for idx,route in enumerate(routes):
            folder=OUT/route['id']
            if (folder/'frames.json').exists():continue
            if folder.exists():
                folder.rename(OUT/(route['id']+'_incomplete_'+str(time.time_ns())))
            folder.mkdir()
            w.set_weather(getattr(carla.WeatherParameters,route['weather']))
            frames=[]
            for t in range(-7,25):
                now=max(t,0)
                for actor,off in zip(actors,[0,route['offset']]):
                    actor.set_transform(tr(route['poses'][now+off]))
                fid=w.tick(60)
                if t<0:continue
                ego=actors[0].get_transform().get_matrix()
                rgb=[];depth=[];poses=[];times=[]
                for i,q in enumerate(streams):
                    im=q.get(timeout=30)
                    while im.frame<fid:im=q.get(timeout=30)
                    assert im.frame==fid
                    mat=im.transform.get_matrix()
                    assert np.max(abs(np.asarray(mat)-np.asarray(ego)@locals_[i]))<.00035
                    times.append(im.timestamp)
                    buf=np.frombuffer(im.raw_data,np.uint8).reshape(H,W,4)
                    if i%2:
                        assert np.max(abs(np.asarray(mat)-poses[-1]))<1e-5
                        depth.append(buf[:,:,:3].copy())
                    else:
                        poses.append(np.array(mat))
                        rgb.append(buf[:,:,2::-1].copy())
                assert np.ptp(times)<1e-6
                path=folder/f'{t:02d}.npz'
                np.savez(path,rgb=np.stack(rgb),depth_bgr=np.stack(depth),world=np.stack(poses))
                frames.append(dict(file=path.name,t=t*.6,frame=fid,render_time=times[0],sha=sha(path)))
            put(folder/'frames.json',frames)
            print(route['id'],time.time(),flush=True)
        return [x['id'] for x in routes]
    finally:
        for s in cams:
            if s.is_alive:s.stop();s.destroy()
        for v in actors:
            if v.is_alive:v.destroy()
        cfg.synchronous_mode=False
        cfg.fixed_delta_seconds=None
        w.apply_settings(cfg)
def render():
    client=carla.Client('127.0.0.1',2200,worker_threads=4)
    client.set_timeout(160)
    assert client.get_server_version().startswith('0.9.15')
    result={}
    for split,towns in TOWNS.items():
        result[split]=[]
        for town in towns:
            num=15 if split=='train' else 3
            if (OUT/(town+'.json')).exists():
                names=[r['id'] for r in read(OUT/(town+'.json'))]
                if all((OUT/name/'frames.json').exists() for name in names):
                    result[split].extend(names)
                    continue
            result[split].extend(collect(client,town,split,num))
    pin(OUT/'split.json',result)
if __name__=='__main__':
    if os.environ.get('PI3FT_RENDER')=='1':render()
    else:
        OUT.mkdir(exist_ok=True)
        work=RUN/('capture_'+str(time.time_ns()))
        work.mkdir()
        os.environ['PI3FT_RENDER']='1'
        launch(work,Path(__file__).resolve(),15*10**9)
