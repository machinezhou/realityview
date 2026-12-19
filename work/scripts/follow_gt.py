"""One synchronous CARLA world per route, three native RGB sensors. No learner."""
from pathlib import Path
from itertools import product
import hashlib, json, math, os, queue, random, subprocess, time
import carla
import numpy as np
from scale_capture_helpers import adjacent

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ['RV_CAPTURE_PATH'])
assert OUT.resolve().parent == ROOT/'runs'
W, H, FPS, N = 960, 540, 20, 240
FF = ROOT/'.conda/envs/g3_train/bin/ffmpeg'
ROUTES = [('straight', 23, 20261220), ('turn', 68, 20261229)]


def rig(box):
    # Match projected box area and midpoint, keeping the central candidate exactly.
    c, e = box.location, box.extent
    def size(d, h, down, fov):
        a = math.radians(down)
        f = W/2/math.tan(math.radians(fov/2))
        px = []
        for x,y,z in product([-e.x,e.x],[-e.y,e.y],[0,2*e.z]):
            depth = (d+x)*math.cos(a)+(h-z)*math.sin(a)
            px.append([W/2+f*y/depth,H/2+f*((h-z)*math.cos(a)-(d+x)*math.sin(a))/depth])
        pts = np.array(px)
        return np.ptp(pts, axis=0).prod(), (pts.min(0)+pts.max(0))[1]/2
    area, mid = size(10,6,21,110)
    for key,h,d in [('low',4.5,9.5),('base',6,10),('high',8,10.5)]:
        down, fov = 21.,110.
        if key!='base':
            for _ in range(12):
                a,m = size(d,h,down,fov)
                fov = math.degrees(2*math.atan(math.tan(math.radians(fov/2))*math.sqrt(a/area)))
                down += math.degrees(math.atan((m-mid)*2*math.tan(math.radians(fov/2))/W))
        a,m = size(d,h,down,fov)
        assert abs(a/area-1)<.001 and abs(m-mid)<.1
        yield key,dict(rear_m=d,height_m=h,down_deg=down,hfov_deg=fov,box_px2=a,mid_y=m,
                       xyz=[c.x-d,c.y,c.z-e.z+h],yaw=0,roll=0,pitch=-down)


def frame(queues,world):
    fid = world.tick(60)
    images = {}
    for name,q in queues.items():
        im = q.get(timeout=30)
        while im.frame<fid:
            im = q.get(timeout=30)
        assert im.frame==fid
        images[name]=im
    assert np.ptp([v.timestamp for v in images.values()])<1e-8
    return fid,images


def run(client,name,spawn,seed):
    target=OUT/name
    target.mkdir()
    random.seed(seed)
    world=client.load_world('Town02')
    world.set_weather(carla.WeatherParameters.ClearNoon)
    cfg=world.get_settings()
    cfg.synchronous_mode=True
    cfg.fixed_delta_seconds=1/FPS
    cfg.no_rendering_mode=False
    cfg.substepping=True
    cfg.max_substeps=5
    cfg.max_substep_delta_time=.01
    world.apply_settings(cfg)
    world.tick(60)
    tm=client.get_trafficmanager(8200)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(seed)
    for light in world.get_actors().filter('traffic.traffic_light'):
        light.set_state(carla.TrafficLightState.Green)
        light.freeze(True)
    bps=world.get_blueprint_library()
    road=world.get_map()
    spawns=road.get_spawn_points()
    actors,sensors,queues,writers=[],[],{},{}
    try:
        bp=bps.find('vehicle.tesla.model3')
        bp.set_attribute('role_name','hero')
        bp.set_attribute('color','30,60,150')
        ego=world.spawn_actor(bp,spawns[spawn])
        actors.append(ego)
        world.tick(60)
        ego.set_autopilot(True,8200)
        tm.auto_lane_change(ego,False)
        tm.vehicle_percentage_speed_difference(ego,25)
        choices=[v for v in bps.filter('vehicle.*') if v.has_attribute('number_of_wheels')
                 and v.get_attribute('number_of_wheels').as_int()==4]
        adjacent(world,road,ego,actors,tm,choices,seed)
        for t in random.sample(spawns,17-len(actors)):
            v=world.try_spawn_actor(random.choice(choices),t)
            if v:
                actors.append(v)
                world.tick(60)
                v.set_autopilot(True,8200)
        cameras=dict(rig(ego.bounding_box))
        print(name, cameras,flush=True)
        info=dict(map='Town02',spawn=spawn,seed=seed,weather='ClearNoon',fps=FPS,frames=N,
                  version=client.get_server_version(),bbox=str(ego.bounding_box),ego=ego.type_id,
                  cameras=cameras,actors=[v.type_id for v in actors],attributes={})
        for key,p in cameras.items():
            t=carla.Transform(carla.Location(*p['xyz']),carla.Rotation(pitch=p['pitch']))
            for label,kind,k in [(key,'rgb',1),(key+'_id','instance_segmentation',2)]:
                bp=bps.find('sensor.camera.'+kind)
                attrs=dict(image_size_x=W//k,image_size_y=H//k,fov=p['hfov_deg'],sensor_tick=0.0)
                if k==1:
                    attrs.update(enable_postprocess_effects='True',gamma=2.2,motion_blur_intensity=0.0)
                for a,b in attrs.items():
                    bp.set_attribute(a,str(b))
                s=world.spawn_actor(bp,t,attach_to=ego,attachment_type=carla.AttachmentType.Rigid)
                sensors.append(s)
                info['attributes'][label]=s.attributes
                queues[label]=queue.Queue()
                s.listen(queues[label].put)
            writers[key]=subprocess.Popen([str(FF),'-v','error','-nostdin','-n','-f','rawvideo',
                    '-s',f'{W}x{H}','-r',str(FPS),'-pix_fmt','bgr24','-i','pipe:0','-c:v','libx264rgb',
                    '-crf','0','-threads','3','-preset','veryfast',str(target/(key+'.mkv'))],stdin=subprocess.PIPE)
        (target/'setup.json').write_text(json.dumps(info,indent=2))
        for _ in range(10):
            world.tick(60)
            time.sleep(.1)
        for _ in range(30):
            frame(queues,world)
        ids={}
        masks=[]
        with (target/'frames.jsonl').open('x') as file:
            for i in range(N):
                fid,images=frame(queues,world)
                pose=ego.get_transform()
                row=dict(n=i,world=fid,pose=pose.get_matrix(),yaw=pose.rotation.yaw,
                         junction=road.get_waypoint(pose.location).is_junction,
                         traffic=[v.get_transform().get_matrix() for v in actors[1:]],views={})
                labels=[]
                for key in cameras:
                    im=images[key]
                    bgr=np.frombuffer(im.raw_data,np.uint8).reshape(H,W,4)[:,:,:3].tobytes()
                    writers[key].stdin.write(bgr)
                    raw=np.frombuffer(images[key+'_id'].raw_data,np.uint8).reshape(H//2,W//2,4)
                    label=raw[:,:,0].astype(np.uint16)*256+raw[:,:,1]
                    label[~np.isin(raw[:,:,2],[10,14,15,16,17,18,19])]=0
                    labels.append(label)
                    if i==0:
                        y=int(cameras[key]['mid_y']/2)
                        ids[key]=int(np.bincount(label[y-3:y+4,236:245].ravel()).argmax())
                    tag=ids[key]
                    yy,xx=np.where(label==tag) if tag else ([],[])
                    row['views'][key]=dict(id=im.frame,t=im.timestamp,c2w=im.transform.get_matrix(),
                        bgr_sha256=hashlib.sha256(bgr).hexdigest(),ego_id=tag,area=len(xx)*4,
                        centroid=[2*float(np.mean(xx))+1,2*float(np.mean(yy))+1] if len(xx) else None,
                        other_px=int(np.count_nonzero((label!=0)&(label!=tag)))*4)
                masks.append(labels)
                print(json.dumps(row),file=file)
        np.savez_compressed(target/'vehicles.npz',ids=np.asarray(masks))
        print('Complete',name,ids,flush=True)
    finally:
        for s in sensors:
            if s.is_alive:
                s.stop()
                s.destroy()
        for v in actors:
            if v.is_alive:
                v.set_autopilot(False,8200)
        world.tick(60)
        for v in actors:
            if v.is_alive:
                v.destroy()
        tm.set_synchronous_mode(False)
        cfg.synchronous_mode=False
        cfg.fixed_delta_seconds=None
        world.apply_settings(cfg)
        for proc in writers.values():
            proc.stdin.close()
        codes=[proc.wait() for proc in writers.values()]
        if any(codes):
            raise RuntimeError(codes)


if __name__=='__main__':
    client=carla.Client('127.0.0.1',2200,worker_threads=2)
    client.set_timeout(120)
    assert client.get_server_version().startswith('0.9.15')
    for spec in ROUTES:
        run(client,*spec)
