"""Small synthetic occlusion case, calibrated cube faces at four independent optical centres."""
import hashlib
import json
import os
from pathlib import Path
import queue
import time

import carla
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ['RV_CAPTURE_PATH'])
assert OUT.resolve().parent == ROOT/'runs'
N, HZ, SIDE = 101, 10, 480
REEXPOSE = os.environ.get('RV_REEXPOSE')=='1'
FACES = [('forward',0,0),('left',-90,0),('right',90,0),('sky',0,90),('ground',0,-90)]
RIG = [('front',2.48,0,.85,0),('rear',-2.48,0,.85,180),
       ('left',.65,-1.14,1.15,-90),('right',.65,1.14,1.15,90)]
ACTORS = [('vehicle.tesla.model3','25,40,90'),('vehicle.carlamotors.carlacola',None),
          ('vehicle.tesla.model3','210,10,10')]


def pose(i,t):
    # Town02 westbound lane and its eastbound neighbour. Constant speed, no physics feedback.
    x, y, yaw = [(72-.55*t,105.4,180),(31+.45*t,109.4,0),(9+.45*t,109.4,0)][i]
    return carla.Transform(carla.Location(x=x,y=y,z=.222),carla.Rotation(yaw=yaw))


def setup(box):
    center = box.location
    z0 = center.z - box.extent.z
    for name,x,y,z,yaw in RIG:
        for face,az,el in FACES:
            tr = carla.Transform(carla.Location(center.x+x,center.y+y,z0+z),
                                 carla.Rotation(yaw=yaw+az,pitch=el))
            yield name+'_'+face, (SIDE,SIDE,93.), tr
    for name,rear,h,down,hfov in [('mid',10.,6.,21.,110.),('low',9.5,4.5,14.609368346053452,113.40705655564518)]:
        tr = carla.Transform(carla.Location(center.x-rear,center.y,z0+h),carla.Rotation(pitch=-down))
        yield name,(832,480,hfov),tr


def capture(world,actors,kind,ref):
    dst = OUT/kind
    dst.mkdir()
    sensors, queues, definitions = [], {}, {}
    try:
        for i,actor in enumerate(actors):
            actor.set_transform(pose(i,0))
        world.tick(60)
        for name,(w,h,fov),local in setup(actors[0].bounding_box):
            bp = world.get_blueprint_library().find('sensor.camera.'+kind)
            attrs = dict(image_size_x=w,image_size_y=h,fov=fov,sensor_tick=0.)
            if kind == 'rgb':
                attrs.update(enable_postprocess_effects='True',gamma=2.2,motion_blur_intensity=0.,
                             exposure_mode='manual',exposure_compensation=0.,shutter_speed=1200. if REEXPOSE else 200.)
            for key,v in attrs.items():
                if bp.has_attribute(key):
                    bp.set_attribute(key,str(v))
            s = world.spawn_actor(bp,local,attach_to=actors[0],attachment_type=carla.AttachmentType.Rigid)
            sensors.append(s)
            definitions[name] = dict(wh=[w,h],fov=fov,local=local.get_matrix(),attributes=s.attributes)
            queues[name] = queue.Queue()
            s.listen(queues[name].put)
        (dst/'sensors.json').write_text(json.dumps(definitions,indent=2))
        for _ in range(7):
            world.tick(60)
            time.sleep(.08)
        with (dst/'trace.jsonl').open('x') as stream:
            for t in range(-12,N):
                for i,actor in enumerate(actors):
                    actor.set_transform(pose(i,max(t,0)))
                fid = world.tick(60)
                poses = [v.get_transform().get_matrix() for v in actors]
                batch, cams, times = {}, {}, []
                for name,q in queues.items():
                    image = q.get(timeout=30)
                    while image.frame < fid:
                        image = q.get(timeout=30)
                    assert image.frame==fid
                    times.append(image.timestamp)
                    cams[name] = image.transform.get_matrix()
                    expected = np.array(poses[0]) @ definitions[name]['local']
                    np.testing.assert_allclose(cams[name],expected,rtol=0,atol=.0001)
                    buf = np.frombuffer(image.raw_data,dtype=np.uint8).reshape(image.height,image.width,4)
                    batch[name] = buf[:,:,:3].copy()
                assert np.ptp(times)<1e-7
                if t < 0:
                    continue
                transforms = np.array(poses+list(cams.values()))
                if kind=='rgb':
                    ref.append(transforms)
                else:
                    np.testing.assert_allclose(transforms,ref[t],rtol=0,atol=.0001)
                for i,m in enumerate(poses):
                    np.testing.assert_allclose(m,pose(i,t).get_matrix(),rtol=0,atol=.0001)
                record = dict(t=t,fid=fid,seconds=times[0],actors=poses,cameras=cams)
                path = dst/f'{t:03d}.npz'
                np.savez(path,**batch)
                record['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
                print(json.dumps(record),file=stream,flush=True)
        print(kind,'done',len(queues),N,flush=True)
    finally:
        for s in sensors:
            if s.is_alive:
                s.stop()
                s.destroy()
        world.tick(60)


def run():
    client = carla.Client('127.0.0.1',2200,worker_threads=4)
    client.set_timeout(120)
    assert client.get_server_version().startswith('0.9.15')
    world = client.load_world('Town02')
    world.set_weather(carla.WeatherParameters.ClearNoon)
    cfg = world.get_settings()
    cfg.synchronous_mode=True
    cfg.fixed_delta_seconds=1/HZ
    cfg.max_substeps=10
    cfg.max_substep_delta_time=.01
    cfg.no_rendering_mode=False
    world.apply_settings(cfg)
    world.tick(60)
    actors = []
    try:
        for light in world.get_actors().filter('traffic.traffic_light'):
            light.set_state(carla.TrafficLightState.Green)
            light.freeze(True)
        for i,(name,color) in enumerate(ACTORS):
            bp = world.get_blueprint_library().find(name)
            if color:
                bp.set_attribute('color',color)
            spawn = pose(i,0)
            spawn.location.z += 1.5
            actor = world.spawn_actor(bp,spawn)
            actors.append(actor)
            actor.set_simulate_physics(False)
        world.tick(60)
        info = dict(version=client.get_server_version(),weather='ClearNoon',map='Town02',
                    frames=N,hz=HZ,rig=RIG,faces=FACES,script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    actors=[dict(model=v.type_id,bbox=str(v.bounding_box),id=v.id) for v in actors])
        (OUT/'case.json').write_text(json.dumps(info,indent=2))
        ref = []
        for kind in (('rgb',) if REEXPOSE else ('rgb','depth','instance_segmentation')):
            capture(world,actors,kind,ref)
    finally:
        for v in actors:
            if v.is_alive:
                v.destroy()
        world.tick(60)
        cfg.synchronous_mode=False
        cfg.fixed_delta_seconds=None
        world.apply_settings(cfg)


if __name__=='__main__':
    run()
