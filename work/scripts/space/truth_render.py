"""Independent 8 m target replay. Does not record or overwrite any source observation."""
import hashlib
import json
import os
from pathlib import Path
import queue
import sys
import time

import carla
import numpy as np

ROOT = Path.cwd()
DEST = ROOT/'runs/space01/truth_8m'
os.environ['RV_CAPTURE_PATH'] = str(DEST.parent)
sys.path.insert(0,str(ROOT/'work/scripts'))
from paired_capture import ACTORS, HZ, N, pose


def record(world, actors):
    references = []
    for stream in ('paired_02/depth','paired_02/instance_segmentation','paired_exposure/rgb'):
        path = ROOT/'runs'/stream/'trace.jsonl'
        records = [json.loads(l) for l in path.read_text().splitlines()]
        assert [a['t'] for a in records]==list(range(N))
        references.append(records)
    bbox = actors[0].bounding_box
    center = bbox.location
    local = carla.Transform(carla.Location(center.x-8.,center.y,center.z-bbox.extent.z+6.),
                            carla.Rotation(pitch=-21.))
    sensors, queues, definitions = [], {}, {}
    try:
        for i,actor in enumerate(actors):
            actor.set_transform(pose(i,0))
        world.tick(60)
        for kind in ('depth','instance_segmentation','rgb'):
            bp = world.get_blueprint_library().find('sensor.camera.'+kind)
            attrs = dict(image_size_x=832,image_size_y=480,fov=110.,sensor_tick=0.)
            if kind=='rgb':
                attrs.update(enable_postprocess_effects='True',gamma=2.2,motion_blur_intensity=0.,
                             exposure_mode='manual',exposure_compensation=0.,shutter_speed=1200.)
            for key,v in attrs.items():
                if bp.has_attribute(key):
                    bp.set_attribute(key,str(v))
            sensor = world.spawn_actor(bp,local,attach_to=actors[0],attachment_type=carla.AttachmentType.Rigid)
            sensors.append(sensor)
            definitions[kind] = dict(wh=[832,480],fov=110.,local=local.get_matrix(),attributes=sensor.attributes)
            queues[kind] = queue.Queue()
            sensor.listen(queues[kind].put)
        (DEST/'sensors.json').write_text(json.dumps(definitions,indent=2))
        for _ in range(7):
            world.tick(60)
            time.sleep(.08)
        with (DEST/'trace.jsonl').open('x') as stream:
            for t in range(-12,N):
                for i,actor in enumerate(actors):
                    actor.set_transform(pose(i,max(t,0)))
                fid = world.tick(60)
                transforms = [v.get_transform().get_matrix() for v in actors]
                batch, cams, times = {}, {}, []
                for name,q in queues.items():
                    image = q.get(timeout=30)
                    while image.frame < fid:
                        image = q.get(timeout=30)
                    assert image.frame==fid
                    times.append(image.timestamp)
                    cams[name] = image.transform.get_matrix()
                    np.testing.assert_allclose(cams[name],np.array(transforms[0])@local.get_matrix(),
                                               rtol=0,atol=.0001)
                    batch[name] = np.frombuffer(image.raw_data,'uint8').reshape(480,832,4)[:,:,:3].copy()
                assert np.ptp(times)<1e-7
                if t < 0:
                    continue
                if t==0:
                    base = times[0]
                for trace in references:
                    np.testing.assert_allclose(transforms,trace[t]['actors'],rtol=0,atol=.0001)
                    assert abs(times[0]-base-(trace[t]['seconds']-trace[0]['seconds']))<1e-5
                info = dict(t=t,fid=fid,seconds=times[0],actors=transforms,cameras=cams)
                path = DEST/f'{t:03d}.npz'
                np.savez(path,**batch)
                info['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
                print(json.dumps(info),file=stream,flush=True)
        print('8 m target only',N,'frames',flush=True)
    finally:
        for sensor in sensors:
            if sensor.is_alive:
                sensor.stop()
                sensor.destroy()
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
                    frames=N,hz=HZ,rear_m=8,script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    actors=[dict(model=v.type_id,bbox=str(v.bounding_box),id=v.id) for v in actors])
        (DEST/'case.json').write_text(json.dumps(info,indent=2))
        record(world,actors)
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
