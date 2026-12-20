"""One predeclared Town01 drive. All source and reference sensors replay the same poses."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import carla
import numpy as np
from truth_capture import launch

root = Path.cwd()
run = root/'runs'/os.environ['TRANSFER']
assert run.parent==root/'runs' and run.name.isidentifier()
raw = run/'raw'
os.environ['RV_CAPTURE_PATH'] = str(run)
os.environ['RV_REEXPOSE'] = '1'
sys.path.insert(0,str(root/'work/scripts'))
import paired_capture as cap

original_setup = cap.setup
vehicles = [cap.ACTORS[0],cap.ACTORS[2],cap.ACTORS[1],('vehicle.audi.tt','240,240,240')]
ground = None


def trace(s,r):
    # Town01, westbound road 12, right onto northbound road 23.
    a = min(math.pi/2,max(0.,s/r))
    x = 101.42-min(s,0.)-r*math.sin(a)
    y = 186.12+r*math.cos(a)-max(0.,s-r*math.pi/2)
    return x,y,180+math.degrees(a)


def pose(i,t):
    s = .55*t-74
    x,y,yaw = (trace(s,9.02),trace(s+14,9.02),
               (129+.45*t,199.14,0),trace(50-.27*t,13.02))[i]
    if i==3:
        yaw -= 180
    return carla.Transform(carla.Location(x,y,ground+.022),carla.Rotation(yaw=yaw))


def setup(box):
    for name,wh,local in original_setup(box):
        if name not in ('mid','low'):
            yield name,wh,local
    c = box.location
    yield 'mid',(832,480,110.),carla.Transform(
        carla.Location(c.x-8,c.y,c.z-box.extent.z+6.),carla.Rotation(pitch=-21.))


def render():
    global ground
    cap.OUT,cap.pose,cap.setup,cap.N = raw,pose,setup,201
    client = carla.Client('127.0.0.1',2200,worker_threads=4)
    client.set_timeout(120)
    assert client.get_server_version().startswith('0.9.15')
    w = client.load_world('Town01')
    w.set_weather(carla.WeatherParameters.ClearNoon)
    cfg = w.get_settings()
    cfg.synchronous_mode,cfg.fixed_delta_seconds = True,1/cap.HZ
    cfg.max_substeps,cfg.max_substep_delta_time = 10,.01
    cfg.no_rendering_mode = False
    w.apply_settings(cfg)
    w.tick(60)
    actors = []
    try:
        for light in w.get_actors().filter('traffic.traffic_light'):
            light.set_state(carla.TrafficLightState.Green)
            light.freeze(True)
        floor = w.cast_ray(carla.Location(175.,195.14,2.),carla.Location(175.,195.14,-2.))
        print('Road surface measurements',[(str(f.label),f.location.z) for f in floor],flush=True)
        ground = max(f.location.z for f in floor if abs(f.location.z)<.5)
        for i,(name,color) in enumerate(vehicles):
            bp = w.get_blueprint_library().find(name)
            if color:
                bp.set_attribute('color',color)
            start = pose(i,0)
            start.location.z += 1.5
            v = w.spawn_actor(bp,start)
            actors.append(v)
            v.set_simulate_physics(False)
        w.tick(60)
        case = dict(version=client.get_server_version(),weather='ClearNoon',map='Town01',
                    frames=cap.N,hz=cap.HZ,rig=cap.RIG,faces=cap.FACES,rear_m=8,ground=ground,
                    actors=[dict(model=v.type_id,bbox=str(v.bounding_box),id=v.id) for v in actors])
        (raw/'case.json').write_text(json.dumps(case,indent=2))
        ref = []
        for kind in ('rgb','depth','instance_segmentation'):
            cap.capture(w,actors,kind,ref)
    finally:
        for v in actors:
            if v.is_alive:
                v.destroy()
        w.tick(60)
        cfg.synchronous_mode,cfg.fixed_delta_seconds = False,None
        w.apply_settings(cfg)


if __name__=='__main__':
    if __file__==os.environ.get('RV_TRANSFER_RENDER'):
        render()
    else:
        raw.mkdir()
        scripts = [Path(__file__),Path(cap.__file__),Path(__file__).with_name('truth_capture.py')]
        scripts += [run.with_name(run.name+'_'+tag)/'kit/SHA256SUMS' for tag in ('straight','turn')]
        (raw/'before.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                                                  for p in scripts},indent=2))
        os.environ['RV_TRANSFER_RENDER'] = str(Path(__file__).resolve())
        launch(raw,Path(__file__).resolve(),30*10**9)
