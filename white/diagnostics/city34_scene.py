"""One continuous Town05 display-only take. No change to the training or validation catalogs."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np

from capture import RIG, c, ground, launch, lut, out, xyz
from collect24 import digest, guard, write
from geometry import snapshot
from rebuild.codec import encode_rgb
from signals import sample

sys.path.insert(0,str(Path.cwd()/"white/side"))
from side.capture_side import cameras

# Road, lane, paint. Fixed actor trajectories belong only to this simulated shot.
LANES = [(1552,1,"15,25,50"), (1552,1,"200,34,18"), (1552,2,"200,209,219"),
         (1438,1,"40,90,190"), (1439,-2,"210,164,42"), (1551,-1,"75,92,106")]


def positions(t):
    # Arc length in metres relative to the middle of each OpenDRIVE connection.
    def queue(stop, speed, start, launch_time, cruise):
        left = max(start+3-t,0)
        approach = speed*(max(left-3,0)+min(left,3)**2/6)
        right = max(t-launch_time,0)
        return stop-approach+cruise*(max(right-3,0)+min(right,3)**2/6)
    def cross(mid):
        return 57*np.tanh((t-mid)*.16)
    return [queue(-26,7.5,2.5,8.5,6.5),queue(-17,7,2,7.9,6.6),
            queue(-18.5,8.5,3.1,8.2,5.9),cross(3.1),cross(4.9),
            queue(-18,7,1,8.1,6.9)]


def make_path(world, fleet):
    m = world.get_map()
    origins = [m.get_waypoint_xodr(road,lane,12.5) for road,lane,_ in LANES]
    assert all(w.is_junction and w.junction_id == 1427 for w in origins)
    path = []
    for i in range(201):
        row = []
        for w,s,car in zip(origins,positions(i/10),fleet):
            wp, = w.next(float(s)) if s>1e-5 else w.previous(float(-s)) if s < -1e-5 else [w]
            tr = wp.transform
            h = ground(world,xyz(tr.location))
            if h is None:
                # Road paint and seams can hide the centre ray. Require a local, flat support.
                samples = [ground(world,xyz(tr.location)+.65*np.array([a,b,0.]))
                           for a,b in ((1,0),(-1,0),(0,1),(0,-1))]
                support = [x for x in samples if x is not None and abs(x-tr.location.z)<.22]
                if len(support)<2 or np.ptp(support)>.08:
                    raise ValueError((i,s,str(tr),samples))
                h = float(np.median(support))
            tr.location.z = h-car["base"][2]
            tr.rotation.pitch = tr.rotation.roll = 0.
            row.append(tr)
        xy = np.array([xyz(tr.location)[:2] for tr in row])
        if i:
            assert np.linalg.norm(xy-last,axis=1).max()<1.1
        last = xy
        assert np.linalg.norm(xy[0]-xy[1]) > 7
        assert np.min(np.linalg.norm(xy[3:5,None]-xy[[0,1,2,5]],axis=2)) > 7
        path.append(row)
    return path


def save(i, fish, gt, witness, sr, frame):
    root = out/f"{i:03}"
    write(root.with_suffix(".json"),sr)
    desc = dict(ns=sr["ns"],frame=sr["frame"],sr=digest(root.with_suffix(".json")))
    for name,value in [("fish",fish),("reference",gt),("ego",witness)]:
        data,desc[name] = encode_rgb(value)
        with (out/f"{i:03}_{name}.png").open("xb") as f:
            f.write(data)
    write(out/f"{i:03}_pose.json",frame)
    desc["pose"] = digest(out/f"{i:03}_pose.json")
    return desc


def render(shot=None):
    town = shot.town if shot else "Town05"
    colors = shot.colors if shot else [color for _,_,color in LANES]
    client = c.Client("127.0.0.1",2200,worker_threads=2)
    client.set_timeout(90)
    world = client.load_world(town)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = .1
    world.apply_settings(settings)
    weather = c.WeatherParameters.ClearNoon
    weather.sun_altitude_angle = 48.
    weather.sun_azimuth_angle = 235.
    weather.cloudiness = 23.
    if shot:
        weather.sun_altitude_angle,weather.sun_azimuth_angle,weather.cloudiness = shot.sun
    world.set_weather(weather)
    cars,fleet = [],[]
    for color in colors:
        bp = world.get_blueprint_library().find("vehicle.tesla.model3")
        bp.set_attribute("color",color)
        for spot in world.get_map().get_spawn_points():
            vehicle = world.try_spawn_actor(bp,spot)
            if vehicle:
                break
        assert vehicle
        vehicle.set_simulate_physics(False)
        cars.append(vehicle)
        box = vehicle.bounding_box
        fleet.append(dict(model="tesla.model3",base=(xyz(box.location)-[0,0,box.extent.z]).tolist(),
                          size=(2*xyz(box.extent)).tolist(),color=color))
    world.tick()
    path = shot.path(world,fleet) if shot else make_path(world,fleet)
    # Only the ego needs a lamp witness. Reference is saved separately for visual QA.
    streams,spec = cameras(world,cars[:1],np.array(fleet[0]["base"]))
    rig = dict(sensors=spec,fleet=fleet,base=fleet[0]["base"],size=fleet[0]["size"],rig=RIG,
               version=client.get_server_version(),map=town,split="display")
    write(out/"rig.json",rig)
    signals = []
    for lamp in world.get_actors().filter("traffic.traffic_light*"):
        p = lamp.get_location()
        if np.hypot(p.x+49,p.y-1)>34 and not shot:
            continue
        lanes = lamp.get_stop_waypoints()
        if lanes:
            lamp.freeze(True)
            signals.append((lamp,abs(lanes[0].transform.get_forward_vector().y)>.7))
    k,r,col,invalid = lut()
    ctrl = c.VehicleLightState
    prev,old = None,[True]*3
    frames,pending = [],deque()
    with ThreadPoolExecutor(4) as pool:
        for t in range(-12,201):
            if shot:
                if t==-12:
                    for lamp,vertical in signals:
                        lamp.set_state(c.TrafficLightState.Green if vertical==shot.vertical else c.TrafficLightState.Red)
                requests = shot.lights(t)
            elif t in (-12,52,64,78):
                for lamp,vertical in signals:
                    state = (c.TrafficLightState.Green if (vertical and t>=78) or (not vertical and t<52)
                             else c.TrafficLightState.Yellow if not vertical and t==52 else c.TrafficLightState.Red)
                    lamp.set_state(state)
            if not shot:
                brake = [25<=t<85,20<=t<79,31<=t<82,False,False,10<=t<81]
                requests = [[on,False,False] for on in brake]
            cmds = []
            for car,tr,(brake,left,right) in zip(cars,path[max(0,t)],requests,strict=True):
                flags = ctrl.Brake if brake else ctrl.NONE
                if left:
                    flags = ctrl(flags | ctrl.LeftBlinker)
                if right:
                    flags = ctrl(flags | ctrl.RightBlinker)
                cmds.extend([c.command.ApplyTransform(car.id,tr),
                             c.command.SetVehicleLightState(car.id,flags)])
            assert not any(r.has_error() for r in client.apply_batch_sync(cmds,False))
            fid = world.tick(60)
            snap = world.get_snapshot()
            poses = [snap.find(car.id).get_transform().get_matrix() for car in cars]
            assert snap.frame == fid
            np.testing.assert_allclose(poses,[tr.get_matrix() for tr in path[max(0,t)]],atol=.0002,rtol=0)
            imgs,times = [],[]
            for sensor,q,local,owner in streams:
                im = q.get(timeout=30)
                while im.frame < fid:
                    im = q.get(timeout=30)
                assert im.frame==fid and abs(im.timestamp-snap.timestamp.elapsed_seconds)<1e-6
                np.testing.assert_allclose(im.transform.get_matrix(),np.array(poses[owner])@local,atol=.0002,rtol=0)
                times.append(round(im.timestamp*1e9))
                if len(imgs)<22:
                    imgs.append(np.frombuffer(im.raw_data,"u1").reshape(im.height,im.width,4)[:,:,:3].copy())
            if t<0:
                continue
            assert len(times)==24 and len(set(times))==1
            if t:
                assert fid==previous_id+1 and abs(times[0]-last_ns-10**8)<1000
            previous_id,last_ns = fid,times[0]
            frame = dict(frame=fid,ns=times[0],sensor_ns=times,ids=[car.id for car in cars],
                         poses=poses,ego_request=requests[0])
            sr,prev,_ = snapshot(frame,rig,prev)
            witness = imgs[21][140:200,180:460,::-1].copy()
            meter = sample(witness,frame["ego_request"],old)
            old = frame["ego_request"]
            sr.update(ego_lights=meter["state"],ego_valid=meter["valid"])
            fish = np.stack([np.stack(imgs[j:j+5])[k,r,col] for j in range(0,20,5)])
            fish[:,invalid] = 0
            pending.append(pool.submit(save,t,fish[...,::-1],imgs[20][...,::-1],witness,sr,frame))
            if len(pending)>=8:
                frames.append(pending.popleft().result())
        frames.extend(job.result() for job in pending)
    for sensor,*_ in streams:
        sensor.stop()
    files = [Path(__file__),Path("white/capture.py"),Path("white/side/capture_side.py"),
             Path("white/signals.py"),Path("white/geometry.py"),Path("white/rebuild/codec.py")]
    if shot:
        files.append(shot.source)
        files.append(Path(__file__).with_name("city35_run.sh"))
    write(out/"take.json",dict(rig=digest(out/"rig.json"),frames=frames,render=200,endpoint=200,
          fps=10,signals=len(signals),source={str(p.relative_to(Path.cwd()) if p.is_absolute() else p):digest(p) for p in files}))
    print(town,len(frames),"ticks",len(signals),"lights")


if __name__=="__main__":
    if os.getenv("CITY34_CHILD"):
        render()
    else:
        guard(25_000_000_000)
        os.environ["CITY34_CHILD"] = "1"
        launch(out,Path(__file__).resolve(),25_000_000_000)
