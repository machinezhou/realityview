"""Capture supplemental CARLA passes and feed the unmodified production pairing pipeline."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import queue
import subprocess
import sys

import numpy as np

from capture import c, RIG, FACES, lut, launch, out, xyz
from collect23 import colors
from collect24 import digest, guard, read, write
from diagnostics.lot_capture import place
from multi_scene import label
from plan_side import axis, CACHE, SEED

COUNT = 42  # 40 training and two separate development passes
RESERVE = 120 * 10**9


class Unsuitable(Exception):
    pass


def height(world, xy, plan):
    x,y = map(float,xy)
    z = plan['elevation']
    hits = world.cast_ray(c.Location(x,y,z+2.4), c.Location(x,y,z-1.5))
    valid = [h.location.z for h in hits if str(h.label)==plan['surface'] and abs(h.location.z-z)<.45]
    if not valid or any(h.location.z > max(valid)+.15 for h in hits):
        raise Unsuitable((xy.tolist(),[(str(h.label),h.location.z) for h in hits]))
    return max(valid)


def poses(world, plan, fleet):
    x,y,yaw = plan['start']
    direction = axis(yaw)[:,0]
    path = []
    for t in range(100):
        center = np.array([x,y])+direction*(t*plan['step'])
        h = height(world, center, plan)
        if t%5==0:
            for side in [-1.,1.]:
                height(world, center+axis(yaw)[:,1]*side, plan)
        path.append([place([*center,yaw], fleet[0]['base'], h)])
    for pose, car in zip(plan['parked'],fleet[1:]):
        center = np.array(pose[:2])
        h = height(world, center, plan)
        for i in [-1.,0.,1.]:
            for j in [-1.,0.,1.]:
                point = center+axis(pose[2])@(np.array(car['size'][:2])*[i,j]/2)
                if abs(height(world, point, plan)-h)>.12:
                    raise Unsuitable('nonplanar parking space')
        for row in path:
            row.append(place(pose, car['base'], h))
    return path


def add_pavement(world, base, folder, plan):
    # Lots omitted in OpenDRIVE. Keep triangles only on continuously observed pavement.
    x,y = plan['start'][:2]
    X,Y = ((range(146,182),range(209,232)) if plan['town']=='Town02'
           else (range(-132,-94),range(-104,-90)))
    levels = {}
    for x in X:
        for y in Y:
            try:
                levels[x,y] = height(world,np.array([x,y]),plan)
            except Unsuitable:
                continue
    road = read(base/'roads.json')
    before = len(road)
    for x,y in levels:
        if all((a,b) in levels for a in [x,x+1] for b in [y,y+1]):
            road.append([[[a,b,levels[a,b]] for a in [x,x+1]] for b in [y,y+1]]
                        +[['NONE',0],['NONE',0]])
    write(folder/'surface.json',dict(first=before,added=len(road)-before,surface=plan['surface']))
    write(folder/'roads.json',road)


def spawn(world, fleet_index):
    lib = world.get_blueprint_library()
    models = ['tesla.model3','lincoln.mkz_2020','dodge.charger_2020']
    cars, fleet = [], []
    for i in range(3):
        bp = lib.find('vehicle.'+models[(fleet_index+i-1)%3 if i else 0])
        color = colors[(fleet_index+3*i)%len(colors)] if i else '15,25,50'
        bp.set_attribute('color',color)
        for spot in world.get_map().get_spawn_points():
            vehicle = world.try_spawn_actor(bp,spot)
            if vehicle:
                break
        assert vehicle
        vehicle.set_simulate_physics(False)
        box = vehicle.bounding_box
        cars.append(vehicle)
        fleet.append(dict(model=vehicle.type_id[8:],color=color,
                          base=(xyz(box.location)-[0,0,box.extent.z]).tolist(),
                          size=(2*xyz(box.extent)).tolist()))
    world.tick()
    return cars,fleet


def cameras(w,cars,base):
    lib = w.get_blueprint_library()
    streams = []
    spec = {}
    def camera(name,pos,yaw,pitch,width,height,fov,owner=0):
        kind = name if name in ('depth','instance_segmentation') else 'rgb'
        bp = lib.find('sensor.camera.'+kind)
        for key,val in dict(image_size_x=width,image_size_y=height,fov=fov,motion_blur_intensity=0,
                            exposure_mode='manual',shutter_speed=1200,exposure_compensation=0).items():
            if bp.has_attribute(key):
                bp.set_attribute(key,str(val))
        tr = c.Transform(c.Location(*(base+pos)),c.Rotation(yaw=yaw,pitch=pitch))
        sensor = w.spawn_actor(bp,tr,attach_to=cars[owner])
        q = queue.Queue()
        sensor.listen(q.put)
        streams.append((sensor,q,tr.get_matrix(),owner))
        spec[name] = [tr.get_matrix(),sensor.attributes]
    for name,x,y,z,yaw in RIG:
        for face,az,el in FACES:
            camera(name+face,[x,y,z],yaw+az,el,480,480,93)
    camera('target',[-8,0,6],0,-21,1280,720,110)
    for a in range(len(cars)):
        camera('witness'+str(a),np.array([-6,0,1])-base,0,0,640,320,55,a)
    for key in ('instance_segmentation','depth'):
        camera(key,[-8,0,6],0,-21,1280,720,110)
    return streams,spec


def record(client,world,path,plan,cars,streams,spec,folder,lookup):
    folder.mkdir()
    weather = c.WeatherParameters.CloudyNoon
    for key,value in zip(['sun_altitude_angle','sun_azimuth_angle','cloudiness','wetness'],plan['weather']):
        setattr(weather,key,float(value))
    world.set_weather(weather)
    k,row,col,invalid = lookup
    requests = [[False]*3 for _ in cars]
    for t in range(-12,100):
        moves = path[max(t,0)]
        commands = []
        for car,tr in zip(cars,moves):
            commands.extend([c.command.ApplyTransform(car.id,tr),
                             c.command.SetVehicleLightState(car.id,c.VehicleLightState(0))])
        assert not any(r.has_error() for r in client.apply_batch_sync(commands,False))
        fid = world.tick(60)
        snap = world.get_snapshot()
        actual = [int(car.get_light_state()) for car in cars]
        assert snap.frame==fid and not any(actual)
        transforms = [snap.find(car.id).get_transform().get_matrix() for car in cars]
        np.testing.assert_allclose(transforms,[tr.get_matrix() for tr in moves],atol=.0002,rtol=0)
        imgs,times = [],[]
        for sensor,q,local,owner in streams:
            im = q.get(timeout=30)
            while im.frame < fid:
                im = q.get(timeout=30)
            assert im.frame==fid and abs(im.timestamp-snap.timestamp.elapsed_seconds)<1e-6
            np.testing.assert_allclose(im.transform.get_matrix(),np.array(transforms[owner])@local,atol=.0002,rtol=0)
            imgs.append(np.frombuffer(im.raw_data,np.uint8).reshape(im.height,im.width,4)[:,:,:3].copy())
            times.append(round(im.timestamp*1e9))
        if t<0:
            continue
        label(folder,t,imgs,transforms,spec)
        fish = np.stack([np.stack(imgs[j:j+5])[k,row,col] for j in range(0,20,5)])
        fish[:,invalid] = 0
        witness = np.array(imgs[21:24])[:,140:200,180:460,::-1]
        for suffix,data in [('fish',fish[...,::-1]),('gt',imgs[20][...,::-1]),('witness',witness)]:
            np.save(folder/f'{t:03}_{suffix}.npy',data.copy())
        write(folder/f'{t:03}.json',dict(frame=fid,ns=times[20],poses=transforms,
              ids=[car.id for car in cars],ego_request=requests[0],exposure_ns=times[:20:5]))
        write(folder/f'{t:03}_labels.json',dict(request=requests,readback=actual,phase_valid=False))
    print('captured',folder.name,flush=True)


def pair(src, dst):
    # Keep EGL in a separate process. Ordinary single-route failures do not break the queue.
    script = """from multi_pair import process, RouteRejected
from pathlib import Path
import sys
try:
    process(Path(sys.argv[1]),Path(sys.argv[2]),compressed=True)
except RouteRejected as exc:
    print('route rejected',exc)
    sys.exit(42)
"""
    with (dst.parent/(src.name+'.log')).open('x') as log:
        ret = subprocess.run([sys.executable,'-B','-c',script,str(src),str(dst)],
                             stdout=log,stderr=subprocess.STDOUT)
    if ret.returncode==42:
        return False
    ret.check_returncode()
    return True


def setup(client,town,plans):
    w = client.load_world(town)
    settings = w.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = .1
    w.apply_settings(settings)
    base = Path('runs')/CACHE[town]
    ref = read(base/'rig.json')
    assert ref['version']==client.get_server_version() and ref['map']==town
    assert ref['rig']==[list(r) for r in RIG]
    folder = out/town
    folder.mkdir()
    for name in ('inventory.json','markings.json'):
        (folder/name).symlink_to((base/name).resolve())
    hidden = set()
    if plans[0]['surface']!='Roads':
        for kind in (c.CityObjectLabel.Car,c.CityObjectLabel.Truck):
            for obj in w.get_environment_objects(kind):
                p = obj.bounding_box.location
                if ((town=='Town02' and 146<p.x<182 and 208<p.y<232) or
                    (town=='Town03' and -132<p.x<-94 and -104<p.y<-90)):
                    hidden.add(obj.id)
        if hidden:
            w.enable_environment_objects(hidden,False)
        w.tick()
        add_pavement(w,base,folder,plans[0])
    else:
        (folder/'roads.json').symlink_to((base/'roads.json').resolve())
    write(folder/'props.json',sorted(hidden))
    return w,ref


def collect():
    plan = read(out/'plan.json')
    client = c.Client('127.0.0.1',2200,worker_threads=4)
    client.set_timeout(90)
    lookup = lut()
    (out/'pairs').mkdir()
    completed,rejected,pending = [],{},deque()
    def resolve():
        name,task = pending.popleft()
        if task.result():
            completed.append(name)
        else:
            rejected[name] = 'see pairing log'
        print(name,len(completed),'paired',flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for town,items in plan['jobs'].items():
            if not items or len(completed)==plan['target']:
                continue
            world,ref = setup(client,town,items)
            for p in items:
                while pending and (pending[0][1].done() or len(pending)>=4 or
                                   len(completed)+len(pending)>=plan['target']):
                    resolve()
                if len(completed)>=plan['target']:
                    break
                name = p['name']
                if len(completed)%5==0:
                    guard(10**10)
                cars,fleet = spawn(world,len(completed)+len(pending))
                streams = []
                try:
                    try:
                        path = poses(world,p,fleet)
                    except Unsuitable as exc:
                        rejected[name] = str(exc)
                        print('skipped',name,exc,flush=True)
                        continue
                    folder = out/town/name
                    folder.mkdir()
                    for asset in ['inventory.json','roads.json','markings.json']:
                        (folder/asset).symlink_to(folder.parent/asset)
                    base = np.array(fleet[0]['base'])
                    np.testing.assert_allclose(base,ref['base'],atol=.0002,rtol=0)
                    streams,spec = cameras(world,cars,base)
                    write(folder/'rig.json',dict(sensors=spec,fleet=fleet,base=base.tolist(),
                          size=fleet[0]['size'],rig=RIG,fish='equidistant 640 diameter 180deg',
                          map=town,split='train',seed=SEED,version=client.get_server_version()))
                    write(folder/'plan.json',p)
                    record(client,world,path,p,cars,streams,spec,folder/name,lookup)
                    pending.append((name,pool.submit(pair,folder/name,out/'pairs'/name)))
                finally:
                    for cam,*_ in streams:
                        cam.stop()
                        cam.destroy()
                    for car in cars:
                        car.destroy()
                    world.tick()
            while pending:
                resolve()
    write(out/'receipt.json',dict(complete=completed,rejected=rejected,plan=digest(out/'plan.json')))
    assert len(completed)==plan['target'],len(completed)


if __name__=='__main__':
    if os.environ.get('WHITE_CHILD'):
        collect()
    else:
        root = Path(sys.argv[1])
        meta = read(root/'plan.json')
        assert all(digest(root/k)==v for k,v in meta['files'].items())
        previous = [Path(p) for p in sys.argv[2:]]
        used = {p.parent.name for d in previous for p in d.glob('Town*/side*/plan.json')}
        accepted = [p.parent.name for d in previous for p in d.glob('pairs/*/audit.json')]
        jobs = {}
        for town in ['Town02','Town03','Town01','Town04']:
            items = [i for i in read(root/(town+'.json')) if i['name'] not in used]
            if town!='Town04':
                items = [p for p in items if p['surface']!='Roads'] + [
                    p for p in items if p['surface']=='Roads'][:{'Town02':0,'Town03':4,'Town01':2}[town]]
            jobs[town] = items
        guard(RESERVE)
        assert len(set(accepted))==len(accepted)<COUNT
        write(out/'plan.json',dict(target=COUNT-len(accepted),accepted=accepted,jobs=jobs,meta=meta,
              source={str(p):digest(p) for folder in ['white','white/side'] for p in Path(folder).glob('*.py')}))
        os.environ['WHITE_CHILD']='1'
        launch(out,Path(__file__).resolve(),RESERVE)
