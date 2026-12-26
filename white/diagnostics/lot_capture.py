"""One frozen Town04 parking aisle, captured with and without the last parked car.

The imported capture module supplies only the cube-face calibration and launcher.
All output is under the separate bounded job directory specified by LOT_OUTPUT.
"""
import os
import queue
from pathlib import Path

import numpy as np

from capture import c, RIG, FACES, lut, xyz, launch
from diagnostics.real24_camera import local, read, save, sha
from multi_scene import inventory, label
from signals import sample


def pavement(w, x, y):
    hits = w.cast_ray(c.Location(float(x), float(y), 1.5), c.Location(float(x), float(y), -1.5))
    ground = [p.location.z for p in hits if p.label == c.CityObjectLabel.Ground]
    if not ground or not .05 < max(ground) < .5:
        raise ValueError(('Town04 lot has no pavement at', x, y, [str(p.label) for p in hits]))
    return max(ground)


def lot_surface(w, out, cache):
    """Supplement OpenDRIVE, which omits the paved lot, from collision and line assets."""
    road = read(cache/'roads.json')
    original = len(road)
    X = np.arange(265., 306., 1.)
    Y = np.arange(-241., -181., 1.)
    # Interpolate small gaps at poles and curbs using the neighbouring pavement.
    Z = np.full((len(X), len(Y)), np.nan)
    for i, x in enumerate(X):
        for j, y in enumerate(Y):
            try:
                Z[i,j] = pavement(w,x,y)
            except ValueError:
                pass
    raw = np.isfinite(Z)
    assert raw.mean() > .90
    def at(x, y):
        return np.array([x,y,np.interp(x,X,[np.interp(y,Y,row) for row in Z])])
    for row,valid in zip(Z,raw):
        if valid.any():
            row[~valid] = np.interp(Y[~valid],Y[valid],row[valid])
    valid = raw.any(1)
    for k in range(len(Y)):
        Z[~valid,k] = np.interp(X[~valid],X[valid],Z[valid,k])
    assert np.isfinite(Z).all()
    off = ['NONE', 0]
    for i in range(len(X)-1):
        for j in range(len(Y)-1):
            road.append([[[X[k],Y[l],Z[k,l]] for k in [i,i+1]] for l in [j,j+1]]+[off,off])
    stripes = []
    for obj in read(out/'inventory.json')['objects']:
        if obj['label'] != 'RoadLines' or not obj['name'].startswith('SideWalkCube'):
            continue
        x,y,_ = obj['center']
        if not (X[0]<x<X[-1] and Y[0]<y<Y[-1]):
            continue
        a,b,_ = obj['half']
        axis = np.asarray(obj['axes'])[:2,:2]
        assert 0 < a < .2 and b > 1
        strips = []
        for s in np.linspace(-b,b,int(np.ceil(2*b))+1):
            pos = np.array([x,y])+axis[:,1]*s
            # The left boundary marks the stripe. The second vertex is coplanar.
            strips.append([at(*(pos+axis[:,0]*d)).tolist() for d in (0,.01)])
        for u,v in zip(strips,strips[1:]):
            road.append([u,v,['Solid',2*a],off])
        stripes.append(obj['name'])
    assert len(stripes) >= 60
    save(out/'surface.json',dict(previous=sha(cache/'roads.json'),original=original,
         x=X.tolist(),y=Y.tolist(),height=Z.tolist(),measured=raw.tolist(),lines=stripes))
    save(out/'roads.json',road)
    save(out/'markings.json',dict(method='OpenDRIVE',lot='collision grid and measured RoadLines'))


def place(pose, base, height):
    x,y,yaw = pose
    rot = c.Rotation(yaw=float(yaw))
    origin = np.array([x,y,height])-np.asarray(c.Transform(rotation=rot).get_matrix())[:3,:3]@base
    return c.Transform(c.Location(*origin),rot)


def capture(out, plan):
    client = c.Client('127.0.0.1',2200,worker_threads=4)
    client.set_timeout(90)
    w = client.load_world('Town04')
    cfg = w.get_settings()
    cfg.synchronous_mode = True
    cfg.fixed_delta_seconds = .1
    w.apply_settings(cfg)
    weather = c.WeatherParameters.CloudyNoon
    for attr,value in plan['weather'].items():
        setattr(weather,attr,float(value))
    w.set_weather(weather)
    hidden = {o.id for o in w.get_environment_objects(c.CityObjectLabel.Car)
              if 266 < o.bounding_box.location.x < 303 and -245 < o.bounding_box.location.y < -180}
    w.enable_environment_objects(hidden,False)
    w.tick()
    inventory(w,client,out)
    cache = Path(plan['map_cache'])
    ref = read(cache/'rig.json')
    assert ref['version']==client.get_server_version() and ref['map']=='Town04'
    assert ref['rig']==[list(r) for r in RIG]
    lot_surface(w,out,cache)
    actors = plan['actors']
    positions = [[np.array(p['pose'])+i*np.array(p.get('step',[0.,0.,0.]))
                  for p in actors] for i in range(100)]
    levels = [[pavement(w,*p[:2]) for p in row] for row in positions]
    cars, fleet = [], []
    lib = w.get_blueprint_library()
    for i,row in enumerate(actors):
        bp = lib.find('vehicle.'+row['model'])
        bp.set_attribute('color',row['color'])
        p = row['pose']
        vehicle = w.spawn_actor(bp,c.Transform(c.Location(p[0],p[1],1.),c.Rotation(yaw=p[2])))
        vehicle.set_simulate_physics(False)
        cars.append(vehicle)
        box = vehicle.bounding_box
        fleet.append(dict(model=vehicle.type_id[8:],base=(xyz(box.location)-[0,0,box.extent.z]).tolist(),
                          size=(2*xyz(box.extent)).tolist()))
    w.tick()
    base = np.array(fleet[0]['base'])
    # UE bounding boxes have small world-coordinate rounding differences.
    # The body-relative calibration below must still agree to a micrometre.
    np.testing.assert_allclose(base,ref['base'],atol=.0002,rtol=0)
    sensors, streams = {}, []
    def camera(name,pos,yaw,pitch,width,height,fov):
        kind = name if name in ('depth','instance_segmentation') else 'rgb'
        bp = lib.find('sensor.camera.'+kind)
        for key,val in dict(image_size_x=width,image_size_y=height,fov=fov,motion_blur_intensity=0,
                            exposure_mode='manual',shutter_speed=1200,exposure_compensation=0).items():
            if bp.has_attribute(key):
                bp.set_attribute(key,str(val))
        tr = c.Transform(c.Location(*(base+pos)),c.Rotation(yaw=yaw,pitch=pitch))
        cam = w.spawn_actor(bp,tr,attach_to=cars[0])
        q = queue.Queue()
        cam.listen(q.put)
        streams.append((cam,q,tr.get_matrix()))
        sensors[name] = [tr.get_matrix(),cam.attributes]
        if name != 'meter':
            previous,attrs = ref['sensors'][name]
            reference = np.array(previous)
            reference[:3,3] += base-ref['base']
            np.testing.assert_allclose(reference,tr.get_matrix(),atol=1e-6,rtol=0)
            for k in ('image_size_x','image_size_y','fov','motion_blur_intensity','exposure_mode',
                      'shutter_speed','exposure_compensation'):
                assert attrs.get(k)==cam.attributes.get(k)
    for name,x,y,z,yaw in RIG:
        for face,az,el in FACES:
            camera(name+face,[x,y,z],yaw+az,el,480,480,93)
    camera('target',[-8,0,6],0,-21,1280,720,110)
    camera('meter',np.array([-6,0,1])-base,0,0,640,320,55)
    for name in ('instance_segmentation','depth'):
        camera(name,[-8,0,6],0,-21,1280,720,110)
    save(out/'rig.json',dict(sensors=sensors,fleet=fleet,base=base.tolist(),size=fleet[0]['size'],
         rig=RIG,map='Town04',split='diagnostic',seed=plan['seed'],version=client.get_server_version(),
         disabled_parking_props=sorted(hidden)))
    k,row,col,invalid = lut()
    try:
        for mode,n in [('parked',len(cars)),('empty_slot',len(cars)-1)]:
            folder = out/mode
            folder.mkdir()
            frames = []
            previous = [True]*3
            for t in range(-15,100):
                i = max(0,t)
                moves = [place(p,f['base'],h) for p,f,h in zip(positions[i],fleet,levels[i])]
                if n < len(cars):
                    moves[-1].location.z -= 100.
                commands = []
                for car,tr in zip(cars,moves):
                    commands.extend([c.command.ApplyTransform(car.id,tr),
                                     c.command.SetVehicleLightState(car.id,c.VehicleLightState(0))])
                assert not any(r.has_error() for r in client.apply_batch_sync(commands,False))
                fid = w.tick(60)
                snap = w.get_snapshot()
                assert snap.frame==fid and all(int(car.get_light_state())==0 for car in cars)
                poses = [snap.find(car.id).get_transform().get_matrix() for car in cars]
                np.testing.assert_allclose(poses,[tr.get_matrix() for tr in moves],atol=.0002,rtol=0)
                imgs,times = [],[]
                for cam,q,mat in streams:
                    im = q.get(timeout=30)
                    while im.frame<fid:
                        im = q.get(timeout=30)
                    assert im.frame==fid and abs(im.timestamp-snap.timestamp.elapsed_seconds)<1e-6
                    np.testing.assert_allclose(im.transform.get_matrix(),np.array(poses[0])@mat,atol=.0002,rtol=0)
                    imgs.append(np.frombuffer(im.raw_data,np.uint8).reshape(im.height,im.width,4)[:,:,:3].copy())
                    times.append(round(im.timestamp*1e9))
                if t<0:
                    continue
                fish = np.stack([np.stack(imgs[j:j+5])[k,row,col] for j in range(0,20,5)])
                fish[:,invalid] = 0
                meter = imgs[21][140:200,180:460,::-1].copy()
                req = [False]*3
                ego = sample(meter,req,previous)
                previous = req
                stem = f'{t:03}'
                for suffix,image in [('fish',fish[...,::-1]),('gt',imgs[20][...,::-1]),('meter',meter)]:
                    np.save(folder/f'{stem}_{suffix}.npy',image)
                label(folder,i,imgs,poses[:n],sensors)
                save(folder/f'{stem}_ego2.json',dict(frame=fid,**ego))
                save(folder/f'{stem}.json',dict(frame=fid,ns=times[20],poses=poses[:n],
                     ids=[car.id for car in cars[:n]],ego_request=req,exposure_ns=times[:20:5]))
                frames.append(dict(frame=fid,times=times,files={p.name:sha(p) for p in folder.glob(stem+'*')}))
            save(folder/'capture.json',frames)
            print(mode,len(frames),'synchronized frames',flush=True)
    finally:
        for cam,_,_ in streams:
            cam.stop()
            cam.destroy()
        for car in reversed(cars):
            car.destroy()
        w.tick()


if __name__=='__main__':
    out = local(os.environ['LOT_OUTPUT'])
    if os.environ.get('WHITE_CHILD'):
        capture(out,read(out/'plan.json'))
    else:
        assert read(out/'execution.json')['kind']=='setup'
        plan = read(local(os.environ['LOT_PLAN']))
        plan['source'] = {str(p):sha(p) for p in [Path(__file__),Path('white/capture.py'),
             Path('white/multi_scene.py'),Path('white/signals.py'),Path('work/scripts/paired_capture.py')]}
        save(out/'plan.json',plan)
        os.environ['WHITE_CHILD']='1'
        launch(out,Path(__file__).resolve(),8*10**9)
