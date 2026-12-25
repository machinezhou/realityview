"""Same-tick paired four-fisheye resolution test. No model or training."""
from capture import c,os,launch,out,Path,queue,np,json,save,RIG,FACES,lut
from pair import load,sha
from visibility_replay import transform
from multi_scene import PLAN,COLORS,schedule

def lookup(n):
    v,u=np.mgrid[:n,:n]+.5-n/2
    r=np.hypot(u,v)
    a=r*np.pi/n
    ray=np.stack([np.cos(a),np.sin(a)*u/r,-np.sin(a)*v/r],-1)
    ray[r>n/2]=[1,0,0]
    rot=np.array([c.Transform(rotation=c.Rotation(yaw=y,pitch=p)).get_matrix() for _,y,p in FACES])[:,:3,:3]
    k=(ray@rot[:,:,0].T).argmax(-1)
    x,y,z=np.einsum('...i,...ij->...j',ray,rot[k]).T
    d=n*3/8
    scale=d/np.tan(np.deg2rad(46.5))
    return k,(d-z.T/x.T*scale).astype(int),(d+y.T/x.T*scale).astype(int),r>n/2

def run():
    straight=os.getenv('RES_SCENE','valcurve')=='straight'
    src=Path('runs/white07/straight' if straight else 'runs/multi07_Town05/valcurve')
    rig=load(src.parent/'rig.json')
    maps={n:lookup(n) for n in (640,1280)}
    for a,b in zip(maps[640],lut()):assert np.array_equal(a,b)
    client=c.Client('127.0.0.1',2200)
    client.set_timeout(90)
    w=client.load_world(rig['map'])
    cfg=w.get_settings()
    cfg.synchronous_mode=True
    cfg.fixed_delta_seconds=.1
    w.apply_settings(cfg)
    lib=w.get_blueprint_library()
    cars=[]
    for pose,color in zip(w.get_map().get_spawn_points(),['25,40,90','200,30,20' if straight else COLORS[4]]):
        bp=lib.find('vehicle.tesla.model3')
        bp.set_attribute('color',color)
        car=w.spawn_actor(bp,pose)
        car.set_simulate_physics(False)
        cars.append(car)
    w.tick()
    plan=next(a for a in PLAN['Town05'] if a[0]=='valcurve')
    _,_,_,_,alt,cloud,wet,mode=plan
    weather=c.WeatherParameters.CloudyNoon
    defaults=(weather.sun_altitude_angle,weather.sun_azimuth_angle,weather.cloudiness,weather.wetness)
    weather.sun_altitude_angle=alt
    weather.sun_azimuth_angle=275
    weather.cloudiness=cloud
    weather.wetness=wet
    if straight:
        plan=["straight","Town02","CloudyNoon"]
        weather=c.WeatherParameters.CloudyNoon
        weather.sun_altitude_angle=defaults[0]
        weather.sun_azimuth_angle=defaults[1]
        weather.cloudiness=defaults[2]
        weather.wetness=defaults[3]
    w.set_weather(weather)
    streams=[]
    spec={}
    for n in maps:
        for label,x,y,z,yaw in RIG:
            for face,az,pitch in FACES:
                key=label+face
                mat,attr=rig['sensors'][key]
                tr=c.Transform(c.Location(*np.array(mat)[:3,3]),c.Rotation(yaw=yaw+az,pitch=pitch))
                bp=lib.find('sensor.camera.rgb')
                for k in ['image_size_x','image_size_y','fov','motion_blur_intensity','exposure_mode','shutter_speed','exposure_compensation']:
                    if bp.has_attribute(k):bp.set_attribute(k,str(n*3//4) if k.startswith('image_size') else attr[k])
                cam=w.spawn_actor(bp,tr,attach_to=cars[0])
                q=queue.Queue()
                cam.listen(q.put)
                streams.append((cam,q,mat))
                spec[str(n)+key]=cam.attributes
    save(out/'config.json',dict(source=str(src),rig=sha(src.parent/'rig.json'),script=sha(Path(__file__)),version=client.get_server_version(),spec=spec,plan=plan))
    L=c.VehicleLightState
    records=[]
    for t in range(-10,100):
        i=max(0,t)
        raw=src/f'{i:03}.json'
        poses=np.array(load(raw)['poses'])
        if straight:assert load(src/f"{i:03}_labels.json")["readback"]==[0,0]
        commands=[]
        masks=[]
        for j,(car,p) in enumerate(zip(cars,poses)):
            mask=0 if straight else sum(int(v) for on,v in zip(schedule(mode,j,i),[L.Brake,L.LeftBlinker,L.RightBlinker]) if on)
            masks.append(mask)
            commands.extend([c.command.ApplyTransform(car.id,transform(p)),c.command.SetVehicleLightState(car.id,L(mask))])
        assert not any(r.has_error() for r in client.apply_batch_sync(commands,False))
        fid=w.tick(60)
        snap=w.get_snapshot()
        assert [int(car.get_light_state()) for car in cars]==masks
        for car,p in zip(cars,poses):np.testing.assert_allclose(snap.find(car.id).get_transform().get_matrix(),p,atol=.0002,rtol=0)
        imgs=[]
        for cam,q,mat in streams:
            im=q.get(timeout=30)
            while im.frame<fid:im=q.get(timeout=30)
            assert im.frame==fid and abs(im.timestamp-snap.timestamp.elapsed_seconds)<1e-6
            np.testing.assert_allclose(im.transform.get_matrix(),np.array(poses[0])@mat,atol=.0002,rtol=0)
            imgs.append(np.frombuffer(im.raw_data,np.uint8).reshape(im.height,im.width,4)[:,:,2::-1].copy())
        if t<0:continue
        record=dict(frame=fid,raw=sha(raw),masks=masks)
        for start,(n,(k,row,col,invalid)) in enumerate(maps.items()):
            fish=np.stack([np.stack(imgs[j:j+5])[k,row,col] for j in range(start*20,start*20+20,5)])
            fish[:,invalid]=0
            path=out/f'{t:03}_{n}.npy'
            np.save(path,fish)
            record[str(n)]=sha(path)
            if n==640:record['old_mae']=float(abs(fish.astype('i2')-np.load(src/f'{t:03}_fish.npy')).mean())
        records.append(record)
    save(out/'records.json',records)
    for cam,_,_ in streams:cam.stop();cam.destroy()
if __name__=='__main__':
    if os.getenv('WHITE_CHILD'):run()
    else:
        out.mkdir()
        os.environ['WHITE_CHILD']='1'
        launch(out,Path(__file__).resolve(),6*10**9)
