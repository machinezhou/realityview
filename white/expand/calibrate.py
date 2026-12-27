"""Survey CARLA actor dimensions and rear lamp response. Keep optical unknowns explicit."""
from capture import c, np, out, os, launch, Path, queue, xyz
from collect24 import write, digest, guard

def survey():
    client=c.Client('127.0.0.1',2200,worker_threads=3)
    client.set_timeout(90)
    w=client.load_world('Town02')
    cfg=w.get_settings()
    cfg.synchronous_mode=True
    cfg.fixed_delta_seconds=.1
    w.apply_settings(cfg)
    w.set_weather(c.WeatherParameters.CloudyNoon)
    w.tick()
    lib=w.get_blueprint_library()
    L=c.VehicleLightState
    spots=w.get_map().get_spawn_points()
    catalog={}
    bps=list(lib.filter('vehicle.*'))+[lib.find('walker.pedestrian.'+i) for i in ['0001','0002','0004','0005']]
    for bp in sorted(bps,key=lambda b:b.id):
        name=bp.id.removeprefix('vehicle.')
        walker=name.startswith('walker.')
        if bp.has_attribute('color'):
            bp.set_attribute('color','40,105,180')
        for spot in spots:
            car=w.try_spawn_actor(bp,spot)
            if car:
                break
        if not car:
            print('no spawn',name)
            continue
        car.set_simulate_physics(False)
        w.tick()
        box=car.bounding_box
        base=xyz(box.location)-[0,0,box.extent.z]
        size=2*xyz(box.extent)
        meta=dict(base=base.tolist(),size=size.tolist(),model=name,attributes=car.attributes)
        old=Path('runs/cal23a')/(name+'.json')
        if old.exists():
            meta['prior']=str(old)
            meta['calibration']=digest(old)
        elif not walker:
            dist=max(6.,float(size[0]*.5-base[0]+4))
            height=float(size[2]*.5+base[2])
            sensor=lib.find('sensor.camera.rgb')
            for k,v in dict(image_size_x=640,image_size_y=320,fov=55,motion_blur_intensity=0,
                            exposure_mode='manual',shutter_speed=1200,exposure_compensation=0).items():
                sensor.set_attribute(k,str(v))
            cam=w.spawn_actor(sensor,c.Transform(c.Location(-dist,0,height)),attach_to=car)
            q=queue.Queue()
            cam.listen(q.put)
            frames,states=[],[]
            for i in range(-10,80):
                mask=0 if i<10 else int(L.Brake) if i<22 else 0 if i<30 else int(L.LeftBlinker) if i<55 else int(L.RightBlinker)
                car.set_light_state(L(mask))
                fid=w.tick(60)
                im=q.get(timeout=30)
                while im.frame<fid:
                    im=q.get(timeout=30)
                assert im.frame==fid
                if i>=0:
                    frames.append(np.frombuffer(im.raw_data,np.uint8).reshape(320,640,4)[:,:,2::-1].copy())
                    states.append([fid,mask,int(car.get_light_state())])
            cam.stop()
            cam.destroy()
            dst=out/(name+'.npy')
            np.save(dst,np.array(frames))
            meta.update(sensor=[-dist,0,height],states=states,calibration=digest(dst))
        car.destroy()
        w.tick()
        write(out/(name+'.json'),meta)
        catalog[name]=meta
        print(name,np.round(base,3),np.round(size,2),meta['attributes'].get('base_type'),flush=True)
    write(out/'catalog.json',dict(version=client.get_server_version(),vehicles=catalog))

if __name__=='__main__':
    if os.getenv('STAGE27_CHILD'):
        survey()
    else:
        guard(400*10**9)
        os.environ['STAGE27_CHILD']='1'
        write(out/'source.json',{str(p):digest(p) for p in [Path(__file__),Path('white/capture.py'),Path('work/scripts/space/truth_capture.py')]})
        launch(out,Path(__file__).resolve(),3*10**9)
