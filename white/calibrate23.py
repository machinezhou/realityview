"""Fixed pose optical witness sweeps for candidate traffic vehicles."""
from capture import c, np, out, os, launch, Path, queue, save, xyz

def run():
    client=c.Client('127.0.0.1',2200)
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
    for name in ['tesla.model3','audi.a2','audi.tt','bmw.grandtourer','dodge.charger_2020','ford.mustang','mini.cooper_s','lincoln.mkz_2020','nissan.patrol','mercedes.coupe']:
        bp=lib.filter('vehicle.'+name)
        if not bp or not bp[0].has_attribute('color'):continue
        bp=bp[0]
        bp.set_attribute('color','40,105,180')
        car=w.spawn_actor(bp,w.get_map().get_spawn_points()[0])
        car.set_simulate_physics(False)
        box=car.bounding_box
        base=xyz(box.location)-[0,0,box.extent.z]
        cams=[]
        for distance in (6.,3.65):
            fov=2*np.degrees(np.arctan(np.tan(np.radians(27.5))*(6-2.22)/(distance-2.22)))
            bp=lib.find('sensor.camera.rgb')
            for k,v in dict(image_size_x=640,image_size_y=320,fov=fov,motion_blur_intensity=0,exposure_mode='manual',shutter_speed=1200,exposure_compensation=0).items():
                bp.set_attribute(k,str(v))
            cam=w.spawn_actor(bp,c.Transform(c.Location(-distance,0,1)),attach_to=car)
            q=queue.Queue()
            cam.listen(q.put)
            cams.append((cam,q))
        frames=[]
        states=[]
        for i in range(-12,100):
            mask=0 if i<10 else int(L.Brake) if i<25 else 0 if i<30 else int(L.LeftBlinker) if i<55 else int(L.RightBlinker) if i<80 else int(L.Brake)|int(L.LeftBlinker)|int(L.RightBlinker)
            car.set_light_state(L(mask))
            fid=w.tick(60)
            imgs=[]
            for cam,q in cams:
                im=q.get(timeout=30)
                while im.frame<fid:im=q.get(timeout=30)
                assert im.frame==fid
                imgs.append(np.frombuffer(im.raw_data,np.uint8).reshape(320,640,4)[:,:,2::-1].copy())
            if i>=0:
                frames.append(imgs)
                states.append([fid,mask,int(car.get_light_state())])
        np.save(out/(name+'.npy'),np.asarray(frames))
        save(out/(name+'.json'),dict(base=base.tolist(),size=(2*xyz(box.extent)).tolist(),states=states))
        for cam,q in cams:
            cam.stop()
            cam.destroy()
        car.destroy()
        w.tick()
        print(name,flush=True)

if __name__=='__main__':
    if os.getenv('WHITE_CHILD'):run()
    else:
        out.mkdir()
        os.environ['WHITE_CHILD']='1'
        launch(out,Path(__file__).resolve(),3*10**9)
