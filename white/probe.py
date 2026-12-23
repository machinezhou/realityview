"""Static CARLA diagnostic. Compare continuous and pulsed commands at locked exposure."""
from capture import c, np, out, os, launch, Path, queue, save
from collections import Counter

def run():
    client=c.Client('127.0.0.1',2200)
    client.set_timeout(90)
    w=client.load_world('Town02')
    cfg=w.get_settings()
    cfg.synchronous_mode=True
    cfg.fixed_delta_seconds=.1
    w.apply_settings(cfg)
    w.tick()
    objects=w.get_environment_objects(c.CityObjectLabel.RoadLines)
    print(len(objects),Counter(o.name.split('_')[0] for o in objects).most_common(10),flush=True)
    save(out/'lines.json',[[o.name,o.transform.get_matrix(),str(o.bounding_box)] for o in objects])
    lib=w.get_blueprint_library()
    bp=lib.find('vehicle.tesla.model3')
    bp.set_attribute('color','25,40,90')
    car=w.spawn_actor(bp,w.get_map().get_spawn_points()[0])
    car.set_simulate_physics(False)
    w.set_weather(c.WeatherParameters.CloudyNoon)
    w.tick()
    cameras=[]
    for post in ('True','False'):
        bp=lib.find('sensor.camera.rgb')
        for k,v in dict(image_size_x=640,image_size_y=320,fov=55,motion_blur_intensity=0,
                        enable_postprocess_effects=post,exposure_mode='manual',shutter_speed=1200,exposure_compensation=0).items():
            bp.set_attribute(k,str(v))
        sensor=w.spawn_actor(bp,c.Transform(c.Location(-6,0,1)),attach_to=car)
        q=queue.Queue()
        sensor.listen(q.put)
        cameras.append((sensor,q))
    L=c.VehicleLightState
    states=[]
    for i in range(-15,160):
        b=90<=i<110 or 130<=i<150
        l=10<=i<40 or 120<=i<155 or (50<=i<80 and i%10<5)
        r=50<=i<80 or 120<=i<155
        mask=sum(int(bit) for on,bit in zip([b,l,r],[L.Brake,L.LeftBlinker,L.RightBlinker]) if on)
        car.set_light_state(L(mask))
        fid=w.tick(60)
        imgs=[]
        for s,q in cameras:
            im=q.get(timeout=30)
            while im.frame<fid: im=q.get(timeout=30)
            assert im.frame==fid
            imgs.append(np.frombuffer(im.raw_data,np.uint8).reshape(320,640,4)[:,:,2::-1].copy())
        if i>=0:
            states.append([i,fid,im.timestamp,mask,int(car.get_light_state())])
            np.save(out/f'{i:03}.npy',np.stack(imgs))
    save(out/'states.json',states)
    for s,q in cameras:s.stop()

if __name__=='__main__':
    if os.getenv('WHITE_CHILD'):run()
    else:
        out.mkdir()
        os.environ['WHITE_CHILD']='1'
        launch(out,Path(__file__).resolve(),2*10**9)
