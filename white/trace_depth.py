"""Evaluation-only depth replay of already recorded traffic. No model access."""
from capture import c,os,launch,out,Path,queue,np,json,save,RIG,FACES
from pair import load,sha
from visibility_replay import transform

def run():
    client=c.Client('127.0.0.1',2200)
    client.set_timeout(90)
    save(out/'config.json',dict(version=client.get_server_version(),source=sha(Path(__file__))))
    for town,names in [('Town05',['validation','valcurve','m5r02']),('Town03',['cross','city'])]:
        w=client.load_world(town)
        cfg=w.get_settings()
        cfg.synchronous_mode=True
        cfg.fixed_delta_seconds=.1
        w.apply_settings(cfg)
        lib=w.get_blueprint_library()
        cars=[]
        for pose in w.get_map().get_spawn_points()[:2]:
            car=w.spawn_actor(lib.find('vehicle.tesla.model3'),pose)
            car.set_simulate_physics(False)
            cars.append(car)
        w.tick()
        streams=[]
        for name in names:
            src=Path(load(Path('runs/s23/pairs',name,'manifest.json'))['source'])
            rig=load(src.parent/'rig.json')
            assert rig['map']==town and all(a['model']=='tesla.model3' for a in rig.get('fleet',[])[:2])
            folder=out/name
            folder.mkdir()
            keys=[(a+face,yaw+az,pitch) for a,x,y,z,yaw in RIG for face,az,pitch in FACES]+[('target',0,-21)]
            if not streams:
                for key,yaw,pitch in keys:
                    mat,attrs=rig['sensors'][key]
                    tr=c.Transform(c.Location(*np.array(mat)[:3,3]),c.Rotation(yaw=yaw,pitch=pitch))
                    np.testing.assert_allclose(tr.get_matrix(),mat,atol=.0001,rtol=0)
                    bp=lib.find('sensor.camera.depth')
                    for k in ('image_size_x','image_size_y','fov'):bp.set_attribute(k,attrs[k])
                    sensor=w.spawn_actor(bp,tr,attach_to=cars[0])
                    q=queue.Queue()
                    sensor.listen(q.put)
                    streams.append((sensor,q,key))
            check=[]
            for t in range(-5,100):
                raw=load(src/f'{max(t,0):03}.json')
                poses=np.array(raw['poses'])
                assert len(poses)==2
                replies=client.apply_batch_sync([c.command.ApplyTransform(car.id,transform(p)) for car,p in zip(cars,poses)],False)
                assert not any(x.has_error() for x in replies)
                fid=w.tick(60)
                snap=w.get_snapshot()
                for car,p in zip(cars,poses):
                    np.testing.assert_allclose(snap.find(car.id).get_transform().get_matrix(),p,atol=.0002,rtol=0)
                arrays={}
                for sensor,q,key in streams:
                    im=q.get(timeout=30)
                    while im.frame<fid:im=q.get(timeout=30)
                    assert im.frame==fid
                    np.testing.assert_allclose(im.transform.get_matrix(),poses[0]@rig['sensors'][key][0],atol=.0002,rtol=0)
                    if t<0:continue
                    b,g,r,_=np.frombuffer(im.raw_data,np.uint8).reshape(im.height,im.width,4).transpose(2,0,1)
                    z=(r+g.astype('u4')*256+b.astype('u4')*65536)*(1e5/16777215)
                    arrays[key]=z.round().clip(0,65535).astype('u2')
                if t<0:continue
                with np.load(src/f'{t:03}_seg.npz') as ref:
                    mm=ref['depth']
                    valid=(mm>0)&(mm<65535)
                    check.append(float((abs(mm[valid].astype(float)*.1-arrays['target'][valid])<=10).mean()))
                np.savez(folder/f'{t:03}.npz',frame=raw['frame'],poses=poses,**arrays)
            save(folder/'alignment.json',check)
            print(name,min(check),np.mean(check),flush=True)
        for sensor,_,_ in streams:
            sensor.stop()
            sensor.destroy()

if __name__=='__main__':
    if os.getenv('WHITE_CHILD'):run()
    else:
        out.mkdir()
        os.environ['WHITE_CHILD']='1'
        launch(out,Path(__file__).resolve(),8*10**9)
