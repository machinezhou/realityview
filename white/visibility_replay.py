"""Evaluation only: independent instance/depth replay of frozen CARLA poses."""
from capture import c,os,launch,out,Path,queue,np,json,save,RIG,FACES
from pair import load,sha

def trajectories():
    data={}
    for d in [Path('runs/fence_pair01'),*sorted(Path('runs').glob('pair06*'))]:
        src=Path(load(d/'manifest.json')['source'])
        poses=np.array([load(src/f'{i:03}.json')['poses'] for i in range(100)])
        assert np.max(abs(poses[:,:,2,:2]))<1e-6
        for entry in data.values():
            ref=entry['poses']
            if poses.shape==ref.shape and np.max(abs(ref-poses))<1e-4:
                entry['same'].append(src.name)
                break
        else:data[src.name]=dict(poses=poses,same=[src.name],src=src)
    return data

def transform(m):
    return c.Transform(c.Location(*m[:3,3]),c.Rotation(yaw=float(np.degrees(np.arctan2(m[1,0],m[0,0])))))

def run():
    client=c.Client('127.0.0.1',2200)
    client.set_timeout(90)
    w=client.load_world('Town02')
    cfg=w.get_settings()
    cfg.synchronous_mode=True
    cfg.fixed_delta_seconds=.1
    w.apply_settings(cfg)
    lib=w.get_blueprint_library()
    cars=[]
    for i in range(3):
        car=w.spawn_actor(lib.find('vehicle.tesla.model3'),w.get_map().get_spawn_points()[i])
        car.set_simulate_physics(False)
        cars.append(car)
    w.tick()
    rig=load(Path('runs/white07/rig.json'))
    streams=[]
    # All target cars in these captures are ahead, on flat roads. Horizontal
    # cube faces cover all projected lamp rays; checked during scoring.
    keys=['target']+[name+face for name,*_ in RIG for face,_,_ in FACES[:3]]
    for key in keys:
        mat,attrs=rig['sensors'][key]
        tr=transform(np.array(mat))
        if key=='target':tr.rotation.pitch=-21
        np.testing.assert_allclose(tr.get_matrix(),mat,atol=1e-5)
        for kind in ['instance_segmentation','depth']:
            bp=lib.find('sensor.camera.'+kind)
            for k in ('image_size_x','image_size_y','fov'):bp.set_attribute(k,attrs[k])
            sensor=w.spawn_actor(bp,tr,attach_to=cars[0])
            q=queue.Queue()
            sensor.listen(q.put)
            streams.append((sensor,q,mat,key,kind))
    groups=trajectories()
    save(out/'plan.json',dict(groups={n:g['same'] for n,g in groups.items()},ids=[a.id for a in cars],
        keys=keys,version=client.get_server_version(),script=sha(Path(__file__))))
    for name,group in groups.items():
        folder=out/name
        folder.mkdir()
        data=group['poses']
        ids=np.zeros(65536,np.uint8)
        # UE component codes are not CARLA actor IDs. Associate at unobstructed roof centers.
        for t in range(-4,100):
            poses=data[max(t,0)]
            commands=[c.command.ApplyTransform(car.id,transform(poses[j]) if j<len(poses)
                        else c.Transform(c.Location(0,0,-50*j))) for j,car in enumerate(cars)]
            assert not any(r.has_error() for r in client.apply_batch_sync(commands,False))
            fid=w.tick(60)
            snap=w.get_snapshot()
            for j,pose in enumerate(poses):
                np.testing.assert_allclose(snap.find(cars[j].id).get_transform().get_matrix(),pose,rtol=0,atol=.0002)
            arrays={}
            for sensor,q,m,key,kind in streams:
                im=q.get(timeout=40)
                while im.frame<fid: im=q.get(timeout=40)
                assert im.frame==fid
                np.testing.assert_allclose(im.transform.get_matrix(),poses[0]@m,atol=.0002,rtol=0)
                if t<0:continue
                b,g,r,_=np.frombuffer(im.raw_data,np.uint8).reshape(im.height,im.width,4).transpose(2,0,1)
                if kind=='instance_segmentation':
                    if key=='target':arrays['semantic']=r.copy()
                    code=(b.astype('u2')<<8)+g
                    if key=='target' and t==0:
                        print(name,[(int(u),int(n)) for u,n in zip(*np.unique(code[r==14],return_counts=True))][:10],flush=True)
                        view=np.linalg.inv(poses[0]@m)
                        for j,pose in enumerate(poses):
                            x,y,z=(view@pose@[0,0,1.35,1])[:3]
                            u,v=np.round([640+448.13*y/x,360-448.13*z/x]).astype(int)
                            assert r[v,u]==14 and ids[code[v,u]]==0,(j,u,v,r[v,u])
                            ids[code[v,u]]=j+1
                        save(folder/'codes.json',{str(int(q)):int(ids[q]) for q in np.flatnonzero(ids)})
                    arrays[key]=np.where(r==14,ids[code],0).astype('u1')
                else:
                    z=(r+g.astype('u4')*256+b.astype('u4')*65536)*(1e6/16777215)
                    arrays[key+'_mm']=np.where(arrays[key]>0,z,0).clip(0,65535).astype('u2')
            if t>=0:
                assert set(range(1,len(poses)+1))<=set(np.unique(arrays['target']))
                if t==0 and name=='straight':
                    assert 2 in arrays['frontforward'], 'different instance codes in another camera'
                np.savez_compressed(folder/f'{t:03}.npz',fid=fid,poses=poses,**arrays)
    for s,*_ in streams:s.stop()

if __name__=='__main__':
    if os.getenv('WHITE_CHILD'):run()
    else:
        out.mkdir()
        os.environ['WHITE_CHILD']='1'
        launch(out,Path(__file__).resolve(),8*10**9)
