"""Append-only synchronous CARLA capture. A route refusal never alters an accepted clip."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import sys
import time

import numpy as np

from capture import c, RIG, lut, launch, out, xyz
from collect23 import colors, models
from collect24 import digest, guard, read, write
from diagnostics.lot_capture import place
from expand.plan import SEED, TOWNS, VEHICLES, LIGHTS, category, footprint, separated, scenario
from multi_scene import schedule
from rebuild.codec import encode_rgb
from rebuild.replay import clips, CONFIG_SHA
from rebuild.scene import SurveyClip
sys.path.insert(0,str(Path.cwd()/'white/side'))
from side.capture_side import cameras


class Unsuitable(Exception):
    pass


def measure(world,job,fleet,poses):
    z = job['road'][2]
    coords,basis = footprint(poses,[a['size'] for a in fleet])
    if not separated(coords,basis):
        raise Unsuitable('insufficient separation')
    cached = {}
    def height(point):
        x,y = map(float,point)
        if (x,y) in cached:
            return cached[x,y]
        hits = world.cast_ray(c.Location(x,y,z+4.45),c.Location(x,y,z-.6))
        road = [h.location.z for h in hits if str(h.label)=='Roads' and abs(h.location.z-z)<.18]
        if not road or any(h.location.z>max(road)+.14 for h in hits):
            raise Unsuitable((x,y,'obstruction or road discontinuity',[(str(h.label),h.location.z) for h in hits]))
        cached[x,y] = max(road)
        return cached[x,y]
    result = []
    for t,row in enumerate(poses):
        moves = []
        for i,(pose,actor) in enumerate(zip(row,fleet,strict=True)):
            h = height(pose[:2])
            if not t%5 or t==99:
                for pt in coords[t,i]:
                    if abs(height(pt)-h)>.12:
                        raise Unsuitable('uneven road')
            moves.append(place(pose,actor['base'],h))
        result.append(moves)
    return result


def spawn(world,actors,actors_out,fleet,path):
    lib = world.get_blueprint_library()
    spots = world.get_map().get_spawn_points()
    for i,a in enumerate(fleet):
        walker = a['category']=='pedestrian'
        bp = lib.find(actors[i] if walker else 'vehicle.'+actors[i])
        if bp.has_attribute('color'):
            bp.set_attribute('color',a['color'])
        if walker:
            origin = path[0][i]
            p = origin.location
            actor = world.try_spawn_actor(bp,c.Transform(c.Location(p.x,p.y,p.z+.05),origin.rotation))
        else:
            for spot in spots:
                actor = world.try_spawn_actor(bp,spot)
                if actor:
                    break
        if not actor:
            raise Unsuitable('no free spawn for '+actors[i])
        actors_out.append(actor)
        if not walker:
            actor.set_simulate_physics(False)
        box=actor.bounding_box
        np.testing.assert_allclose(2*xyz(box.extent),a['size'],atol=.0002,rtol=0)
        np.testing.assert_allclose(xyz(box.location)-[0,0,box.extent.z],a['base'],atol=.0002,rtol=0)
    world.tick()


def store(path,frame,ctrl,imgs,lookup,n):
    k,row,col,invalid=lookup
    fish = np.stack([np.stack(imgs[j:j+5])[k,row,col] for j in range(0,20,5)])
    fish[:,invalid] = 0
    witness = np.stack(imgs[21:21+n])[:,140:200,180:460,::-1]
    raw = {}
    for key,rgb in [('fish',fish[...,::-1]),('gt',imgs[20][...,::-1]),('witness',witness)]:
        data,raw[key] = encode_rgb(rgb)
        with (path.parent/(path.name+'_'+key+'.png')).open('xb') as f:
            f.write(data)
    b,g,sem=imgs[-2].transpose(2,0,1)
    code=(b.astype('u2')<<8)+g
    b,g,d=imgs[-1].transpose(2,0,1)
    depth=(d+g.astype('u4')*256+b.astype('u4')*65536)*(1e6/16777215)
    mask=(sem>=12)&(sem<=19)
    seg=path.parent/(path.name+'_seg.npz')
    with seg.open('xb') as f:
        np.savez_compressed(f,semantic=sem,code=np.where(mask,code,0),
                            depth=np.where(mask,depth,0).clip(0,65535).astype('u2'))
    label=path.parent/(path.name+'_labels.json')
    write(label,ctrl)
    write(path.with_suffix('.json'),frame)
    return dict(source=digest(path.with_suffix('.json')),raw=raw,seg=digest(seg),controls=digest(label))


def record(client,world,folder,cars,fleet,path,job,streams,lookup,pool):
    weather=c.WeatherParameters.CloudyNoon
    for key,value in zip(['sun_altitude_angle','sun_azimuth_angle','cloudiness','wetness'],job['weather']):
        setattr(weather,key,float(value))
    world.set_weather(weather)
    lights=c.VehicleLightState
    n=sum(a['category']!='pedestrian' for a in fleet)
    pending=deque()
    meta=[]
    mode = job.get('lamp','traffic'+str(job['index']%3))
    started=time.monotonic()
    for t in range(-12,100):
        moves=path[max(0,t)]
        commands=[]
        req=[]
        for i,(car,tr) in enumerate(zip(cars,moves,strict=True)):
            on=schedule(mode,i,t) if (i==0 or (i==1 and fleet[i]['model'] in models and
                       job['kind'] in ('traffic','change','large'))) else [False]*3
            req.append(on)
            if i<n:
                mask=sum(int(bit) for b,bit in zip(on,[lights.Brake,lights.LeftBlinker,lights.RightBlinker]) if b)
                commands.extend([c.command.ApplyTransform(car.id,tr),c.command.SetVehicleLightState(car.id,lights(mask))])
            else:
                car.apply_control(c.WalkerControl(direction=tr.get_forward_vector(),speed=.45 if t>0 else 0.))
        assert not any(r.has_error() for r in client.apply_batch_sync(commands,False))
        fid=world.tick(60)
        snap=world.get_snapshot()
        assert snap.frame==fid
        actual=[int(car.get_light_state()) if i<n else None for i,car in enumerate(cars)]
        poses=[snap.find(car.id).get_transform().get_matrix() for car in cars]
        np.testing.assert_allclose(poses[:n],[tr.get_matrix() for tr in moves[:n]],atol=.0002,rtol=0)
        if n<len(cars) and t>=0:
            diff=np.asarray(poses[-1])[:3,3]-np.asarray(moves[-1].get_matrix())[:3,3]
            if np.linalg.norm(diff[:2])>.45 or abs(diff[2])>.13:
                raise Unsuitable(('pedestrian deviated',t,diff.tolist()))
        imgs,times=[],[]
        for sensor,q,local,owner in streams:
            im=q.get(timeout=30)
            while im.frame<fid:
                im=q.get(timeout=30)
            assert im.frame==fid and abs(im.timestamp-snap.timestamp.elapsed_seconds)<1e-6
            np.testing.assert_allclose(im.transform.get_matrix(),np.array(poses[owner])@local,atol=.0002,rtol=0)
            if t>=0:
                imgs.append(np.frombuffer(im.raw_data,np.uint8).reshape(im.height,im.width,4)[:,:,:3].copy())
                times.append(round(im.timestamp*1e9))
        if t<0:
            continue
        assert len(set(times))==1 and len(times)==23+n
        frame=dict(frame=fid,ns=times[20],poses=poses,ids=[a.id for a in cars],ego_request=req[0],
                   exposure_ns=times[:20:5],sensor_ns=times)
        ctrl=dict(request=req,readback=actual,phase_valid=False)
        pending.append(pool.submit(store,folder/f'{t:03}',frame,ctrl,imgs,lookup,n))
        if len(pending)>=12:
            meta.append(pending.popleft().result())
    while pending:
        meta.append(pending.popleft().result())
    write(folder/'raw.json',dict(frames=meta,rig=digest(folder/'rig.json'),job=digest(folder/'job.json'),
          elapsed=time.monotonic()-started))
    return digest(folder/'raw.json')


def collect():
    jobs=read(out/'batch.json')['jobs']
    catalog=read(VEHICLES)['vehicles']
    client=c.Client('127.0.0.1',2200,worker_threads=4)
    client.set_timeout(90)
    assert client.get_server_version()==read(VEHICLES)['version']
    lookup=lut()
    success={}
    failures={}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for town in TOWNS[::-1]:
            tasks=[job for job in jobs if job['town']==town]
            if not tasks:
                continue
            ref=SurveyClip(next(s for s in clips() if s['map']==town))
            w=client.load_world(town)
            cfg=w.get_settings()
            cfg.synchronous_mode=True
            cfg.fixed_delta_seconds=.1
            w.apply_settings(cfg)
            w.tick()
            assert w.get_map().name.split('/')[-1]==town and not w.get_actors().filter('vehicle.*')
            for job in tasks:
                name=job['name']
                if len(success)%10==0:
                    guard(8*10**9)
                actors,poses=scenario(job)
                if job.get('vacant'):
                    actors,poses=actors[:2],poses[:,:2]
                fleet=[]
                for i,m in enumerate(actors):
                    info=catalog[m]
                    color=colors[(job['index']+i*2)%6] if i else '15,25,50'
                    fleet.append(dict(model=m,category=category(m,info),base=info['base'],size=info['size'],color=color))
                folder=out/name
                folder.mkdir()
                write(folder/'job.json',job)
                cars,streams=[],[]
                try:
                    path=measure(w,job,fleet,poses)
                    spawn(w,actors,cars,fleet,path)
                    base=np.asarray(fleet[0]['base'])
                    np.testing.assert_allclose(base,ref.rig['base'],atol=.0002,rtol=0)
                    vehicles=[a for i,a in enumerate(cars) if fleet[i]['category']!='pedestrian']
                    streams,spec=cameras(w,vehicles,base)
                    rig=dict(sensors=spec,fleet=fleet,base=base.tolist(),size=fleet[0]['size'],
                             rig=RIG,fish='equidistant 640 diameter 180deg',map=town,
                             split=job['split'],seed=SEED,version=client.get_server_version(),template=ref.spec['name'])
                    write(folder/'rig.json',rig)
                    success[name]=record(client,w,folder,cars,fleet,path,job,streams,lookup,pool)
                    print('captured',town,name,len(success),flush=True)
                except Unsuitable as exc:
                    failures[name]=str(exc)
                    write(folder/'rejected.json',dict(reason=str(exc)))
                    print('skipped',name,exc,flush=True)
                finally:
                    for cam,*_ in streams:
                        cam.stop()
                        cam.destroy()
                    for car in cars:
                        car.destroy()
                    w.tick()
    write(out/'receipt.json',dict(batch=digest(out/'batch.json'),complete=success,rejected=failures))


def start(plans,prior):
    meta=read(plans/'plan.json')
    assert meta['config']==CONFIG_SHA and digest(VEHICLES)==meta['vehicles'] and digest(LIGHTS)==meta['lights']
    assert digest(plans/'jobs.json')==meta['jobs']
    used={p.parent.name for d in prior for p in d.glob('e27*/job.json')}
    jobs=[j for j in read(plans/'jobs.json') if j['name'] not in used]
    assert jobs and len(jobs)==len({j['name'] for j in jobs}) and all(j['town'] in TOWNS for j in jobs)
    reserve=int(len(jobs)*425e6+4e9)
    guard(reserve)
    paths=[p for d in ('white','white/expand','white/rebuild','white/side') for p in Path(d).glob('*.py')]
    paths.extend(map(Path,['white/diagnostics/lot_capture.py','work/scripts/space/truth_capture.py','work/scripts/paired_capture.py']))
    write(out/'batch.json',dict(jobs=jobs,meta=meta,previous=list(map(str,prior)),source={str(p):digest(p) for p in paths}))
    os.environ['STAGE27_CHILD']='1'
    launch(out,Path(__file__).resolve(),reserve)


if __name__=='__main__':
    if os.environ.get('STAGE27_CHILD'):
        collect()
    else:
        start(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))
