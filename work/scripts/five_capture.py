"""Use the existing seven-camera capture and its QC without relaxing route gates."""
import json,random,time,math
from pathlib import Path
import numpy as np
import carla

def read(p):
    return json.loads(Path(p).read_text())

def traffic(world,roadmap,ego,actors,tm,options,seed,spawns):
    # Vary relative speed on a parallel lane. Add nearby crossing traffic
    # rather than relying only on globally random spawns.
    wp=roadmap.get_waypoint(ego.get_location())
    lanes=[wp.get_left_lane(),wp.get_right_lane()]
    for side in lanes:
        if not side or side.lane_type!=carla.LaneType.Driving or side.lane_id*wp.lane_id<=0:continue
        fast=seed%2==0
        destinations=side.previous(10) if fast else side.next(12)
        if not destinations:continue
        tr=destinations[0].transform
        tr.location.z+=.5
        actor=world.try_spawn_actor(random.choice(options),tr)
        if actor:
            actors.append(actor)
            world.tick(60)
            actor.set_autopilot(True,8200)
            tm.auto_lane_change(actor,False)
            tm.vehicle_percentage_speed_difference(actor,-15 if fast else 60)
            break
    tr=ego.get_transform()
    pivot=tr.location+tr.get_forward_vector()*38
    def cost(s):
        a=math.radians(tr.rotation.yaw-s.rotation.yaw)
        return abs(pivot.distance(s.location)-30)+40*abs(math.cos(a))
    for s in sorted(spawns,key=cost)[:12]:
        if len(actors)>=7:break
        if s.location.distance(tr.location)<10 or s.location.distance(pivot)>65:continue
        actor=world.try_spawn_actor(random.choice(options),s)
        if actor:
            actors.append(actor)
            world.tick(60)
            actor.set_autopilot(True,8200)
    if seed%3:tm.set_route(ego,['Left' if seed%2 else 'Right'])

def poses(actors):
    result=[]
    for actor in actors:
        t=actor.get_transform()
        result.append([t.location.x,t.location.y,t.location.z,t.rotation.yaw])
    return result

def choose(roadmap,spawns,prior):
    xy=np.array([(p.location.x,p.location.y) for p in spawns])
    used=np.unique(np.array(prior,dtype=int)%len(xy))
    dist=np.linalg.norm(xy[:,None]-xy[used],axis=2).min(1) if len(used) else np.full(len(xy),1000.)
    def merit(i):
        w=roadmap.get_waypoint(spawns[i].location)
        near=any(q.is_junction for d in [18,28,38,48] for q in w.next(d))
        return min(dist[i],100)+24*(near and dist[i]>15)
    return max(sorted(set(range(len(xy)))-set(used)),key=merit)

def collect(cfg,out,prior,history,meta,capture):
    inventory=read('reports/g3_five/expanded.json')['towns']
    inventory.update(read('reports/g3_five/supplement.json')['towns'])
    base=Path('data/carla/g3_scale')
    original=read(base/'manifest.json')
    for k in ('rig','input_names','fov','follow_fov','width','height','sample_fps','gamma','world_delta_seconds'):
        assert json.loads(json.dumps(meta[k]))==original[k]
    for n,s,t,i,_ in original['scene_specs']:
        if s=='train':
            prior[t].append(i)
            history[t].append(np.array(read(base/n/'qc.json')['poses'])[:,:2])
    assert set(cfg['weights'])==set(inventory) and not {'Town02','Town03'}&set(inventory)
    accepted={t:0 for t in inventory}
    existing=sorted(out.glob('train_five*'))
    for f in existing:
        if (f/'spawn.json').exists():
            town,i=read(f/'spawn.json')
            prior[town].append(i)
        if not (f/'frames.json').exists():continue
        q=read(f/'qc.json')
        assert q['town']==town and q['spawn']==i
        if q['failures']:continue
        accepted[town]+=1
        history[town].append(np.array(q['poses'])[:,:2])
        meta['scene_specs'].append([f.name,'train',town,i,q['seed']])
    for j in range(len(existing),len(existing)+15):
        if sum(accepted.values())==cfg['additional']:break
        choices=[t for t in cfg['weights'] if len(set(i%inventory[t]['spawns'] for i in prior[t]))<inventory[t]['spawns']]
        if not choices:raise RuntimeError('Independent spawns exhausted')
        town=min(choices,key=lambda t:accepted[t]/cfg['weights'][t])
        seed=cfg['seed']+j
        name=f'train_five{j:04}'
        qc,_=capture(town,'train',name,seed)
        if qc['failures']:continue
        history[town].append(np.array(qc['poses'])[:,:2])
        meta['scene_specs'].append([name,'train',town,qc['spawn'],seed])
        accepted[town]+=1
    if sum(accepted.values())==cfg['additional']:
        for n,*_ in meta['scene_specs']:
            meta['frames'].extend(read(out/n/'frames.json'))
        meta['capture_finished']=time.time()
        temp=out/'complete.tmp'
        temp.write_text(json.dumps(meta))
        temp.rename(out/'manifest.json')
