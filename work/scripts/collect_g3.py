"""320 synchronized six-view RGB + Follow pairs; no model-side geometry."""
import carla,queue,json,time,hashlib,math,random,argparse
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser();parser.add_argument('--config');args=parser.parse_args()
capture_cfg=json.loads((ROOT/args.config).read_text()) if args.config else {}
OUT=(ROOT/capture_cfg.get('output','data/carla/g3_smoke_v1')).resolve();assert OUT.is_relative_to(ROOT);OUT.mkdir(exist_ok=False)
client=carla.Client('127.0.0.1',2200,worker_threads=2);client.set_timeout(120)
assert client.get_server_version().startswith('0.9.15')
rig=[('front',1.5,0,1.7,0,0),('front_right',1.2,.7,1.7,60,0),('rear_right',-1.2,.7,1.7,120,0),('rear',-1.5,0,1.7,180,0),('rear_left',-1.2,-.7,1.7,-120,0),('front_left',1.2,-.7,1.7,-60,0),('follow',-8,0,8,0,-25.4)]
scenes=[('train0','train','Town01',0,101),('train1','train','Town01',30,102),('train2','train','Town01',60,103),('val0','val','Town02',0,201),('test0','test','Town03',0,301)]
scenes=capture_cfg.get('scenes',scenes)
meta={'carla_version':client.get_server_version(),'rig':rig,'fov':100,'follow_fov':90,'width':384,'height':256,'world_delta_seconds':.05,'sample_fps':10,'input_names':[x[0] for x in rig[:-1]],'target_name':'follow','scene_specs':scenes,'rgb_postprocess':True,'gamma':2.2,'motion_blur_intensity':0.0,'traffic_lights':'all green and frozen for smoke motion','frames':[],'capture_started':time.time()}
if 'old' in capture_cfg:
 meta['routes']={}
 meta['scene_specs']=[]
for name,split,town,spawn_idx,seed in scenes:
 random.seed(seed);world=client.load_world(town);world.set_weather(carla.WeatherParameters.ClearNoon)
 settings=world.get_settings();settings.synchronous_mode=True;settings.fixed_delta_seconds=.05;settings.substepping=True;settings.max_substep_delta_time=.01;settings.max_substeps=5;settings.no_rendering_mode=False;world.apply_settings(settings)
 world.tick(60)
 print('WORLD_READY',name,flush=True)
 tm=client.get_trafficmanager(8200);tm.set_synchronous_mode(True);tm.set_random_device_seed(seed)
 for light in world.get_actors().filter('traffic.traffic_light'):
  light.set_state(carla.TrafficLightState.Green);light.freeze(True)
 actors=[];sensors=[];qs={};scene_dir=OUT/name;scene_dir.mkdir()
 try:
  bps=world.get_blueprint_library();bp=bps.find('vehicle.tesla.model3');bp.set_attribute('role_name','hero');bp.set_attribute('color','30,60,150')
  roadmap=world.get_map();spawns=roadmap.get_spawn_points()
  if 'old' in capture_cfg:
   xy=np.array([(s.location.x,s.location.y) for s in spawns])
   used=[i%len(spawns) for i in capture_cfg['old'][town]]
   used.extend(s[3] for s in meta['scene_specs'] if s[2]==town)
   distances=np.linalg.norm(xy[:,None]-xy[used],axis=2).min(axis=1)
   spawn_idx=int(distances.argmax())
   route=dict(start_separation=float(distances.max()),samples=[])
   meta['routes'][name]=route
   meta['scene_specs'].append([name,split,town,spawn_idx,seed])
   (OUT/'registered.json').write_text(json.dumps(meta['scene_specs']))
  ego=world.spawn_actor(bp,spawns[spawn_idx%len(spawns)]);actors.append(ego);world.tick(60);ego.set_autopilot(True,8200);tm.auto_lane_change(ego,False);tm.vehicle_percentage_speed_difference(ego,25)
  # Small deterministic traffic set, no labels are passed to learning.
  options=[b for b in bps.filter('vehicle.*') if b.has_attribute('number_of_wheels') and b.get_attribute('number_of_wheels').as_int()==4]
  for tr in random.sample(spawns,min(16,len(spawns))):
   v=world.try_spawn_actor(random.choice(options),tr)
   if v:actors.append(v);world.tick(60);v.set_autopilot(True,8200)
  print('TRAFFIC_READY',name,len(actors),flush=True)
  for cam,x,y,z,yaw,pitch in rig:
   bp=bps.find('sensor.camera.rgb');bp.set_attribute('image_size_x','384');bp.set_attribute('image_size_y','256');bp.set_attribute('fov','90' if cam=='follow' else '100');bp.set_attribute('sensor_tick','0.0');bp.set_attribute('enable_postprocess_effects','True');bp.set_attribute('gamma','2.2');bp.set_attribute('motion_blur_intensity','0.0')
   sensor=world.spawn_actor(bp,carla.Transform(carla.Location(x=x,y=y,z=z),carla.Rotation(yaw=yaw,pitch=pitch)),attach_to=ego,attachment_type=carla.AttachmentType.Rigid);sensors.append(sensor);qs[cam]=queue.Queue();sensor.listen(qs[cam].put);(scene_dir/cam).mkdir()
  def tick():
   fid=world.tick(60);images={}
   for cam,q in qs.items():
    while True:
     try:im=q.get(timeout=30)
     except queue.Empty:raise RuntimeError(f'No {cam} image for world frame {fid}; listener={sensors[list(qs).index(cam)].is_listening}')
     if im.frame==fid:images[cam]=im;break
     if im.frame>fid:raise RuntimeError(f'camera {cam} ahead {im.frame}>{fid}')
   ts=[im.timestamp for im in images.values()];assert max(ts)-min(ts)<1e-8
   return fid,images,ts[0]
  print('SENSORS_READY',name,flush=True)
  # Sensor subscriptions are asynchronous; let every stream initialize before exact matching.
  for _ in range(10):world.tick(60);time.sleep(.1)
  print('STREAM_QUEUES',name,{k:q.qsize() for k,q in qs.items()},flush=True)
  for _ in range(30):tick()
  print('WARMUP_READY',name,flush=True)
  for i in range(64):
   tick();fid,images,stamp=tick();files={};hashes={}
   if 'old' in capture_cfg:
    pose=ego.get_transform();loc=pose.location
    side=any(loc.distance(v.get_location())<40 and abs((v.get_location().x-loc.x)*pose.get_right_vector().x+(v.get_location().y-loc.y)*pose.get_right_vector().y)>5 and v.get_velocity().length()>1 for v in actors[1:])
    route['samples'].append([loc.x,loc.y,pose.rotation.yaw,roadmap.get_waypoint(loc).is_junction,side])
   for cam,im in images.items():
    arr=np.frombuffer(im.raw_data,dtype=np.uint8).reshape(256,384,4)[:,:,:3][:,:,::-1];p=scene_dir/cam/f'{i:04d}.png';Image.fromarray(arr).save(p);files[cam]=str(p.relative_to(OUT));hashes[cam]=hashlib.sha256(p.read_bytes()).hexdigest()
   meta['frames'].append({'scene':name,'split':split,'index':i,'world_frame':fid,'timestamp':stamp,'camera_frame_ids':{k:v.frame for k,v in images.items()},'files':files,'sha256':hashes})
  (OUT/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n');print('CAPTURED',name,flush=True)
 finally:
  for s in sensors:
   if s.is_alive:s.stop();s.destroy()
  for v in actors:
   if v.is_alive:v.set_autopilot(False,8200)
  world.tick(60)
  for v in actors:
   if v.is_alive:v.destroy()
  settings.synchronous_mode=False;settings.fixed_delta_seconds=None;world.apply_settings(settings);tm.set_synchronous_mode(False)
assert len(meta['frames'])==64*len(scenes)
meta['capture_finished']=time.time();(OUT/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n');print(f'COMPLETE {len(meta["frames"])} synchronized groups',flush=True)
