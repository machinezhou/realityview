"""Start only the isolated CARLA instance, collect once, always stop owned process."""
import subprocess,os,time,signal,socket,json,argparse
from pathlib import Path
r=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser();parser.add_argument('--paired',action='store_true');parser.add_argument('--follow-gt',action='store_true');parser.add_argument('--name',default='g3_carla_server_rgb');parser.add_argument('--capture-config');parser.add_argument('--expanded',action='store_true');parser.add_argument('--inventory',action='store_true');parser.add_argument('--scale',action='store_true');args=parser.parse_args()
if args.follow_gt or args.paired:
 assert not (args.follow_gt and args.paired)
 assert not (args.inventory or args.scale or args.expanded or args.capture_config)
 for port in (2200,2201,2202,8200):
  with socket.socket() as check:check.bind(('127.0.0.1',port))
out=r/'runs'/args.name
if args.paired:
 assert out.resolve().parent==r/'runs'
 limits=json.loads((r/'work/configs/resource_limits.json').read_text())
 used=int(subprocess.check_output(['du','-sB1',str(r)]).split()[0])
 if used+26000000000>=limits['project_disk_bytes']:raise SystemExit('Insufficient space for paired controls')
 free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']))
 if free<12000:raise SystemExit('Insufficient GPU headroom for CARLA')
out.mkdir(exist_ok=False)
server=r/'upstream/carla-0.9.15/CarlaUE4.sh';env=os.environ.copy();env['RV_CAPTURE_PATH']=str(out);env['PYTHONFAULTHANDLER']='1';env['XDG_CONFIG_HOME']=str(r/'.cache/g3_carla/config');env['XDG_CACHE_HOME']=str(r/'.cache/g3_carla/cache');env['XDG_DATA_HOME']=str(r/'.cache/g3_carla/share')
for key,folder in [('__GL_SHADER_DISK_CACHE_PATH','nvidia'),('CUDA_CACHE_PATH','cuda'),('MESA_SHADER_CACHE_DIR','mesa')]:env[key]=str(r/'.cache/g3_carla'/folder)
for key in ['XDG_CONFIG_HOME','XDG_CACHE_HOME','XDG_DATA_HOME','__GL_SHADER_DISK_CACHE_PATH','CUDA_CACHE_PATH','MESA_SHADER_CACHE_DIR']:Path(env[key]).mkdir(parents=True,exist_ok=True)
userdir=r/'.cache/g3_carla/user';userdir.mkdir(parents=True,exist_ok=True)
cmd=[str(server),'-RenderOffScreen','-quality-level=Epic','-carla-rpc-port=2200','-nosound','-unattended','-SaveToUserDir',f'-UserDir={userdir}/',f'-abslog={out}/engine.log']
(out/'launch.json').write_text(json.dumps({'command':cmd,'env_overrides':{k:env[k] for k in ['XDG_CONFIG_HOME','XDG_CACHE_HOME','XDG_DATA_HOME']}},indent=2)+'\n')
# Refuse to contact another service at the intended port.
s=socket.socket();assert s.connect_ex(('127.0.0.1',2200))!=0;s.close()
with (out/'stdout.log').open('w') as log:
 runtime_tmp=r/'work/tmp/g3_carla_runtime';runtime_tmp.mkdir(exist_ok=True)
 wrapped=['bwrap','--ro-bind','/','/','--bind',str(r),str(r),'--dev-bind','/dev','/dev','--proc','/proc','--bind',str(runtime_tmp),'/tmp','--die-with-parent','--']+cmd
 if args.expanded:
  assets=r/'upstream/carla-0.9.15-extra/CarlaUE4/Content'
  assert assets.is_dir()
  wrapped[wrapped.index('--'):wrapped.index('--')]=['--ro-bind',str(assets),str(server.parent/'CarlaUE4/Content')]
 p=subprocess.Popen(wrapped,cwd=server.parent,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 try:
  import carla
  client=None
  for _ in range(90):
   if p.poll() is not None:raise RuntimeError(f'CARLA exited {p.returncode}')
   try:
    client=carla.Client('127.0.0.1',2200,worker_threads=2);client.set_timeout(3)
    print('SERVER',client.get_server_version(),flush=True);break
   except RuntimeError:time.sleep(2)
  else:raise TimeoutError('CARLA startup readiness timeout')
  subprocess.run([str(r/'.conda/envs/g3_carla/bin/python'),str(r/'work/scripts'/('paired_capture.py' if args.paired else 'follow_gt.py' if args.follow_gt else 'five_inventory.py' if args.inventory else 'collect_scale.py' if args.scale else 'collect_g3.py'))]+(['--config',args.capture_config] if args.capture_config else []),cwd=r,env=env,check=True)
 finally:
  # The launcher can exit before the renderer. Only signal our own new session.
  def live_server_group():
   p.poll()
   for f in Path('/proc').glob('[0-9]*/stat'):
    try:
     state,_,group,session=f.read_text(errors='replace').rsplit(')',1)[1].split()[:4]
    except (FileNotFoundError,ProcessLookupError,PermissionError):
     continue
    if state!='Z' and group==session==str(p.pid):return True
   return False
  for sig,delay in [(signal.SIGTERM,20),(signal.SIGKILL,5)]:
   if not live_server_group():break
   try:os.killpg(p.pid,sig)
   except ProcessLookupError:break
   until=time.monotonic()+delay
   while live_server_group() and time.monotonic()<until:time.sleep(.2)
  stopped=not live_server_group()
  (out/'exit.json').write_text(json.dumps({'server_returncode':p.poll(),'owned_process_stopped':stopped})+'\n')
  if not stopped:raise RuntimeError('CARLA session still active')
