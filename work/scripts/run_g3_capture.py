"""Start only the isolated CARLA instance, collect once, always stop owned process."""
import subprocess,os,time,signal,socket,json
from pathlib import Path
r=Path(__file__).resolve().parents[2];out=r/'runs/g3_carla_server';out.mkdir(exist_ok=False)
server=r/'upstream/carla-0.9.15/CarlaUE4.sh';env=os.environ.copy();env['XDG_CONFIG_HOME']=str(r/'.cache/g3_carla/config');env['XDG_CACHE_HOME']=str(r/'.cache/g3_carla/cache');env['XDG_DATA_HOME']=str(r/'.cache/g3_carla/share')
for key in ['XDG_CONFIG_HOME','XDG_CACHE_HOME','XDG_DATA_HOME']:Path(env[key]).mkdir(parents=True,exist_ok=True)
userdir=r/'.cache/g3_carla/user';userdir.mkdir(parents=True,exist_ok=True)
cmd=[str(server),'-RenderOffScreen','-quality-level=Epic','-carla-rpc-port=2200','-nosound','-unattended',f'-UserDir={userdir}',f'-abslog={out}/engine.log']
(out/'launch.json').write_text(json.dumps({'command':cmd,'env_overrides':{k:env[k] for k in ['XDG_CONFIG_HOME','XDG_CACHE_HOME','XDG_DATA_HOME']}},indent=2)+'\n')
# Refuse to contact another service at the intended port.
s=socket.socket();assert s.connect_ex(('127.0.0.1',2200))!=0;s.close()
with (out/'stdout.log').open('w') as log:
 p=subprocess.Popen(cmd,cwd=server.parent,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 try:
  import carla
  client=carla.Client('127.0.0.1',2200);client.set_timeout(3)
  for _ in range(90):
   if p.poll() is not None:raise RuntimeError(f'CARLA exited {p.returncode}')
   try:print('SERVER',client.get_server_version(),flush=True);break
   except RuntimeError:time.sleep(2)
  else:raise TimeoutError('CARLA startup readiness timeout')
  subprocess.run([str(r/'.conda/envs/g3_carla/bin/python'),str(r/'work/scripts/collect_g3.py')],cwd=r,env=env,check=True)
 finally:
  if p.poll() is None:
   os.killpg(p.pid,signal.SIGTERM)
   try:p.wait(20)
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
  (out/'exit.json').write_text(json.dumps({'server_returncode':p.returncode,'owned_process_stopped':True})+'\n')
