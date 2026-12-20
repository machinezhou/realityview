"""Freeze the 8 m result before any target measurements. Only the server sandbox is writable by UE."""
import hashlib
import os,sys,subprocess,socket,time,signal,json
from pathlib import Path
r=Path.cwd()


def launch(d,renderer,reserve):
    out=d/'session'
    out.mkdir()
    for port in (2200,2201,2202,8200):
        with socket.socket() as s:s.bind(('127.0.0.1',port))
    assert int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']))>=12000
    assert int(subprocess.check_output(['du','-sB1',str(r)]).split()[0])+reserve < json.loads((r/'work/configs/resource_limits.json').read_text())['project_disk_bytes']
    server=r/'upstream/carla-0.9.15/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping'
    env=os.environ.copy()
    for k,n in [('HOME','home'),('TMPDIR','tmp'),('XDG_CACHE_HOME','cache'),('XDG_DATA_HOME','data'),('XDG_CONFIG_HOME','config'),('__GL_SHADER_DISK_CACHE_PATH','nvidia'),('CUDA_CACHE_PATH','cuda'),('MESA_SHADER_CACHE_DIR','mesa')]:
        env[k]=str(out/n)
        (out/n).mkdir()
    (out/'user').mkdir()
    cmd=[str(server),'CarlaUE4','-RenderOffScreen','-quality-level=Epic','-carla-rpc-port=2200','-nosound','-unattended','-SaveToUserDir','-UserDir='+str(out/'user')+'/', '-abslog='+str(out/'engine.log')]
    wrapped=['bwrap','--ro-bind','/','/','--bind',str(out),str(out),'--dev-bind','/dev','/dev','--proc','/proc','--bind',str(out/'tmp'),'/tmp','--die-with-parent','--']+cmd
    (out/'launch.json').write_text(json.dumps(wrapped,indent=2))
    with (out/'stdout.log').open('x') as f:
        proc=subprocess.Popen(wrapped,cwd=r/'upstream/carla-0.9.15',env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            import carla
            for _ in range(14):
                if proc.poll() is not None:raise RuntimeError('server terminated')
                try:
                    client=carla.Client('127.0.0.1',2200,worker_threads=2)
                    client.set_timeout(3)
                    print(client.get_server_version(),flush=True)
                    break
                except RuntimeError: time.sleep(1)
            else: raise TimeoutError('startup')
            subprocess.run([sys.executable,'-B',str(renderer)],check=True,cwd=r,env=env)
        finally:
            for sig in (signal.SIGTERM,signal.SIGKILL):
                try:os.killpg(proc.pid,sig)
                except ProcessLookupError:break
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:continue
                break
            (out/'exit.json').write_text(json.dumps({'status':proc.poll()}))


if __name__=='__main__':
    d=r/'runs/space01/truth_8m'
    d.mkdir()
    def sha(p):
        with p.open('rb') as f:
            return hashlib.sha256(f.read()).hexdigest()
    files=[r/'runs/space01/review/shift_8m'/n for n in ['after.mp4','audit.json']]
    files+=sorted((r/'runs/space01/study').glob('*/frozen.json'))
    files+=[r/'work/scripts/paired_capture.py',Path(__file__),Path(__file__).with_name('truth_render.py')]
    (d/'before.json').write_text(json.dumps({str(f.resolve().relative_to(r)):sha(f) for f in files},indent=2))
    launch(d,Path(__file__).with_name('truth_render.py'),2*10**9)
