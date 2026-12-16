"""Validate package paths/size, then unpack only under the project."""
from pathlib import Path
import tarfile,json,time,subprocess
root=Path(__file__).resolve().parents[2];archive=root/'data/carla/packages/CARLA_0.9.15.tar.gz';dest=root/'upstream/carla-0.9.15';dest.mkdir(exist_ok=False);start=time.monotonic()
with tarfile.open(archive,'r:gz') as t:
 members=t.getmembers();total=sum(m.size for m in members)
 assert int(subprocess.check_output(['du','-sB1',str(root)]).split()[0])+total+10_000_000_000<json.loads((root/'work/configs/resource_limits.json').read_text())['project_disk_bytes']
 for m in members:
  path=(dest/m.name).resolve();assert path.is_relative_to(dest.resolve()),m.name
  if m.issym():assert (path.parent/m.linkname).resolve().is_relative_to(dest.resolve()),m.name
  if m.islnk():assert (dest/m.linkname).resolve().is_relative_to(dest.resolve()),m.name
 t.extractall(dest,filter='data')
(root/'reports/g3_carla/setup/unpack.json').write_text(json.dumps({'uncompressed_file_bytes':total,'members':len(members),'elapsed_s':time.monotonic()-start,'license_files':[m.name for m in members if 'licen' in m.name.lower() or 'copyright' in m.name.lower()]},indent=2)+'\n')
print('UNPACKED',total,flush=True)
