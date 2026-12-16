"""Archive bounded-run evidence without distributing datasets or model weights."""
from pathlib import Path
import json,shutil,hashlib,subprocess
root=Path(__file__).resolve().parents[2];report=root/'reports/g3_carla'
for name in ['g3_carla_download','g3_carla_download_parallel','g3_carla_download_resume','g3_carla_unpack_resume','g3_capture_monitor','g3_capture_ready_monitor','g3_capture_snapshot_monitor','g3_capture_streams_monitor','g3_capture_rgb_monitor','g3_six_rgb_monitor']:
 src=root/'runs'/name
 if not src.exists():continue
 dest=report/'execution'/name;dest.mkdir(parents=True,exist_ok=True)
 for f in ['execution.json','resources.csv','stdout.log']:
  p=src/f
  if p.exists():(dest/f).write_text('\n'.join(line.rstrip() for line in p.read_text(errors='replace').splitlines())+'\n')
for name in ['g3_six_rgb']:
 src=root/'runs'/name
 if not src.exists():continue
 dest=report/name;dest.mkdir(exist_ok=True)
 for f in ['config.json','curve.json','metrics.json','result.json']:
  if (src/f).exists():shutil.copy2(src/f,dest/f)
base=json.loads((root/'reports/gcd/baseline_integrity.json').read_text());assert all(hashlib.sha256((root/p).read_bytes()).hexdigest()==h for p,h in base['files'].items())
(report/'setup/p0_integrity.json').write_text(json.dumps({'unchanged':True,'files':base['files']},indent=2)+'\n')
files=list((root/'work/scripts').glob('*g3*.py'))+[root/'work/scripts/collect_g3.py',root/'work/configs/resource_limits.json']
(report/'code_manifest.json').write_text(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')
print('Archived evidence; P0 hashes unchanged')
