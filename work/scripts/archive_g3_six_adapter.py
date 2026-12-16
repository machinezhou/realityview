"""Archive six-view evidence without moving datasets or trained weights."""
from pathlib import Path
import json,hashlib,shutil,subprocess
r=Path(__file__).resolve().parents[2];out=r/'reports/g3_six_adapter';out.mkdir(exist_ok=True)
for name in ['g3_six_adapter_smoke','g3_six_adapter_smoke_eval','g3_six_expanded','g3_six_expanded_eval','g3_six_increment_capture']:
 for suffix in ['', '_monitor']:
  src=r/'runs'/(name+suffix)
  if not src.exists():continue
  dst=out/(name+suffix);dst.mkdir(exist_ok=True)
  for pattern in ['*.json','*.csv','stdout.log','*_review.jpg']:
   for p in src.glob(pattern):
    if p.suffix in ['.log','.csv']:(dst/p.name).write_text('\n'.join(x.rstrip() for x in p.read_text(errors='replace').splitlines())+'\n')
    else:shutil.copy2(p,dst/p.name)
base=json.loads((r/'reports/gcd/baseline_integrity.json').read_text());assert all(hashlib.sha256((r/p).read_bytes()).hexdigest()==h for p,h in base['files'].items())
(out/'integrity.json').write_text(json.dumps({'p0_unchanged':True,'files':base['files'],'original_320_manifest_sha256':hashlib.sha256((r/'data/carla/g3_smoke_v1/manifest.json').read_bytes()).hexdigest()},indent=2)+'\n')
files=[r/'work/scripts'/n for n in ['g3_six_adapter.py','train_g3_six_adapter.py','eval_g3_six_adapter.py','collect_g3.py','run_g3_capture.py','validate_g3_increment.py','g3_six_expand_sequence.py','bounded_run.py','summarize_g3_six.py','g3_gcd_common.py','g3_gcd_lora.py','g3_env.sh','project_env.sh']]+[r/'work/configs/g3_training_increment.json',r/'work/configs/resource_limits.json']
(out/'code_manifest.json').write_text(json.dumps({str(p.relative_to(r)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')
(out/'disk.json').write_text(json.dumps({'project_allocated_bytes':int(subprocess.check_output(['du','-sB1',str(r)],text=True).split()[0]),'limits_source':'work/configs/resource_limits.json'},indent=2)+'\n')
print('Six-view evidence and P0 integrity archived')
