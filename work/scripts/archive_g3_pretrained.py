"""Publish lightweight evidence only, never weights or complete input datasets."""
from pathlib import Path
import hashlib,json,shutil
root=Path(__file__).resolve().parents[2];dest=root/'reports/g3_gcd_pretrained'
for name in ['g3_gcd_offline_zero','g3_gcd_offline_lora','g3_gcd_offline_adapted','g3_gcd_fixed_validation']:
 src=root/'runs'/name;d=dest/name;d.mkdir(exist_ok=True)
 for pattern in ['result.json','config.yaml','curve.json','probe.json','*_review.jpg']:
  for p in src.glob(pattern):shutil.copy2(p,d/p.name)
 m=root/'runs'/(name+'_monitor');d=dest/(name+'_monitor');d.mkdir(exist_ok=True)
 for p in m.glob('*'):
  if p.is_file() and p.suffix in ['.json','.csv','.log']:
   (d/p.name).write_text('\n'.join(x.rstrip() for x in p.read_text(errors='replace').splitlines())+'\n')
old=dest/'superseded_causal';old.mkdir(exist_ok=True)
for name in ['execution.json','recovery.json','superseded.json']:
 p=root/'runs/g3_gcd_direct_zero_monitor'/name
 if p.exists():shutil.copy2(p,old/name)
base=json.loads((root/'reports/gcd/baseline_integrity.json').read_text())
assert all(hashlib.sha256((root/p).read_bytes()).hexdigest()==h for p,h in base['files'].items())
(dest/'p0_integrity.json').write_text(json.dumps({'unchanged':True,'files':base['files']},indent=2)+'\n')
files=list((root/'work/scripts').glob('g3_gcd_*.py'))+[root/'work/scripts/g3_offline_sequence.py',root/'work/scripts/archive_g3_pretrained.py',root/'work/scripts/review_g3_pretrained.py',root/'work/configs/resource_limits.json']
(dest/'code_manifest.json').write_text(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')
print('Evidence archived; frozen P0 integrity PASS')
