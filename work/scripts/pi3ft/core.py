"""Experiment-local paths, fixed split sizes and pair indices."""
from pathlib import Path
import hashlib, json, shutil, subprocess
ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/'data/pi3ft1'
RUN=ROOT/'runs/pi3ft1'
SEED=452026
COUNTS={'train':(140,60),'val':(7,3),'test':(7,3)}
PAIRS=[(t,t-gap) for t in range(5,25) for gap in (1,5)]
RING=['ring_front_center','ring_front_right','ring_side_right','ring_rear_right',
      'ring_rear_left','ring_side_left','ring_front_left']
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(p,o):
    with p.open('x') as f:json.dump(o,f,sort_keys=True,allow_nan=False)
def pin(p,o):
    if p.exists():assert read(p)==o
    else:put(p,o)
def room(b):
    cap=read(ROOT/'work/configs/resource_limits.json')['project_disk_bytes']
    used=int(subprocess.check_output(['du','-sB1',str(ROOT)]).split()[0])
    if cap-used<b or shutil.disk_usage(ROOT).free<b:raise RuntimeError(('disk',used,cap,b))
