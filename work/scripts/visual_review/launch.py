"""Reuse the isolated evaluation mounts with a distinct output directory."""
from pathlib import Path
import json,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
here=Path(__file__).resolve().parent
root=here.parents[2]
assert int(subprocess.check_output(['du','-sB1',str(root)]).split()[0])+1_000_000_000<json.loads((root/'work/configs/resource_limits.json').read_text())['project_disk_bytes']
def run(route):
    script=here.parent/'canopy/evaluate.sh'
    cmd=script.read_text().replace('work/scripts/canopy/$step.py','work/scripts/visual_review/delta.py')
    cmd=cmd.replace('mount_ro runs/phase4_4a/$route/A_verify/data','mount_ro reports/phase4/canopy "$base/follow" runs/phase3_8m/$route/input/frames_pc runs/phase4_4a/$route/A_verify/data')
    subprocess.run(['bash','-c',cmd,str(script),'phase4_5b',route,'follow','visual'],cwd=root,check=True)
with ThreadPoolExecutor(2) as pool:
    list(pool.map(run,['straight','turn']))
