"""Postprocess sealed outputs only. Keep the launch and exit records for each isolated step."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,subprocess,sys,re
here=Path(__file__).resolve().parent
root=here.parents[2]
name=sys.argv[1]
assert re.fullmatch('phase4_5b[a-z0-9_]*',name)
exp=root/'runs'/name
def low():
    disk=int(subprocess.check_output(['du','-sB1',str(root)]).split()[0])
    assert disk+450000000<json.loads((root/'work/configs/resource_limits.json').read_text())['project_disk_bytes']
def process(action,r):
    low()
    if action=='follow':
        return subprocess.run(['bash',str(here/'evaluate.sh'),name,r,'follow'],cwd=root,check=True)
    script=here/'evaluate.sh'
    command=script.read_text().replace('work/scripts/canopy/$step.py','work/scripts/canopy/compare.py')
    command=command.replace('mount_ro runs/phase4_4a/$route/A_verify/data','mount_ro reports/phase4/canopy "$base/follow" runs/phase4_4a/$route/A_verify/data')
    assert command.count('canopy/compare.py')==1
    subprocess.run(['bash','-c',command,str(script),name,r,'follow','review'],cwd=root,check=True)
def both(action):
    with ThreadPoolExecutor(2) as pool:
        for j in [pool.submit(process,action,r) for r in ['straight','turn']]:
            j.result()
if __name__=='__main__':
    if 'review' not in sys.argv:
        both('follow')
        subprocess.run([sys.executable,'-IBu',str(here/'export.py'),name],cwd=root,check=True)
    both('review')

