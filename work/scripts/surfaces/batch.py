"""Independent bounded tasks with a shared project disk ceiling."""
import sys,subprocess,json,hashlib,re,os,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
here=Path(__file__).resolve().parent
root=here.parents[2]
name=sys.argv[1]
assert re.fullmatch('phase4_5c[a-z0-9_]*',name)
exp=root/'runs'/name
cfg=json.loads((root/'work/configs/resource_limits.json').read_text())
protocol=hashlib.sha256((here/'protocol.json').read_bytes()).hexdigest()
def guard(reserve,ram):
    used=int(subprocess.check_output(['du','-sB1',str(root)]).split()[0])
    assert used+reserve<cfg['project_disk_bytes'],(used,reserve)
    available=int(next(l for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')).split()[1])*1024
    assert available>ram,available
    return used
def one(r,a):
    frozen=exp/r/a/'freeze.json'
    if frozen.exists():
        assert json.loads((exp/'logs'/f'{a}_{r}/execution.json').read_text())['exit_code']==0
        return
    subprocess.run(['bash',str(here/'job.sh'),name,r,a],check=True,cwd=root)
    assert frozen.exists()
if __name__=='__main__':
    if 'init' in sys.argv[2:]:
        disk=guard(2_350_000_000,30_000_000_000)
        exp.mkdir()
        with (exp/'plan.json').open('x') as f:
            json.dump(dict(protocol=protocol,disk=disk,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                      launcher=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),f)
    assert json.loads((exp/'plan.json').read_text())['protocol']==protocol
    for a in sys.argv[2:]:
        if a=='init':continue
        if a=='sweep':
            guard(1_850_000_000,8_000_000_000)
            for r in ('turn','straight'):one(r,a)
        else:
            mem,block={'base':(14,2300),'surface':(27,1640),'score':(10,340),'review':(5,240)}[a]
            guard(block*1000000,mem*1000000000)
            with ThreadPoolExecutor(4) as pool:
                fs=[pool.submit(one,r,k) for k in (['patch','layers'] if a=='surface' else [a]) for r in ('turn','straight')]
                for f in fs:f.result()
        print('PASS',a,flush=True)
