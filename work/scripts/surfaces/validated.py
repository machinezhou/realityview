"""A bounded follow-up using frozen outputs, with no repeat of the reference replay."""
from batch import *
import hashlib
parent=root/'runs'/json.loads((here/'validation.json').read_text())['parent']
assert name!=parent.name
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def init():
    assert json.loads((parent/'selection.json').read_text())['pick']=='base'
    disk=guard(1_650_000_000,29_000_000_000)
    exp.mkdir()
    (exp/'logs').mkdir()
    for r in ('turn','straight'):
        (exp/r).mkdir()
        for file in (Path(r)/'base',Path('logs')/('base_'+r)):
            (exp/file).symlink_to(os.path.relpath(parent/file,(exp/file).parent),target_is_directory=True)
    (exp/'plan.json').write_text(json.dumps(dict(protocol=protocol,disk=disk,
        launcher=sha(here/'batch.py'),extra=sha(here/'validation.json'),driver=sha(Path(__file__)),
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),first=sha(parent/'selection.json'))))
def submit(r,a):
    sh=here/'job.sh'
    body=sh.read_text()
    def change(src,dst):
        nonlocal body
        assert body.count(src)==1,src
        body=body.replace(src,dst)
    change('sweep|base|patch|layers|score|review','sweep|base|patch|layers|score|review|votes')
    change('sweep) script=sweep;;','''sweep)
 mount_ro runs/phase4_5c/$route/sweep runs/input/search
 script=refine;;
votes)
 for s in sweep base patch layers; do mount_ro runs/$name/$route/$s runs/input/$s; done
 script=votes;;''')
    change('script=$job;;','''mount_ro runs/$name/$route/votes runs/input/votes
 script=validated_$job;;''')
    subprocess.run(['bash','-c',body,str(sh),name,r,a],cwd=root,check=True)
    assert (exp/r/a/'freeze.json').is_file()
def group(steps):
    with ThreadPoolExecutor(4) as pool:
        jobs=[pool.submit(submit,r,a) for a in steps for r in ('turn','straight')]
        for j in jobs:j.result()
if __name__=='__main__':
    for step in sys.argv[2:]:
        if step=='init':init();continue
        plan=json.loads((exp/'plan.json').read_text())
        assert plan['driver']==sha(Path(__file__)) and plan['extra']==sha(here/'validation.json')
        if step=='sweep':
            guard(1_630_000_000,6_000_000_000)
            for r in ('turn','straight'):submit(r,step)
        elif step=='surface':
            guard(1_340_000_000,27000000000)
            group(['patch','layers'])
        elif step in ['score','votes','review']:
            guard(365000000,10500000000)
            group([step])
        print('PASS',step,flush=True)
