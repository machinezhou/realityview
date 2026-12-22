"""Run the exact 4.4 single-history code with an explicit per-window index table."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
stage=sys.argv.pop()
assert stage in ('window','prepare')
program=(here/(stage+'.py')).read_text()
if stage=='window':
    changes=[("lag={'upper':6,'repeat':0,'long':30,'sensor':6,'longsensor':30}[arm]",
              "lag=50\nselection=meta(out/'history.json')['selection']\nassert arm=='adaptive'"),
        ('src=max(0,t-lag)',"src=t-selection[t]['lag']\n    assert max(0,t-50)<=src<=max(0,t-1)"),
        ("(arm=='long' and t<=6)","(t-src==min(6,t))"),
        ("arm=arm,lag=lag","arm=arm,lag=lag,history=digest(out/'history.json')"),
        ("(Path(__file__),Path(__file__).with_name('gpu.sh')","(Path(__file__),here/'window.py',here/'adaptive.sh',here/'gpu.sh'")]
else:
    changes=[("gpu={'repeat'","gpu={'adaptive':['adaptive'],'repeat'"),
        ("('long','sensor','longsensor')","('adaptive','long','sensor','longsensor')"),
        ("[Path(__file__),Path(__file__).with_name('cpu.sh')","[Path(__file__),here/'adaptive.sh',here/'prepare.py',here/'cpu.sh'")]
for a,b in changes:
    assert program.count(a)==1
    program=program.replace(a,b)
exec(compile(program,str(here/(stage+'.py')),'exec'))
