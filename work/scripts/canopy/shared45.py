"""Posterior only. Candidate names and immutable inputs for goal two."""
import hashlib,ast,csv,os
from frozen import *
here=Path(__file__).parent
pin(here/'shared45.py')
pin(here/'evaluate.sh')
report=ROOT/'reports/phase4'
receipt=meta(pin(report/'interval/receipt.json'))
base=RUN/os.environ['EXP']/ROUTE
plan=meta(pin(base.parent/'plan.json'))
assert plan['interval']==receipt['files']['overview.csv']
winner=plan['winner']
win=RUN/'phase4_5a'/ROUTE/winner
first=meta(pin(win/'freeze.json',receipt['predictions'][winner+'_'+ROUTE]['freeze']))
first_ranges=meta(pin(win/'ranges.json',first['ranges']))
proposals=base/'sources'
manifest=meta(pin(proposals/'manifest.json'))
sourceinfo=meta(pin(proposals/'input.json',manifest['input']))
assert sourceinfo['raw']['upper']==meta(pin(report/'controls/receipt.json'))['results']['runs/phase4_4a/'+ROUTE+'/gpu_upper']['trace']
for k,v in sourceinfo['code'].items():
    pin(here/k,v)
arms=['A_verify',winner]+plan['arms']
def interval(name):
    with pin(report/'interval'/name,receipt['files'][name]).open() as f:
        return [r for r in csv.DictReader(f) if r['route']==ROUTE and r['arm'] in arms[:2]]

def shared_functions(script,functions):
    p=pin(here.parent/'interval'/script,receipt['source'][script])
    tree=ast.parse(p.read_text())
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in functions]
    assert len(tree.body)==len(functions)
    return compile(tree,str(p),'exec')
