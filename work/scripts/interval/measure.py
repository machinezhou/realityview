"""Read-only posterior evaluation of individually frozen results."""
from frozen import *
import csv,os,hashlib
here=Path(__file__).parent
pin(here/'evaluate.sh')
pin(here/'measure.py')
old44=ROOT/'reports/phase4/controls'
receipt=meta(pin(old44/'receipt.json'))
prev=RUN/'phase4_4a'/ROUTE
base=RUN/os.environ['EXP']/ROUTE
new=meta(pin(here/'protocol.json'))['new_arms']
controls=['A_verify','long','adaptive']
arms=controls+new
def earlier(name):
    return receipt['results'][str((prev/name).relative_to(ROOT))]

def table(name):
    return list(csv.DictReader(pin(old44/name,receipt['files'][name]).open()))

def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()

def read_ranges(arm):
    d=base/arm
    obj=meta(pin(d/'ranges.json'))
    ref=meta(pin(d/'input.json',obj['input']))
    assert ref['arm']==arm and ref['lookahead']==0 and ref['seed']==0
    for k,h in ref['code'].items():
        pin(ROOT/k,h)
    assert ref['inputs']['long']==earlier('gpu_long')['trace']
    assert ref['inputs']['b'][1]==earlier('score_long')['layers']['study/roadview/frozen.json']
    assert ref['inputs']['a'][1]==digest(pin(PAIR/'study/roadview/frozen.json'))
    assert ref['inputs']['camera']==digest(pin(CAM/'streams.json'))
    assert ref['space']==receipt['space']
    return obj['frames']
