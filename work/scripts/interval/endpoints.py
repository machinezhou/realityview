"""Additional controls isolate the common coverage change at the two endpoint weights.

Reuse the sealed primary program unchanged. Only the weight expression, names and
recorded code dependencies change. The same native arrays, renderer, and scorer apply.
"""
from pathlib import Path
import os,sys
here=Path(__file__).resolve().parent
extra=['fill','prefer']
task=os.environ['INTERVAL_ENDPOINT']
assert task in ('run','ranges','follow')
p=here/(task+'.py')
source=p.read_text()
def edit(before,after):
    global source
    assert source.count(before)==1
    source=source.replace(before,after)

if task=='run':
    edit("assert arm in meta(here/'protocol.json')['new_arms']","assert arm in ('fill','prefer')")
    edit("pins={","code.extend([here/'endpoints.py',here/'supplement.py'])\npins={")
    edit("w=np.clip((s-5)/25,0,1)","w=np.full_like(s,1. if arm=='prefer' else 0.)")
else:
    import measure
    measure.pin(here/'endpoints.py')
    measure.pin(here/'supplement.py')
    measure.new=extra
    measure.controls=['A_verify','long']
    measure.arms=measure.controls+extra
    if task=='follow':
        edit("results['angle'][3]","results['fill'][3]")
        edit('strict_gain_angle strict_loss_angle','strict_gain_fill strict_loss_fill')
scope={'__name__':'__main__','__file__':str(p)}
exec(compile(source,str(p),'exec'),scope)
