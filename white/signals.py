"""Causal lamp readout for the simulator rig only. No target or fisheye images."""
from pathlib import Path
import json,sys
import numpy as np

def measure(crop):
    # Projected rear lamp apertures for the fixed Model3 witness rig. Use both
    # brake lights; chroma suppresses brightness changes from neutral reflections.
    if crop.shape!=(60,280,3): raise ValueError(crop.shape)
    def chroma(x,y,w,h,channel):
        p=crop[y:y+h,x:x+w].mean((0,1))
        return float(p[channel]-p[2])
    return [min(chroma(x,27,20,9,0) for x in (45,215)),
            chroma(28,27,12,8,1),chroma(240,27,12,8,1)]

def sample(crop,request,previous,model='tesla.model3'):
    from rear_meter import scores as read_meter
    scores=measure(crop) if model=='tesla.model3' else read_meter(crop,model)
    state=[]
    for cmd,value,(low,high) in zip(request,scores,[(52,85),(31,55),(31,55)]):
        # A stable OFF request precludes emission. Check for conflicting optical
        # evidence and never use this shortcut during switch-off decay.
        if not cmd and not previous[len(state)] and value<high:
            state.append(False)
        elif value>=high:
            state.append(True if cmd else None)
        elif value<=low:
            state.append(False if not (len(state)==0 and cmd) else None)
        else:
            state.append(None)
    return dict(state=state,valid=[v is not None for v in state],chroma=scores)

def run(src):
    fleet=json.loads((src.parent/'rig.json').read_text()).get('fleet')
    history={}
    last_ego=[True]*3
    for i in range(100):
        stem=src/f'{i:03}'
        frame=json.loads(stem.with_suffix('.json').read_text())
        witness=np.load(str(stem)+'_witness.npy')
        # The ego branch sees its own request and rear light meter only.
        previous=[history.get(key,[True]*3) for key in frame['ids']]
        ego=sample(witness[0],frame['ego_request'],last_ego)
        last_ego=frame['ego_request']
        with open(str(stem)+'_ego2.json','x') as f:
            json.dump(dict(frame=frame['frame'],state=ego['state'],valid=ego['valid']),f)
        control=json.loads(Path(str(stem)+'_labels.json').read_text())
        assert len(control['request'])==len(witness)==len(frame['ids'])
        labels=[sample(img,cmd,prior,fleet[j]['model'] if fleet else 'tesla.model3')
                for j,(img,cmd,prior) in enumerate(zip(witness,control['request'],previous))]
        history=dict(zip(frame['ids'],control['request']))
        with open(str(stem)+'_optical2.json','x') as f:
            json.dump(dict(frame=frame['frame'],actors=labels,readback=control['readback']),f)

if __name__=='__main__':
    for path in sys.argv[1:]:run(Path(path))
