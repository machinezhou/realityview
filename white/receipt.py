"""Recompute ego signals from own causal stream. Validate preview and label separation."""
import sys,json,subprocess
from pathlib import Path
import numpy as np
from signals import sample
from pair import load,save,sha
from audit import decoded

def receipt(base):
    result={}
    for d in [base,*sorted(base.parent.glob(base.name+'_*'))]:
        audit=load(d/'audit.json')
        src=Path(load(d/'manifest.json')['source'])
        prev=[True]*3
        inputs=load(d/'inputs.json')
        hashes=load(d/'optical_hashes.json')
        assert len(inputs['frames'])==len(hashes)==100
        for item,h in zip(inputs['frames'],hashes):
            t=item['t']
            stem=src/f'{t:03}'
            signal=load(stem.with_suffix('.json'))['ego_request']
            crop=np.load(str(stem)+'_witness.npy',mmap_mode='r')[0]
            own=sample(crop,signal,prev)
            prev=signal
            sr=load(Path(item['sr']))
            assert sr['ego_valid']==own['valid'] and sr['ego_lights']==own['state']
            assert all('lights' not in x and 'state' not in x for x in sr['actors'])
            assert item['fish']==str(stem)+'_fish.npy'
            assert not any(x in json.dumps(item) for x in ('_gt.','_optical','_labels','_witness'))
            assert sha(Path(item['sr']))==item['sr_sha']
            assert sha(Path(str(stem)+'_ego2.json'))==h['ego2']
            assert sha(Path(str(stem)+'_optical2.json'))==h['optical2']
        audit['videos']['lights']=decoded(d/'lights.mp4')
        if d==base:audit['videos']['clean']=decoded(d/'clean.mp4')
        audit['capture_source']=load(src.parent/'plan.json')['source']
        audit['video_sha256']={k:sha(d/(k+'.mp4')) for k in audit['videos']}
        result[src.name]=audit
    assert len(result)==10
    return result

if __name__=='__main__':
    data=receipt(Path(sys.argv[1]))
    save(Path(sys.argv[2]),data)
    print(np.sum([r['lamp_off_on_unknown'] for r in data.values()],axis=0))
