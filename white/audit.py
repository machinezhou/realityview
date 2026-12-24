"""Audit completed footage. This reads supervision; never import it from geometry."""
from pathlib import Path
import sys, subprocess
import numpy as np
from PIL import Image
from pair import sha,load,save

def decoded(path):
    info=subprocess.check_output(['ffprobe','-loglevel','error','-count_frames','-show_entries',
        'stream=width,height,nb_read_frames,r_frame_rate','-of','csv=p=0',str(path)]).decode().strip()
    assert info.endswith('10/1,100'), info
    return info

def audit(d):
    manifest=load(d/'manifest.json')
    src=Path(manifest['source'])
    rig=load(src.parent/'rig.json')
    assert sha(d/'input/static.json')==manifest['static']
    assert sha(src.parent/'markings.json')==manifest['markings']
    assert sha(src.parent/'rig.json')==manifest['rig'] and sha(src.parent/'roads.json')==manifest['roads']
    assert [r[0] for r in rig['rig']]==['front','rear','left','right']
    for key,x,y,z,angle in rig['rig']:
        pose=np.array(rig['sensors'][key+'forward'][0])
        np.testing.assert_allclose(pose[:3,3]-rig['base'],[x,y,z],atol=1e-5)
        np.testing.assert_allclose(pose[:3,0],[np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle)),0],atol=1e-5)
    reviews=load(d/'review.json')
    assert len(reviews)==len(manifest['frames'])==100
    index=[]
    prev=None
    lamp=[]
    counts=np.zeros((3,3),int)
    optical=[]
    for t,row in enumerate(manifest['frames']):
        stem=f'{t:03}'
        path=src/(stem+'.json')
        frame=load(path)
        review=reviews[t]
        sr=load(d/'input'/(stem+'.json'))
        signal=load(src/(stem+'_ego2.json'))
        labels=load(src/(stem+'_optical2.json'))
        assert signal['frame']==labels['frame']==row['frame']
        assert signal['state']==sr['ego_lights'] and signal['valid']==sr['ego_valid']
        for meter in labels['actors']:
            for channel,value in enumerate(meter['state']):
                counts[channel,2 if value is None else int(value)]+=1
        optical.append({key:sha(src/(stem+'_'+key+ext)) for key,ext in
                        [('optical2','.json'),('ego2','.json'),('witness','.npy')]})
        assert row['source']==sha(path) and frame['ns']==sr['ns']==row['ns']
        assert frame['frame']==row['frame']==sr['frame']
        assert frame['exposure_ns']==[frame['ns']]*4
        expected=frame['ids']
        if manifest.get('omit_traffic'):
            assert len(expected)==2
            expected=expected[:1]
        assert expected==[a['track'] for a in sr['actors']]
        if prev:
            assert prev['frame']+1==row['frame'] and abs(row['ns']-prev['ns']-10**8)<1000
        prev=row
        fish=src/(stem+'_fish.npy')
        assert review['t']==t and review['fish']==sha(fish)
        assert review['gt']==sha(src/(stem+'_gt.npy')) and review['labels']==sha(src/(stem+'_labels.json'))
        assert row['geometry']==sha(d/'input'/(stem+'.npz'))
        index.append(dict(t=t,frame=row['frame'],ns=row['ns'],fish=str(fish),
                          sr=str(d/'input'/(stem+'.json')),sr_sha=sha(d/'input'/(stem+'.json')),geometry=str(d/'input'/(stem+'.npz'))))
        rgb=np.load(src/(stem+'_gt.npy'),mmap_mode='r')
        front=np.load(fish,mmap_mode='r')[0]
        # Contact strip for the locked ego and straight-ahead lead. No phase labels inferred here.
        lamp.append(np.hstack((rgb[510:550,580:700],rgb[290:330,610:670],front[300:340,290:350])))
    save(d/'inputs.json',dict(static=str(d/'input/static.json'),static_sha=manifest['static'],rig=rig['rig'],fish=rig['fish'],frames=index))
    sheet=np.vstack([np.hstack(lamp[t:t+5]) for t in range(0,100,5)])
    Image.fromarray(sheet).save(d/'lamps.png')
    save(d/'optical_hashes.json',optical)
    return dict(lamp_off_on_unknown=counts.tolist(),optical=sha(d/'optical_hashes.json'),sequence=src.name,frames=len(index),start=index[0]['frame'],end=index[-1]['frame'],
                manifest=sha(d/'manifest.json'),inputs=sha(d/'inputs.json'),review=sha(d/'review.json'),
                videos={k:decoded(d/(k+'.mp4')) for k in ('pair','target')})

if __name__=='__main__':
    for p in sys.argv[1:]:
        d=Path(p)
        save(d/'audit.json',audit(d))
        print(d,'OK')
