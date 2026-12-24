"""Offline clip coverage and appearance comparisons. No model code."""
from pathlib import Path
import json,sys
import numpy as np
from PIL import Image,ImageDraw


def read(path):return json.loads(path.read_text())


def coverage(root):
    report={}
    for audit in sorted(root.glob('*/audit.json')):
        folder=audit.parent
        src=Path(read(folder/'manifest.json')['source'])
        plan=read(src.parent/'plan.json')
        s=next(a for a in plan['settings'] if a[0]==src.name)
        route=read(src.parent/'tracks.json')[s[1]][:100]
        road=sorted(set((int(a[0]),int(a[1])) for a in route))
        states=[]
        poses=[]
        for i in range(100):
            states.append([a['state'] for a in read(src/f'{i:03}_optical2.json')['actors']])
            poses.append(read(src/f'{i:03}.json')['poses'][0])
        angles=np.unwrap(np.arctan2(np.array(poses)[:,1,0],np.array(poses)[:,0,0]))
        a=np.array(states,dtype=float)
        box=np.array([q['pixels'] for q in read(folder/'supervision.json')])
        report[src.name]=dict(road=road,settings=s,turn=float(np.degrees(np.ptp(angles))),
             ego_min=int(box[:,0].min()),lead_min=int(box[:,1].min()),actors=a.shape[1],
             on=np.nansum(a[:,1:],axis=(0,1)).tolist(),unknown=np.isnan(a[:,1:]).sum((0,1)).tolist(),
             lights=read(audit)['lamp_off_on_unknown'])
    return report


def compare(root,folder):
    out={}
    for plain,lit,key in [('avenue','avenue_left','L'),('cross','cross_right','R')]:
        src=[Path(read(root/event/'manifest.json')['source']) for event in (plain,lit)]
        rows=read(root/lit/'supervision.json')
        signals=[]
        for j in range(25):
            movies=[np.load(folder/f'{event}_{j:02}.npy') for event in (plain,lit)]
            for i in range(4):
                t=4*j+i
                state=read(src[1]/f'{t:03}_optical2.json')['actors'][1]['state']['BLR'.index(key)]
                box=rows[t]['labels'][3+'BLR'.index(key)]['regions']['target'].get('rear'+key)
                if state is None or box is None or box['status']!='visible':continue
                x,y,u,v=box['box']
                roi=np.s_[int(y)-2:int(np.ceil(v))+2,int(x)-2:int(np.ceil(u))+2]
                def change(a,b):return int(np.abs(a[roi].astype('i2')-b[roi]).max())
                gt=change(*[np.load(p/f'{t:03}_gt.npy') for p in src])
                signals.append([t,int(state),gt,change(movies[0][i],movies[1][i])])
        out[lit]=signals
    return out


if __name__=='__main__':
    root=Path(sys.argv[1])
    report=coverage(root)
    print(json.dumps(report,indent=1))
    if len(sys.argv)>2:
        dst=Path(sys.argv[2])
        for tag in ('best','final'):
            (dst/(tag+'_lamp.json')).write_text(json.dumps(compare(root,dst/tag)))
