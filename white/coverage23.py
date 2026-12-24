"""Audit trajectories and commanded vs optically resolved traffic events."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
from PIL import Image,ImageDraw
from multi_report import read
root=Path('runs/s23')

def trace(poses):
    p=np.array(poses)[:,:2,3]
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    assert s[-1]>1
    return np.stack([np.interp(np.arange(0,s[-1],1.),s,x) for x in p.T],axis=1)

def overlap(x,y):
    if len(x)>len(y):x,y=y,x
    dist=np.linalg.norm(x[:,None]-y[None],axis=2)
    a=np.gradient(x,axis=0)
    b=np.gradient(y,axis=0)
    return float(((dist<3)&((a@b.T)>.5)).any(axis=1).mean())

def main():
    records={}
    sheets=Image.new('RGB',(10*192,11*120))
    draw=ImageDraw.Draw(sheets)
    routes={}
    dup=[]
    for j,audit in enumerate(sorted((root/'pairs').glob('*/audit.json'))):
        dst=audit.parent
        name=dst.name
        src=Path(read(dst/'manifest.json')['source'])
        meta=read(src.parent/'rig.json')
        town=meta['map']
        plan=read(src.parent/'plan.json')['settings']
        setting=next(r for r in plan if r[0]==src.name)
        route=str(src.parent)+'/'+setting[1]
        poses=[]
        req=[];state=[]
        masks=read(dst/'supervision.json')
        for i in range(100):
            poses.append(read(src/f'{i:03}.json')['poses'][0])
            cmd=read(src/f'{i:03}_labels.json')['request']
            if len(cmd)<2:continue
            req.append(cmd[1])
            v=read(src/f'{i:03}_optical2.json')['actors'][1]['state']
            if all(cmd[1][1:]) and v[1]!=v[2]:v[1:]=[None,None]
            state.append(v)
        counts=[0]*3
        for k in range(3):
            active=False
            for i,cmd in enumerate(req):
                if not cmd[k]:active=False
                if cmd[k] and not active and state[i][k] is True:
                    active=True
                    counts[k]+=1
        angle=np.unwrap(np.arctan2(np.array(poses)[:,1,0],np.array(poses)[:,0,0]))
        pts=trace(poses)
        if route not in routes:
            for t,n,r in routes.values():
                if town==t and overlap(pts,r)>=.3:dup.append([name,n,overlap(pts,r)])
            routes[route]=(town,name,pts)
        model=meta.get('fleet',[{},dict(model='tesla.model3')])[1]['model'] if req else None
        records[name]=dict(town=town,model=model,route=route,setting=setting,turn=float(np.degrees(np.ptp(angle))),
                           resolved_requests=counts,min_ego=min(a['pixels'][0] for a in masks),
                           min_lead=min(a['pixels'][1] for a in masks),frames_with_lead=sum(a['pixels'][1]>0 for a in masks))
        x,y=j%10*192,j//10*120
        sheets.paste(Image.fromarray(np.load(src/'049_gt.npy')).resize((192,108)),(x,y))
        draw.text((x,y+107),town[-1]+' '+name,fill='white')
    for val in [False,True]:
        rows=[r for r in records.values() if (r['town']=='Town05')==val]
        print('validation' if val else 'train',len(rows),len(set(r['route'] for r in rows)),
              Counter(r['model'] for r in rows),np.sum([r['resolved_requests'] for r in rows],axis=0))
    print('overlaps',dup)
    print('lead absent',[(n,r['frames_with_lead']) for n,r in records.items() if r['model'] and r['frames_with_lead']<80])
    (root/'coverage.json').write_text(json.dumps(dict(records=records,overlap=dup),indent=1))
    sheets.save(root/'overview.jpg',quality=92)
if __name__=='__main__':main()
