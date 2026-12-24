"""Evaluation-only lamp support. No inference module imports this file."""
import sys, json, collections
from pathlib import Path
import numpy as np
from pair import load, save, sha, project
from geometry import W,H,F

VIEWS=('target','front','rear','left','right')
SIZES=(1280,960,832,512)
# Vehicle-local optical apertures in metres, Model3 rig. Geometric proxies,
# not pixel-level annotations. Rear pairs, forward indicators, side repeaters.
def apertures():
    rows=[]
    for side,direction in [(-1,'L'),(1,'R')]:
        for channel,part,center,width,height,forward in [
            ('B','brake'+direction,[-2.22,.515*side,.925],.18,.068,-1),
            (direction,'rear'+direction,[-2.145,.665*side,.925],.092,.056,-1),
            (direction,'nose'+direction,[2.10,.697*side,.661],.105,.05,1),
            (direction,'flank'+direction,[1.23,.94*side,.74],.06,.02,0)]:
            normal=np.array([forward,0,0]) if forward else np.array([0,side,0])
            tangent=np.array([0,1,0]) if forward else np.array([1,0,0])
            grid=np.array([np.array(center)+tangent*x+[0,0,z] for x in np.linspace(-width/2,width/2,7)
                           for z in np.linspace(-height/2,height/2,5)])
            rows.append((channel,part,normal,grid))
    return rows

def one_view(points,view,rig,arrays,idx):
    if view=='target':
        mat=np.linalg.inv(rig['sensors'][view][0])
        x,y,z=(points@mat[:3,:3].T+mat[:3,3]).T
        uv=np.column_stack((W/2+F*y/x,H/2-F*z/x))
        active=(x>0)&(uv[:,0]>=0)&(uv[:,0]<W)&(uv[:,1]>=0)&(uv[:,1]<H)
        keys=np.zeros(len(x),int)
        faces=['target']
    else:
        i=VIEWS.index(view)-1
        ego=(points-rig['base'])*[1,-1,1]
        uvf=project(ego,rig)[i]
        uv=uvf[:,:2]
        active=uvf[:,2]>0
        faces=[view+suffix for suffix in ('forward','left','right','sky','ground')]
        rays=np.array([np.array(rig['sensors'][key][0])[:3,0] for key in faces])
        origin=np.array(rig["sensors"][faces[0]][0])[:3,3]
        keys=np.argmax((points-origin)@rays.T,axis=1)
    visible=np.zeros(len(points),bool)
    blocked=visible.copy()
    for j in np.unique(keys[active]):
        key=faces[j]
        assert key in arrays,key
        m,attrs=rig['sensors'][key]
        ii=np.flatnonzero((keys==j)&active)
        coords=(points[ii]-np.array(m)[:3,3])@np.array(m)[:3,:3]
        x,y,z=coords.T
        w,h=[int(attrs['image_size_'+axis]) for axis in 'xy']
        f=w*.5/np.tan(np.radians(float(attrs['fov'])/2))
        u,v=(w*.5+f*y/x).astype(int),(h*.5-f*z/x).astype(int)
        assert np.all((u>=0)&(v>=0)&(u<w)&(v<h))
        own=arrays[key][v,u]==idx
        depth=arrays[key+'_mm'][v,u]*.001
        # Glass can return a farther depth. Only a nearer surface rejects an
        # otherwise matching instance. Missing or mixed evidence is uncertain.
        visible[ii]=own&(depth>=x-.14)
        blocked[ii]=(~own&(depth>0)&(depth<x-.14))|(own&(depth<x-.14))
    return uv,active,visible,blocked

def evaluate(frame,rig,a,views=VIEWS):
    poses=a['poses']
    np.testing.assert_allclose(frame['poses'],poses,atol=.0001,rtol=0)
    relative=np.linalg.inv(poses[0])@poses
    from rear_meter import rear
    result=[]
    for idx,transform in enumerate(relative,1):
        fleet=rig.get('fleet')
        actor=fleet[idx-1] if fleet else None
        lamps=rear(actor) if actor and actor['model']!='tesla.model3' else apertures()
        by_view={}
        points=np.vstack([p for _,_,_,p in lamps])@transform[:3,:3].T+transform[:3,3]
        for view in views:
            eye=np.array(rig['sensors']['target' if view=='target' else view+'forward'][0])[:3,3]
            camera=(eye-transform[:3,3])@transform[:3,:3]
            uv,active,visible,blocked=one_view(points,view,rig,a,idx)
            by_view[view]={}
            for j,(channel,part,normal,p) in enumerate(lamps):
                if np.dot(normal,camera-p.mean(0))<=0:continue
                sl=slice(35*j,35*j+35)
                if not active[sl].any():continue
                n=int(visible[sl].sum())
                hit=int(blocked[sl].sum())
                q=uv[sl][active[sl]]
                bounds=np.r_[q.min(0),q.max(0)]
                if n>=18: status='visible'
                elif n>0:status='partial'
                elif hit>=18:status='blocked'
                else:status='uncertain'
                by_view[view][part]=dict(channel=channel,status=status,hits=n,blocked=hit,
                                         box=bounds.round(3).tolist())
        result.append(by_view)
    return result

def summary(parts,channel):
    valid=[v for v in parts.values() if v['channel']==channel]
    for state in ('visible','partial','uncertain','blocked'):
        if any(x['status']==state for x in valid):return state
    return 'out_or_back'

def run(root,dst):
    dst.mkdir()
    plan=load(root/'plan.json')
    counts=collections.defaultdict(collections.Counter)
    for group,events in plan['groups'].items():
        meta=[]
        for event in events:
            d=Path('runs/fence_pair02' if event=='fence' else 'runs/pair06'+('_'+event if event!='straight' else ''))
            src=Path(load(d/'manifest.json')['source'])
            rig=load(src.parent/'rig.json')
            if meta:
                assert rig['rig']==meta[0][2]['rig']
                for k in plan['keys']:assert rig['sensors'][k][0]==meta[0][2]['sensors'][k][0]
            meta.append((event,src,rig))
        records={e:[] for e in events}
        for t in range(100):
            replay=root/group/f'{t:03}.npz'
            with np.load(replay) as f:
                a={k:f[k] for k in f.files}
            for j,(event,src,rig) in enumerate(meta):
                frame=load(src/f'{t:03}.json')
                np.testing.assert_allclose(frame['poses'],a['poses'],atol=.0001,rtol=0)
                if j==0:geometry=evaluate(frame,rig,a)
                labels=load(src/f'{t:03}_optical2.json')
                assert labels['frame']==frame['frame']
                for i,views in enumerate(geometry):
                    for k,ch in enumerate('BLR'):
                        state=labels['actors'][i]['state'][k]
                        statuses={v:summary(views[v],ch) for v in VIEWS}
                        for v,s in statuses.items():counts[event+':'+v][s]+=1
                        sizes={}
                        for w in SIZES:
                            sizes[w]=[np.round((np.array(p['box'][2:])-p['box'][:2])*w/W,2).tolist()
                                for p in views['target'].values() if p['channel']==ch and p['hits']>0]
                        records[event].append(dict(t=t,frame=frame['frame'],track=frame['ids'][i],actor=i,
                            channel=ch,state=state,views=statuses,pixels=sizes,regions={
                            v:{name:p for name,p in parts.items() if p['channel']==ch} for v,parts in views.items()}))
        for event,rows in records.items():save(dst/(event+'.json'),rows)
    save(dst/'counts.json',counts)

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
