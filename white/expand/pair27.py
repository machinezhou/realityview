"""Verify all modalities, persist SR and supervision separately, discard no raw evidence."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np

from collect23 import models
from collect24 import digest, guard, read, write
from coverage23 import trace
from diagnostics.visibility26 import compare
from expand.inputs import ASSETS, ExpandedClip, verify
from expand.labels import masks
from geometry import snapshot
from pair import RouteRejected
from rebuild.codec import decode_rgb
from rebuild.replay import checked, require
from rebuild.scene import survey_reader, sources
from signals import sample


def prepare(src,dst,raw):
    rig=json.loads(checked(src/'rig.json',raw['rig']))
    job=json.loads(checked(src/'job.json',raw['job']))
    ref=verify(rig)
    fleet=rig['fleet']
    n=sum(a['category']!='pedestrian' for a in fleet)
    rows=raw['frames']
    assert len(rows)==100 and len(rig['sensors'])==23+n
    previous=None
    requests=[[True]*3 for _ in fleet]
    inputs,signals,times,poses=[],[],[],[]
    records=[]
    (dst/'input').mkdir()
    for t,row in enumerate(rows):
        frame=json.loads(checked(src/f'{t:03}.json',row['source']))
        ns=frame['ns']
        if t:
            assert frame['ids']==ids and frame['frame']==times[-1][0]+1 and abs(ns-times[-1][1]-100000000)<1000
        ids=frame['ids']
        assert len(ids)==len(fleet) and frame['sensor_ns']==[ns]*(23+n) and frame['exposure_ns']==[ns]*4
        times.append([frame['frame'],ns])
        poses.append(frame['poses'][0])
        sr,previous,_=snapshot(frame,rig,previous)
        for actor,meta in zip(sr['actors'],fleet,strict=True):
            actor['category']=meta['category']
        witness=decode_rgb((src/f'{t:03}_witness.png').read_bytes(),(n,60,280,3),row['raw']['witness'])
        # Ego reads only its own request and same-tick witness, plus the prior ego request.
        meter=sample(witness[0],frame['ego_request'],requests[0])
        sr.update(ego_lights=meter['state'],ego_valid=meter['valid'])
        path=dst/'input'/f'{t:03}.json'
        write(path,sr)
        inputs.append(dict(frame=sr['frame'],ns=ns,sr_sha=digest(path),fish=row['raw']['fish']))
        signals.append([float(v or 0) for v in meter['state']]+meter['valid'])
        ctrl=json.loads(checked(src/f'{t:03}_labels.json',row['controls']))
        assert ctrl['request'][0]==frame['ego_request']
        optical=[meter]
        for i,item in enumerate(fleet[1:],1):
            if item['model'] in models:
                optical.append(sample(witness[i],ctrl['request'][i],requests[i],item['model']))
            else:
                optical.append(dict(state=[None]*3,valid=[False]*3))
        requests=ctrl['request']
        records.append((frame,dict(actors=optical,request=requests,readback=ctrl['readback'])))
    write(dst/'inputs.json',dict(frames=inputs,rig=raw['rig'],template=ref.spec['audit']))
    spec=dict(src=str(src),dst=str(dst),map=job['town'],name=job['name'],split=job['split'],kind=job['kind'],
              group=job.get('group',job['name']),signals=signals,times=times,input_sha=digest(dst/'inputs.json'))
    if 'paired_with' in job:
        spec['paired_with']=job['paired_with']
    return ExpandedClip(spec),records,trace(poses)


def verify_geometry(t,sr,arrays):
    z,n,c,k,m,a=arrays
    valid=z>0
    require(c.max()<=22 and np.array_equal(c>0,valid) and np.array_equal(valid,(a[:,:,3]&1)>0),'geometry')
    require(np.isfinite(z).all() and np.isfinite(n).all() and np.isfinite(m).all(),'nonfinite')
    require(not np.any((k>len(sr['actors']))&(k<1024)),'instance overflow')
    require(not np.any((a[:,:,0]!=0)&(c!=2)),'lamp leakage')
    require(not np.any((m.view('u2').max(2)>0)&((a[:,:,3]&2)==0)),'motion validity')
    if not t:
        require(not np.any(a[:,:,3]&2),'first frame history')
    norm=np.sqrt(np.square(n[:,:,:3],dtype='f4').sum(2))
    require(not ((np.abs(norm-1)>.002)&valid).any(),'normals')
    ego=k==1
    if not (ego.any() and np.any(ego&(a[:,:,0]==5)) and np.any(ego&(a[:,:,0]==6))):
        raise RouteRejected((t,'ego or lamp anchors hidden'))
    for i,actor in enumerate(sr['actors'],1):
        tag={'pedestrian':17,'rider':20,'motorcycle_rider':20}.get(actor['category'],2)
        require(not ((k==i)&(c!=tag)).any(),(i,tag))


def score(clip,t,record,ref,arrays):
    sr,_=clip.snapshot(t)
    verify_geometry(t,sr,arrays)
    fish=clip.fish(t)
    require(all(p.max()>12 for p in fish),'dark or invalid fisheye')
    gt=decode_rgb((clip.src/f'{t:03}_gt.png').read_bytes(),(720,1280,3),ref['raw']['gt'])
    require(gt.max()>12,'dark or invalid supervision')
    frame,optical=record
    info,mask,sem=masks(clip.src,clip.root,t,frame,clip.rig,ref)
    info.update(optical=optical)
    k=arrays[3]
    counts=compare(k,mask,len(sr['actors']))
    rows=[]
    for i,(actor,item) in enumerate(zip(sr['actors'],counts,strict=True),1):
        x,y,_=actor['bottom']
        r=actor['rotation']
        yaw=np.degrees(np.arctan2(r[1][0],r[0][0]))
        rows.append([t,i,x,y,yaw,*item])
    cross=np.bincount((sem.astype('u2')*23+arrays[2]).ravel(),minlength=29*23).reshape(29,23)
    return info,rows,cross


def qualify(src,dst,reader,pool,sha):
    raw=json.loads(checked(src/'raw.json',sha))
    clip,records,path=prepare(src,dst,raw)
    pending=deque()
    labels,observations=[],[]
    cross=np.zeros((29,23),'i8')
    codes={}
    def consume():
        row,data,matrix=pending.popleft().result()
        for key,idx in row['codes'].items():
            if codes.setdefault(key,idx)!=idx:
                raise RouteRejected(('inconsistent identity',key,idx))
        labels.append(row)
        observations.extend(data)
        cross[:]+=matrix
    for t in range(100):
        pending.append(pool.submit(score,clip,t,records[t],raw['frames'][t],reader.read(clip,t)))
        if len(pending)>=9:
            consume()
    while pending:
        consume()
    data=np.array(observations)
    fleet=clip.rig['fleet']
    for i,actor in enumerate(fleet,1):
        seen=data[data[:,1]==i,5]
        if (seen>0).sum()<10 or i not in codes.values():
            raise RouteRejected(('unresolved actor',i,actor['model'],int(seen.max())))
    with (dst/'coverage.npz').open('xb') as f:
        np.savez(f,observations=data,cross=cross,path=path)
    write(dst/'supervision.json',labels)
    write(dst/'audit.json',dict(raw=sha,frames=len(labels),inputs=clip.spec['input_sha'],codes=codes,
          labels=digest(dst/'supervision.json'),coverage=digest(dst/'coverage.npz'),
          assets=digest(ASSETS/(clip.spec['map']+'.json')),sources=sources()))
    spec=dict(clip.spec,labels=digest(dst/'supervision.json'),audit=digest(dst/'audit.json'))
    write(dst/'clip.json',spec)
    return digest(dst/'clip.json')


def run(out,roots):
    guard(5*10**9)
    batches={str(d):digest(d/'batch.json') for d in roots}
    code={str(p):digest(p) for d in ['white','white/expand','white/rebuild'] for p in Path(d).glob('*.py')}
    write(out/'plan.json',dict(batches=batches,source=code,assets=str(ASSETS)))
    passed,rejected={},{}
    reader=survey_reader(ASSETS)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for root in roots:
            batch=read(root/'batch.json')
            for task in sorted(batch['jobs'],key=lambda p:-int(p['town'][-1])):
                name=task['name']
                src=root/name
                while not (src/'raw.json').is_file() and not (src/'rejected.json').exists():
                    if 'exit_code' in read(root/'execution.json'):
                        break
                    time.sleep(10)
                if not (src/'raw.json').is_file():
                    rejected[name]='not captured'
                    continue
                started=time.monotonic()
                dst=out/name
                dst.mkdir()
                try:
                    passed[name]=qualify(src,dst,reader,pool,digest(src/'raw.json'))
                    print('PASS',name,len(passed),round(time.monotonic()-started,2),flush=True)
                except RouteRejected as exc:
                    write(dst/'rejected.json',dict(reason=str(exc)))
                    rejected[name]=str(exc)
                    print('REJECTED',name,str(exc),flush=True)
    reader.close()
    write(out/'receipt.json',dict(passed=passed,rejected=rejected,plan=digest(out/'plan.json')))


if __name__=='__main__':
    run(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))
