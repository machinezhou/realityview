"""Score a finished replay only. Source tags and the 8 m reference are never mounted during inference."""
import json
import sys
from collections import Counter
from pathlib import Path

import common
from common import BASE,cv,np,N,Video,frame,file_at,verify,meta,digest,save
from paired_common import verify_video,decode_id,decode_z,CV_TO_UE
from paired_lenses import make_grid
from PIL import Image,ImageDraw,ImageFont
from roadview import restore
from environment import previous,grid_for
from recover_samples import load_rig
from recover_replay import REPLAY,OLD,PRIOR,ADD,RESULT

FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
common.CAM = BASE/'camera'
RAW = BASE.parent/sys.argv[1]/'raw'
OUTPUT = BASE/'review'
STEPS = (*OLD,PRIOR,ADD,RESULT)


def heading(tag):
    im = Image.new('RGB',(1664,52),'#101d2b')
    pen = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT,22,index=2)
    for x,s,c in [(16,'四鱼眼重建   /   8 米','#6feac6'),(316,tag,'#d7dfe9'),
                  (852,'CARLA 同机位原片   /   仅供对照','#ffd388')]:
        pen.text((x,26),s,anchor='lm',font=font,fill=c)
    return cv.cvtColor(np.asarray(im),cv.COLOR_RGB2BGR)


def render(t,rig,vec,view,labels):
    valid,base,idx,src,w,z = previous(t,8)
    rgb = frame(t)
    im = rgb.reshape(-1,3)[base]
    im[base<0] = 0
    im.reshape(-1,3)[idx] = restore(rgb,src,w)
    depth = np.zeros_like(valid,'f')
    ids = np.zeros_like(valid,'uint16')
    age = np.zeros_like(valid,'B')
    added = np.zeros_like(valid,bool)
    sel = base>=0
    key = base[sel]
    r = np.load(BASE/f'distance/{t:03d}.npy',mmap_mode='r')
    pos = rig['mounts'][key//768**2,:3,3]+vec.reshape(-1,3)[key]*r.ravel()[key,None]
    depth[sel] = (pos-view[:3,3])@view[:3,2]
    ids[sel] = labels[t,key]
    depth.flat[idx] = z
    ids.flat[idx] = labels[t,src[np.arange(len(w)),w.argmax(1)]]
    for folder in STEPS:
        with np.load(file_at(folder,t)) as a:
            f,key,dt,s,kind = [a[k] for k in ('flat','owner','age','z','kind')]
        assert not valid.flat[f].any() and np.all(dt<=min(50,t))
        for lag in np.unique(dt):
            take = dt==lag
            im.reshape(-1,3)[f[take]] = frame(t-int(lag)).reshape(-1,3)[key[take]]
        if folder==RESULT:
            added.flat[f] = True
        else:
            s[kind==6] = 1000.
        valid.flat[f] = True
        ids.flat[f] = labels[t-dt.astype('i'),key]
        depth.flat[f] = s
        age.flat[f] = dt
    assert not im[~valid].any()
    return im,valid,depth,ids,age,added


def temporal(last,now,poses,t,grid,view,k):
    old,z,obj,cat = last
    new,d,sid,tag = now
    sel = np.flatnonzero((z<120)&~np.isin(cat,[14,15]))
    xyz = grid[sel]*z.ravel()[sel,None]+view[:3,3]
    tr = np.linalg.inv(poses[t])@poses[t-1]
    proj = (xyz@tr[:3,:3].T+tr[:3,3]-view[:3,3])@k
    u,v = np.rint(proj[:,:2]/np.maximum(.25,proj[:,2:])).astype('i').T
    ok = (u>=0)&(u<832)&(v>=0)&(v<480)&(proj[:,2]>.25)
    x,y = sel[ok],v[ok]*832+u[ok]
    match = ((obj.flat[x]==sid.flat[y])&(cat.flat[x]==tag.flat[y])&
             (abs(proj[ok,2]-d.flat[y])<.04+.004*d.flat[y]))
    return dict(static_pairs=int(match.sum()),switches=int(((old.flat[x]^new.flat[y])&match).sum()))


def evaluate():
    audit = meta(REPLAY/'audit.json')
    assert audit['after']==verify_video(REPLAY/'after.mp4')
    for p in STEPS:
        assert audit['sources'][p.name]==digest(p/'frozen.json')
        verify(p)
    for p,h in meta(RAW/'before.json').items():
        assert digest(Path(p))==h
    streams = meta(common.CAM/'streams.json')
    start = streams['start']
    rig,poses,view,k,vec,_ = load_rig()
    grid = grid_for(rig).reshape(-1,3)
    yaw = np.rad2deg(np.unwrap(np.arctan2(poses[:,1,0],poses[:,0,0])))
    if start:
        np.testing.assert_allclose(abs(yaw[-1]-yaw[0]),90,atol=.01)
    else:
        np.testing.assert_allclose(poses[:,:3,:3]-np.eye(3),0,atol=1.e-6)
    case = meta(RAW/'case.json')
    all_traces = {}
    for name in ('rgb','depth','instance_segmentation'):
        trace = [json.loads(s) for s in (RAW/name/'trace.jsonl').read_text().splitlines()][start:start+N]
        np.testing.assert_allclose(np.diff([a['seconds'] for a in trace]),.1,atol=1.e-6)
        all_traces[name] = trace
        for t,a in enumerate(trace):
            assert a['t']==t+start and digest(file_at(RAW/name,t+start))==a['sha256']
            ref = all_traces['rgb'][t]
            np.testing.assert_allclose(a['actors'],ref['actors'],atol=.0001,rtol=0)
            np.testing.assert_allclose(a['cameras']['mid'],ref['cameras']['mid'],atol=.0001,rtol=0)
    # CARLA segmentation codes need not equal the RPC actor IDs. Use only
    # evaluation-time projected bounding box centres to associate the two.
    import re
    votes = [Counter() for a in case['actors']]
    centers = []
    for actor in case['actors']:
        xyz = re.search(r'Location\(x=(.*?), y=(.*?), z=(.*?)\)',actor['bbox']).groups()
        centers.append([*map(float,xyz),1.])
    for t,rec in enumerate(all_traces['instance_segmentation']):
        centers_world = (np.asarray(rec['actors'])@np.asarray(centers)[...,None])[...,0]
        local = centers_world@np.linalg.inv(np.asarray(rec['cameras']['mid'])@CV_TO_UE).T
        uv = local[:,:3]@rig['mid_k'].T
        with np.load(file_at(RAW/'instance_segmentation',start+t)) as seg:
            ids,tags = decode_id(seg['mid'])
        for ctr,(x,y,z) in zip(votes,uv):
            if z<=0:
                continue
            u,v = round(x/z),round(y/z)
            if 0<=u<832 and 0<=v<480 and tags[v,u] in (14,15):
                ctr[int(ids[v,u])] += 1
    actors = [ctr.most_common(1)[0][0] if ctr else None for ctr in votes]
    known = [x for x in actors if x is not None]
    assert len(known)==len(set(known)) and actors[0] and actors[1]
    print('Association votes',votes,flush=True)
    traffic_ids = [x for x in actors[1:] if x is not None]
    OUTPUT.mkdir()
    cover = heading('右转   ·   加入航向换算' if start else '直行   ·   原版算法')
    movies = dict(compare=Video(OUTPUT/'compare.mp4',1664,532),inputs=Video(OUTPUT/'inputs.mp4',1536,1536),
                  checked=Video(OUTPUT/'checked.mp4',832,480))
    labels = np.zeros((N,4,768,768),'uint16')
    maps = make_grid(meta(common.CAM/'rgb/sensors.json'))
    stats,total = [],Counter()
    last = None
    for t in range(N):
        with np.load(file_at(RAW/'rgb',t+start)) as a,np.load(file_at(RAW/'depth',t+start)) as b, \
             np.load(file_at(RAW/'instance_segmentation',t+start)) as c:
            ref,z = a['mid'],decode_z(b['mid'])
            obj,cat = decode_id(c['mid'])
            for j,groups in enumerate(maps):
                for key,y,x,uv,_ in groups:
                    label,_ = decode_id(c[key])
                    labels[t,j,y,x] = label[uv[:,1],uv[:,0]]
        im,valid,depth,ids,age,added = render(t,rig,vec,view,labels.reshape(N,-1))
        rgb = frame(t)
        movies['inputs'].write(np.vstack([np.hstack(rgb[:2]),np.hstack(rgb[2:])]))
        movies['checked'].write(im)
        strip = cover.copy()
        cv.putText(strip,f'{t/10:04.1f} s',(1516,35),cv.FONT_HERSHEY_DUPLEX,.75,(232,239,235),1,cv.LINE_AA)
        movies['compare'].write(np.vstack([strip,np.hstack([im,ref])]))
        other = np.isin(obj,traffic_ids)&np.isin(cat,[14,15])
        ego = (obj==actors[0])&(cat==14)
        assert ego.any()
        ok = abs(depth-z)<.025+.002*z
        through = depth>z+.15+.01*z
        historical = (age>0)&valid
        road = (cat==1)|(cat==24)
        scene = ~ego&(z<120)&(z>.25)
        now = valid,z,obj,cat
        masks = dict(full=valid|~valid,unknown=~valid,ego=ego,unknown_ego=~valid&ego,
                     scene=scene,scene_valid=scene&valid,scene_strict=scene&valid&ok,
                     historical=historical,added=added,added_strict=added&ok,added_past=added&historical,
                     added_vehicle=other&added,added_vehicle_through=other&added&through,
                     traffic=other,traffic_unknown=other&~valid,traffic_strict=other&valid&ok,
                     traffic_through=other&valid&through,traffic_same=other&valid&(ids==obj),
                     traffic_through_foreign=other&valid&through&(ids!=obj),
                     traffic_history=other&historical,old_vehicle=np.isin(ids,traffic_ids)&historical,
                     old_vehicle_wrong=np.isin(ids,traffic_ids)&historical&(obj!=ids))
        for key,sel in [('road',road),('vegetation',cat==9),('building',cat==3),('pavement',cat==2),
                        ('lead',obj==actors[1]),('truck',obj==actors[2]),('oncoming',obj==actors[3])]:
            masks.update({key:sel,key+'_unknown':sel&~valid,key+'_through':sel&valid&through,
                          key+'_same':sel&valid&(ids==obj),key+'_strict':sel&valid&ok})
        row = {name:int(m.sum()) for name,m in masks.items()}
        if last is not None:
            row.update(temporal(last,now,poses,t,grid,view,k))
        total.update(row)
        stats.append(dict(t=t,yaw=float(yaw[t]),**row))
        last = now
    hashes = {k:v.finish() for k,v in movies.items()}
    assert hashes['checked']==audit['after'] and total['added']==audit['added']
    save(OUTPUT/'audit.json',dict(code=digest(Path(__file__)),hashes=hashes,
         frozen=digest(RAW/'before.json'),capture=digest(RAW/'case.json'),inputs=digest(common.CAM/'streams.json'),
         replay=digest(REPLAY/'audit.json'),start=start,actors=actors,association=votes,total=total,frames=stats))
    print('Verified playback and evaluation',dict(total),hashes)


if __name__=='__main__':
    evaluate()
