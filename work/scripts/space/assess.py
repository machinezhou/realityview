"""Evaluate only frozen outputs, independently of all inference namespaces."""
from functools import lru_cache
from collections import Counter,defaultdict

from common import (np,cv,sys,BASE,ROOT,N,SIZE,Video,camera,verify,frame,file_at,digest,meta,save)
from paired_assess import masks, TRUCK, SEDAN
from paired_environment import read_gt, correspond, edges, luminance, GROUPS
from paired_common import FC
from memory import crosscheck

SRC = ROOT/'runs/paired_study'
PALETTE = np.array([[198,223,55],[232,152,83],[68,153,255],[208,105,226]],'uint8')


@lru_cache(maxsize=52)
def source(t):
    with np.load(file_at(SRC/'source_truth',t)) as f:
        return f['instance'].ravel(),f['category'].ravel()


def total(mask):
    return int(np.count_nonzero(mask))


def summarize(s):
    return {k:round(100*s[k]/max(s['n'],1),3) for k in ('match','missing','through','front')}


def add_stats(result,reg,matched,ok,through,front,delta,change,shared,truth_edge,hit,add):
    valid = reg&matched
    overlay = reg&add
    result.update(n=total(reg),match=total(valid),missing=total(reg&~ok),through=total(reg&through),
                  front=total(reg&front),new=total(overlay),correct=total(overlay&matched),
                  new_through=total(overlay&through),new_front=total(overlay&front),
                  abs_err=float(abs(delta[valid]).sum()),shared=total(reg&shared),
                  temporal=float(change[reg&shared].sum()),edge_gt=total(reg&truth_edge),
                  edge_hit=total(reg&truth_edge&hit&matched))


def audit(arm,path,win):
    folder = BASE/path/(arm+str(win))
    manifest = verify(folder)
    raw = BASE/('depth' if arm in ('visual','ground') else 'study')/arm
    verify(raw)
    assert digest(raw/'frozen.json')==manifest['projection']
    out = BASE/'review'/(path+'_'+arm+str(win))
    out.mkdir(parents=True)
    rig = camera()
    k = rig['mid_k']
    gt_pose = np.load(BASE/'study/trajectory.npy')
    assert digest(BASE/'study/trajectory.npy')==meta(BASE/'initial.json')['trajectory']
    cams = gt_pose @ rig['mid']
    y,x = np.mgrid[:480,:832].astype('f')
    grid = np.stack([x,y,np.ones_like(x)],-1) @ np.linalg.inv(k).T
    labels = meta(SRC/'labels.json')['frame_hashes']
    rows,streams = [],{}
    prev = {}
    stats = defaultdict(Counter)
    for t in range(N):
        assert digest(file_at(SRC/'source_truth',t))==labels[t][0]
        gt = read_gt(t,labels)
        regions = masks(gt)
        zone = regions['scene']
        regions.update({name:zone&(gt['class']==j) for j,name in GROUPS.items()})
        if t in TRUCK:
            regions['truck_near'] = regions['truck']
        if t in SEDAN:
            regions['sedan_near'] = regions['sedan']
        if t:
            xy,common = correspond(gt,prev_gt,np.linalg.inv(cams[t-1])@cams[t],grid,k)
        gray = luminance(gt['bgr'])
        truth_edge = edges(gray)[0]
        with np.load(file_at(raw,t)) as a:
            z,oid,flags = a['z'],a['owner'],a['flags']
            if arm=='native':
                pid,pz = a['point_id'],a['point_z']
        with np.load(file_at(folder,t)) as a:
            v,flat,age = a['votes'],a['flat'],a['age']
            assert np.all((age>0)&(age<=min(t,win))) and np.all(oid.flat[flat]<0)
            combined,depth = oid.copy(),z.copy()
            combined.flat[flat],depth.flat[flat] = a['owner'],a['z']
            old_color = a['bgr']
        good = (oid>=0)&((v&1)>0)&((v&4)==0)
        add = np.zeros_like(zone)
        add.flat[flat] = True
        hist = np.zeros_like(z,dtype='uint8')
        hist.flat[flat] = age
        old_id = np.zeros_like(z,dtype=np.uint16)
        old_class = np.zeros_like(z,dtype=np.uint8)
        for dt in np.unique(age):
            ix = age==dt
            pixels = flat[ix]
            ids = combined.flat[pixels]
            past = t-int(dt)
            np.testing.assert_array_equal(old_color[ix],frame(past).reshape(-1,3)[ids])
            old_id.flat[pixels] = source(past)[0][ids]
            old_class.flat[pixels] = source(past)[1][ids]
        views = dict(current=(oid,z,good),history=(combined,depth,good|add))
        if win==5 and path=='study':
            views['raw'] = oid,z,oid>=0
            if arm=='native':
                views['points'] = pid,pz,pid>=0
                rr = np.load(BASE/f'distance/{t:03d}.npy')
                vote = crosscheck(gt['z'],np.zeros_like(oid),grid@rig['mid'][:3,:3].T,rig['mid'],
                                   rig['mounts'],rr,FC,z)
                visible = ((vote&3)>0)&zone
                regions['inverse_support'] = visible
                regions['inverse_truck'] = visible&regions['truck']
        images = {}
        row = dict(t=t, added=total(add),age_hist=np.bincount(age,minlength=win+1).tolist(),
                   disagreement=total((v&4)>0),unsupported=total((oid>=0)&((v&1)==0)),
                   multiview=total(good&((v&2)>0)))
        for name,(indices,d,ok) in views.items():
            sid = source(t)[0][indices]
            img = frame(t).reshape(-1,3)[indices]
            if name=='history':
                sid[add] = old_id[add]
                img[add] = old_color
            img[~ok] = 0
            images[name] = img
            dz = d-gt['z']
            tol = np.maximum(.2,.02*gt['z'])
            same = sid==gt['id']
            match = ok&same&(abs(dz)<=tol)
            behind = ok&~same&(dz>tol)
            front = ok&(dz< -tol)
            row[name] = dict(match=total(zone&match),support=total(zone&ok),
                             truck_match=total(match&regions['truck']),sedan_match=total(match&regions['sedan']),
                             through=total(behind&(regions['truck']|regions['sedan'])))
            if name=='history':
                row['stale_car'] = total(add&np.isin(old_class,[14,15])&~np.isin(gt['class'],[14,15]))
                row['new_good'] = total(zone&add&match)
                row['new_vehicle_error'] = total(add&behind&(regions['truck']|regions['sedan']))
                images['evaluation'] = np.zeros_like(img)
                ev = images['evaluation']
                ev[zone&~ok] = (51,38,32)
                ev[zone&ok] = (219,86,204)
                ev[zone&match] = (124,177,46)
                ev[zone&behind] = (63,62,255)
                ev[zone&front] = (28,172,245)
                ev[zone&match&add] = (240,212,80)
            delta = luminance(img).astype('f')-gray
            hit = edges(luminance(img))[1]
            # A bright gap boundary must not masquerade as a recovered edge.
            hit &= cv.erode(ok.astype('uint8'),np.ones((3,3),'uint8'))>0
            change = np.zeros_like(delta)
            shared = np.zeros_like(zone)
            if t:
                a,b = prev[name]
                shared = common&ok&(cv.remap(b,xy,None,cv.INTER_NEAREST)>0)
                change = abs(delta-cv.remap(a,xy,None,cv.INTER_NEAREST))
            prev[name] = delta,ok.astype('uint8')
            for reg,mask in regions.items():
                if reg=='ego':
                    continue
                add_stats(stats[name+'/'+reg],mask,match,ok,behind,front,delta,change,
                          shared,truth_edge,hit,add if name=='history' else np.zeros_like(zone))
        prev_gt = gt
        rows.append(row)
        if arm=='native':
            images['gt'] = gt['bgr']
        images['source'] = PALETTE[combined//SIZE**2]
        images['source'][~(good|add)] = 0
        images['source'][add] = (20,240,250)
        images['status'] = np.zeros_like(img)
        status = images['status']
        status[good] = (73,105,90)
        status[good&((v&2)>0)] = (148,205,59)
        status[good&(flags>0)] = (222,124,58)
        status[(oid>=0)&~good] = (62,78,255)
        status[add] = (0,240,250)
        images['z'] = cv.applyColorMap(np.clip(255-5*depth,0,255).astype('uint8'),cv.COLORMAP_TURBO)
        images['z'][~(good|add)] = 0
        for name,im in images.items():
            if win!=5 and name not in ('history','evaluation','status'):
                continue
            if name not in streams:
                streams[name] = Video(out/(name+'.mp4'),832,480)
            streams[name].write(im)
    films = {name:stream.finish() for name,stream in streams.items()}
    save(out/'audit.json',dict(rows=rows,stats=stats,films=films,frozen=digest(folder/'frozen.json'),
                                evaluator=digest(__import__('pathlib').Path(__file__))))
    for key in ('points','raw','current','history'):
        if key+'/scene' in stats:
            print(key,summarize(stats[key+'/scene']),summarize(stats[key+'/truck_near']))
    print('history',dict(stats['history/scene']))


if __name__=='__main__':
    audit(sys.argv[1],sys.argv[2],int(sys.argv[3]))
