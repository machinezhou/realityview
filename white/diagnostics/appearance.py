"""Post-replay audit of observed color through lens conversion and frozen rendering.

Only reuse points independently tracked in the raw cameras by real24_eval. Neither
future frames nor this selection are accessible to the model or to checkpoint selection.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from diagnostics.park24 import cameras
from diagnostics.real24_camera import local, read, save, sha
from diagnostics.real24_eval import ground_points, sample


def project(rig,xyz):
    _,x,y,z,yaw = rig
    a = np.deg2rad(yaw)
    dx,dy,dz = (xyz-[x,-y,z]).T
    forward = dx*np.cos(a)-dy*np.sin(a)
    u,v = -dx*np.sin(a)-dy*np.cos(a), -dz
    r = np.hypot(u,v)
    scale = 640/np.pi*np.arctan2(r,forward)/np.maximum(r,1e-12)
    return (319.5+np.stack([u,v],axis=1)*scale[:,None]).astype('f4'),forward>0


def neighbors(records):
    # Adjacent samples in the existing six-pixel lattice, same frame pair and camera.
    index = {tuple(k):i for i,k in enumerate(records)}
    assert len(index)==len(records)
    pairs = []
    for i,key in enumerate(records):
        for step in [[0,0,0,0,6],[0,0,0,6,0]]:
            j = index.get(tuple(np.asarray(key)+step))
            if j is not None:
                pairs.append((i,j))
    return np.asarray(pairs,dtype=int).reshape(-1,2)


def compare(keys,colors):
    # RGB channel levels, no matching or normalization of brightness/contrast.
    i,j = neighbors(keys).T
    held = colors['held']
    def contrast(rgb):
        return (rgb[i]-rgb[j]).mean(1)
    differences = contrast(held)
    strong = np.abs(differences)>=15
    if not strong.any():
        raise ValueError('Insufficient independent contrast pairs')
    def stats(rgb):
        delta = contrast(rgb)
        return dict(mae=float(np.abs(rgb-held).mean()),rgb=rgb.mean(0).tolist(),
                    bias=(rgb-held).mean(0).tolist(),
                    contrast=float(np.abs(delta[strong]).mean()),
                    aligned=float((np.sign(differences[strong])*delta[strong]).mean()),
                    reversed=int((differences[strong]*delta[strong]<0).sum()))
    return dict(points=len(held),neighbors=len(i),strong=int(strong.sum()),
                samples={name:stats(rgb) for name,rgb in colors.items()})


def analyze(base,root,obs,ref,runs,out):
    cv2.setNumThreads(2)
    cfg = read(root/'sealed.json')
    assert sha(base/'calibration.json')==cfg['calibration']
    cams,_,_ = cameras(base/'calibration.json')
    assert sha(obs/'observations.json')==cfg['observations']
    records = read(obs/'observations.json')['records']
    checks = read(ref/'check.json')
    assert sha(ref/'support.npy')==checks['support_sha']
    assert sha(root/'sealed.json')==checks['input_sha']
    support = np.load(ref/'support.npy')
    assert len(support)==checks['samples']
    predictions = {}
    models = {}
    for run in runs:
        config = read(run/'config.json')
        assert config['input_sha']==checks['input_sha']
        assert sha(run/'full.npy')==read(run/'result.json')['full_sha']
        predictions[run.name] = np.load(run/'full.npy',mmap_mode='r')
        models[run.name] = config['checkpoint']
    colors = {k:[] for k in ['current','fish','held',*predictions]}
    assert sha(root/'domain.npy')==cfg['files']['domain.npy']
    domain = np.load(root/'domain.npy')
    keys = []
    for i,j,k in np.unique(support[:,:3],axis=0):
        assert j-i==checks['lag'] and not any(cfg['reset'][i+1:j+1])
        group = support[(support[:,:3]==[i,j,k]).all(1)]
        row,col = group[:,3:].T
        for name in [f'{i:03}.npz',f'{i:03}_fish.npy']:
            assert sha(root/name)==cfg['files'][name]
        with np.load(root/f'{i:03}.npz') as data:
            xyz = ground_points(data['z'][row,col],row,col)
            assert (data['semantic'][row,col]==1).all() and np.max(np.abs(xyz[:,2]))<.02
        T = np.linalg.inv(np.array(records[j]['pose']))@np.array(records[i]['pose'])
        uv,front = project(cfg['rig'][k],xyz)
        s,t = np.floor(uv).astype(int).T
        ok = front&(s>=0)&(s<639)&(t>=0)&(t<639)
        a,b = s[ok],t[ok]
        ok[ok] = domain[k,b,a]&domain[k,b+1,a]&domain[k,b,a+1]&domain[k,b+1,a+1]
        if not ok.any():
            continue
        keys.extend(group[ok])
        for tag,time,points in [('current',i,xyz),('held',j,xyz@T[:3,:3].T+T[:3,3])]:
            cam = cams[k]
            loc,valid = cam.project(points[ok]-cam.center)
            assert valid.all()
            path = local(base/records[time]['files'][k])
            assert sha(path)==records[time]['hashes'][k]
            colors[tag].append(sample(cv2.imread(str(path)),loc)[:,::-1])
        fish = np.load(root/f'{i:03}_fish.npy',mmap_mode='r')
        colors['fish'].append(sample(fish[k],uv[ok]))
        for name,pred in predictions.items():
            colors[name].append(pred[i,row[ok],col[ok]].astype('f4'))
    values = {k:np.vstack(v).astype('f8') for k,v in colors.items()}
    assert (np.abs(values['current']-values['held']).mean(1)<12).all()
    result = compare(keys,values)
    np.savez(out/'samples.npz',keys=keys,**values)
    save(out/'appearance.json',dict(**result,models=models,source=sha(Path(__file__)),
         input_sha=checks['input_sha'],support=checks['support_sha'],samples_sha=sha(out/'samples.npz'),
         excluded=len(support)-len(keys),scope='Tracked near-ground candidates only. Other surfaces unknown.'))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ['base','root','obs','ref','out']:
        parser.add_argument(key)
    parser.add_argument('runs',nargs='+')
    args = parser.parse_args()
    analyze(local(args.base),local(args.root),local(args.obs),local(args.ref),
            [local(r) for r in args.runs],local(args.out))
