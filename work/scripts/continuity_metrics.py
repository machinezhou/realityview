"""Frozen scene metrics shared by both continuity audits."""
from pathlib import Path
import json, hashlib
import numpy as np

cuts = [13,27,41,55]
new = [20,41]
common = sorted(set(range(63))-set(cuts+new))

def read(p):
    return json.loads(Path(p).read_text())

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def mae(x):
    return float(np.abs(x).mean())

def avg(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None

def half(x):
    return x.reshape(64,128,2,192,2,3).mean((2,4))

def sequence(w):
    if w.shape[1]==14:
        return np.concatenate([*w[:4],w[4,-8:]])
    return np.concatenate([w[0,:21],w[1,:21],w[2]])

def score(w,gt,ids,q):
    x = sequence(w)
    p,g = half(x),half(gt)
    err = p-g
    d = np.abs(np.diff(x-gt,axis=0)).mean((1,2,3))
    boundary = new if w.shape[1]==22 else cuts
    out = dict(mae=mae(x-gt),ego=mae(err[ids==q['hero']]),
               other=mae(err[(ids!=0)&(ids!=q['hero'])]),temporal=avg(d),
               inside=avg(np.delete(d,boundary)),common=avg(d[common]),
               cut=avg(d[boundary]),removed=avg(d[[13,27,55]]),added=float(d[20]),
               retained=float(d[41]),worst=float(max(d)),motion=mae(np.diff(x,axis=0)),
               gt_motion=mae(np.diff(gt,axis=0)))
    dx = np.abs(np.diff(x,axis=0)).mean((1,2,3))
    dg = np.abs(np.diff(gt,axis=0)).mean((1,2,3))
    out.update(common_motion=avg(dx[common]),common_gt=avg(dg[common]),
               cut_motion=avg(dx[boundary]),cut_gt=avg(dg[boundary]),
               motion_gap=mae(dx[common]-dg[common]))
    tracks = {}
    events = set(map(tuple,q['events']))
    groups = {k:[] for k in ('edge','jitter','event','vacated','interior_vehicle','small','large')}
    for i,v in q['traffic']:
        mask = ids[i]==v
        e = mae(err[i][mask])
        groups['small' if mask.sum()<100 else 'large'].append(e)
        if (i,v) in events:
            groups['event'].append(e)
        if i in common and i-1 in common:
            groups['interior_vehicle'].append(e)
        color = err[i][mask].mean(0)
        if (i-1,v) in tracks:
            groups['jitter'].append(mae(color-tracks[i-1,v]))
        tracks[i,v] = color
        edge = mask[:,1:]!=mask[:,:-1]
        if edge.any():
            groups['edge'].append(abs(mae(np.diff(p[i],axis=1)[edge])-mae(np.diff(g[i],axis=1)[edge])))
        if i and (ids[i-1]==v).sum()>=24:
            zone = (ids[i-1]==v)&(ids[i]==0)
            if zone.sum()>=24 and mae(g[i-1][zone]-g[i][zone])>.12:
                groups['vacated'].append(mae(err[i][zone])-mae(p[i][zone]-g[i-1][zone]))
    out.update({k:avg(v) for k,v in groups.items()})
    return out
