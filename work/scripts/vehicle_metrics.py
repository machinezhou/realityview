"""Shared within-window instance and ego metrics."""
import numpy as np
from continuity_metrics import avg,cuts,half,mae,score,sequence

def moving(q,ids):
    # One pixel at label resolution equals two RGB pixels. Only same-ID,
    # within-window transitions with both masks in the accepted traffic list.
    tracks = {}
    for i,v in q['traffic']:
        mask = ids[i]==v
        tracks[i,v] = np.argwhere(mask).mean(0)
    return [(i,v) for (i,v),center in tracks.items() if (i-1,v) in tracks
            and i-1 not in cuts and np.linalg.norm(center-tracks[i-1,v])>=1.]

def metrics(w,gt,ids,q,pairs,five=True):
    r = score(w,gt,ids,q)
    x = sequence(w)
    err = x-gt
    for t in cuts:
        r[f'cut{t}'] = mae(err[t+1]-err[t])
    p,g = half(x),half(gt)
    if five:
        residual = p-g
        colors = np.array([e[mask==q['hero']].mean(0) for e,mask in zip(residual,ids)])
        r['ego_jitter'] = mae(np.diff(colors,axis=0))
        r['ego_cut'] = mae(np.diff(colors,axis=0)[cuts])
        yaw = np.abs(np.gradient(np.unwrap(np.deg2rad(np.array(q['poses'])[:,2]))))*1800/np.pi
        r['turning_vehicle'] = avg([mae(residual[i][ids[i]==v]) for i,v in q['traffic'] if yaw[i]>=10])
    detail = []
    for i,v in pairs:
        mask = ids[i]==v
        both = mask|(ids[i-1]==v)
        dp = p[i][both]-p[i-1][both]
        dg = g[i][both]-g[i-1][both]
        detail.append([mae(p[i][mask]-g[i][mask]),mae(dp-dg),mae(dp),mae(dg),abs(mae(dp)-mae(dg))])
    for j,k in enumerate(('dynamic','dynamic_delta','dynamic_motion','dynamic_gt','dynamic_gap')):
        r[k] = avg([a[j] for a in detail])
    return r
