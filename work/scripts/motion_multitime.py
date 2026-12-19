"""Repeat the same two projections with temporal Pi3X. Range use is evaluation only."""
from pathlib import Path
import json
import sys

import numpy as np
from av2_control import sha, sources, vision, points, render
from av2_verify import alignment

BASE=Path('runs/av2_continuity')
MASKS=Path('runs/av2_masks')


def project(root):
    meta=json.loads((root/'depth.json').read_text())
    assert meta['input']==sha(BASE/'inputs.json')
    assert len(meta['outputs'])==101
    for index,record in enumerate(meta['outputs']):
        assert sha(root/f'depth/{index:03d}.npz')==record['sha256']
    for name in ('poses.npz','inputs.json','images','intrinsics','extrinsics','ego_pose'):
        (root/name).symlink_to((BASE/name).resolve())
    render(root,'E')
    history(root)


def history(root):
    from motion_project import run
    for k in ('inputs.json','poses.npz'):
        assert sha(root/k)==sha(BASE/k)
    assert len(json.loads((root/'E/stats.json').read_text())['rows'])==101
    run(MASKS,root/'history',base=root)
    for k in ('cam_c2w_world','intrinsics'):
        np.testing.assert_array_equal(np.load(root/'E/camera_pose.npz')[k],np.load(BASE/'E/camera_pose.npz')[k])


def evaluate(root):
    from motion_verify_tracks import verify
    assert all((root/name/'video.json').exists() for name in ['T','R'])
    labels=['F','T']
    stages=['raw','height']
    paths=[BASE,root]
    a=dict(np.load(BASE/'poses.npz'))
    maps=sources(BASE)
    multipliers=np.array([[row['height']['multiplier'] for row in json.loads((p/'E/stats.json').read_text())['rows']] for p in paths])
    rows=[]
    for t,ts in enumerate(a['ts']):
        clouds=[vision(p,t,maps) for p in paths]
        valid=[ok&~alignment.edges(depth,ok)&(depth>1e-3) for depth,ok,_ in clouds]
        common=valid[0]&valid[1]
        fit,test,_=points(ts)
        _,_,k=clouds[0]
        row=dict(t=t,count=0,error=np.zeros((2,2)))
        for c,g in enumerate(common):
            cam=np.linalg.inv(a['views'][t,c])@a['ego'][t]
            x,y,_=alignment.anchors(fit,cam,k[c],g)
            u,v,measurement=alignment.anchors(test,cam,k[c],g)
            g[y,x]=False
            keep=g[v,u]
            row['count']+=int(keep.sum())
            for i,(z,_,_) in enumerate(clouds):
                ratio=(z[c,v,u]/measurement)[keep]
                row['error'][i]+=np.array([np.abs(ratio-1).sum(),np.abs(ratio*multipliers[i,t]-1).sum()])
        row['error']=row['error'].tolist()
        rows.append(row)
    n=sum(r['count'] for r in rows)
    summary={'pixels':n}
    for i,(p,key) in enumerate(zip(paths,labels)):
        stats=json.loads((p/'E/stats.json').read_text())['rows']
        summary[key]=dict(scale_range=np.percentile(multipliers[i],[0,50,100]).tolist(),
                          scale_median_step=float(np.median(abs(np.diff(multipliers[i])))),
                          coverage=float(np.mean([r['coverage_off_ego'] for r in stats])))
        for j,mode in enumerate(stages):
            summary[key][mode]=sum(r['error'][i][j] for r in rows)/n
    print(summary)
    with (root/'eval.json').open('x') as f:json.dump(dict(summary=summary,rows=rows),f,indent=2)
    verify(MASKS,root,base=root)


if __name__=='__main__':
    p=Path(sys.argv[2])
    assert p.resolve().parent==BASE.resolve().parent
    {'project':project,'history':history,'evaluate':evaluate}[sys.argv[1]](p)
