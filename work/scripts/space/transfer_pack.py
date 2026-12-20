"""Demultiplex only the 20 source faces, their axis depth and ego transforms."""
import json
import sys
from common import np,BASE,save,meta,digest,file_at,N,SIZE
from paired_common import RIG,FACES,k_matrix,pose,UE_TO_FLU,decode_z
from paired_lenses import make_grid
from roadview import setup_view

raw = BASE.parent/sys.argv[1]/'raw'
start = int(sys.argv[2])
cam = BASE/'camera'
specs = meta(raw/'rgb/sensors.json')
keys = [r+'_'+f for r in RIG for f in FACES]
sources = {k:specs[k] for k in keys}
other = meta(raw/'depth/sensors.json')
assert all(other[k][a]==sources[k][a] for k in keys for a in ('wh','local','fov'))
assert all(s['wh']==[480,480] and s['fov']==93 for s in sources.values())
grid = make_grid(sources)
(cam/'lenses').mkdir(parents=True)
(cam/'rgb').mkdir()
save(cam/'rgb/sensors.json',sources)
(BASE/'distance').mkdir()
study = BASE/'study/native5'
study.mkdir(parents=True)
mounts = np.stack([pose(sources[n+'_forward']) for n in RIG])
# Rebuild the rigid calibration from the source rig. setup_view stores a
# historical offset in its coordinate convention. No additional camera rendered.
mid = mounts[0].copy()
mid[:3,:3] = np.array([[0,-np.sin(np.deg2rad(21)),np.cos(np.deg2rad(21))],
                      [-1,0,0],[0,-np.cos(np.deg2rad(21)),-np.sin(np.deg2rad(21))]])
mid[:3,3] -= np.array([2.48+10.,0.,.85-6.])
np.testing.assert_allclose(setup_view(dict(mid=mid),8),pose(specs['mid']),atol=2e-6)
assert specs['mid']['wh']==[832,480] and specs['mid']['fov']==110
np.savez(cam/'rig.npz',mounts=mounts,mid=mid,mid_k=k_matrix(832,480,110.))
traces = [[json.loads(l) for l in (raw/k/'trace.jsonl').read_text().splitlines()][start:start+N]
          for k in ('rgb','depth')]
for trace in traces:
    assert len(trace)==N
    np.testing.assert_allclose(np.diff([r['seconds'] for r in trace]),.1,atol=1e-6)
ego = np.stack([UE_TO_FLU@r['actors'][0]@UE_TO_FLU for r in traces[0]]).astype('f')
ego = np.linalg.inv(ego[0])@ego
np.save(study/'pose.npy',ego)
save(study/'frozen.json',dict(pose=digest(study/'pose.npy'),source='ego transforms only',start=start))
frames = []
for t in range(N):
    files = [file_at(raw/k,t+start) for k in ('rgb','depth')]
    for trace,path in zip(traces,files):
        assert trace[t]['t']==t+start and digest(path)==trace[t]['sha256']
    np.testing.assert_allclose(traces[0][t]['actors'][0],traces[1][t]['actors'][0],atol=1.e-4,rtol=0)
    with np.load(files[0]) as rgb,np.load(files[1]) as z:
        bgr = np.zeros((4,SIZE,SIZE,3),'B')
        d = np.zeros(bgr.shape[:-1],'f')
        for c,groups in enumerate(grid):
            for key,y,x,uv,factor in groups:
                i,j = uv.T
                bgr[c,y,x] = rgb[key][j,i]
                d[c,y,x] = decode_z(z[key])[j,i]*factor
    np.save(BASE/f'distance/{t:03d}.npy',d)
    p = cam/f'lenses/{t:03d}.npy'
    np.save(p,bgr)
    frames.append(digest(p))
save(cam/'streams.json',dict(frames=frames,frame_count=N,fps=10,rig=digest(cam/'rig.npz'),
                             sources=digest(cam/'rgb/sensors.json'),start=start))
print('Exported',N,'source frames. Maximum attitude change',np.max(abs(ego[:,:3,:3]-ego[0,:3,:3])))
