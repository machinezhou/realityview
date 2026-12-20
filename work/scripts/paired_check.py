"""Check the scripted replay. Keep the target cameras separate from the lens inputs."""
from paired_common import RAW, OUT, N, RIG, FACES, k_matrix, meta, digest, save, decode_z, decode_id, pose
import json
import numpy as np


def consistency():
    assert meta(RAW/'exit.json')['owned_process_stopped']
    OUT.mkdir(exist_ok=True)
    logs = {}
    hashes = {}
    for tag in ['rgb','depth','instance_segmentation']:
        folder = RAW/tag
        specs = meta(folder/'sensors.json')
        records = [json.loads(line) for line in (folder/'trace.jsonl').read_text().splitlines()]
        assert len(records)==N and len(specs)==22
        np.testing.assert_allclose(np.diff([row['seconds'] for row in records]),.1,atol=1e-6)
        assert all(b['fid']==a['fid']+1 for a,b in zip(records,records[1:]))
        logs[tag] = records
        hashes[tag] = [digest(folder/k) for k in ['sensors.json','trace.jsonl']]
        for t,row in enumerate(records):
            assert row['t']==t and row['sha256']==digest(folder/f'{t:03d}.npz')
            ref = logs['rgb'][t]
            np.testing.assert_allclose(row['actors'],ref['actors'],atol=1e-4,rtol=0)
            np.testing.assert_allclose([row['cameras'][k] for k in specs],
                                       [ref['cameras'][k] for k in specs],atol=1e-4,rtol=0)
    for name in RIG:
        centers = np.array([pose(specs[name+'_'+f])[:3,3] for f in FACES])
        assert np.ptp(centers,axis=0).max()<1e-6
    # Test axis depth vs range with the source cameras viewing the road.
    row = []
    for t in [0,40,60,100]:
        with np.load(RAW/f'depth/{t:03d}.npz') as depth:
            for key in ['front_ground','rear_ground']:
                z = decode_z(depth[key])
                h,w = z.shape
                k = k_matrix(w,h,specs[key]['fov'])
                y,x = np.mgrid[:h,:w]
                near = ((x-w/2)**2+(y-h/2)**2)<(.41*w)**2
                with np.load(RAW/f'instance_segmentation/{t:03d}.npz') as ids:
                    near &= ids[key][:,:,2] == 1  # road only, excluding the bumper
                assert near.sum()>30000
                length = np.sqrt(1+((x-k[0,2])/k[0,0])**2+((y-k[1,2])/k[1,1])**2)
                def stat(v):
                    return np.percentile(v[near],[15,50,85]).tolist()
                row.append(dict(t=t,source=key,axis=stat(z),range=stat(z/length)))
    print('depth',row[:2])
    angular = np.median([r['axis'][2]-r['axis'][0] for r in row])
    radial = np.median([r['range'][2]-r['range'][0] for r in row])
    assert min(angular,radial)<.05 and max(angular,radial)>.06, (angular,radial)
    mode = 'axis' if angular<radial else 'range'
    print('using',mode)
    save(OUT/'check.json',dict(hashes=hashes,measurements=row,depth_mode=mode,
                                capture=meta(RAW/'case.json'),source=digest(RAW/'case.json')))
    for t in [0,33,40,58,62,90]:
        with np.load(RAW/f'instance_segmentation/{t:03d}.npz') as ids:
            inst,cat = decode_id(ids['mid'])
            keys,counts = np.unique(np.stack([cat,inst],2).reshape(-1,2),axis=0,return_counts=True)
            print(t,[(int(c),int(i),int(n)) for (c,i),n in zip(keys,counts) if c in range(14,20) and n>20])
    return mode


if __name__=='__main__':
    consistency()
