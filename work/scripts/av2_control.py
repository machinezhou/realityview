"""AV2 short diagnostic. Keep RGB-only depth, correction and held-out scoring distinct."""
import argparse, hashlib, json, os, random, sys, time
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT/'upstream/driverender_161'
sys.path[:0] = [str(SRC), str(ROOT/'upstream/pi3x_control')]
from preprocess.argoverse import RING
from realityview.preprocessing import cameras, pi3x
from realityview.trajectory import axis

LOG = ROOT/'data/av2/02a00399-3857-444e-8db3-a8f58489c394'
N = 37
cv2.setNumThreads(2)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def transform(row):
    t=np.eye(4)
    t[:3,:3]=Rotation.from_quat([row['q'+a] for a in 'xyzw']).as_matrix()
    t[:3,3]=[row['t'+a+'_m'] for a in 'xyz']
    return t


def prepare(out, reuse=None):
    import pyarrow.feather as ft
    out.mkdir(exist_ok=False)
    for key in ['images','intrinsics','extrinsics','ego_pose']:
        (out/key).mkdir()
    pose_file=LOG/'city_SE3_egovehicle.feather'
    pose={r['timestamp_ns']:transform(r) for r in ft.read_table(pose_file).to_pylist()}
    def table(file):
        return {r['sensor_name']:r for r in ft.read_table(LOG/'calibration'/file).to_pylist()}
    extr=table('egovehicle_SE3_sensor.feather')
    intr=table('intrinsics.feather')
    # Only a list of reference times. This step never opens a sweep or annotation.
    times=np.array(sorted(int(x.stem) for x in (LOG/'sensors/lidar').glob('*.feather')))
    valid=np.isin(times,list(pose))
    matches=[]
    for c,name in enumerate(RING):
        cam=LOG/'sensors/cameras'/name
        ts=np.array(sorted(int(x.stem) for x in cam.glob('*.jpg')))
        nearest=ts[np.abs(ts[:,None]-times).argmin(0)]
        matches.append(nearest)
        valid&=np.isin(nearest,list(pose))&(abs(nearest-times)<=25_000_000)
        m=intr[name]
        # The AV2 ring JPEGs use the pinhole intrinsics, as in the official converter.
        values=[m[k] for k in ['fx_px','fy_px','cx_px','cy_px']]+[0.]*5
        np.savetxt(out/f'intrinsics/{c}.txt',values)
        np.savetxt(out/f'extrinsics/{c}.txt',transform(extr[name]))
    times=times[valid]
    matches=np.stack(matches,1)[valid]
    yaw=np.unwrap([np.arctan2(pose[t][1,0],pose[t][0,0]) for t in times])
    score=np.abs(yaw[N-1:]-yaw[:1-N])
    for i in range(len(score)):
        if np.any(abs(np.diff(times[i:i+N])-1e8)>1e7):
            score[i]=-1
    start=int(score.argmax())
    assert score[start]>0
    offset,count=(start,N) if reuse is None else (0,101)
    ref=times[offset:offset+count]
    stamps=matches[offset:offset+count]
    assert len(ref)==count and np.max(abs(np.diff(ref)-1e8))<1e7
    assert np.all(np.diff(stamps,axis=0)>0)
    # Keep the pilot's world origin for exactly comparable projected pixels.
    origin=np.linalg.inv(pose[times[start]])
    views=[]
    rows=[]
    for j,t in enumerate(ref):
        np.savetxt(out/f'ego_pose/{j:03d}.txt',pose[t])
        views.append([])
        hashes=[]
        for c,s in enumerate(stamps[j]):
            src=LOG/f'sensors/cameras/{RING[c]}/{s}.jpg'
            (out/f'images/{j:03d}_{c}.jpg').symlink_to(src)
            hashes.append(sha(src))
            views[-1].append(origin@pose[s]@transform(extr[RING[c]]))
        rows.append(dict(timestamp_ns=int(t),cameras_ns=stamps[j].tolist(),sha256=hashes))
    # Approximate center of roof rig in ego coordinates. No GT object or map labels.
    center_x=float(np.mean([extr[k]['tx_m'] for k in RING]))
    follow=np.eye(4)
    follow[:3,:3]=axis(0,21)
    follow[:3,3]=[center_x-10,0,6-.36]
    focal=416/np.tan(np.deg2rad(55))
    K=np.array([[focal,0,416],[0,focal,240],[0,0,1.]])
    ego=origin@np.stack([pose[t] for t in ref])
    np.savez(out/'poses.npz',views=views,ego=ego,follow=follow,k=K,ts=ref)
    data=dict(log=LOG.name,source_hashes={x.name:sha(x) for x in [pose_file,*sorted((LOG/'calibration').glob('*.feather'))]},
              first=offset,count=count,hz=10,camera_order=RING,max_skew_ms=abs(stamps-ref[:,None]).max()/1e6,
              heading_change_deg=np.rad2deg(abs(yaw[offset+count-1]-yaw[offset])),ground=-.36,rig_center_x=center_x,
              target_mount=follow.tolist(),target_K=K.tolist(),frames=rows)
    if reuse is not None:
        old=json.loads((reuse/'inputs.json').read_text())
        assert start==old['first'] and rows[start:start+N]==old['frames']
        assert data['source_hashes']==old['source_hashes']
        for key,now in [('views',views),('ego',ego)]:
            np.testing.assert_array_equal(np.array(now)[start:start+N],np.load(reuse/'poses.npz')[key])
        data['reuse_start']=start
    (out/'inputs.json').write_text(json.dumps(data,indent=2))
    print({k:v for k,v in data.items() if k!='frames'},flush=True)


def sources(out):
    return cameras.setup_maps(out,SRC/'realityview/rear_mask.json','argoverse2')


def images(out,t,maps):
    return [cameras.read_rgb(out,t,c,m) for c,m in enumerate(maps)]


def estimate(out,reuse=None):
    import torch
    from pi3.models.pi3x import Pi3X
    from safetensors.torch import load_file
    random.seed(0)
    torch.manual_seed(0)
    np.random.seed(0)
    start=time.monotonic()
    folder=ROOT/'data/models/pi3x'
    info=json.loads((folder/'verified.json').read_text())
    assert info[-1]['sha256']=='69972d6e1c4492cb4d737a84fe940e357087d81c52f5c9b7c160b49c1f41669a'
    # Load locally and require full state key agreement.
    cfg=json.loads((folder/'config.json').read_text())
    net=Pi3X(**cfg)
    net.load_state_dict(load_file(folder/'model.safetensors'),strict=True)
    net=net.eval().requires_grad_(False).cuda()
    maps=sources(out)
    intr=np.stack([m['k'] for m in maps])
    poses=np.load(out/'poses.npz')['views']
    dest=out/'depth'
    dest.mkdir()
    records=[]
    if reuse is not None:
        start_old=json.loads((out/'inputs.json').read_text())['reuse_start']
        original=json.loads((reuse/'depth.json').read_text())
        assert original['weights']==info
    for t in range(len(poses)):
        if reuse is not None and start_old<=t<start_old+N:
            i=t-start_old
            path=reuse/f'depth/{i:03d}.npz'
            record=original['frames'][i]
            assert sha(path)==record['sha256']
            (dest/f'{t:03d}.npz').symlink_to(path.resolve())
            records.append(dict(record,index=t,reused=i))
            continue
        rgb=images(out,t,maps)
        z,confidence,k=pi3x.predict(net,rgb,poses[t].copy(),intr)
        assert z.shape==(7,294,504) and np.isfinite(z).all() and np.isfinite(confidence).all()
        assert np.median(z)>0
        path=dest/f'{t:03d}.npz'
        np.savez_compressed(path,z=z.astype(np.float16),conf=confidence.astype(np.float16),k=k)
        records.append(dict(index=t,sha256=sha(path),median=float(np.median(z))))
    torch.cuda.synchronize()
    (out/'depth.json').write_text(json.dumps(dict(frames=records,seed=0,weights=info,peak_alloc=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),seconds=time.monotonic()-start),indent=2))


def points(t):
    import pyarrow.feather as ft
    p=LOG/f'sensors/lidar/{t}.feather'
    a=ft.read_table(p,columns=['x','y','z','laser_number'])
    x,y,z,laser=[a[k].to_numpy() for k in ['x','y','z','laser_number']]
    xyz=np.stack([x,y,z],1)
    keep=np.isfinite(xyz).all(1)&~((x>-1.2)&(x<4)&(abs(y)<1.15)&(z>-.15)&(z<2.5))
    test=(laser%5)==0
    return xyz[keep&~test],xyz[keep&test],sha(p)


def vision(out,t,maps):
    with np.load(out/f'depth/{t:03d}.npz') as a:
        z,conf,k=a['z'].astype('f'),a['conf'].astype('f'),a['k']
    good=np.isfinite(z)&(z>0)&(conf>.1)
    good&=np.stack([cameras.valid_pixels(m,z.shape[1:]) for m in maps])
    return z,good,k


def adjust(z,good,k,views,ego,fit,test=None):
    from realityview.preprocessing import alignment
    edges=alignment.edges(z,good)
    aligned=z.copy()
    stats=[]
    for c,depth in enumerate(z):
        transform=np.linalg.inv(views[c])@ego
        mask=good[c]&~edges[c]&(depth>1e-3)
        x,y,v=alignment.anchors(fit,transform,k[c],mask)
        corrected,stat=alignment.knn_fit(depth,x,y,v,good[c],edges[c])
        aligned[c]=corrected
        stat['anchors']=len(x)
        if test is not None:
            u,w,d=alignment.anchors(test,transform,k[c],mask)
            used=np.zeros_like(mask)
            used[y,x]=True
            ok=~used[w,u]
            u,w,d=u[ok],w[ok],d[ok]
            stat.update(test=len(d),raw=float(np.abs(depth[w,u]/d-1).mean()),
                        fitted=float(np.abs(corrected[w,u]/d-1).mean()))
        stats.append(stat)
    return aligned,stats


def height_prior(z, good, k, poses, ego, ground):
    """Probe a single global metric scale, assuming a locally flat road."""
    _, h, w = z.shape
    y, x = np.mgrid[int(.72*h):h, int(.20*w):int(.80*w)]
    pixel = np.stack((x,y,np.ones_like(x)),axis=-1)
    rig = np.linalg.inv(ego) @ poses
    down = -(rig[:,:3,:3] @ np.linalg.inv(k))[:,2]
    drop = np.einsum('ci,hwi->chw',down,pixel) * z[:,y,x]
    medians = []
    for cam, grid in enumerate(drop):
        valid = good[cam,y,x] & (grid > 0)
        if valid.sum() > grid.size / 4:
            medians.append(float((rig[cam,2,3]-ground) / np.median(grid[valid])))
    if len(medians) < 4:
        raise ValueError('Insufficient candidate ground support')
    scale = float(np.median(medians))
    assert scale > 0 and np.isfinite(scale)
    return z * scale, dict(multiplier=scale, per_view=medians)


def render(out,arm,reuse=None):
    # Geometry-only CPU process. trimesh is installed only in the isolated candidate.
    sys.path.append(str(ROOT/'.conda/envs/driverender/lib/python3.12/site-packages'))
    from realityview.render import unproject,project,composite
    from realityview.vehicle import load_black_car,layer
    maps=sources(out)
    target=out/arm
    target.mkdir()
    (target/'frames_pc').mkdir()
    a=np.load(out/'poses.npz')
    ego,views,K,mount=a['ego'],a['views'],a['k'],a['follow']
    cams=ego@mount
    intr=K[[0,1,0,1],[0,1,2,2]]
    asset=ROOT/'data/models/dr_mesh/sedan.glb'
    car=load_black_car(asset)
    car[0][:,0]+=mount[0,3]+10
    vehicle=layer(car,mount,intr,-.36)
    np.savez_compressed(target/'camera_pose.npz',cam_c2w_world=cams,intrinsics=np.tile(intr,(len(cams),1)))
    masks=[];dyn=[];rows=[]
    if reuse is not None:
        assert arm=='E'
        offset=json.loads((out/'inputs.json').read_text())['reuse_start']
        np.testing.assert_array_equal(cams[offset:offset+N],np.load(reuse/'E/camera_pose.npz')['cam_c2w_world'])
        prior=json.loads((reuse/'E/stats.json').read_text())['rows']
        packed=np.load(reuse/'E/masks.npz')
        old_mask,old_dyn=(np.unpackbits(packed[k]).reshape(packed['shape']).astype(bool) for k in ('alpha','dynamic'))
    for t in range(len(cams)):
        if reuse is not None and offset<=t<offset+N:
            i=t-offset
            src=reuse/f'E/frames_pc/{i:04d}.png'
            assert sha(src)==prior[i]['sha256']
            (target/f'frames_pc/{t:04d}.png').symlink_to(src.resolve())
            rows.append(dict(prior[i],index=t,reused=i))
            masks.append(old_mask[i])
            dyn.append(old_dyn[i])
            continue
        z,good,k=vision(out,t,maps)
        row={'index':t}
        if arm=='A':
            fit,_,row['sweep_sha256']=points(a['ts'][t])
            z,row['fit']=adjust(z,good,k,views[t],ego[t],fit)
        elif arm=='E':
            z,row['height']=height_prior(z,good,k,views[t],ego[t],-.36)
        data=dict(depth=z,valid=good,moving=np.zeros_like(good),stats=[],intrinsics=k,camera_to_world=views[t])
        xyz,colors,valid=unproject(data,images(out,t,maps),filter_flying_points=True)
        cloud=xyz[valid],colors[valid],data['moving'][valid]
        pc,coverage=project({t:cloud},t,cams[t],K,coverage_warping=False)
        rgb,mask,motion=composite(pc,vehicle)
        row['coverage_before_mesh']=float(pc[2].mean())
        row['coverage_off_ego']=float(mask[~motion].mean())
        row['ego_px']=int(motion.sum())
        path=target/f'frames_pc/{t:04d}.png'
        assert cv2.imwrite(str(path),rgb[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,3])
        row['sha256']=sha(path)
        rows.append(row)
        masks.append(mask)
        dyn.append(motion)
    np.savez_compressed(target/'masks.npz',alpha=np.packbits(masks),dynamic=np.packbits(dyn),shape=np.shape(masks))
    (target/'stats.json').write_text(json.dumps(dict(arm=arm,mesh=sha(asset),rows=rows),indent=2))


def evaluate(out):
    # Deliberately separate read of held-out channels AFTER both projections.
    a=np.load(out/'poses.npz')
    maps=sources(out)
    rows=[]
    for t in range(N):
        fit,test,_=points(a['ts'][t])
        _,stats=adjust(*vision(out,t,maps),a['views'][t],a['ego'][t],fit,test)
        rows.extend(stats)
    n=[q['test'] for q in rows]
    result={k:float(np.average([q[k] for q in rows],weights=n)) for k in ['raw','fitted']}
    result.update(pixels=sum(n),count=N)
    for arm in 'AC':
        data=json.loads((out/arm/'stats.json').read_text())['rows']
        result[arm]=float(np.mean([v['coverage_off_ego'] for v in data]))
    for key in ['cam_c2w_world','intrinsics']:
        np.testing.assert_array_equal(*(np.load(out/q/'camera_pose.npz')[key] for q in 'AC'))
    print(result)
    (out/'test.json').write_text(json.dumps(dict(summary=result,rows=rows),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['prepare','depth','A','C','E','evaluate'])
    p.add_argument('out',type=Path)
    p.add_argument('--extend-height',action='store_true')
    args=p.parse_args()
    assert args.out.resolve().parent==ROOT/'runs'
    if args.extend_height:
        reuse=ROOT/'runs/av2_small'
        assert args.out.resolve()!=reuse
        if args.stage=='E':
            render(args.out,'E',reuse)
        else:
            {'prepare':prepare,'depth':estimate}[args.stage](args.out,reuse)
    elif args.stage in ('A','C','E'):
        render(args.out,args.stage)
    else:
        dict(prepare=prepare,depth=estimate,evaluate=evaluate)[args.stage](args.out)
