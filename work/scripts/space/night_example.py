"""Post-hoc one-factor swaps for the previously documented Town01 point."""
from common import ROOT,meta,digest,np,save
from roadview import setup_view


def run():
    ideal = ROOT/'runs/transfer01_turn'
    work = ROOT/'runs/night01_turn'
    visual = ROOT/'runs/night_pair_turn'
    report = meta(work/'result/result.json')
    prior = report['totals']['ideal']
    assert prior['sample_correct'] and prior['sample_age']>0
    frame = 80
    start = frame-prior['sample_age']
    j,p = divmod(prior['sample_id'],768**2)
    y,x = divmod(p,768)
    rig = dict(np.load(ideal/'camera/rig.npz'))
    eye = setup_view(rig,8)
    def unpack(folder):
        with np.load(folder/'study/env_cal/lut.npz') as a:
            vec = a['vec'][j,y,x]
        ranges = np.load(folder/f'distance/{start:03d}.npy',mmap_mode='r')
        poses = np.load(folder/'study/native5/pose.npy')
        return vec,ranges[j,y,x],np.linalg.inv(poses[frame])@poses[start]
    ref = unpack(ideal)
    est = unpack(visual)
    def project(v,r,m):
        if not .25<r<=120:
            return None
        xyz = np.linalg.inv(eye)@m@np.r_[rig['mounts'][j,:3,3]+r*v,1]
        q = rig['mid_k']@xyz[:3]
        return dict(range_m=float(r),uv=(q[:2]/q[2]).tolist(),z_m=float(q[2]))
    ablation = dict(simulator=project(*ref),visual=project(*est),
                    visual_range_only=project(ref[0],est[1],ref[2]),
                    simulator_range_only=project(est[0],ref[1],est[2]))
    evidence = dict(t=frame,source_frame=start,lens=j,x=x,y=y,
                    output=digest(work/'result/result.json'),swaps=ablation)
    save(ROOT/'runs/night01/point.json',evidence)
    print(evidence)


if __name__=='__main__':
    run()
