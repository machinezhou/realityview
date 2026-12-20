"""Join completed generations at original resolution. Reference data is used post hoc only."""
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from paired_common import ROOT, N, Video, meta, digest, save, verify_video
from paired_video import FONT, BLUE, GREEN, WHITE

JOB=ROOT/'runs/vision01'
REF=ROOT/'runs/paired_study'
VIS=JOB/'runs/visual'
ARM='mid_estimated_guard'


def generation(base):
    folder=base/('gen_'+ARM)
    video,=folder.glob('*/generated.mp4')
    data=meta(folder/'measurements.json')
    assert data['status']=='PASS' and data['seed']==0
    assert data['result']['frames']==N and data['result']['windows']==6
    assert data['no_source_video']
    check=meta(folder/'video.json')
    assert verify_video(video)==check['generated.mp4']['sha256']
    for name,sha in check['source_hashes'].items():
        src=base/ARM
        if name.endswith('.png'):
            src=src/'frames_pc'
        assert digest(src/name)==sha
    with np.load(base/'poses.npz') as rig,np.load(base/ARM/'camera_pose.npz') as condition:
        np.testing.assert_allclose(condition['cam_c2w_world'],rig['ego']@rig['mid'],atol=.0001)
    return video,data


def main():
    clip_b,b=generation(VIS)
    clip_a,a=generation(REF)
    for key in ('weights','source','prompt_sha256','seed','result','torch'):
        assert a[key]==b[key],key
    # Both launchers use seed zero. The newer wrapper also accepts a CLI seed override.
    assert a['script_sha256']=='0d90af38fbc4814da1ec6ecc9b9cf485cec84d8f6ffdb1363c510c1830f4fe53'
    assert b['script_sha256']=='c0309b5b25f769e8d2b8fc570b77dba69325d58e1386a5fed3c3b68163a4fda2'
    assert a['args']==[arg.replace(str(JOB),str(ROOT)).replace('runs/visual/','runs/paired_study/')
                       for arg in b['args']]
    assert meta(REF/'inputs.json')['frames']==meta(VIS/'inputs.json')['frames']
    with np.load(REF/'poses.npz') as ref,np.load(VIS/'poses.npz') as cur:
        for name in ('mounts','mid','mid_k'):
            np.testing.assert_array_equal(ref[name],cur[name])
        truth,estimated=ref['ego'].astype(float),cur['ego'].astype(float)
    errors=np.linalg.norm(truth[:,:3,3]-estimated[:,:3,3],axis=1)
    rotation=Rotation.from_matrix((np.linalg.inv(truth)@estimated)[:,:3,:3])
    angles=np.rad2deg(rotation.magnitude())
    length=lambda poses:float(np.linalg.norm(np.diff(poses[:,:3,3],axis=0),axis=1).sum())
    report=dict(sha256=[digest(clip_a),digest(clip_b)],frames=N,fps=10,ground_truth_length=length(truth),
                visual_length=length(estimated),endpoint_m=float(errors[-1]),
                rmse_m=float(np.sqrt((errors**2).mean())),final_deg=float(angles[-1]),
                max_deg=float(angles.max()),script=digest(Path(__file__)))
    print(report,flush=True)
    banner=Image.new('RGB',(1664,76),'#101c29')
    pen=ImageDraw.Draw(banner)
    font=ImageFont.truetype(FONT,27,index=2)
    small=ImageFont.truetype(FONT,21,index=2)
    pen.text((20,14),'上次   /   模拟器提供自车位姿',BLUE,font)
    pen.text((851,14),'本次   /   四路鱼眼估计自车位姿',GREEN,font)
    pen.text((1275,21),'纯视觉',WHITE,small)
    pen.line((831,10,831,62),fill='#4b5964',width=1)
    header=cv2.cvtColor(np.asarray(banner),cv2.COLOR_RGB2BGR)
    views=[cv2.VideoCapture(str(p)) for p in (clip_a,clip_b)]
    out=Video(JOB/'comparison.mp4',1664,556)
    rows=[]
    for i in range(N):
        frame=header.copy()
        for j in range(2):
            cv2.putText(frame,f'{i:03d}  /  {i/10:04.1f} s',(j*832+628,46),0,.78,(246,230,212),1,cv2.LINE_AA)
        images=[]
        for cap in views:
            ok,img=cap.read()
            assert ok and img.shape==(480,832,3)
            images.append(img)
        out.write(np.vstack([frame,np.hstack(images)]))
        rows.append(dict(t=i,pos_error_m=errors[i],rotation_error_deg=angles[i],
                         rgb_delta=float(cv2.absdiff(*images).mean())))
    for cap in views:
        assert not cap.read()[0]
        cap.release()
    report.update(comparison=out.finish(),rows=rows)
    save(JOB/'comparison.json',report)
    print('PASS',report['comparison'])


if __name__=='__main__':
    main()
