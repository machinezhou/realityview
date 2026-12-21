"""Synchronize rendered RGB only. Target images and target depth are absent."""
from pathlib import Path
import json,subprocess,os
from PIL import ImageDraw,Image,ImageFont
import common
from common import ROOT,N,save,meta,digest,file_at,verify,frame,camera,cv,np,Video
from night_media import require,rebuild,setup_view,FONT
from paired_common import verify_video
from functools import lru_cache
out=ROOT/'runs/depthswap'
dest=out/'follow_8m.mp4'
cameras={'straight':'vision01/runs/camera','turn':'transfer01_turn/camera'}
hashes=meta(ROOT/'runs/night01/videos.json')
font=ImageFont.truetype(FONT,22,index=2)
small=ImageFont.truetype(FONT,19,index=2)
@lru_cache(maxsize=2)
def head(name):
    im=Image.new('RGB',(1664,52),'#0e1c2d')
    pen=ImageDraw.Draw(im)
    for i,txt in enumerate(['当前估计深度','CARLA 真实深度']):
        pen.text((832*i+16,26),txt,font=font,fill=('#6fe7da','#ffce81')[i],anchor='lm')
        pen.text((832*i+535,26),'8 米 Follow   /   '+name,font=small,fill='#cad9e6',anchor='lm')
    return cv.cvtColor(np.asarray(im),cv.COLOR_RGB2BGR)
def render():
    info={}
    assert not dest.exists()
    movie=Video(dest,1664,532)
    for route,caption in [('straight','直行'),('turn','右转')]:
        common.CAM=ROOT/'runs'/cameras[route]
        rig=camera()
        view=setup_view(rig,8)
        left=ROOT/'runs'/('night_pair_'+route)
        right=ROOT/'runs'/('depthswap_'+route)/'out'
        prior='runs/night01_'+route+'/result/follow.mp4'
        assert digest(ROOT/prior)==hashes[prior]
        pose=digest(left/'study/native5/pose.npy')
        assert pose==digest(right/'study/native5/pose.npy')==meta(right/'inputs.json')['pose']
        assert meta(right/'inputs.json')['camera']==digest(common.CAM/'streams.json')
        vecs=[]
        deps={}
        for root in [left,right]:
            require(root)
            vecs.append(np.load(root/'study/env_cal/lut.npz')['vec'])
            cfg=verify(root/'lateral')
            assert cfg['compact']==2 and cfg['visual'] and cfg['lookahead']==0
            assert cfg['prior']==digest(root/'clean/frozen.json')
            assert meta(root/'scene/frozen.json')['pose']==pose
            deps[str(root.relative_to(ROOT))]=digest(root/'lateral/frozen.json')
        np.testing.assert_array_equal(*vecs)
        raw=np.stack([frame(t).reshape(-1,3) for t in range(N)])
        count=[0,0]
        writers=[Video(out/(route+label+'.mp4'),832,480) for label in ['_verified_left','_depth_only_right']]
        sample=[]
        for t in range(N):
            images=[]
            for i,root in enumerate([left,right]):
                with np.load(file_at(root/'lateral',t)) as delta:
                    _,image=rebuild(root,t,rig,view,vecs[i],raw,delta)
                count[i]+=int((image[2]<0).sum())
                images.append(image[0])
                writers[i].write(image[0])
                if route=='turn' and t==80:
                    sample.append([int(image[2][215,731]),int(image[3][215,731])])
            bar=head(caption).copy()
            for x in [742,1574]:
                cv.putText(bar,f'{t/10:04.1f} s',(x,33),cv.FONT_HERSHEY_DUPLEX,.63,(225,234,241),1,cv.LINE_AA)
            movie.write(np.vstack([bar,np.hstack(images)]))
        leftsha,rightsha=[w.finish() for w in writers]
        assert leftsha==hashes[prior], (route,leftsha,hashes[prior])
        info[route]=dict(left=leftsha,right=rightsha,prior=prior,pose=pose,camera=digest(common.CAM/'streams.json'),
              source_owners=deps,time_window=5,lookahead=0,missing=count,sample=sample)
        print('Verified original replay',route,leftsha,count,sample,flush=True)
        del raw
    movie.proc.stdin.close()
    assert movie.proc.wait()==0 and movie.n==2*N
    result=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','frame=best_effort_timestamp_time','-of','json',str(dest)]))
    np.testing.assert_allclose([float(f['best_effort_timestamp_time']) for f in result['frames']],np.arange(2*N)/10)
    vid=cv.VideoCapture(str(dest))
    for j in range(2):
        stills=[]
        for i in range(N):
            ok,im=vid.read()
            assert ok and im.shape==(532,1664,3)
            if i in ((0,40,41,42,65,100),(0,46,47,48,49,80))[j]:
                stills.append(cv.resize(im,(832,266),interpolation=cv.INTER_AREA))
        cv.imwrite(str(out/f'check_{j}.jpg'),np.vstack(stills))
    assert not vid.read()[0]
    vid.release()
    save(out/'verified.json',dict(file=digest(dest),source=digest(Path(__file__)),routes=info,n=movie.n,fps=10))
    print(dest,movie.n)
if __name__=='__main__':
    render()
