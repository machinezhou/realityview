"""Review verified records only. No reduction in either panel's native resolution."""
from products import *
import base64,subprocess
from night_media import title
pin(here/'review.py')
decision=meta(pin(data/'selection.json'))
score=meta(pin(data/'score/freeze.json',decision['scores'][ROUTE]))
rgb_hash=meta(pin(data/'score/rgb.json',score['files']['rgb.json']))
chosen=decision['pick']
surface=decision['surface']
labels=('A','base',surface,chosen)
with pin(data/'score/frames.csv',score['files']['frames.csv']).open() as f:
    rows0={int(r['t']):r for r in csv.DictReader(f) if r['group']=='environment' and r['arm']==chosen}
cats=np.empty((N,4*PIX),'B')
def write_image(path,im):
    assert cv.imwrite(str(path),im,[cv.IMWRITE_PNG_COMPRESSION,3])
    np.testing.assert_array_equal(cv.imread(str(path)),im)
def bits(mask):
    return base64.b64encode(np.packbits(mask.ravel(),bitorder='little').tobytes()).decode()
ff=ROOT/'.conda/envs/g3_train/bin'
movie=OUT/(ROUTE+'.mp4')
proc=subprocess.Popen([str(ff/'ffmpeg'),'-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1664x524','-r','10','-i','-',
    '-an','-c:v','libx264','-preset','fast','-threads','4','-crf','13','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)],stdin=subprocess.PIPE)
def mask_for(rec):
    im,z,k,h=rec
    return valid&(k>=0)&(z>0)&(cats[t-h.astype('i'),k]==tag)&(abs(z-gt)<=np.maximum(.20,.02*gt))
try:
    for t in range(N):
        cats[t]=audit(t,'tag')[0].ravel()
        ref,gt,who,tag,ego=truth(t)
        valid=(gt>.25)&(gt<=120)&~ego
        ims={'A':reference(t)}
        for a in set(('base',surface)):
            ims.update(products(t,a))
        for n in labels:
            assert sha(ims[n][0])==rgb_hash[n][t]
        old_folder=RUN/'phase4_5b'/ROUTE/'visual'
        for name,rgb0 in [('mixlocal',ims['base'][0]),('gt',ref)]:
            np.testing.assert_array_equal(cv.imread(str(pin(old_folder/f'{name}_{t:03d}.png'))),rgb0)
        l=ims['base'][0]
        r=ims[chosen][0]
        write_image(OUT/f'final_{t:03d}.png',r)
        if surface not in (chosen,'base'):write_image(OUT/f'surface_{t:03d}.png',ims[surface][0])
        old_good,new_good=mask_for(ims['base']),mask_for(ims[chosen])
        delta=[new_good&~old_good,old_good&~new_good,valid&(cv.absdiff(l,r).sum(-1)>45)]
        for field,m in zip(['gain','loss','rgb_change'],delta):
            assert np.count_nonzero(m)==int(rows0[t][field])
        with (OUT/f'{t:03d}.js').open('x') as f:
            f.write('window.maps["'+ROUTE+str(t)+'"]='+json.dumps([bits(m) for m in delta])+';')
        panel=np.vstack((title((f'前两项　{t/10:.1f} 秒','本轮入选组合　'+chosen),832),np.hstack((l,r))))
        assert panel.shape==(524,1664,3)
        proc.stdin.write(panel.tobytes())
finally:
    proc.stdin.close()
    status=proc.wait()
assert not status
info=json.loads(subprocess.check_output([str(ff/'ffprobe'),'-v','error','-show_streams','-show_frames','-select_streams','v:0','-of','json',str(movie)]))
s=info['streams'][0]
assert (s['width'],s['height'],s['avg_frame_rate'])==(1664,524,'10/1')
np.testing.assert_allclose([float(v['pts_time']) for v in info['frames']],np.arange(N)/10,atol=1e-6)
finish_phase(arm=chosen,labels=labels,ffmpeg=digest(ff/'ffmpeg'))
