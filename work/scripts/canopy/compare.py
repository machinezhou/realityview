"""Lossless frame checks and an H.264 contact sheet for both 101-frame timelines."""
from shared45 import *
import subprocess
from PIL import Image,ImageDraw,ImageFont
from night_media import rebuild
pin(here/'compare.py')
meta2=meta(pin(report/'canopy/receipt.json'))
combo=meta2['pick']
if combo==winner:
    with pin(report/'canopy/overview.csv',meta2['files']['overview.csv']).open() as f:
        combo=max([q for q in csv.DictReader(f) if q['route']=='all' and q['arm'].startswith('mix')],key=lambda x:int(x['strict_net']))['arm']
final=meta(pin(base/combo/'freeze.json',meta2['proof'][combo+'_'+ROUTE]))
decision=meta(pin(base/'follow/trace.json',meta2['proof']['follow_'+ROUTE]))
previous=RUN/'phase4_4a'/ROUTE/'A_verify/data/lateral'
acct=meta(pin(report/'controls/receipt.json'))['results'][str((previous.parents[2]/'score_A_verify').relative_to(ROOT))]
lat=meta(pin(previous/'frozen.json',acct['lateral']))['frames']
vec=np.load(PREV/'audit/tables.npz')['vec']
imgs=np.stack([rgb(t).reshape(-1,3) for t in range(N)])
font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc',21,index=2)
names=dict(mixraw='上方停用统一校正',mixlocal='上方局部校正',mixpair='上方局部校正与双时刻复核')
def title(left,right,stamp):
    im=Image.new('RGB',(1664,44),'#111920')
    draw=ImageDraw.Draw(im)
    for x,label,color in [(16,left,'#dce9ef'),(580,stamp,'#aabfc9'),(848,right,'#7ee7ce')]:
        draw.text((x,22),label,font=font,fill=color,anchor='lm')
    return np.asarray(im)[:,:,::-1].copy()
def picture(folder,key,t):
    with np.load(pin(file_at(folder,t),key)) as rec:
        return rec['color']
def verify_sample(a,t,im):
    n=f'{a}_{t:03d}.png'
    if n in decision['outputs']:
        np.testing.assert_array_equal(cv.imread(str(pin(base/'follow'/n,decision['outputs'][n]))),im)
movie=OUT/(ROUTE+'.mp4')
bin=ROOT/'.conda/envs/g3_train/bin'
cmd=[str(bin/'ffmpeg'),'-v','error','-nostdin','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1664x1048','-r','10','-i','-','-an','-c:v','libx264','-threads','4','-preset','fast','-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)]
p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
frames=[]
try:
    for t in range(N):
        with np.load(pin(file_at(previous,t),lat[t])) as delta:
            _,(baseline,_,_,_)=rebuild(PAIR,t,RIG_DATA,VIEW,vec,imgs,delta)
        original=truth(t)[0]
        first_im=picture(win,first['frames'][t],t)
        combined=picture(base/combo,final['frames'][t],t)
        for a,im in [('A_verify',baseline),(winner,first_im),(combo,combined)]:
            verify_sample(a,t,im)
        site='右转' if TURN else '直行'
        panel=np.vstack((title('模拟器参考 · 仅评估','原始基线 · 0.6 秒',f'{site}   {t:03d} 帧   {t/10:.1f} 秒'),
                         np.hstack((original,baseline)),
                         title('目标一 · 两次主测距有效时优先 3 秒','两项目标组合 · '+names[combo],'无生成投影'),
                         np.hstack((first_im,combined))))
        assert panel.shape==(1048,1664,3)
        p.stdin.write(panel.tobytes())
        frames.append(hashlib.sha256(panel).hexdigest())
finally:
    p.stdin.close()
    status=p.wait()
assert status==0 and len(frames)==N
probe=json.loads(subprocess.check_output([str(bin/'ffprobe'),'-v','error','-show_streams','-show_frames','-select_streams','v:0','-of','json',str(movie)]))
s=probe['streams'][0]
assert (s['width'],s['height'])==(1664,1048) and s['avg_frame_rate']=='10/1'
np.testing.assert_allclose([float(e['pts_time']) for e in probe['frames']],np.arange(N)/10,atol=1e-6)
finish(outputs={movie.name:digest(movie)},arm=combo,frames=frames,ffmpeg=digest(bin/'ffmpeg'))

