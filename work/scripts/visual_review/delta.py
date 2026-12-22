"""Posterior readout of existing lossless outputs. No changes to any observed color."""
from frozen import *
from pathlib import Path
import base64
pin(Path(__file__))
reports=ROOT/'reports/phase4'
files=meta(pin(reports/'canopy/receipt.json'))
prior=meta(pin(reports/'interval/receipt.json',files['interval']))
chosen=files['pick']
timer=files['timer']
trace=meta(pin(RUN/'phase4_5b'/ROUTE/'follow/trace.json',files['proof']['follow_'+ROUTE]))
def picture(folder,h):
    d=RUN/folder/ROUTE/h[0]
    spec=meta(pin(d/'freeze.json',h[1]))
    def load(t):
        with np.load(pin(file_at(d,t),spec['frames'][t])) as q:
            return q['color'],q['owner'].T.copy().view('i').reshape(480,832),q['age'],q['depth'].T.copy().view('f').reshape(480,832)
    return load
mixed=picture('phase4_5b',(chosen,files['proof'][chosen+'_'+ROUTE]))
first=picture('phase4_5a',(timer,prior['predictions'][timer+'_'+ROUTE]['freeze']))
tags=np.empty((N,4*PIX),'B')
rows=[]
def total(m):
    return int(np.count_nonzero(m))
def bits(m):
    return base64.b64encode(np.packbits(m.ravel(),bitorder='little').tobytes()).decode()
def readout(t):
    tags[t]=audit(t,'tag')[0].ravel()
    ref,gt,who,cat,ego=truth(t)
    env=(gt>.25)&(gt<=120)&~ego
    before=states(t)[0]
    a=cv.imread(str(old(AB[0]/f'input/frames_pc/{t:04d}.png')))
    new=mixed(t)
    paths=[a,first(t)[0],new[0],ref]
    for name,im in zip(('A_verify',timer,chosen,'gt'),paths):
        key=f'{name}_{t:03d}.png'
        if key in trace['outputs']:
            np.testing.assert_array_equal(im,cv.imread(str(pin(RUN/'phase4_5b'/ROUTE/'follow'/key,trace['outputs'][key]))))
        if name!='A_verify':
            targetfile=OUT/key
            assert cv.imwrite(str(targetfile),im,[cv.IMWRITE_PNG_COMPRESSION,2])
            np.testing.assert_array_equal(im,cv.imread(str(targetfile)))
    b,k,age,z=new
    ok=env&(k>=0)&(z>0)&(tags[t-age.astype('i'),k]==cat)&(abs(z-gt)<=np.maximum(.20,.02*gt))
    good=(before==3)
    gain=ok&~good
    loss=good&~ok
    has=env&(before!=0)
    filled=env&(k>=0)
    both=has&filled
    diff=cv.absdiff(a,b).sum(axis=2,dtype=np.int32)
    tdiff=cv.absdiff(paths[1],b).sum(axis=2,dtype=np.int32)
    e0=cv.absdiff(ref,a).sum(axis=2,dtype=np.int32)
    e1=cv.absdiff(ref,b).sum(axis=2,dtype=np.int32)
    better=both&(e0-e1>45)
    worse=both&(e1-e0>45)
    big=env&(diff>45)
    show=env&(tdiff>45)
    stats=dict(t=t,n=total(env),gain=total(gain),loss=total(loss),new=total(filled&~has),lost=total(has&~filled),
       joint=total(both),empty=total(env&~(has|filled)),identical=total(env&(diff==0)),above5=total(env&(diff>15)),
       above15=total(big),above30=total(env&(diff>90)),above15_joint=total(big&both),above15_timer=total(show),
       diff=int(diff[env].sum()),joint_diff=int(diff[both].sum()),base_err=int(e0[both].sum()),final_err=int(e1[both].sum()),
       visible_gain=total(big&gain),visible_loss=total(big&loss),same_rgb_gain=total(gain&(diff==0)),same_rgb_loss=total(loss&(diff==0)),
       joint_gain=total(gain&both),joint_visible_gain=total(gain&both&big),
       better=total(better),worse=total(worse),both_unmoved=total(both&(diff==0)),
       raw_coverage_change=total(big&~both),base_color_ok=total(both&(e0<=45)),final_color_ok=total(both&(e1<=45)))
    with (OUT/f'{t:03d}.js').open('x') as f:
        f.write('window.maps["'+ROUTE+str(t)+'"]='+json.dumps([bits(x) for x in (gain,loss,big,show,better,worse)])+';')
    return stats
for t in range(N):
    rows.append(readout(t))
refcsv=pin(reports/'canopy/frames.csv',files['files']['frames.csv'])
import csv
for r in csv.DictReader(refcsv.open()):
    if r['arm']==chosen and r['route']==ROUTE and r['group']=='environment':
        q=rows[int(r['t'])]
        assert all(q[k]==int(r[k]) for k in ('gain','loss','n'))
csv_out('delta.csv',rows)
finish(arm=chosen,first=timer,outputs={f.name:digest(f) for f in OUT.iterdir() if f.is_file()})
