"""No inference. Compare pre-policy predictions on identical main-tangent rays and track coverage losses."""
from collections import Counter
import sys,os
from pathlib import Path
from core import ROOT,RUN,put,read,sha
route=sys.argv[1]
assert route in ('straight','turn')
os.environ['SPACE_RUN']='night01_'+route
sys.path.insert(0,str(ROOT/'work/scripts/space'))
from night_data import PRIOR,target
import common
from common import np,file_at,N
from synthetic import setup
from night_refine import wide_table
from roadview import samples
rig=common.camera()
_,idx,fac,_=setup(rig)
out=ROOT/'runs'/('follow8_pi3ft1_'+route)
original=ROOT/'runs'/('follow8_approved_'+route)
pair=ROOT/'runs'/('night01_'+route)
audit=ROOT/'runs/phase4_1'/route/'audit'
manifest=read(audit/'frozen.json')
actors=read(ROOT/'reports/phase4/evidence/baseline.json')['routes'][route]['source_actors'][1:]
roots=dict(depth=pair/'depth' if route=='turn' else PRIOR/'depth',joint=pair/'joint',long=ROOT/'runs/phase4_4a'/route/'gpu_long',wide=pair/'wide')
seals={b:[read(d/'frozen.json')['frames'] for d in [roots[b],out/b]] for b in roots}
recs={b:read(b/'result.json')['frames'] for b in (original,out)}
raw={b:{k:Counter() for k in ['fixed','moving','sidewalk']} for b in roots if b!='wide'}
effects={k:Counter() for k in ['environment','sidewalk','traffic']}
cats=np.empty((N,4*768**2),'B')
for t in range(N):
    a=file_at(audit,t)
    assert sha(a)==manifest['frames'][t]['sha256']
    with np.load(a) as v:
        label,ob,fixed=v['tag'],v['obj'],v['common']
    cats[t]=label.ravel()
    g=np.load(PRIOR/f'distance/{t:03d}.npy')
    groups={'fixed':fixed,'moving':np.isin(ob,[j for j in actors if j is not None])&np.isin(label,[14,15]),'sidewalk':label==2}
    for b,folder in roots.items():
        pieces=[]
        for k,d in enumerate((folder,out/b)):
            p=file_at(d,t)
            assert seals[b][k][t]==sha(p)
            with np.load(p) as arr:pieces.append((arr['z'].ravel(),arr['confidence'].ravel()))
        (z,q),(z2,q2)=pieces
        np.testing.assert_array_equal(q,q2)
        if b=='wide':continue
        for key,sub in groups.items():
            sel=sub&(g>.25)&(g<=120)&(idx>=0)
            ii=idx[sel]
            scale=fac[sel]
            old,new=z[ii].astype('f')/scale,z2[ii].astype('f')/scale
            keep=(q[ii].astype('f')>.1)&(old>.25)&(old<=120)&(new>.25)&(new<=120)
            truth=g[sel][keep]
            x,y=abs(old[keep]/truth-1),abs(new[keep]/truth-1)
            raw[b][key].update(n=len(x),original=float(x.sum(dtype='d')),updated=float(y.sum(dtype='d')),
              old20=int((x>.2).sum()),new20=int((y>.2).sum()))
    rgb,z0,who,tag,ego=target(t)
    valid=(z0>.25)&(z0<=120)&~ego
    both=[]
    for d in [original,out]:
        path=file_at(d/'frames',t)
        assert sha(path)==recs[d][t]
        with np.load(path) as a:
            z=a['depth'].T.copy().view('f').reshape(480,832)
            k=a['owner'].T.copy().view('i').reshape(480,832)
            h=a['age'].astype('i')
            good=valid&(k>=0)&(z>0)&(tag==cats[t-h,k])&(abs(z-z0)<=np.maximum(.2,.02*z0))
            both.append((good,k<0))
    (old,missing),(new,blank)=both
    for key,mask in [('environment',valid),('sidewalk',tag==2),('traffic',np.isin(tag,[14,15]))]:
        lost=mask&old&~new
        gained=mask&new&~old
        effects[key].update(correct_to_hole=int((lost&blank).sum()),correct_to_wrong=int((lost&~blank).sum()),
              hole_to_correct=int((gained&missing).sum()),wrong_to_correct=int((gained&~missing).sum()))
for key,fields in effects.items():
    verify=read(ROOT/'reports/phase4/pi3ft1.json')['clips'][route]['frames'][key]['updated']
    assert fields['correct_to_hole']+fields['correct_to_wrong']==verify['loss']
    assert fields['hole_to_correct']+fields['wrong_to_correct']==verify['gain']
put(RUN/route/'diagnose.json',dict(route=route,code=sha(__file__),raw=raw,identical_confidence=4*N,effects=effects))
print('PASS',route)
