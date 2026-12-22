"""Attribution controls, using exclusively frozen *source* labels/ranges and visual poses."""
from common import *
from pathlib import Path
import os
from synthetic import setup
from night_refine import wide_table

arm=os.environ['ARM']
assert arm in ('sidewalk','bridge','bridgefill','skygt','skyfill')
isolate()
root=ROOT/'runs/input'
rig=camera()
ref=meta(root/'native5/frozen.json')
assert ref['variant']=='pair' and ref['streams']==digest(CAM/'streams.json')
assert ref['pose']==digest(root/'native5/pose.npy')
basehash=meta(root/'road.json')['source_range']
refs=meta(root/'source.json')['frames']
if arm!='sidewalk':
    ranges=meta(root/'source_gt.json')['source_range']
out=BASE/'study/native5'
out.mkdir(parents=True)
np.save(out/'pose.npy',np.load(root/'native5/pose.npy'))
assert digest(out/'pose.npy')==ref['pose']
for p in ('distance','legacy','refine','scene','final','clean','lateral'):
    (BASE/p).mkdir()
extra={}
if arm=='sidewalk':
    for name in ('wide','joint','depth'):
        assert digest(root/name/'frozen.json')==ref['sources'][name]
        verify(root/name)
    # Use exactly the same distances and plane trigger as A, cancel only
    # the final overwrite on a labelled sidewalk. No target projection mask.
    _,idx,fac,_=setup(rig)
    v,valid=rays()
    vec=np.stack([v@m[:3,:3].T for m in rig['mounts']])
    table=wide_table(rig,vec,valid)
    plane=(rig['mounts'][:,None,None,2,3]-rig['mid'][2,3]+6)/np.maximum(1.e-4,-vec[...,2])
    from surface import native_depth
    code=Path(__file__).with_name('prepare.py')
    s=code.read_text()
    exec(compile(s[s.index('def read('):s.index("for p in ('distance'")],str(code),'exec'))
    extra['implementation']=digest(code)
else:
    extra['source_gt']=digest(root/'source_gt.json')
if arm.startswith('sky'):
    _,idx,_,_=setup(rig)
    v,valid=rays()
    vec=np.stack([v@m[:3,:3].T for m in rig['mounts']])
    wid=wide_table(rig,vec,valid)[0]
    sky=(idx<0)&(wid>=0)&((wid//(504*294))%2==0)&(vec[...,2]>0)
count=[]
for t in range(N):
    f=Path(f'{t:03d}.npy')
    z=root/'distance'/f
    assert digest(z)==basehash[t]
    a=np.load(z)
    src=file_at(root/'labels',t)
    assert digest(src)==refs[t]['sha256']
    with np.load(src) as s:
        tag=s['tag']
    assert tag.shape==a.shape==(4,768,768)
    if arm=='sidewalk':
        raw=assemble(read('joint',t),native_depth(*read('depth',t),idx,fac)[0],read('wide',t))
        np.testing.assert_array_equal(constrain(raw),a)
        p=np.where(tag==2,raw,a)
        assert np.array_equal(p>0,a>0)
    else:
        gt=root/'gt'/f
        assert digest(gt)==ranges[t]
        d=np.load(gt)
        valid=(sky if arm.startswith('sky') else tag==26)&(d>.25)&(d<=120)
        if arm in ('bridge','skygt'):
            valid&=a>0
        p=np.where(valid,d,a)
    assert p.dtype=='f' and np.isfinite(p).all()
    np.save(BASE/'distance'/f,p)
    count.append([int((p!=a).sum()),int(((a==0)&(p>0)).sum())])
save(out/'frozen.json',dict(arm=arm,pose=ref['pose'],baseline=digest(root/'native5/frozen.json'),
    streams=ref['streams'],lookahead=0,changes=count,source_frames=digest(root/'source.json'),
    code44={p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('research.sh'),Path(__file__).with_name('replay.py'),ROOT/'work/configs/resource_limits.json']},**extra))
print('PASS source-only research',arm,np.sum(count,0))
