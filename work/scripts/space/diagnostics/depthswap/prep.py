from common import BASE,ROOT,N,CAM,meta,save,digest,camera,isolate,np
import shutil
isolate()
camera()
src=ROOT/'runs/only_range'
track=ROOT/'runs/only_odometry'
assert not (ROOT/'runs/transfer01').exists()
assert not (ROOT/'runs/space01').exists()
assert not (ROOT/'runs/transfer01_turn').exists()
assert set(p.name for p in track.iterdir())=={'pose.npy','frozen.json'}
p=meta(track/'frozen.json')
assert p['lookahead']==0 and p['variant']=='pair' and p['streams']==digest(CAM/'streams.json')
assert p['pose']==digest(track/'pose.npy')
out=BASE/'study/native5'
out.mkdir(parents=True)
shutil.copyfile(track/'pose.npy',out/'pose.npy')
assert digest(out/'pose.npy')==p['pose']
save(out/'frozen.json',dict(pose=p['pose'],lookahead=0,origin=digest(track/'frozen.json'),condition='visual trajectory with simulator source ranges'))
refs=meta(src/'hashes.json')
dest=BASE/'distance'
dest.mkdir()
for t,h in enumerate(refs):
 q=src/'distance'/f'{t:03d}.npy'
 assert digest(q)==h
 d=np.load(q)
 assert d.shape==(4,768,768) and d.dtype==np.float32 and np.isfinite(d).all()
 d[(d<=.25)|(d>120)]=0
 np.save(dest/q.name,d)
assert len(refs)==N
save(BASE/'inputs.json',dict(reference=refs,pose=p['pose'],camera=p['streams'],window_s=5,max_m=120,lookahead=0))
# Select the same downstream tolerances and masks as the current visual renderer.
for task in ('legacy','refine','scene','final','clean','front','extent','lateral'):
 (BASE/task).mkdir()
