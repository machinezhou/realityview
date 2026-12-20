"""Research inputs. Never export target frames or source semantic fields."""
import shutil
import subprocess
from common import BASE, ROOT, N, camera, digest, save, meta, np, file_at

used = int(subprocess.check_output(['du', '-sB1', '.']).split()[0])
reserve = 60_000_000_000
cfg = ROOT/'work/configs/resource_limits.json'
assert used+reserve < meta(cfg)['project_disk_bytes'] and shutil.disk_usage('.').free > reserve
assert not subprocess.check_output(['git','ls-files','--','private'])
subprocess.run(['git','check-ignore','-q','private/'],check=True)
rig = camera()
src = ROOT/'runs/paired_study'
inputs = meta(src/'inputs.json')
assert digest(src/'poses.npz') == inputs['calibration']
assert inputs['frames'] == meta(ROOT/'runs/vision01/runs/camera/streams.json')['frames']
with np.load(src/'poses.npz') as rec:
    for key in rig:
        np.testing.assert_array_equal(rig[key],rec[key])
    (BASE/'study').mkdir()
    np.save(BASE/'study/trajectory.npy',rec['ego'])
d = BASE/'distance'
d.mkdir()
rows = []
for t in range(N):
    path = file_at(src/'source_truth', t)
    with np.load(path) as f:
        r = f['d']
    assert r.shape == (4,768,768) and np.isfinite(r).all()
    np.save(d/f'{t:03d}.npy', r)
    rows.append([digest(path), digest(d/f'{t:03d}.npy')])
save(BASE/'initial.json',dict(bytes=used, config=digest(cfg), reserve=reserve, source=rows,
     rig=digest(src/'poses.npz'), inputs=digest(src/'inputs.json'), seed=0,
     trajectory=digest(BASE/'study/trajectory.npy'), base=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
print('exported range only, static calibration identical')
