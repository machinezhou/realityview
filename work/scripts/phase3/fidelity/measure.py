"""Post-hoc CARLA evaluation. No model code, inference or modifications to inputs."""
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter, defaultdict

from night_media import (ROOT, BASE, TURN, PRIOR, N, PIX, temporal, grid_for, setup_view,
                         source_class, target, cv, np, meta, digest, save, file_at)
from paired_common import verify_video, Video, pose
from panels import render
from scores import (SPEC, color_fields, color, regions, structure, actor_links, time_state, time_group)


def traces(path, start, hashes):
    rows = [json.loads(line) for line in (path/'trace.jsonl').read_text().splitlines()][start:start+N]
    assert len(rows) == N and [r['t'] for r in rows] == list(range(start, start+N))
    np.testing.assert_allclose(np.diff([r['seconds'] for r in rows]), .1, atol=1e-6)
    for row in rows:
        assert digest(file_at(path, row['t'])) == row['sha256']
    hashes[str(path.relative_to(ROOT))] = digest(path/'trace.jsonl')
    return rows


def freeze(route):
    assert TURN == (route == 'turn') and BASE.name == 'night01_'+route
    assert not any((ROOT/p).exists() for p in ('private','data/models','upstream/driverender_161'))
    manifest = ROOT/'reports/phase3/native.json'
    h = {'native_manifest':digest(manifest)}
    receipt = meta(manifest)
    parent = ROOT/'reports/phase2/night_resources.json'
    assert digest(parent) == receipt['phase2']
    old = BASE/'result/result.json'
    assert digest(old) == meta(parent)['routes'][route]['files'][str(old.relative_to(ROOT))]
    h['phase2_result'] = digest(old)
    base = ROOT/'runs'/SPEC['case']/route
    assert receipt['run'] == base.parent.name and receipt['window_start'][1:] == SPEC['starts']
    record = receipt['routes'][route]
    native = f'native/model/{route}_input/generated.mp4'
    h['native'] = verify_video(base/native)
    h['replay'] = verify_video(base/'replay.mp4')
    assert h['native'] == record['outputs'][native] and h['replay'] == record['check']['replay']
    assert digest(base/'conditions.json') == record['check']['conditions']
    assert digest(base/'review/videos.json') == record['media_manifest']
    assert digest(base/'input/masks.npz') == record['masks']
    assert digest(base/'input/camera_pose.npz') == record['cameras']
    cond = meta(base/'conditions.json')
    key, offset = ('mid',100) if TURN else ('rgb',0)
    ref = ROOT/'runs/transfer01/raw/rgb' if TURN else PRIOR/'truth_8m'
    trace = traces(ref, offset, h)
    assert digest(ref/'trace.jsonl') == record['reference_trace']
    assert record['reference_start'] == offset
    sensor = meta(ref/'sensors.json')[key]
    assert sensor['wh'] == [832,480] and sensor['fov'] == 110
    np.testing.assert_allclose(pose(sensor), cond['view'], rtol=0, atol=2e-6)
    if TURN:
        for mod in ('depth','instance_segmentation'):
            other = traces(ref.parent/mod, offset, h)
            for r, s in zip(trace, other):
                np.testing.assert_allclose(s['actors'], r['actors'], rtol=0, atol=1.e-4)
                np.testing.assert_allclose(s['cameras'][key], r['cameras'][key], rtol=0, atol=1.e-4)
    rig_path = PRIOR/'camera/rig.npz' if TURN else ROOT/'runs/vision01/runs/camera/rig.npz'
    rig = dict(np.load(rig_path))
    np.testing.assert_array_equal(setup_view(rig,8), cond['view'])
    np.testing.assert_array_equal(rig['mid_k'], cond['raster_k'])
    h['rig'] = digest(rig_path)
    h['reference_pose'] = digest(PRIOR/'study/native5/pose.npy')
    return base, h, trace, cond, rig, meta(old)['frames'], native


def aggregate(rows):
    results = {}
    for group in ('color','edges','time'):
        totals = defaultdict(Counter)
        for frame in rows:
            for k, v in frame[group].items():
                totals[k].update(v)
        results[group] = dict(totals)
    return results


def run(out):
    route = out.name
    base, hashes, trace, cond, rig, prior, native = freeze(route)
    print('hashes, timelines, GT and mounts checked', route)
    with np.load(base/'input/masks.npz') as m:
        alpha = np.unpackbits(m['alpha']).reshape(m['shape']).view(bool)
    caps = [cv.VideoCapture(str(base/k)) for k in (native,'replay.mp4')]
    assert all(c.isOpened() and c.get(cv.CAP_PROP_FPS)==10 for c in caps)
    poses = np.load(PRIOR/'study/native5/pose.npy')
    view = setup_view(rig, 8)
    grid = grid_for(rig).reshape(-1,3)
    intr = rig['mid_k']
    rays = grid @ view[:3,:3]
    labels = np.empty((N,4*PIX), 'B')
    frames = []
    previous = prev = None
    video = Video(out/'fidelity.mp4', 2496, 1056)
    for t in range(N):
        row = cond['frames'][t]
        assert row['t'] == t and row['pts_ms'] == t*100
        f, p = file_at(base/'provenance',t), base/f'input/frames_pc/{t:04d}.png'
        assert digest(f) == row['record'] and digest(p) == row['rgb']
        with np.load(f) as a:
            rec = a['owner'], a['age'], a['z']
        assert (rec[1] <= min(50,t)).all()
        valid = rec[0] >= 0
        np.testing.assert_array_equal(valid, alpha[t])
        labels[t] = source_class(t).ravel()
        truth = target(t)
        gt, z, obj, cat, ego = truth
        pc = cv.imread(str(p))
        gen, replay = [c.read()[1] for c in caps]
        assert gen.shape == replay.shape == pc.shape == gt.shape == (480,832,3)
        assert not pc[~valid].any()
        masks = regions(truth, rec, labels, t)
        for name, (oid, _) in SPEC[route]['actors'].items():
            masks['car_'+name] = masks['traffic'] & (obj == oid)
        fields = color_fields(pc,gen,gt,replay)
        masks['strong'] = masks['match'] & fields['pre10']
        masks['wrong_color'] = masks['mismatch'] & ~fields['pre30']
        stats = {k:color(fields,v) for k,v in masks.items()}
        edges = structure(pc,gen,gt,masks)
        ref = prior[t]['visual']
        for key, item in [('zone','environment/n'),('hole','environment/unknown'),('match','environment/correct'),
                          ('traffic','traffic/n'),('traffic_match','traffic/correct'),('road_behind_car','traffic/road')]:
            assert stats[key]['n'] == ref[item], (t,key,stats[key]['n'],ref[item])
        assert stats['match']['before'] == ref['rgb_sum']
        current = time_state(pc, gen, gt, masks, valid)
        timing = {}
        if t:
            links = temporal(t,grid,view[:3,3],poses,view[:3,:3]@intr.T,previous,truth)
            actors = actor_links(route,trace[t-1],trace[t],intr,rays,previous,truth)
            timing = time_group(prev,current,links,actors)
            assert timing['static']['n'] == ref['common'] and timing['switch']['n'] == ref['flicker']
            assert timing['both']['n'] == ref['both'] and timing['both']['before'] == ref['change']
        prev, previous = current, truth
        frames.append(dict(t=t, pts_ms=t*100, cut=t in SPEC['starts'], color=stats, edges=edges, time=timing))
        video.write(render(route,t,pc,gen,gt,masks,fields))
    for c in caps:
        assert not c.read()[0]
        c.release()
    hashes['diagnostic'] = video.finish()
    hashes['source_categories'] = hashlib.sha256(labels).hexdigest()
    hashes['code'] = {p.name:digest(p) for p in sorted(Path(__file__).parent.iterdir()) if p.is_file()}
    assert digest(base/native) == hashes['native']
    save(out/'frames.json', frames)
    hashes['per_frame'] = digest(out/'frames.json')
    events = {k:aggregate(frames[i:j+1]) for k,(i,j) in SPEC[route]['events'].items()}
    cuts = {name:aggregate([r for r in frames[1:] if r['cut']==flag])['time']
            for name,flag in [('cut',True),('within',False)]}
    save(out/'scores.json', dict(route=route, config=SPEC, hashes=hashes, totals=aggregate(frames),
                                 events=events, windows=cuts, opencv=cv.__version__, numpy=np.__version__))
    print('PASS',route,'101 frames and 100 frame pairs checked')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
